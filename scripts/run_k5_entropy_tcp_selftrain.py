"""Fine-tune AssignmentGAT-2 on its own fixed-route TCP candidate evaluations."""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
import random
import time
from itertools import combinations
from statistics import mean

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison
import run_k5_cmax_rank_gnn as cmax_rank

from mrta_search.gnn_vns_br import AssignmentGAT, FeatureConfig, FixedWorkspace
from mrta_search.traditional_vns import (
    INITIAL_CANDIDATES, INITIAL_EVALUATIONS, VNS6, evaluate_assignment_candidates, initialize_assignment,
)
from mrta_search.traditional_vns import _torch_threads
import torch
from torch.nn import functional as F


NAME = "Entropy-Adaptive TCP Self-Training GNN"
STEM = "gnn_init_vns_k5_entropy_tcp_selftrain"
OUTPUT = pipeline.ROOT / "experiments" / STEM
MODEL = pipeline.ROOT / "models/tcp_event_v1" / STEM / "assignment_gat2.pt"
EPOCHS, LEARNING_RATE, BATCH_SIZE = 12, 1e-4, 8
SPATIAL_WEIGHT, TCP_RANK_WEIGHT, TCP_BEST_WEIGHT = .02, .1, .1
MECHANISM = ("mean_entropy", "argmax_candidates", "probability_candidates", "random_candidates",
             "unique_candidates", "feasible_candidates", "candidate_tcp_evaluations")
CANDIDATE_FIELDS = (*comparison.KEYS, *MECHANISM, "candidates", "error")
VALIDATION_FIELDS = (*cmax_rank.VALIDATION_FIELDS, *MECHANISM)
HISTORY_FIELDS = ("epoch", "train_loss", "train_hga_spatial_loss", "train_tcp_rank_loss", "train_tcp_best_loss",
                  "held_loss", "held_tcp_rank_loss", "held_tcp_best_loss", "train_feasible_candidates",
                  "held_feasible_candidates", "epoch_s", "selected")
EXPERIMENT = pipeline.experiment


def load_training():
    source = pipeline._read_assignment_checkpoint(cmax_rank.MODEL, 2)
    settings = source["settings"]
    if settings.get("objective") != "cmax_rank" or len(source["history"]) != cmax_rank.EPOCHS:
        raise ValueError("The completed Cmax-Rank checkpoint is required")
    items = pipeline.load_inputs()
    by_id = {item["name"]: item for item in items}
    held = settings["held_train_layouts"]
    train = settings["training_layouts"]
    if len(held) != 300 or len(train) != 2700 or set(held + train) != by_id.keys():
        raise ValueError("The original TRAIN/holdout split does not match the 3000 layouts")
    rows, errors = pipeline._k5_teacher_records(items)
    missing = sorted(name for name in by_id if name not in rows or rows[name]["final_feasible"] != "1")
    if missing:
        raise ValueError(f"Missing usable K5 labels: {missing}; unresolved teacher errors: {sorted(errors)}")
    teachers = {key: {"solution": row["solution"]} for key, row in rows.items()}
    return source, [by_id[key] for key in held + train], teachers


def candidate_job(item):
    row = comparison.layout_key(item)
    try:
        model = pipeline._ASSIGNMENT_MODEL
        workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=model.normalization)
        results = evaluate_assignment_candidates(workspace, pipeline.SEED, model, entropy_adaptive=True)
        row.update({key: workspace.initialization[key] for key in MECHANISM})
        row["candidates"] = EXPERIMENT.json_text([
            dict(strategy=strategy, owners=owners.tolist(), status=state.status.value,
                 cmax_s=state.value if state.feasible else None)
            for strategy, owners, state in results
        ])
    except Exception as error:
        row["error"] = repr(error)
    return row


def saved_candidates(items):
    by_id = {item["name"]: item for item in items}
    complete = {}
    for row in EXPERIMENT.read_rows("tcp_candidates", directory=OUTPUT):
        name = row["layout_id"]
        if (row["error"] or name not in by_id or not comparison.matching_layout(row, by_id[name])
                or not row["candidates"]):
            continue
        candidates = json.loads(row["candidates"])
        if len(candidates) != int(row["unique_candidates"]) or not 1 <= len(candidates) <= INITIAL_CANDIDATES:
            raise ValueError(f"{name}: invalid saved TCP candidate count")
        if int(row["candidate_tcp_evaluations"]) > INITIAL_CANDIDATES:
            raise ValueError(f"{name}: initial TCP candidate budget exceeded")
        complete[name] = candidates
    return complete


def collect(items, workers):
    completed = saved_candidates(items)
    pending = [item for item in items if item["name"] not in completed]
    print("ENTROPY_TCP_CANDIDATES_START", len(completed), "saved", len(pending), "pending", flush=True)

    def save(row):
        EXPERIMENT.append_row("tcp_candidates", row, directory=OUTPUT, fieldnames=CANDIDATE_FIELDS,
                              allow_shards=True)
        if not row.get("error"):
            completed[row["layout_id"]] = json.loads(row["candidates"])
        if row.get("error") or len(completed) % 100 == 0:
            print("ENTROPY_TCP_CANDIDATES", f"{len(completed)}/{len(items)}", row["layout_id"],
                  row.get("error", ""), flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, pipeline._assignment_worker_init,
                                  candidate_job, save, initargs=(cmax_rank.MODEL,))
    print("ENTROPY_TCP_CANDIDATES_COMPLETE", f"{len(completed)}/{len(items)}", flush=True)
    return completed


def tensor_targets(items, examples, candidates):
    data = []
    for item, graph in zip(items, examples, strict=True):
        name = item["name"]
        feasible = sorted((row for row in candidates[name] if row["status"] == "FEASIBLE"),
                          key=lambda row: row["cmax_s"])
        values = [comparison.number(row["cmax_s"], positive=True) for row in feasible]
        owners = torch.tensor([row["owners"] for row in feasible], dtype=torch.long).reshape(-1, item["atoms"])
        pairs = [(better, worse) for better, worse in combinations(range(len(values)), 2)
                 if values[worse] - values[better] > cmax_rank.EPS]
        data.append((*graph, owners, torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)))
    return data


def epoch(model, data, optimizer=None):
    model.train(optimizer is not None)
    base_sum = rank_sum = best_sum = 0.
    feasible = 0
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(data), BATCH_SIZE):
            examples = data[start:start + BATCH_SIZE]
            graph, teachers, counts = pipeline._assignment_batch(examples, model.normalization)
            base_loss, logits = pipeline._assignment_loss(model, graph, teachers, counts, SPATIAL_WEIGHT)
            ranked, pseudo = [], []
            for log_probs, example in zip(logits.log_softmax(dim=1).split(counts.tolist()), examples, strict=True):
                owners, pairs = example[6:]
                if len(owners):
                    scores = log_probs.gather(1, owners.T).mean(dim=0)
                    pseudo.append(-scores[0])
                    feasible += len(owners)
                    if len(pairs):
                        ranked.append(F.softplus(scores[pairs[:, 1]] - scores[pairs[:, 0]]).mean())
            zero = base_loss.new_zeros(())
            rank_loss = torch.stack(ranked).sum() / len(examples) if ranked else zero
            best_loss = torch.stack(pseudo).sum() / len(examples) if pseudo else zero
            loss = base_loss + TCP_RANK_WEIGHT * rank_loss + TCP_BEST_WEIGHT * best_loss
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            base_sum += float(base_loss.detach()) * len(examples)
            rank_sum += float(rank_loss.detach()) * len(examples)
            best_sum += float(best_loss.detach()) * len(examples)
    base, rank, best = (value / len(data) for value in (base_sum, rank_sum, best_sum))
    return dict(total=base + TCP_RANK_WEIGHT * rank + TCP_BEST_WEIGHT * best,
                base=base, rank=rank, best=best, feasible=feasible)


def fit(model, data, settings, *, path, checkpoint=None):
    training, held, timing = data
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history, best_epoch, lowest, best_state = [], 0, math.inf, None
    if checkpoint is not None:
        history, best_epoch = checkpoint["history"], checkpoint["selected_epoch"]
        best_state, lowest = checkpoint["state_dict"], history[best_epoch - 1]["held_loss"]
        model.load_state_dict(checkpoint["last_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    with _torch_threads(timing["train_threads"]):
        for step in range(len(history) + 1, settings["epochs"] + 1):
            start = time.perf_counter()
            order = list(training)
            random.Random(settings["seed"] + step).shuffle(order)
            train_loss = epoch(model, order, optimizer)
            holdout = epoch(model, held)
            if not math.isfinite(train_loss["total"]) or not math.isfinite(holdout["total"]):
                raise RuntimeError(f"Nonfinite TCP self-training loss at epoch {step}")
            if holdout["total"] < lowest:
                best_epoch, lowest, best_state = step, holdout["total"], copy.deepcopy(model.state_dict())
            row = dict(epoch=step, train_loss=train_loss["total"], train_hga_spatial_loss=train_loss["base"],
                       train_tcp_rank_loss=train_loss["rank"], train_tcp_best_loss=train_loss["best"],
                       held_loss=holdout["total"], held_tcp_rank_loss=holdout["rank"],
                       held_tcp_best_loss=holdout["best"], train_feasible_candidates=train_loss["feasible"],
                       held_feasible_candidates=holdout["feasible"], epoch_s=time.perf_counter() - start)
            history.append(row)
            checkpoint = dict(gat_layers=2, settings=settings, history=history, selected_epoch=best_epoch,
                              state_dict=best_state, last_state_dict=model.state_dict(),
                              optimizer_state_dict=optimizer.state_dict(), **pipeline.dispatch_metadata())
            if path is not None:
                pipeline._save_assignment_checkpoint(path, checkpoint)
            print("ENTROPY_TCP_EPOCH", EXPERIMENT.json_text(row), flush=True)
    return checkpoint


def train(source, items, teachers, candidates, workers, train_threads):
    missing = [item["name"] for item in items if item["name"] not in candidates]
    if missing:
        raise ValueError(f"{len(missing)} missing TCP candidate records. Run --stage collect to continue.")
    previous = source["settings"]
    settings = dict(objective=NAME, teacher=previous["teacher"], epochs=EPOCHS, seed=pipeline.TRAINING_SEED,
                    learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE, normalization=previous["normalization"],
                    training_layouts=previous["training_layouts"], held_train_layouts=previous["held_train_layouts"],
                    spatial_weight=SPATIAL_WEIGHT, tcp_rank_weight=TCP_RANK_WEIGHT, tcp_best_weight=TCP_BEST_WEIGHT)
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2, settings) if MODEL.exists() else None
    if checkpoint is None or len(checkpoint["history"]) < EPOCHS:
        training, held, timing = pipeline._assignment_training_examples(
            items, settings, workers, train_threads, time.perf_counter(), teachers=teachers)
        held_count = len(settings["held_train_layouts"])
        data = (tensor_targets(items[held_count:], training, candidates),
                tensor_targets(items[:held_count], held, candidates), timing)
        if not any(len(example[6]) for example in data[0]):
            raise ValueError("The gradient training subset has no feasible native TCP candidates")
        print("ENTROPY_TCP_TRAIN_LABELS", "train_rank_pairs", sum(len(row[7]) for row in data[0]),
              "held_rank_pairs", sum(len(row[7]) for row in data[1]), flush=True)
        torch.manual_seed(settings["seed"])
        model = AssignmentGAT(normalization=FeatureConfig(**settings["normalization"]), gat_layers=2)
        model.load_state_dict(source["state_dict"])
        checkpoint = fit(model, data, settings, path=MODEL, checkpoint=checkpoint)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=HISTORY_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in checkpoint["history"]:
        writer.writerow(dict(row, selected=int(row["epoch"] == checkpoint["selected_epoch"])))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    EXPERIMENT.write_text(OUTPUT / "training_history.csv", output.getvalue())
    print("ENTROPY_TCP_TRAIN_COMPLETE", len(checkpoint["history"]), "selected_epoch", checkpoint["selected_epoch"],
          MODEL, flush=True)


def validation_job(item):
    row = dict(split="validation", **comparison.layout_key(item), gat_layers=2, seed=pipeline.SEED,
               evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id)
    try:
        model = pipeline._ASSIGNMENT_MODEL
        workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=model.normalization)
        initial = initialize_assignment(workspace, pipeline.SEED, model, entropy_adaptive=True)
        if (initial.candidates > INITIAL_CANDIDATES or initial.repair_evaluations > 16
                or initial.evaluations > INITIAL_EVALUATIONS):
            raise RuntimeError("Native TCP initialization budget exceeded")
        row.update({key: workspace.initialization[key] for key in MECHANISM})
        metrics, _ = pipeline._assignment_vns_result(workspace, initial, VNS6, "GNN-Init + VNS-6 + TCP",
                                                      collect_tcp=True)
        row.update(metrics)
    except Exception as error:
        row["error"] = repr(error)
    return row


def saved_validation(items):
    by_id = {item["name"]: item for item in items}
    complete = {}
    for row in EXPERIMENT.read_rows("validation", directory=OUTPUT):
        name = row["layout_id"]
        if (row["error"] or name not in by_id or not comparison.matching_layout(row, by_id[name])
                or row["split"] != "validation" or row["seed"] != str(pipeline.SEED) or row["gat_layers"] != "2"
                or row["evaluation_policy"] != pipeline.SCOPE.reference_scheduler_policy_id
                or not pipeline._complete_assignment_vns6(row)
                or not 1 <= int(row["unique_candidates"]) <= INITIAL_CANDIDATES
                or not 0 <= int(row["initialization_evaluations"]) <= INITIAL_EVALUATIONS):
            continue
        result = {key: row[key] for key in (*comparison.KEYS, "runtime_environment")}
        for phase in ("initial", "final"):
            feasible = row[f"{phase}_status"] == "FEASIBLE"
            result[f"{phase}_feasible"] = int(feasible)
            result[f"{phase}_cmax_s"] = comparison.number(row[f"{phase}_cmax_s"], positive=True) if feasible else None
        result.update(zip(comparison.TIMES,
                          (comparison.number(row[key]) for key in ("initialization_s", "vns_s", "total_s"))))
        result["mean_entropy"] = comparison.number(row["mean_entropy"])
        result.update({key: int(row[key]) for key in (*MECHANISM[1:], "initialization_evaluations")})
        complete[name] = result
    return complete


def validate(items, workers):
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2)
    if checkpoint["settings"].get("objective") != NAME or len(checkpoint["history"]) != EPOCHS:
        raise ValueError("VALIDATION requires the completed 12-epoch TCP self-training model")
    completed = set(saved_validation(items))
    pending = [item for item in items if item["name"] not in completed]
    environment = pipeline.base.resource_info(workers)
    environment["workers"] = min(pipeline.base.worker_count(environment), len(pending))
    env_text = EXPERIMENT.json_text(environment)

    def save(row):
        row["runtime_environment"] = env_text
        EXPERIMENT.append_row("validation", row, directory=OUTPUT, fieldnames=VALIDATION_FIELDS, allow_shards=True)
        if not row.get("error"):
            completed.add(row["layout_id"])
        print("ENTROPY_TCP_VALIDATION", f"{len(completed)}/{len(items)}", row["layout_id"],
              row.get("initial_cmax_s"), row.get("final_cmax_s"), row.get("error", ""), flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, pipeline._assignment_worker_init,
                                  validation_job, save, initargs=(MODEL,))
    return len(completed) == len(items)


def baselines(items):
    groups = {"原始 GNN": comparison.read_gnn(items), "Cmax-Rank GNN": cmax_rank.read_validation(items),
              "HGA-Revised-K5": comparison.read_hga(items)}
    if any(len(rows) != len(items) for rows in groups.values()):
        raise ValueError(f"Expected {len(items)} matched historical rows per method, got "
                         f"{ {name: len(rows) for name, rows in groups.items()} }")
    return groups


def summarize(items, historical):
    new = saved_validation(items)
    names = sorted(new)
    if not names:
        raise ValueError("No completed Entropy-Adaptive VALIDATION records")
    groups = {NAME: new, **historical}
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2)
    best = checkpoint["selected_epoch"]
    record = checkpoint["history"][best - 1]
    lines = [f"# {NAME}", "", f"已配对 {len(names)}/{len(items)} 组。Cmax 和耗时单位为秒。",
             f"完成 {len(checkpoint['history'])} 轮微调。第 {best} 轮的 TRAIN 内部留出组合损失最低"
             f"（{record['held_loss']:.6f}）。梯度训练候选中有 {record['train_feasible_candidates']:,} 个可行解，"
             f"内部留出有 {record['held_feasible_candidates']:,} 个。"]
    verdicts = []
    for phase, title, time_field in (("initial", "初始化", "initialization_s"),
                                      ("final", "最终调度", "total_s")):
        field = f"{phase}_cmax_s"
        values = {}
        lines.extend(["", f"## {title}", "",
                      "| 方法 | 可行数与可行率 | Cmax 均值 / 中位数 | 耗时均值 / 中位数 |", "|---|---:|---:|---:|"])
        for method, rows in groups.items():
            values[method] = [rows[name][field] for name in names if rows[name][field] is not None]
            count = len(values[method])
            timing = comparison.mean_median([rows[name][time_field] for name in names])
            lines.append(f"| {method} | {count}/{len(names)}（{count / len(names):.2%}） | "
                         f"{comparison.mean_median(values[method])} | {timing} |")
        lines.extend(["", "| 新方法对照 | 共同可行 | 新方法胜／平／负 | 平均配对差（新方法减对照） |",
                      "|---|---:|---:|---:|"])
        for method, rows in historical.items():
            stats = comparison.paired_stats(new, rows, names, phase)
            lines.append(f"| {method} | {stats['both']} | {stats['wins']}／{stats['ties']}／{stats['losses']} | "
                         f"{comparison.fmt(stats['mean_gap'])} |")
            if method == "HGA-Revised-K5" and stats["both"]:
                compared = mean(values[NAME]) < mean(values[method]) and stats["wins"] > stats["losses"]
                verdicts.append(f"{title}的均值及配对胜负{'均优于' if compared else '尚未同时优于'} HGA。")
    lines.extend(["", "## 初始化机制", "",
                  f"多资格任务的平均归一化熵为 {mean(row['mean_entropy'] for row in new.values()):.4f}。", "",
                  "| 项目 | 总计 | 每组均值 |", "|---|---:|---:|"])
    for label, key in (
        ("Argmax 候选", "argmax_candidates"), ("概率采样候选", "probability_candidates"),
        ("独立合法随机候选", "random_candidates"), ("唯一候选", "unique_candidates"),
        ("TCP 可行候选", "feasible_candidates"), ("完整候选 TCP 评价", "candidate_tcp_evaluations"),
        ("含修复的初始化 TCP 评价", "initialization_evaluations"),
    ):
        counts = [row[key] for row in new.values()]
        lines.append(f"| {label} | {sum(counts):,} | {mean(counts):.2f} |")
    lines.extend(["", "耗时来自各方法的实际运行记录。"])
    for method, rows in groups.items():
        profiles = comparison.timing_profiles(rows[name] for name in names)
        details = [f"{host or '未知主机'} / {cpu or '未知 CPU'} / {workers} 进程 × {threads} 线程（{count} 组）"
                   for (host, cpu, workers, threads), count in profiles.items()]
        lines.append(f"- {method} {'；'.join(details)}。")
    if len(names) == len(items):
        lines.extend(["", "## 结论", "", *verdicts])
    EXPERIMENT.write_text(OUTPUT / "summary.md", "\n".join(lines) + "\n")
    print("ENTROPY_TCP_SUMMARY", f"{len(names)}/{len(items)}", OUTPUT / "summary.md", flush=True)
    return 0 if len(names) == len(items) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("status", "collect", "train", "validate", "summary", "all"),
                        required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--train-threads", type=int, default=4)
    args = parser.parse_args()
    if args.stage in ("status", "summary", "all"):
        validation_items = pipeline.validation_inputs()
        historical = baselines(validation_items)
    if args.stage in ("status", "collect", "train", "all"):
        source, items, teachers = load_training()
        if args.stage == "status":
            checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2) if MODEL.exists() else None
            print("ENTROPY_TCP_STATUS", "reusable_teachers", len(teachers), "tcp_candidates",
                  len(saved_candidates(items)), "train", 2700, "holdout", 300, "epochs",
                  len(checkpoint["history"]) if checkpoint else 0, "validation",
                  len(saved_validation(validation_items)), "historical", {key: len(rows) for key, rows in historical.items()},
                  flush=True)
            return 0
        candidates = collect(items, args.workers) if args.stage in ("collect", "all") else saved_candidates(items)
        if args.stage == "collect" or len(candidates) != len(items) and args.stage == "all":
            return 0 if len(candidates) == len(items) else 1
        train(source, items, teachers, candidates, args.workers, args.train_threads)
        if args.stage == "train":
            return 0
        del source, items, teachers, candidates
    if args.stage == "validate":
        return 0 if validate(pipeline.validation_inputs(), args.workers) else 1
    if args.stage == "all" and not validate(validation_items, args.workers):
        return 1
    return summarize(validation_items, historical)


if __name__ == "__main__":
    raise SystemExit(main())

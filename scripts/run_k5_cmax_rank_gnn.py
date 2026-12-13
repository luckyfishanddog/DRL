"""Train AssignmentGAT-2 with saved K5 Cmax pairs and validate with the existing VNS-6."""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
import random
import time
from dataclasses import asdict
from itertools import combinations
from statistics import mean

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison


OUTPUT = pipeline.ROOT / "experiments/gnn_init_vns_k5_cmaxrank"
MODEL = pipeline.ROOT / "models/tcp_event_v1/gnn_init_vns_k5_cmaxrank/assignment_gat2.pt"
EPOCHS = 24
SPATIAL_WEIGHT = .02
RANK_WEIGHT = .1
METHOD = "K5 Cmax-Rank GAT-2"
EPS = 1e-8
VALIDATION_FIELDS = tuple(field for field in pipeline.K5_VALIDATION_FIELDS if field != "solution")
HISTORY_FIELDS = (
    "epoch", "train_ce_loss", "train_spatial_loss", "train_ranking_loss", "train_total_loss",
    "held_total_loss", "held_assignment_accuracy", "held_ranking_accuracy",
    "train_rank_pairs", "held_rank_pairs", "epoch_s", "selected",
)


def rank_candidates(item, teacher):
    tasks = item["taskset"].tasks  # The graph uses this same atom order.

    def owners(assignments):
        assigned = tuple(assignments[task.task_id] for task in tasks)
        if len(assignments) != len(tasks) or any(robot not in task.eligible_robots
                                                for task, robot in zip(tasks, assigned)):
            raise ValueError(f"{item['name']}: candidate does not cover the reachable atomic task set")
        return assigned

    final = json.loads(teacher["solution"])
    scores = {owners(final["assignments"]): comparison.number(teacher["final_cmax_s"], positive=True)}
    sampled = 0
    for candidate in json.loads(teacher["sampled_candidates"]):
        cmax = candidate["cmax_s"]
        if candidate["status"] != "feasible" or cmax is None or not math.isfinite(cmax) or cmax <= 0:
            continue
        routes, directions = candidate["routes"], candidate["directions"]
        if len(routes) != 4 or len(directions) != 4 or any(len(r) != len(d) for r, d in zip(routes, directions)):
            raise ValueError(f"{item['name']}: incomplete scheduled candidate")
        assigned = owners(candidate["assignments"])
        scores[assigned] = min(scores.get(assigned, math.inf), cmax)
        sampled += 1
    ranked, pairs = rank_scored_assignments(scores)
    return ranked, pairs, sampled


def rank_scored_assignments(scores):
    ranked = sorted(scores, key=scores.__getitem__)
    pairs = [(good, bad) for good, bad in combinations(range(len(ranked)), 2)
             if scores[ranked[bad]] - scores[ranked[good]] > EPS]
    return ranked, pairs


def training_inputs():
    items = pipeline.load_inputs()
    records, errors = pipeline._k5_teacher_records(items)
    teacher_stats = pipeline._k5_teacher_summary(records, len(items), errors)
    missing = [item["name"] for item in items if item["name"] not in records]
    print("CMAXRANK_TEACHERS", pipeline.experiment.json_text(dict(
        expected=len(items), complete=len(records), unresolved_errors=len(errors),
        final_feasible=teacher_stats["final_feasible"], sampled_feasible=teacher_stats["sampled_labels"]["feasible"],
        missing_layouts=missing, error_layouts=sorted(errors))), flush=True)
    if missing:
        raise ValueError(f"{len(missing)} TRAIN layouts lack a complete matching K5 record")

    ordered = [item for item in items if records[item["name"]]["final_feasible"] == "1"]
    random.Random(pipeline.TRAINING_SEED).shuffle(ordered)
    held_count = max(1, len(ordered) // 10)
    held, training = ordered[:held_count], ordered[held_count:]
    labels, ranks = {}, {}
    sampled = 0
    for item in ordered:
        name = item["name"]
        record = records.pop(name)
        labels[name] = {"solution": record["solution"]}
        candidates, pairs, count = rank_candidates(item, record)
        ranks[name] = (candidates, pairs)
        sampled += count
    totals = dict(
        valid_sampled_feasible=sampled, distinct_assignments=sum(len(c) for c, _ in ranks.values()),
        layouts_with_rank_pairs=sum(bool(pairs) for _, pairs in ranks.values()),
        train_layouts=len(training), held_layouts=len(held),
        train_rank_pairs=sum(len(ranks[item["name"]][1]) for item in training),
        held_rank_pairs=sum(len(ranks[item["name"]][1]) for item in held),
    )
    print("CMAXRANK_PAIRS", pipeline.experiment.json_text(totals), flush=True)
    if not totals["train_rank_pairs"]:
        raise ValueError("The gradient training subset has no valid Cmax ranking pairs")
    return training, held, labels, ranks, totals


def add_rank_targets(items, examples, ranks):
    import torch

    return [(*example, torch.tensor(ranks[item["name"]][0], dtype=torch.long),
             torch.tensor(ranks[item["name"]][1], dtype=torch.long).reshape(-1, 2))
            for item, example in zip(items, examples, strict=True)]


def rank_epoch(model, examples, settings, optimizer=None):
    import torch
    from torch.nn import functional as F

    fitting = optimizer is not None
    model.train(fitting)
    summed_base = summed_ce = summed_rank = 0.
    ranked_layouts = rank_pairs = correct_pairs = task_count = correct_tasks = 0
    batch_size = settings["batch_size"]
    with torch.set_grad_enabled(fitting):
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            graph, labels, counts = pipeline._assignment_batch(batch, model.normalization)
            base_loss, logits = pipeline._assignment_loss(model, graph, labels, counts, SPATIAL_WEIGHT)
            sizes = counts.tolist()
            ranking = []
            for log_probs, example in zip(logits.log_softmax(dim=1).split(sizes), batch, strict=True):
                candidates, pairs = example[6:]
                if not len(pairs):
                    continue
                scores = log_probs.gather(1, candidates.T).mean(dim=0)
                gap = scores[pairs[:, 0]] - scores[pairs[:, 1]]
                ranking.append(F.softplus(-gap).mean())
                rank_pairs += len(pairs)
                correct_pairs += int(gap.detach().gt(0).sum())
            rank_loss = torch.stack(ranking).mean() if ranking else base_loss.new_zeros(())
            total_loss = base_loss + RANK_WEIGHT * rank_loss
            if fitting:
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            else:
                correct_tasks += int(logits.argmax(dim=1).eq(labels).sum())
                task_count += len(labels)
            with torch.no_grad():
                groups = torch.arange(len(counts)).repeat_interleave(counts)
                ce = F.cross_entropy(logits, labels, reduction="none")
                summed_ce += float((ce.new_zeros(len(counts)).index_add(0, groups, ce) / counts).sum())
                summed_base += float(base_loss.detach()) * len(batch)
                summed_rank += float(rank_loss.detach()) * len(ranking)
                ranked_layouts += len(ranking)
    ce = summed_ce / len(examples)
    base = summed_base / len(examples)
    rank = summed_rank / ranked_layouts if ranked_layouts else 0.
    return dict(ce=ce, spatial=max(0., (base - ce) / SPATIAL_WEIGHT), ranking=rank,
                total=base + RANK_WEIGHT * rank, rank_pairs=rank_pairs,
                assignment_accuracy=correct_tasks / task_count if task_count else None,
                ranking_accuracy=correct_pairs / rank_pairs if rank_pairs else None)


def write_csv(name, fields, rows, *, directory=None):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    output = OUTPUT if directory is None else directory
    output.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(output / name, buffer.getvalue())


def write_history(checkpoint, *, directory=None):
    write_csv("training_history.csv", HISTORY_FIELDS,
              (dict(row, selected=int(row["epoch"] == checkpoint["selected_epoch"]))
               for row in checkpoint["history"]), directory=directory)


def fit_model(data, settings, totals, path, checkpoint):
    import torch
    from mrta_search.gnn_vns_br import AssignmentGAT, FeatureConfig
    from mrta_search.traditional_vns import _torch_threads

    training, held, timing = data
    seed = settings["seed"]
    torch.manual_seed(seed)
    model = AssignmentGAT(normalization=FeatureConfig(**settings["normalization"]), gat_layers=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    history, best_epoch, best_loss, best_state = [], 0, math.inf, None
    if checkpoint is not None:
        history, best_epoch = checkpoint["history"], checkpoint["selected_epoch"]
        best_loss, best_state = history[best_epoch - 1]["held_total_loss"], checkpoint["state_dict"]
        model.load_state_dict(checkpoint["last_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    with _torch_threads(timing["train_threads"]):
        for epoch in range(len(history) + 1, settings["epochs"] + 1):
            start = time.perf_counter()
            order = list(training)
            random.Random(seed + epoch).shuffle(order)
            train = rank_epoch(model, order, settings, optimizer)
            holdout = rank_epoch(model, held, settings)
            if not math.isfinite(train["total"]) or not math.isfinite(holdout["total"]):
                raise RuntimeError(f"Nonfinite Cmax-Rank loss at epoch {epoch}")
            if holdout["total"] < best_loss:
                best_epoch, best_loss, best_state = epoch, holdout["total"], copy.deepcopy(model.state_dict())
            row = dict(epoch=epoch, train_ce_loss=train["ce"], train_spatial_loss=train["spatial"],
                       train_ranking_loss=train["ranking"], train_total_loss=train["total"],
                       held_total_loss=holdout["total"], held_assignment_accuracy=holdout["assignment_accuracy"],
                       held_ranking_accuracy=holdout["ranking_accuracy"], train_rank_pairs=train["rank_pairs"],
                       held_rank_pairs=holdout["rank_pairs"], epoch_s=time.perf_counter() - start)
            history.append(row)
            checkpoint = dict(gat_layers=2, settings=settings, history=history, selected_epoch=best_epoch,
                              state_dict=best_state, last_state_dict=model.state_dict(),
                              optimizer_state_dict=optimizer.state_dict(), timing=timing, rank_data=totals,
                              **pipeline.dispatch_metadata())
            if path is not None:
                pipeline._save_assignment_checkpoint(path, checkpoint)
            print("CMAXRANK_EPOCH", pipeline.experiment.json_text(row), flush=True)
    return checkpoint


def train_model(workers, train_threads):
    from mrta_search.traditional_vns import fit_training_normalization

    started = time.perf_counter()
    training, held, labels, ranks, totals = training_inputs()
    normalization = fit_training_normalization(tasksets=((item["name"], item["taskset"]) for item in training))
    settings = dict(teacher=pipeline.hga.REVISED_K5_METHOD_ID, objective="cmax_rank", epochs=EPOCHS,
                    seed=pipeline.TRAINING_SEED, learning_rate=3e-4, batch_size=8, spatial_weight=SPATIAL_WEIGHT,
                    rank_weight=RANK_WEIGHT, normalization=asdict(normalization),
                    training_layouts=[item["name"] for item in training], held_train_layouts=[item["name"] for item in held])
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2, settings) if MODEL.exists() else None
    if checkpoint is None or len(checkpoint["history"]) < EPOCHS:
        train_graphs, held_graphs, timing = pipeline._assignment_training_examples(
            held + training, settings, workers, train_threads, started, teachers=labels)
        data = add_rank_targets(training, train_graphs, ranks), add_rank_targets(held, held_graphs, ranks), timing
        checkpoint = fit_model(data, settings, totals, MODEL, checkpoint)
    write_history(checkpoint)
    print("CMAXRANK_TRAIN_COMPLETE", len(checkpoint["history"]), "selected_epoch", checkpoint["selected_epoch"],
          str(MODEL), flush=True)


def read_validation(items, *, directory=None, name="validation", gat_layers=2):
    by_id = {item["name"]: item for item in items}
    rows = {}
    for saved in pipeline.experiment.read_rows(name, directory=OUTPUT if directory is None else directory):
        name = saved["layout_id"]
        if (saved["error"] or name not in by_id or not comparison.matching_layout(saved, by_id[name])
                or saved["split"] != "validation" or saved["seed"] != str(pipeline.SEED)
                or saved["gat_layers"] != str(gat_layers) or saved["evaluation_policy"] != pipeline.SCOPE.reference_scheduler_policy_id
                or not pipeline._complete_assignment_vns6(saved)):
            continue
        row = {key: saved[key] for key in (*comparison.KEYS, "runtime_environment")}
        for phase in ("initial", "final"):
            feasible = saved[f"{phase}_status"] == "FEASIBLE"
            row[f"{phase}_feasible"] = int(feasible)
            row[f"{phase}_cmax_s"] = comparison.number(saved[f"{phase}_cmax_s"], positive=True) if feasible else None
        row.update(zip(comparison.TIMES, (comparison.number(saved[key]) for key in ("initialization_s", "vns_s", "total_s"))))
        rows[name] = row
    return rows


def validate(workers):
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2)
    if checkpoint["settings"].get("objective") != "cmax_rank" or len(checkpoint["history"]) != EPOCHS:
        raise ValueError("Validation requires the completed 24-epoch Cmax-Rank model")
    items = pipeline.validation_inputs()
    completed = set(read_validation(items))
    pending = [item for item in items if item["name"] not in completed]
    environment = pipeline.base.resource_info(workers)
    environment["workers"] = min(pipeline.base.worker_count(environment), len(pending))
    env_text = pipeline.experiment.json_text(environment)

    def save(row):
        row.pop("solution", None)
        row["runtime_environment"] = env_text
        pipeline.experiment.append_row("validation", row, directory=OUTPUT,
                                       fieldnames=VALIDATION_FIELDS, allow_shards=True)
        if not row.get("error"):
            completed.add(row["layout_id"])
        print("CMAXRANK_VALIDATION_SAVED", f"{len(completed)}/{len(items)}", row["layout_id"],
              row.get("final_cmax_s"), row.get("error", ""), flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, pipeline._assignment_worker_init,
                                  pipeline._k5_validation_job, save, initargs=(MODEL,))
    print("CMAXRANK_VALIDATION_COMPLETE", f"{len(completed)}/{len(items)}", flush=True)
    return 0 if len(completed) == len(items) else 1


def saved_validation():
    items = pipeline.validation_inputs()
    return items, {
        "new": read_validation(items), "original": comparison.read_gnn(items), "hga": comparison.read_hga(items),
    }


def summarize():
    items, groups = saved_validation()
    expected = len(items)
    if not groups["new"]:
        raise ValueError("No completed Cmax-Rank VALIDATION results to summarize")
    if len(groups["hga"]) != expected:
        raise ValueError(f"Only {len(groups['hga'])}/{expected} matching historical HGA rows are available")
    names = {"new": METHOD + "+VNS-6", "original": "原始 GAT-2+VNS-6", "hga": "HGA-Revised-K5"}
    fields = (*comparison.QUALITY, *comparison.TIMES, "runtime_environment")
    paired_names = sorted(groups["new"].keys() & groups["original"].keys() & groups["hga"].keys())
    write_csv("paired_comparison.csv", (*comparison.KEYS, *(f"{method}_{field}" for method in groups for field in fields)),
              (dict({key: groups["original"][name][key] for key in comparison.KEYS},
                    **{f"{method}_{field}": rows[name][field] for method, rows in groups.items() for field in fields})
               for name in paired_names))
    lines = ["# Cmax-Rank GAT-2 的 0.5 m VALIDATION 对照", "",
             f"已完成 {len(paired_names)}/{expected} 组配对。Cmax 和耗时均以秒计。"]
    if len(paired_names) != expected:
        lines.append("以下为中期统计，质量和时间表只使用已配对排样。")
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2)
    rank_data = checkpoint["rank_data"]
    selected = checkpoint["selected_epoch"]
    record = checkpoint["history"][selected - 1]
    fmt = comparison.fmt
    lines.extend(["", "## TRAIN 与模型选择", "",
                  f"梯度训练 {rank_data['train_layouts']} 组，内部留出 {rank_data['held_layouts']} 组。"
                  f"训练和留出分别有 {rank_data['train_rank_pairs']} 和 {rank_data['held_rank_pairs']} 个排序对。"
                  f"已完成 {len(checkpoint['history'])} 轮，第 {selected} 轮的留出总损失最低。",
                  f"该轮留出总损失 {record['held_total_loss']:.6f}，任务分配准确率 "
                  f"{fmt(100 * record['held_assignment_accuracy'])}%，排序准确率 "
                  f"{fmt(None if record['held_ranking_accuracy'] is None else 100 * record['held_ranking_accuracy'])}%。"])
    for phase, title in (("initial", "初始化质量"), ("final", "最终调度质量")):
        field = f"{phase}_cmax_s"
        lines.extend(["", f"## {title}", "", "| 方法 | 可行数及可行率 | 可行 Cmax 均值 / 中位数 |",
                      "|---|---:|---:|"])
        for method, rows in groups.items():
            values = [rows[name][field] for name in paired_names if rows[name][field] is not None]
            lines.append(f"| {names[method]} | {len(values)}/{len(paired_names)} ({len(values) / len(paired_names):.2%}) | "
                         f"{comparison.mean_median(values)} |")
        lines.extend(["", "| 新模型对照 | 双方可行 | 仅新模型可行 | 仅对照可行 | 新模型胜／平／负 | 平均配对差（新模型减对照） |",
                      "|---|---:|---:|---:|---:|---:|"])
        findings = []
        for method in ("original", "hga"):
            stats = comparison.paired_stats(groups["new"], groups[method], paired_names, phase)
            lines.append(f"| {names[method]} | {stats['both']} | {stats['gnn_only']} | {stats['hga_only']} | "
                         f"{stats['wins']}／{stats['ties']}／{stats['losses']} | {fmt(stats['mean_gap'])} |")
            gap = stats["mean_gap"]
            if gap is not None:
                trend = f"降低 {fmt(-gap)} 秒" if gap < -EPS else f"升高 {fmt(gap)} 秒" if gap > EPS else "持平"
                findings.append(f"相对{names[method]}，新模型在共同可行排样上的平均 Cmax {trend}。")
        lines.extend(["", *findings])
    lines.extend(["", "## 运行时间", "", "| 方法 | 初始化均值 / 中位数 | 搜索均值 / 中位数 | 总计均值 / 中位数 |",
                  "|---|---:|---:|---:|"])
    for method, rows in groups.items():
        cells = (comparison.mean_median([rows[name][field] for name in paired_names]) for field in comparison.TIMES)
        lines.append(f"| {names[method]} | " + " | ".join(cells) + " |")
    lines.extend(["", "| 方法 | 主机 | CPU | 进程数 | 每进程线程数 | 排样数 |",
                  "|---|---|---|---:|---:|---:|"])
    for method, rows in groups.items():
        for (host, cpu, workers, threads), count in comparison.timing_profiles(rows[name] for name in paired_names).items():
            lines.append(f"| {names[method]} | {host or '未记录'} | {cpu or '未记录'} | "
                         f"{workers or '未记录'} | {threads or '未记录'} | {count} |")
    lines.extend(["", "耗时使用各方法原始实测值。新旧 GAT-2 均用 1000 轮 VNS-6，HGA 使用完整 K5 搜索。"])
    pipeline.experiment.write_text(OUTPUT / "summary.md", "\n".join(lines) + "\n")
    print("CMAXRANK_SUMMARY", f"{len(paired_names)}/{expected}", str(OUTPUT / "summary.md"), flush=True)
    return 0 if len(paired_names) == expected else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("status", "train", "validate", "summary"), required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--train-threads", type=int, default=4)
    args = parser.parse_args()
    if args.stage == "train":
        train_model(args.workers, args.train_threads)
    elif args.stage == "validate":
        return validate(args.workers)
    elif args.stage == "summary":
        return summarize()
    else:
        training_inputs()
        items, groups = saved_validation()
        checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2) if MODEL.exists() else None
        print("CMAXRANK_STATUS", pipeline.experiment.json_text(dict(
            validation_layouts=len(items), **{name: len(rows) for name, rows in groups.items()},
            epochs=len(checkpoint["history"]) if checkpoint else 0,
            selected_epoch=checkpoint["selected_epoch"] if checkpoint else None)), flush=True)
        return 0 if len(groups["hga"]) == len(items) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

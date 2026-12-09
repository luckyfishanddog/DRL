"""Re-evaluate saved K5 allocations with HG-TSD, train GAT-2 and validate with VNS-6."""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict
from statistics import mean

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison
import run_k5_cmax_rank_gnn as rank
import run_wag_vns_s3a_validation as wag

import numpy as np
from mrta_search.gnn_vns_br import FixedWorkspace
from mrta_search.traditional_vns import HilbertSequenceDecoder, VNS6, evaluate_ownership, initialize_assignment


STEM = "gnn_init_vns_k5_hg_tsd"
NAME = "HG-TSD Rank GNN+VNS-6"
OUTPUT = pipeline.ROOT / "experiments" / STEM
MODEL = pipeline.ROOT / "models/tcp_event_v1" / STEM / "assignment_gat2.pt"
EXPERIMENT = pipeline.experiment
LABEL_FIELDS = (*comparison.KEYS, "candidates", "native_evaluations", "invalid_allocations", "error")


def training_inputs():
    items = pipeline.load_inputs()
    records, errors = pipeline._k5_teacher_records(items)
    missing = [item["name"] for item in items if item["name"] not in records]
    if missing:
        raise ValueError(f"Missing complete K5 teacher records: {missing}; unresolved errors: {sorted(errors)}")
    reference = pipeline._read_assignment_checkpoint(rank.MODEL, 2)["settings"]
    train, held = reference["training_layouts"], reference["held_train_layouts"]
    if len(train) != 2700 or len(held) != 300 or set(train + held) != records.keys():
        raise ValueError("The saved 2700/300 TRAIN split does not match the K5 teacher layouts")
    print("HG_TSD_TEACHERS", len(records), "train", len(train), "holdout", len(held), flush=True)
    return items, records, reference


def teacher_allocations(item, teacher):
    tasks = item["taskset"].tasks
    ids = {task.task_id for task in tasks}
    final = json.loads(teacher["solution"] or "{}")
    samples = json.loads(teacher["sampled_candidates"])
    vectors = {}
    invalid = 0
    candidates = [final["assignments"]] if final else []
    candidates.extend(row.get("assignments") for row in samples)
    for allocation in candidates:
        if (not isinstance(allocation, dict) or allocation.keys() != ids
                or any(type(allocation[task.task_id]) is not int or
                       allocation[task.task_id] not in task.eligible_robots for task in tasks)):
            invalid += 1
            continue
        vectors.setdefault(tuple(allocation[task.task_id] for task in tasks), None)
    return vectors, invalid


def label_job(job):
    item, teacher = job
    row = comparison.layout_key(item)
    try:
        allocations, invalid = teacher_allocations(item, teacher)
        evaluated = []
        calls = 0
        if allocations:
            workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG)
            decoder = HilbertSequenceDecoder(workspace)
            for owners in allocations:
                state = evaluate_ownership(workspace, np.asarray(owners, dtype=np.int64), decoder=decoder)
                evaluated.append(dict(owners=owners, status=state.status.value,
                                      **({"cmax_s": state.value} if state.feasible else {})))
            calls = workspace.evaluations
        row.update(candidates=EXPERIMENT.json_text(evaluated), native_evaluations=calls, invalid_allocations=invalid)
    except Exception as error:
        row["error"] = repr(error)
    return row


def saved_labels(items):
    by_id = {item["name"]: item for item in items}
    return {row["layout_id"]: row for row in EXPERIMENT.read_rows("tcp_labels", directory=OUTPUT)
            if not row["error"] and row["candidates"] and row["layout_id"] in by_id
            and comparison.matching_layout(row, by_id[row["layout_id"]])}


def collect(items, teachers, workers):
    completed = saved_labels(items)
    pending = [(item, teachers[item["name"]]) for item in items if item["name"] not in completed]
    print("HG_TSD_LABELS_START", len(completed), "saved", len(pending), "pending", flush=True)

    def save(row):
        EXPERIMENT.append_row("tcp_labels", row, directory=OUTPUT, fieldnames=LABEL_FIELDS, allow_shards=True)
        if not row.get("error"):
            completed[row["layout_id"]] = row
        if row.get("error") or len(completed) % 100 == 0:
            print("HG_TSD_LABELS_SAVED", f"{len(completed)}/{len(items)}", row["layout_id"], row.get("error", ""),
                  flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, pipeline.base.worker_init, label_job, save)
    return completed


def label_targets(items, rows):
    targets, ranks, outcomes = {}, {}, Counter()
    for item in items:
        name = item["name"]
        candidates = json.loads(rows[name]["candidates"])
        outcomes.update(candidate["status"] for candidate in candidates)
        scores = {tuple(candidate["owners"]): comparison.number(candidate["cmax_s"], positive=True)
                  for candidate in candidates if candidate["status"] == "FEASIBLE"}
        if not scores:
            continue
        ranked, pairs = rank.rank_scored_assignments(scores)
        assigned = {task.task_id: robot for task, robot in zip(item["taskset"].tasks, ranked[0], strict=True)}
        targets[name] = {"solution": EXPERIMENT.json_text(dict(assignments=assigned))}
        ranks[name] = ranked, pairs
    totals = dict(layouts=len(items), usable_layouts=len(targets), no_feasible_layouts=len(items) - len(targets),
                  native_evaluations=sum(int(row["native_evaluations"]) for row in rows.values()),
                  invalid_allocations=sum(int(row["invalid_allocations"]) for row in rows.values()),
                  ranked_pairs=sum(len(pairs) for _, pairs in ranks.values()), outcomes=dict(outcomes))
    return targets, ranks, totals


def train(items, rows, reference, workers, train_threads):
    if len(rows) != len(items):
        raise ValueError(f"Only {len(rows)}/{len(items)} TRAIN layouts have completed HG-TSD evaluations")
    started = time.perf_counter()
    targets, ranks, totals = label_targets(items, rows)
    by_id = {item["name"]: item for item in items}
    held = [by_id[name] for name in reference["held_train_layouts"] if name in targets]
    training = [by_id[name] for name in reference["training_layouts"] if name in targets]
    totals.update(train_layouts=len(training), held_layouts=len(held),
                  train_rank_pairs=sum(len(ranks[item["name"]][1]) for item in training),
                  held_rank_pairs=sum(len(ranks[item["name"]][1]) for item in held))
    print("HG_TSD_TRAIN_LABELS", EXPERIMENT.json_text(totals), flush=True)
    if not held or not training or not totals["train_rank_pairs"]:
        raise ValueError("HG-TSD needs usable train/holdout labels and training ranking pairs")
    settings = {key: reference[key] for key in (
        "teacher", "epochs", "seed", "learning_rate", "batch_size", "spatial_weight", "rank_weight", "normalization",
    )}
    settings.update(objective="hg_tsd_rank", training_layouts=[item["name"] for item in training],
                    held_train_layouts=[item["name"] for item in held])
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2, settings) if MODEL.exists() else None
    if checkpoint is None or len(checkpoint["history"]) < settings["epochs"]:
        training_graphs, held_graphs, timing = pipeline._assignment_training_examples(
            held + training, settings, workers, train_threads, started, teachers=targets)
        data = (rank.add_rank_targets(training, training_graphs, ranks),
                rank.add_rank_targets(held, held_graphs, ranks), timing)
        checkpoint = rank.fit_model(data, settings, totals, MODEL, checkpoint)
    rank.write_history(checkpoint, directory=OUTPUT)
    print("HG_TSD_TRAIN_COMPLETE", len(checkpoint["history"]), "selected_epoch", checkpoint["selected_epoch"],
          MODEL, flush=True)


def validation_job(item):
    row = dict(split="validation", **comparison.layout_key(item), gat_layers=2, seed=pipeline.SEED,
               evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id)
    try:
        model = pipeline._ASSIGNMENT_MODEL
        workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=model.normalization)
        initial = initialize_assignment(workspace, pipeline.SEED, model, sequence_decoder=HilbertSequenceDecoder)
        metrics, _ = pipeline._assignment_vns_result(workspace, initial, VNS6, "GNN-Init + VNS-6 + TCP",
                                                      collect_tcp=True)
        row.update(metrics)
    except Exception as error:
        row["error"] = repr(error)
    return row


def validate(items, workers):
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2)
    if checkpoint["settings"].get("objective") != "hg_tsd_rank" or len(checkpoint["history"]) != rank.EPOCHS:
        raise ValueError("VALIDATION requires the completed 24-epoch HG-TSD Rank model")
    complete = set(rank.read_validation(items, directory=OUTPUT))
    pending = [item for item in items if item["name"] not in complete]
    environment = pipeline.base.resource_info(workers)
    environment["workers"] = min(pipeline.base.worker_count(environment), len(pending))
    runtime = EXPERIMENT.json_text(environment)

    def save(row):
        row["runtime_environment"] = runtime
        EXPERIMENT.append_row("validation", row, directory=OUTPUT, fieldnames=rank.VALIDATION_FIELDS, allow_shards=True)
        if not row.get("error"):
            complete.add(row["layout_id"])
        print("HG_TSD_VALIDATION_SAVED", f"{len(complete)}/{len(items)}", row["layout_id"],
              row.get("initial_cmax_s"), row.get("final_cmax_s"), row.get("error", ""), flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, pipeline._assignment_worker_init,
                                  validation_job, save, initargs=(MODEL,))
    return len(complete) == len(items)


def saved_wag(items):
    rows = wag.validation_records(items)
    metadata_path = wag.OUTPUT / "summary.json"
    origin = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    legacy_ok = (str(origin.get("dataset", "")).replace("\\", "/") == "data/weld_layout/scale1000_0p5m/validation.jsonl"
                 and origin.get("scheduler") == pipeline.SCOPE.reference_scheduler_policy_id
                 and origin.get("scope") == pipeline.SCOPE.scope_id
                 and origin.get("scientific_configuration") == pipeline.CONFIG.configuration_id
                 and origin.get("seed") == pipeline.SEED and origin.get("wag_settings") == asdict(wag.SETTINGS)
                 and origin.get("init_mode") == "original" and origin.get("certify") is False
                 and origin.get("initialization_only") is False)
    return {name: dict(
        initial_cmax_s=float(row["initial_cmax_s"]) if row["initial_feasible"] == "1" else None,
        final_cmax_s=float(row["final_cmax_s"]) if row["final_feasible"] == "1" else None,
        **{key: float(row[key]) for key in comparison.TIMES},
        runtime_environment=row.get("runtime_environment", ""),
    ) for name, row in rows.items()
        if int(row["iterations"]) == wag.SETTINGS.imax and (row.get("parameters") or legacy_ok)}


def saved_baselines(items):
    groups = {"原始 GNN+VNS-6": comparison.read_gnn(items), "Cmax-Rank GNN+VNS-6": rank.read_validation(items),
              "HGA-Revised-K5": comparison.read_hga(items)}
    if any(len(rows) != len(items) for rows in groups.values()):
        sizes = {name: len(rows) for name, rows in groups.items()}
        raise ValueError(f"Incomplete VALIDATION history: {sizes}, expected {len(items)} per method")
    wag_rows = saved_wag(items)
    if wag_rows:
        groups["WAG+VNS"] = wag_rows
    return groups


def update_readme(lines):
    path = pipeline.ROOT / "README.md"
    previous = path.read_text(encoding="utf-8")
    heading = "## HG-TSD Rank GNN 的 0.5 m 验证结果"
    block = "\n".join((heading, "", *lines))
    start = previous.find("\n" + heading + "\n")
    if start < 0:
        updated = previous.rstrip() + "\n\n" + block + "\n"
    else:
        end = previous.find("\n## ", start + len(heading) + 1)
        suffix = "\n" if end < 0 else "\n" + previous[end:]
        updated = previous[:start + 1] + block + suffix
    if updated != previous:
        EXPERIMENT.write_text(path, updated)


def summarize(items, historical):
    new = rank.read_validation(items, directory=OUTPUT)
    names = sorted(new)
    if not names:
        raise ValueError("No completed HG-TSD VALIDATION rows")
    groups = {NAME: new, **historical}
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2)
    totals = checkpoint["rank_data"]
    best = checkpoint["selected_epoch"]
    selected = checkpoint["history"][best - 1]
    lines = ["# HG-TSD Rank GNN", "", f"完成 {len(names)}/{len(items)} 组 VALIDATION。Cmax 和用时均以秒计。", "",
             f"TRAIN 实际 TCP 评价 {totals['native_evaluations']:,} 次。"
             f"可行分配 {totals['outcomes'].get('FEASIBLE', 0):,} 个，"
             f"{totals['usable_layouts']:,} 组有有效监督，{totals['no_feasible_layouts']:,} 组没有可行标签。",
             f"梯度训练 {totals['train_layouts']:,} 组、{totals['train_rank_pairs']:,} 个排序对。"
             f"内部留出 {totals['held_layouts']:,} 组、{totals['held_rank_pairs']:,} 个排序对。",
             f"完成 {len(checkpoint['history'])} 轮。第 {best} 轮留出总损失最低，为 {selected['held_total_loss']:.6f}。"]
    notes = []
    for phase, title in (("initial", "初始化"), ("final", "最终调度")):
        field = f"{phase}_cmax_s"
        means = {}
        lines.extend(["", f"## {title}", "", "| 方法 | 可行数／已配对（可行率） | Cmax 均值／中位数 |",
                      "|---|---:|---:|"])
        for method, rows in groups.items():
            common = sorted(set(names) & rows.keys())
            values = [rows[name][field] for name in common if rows[name][field] is not None]
            means[method] = mean(values) if values else None
            lines.append(f"| {method} | {len(values)}／{len(common)}（{len(values) / len(common):.2%}） | "
                         f"{comparison.mean_median(values)} |" if common else f"| {method} | — | — |")
        lines.extend(["", "| 新方法对照 | 共同可行 | 胜／平／负 | 平均配对差（新方法减对照） |",
                      "|---|---:|---:|---:|"])
        for method, rows in historical.items():
            common = set(names) & rows.keys()
            stats = comparison.paired_stats(new, rows, common, phase)
            lines.append(f"| {method} | {stats['both']} | {stats['wins']}／{stats['ties']}／{stats['losses']} | "
                         f"{comparison.fmt(stats['mean_gap'])} |")
            if method == "HGA-Revised-K5":
                value, target = means[NAME], means[method]
                reached = value is not None and target is not None and value < target and stats["wins"] > stats["losses"]
                notes.append(f"{title}平均 Cmax 为 {comparison.fmt(value)} 秒，HGA 为 {comparison.fmt(target)} 秒。"
                             f"共同可行时胜／平／负为 {stats['wins']}／{stats['ties']}／{stats['losses']}，"
                             f"{'达到' if reached else '未达到'}均值更低且胜多于负的目标。")

    lines.extend(["", "## 平均运行时间", "", "| 方法 | 初始化 | 搜索 | 总计 |", "|---|---:|---:|---:|"])
    for method, rows in groups.items():
        common = sorted(set(names) & rows.keys())
        timing = [comparison.fmt(mean(rows[n][key] for n in common) if common else None) for key in comparison.TIMES]
        lines.append(f"| {method} | " + " | ".join(timing) + " |")
    lines.extend(["", "GNN 使用 1000 轮 VNS-6；HGA 使用完整 K5 预算。"])
    if "WAG+VNS" in historical:
        lines.append(f"WAG 历史记录核对为原始初始化和 {wag.SETTINGS.imax} 轮 WAG 搜索，"
                     "用于共同排样上的整体性能对照。")
    else:
        lines.append("当前找不到配置和预算均可核对的 WAG 记录。")
    for method, rows in groups.items():
        profile = comparison.timing_profiles(rows[name] for name in names if name in rows)
        details = [f"{host or '未知主机'} / {cpu or '未知 CPU'} / {workers} 进程 × {threads} 线程（{count} 组）"
                   for (host, cpu, workers, threads), count in profile.items()]
        lines.append(f"- {method} {'；'.join(details)}。")
    if len(names) == len(items):
        lines.extend(["", "## 结论", "", *notes])
    EXPERIMENT.write_text(OUTPUT / "summary.md", "\n".join(lines) + "\n")
    if len(names) == len(items):
        update_readme([*notes, f"逐例数据和完整汇总位于 `experiments/{STEM}/`。"])
    print("HG_TSD_SUMMARY", f"{len(names)}/{len(items)}", OUTPUT / "summary.md", flush=True)
    return 0 if len(names) == len(items) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("status", "labels", "train", "validate", "summary", "all"), required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--train-threads", type=int, default=4)
    args = parser.parse_args()
    if args.stage in ("status", "summary", "all"):
        validation_items = pipeline.validation_inputs()
        historical = saved_baselines(validation_items)
    if args.stage in ("status", "labels", "train", "all"):
        items, teachers, reference = training_inputs()
        rows = collect(items, teachers, args.workers) if args.stage in ("labels", "all") else saved_labels(items)
        if args.stage == "status":
            print("HG_TSD_STATUS", "labels", len(rows), "validation", len(rank.read_validation(validation_items, directory=OUTPUT)),
                  "compared_histories", {key: len(rows) for key, rows in historical.items()}, flush=True)
            return 0
        if len(rows) != len(items):
            print("HG_TSD_LABELS_INCOMPLETE", f"{len(rows)}/{len(items)}", flush=True)
            return 1
        if args.stage == "labels":
            print("HG_TSD_LABELS", EXPERIMENT.json_text(label_targets(items, rows)[2]), flush=True)
            return 0
        del teachers
        train(items, rows, reference, args.workers, args.train_threads)
        if args.stage == "train":
            return 0
    if args.stage == "validate":
        return 0 if validate(pipeline.validation_inputs(), args.workers) else 1
    if args.stage == "all" and not validate(validation_items, args.workers):
        return 1
    return summarize(validation_items, historical)


if __name__ == "__main__":
    raise SystemExit(main())

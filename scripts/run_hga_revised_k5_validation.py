"""Run HGA-Revised-K5 on VALIDATION and compare with the saved GAT-2+VNS-6."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from statistics import mean, median

import run_hga_k2_0p5m_train as pipeline
import run_hga_tcp_candidate_cap_2_validation_100 as base
import run_fixed_taskset_experiment as experiment
from mrta_baselines import hga


OUTPUT = pipeline.ROOT / "experiments/hga_revised_k5_validation"
GNN_RESULTS = pipeline.K5_VALIDATION / "validation.csv"
CONFIG, SCOPE, SEED = pipeline.CONFIG, pipeline.SCOPE, pipeline.SEED
K5_SETTINGS = base.SETTINGS
K5_BATCH = 5
LAYOUT_COUNT = 500
KEYS = ("layout_id", "geometry_seed", "atomic_task_count")
QUALITY = ("initial_feasible", "initial_cmax_s", "final_feasible", "final_cmax_s")
TIMES = ("initialization_s", "search_s", "total_s")
RESULT_FIELDS = (*KEYS, *QUALITY, "initial_feasible_population", *TIMES,
                 "iterations", "termination_reason", "initialization_native_evaluations",
                 "search_native_evaluations", "runtime_environment", "error")
PAIR_METRICS = (*QUALITY, *TIMES, "runtime_environment")


def layout_key(item):
    return dict(layout_id=item["name"], geometry_seed=item["geometry_seed"], atomic_task_count=item["atoms"])


def matching_layout(row, item):
    return all(str(row[key]) == str(value) for key, value in layout_key(item).items())


def read_gnn(items):
    by_id = {item["name"]: item for item in items}
    completed = {}
    csv.field_size_limit(experiment.LIMIT)
    with GNN_RESULTS.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            if row.get("error"):
                continue
            name = row["layout_id"]
            if (name in completed or name not in by_id or not matching_layout(row, by_id[name])
                    or row["split"] != "validation" or row["gat_layers"] != "2"
                    or row["method"] != "GNN-Init + VNS-6 + TCP"
                    or row["evaluation_policy"] != SCOPE.reference_scheduler_policy_id):
                raise ValueError(f"Unexpected saved GNN validation row: {name}")
            result = {key: row[key] for key in (*KEYS, "initial_status", "final_status", "runtime_environment")}
            for phase in ("initial", "final"):
                feasible = row[f"{phase}_status"] == "FEASIBLE"
                result[f"{phase}_feasible"] = int(feasible)
                result[f"{phase}_cmax_s"] = number(row[f"{phase}_cmax_s"], positive=True) if feasible else None
            result.update(zip(TIMES, (number(row[field]) for field in ("initialization_s", "vns_s", "total_s"))))
            completed[name] = result
    if completed.keys() != by_id.keys():
        raise ValueError(f"{GNN_RESULTS}: found {len(completed)}/{len(items)} complete matching GNN rows")
    return completed


def number(value, *, positive=False):
    result = float(value)
    if not math.isfinite(result) or result < 0 or (positive and result == 0):
        raise ValueError(f"Invalid recorded value: {value!r}")
    return result


def solve_layout(item):
    row = layout_key(item)
    try:
        taskset = item["taskset"]
        solved = hga.run_adapted_hga(
            taskset.parents, CONFIG, K5_SETTINGS, seed=SEED, time_limit=math.inf,
            scope=SCOPE, checkpoints=(), certify=False, fixed_taskset=taskset,
            init_mode="revised", revised_schedule_batch_size=K5_BATCH,
        )
        diagnostics = solved.tcp_diagnostics
        initial_calls = diagnostics["initialization"]["native_evaluations"]
        search_calls = diagnostics["search"]["native_evaluations"]
        row.update(iterations=solved.iterations, termination_reason=solved.termination_reason,
                   initialization_native_evaluations=initial_calls, search_native_evaluations=search_calls)
        if (solved.method_id != hga.REVISED_K5_METHOD_ID or solved.certifier_calls
                or solved.termination_reason != "ITERATION_LIMIT"
                or solved.iterations != K5_SETTINGS.max_iterations
                or initial_calls != solved.initial_reference_calls
                or search_calls != K5_SETTINGS.max_iterations // K5_BATCH
                or initial_calls + search_calls != solved.reference_calls):
            raise RuntimeError("K5 returned an incomplete budget or inconsistent native evaluation counts")
        initial = solved.initial_candidate.schedule if solved.initial_candidate is not None else None
        final = solved.schedule
        row.update(initial_feasible=int(initial is not None), final_feasible=int(final is not None),
                   initial_cmax_s=number(initial.cmax, positive=True) if initial is not None else None,
                   final_cmax_s=number(final.cmax, positive=True) if final is not None else None,
                   initial_feasible_population=diagnostics["initial_feasible_population"],
                   initialization_s=number(solved.initialization_time), search_s=number(solved.search_time),
                   total_s=number(solved.actual_runtime), error="")
    except Exception as error:
        row["error"] = repr(error)
    return row


def read_hga(items):
    by_id = {item["name"]: item for item in items}
    completed = {}
    for row in experiment.read_rows("results", directory=OUTPUT):
        name = row["layout_id"]
        if (name not in by_id or not matching_layout(row, by_id[name])):
            raise ValueError(f"Saved HGA row differs from VALIDATION: {name}")
        if (row["error"] or row["iterations"] != str(K5_SETTINGS.max_iterations)
                or row["search_native_evaluations"] != str(K5_SETTINGS.max_iterations // K5_BATCH)
                or row["termination_reason"] != "ITERATION_LIMIT"):
            continue
        for phase in ("initial", "final"):
            feasible = int(row[f"{phase}_feasible"])
            row[f"{phase}_feasible"] = feasible
            row[f"{phase}_cmax_s"] = number(row[f"{phase}_cmax_s"], positive=True) if feasible else None
        for field in TIMES:
            row[field] = number(row[field])
        completed[name] = row
    return completed


def run_pending(pending, completed, workers):
    if not pending:
        return
    environment = base.resource_info(workers)
    workers = min(base.worker_count(environment), len(pending))
    environment["workers"] = workers
    print("K5_VALIDATION_START", f"completed={len(completed)}", f"pending={len(pending)}",
          experiment.json_text(environment), flush=True)
    env_text = experiment.json_text(environment)
    with ProcessPoolExecutor(max_workers=workers, initializer=base.worker_init) as pool:
        jobs = [pool.submit(solve_layout, item) for item in pending]
        try:
            for future in as_completed(jobs):
                row = future.result()
                row["runtime_environment"] = env_text
                experiment.append_row("results", row, directory=OUTPUT, fieldnames=RESULT_FIELDS)
                if not row["error"]:
                    completed[row["layout_id"]] = row
                print("K5_VALIDATION_SAVED", f"{len(completed)}/{LAYOUT_COUNT}", row["layout_id"],
                      row.get("final_cmax_s"), row["error"], flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def write_pairs(gnn, revised, names):
    fields = (*KEYS, "gnn_initial_status", "gnn_final_status",
              *(f"{method}_{key}" for method in ("gnn", "hga") for key in PAIR_METRICS))
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for name in names:
        a, b = gnn[name], revised[name]
        row = {key: a[key] for key in KEYS}
        row.update(gnn_initial_status=a["initial_status"], gnn_final_status=a["final_status"])
        for method, result in (("gnn", a), ("hga", b)):
            row.update({f"{method}_{key}": result[key] for key in PAIR_METRICS})
        writer.writerow(row)
    experiment.write_text(OUTPUT / "paired_comparison.csv", buffer.getvalue())


def paired_stats(gnn, revised, names, phase):
    field = f"{phase}_cmax_s"
    comparisons = [(gnn[name][field], revised[name][field]) for name in names]
    gaps = [a - b for a, b in comparisons if a is not None and b is not None]
    wins = sum(gap < -1e-8 for gap in gaps)
    ties = sum(abs(gap) <= 1e-8 for gap in gaps)
    return dict(both=len(gaps), wins=wins, ties=ties, losses=len(gaps) - wins - ties,
                gnn_only=sum(a is not None and b is None for a, b in comparisons),
                hga_only=sum(a is None and b is not None for a, b in comparisons),
                mean_gap=mean(gaps) if gaps else None)


def timing_profiles(rows):
    profiles = Counter()
    for row in rows:
        env = json.loads(row["runtime_environment"] or "{}")
        profiles[(env.get("hostname"), (env.get("cpu_model") or "").strip() or None,
                  env.get("workers"), env.get("threads_per_worker"))] += 1
    return profiles


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def mean_median(values):
    return f"{fmt(mean(values))} / {fmt(median(values))}" if values else "—"


def write_summary(gnn, revised, names, expected):
    total = len(names)
    lines = ["# HGA-Revised-K5 与 GNN+VNS-6 的 0.5 m VALIDATION 对比", "",
             f"已配对 {total}/{expected} 组。以下统计使用已配对的排样。Cmax 和耗时单位均为秒。",
             "GNN 耗时直接读取原验证结果。HGA 每组完成 200,000 次有效子代构造和 40,000 次搜索调度评价。"]
    if total < expected:
        lines.append("本报告为中期结果，完整结论将在全部排样配对后生成。")
    comparisons = {}
    for phase, title in (("initial", "初始化质量"), ("final", "最终调度质量")):
        lines.extend(["", f"## {title}", "", "| 方法 | 可行数 | 可行率 | 可行 Cmax 均值 / 中位数 |",
                      "|---|---:|---:|---:|"])
        for method, rows in (("GNN", gnn), ("HGA-Revised-K5", revised)):
            values = [rows[name][f"{phase}_cmax_s"] for name in names if rows[name][f"{phase}_feasible"]]
            rate = f"{len(values) / total:.2%}" if total else "—"
            lines.append(f"| {method} | {len(values)}/{total} | {rate} | {mean_median(values)} |")
        stats = comparisons[phase] = paired_stats(gnn, revised, names, phase)
        lines.extend(["", f"双方均可行 {stats['both']} 组，GNN 胜／平／负为 "
                      f"{stats['wins']}／{stats['ties']}／{stats['losses']}。"
                      f"仅 GNN 可行 {stats['gnn_only']} 组，仅 HGA 可行 {stats['hga_only']} 组。"
                      f"双方可行时，GNN 减 HGA 的平均 Cmax 差为 {fmt(stats['mean_gap'])} 秒。"])
    lines.extend(["", "## 从各自初始方案到最终方案", "",
                  "| 方法 | 初末均可行 | Cmax 降幅均值 / 中位数（秒） | 逐组相对降幅均值 / 中位数（%） | 初始失败后恢复 |",
                  "|---|---:|---:|---:|---:|"])
    for method, rows in (("GNN+VNS-6", gnn), ("HGA-Revised-K5", revised)):
        pairs = [(rows[name]["initial_cmax_s"], rows[name]["final_cmax_s"]) for name in names]
        usable = [(a, b) for a, b in pairs if a is not None and b is not None]
        restored = sum(a is None and b is not None for a, b in pairs)
        lines.append(f"| {method} | {len(usable)} | {mean_median([a - b for a, b in usable])} | "
                     f"{mean_median([100 * (a - b) / a for a, b in usable])} | {restored} |")

    lines.extend(["", "## 运行时间", "", "| 方法 | 初始化均值 / 中位数 | 搜索均值 / 中位数 | 总计均值 / 中位数 |",
                  "|---|---:|---:|---:|"])
    profiles = []
    for method, rows in (("GNN+VNS-6", gnn), ("HGA-Revised-K5", revised)):
        lines.append(f"| {method} | " + " | ".join(mean_median([rows[name][field] for name in names])
                                                 for field in TIMES) + " |")
        profiles.append(timing_profiles(rows[name] for name in names))
    lines.extend(["", "| 方法 | 主机 | CPU | 进程数 | 每进程线程数 | 排样数 |", "|---|---|---|---:|---:|---:|"])
    for method, profile in zip(("GNN+VNS-6", "HGA-Revised-K5"), profiles):
        for (host, cpu, workers, threads), count in profile.items():
            lines.append(f"| {method} | {host or '未记录'} | {cpu or '未记录'} | "
                         f"{workers or '未记录'} | {threads or '未记录'} | {count} |")
    hardware_matches = (len(profiles[0]) == len(profiles[1]) == 1
                        and profiles[0].keys() == profiles[1].keys() and all(next(iter(profiles[0]))))
    lines.extend(["", "已核对双方主机、CPU、进程数和线程数一致，可直接比较记录的运行时间。"
                  if hardware_matches else "运行环境有差异或记录不足。耗时仅作为实测描述。"])

    if total == expected:
        lines.extend(["", "## 结论", ""])
        initial = comparisons["initial"]
        lines.append(f"初始化阶段仅 HGA 可行 {initial['hga_only']} 组，仅 GNN 可行 {initial['gnn_only']} 组。"
                     f"双方初始可行时，GNN 比 HGA 少用焊接完工时间的有 {initial['wins']} 组，"
                     f"耗时更长的有 {initial['losses']} 组。")
        aligned = [name for name in names if all(rows[name][phase] is not None for rows in (gnn, revised)
                                               for phase in ("initial_cmax_s", "final_cmax_s"))]
        if aligned:
            initial_gap = mean(gnn[name]["initial_cmax_s"] - revised[name]["initial_cmax_s"] for name in aligned)
            final_gap = mean(gnn[name]["final_cmax_s"] - revised[name]["final_cmax_s"] for name in aligned)
            gain_gap = final_gap - initial_gap
            lines.append(f"在初末都可行的 {len(aligned)} 组上，GNN 减 HGA 的平均差距由初始化的 "
                         f"{initial_gap:+.2f} 秒变为最终的 {final_gap:+.2f} 秒。"
                         f"HGA 的平均搜索降幅减去 GNN 的平均搜索降幅为 {gain_gap:+.2f} 秒。")
            if final_gap > 1e-8:
                if initial_gap <= 1e-8:
                    lines.append("GNN 初始 Cmax 均值达到 HGA 水平，最终差距在搜索阶段形成。")
                elif gain_gap <= 1e-8:
                    lines.append("最终差距主要来自初始化。GNN 的搜索缩小或维持了已有差距。")
                elif initial_gap > gain_gap:
                    lines.append("初始化差距贡献较大，搜索阶段的改进差距进一步扩大了最终差距。")
                else:
                    lines.append("GNN 初始 Cmax 已有劣势，搜索阶段的改进差距对最终差距的贡献至少同等大。")
            else:
                lines.append("双方初末均可行的排样上，GNN 最终平均 Cmax 达到或优于 HGA 水平。")
            lines.append("以上归因描述本次两条流程的实际差距。搜索算子在相同初始解上的独立效果仍无法由这组配对确定。")
        final = comparisons["final"]
        gnn_time = mean(gnn[name]["total_s"] for name in names)
        hga_time = mean(revised[name]["total_s"] for name in names)
        lines.append(f"最终双方可行的排样上，GNN 胜／平／负为 {final['wins']}／{final['ties']}／{final['losses']}。"
                     f"最终 Cmax 的平均配对差（GNN 减 HGA）为 {fmt(final['mean_gap'])} 秒。"
                     f"GNN 和 HGA 的平均总耗时分别为 {gnn_time:.2f} 秒和 {hga_time:.2f} 秒。")
    experiment.write_text(OUTPUT / "summary.md", "\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--summary-only", action="store_true", help="use saved rows without running HGA")
    args = parser.parse_args()
    items = pipeline.load_inputs(pipeline.VALIDATION, LAYOUT_COUNT)
    gnn = read_gnn(items)
    completed = read_hga(items)
    pending = [item for item in items if item["name"] not in completed]
    if not args.summary_only:
        run_pending(pending, completed, args.workers)
    if completed:
        names = sorted(completed)
        write_pairs(gnn, completed, names)
        write_summary(gnn, completed, names, len(items))
    print("K5_VALIDATION_COMPLETE", f"{len(completed)}/{len(items)}", OUTPUT, flush=True)
    return 0 if len(completed) == len(items) else 1


if __name__ == "__main__":
    raise SystemExit(main())

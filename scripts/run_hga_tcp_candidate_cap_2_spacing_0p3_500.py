"""500 paired 0.3m layouts: saved offspring-only HGA versus VND TCP cap=2."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from dataclasses import asdict
import csv
import io
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import run_hga_tcp_candidate_cap_2_validation_100 as base

CONFIG, SCOPE, SEED = base.CONFIG, base.SCOPE, base.SEED
SETTINGS = base.K2_SETTINGS
RESULTS = ROOT / "results/tcp_event_v1/hga_tcp_candidate_cap_2_spacing_0p3_500"
CSV_PATH = RESULTS / "results.csv"
SELECTION_PATH = RESULTS / "layout_selection.csv"
SUMMARY_PATH = RESULTS / "summary.md"
PHASES = base.PHASES
KINDS = (*base.OUTCOMES, "unclassified")
COUNTS = ("native_evaluations", *KINDS)
METHODS = ("HGA-original", "HGA-K2")
EXCLUDED = "scale_train_0930"
SELECTION_FIELDS = ("layout_id", "geometry_seed", "atomic_task_count", "size_stratum",
    "spacing_m", "history_matched", "history_source", "geometry_seed_source", "reused_k2")
FIELDS = ("layout_id", "geometry_seed", "geometry_seed_source", "spacing_m",
    "atomic_task_count", "size_stratum", "method", "init_mode", "seed", "tcp_feedback",
    "vnd_tcp_candidate_cap", "parameters", "scientific_configuration",
    "scientific_parameters", "scope_id", "evaluation_policy", "result_source",
    "history_source", "legacy_search_diagnostics", "status", "iterations",
    "termination_reason", "runtime_s", "initialization_runtime_s", "search_runtime_s",
    "reference_calls", "vnd_native_candidate_evaluations",
    "initialization_feasible", "initialization_diagnostics_source",
    "initialization_diagnostic_runtime_s", "initialization_diagnostic_error",
    *(phase + "." + key for phase in PHASES for key in COUNTS),
    "final_feasible", "final_deadlock", "terminal_failure_reason", "native_cmax_s",
    "runtime_environment", "worker_peak_rss_mb", "error")


def read_csv(path):
    csv.field_size_limit(100_000_000)
    return list(csv.DictReader(io.StringIO(base.complete_lines(path))))


def write_csv(path, fields, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    base.write_text(path, stream.getvalue())


def row_key(row):
    return row["method"], row["layout_id"], int(row["seed"])


def phase_counts(detail):
    """An unrecorded residual is unclassified, never a guessed failure type."""
    if detail is None:
        return {key: "" for key in COUNTS}
    result = {key: int(detail[key]) for key in base.COUNTS}
    remaining = result["native_evaluations"] - sum(result[key] for key in base.COUNTS[1:])
    if min(result.values()) < 0 or remaining < 0:
        raise ValueError("negative or inconsistent TCP outcome counts")
    numeric = detail.get("numeric_failure")
    if numeric not in (None, ""):
        numeric = int(numeric)
        if not 0 <= numeric <= remaining:
            raise ValueError("inconsistent numeric_failure")
        result["numeric_failure"] = numeric
        result["unclassified"] = remaining - numeric
    else:
        result["numeric_failure"] = 0 if remaining == 0 else ""
        result["unclassified"] = remaining
    return result


def put_phase(row, phase, detail):
    row.update({phase + "." + key: value for key, value in phase_counts(detail).items()})


def initial_complete(row):
    try:
        values = [int(row["initialization." + key]) for key in COUNTS]
        return (row["initialization_feasible"] in (0, 1, "0", "1")
            and row["initialization_diagnostics_source"] not in ("", "pending")
            and not row.get("initialization_diagnostic_error")
            and min(values) >= 0 and sum(values[1:]) == values[0])
    except (KeyError, TypeError, ValueError):
        return False


def full_complete(row):
    try:
        method = row["method"]
        expected = base.SETTINGS if method == "HGA-original" else SETTINGS
        feedback = "offspring_only" if method == "HGA-original" else "vnd_cap_2"
        if (method not in METHODS or int(row["seed"]) != SEED or row["init_mode"] != "original"
            or float(row["spacing_m"]) != .3 or row["layout_id"] == EXCLUDED
            or not base.matching_parameters(row["parameters"], expected)
            or row["tcp_feedback"] != feedback
            or row["scientific_configuration"] != CONFIG.configuration_id
            or json.loads(row["scientific_parameters"]) != CONFIG.scientific_mapping()
            or row["scope_id"] != SCOPE.scope_id
            or row["evaluation_policy"] != SCOPE.reference_scheduler_policy_id
            or int(row["iterations"]) != 200000 or row["termination_reason"] != "ITERATION_LIMIT"
            or row["status"] not in ("FEASIBLE", "NO_FEASIBLE_AFTER_FULL_BUDGET")
            or row.get("error")):
            return False
        if method == "HGA-original":
            trace = json.loads(row["legacy_search_diagnostics"])
            if (int(row["vnd_native_candidate_evaluations"]) != 0
                or not any("no internal NATIVE" in text for text in trace)
                or int(row["search.native_evaluations"]) != 200000):
                return False
        elif int(row["vnd_tcp_candidate_cap"]) != 2:
            return False
        counts = [int(row["search." + key]) for key in COUNTS if row["search." + key] != ""]
        if min(counts) < 0 or sum(counts[1:]) != counts[0]:
            return False
        feasible = int(row["final_feasible"])
        if feasible != int(row["status"] == "FEASIBLE"):
            return False
        if not feasible and not row["terminal_failure_reason"]:
            return False
        times = [float(row[key]) for key in
                 ("runtime_s", "initialization_runtime_s", "search_runtime_s")]
        if not all(math.isfinite(value) and value >= 0 for value in times) or times[0] <= 0:
            return False
        return not feasible or (math.isfinite(float(row["native_cmax_s"]))
                               and float(row["native_cmax_s"]) > 0)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def common_row(item, method):
    return dict.fromkeys(FIELDS, "") | dict(
        layout_id=item["raw"]["layout_id"], geometry_seed=item["raw"]["geometry_seed"],
        geometry_seed_source="original_input", spacing_m=.3, atomic_task_count=item["atoms"],
        size_stratum=item["stratum"], method=method, init_mode="original", seed=SEED,
        tcp_feedback="offspring_only" if method == "HGA-original" else "vnd_cap_2",
        vnd_tcp_candidate_cap="None" if method == "HGA-original" else 2,
        parameters=base.json_text(asdict(base.SETTINGS if method == "HGA-original" else SETTINGS)),
        scientific_configuration=CONFIG.configuration_id,
        scientific_parameters=base.json_text(CONFIG.scientific_mapping()),
        scope_id=SCOPE.scope_id, evaluation_policy=SCOPE.reference_scheduler_policy_id,
        status="ERROR", iterations=0, termination_reason="ERROR")


def history_records():
    directory = ROOT / "results/tcp_event_v1/scale1000_baselines"
    history = {}
    for path in [directory / "hga.csv", *sorted(directory.glob("hga_[0-9][0-9][0-9].csv"))]:
        for saved in read_csv(path):
            old = base.legacy_row(saved, .3)
            if old is None:
                continue
            detail = json.loads(saved.get("diagnostic") or "{}")
            diag = detail.get("tcp_diagnostics") or {}
            # Select only records whose required phase statistics really exist.
            if diag.get("initialization") is None or diag.get("search") is None:
                continue
            if "initialization_feasible" not in diag:
                continue
            phase_counts(diag["initialization"])
            phase_counts(diag["search"])
            history.setdefault(base.identity(old), (old, saved, detail, path.relative_to(ROOT).as_posix()))
    return history


def existing_k2():
    rows = {}
    for saved in read_csv(base.CSV_PATH):
        if float(saved["spacing_m"]) == .3 and base.complete_row(saved):
            name = saved["layout_id"]
            if name in rows:
                raise ValueError("duplicate completed K2 layout: " + name)
            rows[name] = saved
    if len(rows) != 100:
        raise ValueError(f"need the 100 completed 0.3m K2 layouts, found {len(rows)}")
    return rows


def raw_items(path):
    records = {}
    for line in path.open(encoding="utf-8"):
        raw = json.loads(line)
        name = raw["layout_id"]
        if name in records or float(raw["spacing_m"]) != .3:
            raise ValueError("duplicate layout or non-0.3m input")
        records[name] = raw
    return records


def make_item(raw, stratum=0):
    parents = tuple(base.ParentWeld(p["parent_id"], tuple(p["start"]), tuple(p["end"]))
                    for p in raw["parents"])
    ts = base.generate_taskset(parents, CONFIG)
    return dict(raw=raw, taskset=ts, atoms=len(ts.tasks), stratum=stratum, spacing=.3)


def select_500(records, history, reused):
    """Keep the old 10/layer; sample 40 more uniformly from matched history."""
    if len(records) != 3000:
        raise ValueError("initial selection requires the original 3000 layouts")
    ranked = sorted((make_item(raw) for raw in records.values()),
                    key=lambda item: (item["atoms"], item["raw"]["layout_id"]))
    matched = {key: value[0] for key, value in history.items()}
    selected = []
    for layer in range(10):
        group = ranked[layer * 300:(layer + 1) * 300]
        for item in group:
            item["stratum"] = layer + 1
        retained = [item for item in group if item["raw"]["layout_id"] in reused]
        candidates = [item for item in group if item["raw"]["layout_id"] != EXCLUDED
            and base.matching_history(item, matched) is not None]
        names = {item["raw"]["layout_id"] for item in candidates}
        if len(retained) != 10 or any(item["raw"]["layout_id"] not in names for item in retained):
            raise ValueError(f"stratum {layer+1}: cannot retain all 10 matched completed K2 layouts")
        retained_names = {item["raw"]["layout_id"] for item in retained}
        remaining = [item for item in candidates if item["raw"]["layout_id"] not in retained_names]
        if len(remaining) < 40:
            raise ValueError(f"stratum {layer+1}: need 40 additional matched histories, have {len(remaining)}")
        added = [remaining[(2*k+1)*len(remaining)//80] for k in range(40)]
        chosen = sorted(retained + added, key=lambda item: (item["atoms"], item["raw"]["layout_id"]))
        for item in chosen:
            base.check_spacing(item["raw"], .3)
            name = item["raw"]["layout_id"]
            if name in reused:
                old = reused[name]
                if (int(old["geometry_seed"]) != item["raw"]["geometry_seed"]
                    or int(old["atomic_task_count"]) != item["atoms"]
                    or int(old["size_stratum"]) != layer+1):
                    raise ValueError("saved K2 differs from the original taskset: " + name)
        selected.extend(chosen)
    if len({item["raw"]["layout_id"] for item in selected}) != 500:
        raise ValueError("need 500 distinct layouts")
    return selected


def import_history(item, entry):
    old, saved, detail, source = entry
    diag = detail["tcp_diagnostics"]
    row = common_row(item, "HGA-original")
    row.update({key: value for key, value in old.items() if key in FIELDS})
    row.update(geometry_seed=item["raw"]["geometry_seed"], result_source="legacy_history",
        history_source=source, legacy_search_diagnostics=base.json_text(detail["search_diagnostics"]),
        parameters=saved["parameters"], status=saved["status"], iterations=200000,
        termination_reason="ITERATION_LIMIT", reference_calls=detail["search_accounting"]["reference_calls"],
        vnd_native_candidate_evaluations=0,
        initialization_feasible=int(diag["initialization_feasible"]),
        initialization_diagnostics_source="historical_tcp_diagnostics",
        runtime_environment=base.json_text(detail.get("runtime_context")),
        terminal_failure_reason="" if old["final_feasible"] else old["terminal_failure_reason"] or "unknown")
    put_phase(row, "initialization", diag["initialization"])
    put_phase(row, "search", diag["search"])
    if not full_complete(row) or not initial_complete(row):
        raise ValueError("incomplete matched historical result: " + row["layout_id"])
    return row


def import_k2(item, saved):
    row = common_row(item, "HGA-K2")
    row.update({key: value for key, value in saved.items() if key in FIELDS})
    row.update(result_source="reused_k2_100",
        history_source=base.CSV_PATH.relative_to(ROOT).as_posix(),
        initialization_diagnostics_source="pending")
    put_phase(row, "initialization", None)
    put_phase(row, "search", {key: saved["search." + key] for key in base.COUNTS})
    if not full_complete(row):
        raise ValueError("incomplete reused K2 result")
    return row


def load_results(items):
    expected = {item["raw"]["layout_id"]: item for item in items}
    completed, latest = {}, {}
    for row in read_csv(CSV_PATH):
        item = expected.get(row["layout_id"])
        if item is None or any(int(row[key]) != value for key, value in (
            ("geometry_seed", item["raw"]["geometry_seed"]), ("atomic_task_count", item["atoms"]),
            ("size_stratum", item["stratum"]))):
            raise ValueError("result differs from selected original layout")
        key = row_key(row)
        latest[key] = row
        if full_complete(row):
            previous = completed.get(key)
            if previous is None or initial_complete(row) or not initial_complete(previous):
                completed[key] = row
    return completed, latest


def prepare():
    if SELECTION_PATH.exists():
        selection = read_csv(SELECTION_PATH)
        records = raw_items(base.SOURCES[.3])
        items = []
        for row in selection:
            raw = records[row["layout_id"]]
            item = make_item(raw, int(row["size_stratum"]))
            if (raw["geometry_seed"] != int(row["geometry_seed"])
                or item["atoms"] != int(row["atomic_task_count"]) or row["history_matched"] != "1"):
                raise ValueError("selection metadata differs from input")
            base.check_spacing(raw, .3)
            items.append(item)
    else:
        history, reused = history_records(), existing_k2()
        items = select_500(raw_items(base.SOURCES[.3]), history, reused)
        results, selection = [], []
        for item in items:
            name = item["raw"]["layout_id"]
            entry = history[(.3, name, SEED)]
            old = import_history(item, entry)
            results.append(old)
            if name in reused:
                results.append(import_k2(item, reused[name]))
            selection.append(dict(layout_id=name, geometry_seed=item["raw"]["geometry_seed"],
                atomic_task_count=item["atoms"], size_stratum=item["stratum"], spacing_m=.3,
                history_matched=1, history_source=entry[3],
                geometry_seed_source=old["geometry_seed_source"], reused_k2=int(name in reused)))
        if CSV_PATH.exists() and CSV_PATH.stat().st_size:
            raise ValueError("results already exist without the saved layout selection")
        write_csv(SELECTION_PATH, SELECTION_FIELDS, selection)
        write_csv(CSV_PATH, FIELDS, results)
    if (len(items) != 500 or len({item["raw"]["layout_id"] for item in items}) != 500
        or Counter(item["stratum"] for item in items) != {k:50 for k in range(1,11)}
        or EXCLUDED in {item["raw"]["layout_id"] for item in items}):
        raise ValueError("need 500 distinct layouts, 50 per stratum, with existing exclusion")
    completed, _ = load_results(items)
    if sum(key[0] == "HGA-original" for key in completed) != 500:
        raise ValueError("not all 500 legacy pairs are complete")
    return items


def pending_jobs(items, completed, only_initialization=False):
    jobs = []
    for item in items:
        saved = completed.get(("HGA-K2", item["raw"]["layout_id"], SEED))
        if saved is None:
            if not only_initialization:
                jobs.append(dict(item=item, initialization_only=False, saved=None))
        elif not initial_complete(saved):
            jobs.append(dict(item=item, initialization_only=True, saved=saved))
    return jobs


def run_job(job, environment):
    item, init_only = job["item"], job["initialization_only"]
    row = dict(job["saved"]) if init_only else common_row(item, "HGA-K2")
    started = time.perf_counter()
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            result = base.run_adapted_hga(item["taskset"].parents, CONFIG, SETTINGS,
                seed=SEED, time_limit=math.inf, scope=SCOPE, checkpoints=(), certify=False,
                candidate_evaluator=base.priority_schedule, fixed_taskset=item["taskset"],
                init_mode="original", initialization_only=init_only)
        diag = result.tcp_diagnostics
        if result.certifier_calls or result.accounting["tcp_gi_candidate_evaluations"]:
            raise RuntimeError("unexpected certification or TCP-GI initialization")
        if result.accounting["vnd_native_candidate_evaluations"] > 2*result.accounting["vnd_unique_calls"]:
            raise RuntimeError("VND TCP candidate budget exceeded")
        if result.reference_calls != sum(diag[phase]["native_evaluations"] for phase in PHASES):
            raise RuntimeError("inconsistent phase accounting")
        if init_only:
            if result.iterations != 0 or result.termination_reason != "INITIALIZATION_ONLY":
                raise RuntimeError("initialization diagnostic unexpectedly entered GA")
            expected = int(row["reference_calls"]) - int(row["search.native_evaluations"])
            if int(diag["initialization"]["native_evaluations"]) != expected:
                raise RuntimeError("replayed initialization count differs from the saved full run")
            row.update(initialization_diagnostic_runtime_s=result.actual_runtime,
                initialization_diagnostics_source="initialization_only_rerun",
                initialization_diagnostic_error="")
            # Keep all original full-run times, search counters, final outcome and Cmax.
        else:
            feasible = bool(result.schedule is not None and result.schedule.feasible)
            terminal = diag.get("terminal_failure") or {}
            full = result.iterations == 200000 and result.termination_reason == "ITERATION_LIMIT"
            reason = "" if feasible else terminal.get("reason") or "unknown"
            row.update(result_source="new_k2", status=("FEASIBLE" if feasible else
                "NO_FEASIBLE_AFTER_FULL_BUDGET") if full else "INCOMPLETE",
                iterations=result.iterations, termination_reason=result.termination_reason,
                runtime_s=result.actual_runtime, initialization_runtime_s=result.initialization_time,
                search_runtime_s=result.search_time, reference_calls=result.reference_calls,
                vnd_native_candidate_evaluations=result.accounting["vnd_native_candidate_evaluations"],
                final_feasible=int(feasible), final_deadlock=int(not feasible and reason=="dispatch_deadlock"),
                terminal_failure_reason=reason, native_cmax_s=result.schedule.cmax if feasible else "",
                runtime_environment=base.json_text(environment),
                initialization_diagnostics_source="full_run")
            put_phase(row, "search", diag["search"])
            if not full_complete(row):
                raise RuntimeError("not a complete prescribed 200000-offspring experiment")
        row["initialization_feasible"] = int(diag["initialization_feasible"])
        put_phase(row, "initialization", diag["initialization"])
        if not initial_complete(row):
            raise RuntimeError("inconsistent initialization diagnostics")
    except Exception as error:
        if init_only:
            row["initialization_diagnostic_error"] = repr(error)
        else:
            row.update(status="ERROR", error=repr(error), iterations=0, termination_reason="ERROR",
                runtime_s=time.perf_counter()-started, final_feasible="", final_deadlock="", native_cmax_s="")
    row["worker_peak_rss_mb"] = base.peak_working_set_mb()
    return row


def pair_statistics(pairs):
    changes, old_costs, new_costs = [], [], []
    outcomes = Counter()
    better = worse = equal = 0
    for old, new in pairs:
        a, b = int(old["final_feasible"]), int(new["final_feasible"])
        outcomes["both" if a and b else "old_only" if a else "k2_only" if b else "neither"] += 1
        if a and b:
            before, after = float(old["native_cmax_s"]), float(new["native_cmax_s"])
            old_costs.append(before); new_costs.append(after)
            changes.append((after/before-1)*100.)
            if math.isclose(before, after, rel_tol=1.e-9, abs_tol=1.e-8):
                equal += 1
            elif after < before:
                better += 1
            else:
                worse += 1
    return dict(outcomes=outcomes, changes=changes, old_costs=old_costs, new_costs=new_costs,
                better=better, worse=worse, equal=equal)


def summarize(items):
    completed, latest = load_results(items)
    available = {method:[row for key,row in completed.items() if key[0]==method] for method in METHODS}
    pairs = [(completed[("HGA-original", item["raw"]["layout_id"], SEED)],
              completed[("HGA-K2", item["raw"]["layout_id"], SEED)]) for item in items
             if ("HGA-K2", item["raw"]["layout_id"], SEED) in completed]
    groups = {"HGA-original":[a for a,b in pairs], "HGA-K2":[b for a,b in pairs]}
    stats = pair_statistics(pairs)
    def fmt(value):
        return "未记录/无样本" if value is None else f"{value:.6f}"
    def two(values):
        return "未记录/无样本" if not values else f"{mean(values):.6f} / {median(values):.6f}"
    def fraction(a, n):
        return "未记录/无样本" if not n else f"{a}/{n} ({100.*a/n:.3f}%)"
    lines = ["# 0.3m：500组HGA-original与HGA-VND-K2配对实验", "",
        f"旧版完整历史 {len(available['HGA-original'])}/500；K2完整结果 {len(available['HGA-K2'])}/500；"
        f"已完成配对 {len(pairs)}/500。未完成和ERROR不计为算法失败。",
        "五张对照表只统计相同排样的已完成配对；尚未配对的旧版历史保留在CSV，待K2完成后自动纳入。",
        "样本来自原3000个0.3m排样，按当前原子任务数及layout_id排序为10层（每层300）；每层保留原10例K2，再从有完整匹配历史的剩余排样中均匀确定性选40例，共50例。排除scale_train_0930，不按Cmax、可行性或死锁挑选。",
        "两组均为original贪心初始化。旧版为完整子代一次TCP，K2为VND跨M1-M6、跨pass共享最多2次候选TCP；不是TCP-GI，也不是无限TCP-VND。",
        "初始化统计包含20个体构造、完整个体TCP评价及原有VND。复用100例的补诊断不进入GA，其耗时不计入原完整运行时间。",
        "历史geometry_seed缺失时由原始唯一layout_id关联恢复，来源保存在geometry_seed_source。",
        "结果CSV逐次追加并flush；初始化补诊断是同键更新。统计按(method,layout_id,seed)读取完整结果，不把同键更新计作额外完整实验。",
        "", "## 表1：初始化阶段", "",
        "|指标|HGA-original|HGA-K2|", "|---|---:|---:|"]
    init_groups = {method:[row for row in groups[method] if initial_complete(row)] for method in METHODS}
    lines.append("|有完整初始化分类的排样|"+ "|".join(str(len(init_groups[m]))+"/500" for m in METHODS)+"|")
    def phase_table(phase, table_groups):
        result = {}
        for method in METHODS:
            rows = table_groups[method]
            result[method] = {key:sum(int(row[phase+"."+key]) for row in rows
                              if row[phase+"."+key] not in ("", None)) for key in COUNTS}
        for label, key in (("TCP原生评价", "native_evaluations"), ("派工死锁", "dispatch_deadlock"),
                           ("初始TCP冲突", "initial_tcp_conflict"), ("可行评价", "feasible"),
                           ("数值异常（已记录）", "numeric_failure"), ("未分类", "unclassified")):
            cells = []
            for method in METHODS:
                counts = result[method]
                cells.append("未记录/无样本" if not table_groups[method] else
                    str(counts[key]) if key=="native_evaluations" else
                    fraction(counts[key], counts["native_evaluations"]))
            lines.append("|"+label+"|"+"|".join(cells)+"|")
    phase_table("initialization", init_groups)
    lines.append("|初始化可行排样|"+ "|".join(fraction(sum(int(r["initialization_feasible"]) for r in init_groups[m]),
                                                          len(init_groups[m])) for m in METHODS)+"|")
    lines += ["", "## 表2：搜索阶段", "", "|指标|HGA-original|HGA-K2|", "|---|---:|---:|"]
    phase_table("search", groups)
    lines += ["", "## 表3：最终可行性", "", "|指标|HGA-original|HGA-K2|", "|---|---:|---:|"]
    lines.append("|当前完整配对样本|"+ "|".join(str(len(groups[m]))+"/500" for m in METHODS)+"|")
    lines.append("|最终可行（按已完成排样）|"+ "|".join(fraction(sum(int(r["final_feasible"]) for r in groups[m]),len(groups[m])) for m in METHODS)+"|")
    for reason, label in (("dispatch_deadlock","终局派工死锁"),("initial_tcp_conflict","终局初始TCP冲突"),("other","其他/未知失败")):
        counts=[]
        for method in METHODS:
            failed=[r for r in groups[method] if not int(r["final_feasible"])]
            number=sum((r["terminal_failure_reason"]==reason) if reason!="other" else
                r["terminal_failure_reason"] not in ("dispatch_deadlock","initial_tcp_conflict") for r in failed)
            unknown=sum(r["terminal_failure_reason"] in ("", "unknown") for r in failed)
            counts.append(f"已记录{number}，另有{unknown}例原因未知，比例不确定" if reason!="other" and unknown
                          else fraction(number,len(groups[method])))
        lines.append("|"+label+"|"+"|".join(counts)+"|")
    outcomes=stats["outcomes"]
    lines += ["", f"完整配对中：两者均可行 {outcomes['both']}；仅旧版可行 {outcomes['old_only']}；"
        f"仅K2可行 {outcomes['k2_only']}；均失败 {outcomes['neither']}。",
        "终局原因只读terminal_failure；历史没有保存该字段时记unknown，绝不使用first_failure替代。",
        "", "## 表4：运行时间", "",
        f"以下只比较相同排样的 {len(pairs)} 对，单位秒；每格为均值 / 中位数。",
        "历史缺少可核验的硬件和资源竞争信息，旧时间含外层封装；K2为result.actual_runtime且每进程首例含冷JIT。时间与旧/K2比值仅为跨环境、计时口径参考，不能宣称严格同机加速。",
        "", "|时间|HGA-original|HGA-K2|", "|---|---:|---:|"]
    for label,key in (("总运行时间","runtime_s"),("初始化时间","initialization_runtime_s"),("搜索时间","search_runtime_s")):
        lines.append("|"+label+"|"+two([float(a[key]) for a,b in pairs])+"|"+two([float(b[key]) for a,b in pairs])+"|")
    speedups=[float(a["runtime_s"])/float(b["runtime_s"]) for a,b in pairs]
    improvements=[(1.-float(b["runtime_s"])/float(a["runtime_s"]))*100 for a,b in pairs]
    lines += ["", "参考旧/K2配对时间比（均值/中位）："+two(speedups)+"；逐排样时间改善百分比："+two(improvements)+"。",
        "", "## 表5：共同可行排样Cmax", "",
        f"Cmax只取两者均可行的 {len(stats['changes'])} 对；相同容差rel=1e-9、abs=1e-8秒。",
        "", "|指标|数值|", "|---|---:|",
        f"|K2更好 / 更差 / 基本相同|{stats['better']} / {stats['worse']} / {stats['equal']}|",
        "|K2更好的比例|"+fraction(stats["better"],len(stats["changes"]))+"|",
        "|旧版Cmax均值 / 中位(s)|"+two(stats["old_costs"])+"|",
        "|K2 Cmax均值 / 中位(s)|"+two(stats["new_costs"])+"|",
        "|逐排样相对变化均值 / 中位(%)|"+two(stats["changes"])+"|",
        "", "相对变化=(K2−旧版)/旧版×100%，负数更好；不对失败排样填Cmax。", "", "## 结论", ""]
    if len(pairs) < 500:
        lines.append("500组尚未完成，以上仅为已有配对的阶段性统计，不能据此给出500组的最终优劣结论。")
    else:
        old_rate=sum(int(a["final_feasible"]) for a,b in pairs)/500
        new_rate=sum(int(b["final_feasible"]) for a,b in pairs)/500
        old_dead=sum(int(a["search.dispatch_deadlock"]) for a,b in pairs)/sum(int(a["search.native_evaluations"]) for a,b in pairs)
        new_dead=sum(int(b["search.dispatch_deadlock"]) for a,b in pairs)/sum(int(b["search.native_evaluations"]) for a,b in pairs)
        lines.append(f"最终可行率：旧版{old_rate:.3%}，K2 {new_rate:.3%}；搜索派工死锁率：旧版{old_dead:.3%}，K2 {new_dead:.3%}。")
        lines.append("共同可行Cmax逐排样相对变化均值/中位(%)："+two(stats["changes"])+"。时间结论仅限跨环境参考，不能单凭候选死锁比例判断优化成功。")
        if new_rate < old_rate or (stats["changes"] and mean(stats["changes"]) > 0):
            lines.append("K2在最终可行率或共同可行Cmax均值上存在退化，不宜直接作为默认机制；作为有明确预算的对照变体保留原始结果。")
        else:
            lines.append("结果支持保留K2作为有明确预算的实验变体；同机速度优势仍缺少证据。搜索死锁比例及Cmax尾部变化应与最终可行率一并报告。")
    jobs=pending_jobs(items,completed)
    init_pending=sum(job["initialization_only"] for job in jobs)
    full_pending=len(jobs)-init_pending
    lines += ["", "## 剩余任务及参数", "",
        f"待补初始化诊断 {init_pending}；待运行新增完整K2 {full_pending}。不运行旧版、无限TCP-VND、TCP-GI或K=1。",
        f"ERROR/未完成完整结果 {sum(key not in completed for key in latest)}；"
        f"初始化诊断错误 {sum(bool(row.get('initialization_diagnostic_error')) for row in completed.values())}。",
        base.json_text(asdict(SETTINGS)),
        f"seed={SEED}；TCP_SCIENTIFIC_CONFIG_V1；TCP_SCOPE_V1；time_limit=inf；checkpoints=()；certify=False。",
        "默认最多40个单线程进程，实际并发受CPU分配、亲和性及可用内存限制。"]
    base.write_text(SUMMARY_PATH, "\n".join(lines)+"\n")
    return completed


def run_jobs(items, requested, only_initialization=False):
    completed = summarize(items)
    jobs = pending_jobs(items, completed, only_initialization)
    if not jobs:
        print("K2_500_NOTHING_PENDING", flush=True)
        return
    environment = base.resource_info(requested)
    peak=max((float(row["worker_peak_rss_mb"]) for row in completed.values()
              if row.get("worker_peak_rss_mb")),default=None)
    chosen=base.worker_count(environment,peak)
    print("K2_500_START",base.json_text(dict(jobs=len(jobs),workers=chosen,environment=environment)),flush=True)
    pending=deque(jobs);active={};stopping=False;pool_limit=chosen
    pool=ProcessPoolExecutor(max_workers=chosen,initializer=base.worker_init)
    base.repair_tail(CSV_PATH)
    try:
        while pending or active:
            try:
                while pending and len(active)<chosen:
                    job=pending.popleft()
                    active[pool.submit(run_job,job,dict(environment,workers_at_submission=chosen))]=job
                ready,_=wait(active,timeout=30.,return_when=FIRST_COMPLETED)
                if not ready:
                    print("K2_500_WAIT",len(active),"active",len(pending),"pending",flush=True)
                for future in ready:
                    job=active[future]
                    try:
                        row=future.result()
                    except Exception as error:
                        row=dict(job["saved"]) if job["initialization_only"] else common_row(job["item"],"HGA-K2")
                        row["initialization_diagnostic_error" if job["initialization_only"] else "error"]=repr(error)
                    if row_key(row)!=("HGA-K2",job["item"]["raw"]["layout_id"],SEED):
                        raise RuntimeError("worker returned another layout")
                    base.append_row("results",row,directory=RESULTS,fieldnames=FIELDS)
                    active.pop(future)
                    if row.get("worker_peak_rss_mb"):
                        peak=max(peak or 0.,float(row["worker_peak_rss_mb"]))
                        chosen=min(pool_limit,base.worker_count(environment,peak))
                    label = ("INIT_FEASIBLE" if row.get("initialization_feasible") in (1,"1") else
                             "INIT_NO_FEASIBLE") if job["initialization_only"] else row["status"]
                    print("K2_500_SAVED",row["layout_id"],"initialization" if job["initialization_only"] else "full",
                          label,row.get("initialization_diagnostic_error") or row.get("error") or "OK",flush=True)
                    summarize(items)
            except KeyboardInterrupt:
                stopping=True;pending.clear()
                for future in list(active):
                    if future.cancel():active.pop(future)
                print("K2_500_STOP: saving in-flight jobs; rerun to resume.",flush=True)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        completed=summarize(items)
    if stopping:
        return
    remaining=pending_jobs(items,completed,only_initialization)
    if remaining:
        raise RuntimeError(f"{len(remaining)} ERROR/incomplete cases remain; inspect CSV and resume")




def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("prepare","run","summary"),default="prepare")
    parser.add_argument("--workers",type=int,default=40)
    parser.add_argument("--initialization-only",action="store_true",
                        help="only fill missing initialization diagnostics; never run GA")
    args=parser.parse_args()
    base.cpu_limit(args.workers)
    items=prepare()
    summarize(items)
    if args.stage=="run":
        run_jobs(items,args.workers,args.initialization_only)
    completed,_=load_results(items)
    jobs=pending_jobs(items,completed)
    print("K2_500_READY",base.json_text(dict(layouts=len(items),
        legacy=sum(key[0]=="HGA-original" for key in completed),
        k2=sum(key[0]=="HGA-K2" for key in completed),
        pending_initialization=sum(job["initialization_only"] for job in jobs),
        pending_full=sum(not job["initialization_only"] for job in jobs))),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())


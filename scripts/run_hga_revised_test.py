"""Run HGA-Revised, historical K5/K10, or K5 on all 500 TEST layouts."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
from shutil import disk_usage
from statistics import mean, median, pstdev
import tempfile
from time import monotonic

import run_hga_k2_0p5m_train as test

from mrta_baselines.hga import (
    REVISED_ITERATION_CHECKPOINTS, REVISED_K5_METHOD_ID, REVISED_K10_METHOD_ID, REVISED_METHOD_ID,
    run_adapted_hga,
)

DIRECTORY = test.TEST_BASELINES
RESULTS = DIRECTORY / "hga_revised.json"
K5_RESULTS = DIRECTORY / "hga_revised_k5.json"
K10_RESULTS = DIRECTORY / "hga_revised_k10.json"
K5_ALL_STEM = "hga_revised_k5_500"
BATCH_RUNS = {5: (REVISED_K5_METHOD_ID, K5_RESULTS), 10: (REVISED_K10_METHOD_ID, K10_RESULTS)}
CURVE = DIRECTORY / "hga_revised_convergence.png"
SETTINGS = test.base.SETTINGS
CHECKPOINTS = REVISED_ITERATION_CHECKPOINTS
TIME_CHECKPOINT = 200.0
K5_LAYOUT_FIELDS = ("layout_id", "geometry_seed", "weld_count", "atomic_task_count")
K5_RESULT_FIELDS = (
    "initial_feasible", "initial_feasible_population", "initial_cmax_s", "final_feasible",
    "final_cmax_s", "iterations", "initialization_s", "search_s", "total_s",
    "initialization_tcp_calls", "search_tcp_calls", "vnd_tcp_calls", "initialization_s3a_s",
    "search_s3a_s", "search_vnd_s", "population_survival_events", "checkpoints",
    "cmax_at_200_s", "solution", "schedule", "runtime_environment", "failure_reason", "error",
)


def test_cohort():
    ordered = sorted(test.load_inputs(test.TEST, 500), key=lambda row: (row["atoms"], row["name"]))
    selected = []
    for level in range(10):
        group = ordered[50 * level:50 * (level + 1)]
        for index in range(3):
            item = group[(2 * index + 1) * len(group) // 6]
            selected.append(dict(item, size_stratum=level + 1))
    return selected


def history_for(items, *, require_complete=True):
    by_id = {item["name"]: item for item in items}
    k2, _, _ = test._read_hga_k2_test_results(items)
    wag = {}
    for row in test.experiment.read_rows("wag_vns_s3a", directory=DIRECTORY):
        key = row["layout_id"]
        if key not in by_id:
            continue
        if key in wag or int(row["atomic_task_count"]) != by_id[key]["atoms"]:
            raise ValueError(f"WAG history mismatch on {key}")
        wag[key] = row
    if require_complete and (k2.keys() != by_id.keys() or wag.keys() != by_id.keys()):
        raise ValueError(f"Missing paired history: K2 {by_id.keys() - k2.keys()}, WAG {by_id.keys() - wag.keys()}")

    def metrics(row, initial, final, times):
        initial_ok, initial_cmax = initial
        final_ok, final_cmax = final
        return dict(initial_feasible=initial_ok, final_feasible=final_ok,
                    initial_cmax_s=float(row[initial_cmax]) if initial_ok else None,
                    final_cmax_s=float(row[final_cmax]) if final_ok else None,
                    **{key: float(row[column]) for key, column in times.items()},
                    **({} if require_complete else
                       {"runtime_environment": json.loads(row.get("runtime_environment") or "{}")}))

    return {
        "HGA-K2": {key: metrics(row, (row["initialization_feasible"] == "1", "initial_cmax_s"),
                               (row["status"] == "FEASIBLE", "native_cmax_s"),
                               dict(initialization_s="initialization_runtime_s",
                                    search_s="search_runtime_s", total_s="runtime_s"))
                   for key, row in k2.items()},
        "WAG-VNS": {key: metrics(row, (row["initial_feasible"] == "1", "initial_cmax_s"),
                                (row["final_feasible"] == "1", "final_cmax_s"),
                                dict(initialization_s="initialization_s", search_s="search_s", total_s="total_s"))
                    for key, row in wag.items()},
    }, sorted({json.loads(row["runtime_environment"])["cpu_model"].strip() for row in wag.values()})


def revised_job(item):
    taskset = item["taskset"]
    batch_size = item.get("batch_size", 1)
    method = REVISED_METHOD_ID if batch_size == 1 else BATCH_RUNS[batch_size][0]
    settings = replace(SETTINGS, max_iterations=item["smoke_iterations"]) if "smoke_iterations" in item else SETTINGS
    checkpoints = tuple(n for n in CHECKPOINTS if n <= settings.max_iterations)
    print("HGA_REVISED_START", method, os.getpid(), item["name"], item["atoms"], flush=True)
    try:
        solved = run_adapted_hga(taskset.parents, test.CONFIG, settings, seed=test.SEED,
                                time_limit=math.inf, scope=test.SCOPE, checkpoints=(TIME_CHECKPOINT,),
                                certify=False, fixed_taskset=taskset, init_mode="revised",
                                revised_schedule_batch_size=batch_size)
        diagnostics = solved.tcp_diagnostics
        init_calls = solved.initial_reference_calls
        search_calls = solved.reference_calls - init_calls
        checkpoint_calls = diagnostics["iteration_search_calls"]
        if (solved.method_id != method or solved.iterations != settings.max_iterations
                or solved.termination_reason != "ITERATION_LIMIT"
                or solved.certifier_calls or solved.accounting["vnd_native_candidate_evaluations"]
                or init_calls != diagnostics["initialization"]["native_evaluations"]
                or not 0 < init_calls <= 10 * settings.mu
                or search_calls != solved.iterations // batch_size
                or search_calls != diagnostics["search"]["native_evaluations"]
                or tuple(diagnostics["iteration_checkpoints"]) != checkpoints
                or checkpoint_calls != {n: n // batch_size for n in checkpoints}):
            raise RuntimeError("Unexpected HGA-Revised completion or scheduler call counts")
        if diagnostics["initialization"]["numeric_failure"] or diagnostics["search"]["numeric_failure"]:
            raise RuntimeError("S3a reported a numeric failure")
        cmax = lambda candidate: candidate.schedule.cmax if candidate else None
        row = dict(
            initial_feasible_population=diagnostics["initial_feasible_population"],
            initial_feasible=solved.initial_candidate is not None,
            initial_cmax_s=cmax(solved.initial_candidate),
            final_feasible=solved.schedule is not None,
            final_cmax_s=solved.schedule.cmax if solved.schedule is not None else None,
            initialization_s=solved.initialization_time, search_s=solved.search_time,
            total_s=solved.actual_runtime, iterations=solved.iterations,
            search_vnd_s=diagnostics["search_vnd_runtime_s"],
            search_s3a_s=diagnostics["s3a_runtime_s"]["search"],
            initialization_tcp_calls=init_calls, search_tcp_calls=search_calls,
            vnd_tcp_calls=solved.accounting["vnd_native_candidate_evaluations"],
            checkpoints={str(n): dict(cmax_s=value, elapsed_s=seconds)
                         for n, (value, seconds) in diagnostics["iteration_checkpoints"].items()},
            cmax_at_200_s=solved.checkpoints[TIME_CHECKPOINT],
            solution=test.experiment.solution_record(solved.solution, solved.directions, test.CONFIG),
            schedule=test.experiment.schedule_record(solved.schedule),
        )
        if not row["final_feasible"]:
            row["failure_reason"] = (diagnostics["terminal_failure"] or {}).get("reason", solved.status.value)
        if batch_size > 1:
            row.update(population_survival_events=solved.accounting["population_survival_events"],
                       initialization_s3a_s=diagnostics["s3a_runtime_s"]["initialization"])
            for n, calls in checkpoint_calls.items():
                row["checkpoints"][str(n)]["search_tcp_calls"] = calls
        return item["name"], row
    except Exception as error:
        return item["name"], {"error": repr(error)}


def finite_values(rows, key):
    return [row[key] for row in rows if row[key] is not None]


def summarize(rows):
    final = finite_values(rows, "final_cmax_s")
    initial = finite_values(rows, "initial_cmax_s")
    return dict(samples=len(rows), initial_feasible=sum(row["initial_feasible"] for row in rows),
                final_feasible=sum(row["final_feasible"] for row in rows),
                mean_initial_cmax_s=mean(initial) if initial else None,
                mean_final_cmax_s=mean(final) if final else None,
                median_final_cmax_s=median(final) if final else None,
                **{f"mean_{key}": mean(row[key] for row in rows) if rows else None
                   for key in ("initialization_s", "search_s", "total_s")})


def paired(revised, baseline, revised_key="final_cmax_s"):
    pairs = [(row[revised_key], baseline[key]["final_cmax_s"]) for key, row in revised.items()
             if key in baseline and row[revised_key] is not None and baseline[key]["final_cmax_s"] is not None]
    wins = ties = losses = 0
    for new, old in pairs:
        if math.isclose(new, old, rel_tol=0.0, abs_tol=1.e-8):
            ties += 1
        elif new < old:
            wins += 1
        else:
            losses += 1
    return dict(common_feasible=len(pairs), wins=wins, ties=ties, losses=losses,
                mean_change_pct=mean(100.0 * (new - old) / old for new, old in pairs) if pairs else None)


def report(cohort, history, results):
    completed = {key: value for key, value in results.items() if "error" not in value}
    common = [row for row in completed.values()
              if all(row["checkpoints"][str(n)]["cmax_s"] is not None for n in CHECKPOINTS)]
    convergence = {}
    for index, checkpoint in enumerate(CHECKPOINTS):
        n = str(checkpoint)
        snapshots = [row["checkpoints"][n] for row in completed.values()]
        values = finite_values(snapshots, "cmax_s")
        stage_changes = []
        if index:
            previous = str(CHECKPOINTS[index - 1])
            stage_changes = [100.0 * (row["checkpoints"][n]["cmax_s"] /
                                     row["checkpoints"][previous]["cmax_s"] - 1.) for row in common]
        convergence[n] = dict(
            feasible=len(values), mean_best_s=mean(values) if values else None,
            common_feasible=len(common),
            common_mean_best_s=mean(row["checkpoints"][n]["cmax_s"] for row in common) if common else None,
            common_mean_stage_change_pct=mean(stage_changes) if stage_changes else None,
            mean_elapsed_s=mean(row["elapsed_s"] for row in snapshots) if snapshots else None,
        )
    names = [row["layout_id"] for row in cohort]
    return dict(
        completed=len(completed), expected=len(names),
        metrics={"HGA-K2": summarize([history["HGA-K2"][key] for key in names]),
                 REVISED_METHOD_ID: summarize(list(completed.values())),
                 "WAG-VNS": summarize([history["WAG-VNS"][key] for key in names])},
        paired={method: paired(completed, baseline) for method, baseline in history.items()},
        at_200_s_vs_wag_final=paired(completed, history["WAG-VNS"], "cmax_at_200_s"),
        convergence=convergence,
    )


def save_results(data, output=RESULTS):
    payload = (test.experiment.json_text(data) + "\n").encode("utf-8")
    if len(payload) >= test.experiment.LIMIT:
        raise ValueError("HGA-Revised results exceed 100 MB")
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=f".{output.stem}_", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def plot_convergence(summary):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    values = [summary["convergence"][str(n)] for n in CHECKPOINTS]
    figure = Figure(figsize=(8.4, 5.4), layout="constrained")
    FigureCanvasAgg(figure)
    quality, feasibility = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    quality.plot(CHECKPOINTS, [value["mean_best_s"] for value in values], "o-", label="Feasible at checkpoint")
    if values[0]["common_feasible"] and values[0]["common_feasible"] != summary["completed"]:
        quality.plot(CHECKPOINTS, [value["common_mean_best_s"] for value in values], "s--",
                     label="Feasible at all checkpoints")
    quality.set_title(f"HGA-Revised convergence, {summary['completed']} TEST layouts")
    quality.set_ylabel("Mean best Cmax (s)")
    quality.legend()
    feasibility.plot(CHECKPOINTS, [value["feasible"] for value in values], "o-")
    feasibility.set_ylim(0, summary["expected"] + 1)
    feasibility.set_ylabel("Feasible layouts")
    feasibility.set_xlabel("Effective offspring")
    feasibility.set_xscale("log")
    feasibility.set_xticks(CHECKPOINTS, [f"{n // 1000}k" for n in CHECKPOINTS])
    for axes in (quality, feasibility):
        axes.grid(alpha=0.25)
    figure.savefig(CURVE, dpi=180)


def revised_settings():
    return dict(method=REVISED_METHOD_ID, seed=test.SEED, hga=asdict(SETTINGS), certify=False,
                initialization_vnd="COMPLETE", search_vnd="FIRST_IMPROVEMENT_ONCE",
                scheduler=test.SCOPE.reference_scheduler_policy_id,
                scientific_config=test.CONFIG.scientific_mapping(), checkpoint_s=TIME_CHECKPOINT)


def check_batched_initialization(old, new):
    for field in ("initial_feasible", "initial_feasible_population", "initialization_tcp_calls"):
        if old[field] != new[field]:
            raise RuntimeError(f"Batched HGA initialization differs from history in {field}")
    original, current = old["initial_cmax_s"], new["initial_cmax_s"]
    if original != current and (original is None or current is None
                                or not math.isclose(original, current, rel_tol=0.0, abs_tol=1.e-8)):
        raise RuntimeError("Batched HGA initial Cmax differs from history")


def batch_report(original, completed, batch_size, k5=None):
    method = BATCH_RUNS[batch_size][0]
    label = f"k{batch_size}"

    def checkpoint_rows(rows, count):
        return {key: dict(final_cmax_s=row["checkpoints"][str(count)]["cmax_s"],
                          total_s=row["checkpoints"][str(count)]["elapsed_s"]) for key, row in rows.items()}

    def compare(current, previous, baseline="original"):
        return {label: snapshot_metrics(current), baseline: snapshot_metrics(previous), **paired(current, previous)}

    def snapshot_metrics(rows):
        values = finite_values(rows.values(), "final_cmax_s")
        return dict(feasible=len(values), mean_cmax_s=mean(values) if values else None,
                    mean_elapsed_s=mean(row["total_s"] for row in rows.values()))

    old = {key: original["results"][key] for key in completed}
    history = {method: {key: rows[key] for key in completed} for method, rows in original["historical"].items()}
    wag = history["WAG-VNS"]
    references = {REVISED_METHOD_ID: old}
    if k5 is not None:
        references[REVISED_K5_METHOD_ID] = {key: k5[key] for key in completed}
    methods = {**history, **references, method: completed}
    metrics = {method: summarize(rows.values()) for method, rows in methods.items()}
    for name in (*references, method):
        for field in ("search_s3a_s", "search_vnd_s", "search_tcp_calls"):
            metrics[name][f"mean_{field}"] = mean(row[field] for row in methods[name].values())

    def change_pct(before, after):
        return 100.0 * (after / before - 1.0)

    def at_200(rows):
        return {key: dict(final_cmax_s=row["cmax_at_200_s"], total_s=TIME_CHECKPOINT) for key, row in rows.items()}

    def compare_runs(name, rows, baseline):
        changes = {}
        for key, current in completed.items():
            previous = rows[key]
            before, after = previous["final_cmax_s"], current["final_cmax_s"]
            changes[key] = dict(cmax_change_pct=change_pct(before, after) if None not in (before, after) else None,
                                search_speedup=previous["search_s"] / current["search_s"],
                                total_speedup=previous["total_s"] / current["total_s"],
                                total_reduction_pct=-change_pct(previous["total_s"], current["total_s"]))
        before, after = metrics[name], metrics[method]
        baseline_batch = 1 if name == REVISED_METHOD_ID else 5
        return dict(
            max_cmax_deterioration_pct=max([0.0, *finite_values(changes.values(), "cmax_change_pct")]),
            mean_search_speedup=mean(row["search_speedup"] for row in changes.values()),
            mean_total_speedup=mean(row["total_speedup"] for row in changes.values()),
            mean_total_reduction_pct=mean(row["total_reduction_pct"] for row in changes.values()),
            search_speedup_ratio_of_means=before["mean_search_s"] / after["mean_search_s"],
            total_speedup_ratio_of_means=before["mean_total_s"] / after["mean_total_s"],
            total_reduction_ratio_of_means_pct=-change_pct(before["mean_total_s"], after["mean_total_s"]),
            paired_layouts=changes,
            equal_offspring={str(n): compare(checkpoint_rows(completed, n), checkpoint_rows(rows, n), baseline)
                             for n in CHECKPOINTS},
            equal_20000_search_calls=compare(checkpoint_rows(completed, 20000 * batch_size),
                                             checkpoint_rows(rows, 20000 * baseline_batch), baseline),
            equal_200_s=compare(at_200(completed), at_200(rows), baseline),
        )

    return dict(
        completed=len(completed), metrics=metrics,
        versus_wag={name: paired(rows, wag) for name, rows in methods.items()},
        versus_original=paired(completed, old),
        **compare_runs(REVISED_METHOD_ID, old, "original"),
        **({"versus_k5": {**paired(completed, references[REVISED_K5_METHOD_ID]),
                          **compare_runs(REVISED_K5_METHOD_ID, references[REVISED_K5_METHOD_ID], "k5")}}
           if k5 is not None else {}),
    )


def plot_k5_comparison(summary):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    nodes = [summary["equal_offspring"][str(n)] for n in CHECKPOINTS]
    for by_time, filename in ((False, "hga_revised_k5_by_offspring.png"), (True, "hga_revised_k5_by_time.png")):
        figure = Figure(figsize=(8.0, 4.8), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        for key, label, color, style in (
            ("original", REVISED_METHOD_ID, "#445C76", "o-"), ("k5", REVISED_K5_METHOD_ID, "#087E78", "s-"),
        ):
            series = [node[key] for node in nodes]
            if by_time:
                x = [row["mean_elapsed_s"] for row in series]
                axes.plot(TIME_CHECKPOINT, summary["equal_200_s"][key]["mean_cmax_s"], marker=style[0],
                          color=color, markerfacecolor="white", markeredgewidth=1.6, markersize=8, zorder=4)
            else:
                x = CHECKPOINTS
            axes.plot(x, [row["mean_cmax_s"] for row in series], style, color=color, label=label)
        if by_time:
            axes.axvline(TIME_CHECKPOINT, color="#A3ADB6", linestyle=":", linewidth=1, label="Exact 200 s samples")
            axes.set_xlabel("Mean elapsed time at recorded checkpoints (s)")
        else:
            axes.set_xlabel("Effective offspring constructed")
            axes.set_xscale("log")
            axes.set_xticks(CHECKPOINTS, [f"{n // 1000}k" for n in CHECKPOINTS])
        axes.set(title=f"Mean convergence on {summary['completed']} paired TEST layouts", ylabel="Mean best $C_{max}$ (s)")
        axes.grid(alpha=0.24)
        axes.legend(frameon=False)
        figure.savefig(DIRECTORY / filename, dpi=180)


def k5_complete(row):
    final_ready = row.get("final_feasible") is False or (
        row.get("final_feasible") is True
        and all(row.get(field) is not None for field in ("final_cmax_s", "solution", "schedule"))
    )
    return (not row.get("error") and row.get("iterations") == SETTINGS.max_iterations
            and row.get("search_tcp_calls") == SETTINGS.max_iterations // 5
            and all(row.get("checkpoints", {}).get(str(n), {}).get("search_tcp_calls") == n // 5
                    for n in CHECKPOINTS)
            and "cmax_at_200_s" in row and final_ready)


def k5_test_comparison(items, completed):
    methods, _ = history_for(items, require_complete=False)
    methods[REVISED_K5_METHOD_ID] = completed
    gnn = test._read_assignment_test_results(items)
    for depth in (2, 3):
        methods[f"GAT-{depth}+VNS-6"] = {
            key: dict(initial_feasible=row["initial_status"] == "FEASIBLE",
                      final_feasible=row["final_status"] == "FEASIBLE",
                      initial_cmax_s=float(row["initial_cmax_s"]) if row["initial_cmax_s"] else None,
                      final_cmax_s=float(row["final_cmax_s"]) if row["final_cmax_s"] else None,
                      initialization_s=float(row["initialization_s"]), search_s=float(row["vns_s"]),
                      total_s=float(row["total_s"]),
                      runtime_environment=json.loads(row["runtime_environment"] or "{}"))
            for (layers, key), row in gnn.items() if layers == depth
        }
    metrics = {}
    for name, rows in methods.items():
        values = finite_values(rows.values(), "final_cmax_s")
        timing = {}
        for row in rows.values():
            host = row.get("runtime_environment") or {}
            source = (host.get("hostname", ""), host.get("cpu_model", "").strip())
            timing.setdefault(source, []).append(row["total_s"])
        versus_wag = paired(rows, methods["WAG-VNS"]) if name != "WAG-VNS" else None
        if versus_wag is not None:
            common = versus_wag["common_feasible"]
            versus_wag["win_rate"] = versus_wag["wins"] / common if common else None
        metrics[name] = dict(
            summarize(rows.values()), final_cmax_std_s=pstdev(values) if values else None,
            initial_feasibility_rate=sum(row["initial_feasible"] for row in rows.values()) / len(items),
            final_feasibility_rate=sum(row["final_feasible"] for row in rows.values()) / len(items),
            timing_by_host=[dict(hostname=hostname or None, cpu_model=cpu or None,
                                 samples=len(times), mean_total_s=mean(times))
                            for (hostname, cpu), times in sorted(timing.items())],
            versus_wag=versus_wag,
        )
    return dict(expected=len(items), metrics=metrics,
                gnn_versus_k5={name: paired(rows, completed) for name, rows in methods.items()
                               if name.startswith("GAT-")})


def run_k5_all_test(workers, summary_only):
    items = test.load_inputs(test.TEST, 500)
    with test.TEST.open(encoding="utf-8") as stream:
        weld_counts = {row["layout_id"]: row["weld_path_count"] for row in map(json.loads, filter(str.strip, stream))}
    layouts = {
        item["name"]: dict(layout_id=item["name"], geometry_seed=item["geometry_seed"],
                           weld_count=weld_counts[item["name"]], atomic_task_count=item["atoms"])
        for item in items
    }
    settings = dict(revised_settings(), method=REVISED_K5_METHOD_ID, revised_schedule_batch_size=5)
    settings_text = test.experiment.json_text(settings)
    completed = {}

    def keep(key, row):
        completed[key] = {field: value for field, value in row.items() if field not in ("solution", "schedule")}

    for saved in test.experiment.read_rows(K5_ALL_STEM, directory=DIRECTORY):
        key = saved["layout_id"]
        if (key not in layouts or any(saved[field] != str(value) for field, value in layouts[key].items())
                or json.loads(saved["settings"]) != settings):
            raise ValueError(f"Saved K5 result differs from the current TEST input or settings: {key}")
        row = {field: json.loads(saved[field]) for field in K5_RESULT_FIELDS if saved.get(field)}
        if k5_complete(row):
            keep(key, row)

    if summary_only:
        print(json.dumps(k5_test_comparison(items, completed), indent=2, ensure_ascii=False), flush=True)
        return 0 if len(completed) == len(items) else 1

    historical = json.loads(K5_RESULTS.read_text(encoding="utf-8"))
    if historical["settings"] != settings:
        raise ValueError("The historical K5 settings differ from the all-TEST run")
    reused = {}
    for layout in historical["cohort"]:
        key = layout["layout_id"]
        current = layouts.get(key)
        row = historical["results"].get(key, {})
        if (current is None or any(current[field] != layout[field]
                                   for field in ("geometry_seed", "atomic_task_count")) or not k5_complete(row)):
            raise ValueError(f"Historical K5 result cannot be reused: {key}")
        reused[key] = row
    if len(reused) != 14 or reused.keys() != historical["results"].keys():
        raise ValueError("Expected 14 completed results in the historical K5 file")

    def append_result(key, row):
        record = dict(layouts[key], settings=settings_text)
        record.update({field: test.experiment.json_text(value) for field, value in row.items()})
        test.experiment.append_row(K5_ALL_STEM, record, directory=DIRECTORY,
                                   fieldnames=(*K5_LAYOUT_FIELDS, "settings", *K5_RESULT_FIELDS), allow_shards=True)
        if k5_complete(row):
            keep(key, row)

    for key, row in reused.items():
        if key not in completed:
            append_result(key, row)

    pending = [dict(item, batch_size=5) for item in items if item["name"] not in completed]
    environment = test.base.resource_info(workers)
    workers = min(test.base.worker_count(environment), len(pending))
    environment.update(project=str(test.ROOT), free_disk_mb=disk_usage(test.ROOT).free // 1_000_000,
                       workers=workers)
    print("HGA_K5_TEST", f"completed={len(completed)}", f"reused={len(reused)}", f"pending={len(pending)}",
          f"seed={test.SEED}", f"offspring={SETTINGS.max_iterations}", f"s3a={SETTINGS.max_iterations // 5}",
          test.experiment.json_text(environment), flush=True)

    started = monotonic()
    session_times = []

    def save(result):
        key, row = result
        row["runtime_environment"] = environment
        append_result(key, row)
        if key in completed:
            session_times.append(row["total_s"])
        remaining = len(items) - len(completed)
        eta = round(mean(session_times) * remaining / workers) if session_times else None
        print("HGA_K5_TEST_SAVED", key, f"completed={len(completed)}", f"remaining={remaining}",
              f"cmax_s={row.get('final_cmax_s')}", f"wall_s={monotonic() - started:.1f}", f"eta_s={eta}",
              row.get("error", ""), flush=True)

    if pending:
        test._run_assignment_jobs(pending, set(), workers, test.base.worker_init, revised_job, save)
    print("HGA_K5_TEST_COMPLETE", len(completed), len(items), str(DIRECTORY / f"{K5_ALL_STEM}.csv"), flush=True)
    return 0 if len(completed) == len(items) else 1


def run_batched(args, batch_size):
    if args.all_test:
        return run_k5_all_test(args.workers, args.summary_only)
    method, output = BATCH_RUNS[batch_size]
    original = json.loads(RESULTS.read_text(encoding="utf-8"))
    if original["settings"] != revised_settings():
        raise ValueError("HGA settings differ from the completed historical run")
    old = {key: row for key, row in original["results"].items()
           if row.get("iterations") == SETTINGS.max_iterations and "error" not in row}
    cohort = [row for row in original["cohort"] if row["layout_id"] in old]
    if len(old) != 14 or len(cohort) != len(old):
        raise ValueError("Expected the original 14 completed historical TEST layouts")
    k5 = None
    if batch_size == 10:
        previous = json.loads(K5_RESULTS.read_text(encoding="utf-8"))
        k5_settings = dict(original["settings"], method=REVISED_K5_METHOD_ID, revised_schedule_batch_size=5)
        k5 = previous["results"]
        if previous["cohort"] != cohort or previous["settings"] != k5_settings or k5.keys() != old.keys() or any(
                row.get("iterations") != SETTINGS.max_iterations or row.get("search_tcp_calls") != 40000
                for row in k5.values()):
            raise ValueError("K5 comparison needs the same 14 completed historical TEST layouts")
    settings = dict(original["settings"], method=method, revised_schedule_batch_size=batch_size)
    data = dict(cohort=cohort, settings=settings, results={})
    if output.exists():
        data = json.loads(output.read_text(encoding="utf-8"))
        if data["cohort"] != cohort or data["settings"] != settings or data["results"].keys() - old.keys():
            raise ValueError(f"Saved {method} results use a different cohort or settings")
    results = data["results"]

    if not args.summary_only:
        wanted = [row for row in cohort if row["layout_id"] not in results or "error" in results[row["layout_id"]]]
        if args.smoke:
            wanted = [next(row for row in cohort if old[row["layout_id"]]["initial_feasible_population"] == SETTINGS.mu)]
        loaded = {item["name"]: item for item in test.load_inputs(test.TEST, 500,
                  wanted={row["layout_id"] for row in wanted})}
        pending = []
        for row in wanted:
            key = row["layout_id"]
            item = loaded[key]
            if item["geometry_seed"] != row["geometry_seed"] or item["atoms"] != row["atomic_task_count"]:
                raise ValueError(f"TEST layout changed: {key}")
            pending.append(dict(item, batch_size=batch_size))
        if args.smoke:
            key, row = revised_job(dict(pending[0], smoke_iterations=100))
            if "error" in row:
                raise RuntimeError(row["error"])
            check_batched_initialization(old[key], row)
            expected_updates = row["search_tcp_calls"] // SETTINGS.lambda_size
            if row["population_survival_events"] != expected_updates or not row["final_feasible"]:
                raise RuntimeError(f"Unexpected population updates or feasibility in {method} smoke run")
            print(f"HGA_K{batch_size}_SMOKE_OK", key, row["iterations"], row["search_tcp_calls"],
                  row["population_survival_events"], row["initial_feasible_population"],
                  row["initial_cmax_s"], row["final_cmax_s"], flush=True)
            return 0

        environment = test.base.resource_info(args.workers)
        workers = min(test.base.worker_count(environment), len(pending))

        def save(result):
            key, row = result
            if "error" not in row:
                check_batched_initialization(old[key], row)
            row["runtime_environment"] = {field: environment[field] for field in
                                          ("cpu_model", "os", "python", "threads_per_worker")}
            row["runtime_environment"]["workers"] = workers
            results[key] = row
            save_results(data, output)
            print(f"HGA_K{batch_size}_SAVED", key, sum("error" not in r for r in results.values()),
                  row.get("final_cmax_s"), row.get("search_tcp_calls"), row.get("total_s"), row.get("error", ""),
                  flush=True)

        print(f"HGA_K{batch_size}_COHORT", environment["cpu_model"], workers, [item["name"] for item in pending], flush=True)
        test._run_assignment_jobs(pending, set(), args.workers, test.base.worker_init, revised_job, save)

    completed = {key: row for key, row in results.items() if "error" not in row}
    print(f"HGA_K{batch_size}_COMPLETED", len(completed), len(cohort), flush=True)
    if len(completed) != len(cohort):
        return 1
    data["summary"] = batch_report(original, completed, batch_size, k5)
    save_results(data, output)
    if batch_size == 5:
        plot_k5_comparison(data["summary"])
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--summary-only", action="store_true")
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--k5", dest="batch_size", action="store_const", const=5)
    batch.add_argument("--k10", dest="batch_size", action="store_const", const=10)
    parser.add_argument("--all-test", action="store_true", help="run K5 on all 500 TEST layouts")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.all_test and (args.batch_size != 5 or args.smoke):
        parser.error("--all-test requires --k5 and the full search budget")
    if args.workers is None:
        args.workers = 24 if args.all_test else 4
    if args.smoke and (args.batch_size is None or args.summary_only):
        parser.error("--smoke requires --k5 or --k10 without --summary-only")
    if args.batch_size is not None:
        return run_batched(args, args.batch_size)
    items = test_cohort()
    cohort = [dict(layout_id=item["name"], atomic_task_count=item["atoms"],
                   geometry_seed=item["geometry_seed"], size_stratum=item["size_stratum"]) for item in items]
    history, wag_cpus = history_for(items)
    settings = revised_settings()
    if RESULTS.exists():
        data = json.loads(RESULTS.read_text(encoding="utf-8"))
        if data["cohort"] != cohort:
            raise ValueError("Saved experiment uses a different cohort")
        if data["settings"] != settings:
            if data["results"]:
                raise ValueError("Saved results use different search settings")
            data["settings"] = settings
    else:
        data = dict(cohort=cohort, settings=settings, historical=history, results={},
                    timing=dict(wag_cpu_models=wag_cpus, hga_k2_cpu_model=None))
    results = data["results"]
    environment = test.base.resource_info(args.workers)
    workers = test.base.worker_count(environment)

    def update():
        data["summary"] = report(cohort, history, results)
        save_results(data)

    def save(result):
        key, row = result
        row["runtime_environment"] = {field: environment[field] for field in
                                      ("cpu_model", "os", "python", "threads_per_worker")}
        row["runtime_environment"]["workers"] = workers
        results[key] = row
        update()
        print("HGA_REVISED_SAVED", key, data["summary"]["completed"], row.get("final_cmax_s"),
              row.get("total_s"), row.get("error", ""), flush=True)

    if not args.summary_only:
        update()
        pending = [item for item in items if item["name"] not in results or "error" in results[item["name"]]]
        print("HGA_REVISED_COHORT", workers, [item["name"] for item in pending], flush=True)
        test._run_assignment_jobs(pending, set(), workers, test.base.worker_init, revised_job, save)
    summary = report(cohort, history, results)
    print(test.experiment.json_text(summary), flush=True)
    if summary["completed"] == len(items):
        plot_convergence(summary)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

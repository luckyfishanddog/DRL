"""Run HGA-Revised on 30 size-stratified TEST layouts and reuse paired history."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import tempfile

import run_hga_k2_0p5m_train as test

from mrta_baselines.hga import REVISED_ITERATION_CHECKPOINTS, REVISED_METHOD_ID, run_adapted_hga

DIRECTORY = test.TEST_BASELINES
RESULTS = DIRECTORY / "hga_revised.json"
CURVE = DIRECTORY / "hga_revised_convergence.png"
SETTINGS = test.base.SETTINGS
CHECKPOINTS = REVISED_ITERATION_CHECKPOINTS
TIME_CHECKPOINT = 200.0


def test_cohort():
    ordered = sorted(test.load_inputs(test.TEST, 500), key=lambda row: (row["atoms"], row["name"]))
    selected = []
    for level in range(10):
        group = ordered[50 * level:50 * (level + 1)]
        for index in range(3):
            item = group[(2 * index + 1) * len(group) // 6]
            selected.append(dict(item, size_stratum=level + 1))
    return selected


def history_for(items):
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
    if k2.keys() != by_id.keys() or wag.keys() != by_id.keys():
        raise ValueError(f"Missing paired history: K2 {by_id.keys() - k2.keys()}, WAG {by_id.keys() - wag.keys()}")

    def metrics(row, initial, final, times):
        initial_ok, initial_cmax = initial
        final_ok, final_cmax = final
        return dict(initial_feasible=initial_ok, final_feasible=final_ok,
                    initial_cmax_s=float(row[initial_cmax]) if initial_ok else None,
                    final_cmax_s=float(row[final_cmax]) if final_ok else None,
                    **{key: float(row[column]) for key, column in times.items()})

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
    print("HGA_REVISED_START", os.getpid(), item["name"], item["atoms"], flush=True)
    try:
        solved = run_adapted_hga(taskset.parents, test.CONFIG, SETTINGS, seed=test.SEED,
                                time_limit=math.inf, scope=test.SCOPE, checkpoints=(TIME_CHECKPOINT,),
                                certify=False, fixed_taskset=taskset, init_mode="revised")
        diagnostics = solved.tcp_diagnostics
        init_calls = solved.initial_reference_calls
        search_calls = solved.reference_calls - init_calls
        if (solved.method_id != REVISED_METHOD_ID or solved.iterations != SETTINGS.max_iterations
                or solved.termination_reason != "ITERATION_LIMIT"
                or solved.certifier_calls or solved.accounting["vnd_native_candidate_evaluations"]
                or init_calls != diagnostics["initialization"]["native_evaluations"]
                or not 0 < init_calls <= 10 * SETTINGS.mu
                or search_calls != solved.iterations or search_calls != diagnostics["search"]["native_evaluations"]
                or tuple(diagnostics["iteration_checkpoints"]) != CHECKPOINTS):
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
             if row[revised_key] is not None and baseline[key]["final_cmax_s"] is not None]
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


def save_results(data):
    payload = (test.experiment.json_text(data) + "\n").encode("utf-8")
    if len(payload) >= test.experiment.LIMIT:
        raise ValueError("HGA-Revised results exceed 100 MB")
    with tempfile.NamedTemporaryFile(dir=DIRECTORY, prefix=".hga_revised_", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        temporary.replace(RESULTS)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    items = test_cohort()
    cohort = [dict(layout_id=item["name"], atomic_task_count=item["atoms"],
                   geometry_seed=item["geometry_seed"], size_stratum=item["size_stratum"]) for item in items]
    history, wag_cpus = history_for(items)
    settings = dict(method=REVISED_METHOD_ID, seed=test.SEED, hga=asdict(SETTINGS), certify=False,
                    initialization_vnd="COMPLETE", search_vnd="FIRST_IMPROVEMENT_ONCE",
                    scheduler=test.SCOPE.reference_scheduler_policy_id,
                    scientific_config=test.CONFIG.scientific_mapping(), checkpoint_s=TIME_CHECKPOINT)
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

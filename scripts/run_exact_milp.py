"""Solve one existing TRAIN layout with joint Gurobi/TCP continuous-time MILP.

Run from DRL with the requested Python environment.  --dry-run selects the
instance and prints the two result paths without importing Gurobi or writing.
Only original parent geometry is read; saved atomic-task snapshots are ignored.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))

from mrta_reference.fixed_taskset import generate_taskset
from mrta_reference.model import ParentWeld, TCP_SCIENTIFIC_CONFIG_V1


TRAIN_FILES = (
    ROOT / "data/weld_layout/train.jsonl",
    ROOT / "data/weld_layout/scale1000/train.jsonl",
)
RESULTS = ROOT / "results/tcp_event_v1/exact_milp"
MAX_FILE_BYTES = 100_000_000
SUMMARY_FIELDS = (
    "layout_id", "atomic_tasks", "merged_jobs", "status", "optimal", "cmax_s",
    "best_bound_s", "mip_gap", "gurobi_runtime_s",
)


def select_train_layout(layout_id=None):
    """Read TRAIN geometry, preferring 8--20 atoms or the smallest full layout.

    Reading the TRAIN collection selects an instance only.  No solver,
    heuristic, layout generator, or historical taskset loader runs here.
    """
    chosen = None
    preferred = None
    seen = {}
    for path in TRAIN_FILES:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                raw = json.loads(line)
                name = raw["layout_id"]
                if raw.get("split", "train") != "train":
                    raise ValueError(f"non-TRAIN row in {path}: {name}")
                if name in seen:
                    # The expanded collection contains the 40 original rows.
                    # Reuse the identical geometry once, as the existing loader does.
                    if path != TRAIN_FILES[0] and seen[name] == raw["parents"]:
                        seen[name] = None
                        continue
                    raise ValueError(f"duplicate or changed TRAIN layout_id: {name}")
                seen[name] = raw["parents"] if path == TRAIN_FILES[0] else None
                if layout_id is not None and name != layout_id:
                    continue
                parents = tuple(
                    ParentWeld(p["parent_id"], tuple(p["start"]), tuple(p["end"]))
                    for p in raw["parents"]
                )
                taskset = generate_taskset(parents, TCP_SCIENTIFIC_CONFIG_V1)
                key = (len(taskset.tasks), name)
                item = (key, name, path, taskset)
                if chosen is None or key < chosen[0]:
                    chosen = item
                if 8 <= len(taskset.tasks) <= 20:
                    if preferred is None or key < preferred[0]:
                        preferred = item
    selected = preferred if layout_id is None and preferred is not None else chosen
    if selected is None:
        raise ValueError(f"TRAIN layout not found: {layout_id!r}")
    _, name, path, taskset = selected
    return name, path, taskset


def result_paths(name, output_stem=None):
    stem = name if output_stem is None else output_stem
    if not stem or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in stem):
        raise ValueError("output stem must use only letters, digits, '_' and '-'")
    return RESULTS / f"{stem}.csv", RESULTS / f"{stem}.json"


def save_results(csv_path, json_path, summary, payload):
    """Write exactly two size-limited new files, never overwrite experiments."""
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=SUMMARY_FIELDS)
    writer.writeheader()
    writer.writerow(summary)
    csv_bytes = csv_buffer.getvalue().encode("utf-8")
    json_bytes = (json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")
    for path, content in ((csv_path, csv_bytes), (json_path, json_bytes)):
        if len(content) >= MAX_FILE_BYTES:
            raise ValueError(f"result would reach the 100MB file limit: {path}")
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing result: {path}")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects existing experiments from another run.
    with csv_path.open("xb") as csv_stream, json_path.open("xb") as json_stream:
        csv_stream.write(csv_bytes)
        json_stream.write(json_bytes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", help="existing TRAIN layout_id; default selects the smallest preferred instance")
    parser.add_argument("--time-limit", type=float, default=600.0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--mip-gap", type=float, default=0.0)
    parser.add_argument("--output-stem", help="new CSV/JSON base name if the default files already exist")
    parser.add_argument("--quiet", action="store_true", help="disable Gurobi console progress; no log file is created")
    parser.add_argument("--dry-run", action="store_true", help="select and print the input and result paths without solving or writing")
    args = parser.parse_args(argv)
    if not math.isfinite(args.time_limit) or args.time_limit <= 0 or args.threads <= 0 or not 0 <= args.mip_gap < 1:
        parser.error("time-limit must be positive and finite; threads positive; mip-gap in [0,1)")
    name, source, taskset = select_train_layout(args.layout)
    csv_path, json_path = result_paths(name, args.output_stem)
    selection = dict(
        layout_id=name,
        source=str(source.relative_to(ROOT)),
        parent_welds=len(taskset.parents),
        atomic_tasks=len(taskset.tasks),
        shared_y_band=list(TCP_SCIENTIFIC_CONFIG_V1.by),
        csv=str(csv_path),
        json=str(json_path),
    )
    print(json.dumps(selection, ensure_ascii=False, allow_nan=False), flush=True)
    if args.dry_run:
        return 0
    # Fail before a 600s solve when the requested result paths already exist.
    for path in (csv_path, json_path):
        if path.exists():
            parser.error(f"refusing to overwrite existing result: {path}; choose --output-stem")
    from mrta_exact.gurobi_milp import solve_milp

    result = solve_milp(
        taskset, TCP_SCIENTIFIC_CONFIG_V1,
        time_limit=args.time_limit, threads=args.threads, mip_gap=args.mip_gap,
        output_flag=not args.quiet,
    )
    merged_jobs = (sum(len(route.block_ids) for route in result.solution.routes)
                   if result.solution is not None else None)
    summary = dict(
        layout_id=name, atomic_tasks=len(taskset.tasks), merged_jobs=merged_jobs,
        status=result.status, optimal=result.optimal, cmax_s=result.cmax,
        best_bound_s=result.best_bound, mip_gap=result.mip_gap,
        gurobi_runtime_s=result.runtime,
    )
    payload = dict(
        **selection,
        scientific_config=TCP_SCIENTIFIC_CONFIG_V1.scientific_mapping(),
        solver_parameters=dict(time_limit_s=args.time_limit, threads=args.threads, mip_gap=args.mip_gap),
        **result.record(),
    )
    save_results(csv_path, json_path, summary, payload)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
    for message in result.diagnostics:
        print(message, file=sys.stderr, flush=True)
    return 0 if result.schedule is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())

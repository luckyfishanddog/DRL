"""Cmax-Rank assignment with an HGA per-robot route-sequence decoder.

The Cmax-Rank AssignmentGAT is loaded read-only and used exactly like the
baseline: the same Argmax/probability sampler produces 16 ownership candidates
and the same initialization repair budget is spent.  Only the route decoder
changes: every ownership candidate is turned into four per-robot job sequences
by a decoder trained on the saved HGA-K5 routes.  The decoder can never change
robot ownership and never calls the native TCP scheduler while constructing a
route.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison
import run_k5_cmax_rank_gnn as cmax_rank
from mrta_baselines.hga import _repair_oriented_first
from mrta_baselines.wag_vns import _home
from mrta_search.gnn_vns_br import FixedWorkspace, initial_assignment_graph
from mrta_search.per_robot_route_decoder import (
    RouteTransformerDecoder, canonical_jobs, home_times, job_features, load_decoder,
)
from mrta_search.traditional_vns import VNS6, _torch_threads, initialize_assignment

ROOT = pipeline.ROOT
OUTPUT = ROOT / "experiments/gnn_init_vns_k5_hga_per_robot_decoder"
MODEL = ROOT / "models/tcp_event_v1/gnn_init_vns_k5_hga_per_robot_decoder/route_decoder.pt"
METHOD = "Cmax-Rank Assignment + HGA Per-Robot Route Decoder"
EPOCHS = 24
BATCH_PLANS = 8
SEED = pipeline.TRAINING_SEED
BASELINE_FEASIBLE = 497
BASELINE_CMAX = 5506.40
INIT_FIELDS = (
    "layout_id", "geometry_seed", "atomic_task_count", "status", "native_code", "initial_cmax_s",
    "initialization_s", "wall_s", "tcp_evaluations", "candidates", "feasible_candidates",
    "deadlock_candidates", "conflict_candidates", "numeric_failure_candidates", "repair_evaluations",
    "runtime_environment", "error",
)
HISTORY_FIELDS = (
    "epoch", "train_loss", "held_loss", "train_token_accuracy", "held_token_accuracy",
    "train_job_accuracy", "held_job_accuracy", "epoch_s", "selected",
)


def _teacher_plans(workspace, teacher):
    """Every saved feasible HGA-K5 directed route, deduplicated by route."""
    final = dict(json.loads(teacher["solution"]), cmax_s=float(teacher["final_cmax_s"]))
    sources = [final]
    for row in json.loads(teacher["sampled_candidates"]):
        cmax = row.get("cmax_s")
        if row["status"] == "feasible" and cmax is not None and math.isfinite(float(cmax)) and float(cmax) > 0:
            sources.append(row)
    plans = {}
    for row in sources:
        routes = [np.asarray([workspace.index[job] for job in lane], dtype=np.int64) for lane in row["routes"]]
        bits = [np.asarray(direction, dtype=np.int64) for direction in row["directions"]]
        workspace.validate(routes, bits)
        assigned = {workspace.taskset.tasks[atom].task_id: robot for robot in range(4)
                    for job in routes[robot] for atom in workspace.job_atoms[job]}
        if assigned != row["assignments"]:
            raise ValueError(f"{workspace.taskset} teacher route and atomic assignment disagree")
        key = (tuple(tuple(map(int, route)) for route in routes),
               tuple(tuple(map(int, direction)) for direction in bits))
        if key not in plans or float(row["cmax_s"]) < plans[key][0]:
            plans[key] = (float(row["cmax_s"]), routes, bits)
    return sorted(((routes, bits, cmax) for cmax, routes, bits in plans.values()), key=lambda item: item[2])


def _prepare_layout(item, teacher, encoder):
    workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=encoder.normalization)
    graph = initial_assignment_graph(workspace)
    with torch.no_grad():
        encoded = encoder.encode(graph).float()
    atoms = len(workspace.atom_nodes)
    w = workspace.numeric
    prefix = np.concatenate((np.zeros((1, encoded.shape[1]), np.float32),
                             np.cumsum(encoded[:atoms].numpy(), axis=0)), axis=0).astype(np.float32)
    layout = dict(
        name=item["name"], atoms=atoms,
        prefix=prefix, robot_emb=encoded[atoms:atoms + 4].numpy().astype(np.float32),
        points=w.points.astype(np.float32), processing=w.processing.astype(np.float32),
        eligible_count=(w.eligible.sum(axis=1) / 4.).astype(np.float32),
        parent=w.parent_index.astype(np.int64),
        starts=w.fixed_starts.astype(np.int64), stops=w.fixed_stops.astype(np.int64),
        u_start=np.asarray([task.u_start for task in item["taskset"].tasks], np.float32),
        u_end=np.asarray([task.u_end for task in item["taskset"].tasks], np.float32),
        home_travel=workspace.home_travel.astype(np.float32),
        home_xy=np.asarray([_home(r, workspace.config) for r in range(4)], np.float32),
    )
    plans = _teacher_plans(workspace, teacher)
    if not plans:
        raise ValueError(f"{item['name']}: no feasible teacher route")
    best = plans[0][2]
    prepared = []
    for routes, bits, cmax in plans:
        owners = np.full(atoms, -1, np.int64)
        for robot, route in enumerate(routes):
            for job in route:
                owners[w.fixed_starts[job]:w.fixed_stops[job]] = robot
        if (owners < 0).any():
            raise ValueError(f"{item['name']}: teacher route does not cover every atom")
        canonical = canonical_jobs(workspace, owners)
        for robot, route in enumerate(routes):
            if set(map(int, route)) != set(map(int, canonical[robot])):
                raise ValueError(f"{item['name']}: teacher jobs are not the canonical owned runs")
        every = np.concatenate(canonical) if any(len(row) for row in canonical) else np.empty(0, np.int64)
        context = (job_features(prefix, layout["points"], layout["processing"], layout["eligible_count"],
                                layout["u_start"], layout["u_end"], layout["starts"], layout["stops"],
                                every, encoder.normalization.time_ref, encoder.normalization.length_ref,
                                (encoder.normalization.x_bounds, encoder.normalization.y_bounds)).mean(axis=0)
                   if len(every) else np.zeros(73, np.float32))
        lanes = []
        for robot, route in enumerate(routes):
            jobs = canonical[robot]
            if not len(jobs):
                continue
            position = {int(job): index for index, job in enumerate(jobs)}
            target = np.asarray([position[int(job)] for job in route], np.int64)
            lanes.append((robot, jobs, target, bits[robot].astype(np.int64)))
        prepared.append((math.exp(-(cmax / best - 1.) / .06), context.astype(np.float32), lanes))
    layout["plans"] = prepared
    return layout


def _prepare(rows, encoder, label):
    started = time.perf_counter()
    layouts = []
    for index, (item, teacher) in enumerate(rows):
        layouts.append(_prepare_layout(item, teacher, encoder))
        if (index + 1) % 100 == 0 or index + 1 == len(rows):
            print("PER_ROBOT_PREP", label, f"{index + 1}/{len(rows)}", round(time.perf_counter() - started, 1),
                  flush=True)
    return layouts


def _lane_features(layout, jobs, robot):
    feature = job_features(
        layout["prefix"], layout["points"], layout["processing"], layout["eligible_count"],
        layout["u_start"], layout["u_end"], layout["starts"], layout["stops"], jobs,
        _TIME_REF, _LENGTH_REF, _BOUNDS,
    )
    approach = home_times(layout["home_travel"], layout["starts"], layout["stops"], jobs, robot)
    return feature, approach


_TIME_REF, _LENGTH_REF, _BOUNDS = 1., 1., ((0., 20.), (0., 12.))


def _collate(plans, layouts):
    samples = []
    for layout_index, (weight, context, lanes) in plans:
        layout = layouts[layout_index]
        for robot, jobs, target, directions in lanes:
            feature, approach = _lane_features(layout, jobs, robot)
            samples.append((layout, robot, jobs, target, directions, weight, context, feature, approach))
    jobs_max = max(len(row[2]) for row in samples)
    steps_max = max(len(row[3]) for row in samples)
    batch = len(samples)
    feature = np.zeros((batch, jobs_max, 73), np.float32)
    points = np.zeros((batch, jobs_max, 2, 2), np.float32)
    parent = np.zeros((batch, jobs_max), np.int64)
    u_start = np.zeros((batch, jobs_max), np.float32)
    u_end = np.zeros((batch, jobs_max), np.float32)
    home_time = np.zeros((batch, jobs_max, 2), np.float32)
    home_xy = np.zeros((batch, 2), np.float32)
    robot = np.zeros((batch, 64), np.float32)
    context = np.zeros((batch, 73), np.float32)
    target = np.zeros((batch, steps_max), np.int64)
    direction = np.zeros((batch, steps_max), np.int64)
    length = np.zeros(batch, np.int64)
    weight = np.ones(batch, np.float32)
    job_mask = np.zeros((batch, jobs_max), bool)
    for index, (layout, r, jobs, order, bits, value, ctx, f, approach) in enumerate(samples):
        count = len(jobs)
        feature[index, :count] = f
        points[index, :count] = layout["points"][jobs]
        parent[index, :count] = layout["parent"][jobs]
        u_start[index, :count] = layout["u_start"][layout["starts"][jobs]]
        u_end[index, :count] = layout["u_end"][layout["stops"][jobs] - 1]
        home_time[index, :count] = approach
        home_xy[index] = layout["home_xy"][r]
        robot[index] = layout["robot_emb"][r]
        context[index] = ctx
        target[index, :len(order)] = order
        direction[index, :len(bits)] = bits
        length[index] = len(order)
        weight[index] = value
        job_mask[index, :count] = True
    return dict(
        feature=torch.from_numpy(feature), points=torch.from_numpy(points), parent=torch.from_numpy(parent),
        u_start=torch.from_numpy(u_start), u_end=torch.from_numpy(u_end),
        home_time=torch.from_numpy(home_time), home_xy=torch.from_numpy(home_xy),
        robot=torch.from_numpy(robot), context=torch.from_numpy(context),
        target=torch.from_numpy(target), direction=torch.from_numpy(direction),
        length=torch.from_numpy(length), weight=torch.from_numpy(weight),
        job_mask=torch.from_numpy(job_mask),
    )


def _epoch(model, plans, layouts, seed=None):
    fitting = seed is not None
    model.train(fitting)
    order = list(plans)
    if fitting:
        random.Random(seed).shuffle(order)
    loss_sum = correct_sum = job_sum = total = weighted = 0.
    with torch.set_grad_enabled(fitting):
        for start in range(0, len(order), BATCH_PLANS):
            batch = _collate(order[start:start + BATCH_PLANS], layouts)
            loss, correct, jobs_correct, count, denominator = model(batch)
            if fitting:
                model.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                model.optimizer.step()
            loss_sum += float(loss.detach()) * float(denominator)
            weighted += float(denominator)
            correct_sum += int(correct)
            job_sum += int(jobs_correct)
            total += int(count)
    return dict(loss=loss_sum / max(1e-9, weighted),
                token_accuracy=correct_sum / max(1, total),
                job_accuracy=job_sum / max(1, total))


def _load_training_rows():
    items = pipeline.load_inputs()
    records, errors = pipeline._k5_teacher_records(items)
    if len(records) != len(items):
        raise ValueError(f"incomplete K5 teachers: {len(records)}/{len(items)}; errors={len(errors)}")
    source = pipeline._read_assignment_checkpoint(cmax_rank.MODEL, 2)
    by_id = {item["name"]: item for item in items}
    train = [(by_id[name], records[name]) for name in source["settings"]["training_layouts"]]
    held = [(by_id[name], records[name]) for name in source["settings"]["held_train_layouts"]]
    return source, train, held


def train(workers, train_threads, epochs=EPOCHS, limit=0):
    started = time.perf_counter()
    if not limit and MODEL.exists():
        saved = torch.load(MODEL, map_location="cpu", weights_only=True)
        if len(saved.get("history", [])) >= epochs:
            _write_history(saved["history"], saved["selected_epoch"])
            print("PER_ROBOT_TRAIN_ALREADY_COMPLETE", len(saved["history"]), saved["selected_epoch"],
                  str(MODEL), flush=True)
            return 0
    source, train_rows, held_rows = _load_training_rows()
    if limit:
        train_rows, held_rows = train_rows[:limit], held_rows[:max(1, limit // 9)]
    normalization = source["settings"]["normalization"]
    global _TIME_REF, _LENGTH_REF, _BOUNDS
    _TIME_REF, _LENGTH_REF = float(normalization["time_ref"]), float(normalization["length_ref"])
    _BOUNDS = (tuple(normalization["x_bounds"]), tuple(normalization["y_bounds"]))
    encoder = pipeline._load_assignment_model(2, path=cmax_rank.MODEL)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    print("PER_ROBOT_PREPARE", len(train_rows), len(held_rows), flush=True)
    train_layouts = _prepare(train_rows, encoder, "train")
    held_layouts = _prepare(held_rows, encoder, "held")
    train_plans = [(index, plan) for index, layout in enumerate(train_layouts) for plan in layout["plans"]]
    held_plans = [(index, plan) for index, layout in enumerate(held_layouts) for plan in layout["plans"]]
    print("PER_ROBOT_DATA", len(train_plans), len(held_plans), flush=True)
    settings = dict(
        objective=METHOD, epochs=epochs, seed=SEED, batch_plans=BATCH_PLANS, learning_rate=3e-4,
        assignment_model=str(cmax_rank.MODEL), normalization=normalization,
        training_layouts=[row[0]["name"] for row in train_rows],
        held_train_layouts=[row[0]["name"] for row in held_rows],
        model=dict(hidden=64, heads=4, layers=2, feedforward=128, direction=8,
                   time_ref=_TIME_REF, empty_speed=float(pipeline.CONFIG.empty_speed),
                   span=[float(pipeline.CONFIG.workspace_x[1] - pipeline.CONFIG.workspace_x[0]),
                         float(pipeline.CONFIG.workspace_y[1] - pipeline.CONFIG.workspace_y[0])]),
        data=dict(train_plans=len(train_plans), held_plans=len(held_plans),
                  train_lanes=sum(len(plan[2]) for _, plan in train_plans),
                  held_lanes=sum(len(plan[2]) for _, plan in held_plans)),
    )
    model = RouteTransformerDecoder(**settings["model"])
    model.optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    history, selected, best_loss, best_state = [], 0, math.inf, None
    if MODEL.exists():
        checkpoint = torch.load(MODEL, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        model.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        history, selected, best_loss = checkpoint["history"], checkpoint["selected_epoch"], checkpoint["best_loss"]
        best_state = checkpoint["best_state"]
        print("PER_ROBOT_RESUME", len(history), flush=True)
    with _torch_threads(train_threads):
        for epoch in range(len(history) + 1, epochs + 1):
            tick = time.perf_counter()
            train_metrics = _epoch(model, train_plans, train_layouts, seed=SEED + epoch)
            held_metrics = _epoch(model, held_plans, held_layouts)
            if not math.isfinite(train_metrics["loss"]) or not math.isfinite(held_metrics["loss"]):
                raise RuntimeError(f"nonfinite route loss at epoch {epoch}")
            if held_metrics["loss"] < best_loss:
                selected, best_loss, best_state = epoch, held_metrics["loss"], copy.deepcopy(model.state_dict())
            row = dict(epoch=epoch, train_loss=train_metrics["loss"], held_loss=held_metrics["loss"],
                       train_token_accuracy=train_metrics["token_accuracy"],
                       held_token_accuracy=held_metrics["token_accuracy"],
                       train_job_accuracy=train_metrics["job_accuracy"],
                       held_job_accuracy=held_metrics["job_accuracy"],
                       epoch_s=time.perf_counter() - tick)
            history.append(row)
            MODEL.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(model="per_robot_route_transformer_v1", settings=settings, history=history,
                            selected_epoch=selected, best_loss=best_loss, best_state=best_state,
                            state_dict=model.state_dict(), optimizer_state_dict=model.optimizer.state_dict()),
                       MODEL)
            print("PER_ROBOT_EPOCH", json.dumps(dict(row, selected=int(epoch == selected))), flush=True)
    _write_history(history, selected)
    print("PER_ROBOT_TRAIN_COMPLETE", len(history), selected, str(MODEL), flush=True)
    return 0


def _write_history(history, selected):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    buffer = []
    for row in history:
        buffer.append(dict(row, selected=int(row["epoch"] == selected)))
    with (OUTPUT / "training_history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(buffer)


class PerRobotAdapter:
    """Turn one Cmax-Rank ownership into four directed merged-job routes."""

    def __init__(self, workspace, encoder, decoder):
        self.workspace, self.decoder = workspace, decoder
        self.w = workspace.numeric
        graph = initial_assignment_graph(workspace)
        with torch.no_grad():
            encoded = encoder.encode(graph).float()
        atoms = len(workspace.atom_nodes)
        self.prefix = np.concatenate((np.zeros((1, encoded.shape[1]), np.float32),
                                      np.cumsum(encoded[:atoms].numpy(), axis=0)), axis=0).astype(np.float32)
        self.robot = encoded[atoms:atoms + 4]
        self.points = self.w.points.astype(np.float32)
        self.processing = self.w.processing.astype(np.float32)
        self.eligible_count = (self.w.eligible.sum(axis=1) / 4.).astype(np.float32)
        self.parent = self.w.parent_index.astype(np.int64)
        self.starts = self.w.fixed_starts.astype(np.int64)
        self.stops = self.w.fixed_stops.astype(np.int64)
        self.u_start = np.asarray([task.u_start for task in workspace.taskset.tasks], np.float32)
        self.u_end = np.asarray([task.u_end for task in workspace.taskset.tasks], np.float32)
        self.home_travel = workspace.home_travel.astype(np.float32)
        self.home_xy = np.asarray([_home(r, workspace.config) for r in range(4)], np.float32)

    def _context(self, canonical):
        every = np.concatenate(canonical) if any(len(row) for row in canonical) else np.empty(0, np.int64)
        if not len(every):
            return np.zeros(73, np.float32)
        return job_features(self.prefix, self.points, self.processing, self.eligible_count,
                            self.u_start, self.u_end, self.starts, self.stops, every,
                            _TIME_REF, _LENGTH_REF, _BOUNDS).mean(axis=0)

    @torch.no_grad()
    def __call__(self, atoms, owners):
        canonical = canonical_jobs(self.workspace, owners)
        context = self._context(canonical)
        routes, directions = [], []
        for robot in range(4):
            jobs = canonical[robot]
            if not len(jobs):
                routes.append(np.empty(0, np.int64))
                directions.append(np.empty(0, np.int64))
                continue
            feature = job_features(self.prefix, self.points, self.processing, self.eligible_count,
                                   self.u_start, self.u_end, self.starts, self.stops, jobs,
                                   _TIME_REF, _LENGTH_REF, _BOUNDS)
            order, bits = self.decoder.decode(
                feature, self.points[jobs], self.parent[jobs],
                self.u_start[self.starts[jobs]], self.u_end[self.stops[jobs] - 1],
                home_times(self.home_travel, self.starts, self.stops, jobs, robot),
                self.home_xy[robot], self.robot[robot], context,
            )
            routes.append(jobs[np.asarray(order, np.int64)])
            directions.append(np.asarray(bits, np.int64))
        return _repair_oriented_first(routes, directions, self.w.points, self.w.travel, self.w.parameters,
                                      len(self.w.processing))


def _worker_init():
    pipeline.base.worker_init()
    torch.set_num_threads(1)
    global _ASSIGNMENT, _DECODER, _TIME_REF, _LENGTH_REF, _BOUNDS
    _ASSIGNMENT = pipeline._load_assignment_model(2, path=cmax_rank.MODEL)
    _DECODER, _ = load_decoder(MODEL)
    normalization = _ASSIGNMENT.normalization
    _TIME_REF, _LENGTH_REF = float(normalization.time_ref), float(normalization.length_ref)
    _BOUNDS = (tuple(normalization.x_bounds), tuple(normalization.y_bounds))


def _run(workspace):
    return initialize_assignment(workspace, SEED, _ASSIGNMENT,
                                 sequence_decoder=lambda ws: PerRobotAdapter(ws, _ASSIGNMENT, _DECODER))


def _initial_job(item):
    row = dict(layout_id=item["name"], geometry_seed=item["geometry_seed"], atomic_task_count=item["atoms"],
               status="ERROR", native_code=None, initial_cmax_s=None, initialization_s=None, wall_s=None,
               tcp_evaluations=0, candidates=0, feasible_candidates=0, deadlock_candidates=0,
               conflict_candidates=0, numeric_failure_candidates=0, repair_evaluations=0, error="")
    started = time.perf_counter()
    try:
        workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=_ASSIGNMENT.normalization)
        initial = _run(workspace)
        state = initial.state
        counts = Counter(saved.native_code for saved in workspace._evaluated.values()
                         if saved.status.value != "NUMERIC_FAILURE")
        numeric = sum(saved.status.value == "NUMERIC_FAILURE" for saved in workspace._evaluated.values())
        row.update(status=state.status.value, native_code=state.native_code,
                   initial_cmax_s=float(state.value) if state.feasible else None,
                   initialization_s=float(initial.seconds), tcp_evaluations=int(initial.evaluations),
                   candidates=int(initial.candidates), feasible_candidates=int(counts[0]),
                   conflict_candidates=int(counts[1]), deadlock_candidates=int(counts[2]),
                   numeric_failure_candidates=int(numeric), repair_evaluations=int(initial.repair_evaluations))
    except Exception as error:
        row["error"] = repr(error)
    row["wall_s"] = time.perf_counter() - started
    return row


def _initial_rows(items, *, require_all=True):
    names = {item["name"] for item in items}
    rows = {}
    for saved in pipeline.experiment.read_rows("initial_validation", directory=OUTPUT):
        if saved.get("error") or saved["layout_id"] not in names:
            continue
        rows[saved["layout_id"]] = saved
    if require_all and len(rows) != len(items):
        raise ValueError(f"only {len(rows)}/{len(items)} initial validation rows are complete")
    return rows


def validate_init(workers, limit=0):
    items = pipeline.validation_inputs()
    if limit:
        items = items[:limit]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    done = set(_initial_rows(items, require_all=False))
    pending = [item for item in items if item["name"] not in done]
    environment = pipeline.experiment.json_text(pipeline.base.resource_info(workers))

    def save(row):
        row["runtime_environment"] = environment
        pipeline.experiment.append_row("initial_validation", row, directory=OUTPUT,
                                       fieldnames=INIT_FIELDS, allow_shards=True)
        if not row.get("error"):
            done.add(row["layout_id"])
        print("PER_ROBOT_INITIAL", len(done), row["layout_id"], row.get("initial_cmax_s"),
              row.get("error", ""), flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, _worker_init, _initial_job, save)
    return 0 if len(done) == len(items) else 1


def _initial_gate(items):
    rows = _initial_rows(items)
    reference = cmax_rank.read_validation(items)
    new = [float(row["initial_cmax_s"]) for row in rows.values() if row["initial_cmax_s"] not in (None, "")]
    baseline = [float(reference[name]["initial_cmax_s"]) for name in rows
                if reference.get(name, {}).get("initial_cmax_s") is not None]
    both = [(float(rows[name]["initial_cmax_s"]), float(reference[name]["initial_cmax_s"])) for name in rows
            if rows[name]["initial_cmax_s"] not in (None, "")
            and reference.get(name, {}).get("initial_cmax_s") is not None]
    wins = sum(a < b for a, b in both)
    ties = sum(abs(a - b) <= 1e-8 for a, b in both)
    losses = len(both) - wins - ties
    met = len(new) >= BASELINE_FEASIBLE and sum(new) / len(new) < BASELINE_CMAX and wins > losses
    return rows, reference, new, baseline, both, wins, ties, losses, met


def init_summary():
    items = pipeline.validation_inputs()
    rows, reference, new, baseline, both, wins, ties, losses, met = _initial_gate(items)
    baseline_time = [reference[name]["initialization_s"] for name in rows
                     if reference.get(name, {}).get("initialization_s") is not None]
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=True) if MODEL.exists() else None
    lines = ["# Cmax-Rank 固定分配 + HGA 逐机器人路线解码", "", "## 初始化对照（500 组独立 VALIDATION）", "",
             "| 方法 | 初始可行数 | 初始 Cmax 均值 / 中位数（秒） | 初始化耗时均值 / 中位数（秒） |",
             "|---|---:|---:|---:|"]
    mean_new = sum(new) / len(new) if new else math.inf
    lines.append(f"| {METHOD} | {len(new)}/{len(items)} | {comparison.mean_median(new)} | "
                 f"{comparison.mean_median([float(row['initialization_s']) for row in rows.values()])} |")
    lines.append(f"| Cmax-Rank GNN | {len(baseline)}/{len(items)} | {comparison.mean_median(baseline)} | "
                 f"{comparison.mean_median(baseline_time)} |")
    lines.extend(["", f"与 Cmax-Rank 共同可行 {len(both)} 组，逐排样胜／平／负为 **{wins}／{ties}／{losses}**。",
                  f"初始 Cmax 配对平均差（新方法减 Cmax-Rank）为 "
                  f"{comparison.fmt(sum(a - b for a, b in both) / len(both) if both else None)} 秒。", "",
                  "## 原生 TCP 评价", "",
                  "| 可行候选 | 初始冲突候选 | 调度死锁候选 | 数值失败 | TCP 评价总数 |",
                  "|---:|---:|---:|---:|---:|"])
    lines.append(f"| {sum(int(row['feasible_candidates']) for row in rows.values())} | "
                 f"{sum(int(row['conflict_candidates']) for row in rows.values())} | "
                 f"{sum(int(row['deadlock_candidates']) for row in rows.values())} | "
                 f"{sum(int(row['numeric_failure_candidates']) for row in rows.values())} | "
                 f"{sum(int(row['tcp_evaluations']) for row in rows.values())} |")
    lines.extend(["", "## 训练与内部留出", ""])
    if checkpoint:
        selected = checkpoint["selected_epoch"]
        record = checkpoint["history"][selected - 1]
        lines.append(f"训练 {len(checkpoint['history'])} 轮，第 {selected} 轮内部留出损失最低。"
                     f"该轮训练/留出损失为 {record['train_loss']:.4f} / {record['held_loss']:.4f}，"
                     f"留出联合动作准确率 {100 * record['held_token_accuracy']:.2f}%（焊缝选择 "
                     f"{100 * record['held_job_accuracy']:.2f}%）。")
    else:
        lines.append("尚未训练路线解码器。")
    lines.extend(["", "## 门槛", "",
                  f"初始可行数 ≥ {BASELINE_FEASIBLE}：{len(new)}（{'达到' if len(new) >= BASELINE_FEASIBLE else '未达到'}）；"
                  f"初始 Cmax 均值 < {BASELINE_CMAX:.2f} 秒：{mean_new:.2f}（"
                  f"{'达到' if mean_new < BASELINE_CMAX else '未达到'}）；"
                  f"配对胜数 > 负数：{wins} > {losses}（{'达到' if wins > losses else '未达到'}）。", "",
                  f"三个门槛{'全部达到，允许进入 VNS-6。' if met else '未全部达到，暂停，不运行 VNS-6。'}"])
    pipeline.experiment.write_text(OUTPUT / "initial_summary.md", "\n".join(lines) + "\n")
    return 0 if met else 2


def _gate_or_stop():
    items = pipeline.validation_inputs()
    met = _initial_gate(items)[-1]
    if not met:
        print("PER_ROBOT_GATE_FAILED", "VNS-6 not started", flush=True)
        return False
    return True


def _vns_job(item):
    row = dict(split="validation", layout_id=item["name"], geometry_seed=item["geometry_seed"],
               atomic_task_count=item["atoms"], gat_layers=2, seed=SEED,
               evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id)
    try:
        workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=_ASSIGNMENT.normalization)
        initial = _run(workspace)
        metrics, _ = pipeline._assignment_vns_result(workspace, initial, VNS6, METHOD + " + VNS-6", collect_tcp=True)
        row.update(metrics)
    except Exception as error:
        row["error"] = repr(error)
    return row


def _vns_rows(items, *, require_all=True):
    by_id = {item["name"]: item for item in items}
    rows = {}
    for saved in pipeline.experiment.read_rows("validation", directory=OUTPUT):
        name = saved["layout_id"]
        item = by_id.get(name)
        if (item is None or saved.get("error") or saved.get("method") != METHOD + " + VNS-6"
                or saved.get("seed") != str(SEED) or saved.get("gat_layers") != "2"
                or saved.get("evaluation_policy") != pipeline.SCOPE.reference_scheduler_policy_id
                or not comparison.matching_layout(saved, item)):
            continue
        result = {key: saved[key] for key in comparison.KEYS}
        for phase in ("initial", "final"):
            feasible = saved[f"{phase}_status"] == "FEASIBLE"
            result[f"{phase}_feasible"] = int(feasible)
            result[f"{phase}_cmax_s"] = comparison.number(saved[f"{phase}_cmax_s"], positive=True) if feasible else None
        result.update(zip(comparison.TIMES, (comparison.number(saved[key])
                                             for key in ("initialization_s", "vns_s", "total_s"))))
        result["runtime_environment"] = saved.get("runtime_environment", "")
        rows[name] = result
    if require_all and len(rows) != len(items):
        raise ValueError(f"only {len(rows)}/{len(items)} VNS-6 validation rows are complete")
    return rows


def validate_vns6(workers, limit=0):
    if not _gate_or_stop():
        return 2
    items = pipeline.validation_inputs()
    if limit:
        items = items[:limit]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    done = set(_vns_rows(items, require_all=False))
    pending = [item for item in items if item["name"] not in done]
    environment = pipeline.experiment.json_text(pipeline.base.resource_info(workers))

    def save(row):
        row["runtime_environment"] = environment
        pipeline.experiment.append_row("validation", row, directory=OUTPUT,
                                       fieldnames=cmax_rank.VALIDATION_FIELDS, allow_shards=True)
        if not row.get("error"):
            done.add(row["layout_id"])
        print("PER_ROBOT_VALIDATION", len(done), row["layout_id"], row.get("initial_cmax_s"),
              row.get("final_cmax_s"), row.get("error", ""), flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, _worker_init, _vns_job, save)
    return 0 if len(done) == len(items) else 1


def summarize():
    items = pipeline.validation_inputs()
    new = _vns_rows(items)
    reference = cmax_rank.read_validation(items)
    original = comparison.read_gnn(items)
    hga = comparison.read_hga(items)
    groups = {"new": new, "cmax_rank": reference, "original": original, "hga": hga}
    names = {"new": METHOD + " + VNS-6", "cmax_rank": "Cmax-Rank GNN", "original": "原始 GNN",
             "hga": "HGA-Revised-K5"}
    paired = sorted(set.intersection(*(set(group) for group in groups.values())))
    if len(paired) != len(items):
        raise ValueError(f"only {len(paired)}/{len(items)} methods are paired")
    checkpoint = torch.load(MODEL, map_location="cpu", weights_only=True)
    selected = checkpoint["selected_epoch"]
    record = checkpoint["history"][selected - 1]
    lines = ["# Cmax-Rank 固定分配 + HGA 逐机器人路线解码：500 组 VALIDATION", "",
             f"训练 {len(checkpoint['history'])} 轮，第 {selected} 轮内部留出损失最低，"
             f"训练/留出损失 {record['train_loss']:.4f} / {record['held_loss']:.4f}。"]

    def table(phase, title):
        lines.extend(["", f"## {title}", "", "| 方法 | 可行数 | Cmax 均值 / 中位数（秒） |", "|---|---:|---:|"])
        for key in ("new", "cmax_rank", "original", "hga"):
            values = [groups[key][name][f"{phase}_cmax_s"] for name in paired
                      if groups[key][name][f"{phase}_cmax_s"] is not None]
            lines.append(f"| {names[key]} | {len(values)}/{len(paired)} | {comparison.mean_median(values)} |")

    table("initial", "初始化")
    lines.extend(["", "| 新方法对照 | 双方可行 | 新方法胜／平／负 | 平均配对差（新减对照，秒） |",
                  "|---|---:|---:|---:|"])
    for key in ("cmax_rank", "original", "hga"):
        stats = comparison.paired_stats(new, groups[key], paired, "initial")
        lines.append(f"| {names[key]} | {stats['both']} | {stats['wins']}／{stats['ties']}／{stats['losses']} | "
                     f"{comparison.fmt(stats['mean_gap'])} |")
    table("final", "最终调度")
    lines.extend(["", "| 新方法对照 | 双方可行 | 新方法胜／平／负 | 平均配对差（新减对照，秒） |",
                  "|---|---:|---:|---:|"])
    for key in ("cmax_rank", "original", "hga"):
        stats = comparison.paired_stats(new, groups[key], paired, "final")
        lines.append(f"| {names[key]} | {stats['both']} | {stats['wins']}／{stats['ties']}／{stats['losses']} | "
                     f"{comparison.fmt(stats['mean_gap'])} |")
    lines.extend(["", "## 运行时间", "", "| 方法 | 初始化均值 | 搜索均值 | 总计均值（秒） |", "|---|---:|---:|---:|"])
    for key in ("new", "cmax_rank", "original", "hga"):
        cells = [comparison.mean_median([groups[key][name][field] for name in paired])
                 for field in comparison.TIMES]
        lines.append(f"| {names[key]} | " + " | ".join(cells) + " |")
    initial_stats = comparison.paired_stats(new, reference, paired, "initial")
    final_stats = comparison.paired_stats(new, reference, paired, "final")
    lines.extend(["", "## 结论", "",
                  f"1. GNN 是否学到 HGA 路线顺序和方向：内部留出联合动作准确率 "
                  f"{100 * record['held_token_accuracy']:.2f}%，其中焊缝选择 {100 * record['held_job_accuracy']:.2f}%。",
                  f"2. 固定 Cmax-Rank 分配后路线解码是否改善：初始 Cmax 相对 Cmax-Rank 的配对胜／平／负为 "
                  f"{initial_stats['wins']}／{initial_stats['ties']}／{initial_stats['losses']}，"
                  f"平均差 {comparison.fmt(initial_stats['mean_gap'])} 秒。",
                  f"3. 初始可行率是否恢复：新方法 {len([name for name in paired if new[name]['initial_cmax_s'] is not None])}/500，"
                  f"Cmax-Rank 497/500。",
                  f"4. 初始 Cmax 是否超过 Cmax-Rank：新方法均值 "
                  f"{comparison.mean_median([new[name]['initial_cmax_s'] for name in paired if new[name]['initial_cmax_s'] is not None])} 秒，"
                  f"Cmax-Rank 5506.40 / 5485.15 秒。",
                  f"5. VNS-6 最终是否超过 Cmax-Rank：最终配对胜／平／负 "
                  f"{final_stats['wins']}／{final_stats['ties']}／{final_stats['losses']}，"
                  f"平均差 {comparison.fmt(final_stats['mean_gap'])} 秒。",
                  f"6. 速度：新方法初始化均值 "
                  f"{comparison.mean_median([new[name]['initialization_s'] for name in paired])} 秒，"
                  f"总耗时均值 {comparison.mean_median([new[name]['total_s'] for name in paired])} 秒。"])
    pipeline.experiment.write_text(OUTPUT / "summary.md", "\n".join(lines) + "\n")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=("train", "validate-init", "init-summary", "validate-vns6", "summary"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--train-threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.stage == "train":
        return train(args.workers, args.train_threads, args.epochs, args.limit)
    if args.stage == "validate-init":
        return validate_init(args.workers, args.limit)
    if args.stage == "init-summary":
        return init_summary()
    if args.stage == "validate-vns6":
        return validate_vns6(args.workers, args.limit)
    return summarize()


if __name__ == "__main__":
    raise SystemExit(main())

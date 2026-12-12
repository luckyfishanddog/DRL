"""Cmax-Rank-conditioned route teachers.

Stage ``teachers`` freezes the Cmax-Rank ownership and optimises only the four
robot route sequences with the existing oriented proposal kernel restricted to
same-robot moves.  Every complete four-robot route is scored by the native TCP
scheduler.  Stage ``teacher-summary`` decides whether the fixed-ownership
teacher is materially better than the original route constructor; if it is not,
the GNN stages must not start.
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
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
from mrta_baselines.wag_vns import _home
from mrta_search.cmaxrank_fixed_route import optimize_fixed_ownership
from mrta_search.gnn_vns_br import FixedWorkspace, initial_assignment_graph
from mrta_search.per_robot_route_decoder import (
    JointPointerDecoder, JointRouteDecoder, canonical_jobs, home_times, job_features, load_joint_decoder,
)
from mrta_search.traditional_vns import _legacy_ownerships, _torch_threads

ROOT = pipeline.ROOT
OUTPUT = ROOT / "experiments/gnn_init_vns_k5_cmaxrank_conditioned_route"
TEACHERS = OUTPUT / "teachers"
SEED = pipeline.SEED
OWNERSHIPS = 4
TEACHER_FIELDS = (
    "layout_id", "geometry_seed", "atomic_task_count", "candidate_index", "source",
    "owners", "baseline_routes", "baseline_directions", "baseline_cmax_s", "baseline_feasible",
    "teacher_routes", "teacher_directions", "teacher_cmax_s", "teacher_feasible",
    "tcp_evaluations", "seed", "runtime_environment", "error",
)


def _teacher_job(item):
    rows = []
    try:
        model = pipeline._ASSIGNMENT_MODEL
        workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=model.normalization)
        with torch.inference_mode():
            logits = model(initial_assignment_graph(workspace))
        for index, (source, owners) in enumerate(itertools.islice(
                _legacy_ownerships(logits.softmax(dim=1).numpy(), SEED), OWNERSHIPS)):
            result = optimize_fixed_ownership(workspace, owners, seed=SEED + index)
            baseline, teacher = result["baseline"], result["teacher"]
            rows.append(dict(
                layout_id=item["name"], geometry_seed=item["geometry_seed"],
                atomic_task_count=item["atoms"], candidate_index=index, source=source,
                owners=json.dumps([int(value) for value in owners]),
                baseline_routes=json.dumps([[workspace.numeric.ids[int(job)] for job in route]
                                            for route in baseline["routes"]]),
                baseline_directions=json.dumps([list(map(int, row)) for row in baseline["bits"]]),
                baseline_cmax_s="" if baseline["cmax"] is None else baseline["cmax"],
                baseline_feasible=int(baseline["feasible"]),
                teacher_routes=json.dumps([[workspace.numeric.ids[int(job)] for job in route]
                                           for route in teacher["routes"]]),
                teacher_directions=json.dumps([list(map(int, row)) for row in teacher["bits"]]),
                teacher_cmax_s="" if teacher["cmax"] is None else teacher["cmax"],
                teacher_feasible=int(teacher["feasible"]),
                tcp_evaluations=result["tcp_evaluations"], seed=SEED, error="",
            ))
    except Exception as error:
        rows.append(dict(layout_id=item["name"], geometry_seed=item["geometry_seed"],
                         atomic_task_count=item["atoms"], error=repr(error)))
    return rows


def _done():
    return {(row["layout_id"], int(row["candidate_index"]))
            for row in pipeline.experiment.read_rows("teachers", directory=TEACHERS)
            if not row.get("error") and row.get("candidate_index") not in (None, "")}


def generate_teachers(workers, limit=0):
    items = pipeline.load_inputs()
    if limit:
        items = items[:limit]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    done = _done()
    names = Counter(name for name, _ in done)
    pending = [item for item in items if names[item["name"]] < OWNERSHIPS]
    environment = pipeline.experiment.json_text(pipeline.base.resource_info(workers))

    def save(rows):
        for row in rows:
            key = (row["layout_id"], int(row.get("candidate_index", -1)))
            if not row.get("error") and key in done:
                continue
            row["runtime_environment"] = environment
            pipeline.experiment.append_row("teachers", row, directory=TEACHERS,
                                           fieldnames=TEACHER_FIELDS, allow_shards=True)
            if not row.get("error"):
                done.add(key)
        print("CONDITIONED_TEACHERS", len({name for name, _ in done}), "/", len(items), flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, pipeline._assignment_worker_init,
                                  _teacher_job, save, initargs=(cmax_rank.MODEL,))
    return 0 if len({name for name, _ in done}) == len(items) else 1


def _rows():
    rows = []
    for row in pipeline.experiment.read_rows("teachers", directory=TEACHERS):
        if row.get("error"):
            continue
        rows.append(row)
    return rows


def teacher_summary():
    rows = _rows()
    baseline = [float(row["baseline_cmax_s"]) for row in rows if row["baseline_feasible"] == "1"]
    teacher = [float(row["teacher_cmax_s"]) for row in rows if row["teacher_feasible"] == "1"]
    common = [(float(row["baseline_cmax_s"]), float(row["teacher_cmax_s"])) for row in rows
              if row["baseline_feasible"] == "1" and row["teacher_feasible"] == "1"]
    wins = sum(b > t + 1e-8 for b, t in common)
    ties = sum(abs(b - t) <= 1e-8 for b, t in common)
    losses = len(common) - wins - ties
    converted = sum(row["baseline_feasible"] == "0" and row["teacher_feasible"] == "1" for row in rows)
    lost = sum(row["baseline_feasible"] == "1" and row["teacher_feasible"] == "0" for row in rows)
    calls = [int(row["tcp_evaluations"]) for row in rows]
    mean_baseline = sum(baseline) / len(baseline) if baseline else None
    mean_teacher = sum(teacher) / len(teacher) if teacher else None
    paired = sum(b - t for b, t in common) / len(common) if common else None
    improved = (len(teacher) >= len(baseline) and
                ((mean_teacher is not None and mean_baseline is not None
                  and mean_teacher < mean_baseline * .99 and wins > losses)
                 or converted >= max(1, len(rows) // 10)))
    lines = ["# Cmax-Rank 固定归属路线教师检查", "",
             f"候选归属 {len(rows)} 个（每个训练排样最多 {OWNERSHIPS} 个：1 Argmax + 3 概率采样）。", "",
             "| 项目 | 原始固定路线构造 | HGA 风格固定归属优化 |",
             "|---|---:|---:|",
             f"| 可行归属数 | {len(baseline)}/{len(rows)} | {len(teacher)}/{len(rows)} |",
             f"| 可行 Cmax 均值 | {comparison.fmt(mean_baseline)} | {comparison.fmt(mean_teacher)} |",
             f"| 可行 Cmax 中位数 | "
             f"{comparison.fmt(float(np.median(baseline)) if baseline else None)} | "
             f"{comparison.fmt(float(np.median(teacher)) if teacher else None)} |",
             f"| 平均 TCP 评价 | — | {comparison.fmt(sum(calls) / len(calls) if calls else None)} |", "",
             f"共同可行 {len(common)} 个；教师胜／平／负 **{wins}／{ties}／{losses}**；"
             f"平均 Cmax 变化 {comparison.fmt(paired)} 秒。", "",
             f"原始不可行、优化后可行：**{converted}** 个；原始可行、优化后不可行：{lost} 个。", "",
             f"判定：{'固定归属教师有实际改善，允许进入 GNN 训练。' if improved else '固定归属教师没有明显改善，停止，不训练 GNN。'}"
             ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(OUTPUT / "teacher_summary.md", "\n".join(lines) + "\n")
    print("CONDITIONED_TEACHER_SUMMARY", "PASS" if improved else "STOP", flush=True)
    return 0 if improved else 2


MODEL = ROOT / "models/tcp_event_v1/gnn_init_vns_k5_cmaxrank_conditioned_route/route_decoder.pt"
EPOCHS = 24
BATCH = 32
METHOD = "Cmax-Rank-conditioned HGA teacher + joint route decoder"
HISTORY_FIELDS = ("epoch", "train_loss", "held_loss", "train_token_accuracy", "held_token_accuracy",
                  "held_job_accuracy", "held_tcp_feasible", "held_tcp_cmax_s", "epoch_s", "selected")
_TIME_REF, _LENGTH_REF, _BOUNDS = 1., 1., ((0., 20.), (0., 12.))


def _sequence(routes, directions, rng):
    pointers = [0] * 4
    jobs, bits = [], []
    remaining = sum(len(row) for row in routes)
    while remaining:
        choices = [robot for robot in range(4) if pointers[robot] < len(routes[robot])]
        robot = choices[rng.randrange(len(choices))]
        jobs.append(int(routes[robot][pointers[robot]]))
        bits.append(int(directions[robot][pointers[robot]]))
        pointers[robot] += 1
        remaining -= 1
    return np.asarray(jobs, np.int64), np.asarray(bits, np.int64)


def _prepare_layout(item, rows, encoder):
    workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=encoder.normalization)
    with torch.no_grad():
        encoded = encoder.encode(initial_assignment_graph(workspace)).float()
    atoms = len(workspace.atom_nodes)
    w = workspace.numeric
    prefix = np.concatenate((np.zeros((1, encoded.shape[1]), np.float32),
                             np.cumsum(encoded[:atoms].numpy(), axis=0)), axis=0).astype(np.float32)
    layout = dict(
        name=item["name"], atoms=atoms, taskset=item["taskset"],
        prefix=prefix, robot_emb=encoded[atoms:atoms + 4].numpy().astype(np.float32),
        points=w.points.astype(np.float32), processing=w.processing.astype(np.float32),
        eligible_count=(w.eligible.sum(axis=1) / 4.).astype(np.float32),
        parent=w.parent_index.astype(np.int64),
        starts=w.fixed_starts.astype(np.int64), stops=w.fixed_stops.astype(np.int64),
        u_start=np.asarray([task.u_start for task in item["taskset"].tasks], np.float32),
        u_end=np.asarray([task.u_end for task in item["taskset"].tasks], np.float32),
        home_travel=workspace.home_travel.astype(np.float32),
        home_xy=np.asarray([_home(r, workspace.config) for r in range(4)], np.float32),
        examples=[],
    )
    for row in rows:
        if row.get("teacher_feasible") != "1":
            continue
        owners = np.asarray(json.loads(row["owners"]), np.int64)
        teacher = [np.asarray([workspace.index[job] for job in lane], np.int64)
                   for lane in json.loads(row["teacher_routes"])]
        teacher_bits = [np.asarray(direction, np.int64) for direction in json.loads(row["teacher_directions"])]
        baseline = [np.asarray([workspace.index[job] for job in lane], np.int64)
                    for lane in json.loads(row["baseline_routes"])]
        baseline_bits = [np.asarray(direction, np.int64)
                         for direction in json.loads(row["baseline_directions"])]
        canonical = canonical_jobs(workspace, owners)
        for robot in range(4):
            if set(map(int, teacher[robot])) != set(map(int, canonical[robot])):
                raise ValueError(f"{item['name']}: teacher jobs are not canonical owned runs")
        jobs = np.unique(np.concatenate(canonical)).astype(np.int64)
        position = {int(job): index for index, job in enumerate(jobs)}
        owner = np.zeros(len(jobs), np.int64)
        for robot in range(4):
            for job in canonical[robot]:
                owner[position[int(job)]] = robot
        teacher_sequences = [np.asarray([position[int(job)] for job in teacher[robot]], np.int64)
                             for robot in range(4)]
        baseline_sequences = [np.asarray([position[int(job)] for job in baseline[robot]], np.int64)
                              for robot in range(4)]
        baseline_ok = row.get("baseline_feasible") == "1"
        teacher_cmax = float(row["teacher_cmax_s"])
        if not baseline_ok:
            rank = 1
        else:
            baseline_cmax = float(row["baseline_cmax_s"])
            rank = 1 if teacher_cmax < baseline_cmax - 1e-8 else -1 if baseline_cmax < teacher_cmax - 1e-8 else 0
        layout["examples"].append(dict(
            jobs=jobs, owner=owner, teacher=teacher_sequences, teacher_bits=teacher_bits,
            baseline=baseline_sequences, baseline_bits=baseline_bits, rank=rank,
            weight=1.0, teacher_cmax=teacher_cmax,
        ))
    return layout


def _prepare(rows_by_layout, items, encoder, label):
    started = time.perf_counter()
    layouts = []
    for index, item in enumerate(items):
        rows = rows_by_layout.get(item["name"])
        if not rows:
            continue
        layouts.append(_prepare_layout(item, rows, encoder))
        if (index + 1) % 100 == 0 or index + 1 == len(items):
            print("CONDITIONED_PREP", label, f"{index + 1}/{len(items)}",
                  round(time.perf_counter() - started, 1), flush=True)
    return layouts


def _collate(examples, rng):
    records = []
    for layout, example in examples:
        teacher = _sequence(example["teacher"], example["teacher_bits"], rng)
        baseline = (_sequence(example["baseline"], example["baseline_bits"], rng)
                    if example["rank"] else (np.empty(0, np.int64), np.empty(0, np.int64)))
        records.append((layout, example, teacher, baseline))
    jobs_max = max(len(example["jobs"]) for _, example, _, _ in records)
    steps_max = max(len(teacher[0]) for _, _, teacher, _ in records)
    batch = len(records)
    feature = np.zeros((batch, jobs_max, 73), np.float32)
    points = np.zeros((batch, jobs_max, 2, 2), np.float32)
    parent = np.zeros((batch, jobs_max), np.int64)
    u_start = np.zeros((batch, jobs_max), np.float32)
    u_end = np.zeros((batch, jobs_max), np.float32)
    home_time = np.zeros((batch, 4, jobs_max, 2), np.float32)
    home_xy = np.zeros((batch, 4, 2), np.float32)
    robot = np.zeros((batch, 4, 64), np.float32)
    context = np.zeros((batch, 73), np.float32)
    owner = np.zeros((batch, jobs_max), np.int64)
    target = np.zeros((batch, steps_max), np.int64)
    direction = np.zeros((batch, steps_max), np.int64)
    baseline_target = np.zeros((batch, steps_max), np.int64)
    baseline_direction = np.zeros((batch, steps_max), np.int64)
    length = np.zeros(batch, np.int64)
    baseline_length = np.zeros(batch, np.int64)
    rank = np.zeros(batch, np.int64)
    weight = np.ones(batch, np.float32)
    job_mask = np.zeros((batch, jobs_max), bool)
    for index, (layout, example, teacher, baseline_sequence) in enumerate(records):
        jobs = example["jobs"]
        count = len(jobs)
        feature[index, :count] = job_features(
            layout["prefix"], layout["points"], layout["processing"], layout["eligible_count"],
            layout["u_start"], layout["u_end"], layout["starts"], layout["stops"], jobs,
            _TIME_REF, _LENGTH_REF, _BOUNDS)
        points[index, :count] = layout["points"][jobs]
        parent[index, :count] = layout["parent"][jobs]
        u_start[index, :count] = layout["u_start"][layout["starts"][jobs]]
        u_end[index, :count] = layout["u_end"][layout["stops"][jobs] - 1]
        for r in range(4):
            home_time[index, r, :count] = home_times(layout["home_travel"], layout["starts"],
                                                     layout["stops"], jobs, r)
        home_xy[index] = layout["home_xy"]
        robot[index] = layout["robot_emb"]
        context[index] = feature[index, :count].mean(axis=0)
        owner[index, :count] = example["owner"]
        target[index, :len(teacher[0])] = teacher[0]
        direction[index, :len(teacher[0])] = teacher[1]
        length[index] = len(teacher[0])
        if len(baseline_sequence[0]):
            baseline_target[index, :len(baseline_sequence[0])] = baseline_sequence[0]
            baseline_direction[index, :len(baseline_sequence[0])] = baseline_sequence[1]
            baseline_length[index] = len(baseline_sequence[0])
        rank[index] = example["rank"]
        weight[index] = example["weight"]
        job_mask[index, :count] = True
    return dict(
        feature=torch.from_numpy(feature), points=torch.from_numpy(points), parent=torch.from_numpy(parent),
        u_start=torch.from_numpy(u_start), u_end=torch.from_numpy(u_end),
        home_time=torch.from_numpy(home_time), home_xy=torch.from_numpy(home_xy),
        robot=torch.from_numpy(robot), context=torch.from_numpy(context), owner=torch.from_numpy(owner),
        target=torch.from_numpy(target), direction=torch.from_numpy(direction),
        length=torch.from_numpy(length), weight=torch.from_numpy(weight),
        job_mask=torch.from_numpy(job_mask), rank=torch.from_numpy(rank),
        baseline_target=torch.from_numpy(baseline_target),
        baseline_direction=torch.from_numpy(baseline_direction),
        baseline_length=torch.from_numpy(baseline_length),
    )


def _batch_loss(model, batch, rng, step):
    loss, correct, jobs_correct, count, denominator = model(batch)
    extra = loss.new_zeros(())
    rank = batch["rank"]
    if step % 4 == 0 and bool(rank.ne(0).any()):
        teacher_logp = model.sequence_log_prob(batch)
        baseline = dict(batch, target=batch["baseline_target"], direction=batch["baseline_direction"],
                        length=batch["baseline_length"])
        baseline_logp = model.sequence_log_prob(baseline)
        valid = rank.ne(0)
        gap = (teacher_logp - baseline_logp)[valid] * rank[valid].float()
        extra = extra + .2 * torch.nn.functional.softplus(-gap).mean()
    if step % 5 == 0:
        prefix_jobs, prefix_dirs = model.generate_prefix(batch, 5)
        mixed_target = batch["target"].clone()
        mixed_direction = batch["direction"].clone()
        for index in range(batch["target"].shape[0]):
            length = int(batch["length"][index])
            keep = min(5, length)
            used = set(int(value) for value in prefix_jobs[index, :keep])
            sequence = [(int(prefix_jobs[index, k]), int(prefix_dirs[index, k])) for k in range(keep)]
            for step_index in range(length):
                job = int(batch["target"][index, step_index])
                if job not in used:
                    sequence.append((job, int(batch["direction"][index, step_index])))
                    used.add(job)
            if len(sequence) == length and len({job for job, _ in sequence}) == length:
                for step_index, (job, direction) in enumerate(sequence):
                    mixed_target[index, step_index] = job
                    mixed_direction[index, step_index] = direction
        mixed = dict(batch, target=mixed_target, direction=mixed_direction)
        extra = extra + .5 * model(mixed)[0]
    return loss + extra, correct, jobs_correct, count, denominator


def _epoch(model, examples, layouts, optimizer=None, seed=None):
    fitting = optimizer is not None
    model.train(fitting)
    order = list(examples)
    rng = random.Random(seed if seed is not None else 0)
    if fitting:
        rng.shuffle(order)
    total = correct = jobs = count = 0.
    weight = 0.
    with torch.set_grad_enabled(fitting):
        for start in range(0, len(order), BATCH):
            chunk = order[start:start + BATCH]
            batch = _collate([(layouts[index], layouts[index]["examples"][example]) for index, example in chunk], rng)
            loss, correct_n, jobs_n, count_n, weight_n = _batch_loss(model, batch, rng, start // BATCH)
            if fitting:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            total += float(loss.detach()) * max(1., float(weight_n))
            weight += max(1., float(weight_n))
            correct += int(correct_n)
            jobs += int(jobs_n)
            count += int(count_n)
    return dict(loss=total / max(1e-9, weight), token_accuracy=correct / max(1, count),
                job_accuracy=jobs / max(1, count))


def _train_rows():
    rows = _rows()
    grouped = {}
    for row in rows:
        grouped.setdefault(row["layout_id"], []).append(row)
    return grouped


def _examples(layouts):
    return [(index, example) for index, layout in enumerate(layouts)
            for example in range(len(layout["examples"]))]


def train(workers, train_threads, epochs=EPOCHS, limit=0):
    if not limit and MODEL.exists():
        saved = torch.load(MODEL, map_location="cpu", weights_only=True)
        if len(saved.get("history", [])) >= epochs:
            print("CONDITIONED_TRAIN_ALREADY_COMPLETE", len(saved["history"]), flush=True)
            return 0
    source = pipeline._read_assignment_checkpoint(cmax_rank.MODEL, 2)
    normalization = source["settings"]["normalization"]
    global _TIME_REF, _LENGTH_REF, _BOUNDS
    _TIME_REF, _LENGTH_REF = float(normalization["time_ref"]), float(normalization["length_ref"])
    _BOUNDS = (tuple(normalization["x_bounds"]), tuple(normalization["y_bounds"]))
    encoder = pipeline._load_assignment_model(2, path=cmax_rank.MODEL)
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    items = pipeline.load_inputs()
    if limit:
        items = items[:limit]
    by_id = {item["name"]: item for item in items}
    grouped = _train_rows()
    train_names = [name for name in source["settings"]["training_layouts"] if name in by_id]
    held_names = [name for name in source["settings"]["held_train_layouts"] if name in by_id]
    train_layouts = _prepare(grouped, [by_id[name] for name in train_names], encoder, "train")
    held_layouts = _prepare(grouped, [by_id[name] for name in held_names], encoder, "held")
    train_examples = _examples(train_layouts)
    held_examples = _examples(held_layouts)
    if not train_examples:
        raise ValueError("no feasible teacher examples")
    print("CONDITIONED_DATA", len(train_examples), len(held_examples), flush=True)
    settings = dict(objective=METHOD, epochs=epochs, seed=SEED, batch=BATCH,
                    assignment_model=str(cmax_rank.MODEL), normalization=normalization,
                    model=dict(hidden=64, heads=4, layers=1, feedforward=128, direction=8, time_ref=_TIME_REF,
                               empty_speed=float(pipeline.CONFIG.empty_speed),
                               span=[float(pipeline.CONFIG.workspace_x[1] - pipeline.CONFIG.workspace_x[0]),
                                     float(pipeline.CONFIG.workspace_y[1] - pipeline.CONFIG.workspace_y[0])]))
    model = JointRouteDecoder(**settings["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    history, selected, best, best_state = [], 0, (-1, -math.inf, math.inf), None
    last_tcp = (0, None)
    if MODEL.exists():
        saved = torch.load(MODEL, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        history, selected, best, best_state = (saved["history"], saved["selected_epoch"],
                                               tuple(saved["best"]), saved["best_state"])
    with _torch_threads(train_threads):
        for epoch in range(len(history) + 1, epochs + 1):
            tick = time.perf_counter()
            train_metrics = _epoch(model, train_examples, train_layouts, optimizer, SEED + epoch)
            held_metrics = _epoch(model, held_examples, held_layouts)
            if epoch % 4 == 0 or epoch == epochs or not history:
                feasible, cmax = _held_tcp(model, held_layouts, held_examples, encoder)
                last_tcp = (feasible, cmax)
            else:
                feasible, cmax = last_tcp
            score = (feasible, -(cmax if cmax is not None else math.inf), -held_metrics["loss"])
            if score > best:
                selected, best, best_state = epoch, score, copy.deepcopy(model.state_dict())
            row = dict(epoch=epoch, train_loss=train_metrics["loss"], held_loss=held_metrics["loss"],
                       train_token_accuracy=train_metrics["token_accuracy"],
                       held_token_accuracy=held_metrics["token_accuracy"],
                       held_job_accuracy=held_metrics["job_accuracy"],
                       held_tcp_feasible=feasible, held_tcp_cmax_s=cmax,
                       epoch_s=time.perf_counter() - tick)
            history.append(row)
            MODEL.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(model="joint_pointer_v1", settings=settings, history=history,
                            selected_epoch=selected, best=list(best), best_state=best_state,
                            state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict()), MODEL)
            print("CONDITIONED_EPOCH", json.dumps(dict(row, selected=int(epoch == selected))), flush=True)
    buffer = [dict(row, selected=int(row["epoch"] == selected)) for row in history]
    with (OUTPUT / "training_history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS)
        writer.writeheader(); writer.writerows(buffer)
    print("CONDITIONED_TRAIN_COMPLETE", len(history), selected, str(MODEL), flush=True)
    return 0


def _held_tcp(model, layouts, examples, encoder, count=30):
    from mrta_baselines.hga import _repair_oriented_first
    model.eval()
    feasible, values = 0, []
    for layout_index, example_index in examples[:count]:
        layout = layouts[layout_index]
        example = layout["examples"][example_index]
        workspace = FixedWorkspace(layout["taskset"], pipeline.CONFIG, normalization=encoder.normalization)
        jobs = example["jobs"]
        feature = job_features(layout["prefix"], layout["points"], layout["processing"], layout["eligible_count"],
                               layout["u_start"], layout["u_end"], layout["starts"], layout["stops"], jobs,
                               _TIME_REF, _LENGTH_REF, _BOUNDS)
        home = np.stack([home_times(layout["home_travel"], layout["starts"], layout["stops"], jobs, r)
                         for r in range(4)])
        context = feature.mean(axis=0)
        routes, bits = model.decode(feature, layout["points"][jobs], layout["parent"][jobs],
                                    layout["u_start"][layout["starts"][jobs]],
                                    layout["u_end"][layout["stops"][jobs] - 1], home,
                                    layout["home_xy"], example["owner"], layout["robot_emb"], context)
        routes = [jobs[row] for row in routes]
        routes, bits = _repair_oriented_first(routes, bits, workspace.numeric.points, workspace.numeric.travel,
                                              workspace.numeric.parameters, len(workspace.numeric.processing))
        state = workspace.evaluate(routes, bits)
        if state.feasible:
            feasible += 1
            values.append(float(state.value))
    return feasible, (sum(values) / len(values) if values else None)


# 

BASELINE_CMAX = 5506.40
TARGET_CMAX = 5451.34
BASELINE_TIME = 2.51
MAX_TIME = 2.76
MIN_WINS = 25
INIT_FIELDS = ("layout_id", "geometry_seed", "atomic_task_count", "status", "native_code",
               "initial_cmax_s", "initialization_s", "wall_s", "tcp_evaluations", "candidates",
               "feasible_candidates", "deadlock_candidates", "conflict_candidates",
               "numeric_failure_candidates", "repair_evaluations", "runtime_environment", "error")


class JointAdapter:
    def __init__(self, workspace, encoder, decoder):
        self.workspace, self.decoder = workspace, decoder
        self.w = workspace.numeric
        with torch.no_grad():
            encoded = encoder.encode(initial_assignment_graph(workspace)).float()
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

    @torch.no_grad()
    def __call__(self, atoms, owners):
        canonical = canonical_jobs(self.workspace, owners)
        jobs = np.unique(np.concatenate(canonical)).astype(np.int64) if any(len(row) for row in canonical) \
            else np.empty(0, np.int64)
        if not len(jobs):
            return ([np.empty(0, np.int64) for _ in range(4)], [np.empty(0, np.int64) for _ in range(4)])
        position = {int(job): index for index, job in enumerate(jobs)}
        owner = np.zeros(len(jobs), np.int64)
        for robot in range(4):
            for job in canonical[robot]:
                owner[position[int(job)]] = robot
        feature = job_features(self.prefix, self.points, self.processing, self.eligible_count,
                               self.u_start, self.u_end, self.starts, self.stops, jobs,
                               _TIME_REF, _LENGTH_REF, _BOUNDS)
        home = np.stack([home_times(self.home_travel, self.starts, self.stops, jobs, r) for r in range(4)])
        context = feature.mean(axis=0)
        routes, bits = self.decoder.decode(
            feature, self.points[jobs], self.parent[jobs],
            self.u_start[self.starts[jobs]], self.u_end[self.stops[jobs] - 1],
            home, self.home_xy, owner, self.robot, context)
        routes = [jobs[row] for row in routes]
        from mrta_baselines.hga import _repair_oriented_first
        return _repair_oriented_first(routes, bits, self.w.points, self.w.travel, self.w.parameters,
                                      len(self.w.processing))


def _worker_init():
    pipeline.base.worker_init()
    torch.set_num_threads(1)
    global _ASSIGNMENT, _DECODER, _TIME_REF, _LENGTH_REF, _BOUNDS
    _ASSIGNMENT = pipeline._load_assignment_model(2, path=cmax_rank.MODEL)
    _DECODER, _ = load_joint_decoder(MODEL)
    normalization = _ASSIGNMENT.normalization
    _TIME_REF, _LENGTH_REF = float(normalization.time_ref), float(normalization.length_ref)
    _BOUNDS = (tuple(normalization.x_bounds), tuple(normalization.y_bounds))


def _initial_job(item):
    from mrta_search.traditional_vns import initialize_assignment
    row = dict(layout_id=item["name"], geometry_seed=item["geometry_seed"], atomic_task_count=item["atoms"],
               status="ERROR", native_code=None, initial_cmax_s=None, initialization_s=None, wall_s=None,
               tcp_evaluations=0, candidates=0, feasible_candidates=0, deadlock_candidates=0,
               conflict_candidates=0, numeric_failure_candidates=0, repair_evaluations=0, error="")
    started = time.perf_counter()
    try:
        workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=_ASSIGNMENT.normalization)
        initial = initialize_assignment(workspace, SEED, _ASSIGNMENT,
                                        sequence_decoder=lambda ws: JointAdapter(ws, _ASSIGNMENT, _DECODER))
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
        raise ValueError(f"only {len(rows)}/{len(items)} initial rows complete")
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
        print("CONDITIONED_INITIAL", len(done), row["layout_id"], row.get("initial_cmax_s"),
              row.get("error", ""), flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, _worker_init, _initial_job, save)
    return 0 if len(done) == len(items) else 1


def init_summary():
    items = pipeline.validation_inputs()
    rows = _initial_rows(items)
    reference = cmax_rank.read_validation(items)
    new = [float(row["initial_cmax_s"]) for row in rows.values() if row["initial_cmax_s"] not in (None, "")]
    both = [(float(rows[name]["initial_cmax_s"]), float(reference[name]["initial_cmax_s"])) for name in rows
            if rows[name]["initial_cmax_s"] not in (None, "")
            and reference.get(name, {}).get("initial_cmax_s") is not None]
    wins = sum(a < b for a, b in both)
    ties = sum(abs(a - b) <= 1e-8 for a, b in both)
    losses = len(both) - wins - ties
    mean = sum(new) / len(new) if new else math.inf
    average_time = sum(float(row["initialization_s"]) for row in rows.values()) / len(rows)
    met = (len(new) >= 497 and mean < TARGET_CMAX and wins - losses >= MIN_WINS
           and average_time <= MAX_TIME)
    lines = ["# Cmax-Rank 条件路线教师 + 联合解码初始化", "",
             "| 方法 | 可行数 | 初始 Cmax 均值 / 中位数 | 初始化耗时均值 |",
             "|---|---:|---:|---:|",
             f"| 新方法 | {len(new)}/{len(items)} | {comparison.mean_median(new)} | {average_time:.2f} |",
             f"| Cmax-Rank | 497/{len(items)} | {comparison.mean_median([value for _, value in both])} | {BASELINE_TIME:.2f} |", "",
             f"共同可行 {len(both)}；胜／平／负 **{wins}／{ties}／{losses}**；平均差 "
             f"{comparison.fmt(sum(a - b for a, b in both) / len(both) if both else None)} 秒。", "",
             f"原生 TCP 可行/冲突/死锁候选：{sum(int(row['feasible_candidates']) for row in rows.values())} / "
             f"{sum(int(row['conflict_candidates']) for row in rows.values())} / "
             f"{sum(int(row['deadlock_candidates']) for row in rows.values())}；"
             f"评价总数 {sum(int(row['tcp_evaluations']) for row in rows.values())}。", "",
             "## 门槛", "",
             f"可行数 ≥497：{len(new)}（{'达到' if len(new) >= 497 else '未达到'}）；"
             f"均值 < {TARGET_CMAX:.2f}：{mean:.2f}（{'达到' if mean < TARGET_CMAX else '未达到'}）；"
             f"胜-负 ≥ {MIN_WINS}：{wins - losses}（{'达到' if wins - losses >= MIN_WINS else '未达到'}）；"
             f"耗时 ≤ {MAX_TIME:.2f}：{average_time:.2f}（{'达到' if average_time <= MAX_TIME else '未达到'}）。", "",
             f"判定：{'四个门槛全部达到，允许进入 VNS-6。' if met else '未全部达到，停止，不运行 VNS-6。'}"]
    pipeline.experiment.write_text(OUTPUT / "initial_summary.md", "\n".join(lines) + "\n")
    print("CONDITIONED_INIT_SUMMARY", "PASS" if met else "STOP", flush=True)
    return 0 if met else 2




def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=("teachers", "teacher-summary", "train", "validate-init", "init-summary"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--train-threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.stage == "teachers":
        return generate_teachers(args.workers, args.limit)
    if args.stage == "teacher-summary":
        return teacher_summary()
    if args.stage == "train":
        return train(args.workers, args.train_threads, args.epochs, args.limit)
    if args.stage == "validate-init":
        return validate_init(args.workers, args.limit)
    return init_summary()


if __name__ == "__main__":
    raise SystemExit(main())

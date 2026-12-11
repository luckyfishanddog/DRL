"""Jointly learn HGA assignment, route, direction and Cmax ranking targets."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from statistics import mean

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison
import run_k5_cmax_rank_gnn as cmax_rank

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mrta_baselines.hga import _merge_fixed_arrays
from mrta_baselines.wag_vns import _home
from mrta_search.gnn_vns_br import AssignmentGAT, FeatureConfig, FixedWorkspace, initial_assignment_graph
from mrta_search.traditional_vns import INITIAL_EVALUATIONS, Initialization, VNS6, _state_score
from mrta_search.traditional_vns import _torch_threads


OUTPUT = pipeline.ROOT / "experiments/gnn_init_vns_k5_hga_route_joint"
MODEL_ROOT = pipeline.ROOT / "models/tcp_event_v1/gnn_init_vns_k5_hga_route_joint"
VARIANT = os.environ.get("HGA_ROUTE_VARIANT", "A")
MODEL = MODEL_ROOT / "A" / "route_joint.pt"
METHOD = "HGA-Route-Joint-GNN"
EPOCHS, RANK_WEIGHT, BEAM_WIDTH = 24, .1, 12
REPLAY_STEPS, ACTIONS_PER_STEP = 8, 16
ASSIGNMENT_WEIGHT, ACTION_WEIGHT = .35, 1.0
EMPTY = ((), (), (), ())
TCP_FIELDS = (*cmax_rank.VALIDATION_FIELDS, "initial_tcp_s", "initial_routes")
HISTORY_FIELDS = ("epoch", "train_assignment", "train_imitation", "train_rank", "train_total",
                  "held_assignment", "held_imitation", "held_rank", "held_total",
                  "held_assignment_accuracy", "held_rank_accuracy", "epoch_s", "selected")


def arrays(routes):
    genes = [np.asarray(row, dtype=np.int64) for row in routes]
    return [row // 2 for row in genes], [row % 2 for row in genes]


def packed(routes, bits):
    return tuple(tuple(map(int, 2 * row + directions)) for row, directions in zip(routes, bits, strict=True))


class RouteProblem:
    """Candidate job spans and directed gap features over the existing fixed catalog."""

    def __init__(self, workspace):
        self.workspace = workspace
        self.w = w = workspace.numeric
        self.count = len(w.atomic_nodes)
        self.full = (1 << self.count) - 1
        self.spans = tuple(((1 << int(hi - lo)) - 1) << int(lo)
                           for lo, hi in zip(w.fixed_starts, w.fixed_stops))
        self.by_atom = [[] for _ in range(self.count)]
        for job, (lo, hi) in enumerate(zip(w.fixed_starts, w.fixed_stops)):
            if w.eligible[job].any():
                for atom in range(lo, hi):
                    self.by_atom[atom].append(job)
        xc = w.points[w.atomic_nodes, :, 0].mean(axis=1)
        yc = w.points[w.atomic_nodes, :, 1].mean(axis=1)
        duration = w.processing[w.atomic_nodes]
        degree = w.eligible[w.atomic_nodes].sum(axis=1)
        self.orders = (np.lexsort((xc, -duration, degree)), np.lexsort((yc, -duration)),
                       *(np.lexsort((-duration, key // 3., degree)) for key in (xc, -xc, yc, -yc)))
        self.home = np.asarray([_home(r, workspace.config) for r in range(4)])
        self.xy = np.asarray((np.ptp(workspace.config.workspace_x), np.ptp(workspace.config.workspace_y)))
        self.scale = workspace.scale
        low, high = w.points.min(axis=1), w.points.max(axis=1)
        self.low, self.high = low, high
        distance = np.maximum(low[:, None] - high[None], low[None] - high[:, None])
        self.near = (distance < workspace.config.opposing_rail_dd).all(axis=2)

    def anchor_jobs(self, covered, order):
        jobs = set()
        anchors = 0
        for atom in order:
            if covered & (1 << int(atom)):
                continue
            jobs.update(job for job in self.by_atom[atom] if not covered & self.spans[job])
            anchors += 1
            if anchors == 3:
                break
        return sorted(jobs)

    def actions(self, routes, covered, order):
        jobs = self.anchor_jobs(covered, order)
        blocks = []
        for r, route in enumerate(routes):
            legal = np.asarray([job for job in jobs if self.w.eligible[job, r]], dtype=np.int64)
            if len(legal):
                width = 2 * (len(route) + 1)
                blocks.append(np.column_stack((np.repeat(legal, width), np.full(len(legal) * width, r),
                                               np.tile(np.repeat(np.arange(len(route) + 1), 2), len(legal)),
                                               np.tile((0, 1), len(legal) * width // 2))))
        return np.concatenate(blocks)

    def profile(self, routes):
        w = self.w
        nodes, bits = arrays(routes)
        work, deadhead, low, high = np.zeros((4, 4))
        first, last = self.home.copy(), self.home.copy()
        sequences = []
        for r, (row, ds) in enumerate(zip(nodes, bits)):
            if not len(row):
                sequences.append(np.empty((0, 9), np.float32))
                continue
            start, end = w.points[row, ds], w.points[row, 1 - ds]
            inbound = np.r_[np.linalg.norm(start[0] - self.home[r]) / self.workspace.config.empty_speed,
                            w.travel[row[:-1], row[1:], ds[:-1], ds[1:]]]
            first[r], last[r] = start[0], end[-1]
            work[r], deadhead[r] = w.processing[row].sum(), inbound.sum()
            low[r], high[r] = self.low[row, 0].min(), self.high[row, 0].max()
            clock = (inbound + w.processing[row]).cumsum() / self.scale
            sequences.append(np.column_stack((start / self.xy, end / self.xy, clock,
                                               inbound / self.scale, w.processing[row] / self.scale,
                                               np.arange(len(row)) / max(1, len(row) - 1), ds)).astype(np.float32))
        return nodes, work, deadhead, first, last, low, high, sequences

    def action_rows(self, routes, actions, covered):
        w = self.w
        nodes, work, deadhead, first, last, low, high, _ = self.profile(routes)
        jobs, robots, positions, bits = actions.T
        count = np.asarray(list(map(len, routes)))
        previous, following = np.full((2, len(actions)), -1, dtype=np.int64)
        for r, row in enumerate(routes):
            padded = np.asarray((-1, *row, -1))
            select = robots == r
            previous[select], following[select] = padded[positions[select]], padded[positions[select] + 1]
        start, end = w.points[jobs, bits], w.points[jobs, 1 - bits]
        left = np.where(previous[:, None] >= 0, w.points[previous // 2, 1 - previous % 2], self.home[robots])
        right = w.points[following // 2, following % 2]
        delta = (np.linalg.norm(start - left, axis=1) +
                 np.where(following >= 0, np.linalg.norm(end - right, axis=1) - np.linalg.norm(left - right, axis=1), 0.)
                 ) / self.workspace.config.empty_speed
        loads = work + deadhead
        projected = np.broadcast_to(loads, (len(jobs), 4)).copy()
        projected[np.arange(len(jobs)), robots] += delta + w.processing[jobs]
        peer = robots ^ 1
        sd = self.workspace.config.same_rail_sd
        rail = np.where(robots % 2 == 0, self.high[jobs, 0] + sd - low[peer],
                        high[peer] + sd - self.low[jobs, 0])
        rail = np.where(count[peer] > 0, np.maximum(rail, 0.) / self.xy[0], 0.)
        opposite = np.zeros(len(jobs))
        for r in range(4):
            select = robots // 2 != r // 2
            if len(nodes[r]) and select.any():
                opposite[select] += self.near[jobs[select, None], nodes[r]].sum(axis=1)
        features = np.column_stack((
            projected / self.scale, work[robots] / self.scale, deadhead[robots] / self.scale,
            delta / self.scale, w.processing[jobs] / self.scale,
            np.full(len(jobs), covered.bit_count() / self.count),
            positions / np.maximum(count[robots], 1), count[robots] / self.count,
            (w.fixed_stops[jobs] - w.fixed_starts[jobs]) / self.count, w.eligible[jobs].sum(axis=1) / 4,
            start / self.xy, end / self.xy, first[robots] / self.xy, last[robots] / self.xy,
            bits, np.where(previous >= 0, previous % 2, -1),
            np.where(following >= 0, following % 2, -1), rail, opposite / self.count,
            (positions == 0), (positions == count[robots]),
        )).astype(np.float32)
        indices = np.column_stack((jobs, robots, previous // 2, following // 2))
        return indices, features

    def insert(self, routes, action):
        job, robot, gap, direction = map(int, action)
        route = routes[robot]
        proposed = list(routes)
        proposed[robot] = route[:gap] + (2 * job + direction,) + route[gap:]
        w = self.w
        nodes, bits = arrays(proposed)
        return packed(*_merge_fixed_arrays(nodes, bits, w.fixed_starts, w.fixed_stops, w.fixed_lookup))

    def complete_inputs(self, routes):
        jobs = max(1, max(len(route) for plan in routes for route in plan))
        ids = np.full((len(routes), 4, jobs), -1, dtype=np.int32)
        features = np.zeros((len(routes), 4, jobs, 9), np.float32)
        totals = np.zeros((len(routes), 4, 6), np.float32)
        for i, plan in enumerate(routes):
            nodes, work, move, _, _, low, high, sequences = self.profile(plan)
            for r, row in enumerate(nodes):
                ids[i, r, :len(row)] = row
                features[i, r, :len(row)] = sequences[r]
                peer = r ^ 1
                left = r - r % 2
                overlap = (max(0., high[left] + self.workspace.config.same_rail_sd - low[left + 1]) / self.xy[0]
                           if len(row) and len(nodes[peer]) else 0.)
                cross = (sum(self.near[row[:, None], nodes[s]].sum() for s in range(4) if r // 2 != s // 2)
                         / self.count ** 2 if len(row) else 0.)
                totals[i, r] = (work[r] / self.scale, move[r] / self.scale, len(row) / self.count,
                                overlap, cross, (work[r] + move[r]) / self.scale)
        return ids, features, totals


class RouteGAT(nn.Module):
    def __init__(self, normalization):
        super().__init__()
        self.encoder = AssignmentGAT(normalization=normalization, gat_layers=2)
        # The shared AssignmentGAT is deliberately trainable. Route and
        # assignment losses must update the same encoder parameters.
        self.compress = nn.Linear(64, 16)
        self.action_head = nn.Sequential(nn.Linear(4 * 16 + 28, 64), nn.ELU(), nn.Linear(64, 1))
        self.sequence = nn.Conv1d(16 + 9, 32, 3, padding=1)
        self.route_rank = nn.Sequential(nn.Linear(4 * (64 + 6), 64), nn.ELU(), nn.Linear(64, 1))


class JointRouteGAT(RouteGAT):
    def assignment_logits(self, graph):
        return self.encoder(graph)

    @property
    def normalization(self):
        return self.encoder.normalization

    def embedding_tables(self, encoded, first, last):
        reduced = self.compress(encoded)
        atoms, robots = reduced[:-4], reduced[-4:]
        return (atoms[first] + atoms[last]) * .5, robots

    def action_scores(self, table, indices, features):
        jobs, robots = table
        neighbors = indices[..., 2:]
        context = jobs[neighbors.clamp_min(0)] * neighbors.ge(0).unsqueeze(-1)
        return self.action_head(torch.cat((jobs[indices[..., 0]], robots[indices[..., 1]],
                                           context.flatten(-2), features), dim=-1)).squeeze(-1)

    def route_scores(self, table, ids, features, totals):
        mask = ids.ge(0)
        tokens = torch.cat((table[0][ids.clamp_min(0)], features), dim=-1) * mask.unsqueeze(-1)
        count, _, width = ids.shape
        h = F.elu(self.sequence(tokens.reshape(count * 4, width, -1).transpose(1, 2)))
        active = mask.reshape(count * 4, 1, width)
        avg = (h * active).sum(dim=-1) / active.sum(dim=-1).clamp_min(1)
        peak = h.masked_fill(~active, -torch.inf).amax(dim=-1)
        peak = torch.where(active.any(dim=-1), peak, 0.)
        routes = torch.cat((avg, peak), dim=-1).reshape(count, 4, -1)
        return self.route_rank(torch.cat((routes, totals), dim=-1).flatten(1)).squeeze(-1)


def encode(encoder, problem):
    workspace, w = problem.workspace, problem.w
    atom_indices = np.asarray([workspace.atom_index[int(node)] for node in w.atomic_nodes])
    with torch.no_grad():
        encoded = encoder.encode(initial_assignment_graph(workspace))
    return encoded, torch.from_numpy(atom_indices[w.fixed_starts]), torch.from_numpy(atom_indices[w.fixed_stops - 1])


class ExpandedRouteProblem(RouteProblem):
    """Variant B candidate set using all early uncovered jobs up to a cap."""
    def anchor_jobs(self, covered, order):
        jobs = set()
        anchors = 0
        for atom in order:
            if covered & (1 << int(atom)):
                continue
            jobs.update(job for job in self.by_atom[atom] if not covered & self.spans[job])
            anchors += 1
            if anchors == 8:
                break
        return sorted(jobs)


def teacher_plans(problem, teacher):
    """Reconstitute oriented jobs and validate the saved atom mapping without dispatch."""
    final = dict(json.loads(teacher["solution"]), cmax_s=float(teacher["final_cmax_s"]))
    sources = [final, *(row for row in json.loads(teacher["sampled_candidates"])
                        if row["status"] == "feasible" and row["cmax_s"] is not None
                        and math.isfinite(row["cmax_s"]) and row["cmax_s"] > 0)]
    plans = {}
    workspace, w = problem.workspace, problem.w
    for row in sources:
        routes = [np.array([workspace.index[job] for job in route], np.int64) for route in row["routes"]]
        bits = [np.asarray(directions, np.int64) for directions in row["directions"]]
        workspace.validate(routes, bits)
        assigned = {workspace.taskset.tasks[atom].task_id: robot for robot, route in enumerate(routes)
                    for job in route for atom in workspace.job_atoms[job]}
        if assigned != row["assignments"]:
            raise ValueError("Teacher routes and atomic robot assignments disagree")
        plan = packed(routes, bits)
        plans[plan] = min(plans.get(plan, math.inf), comparison.number(row["cmax_s"], positive=True))
    return sorted(plans.items(), key=lambda entry: entry[1])


def replay(problem, plan, order):
    """Produce the exact teacher by inserting oriented jobs into their projected ranks."""
    origin = {}
    for robot, route in enumerate(plan):
        for position, gene in enumerate(route):
            job, bit = divmod(gene, 2)
            for atom in range(problem.w.fixed_starts[job], problem.w.fixed_stops[job]):
                origin[atom] = (robot, position, job, bit)
    partial = [[], [], [], []]
    covered = 0
    for atom in order:
        if covered & (1 << int(atom)):
            continue
        robot, position, job, bit = origin[atom]
        gap = sum(old_position < position for old_position, _ in partial[robot])
        yield tuple(tuple(gene for _, gene in line) for line in partial), covered, (job, robot, gap, bit)
        partial[robot].insert(gap, (position, 2 * job + bit))
        covered |= problem.spans[job]
    if tuple(tuple(gene for _, gene in line) for line in partial) != plan or covered != problem.full:
        raise ValueError("Teacher replay did not reproduce the complete directed route")


def replay_examples(problem, plan, order, rng):
    trace = list(replay(problem, plan, order))
    steps = np.unique(np.linspace(0, len(trace) - 1, REPLAY_STEPS, dtype=int))
    result = []
    for step in steps:
        partial, covered, action = trace[step]
        actions = problem.actions(partial, covered, order)
        positive = np.flatnonzero((actions == action).all(axis=1))
        if len(positive) != 1:
            raise ValueError("Teacher action is missing from the legal joint actions")
        correct = int(positive[0])
        eligible = np.flatnonzero(np.arange(len(actions)) != correct)
        similar = eligible[(actions[eligible, 0] == action[0]) & (actions[eligible, 1] == action[1])]
        hard = rng.choice(similar, min(len(similar), (ACTIONS_PER_STEP - 1) // 2), replace=False)
        other = np.setdiff1d(eligible, hard, assume_unique=True)
        sample = rng.choice(other, min(len(other), ACTIONS_PER_STEP - 1 - len(hard)), replace=False)
        indices, features = problem.action_rows(partial, actions[np.r_[correct, hard, sample]], covered)
        n = len(indices)
        result.append((np.pad(indices, ((0, ACTIONS_PER_STEP - n), (0, 0))),
                       np.pad(features, ((0, ACTIONS_PER_STEP - n), (0, 0))), n))
    return result


def load_teachers():
    items = pipeline.load_inputs()
    records, errors = pipeline._k5_teacher_records(items)
    missing = [item["name"] for item in items if item["name"] not in records]
    if missing:
        raise ValueError(f"Incomplete K5 teachers ({len(errors)} unresolved errors): {', '.join(missing)}")
    stats = pipeline._k5_teacher_summary(records, len(items), errors)
    print("TCP_ROUTE_TEACHERS", len(records), "feasible", stats["final_feasible"],
          "sampled_feasible", stats["sampled_labels"]["feasible"], flush=True)
    return items, records


def feature_worker():
    pipeline.base.worker_init()
    torch.set_num_threads(1)
    global _ENCODER
    _ENCODER = pipeline._load_assignment_model(2, path=cmax_rank.MODEL)


def training_example(job):
    item, teacher = job
    problem_cls = ExpandedRouteProblem if VARIANT == "B" else RouteProblem
    problem = problem_cls(FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=_ENCODER.normalization))
    plans = teacher_plans(problem, teacher)
    rng = np.random.default_rng(pipeline.TRAINING_SEED + item["geometry_seed"])
    oriented, cmax = zip(*plans)
    weights = np.exp(-(np.asarray(cmax) / cmax[0] - 1.) / .06)
    replay_rows, replay_weights = [], []
    for i, plan in enumerate(oriented):
        order_ids = range(len(problem.orders)) if VARIANT == "B" else (i % len(problem.orders),)
        states = [state for order_id in order_ids
                  for state in replay_examples(problem, plan, problem.orders[order_id], rng)]
        replay_rows.extend(states)
        replay_weights.extend([weights[i] / len(states)] * len(states))
    indices, features, counts = zip(*replay_rows)
    pairs = [(i, j) for i, j in combinations(range(len(plans)), 2) if cmax[j] - cmax[i] > 1e-8]
    graph = initial_assignment_graph(problem.workspace)
    final = json.loads(teacher["solution"])
    labels = np.asarray([final["assignments"][task.task_id] for task in item["taskset"].tasks], np.int64)
    return (*[tensor.numpy() for tensor in encode(_ENCODER, problem)],
            np.stack(indices).astype(np.int32), np.stack(features), np.asarray(counts, dtype=np.int32),
            np.asarray(replay_weights, np.float32), *problem.complete_inputs(oriented),
            np.asarray(pairs, dtype=np.int32).reshape(-1, 2),
            graph.nodes.numpy(), graph.edges.numpy(), graph.relations.numpy(), graph.edge_attr.numpy(),
            graph.feedback_valid.numpy(), labels)


def epoch(model, data, optimizer=None):
    fitting = optimizer is not None
    model.train(fitting)
    model.encoder.train(fitting)
    imitation_sum = rank_sum = assignment_sum = 0.
    pairs_seen = correct_pairs = ranked = assignment_correct = assignment_total = 0
    with torch.set_grad_enabled(fitting):
        for offset in range(0, len(data), 8):
            imitation_losses, rank_losses = [], []
            for example in data[offset:offset + 8]:
                (encoded, first, last, indices, features, counts, weights, ids, route_features, totals, pairs,
                 nodes, edges, relations, edge_attr, feedback, labels) = example
                graph = type("Graph", (), dict(nodes=nodes, edges=edges, relations=relations,
                    edge_attr=edge_attr, feedback_valid=feedback, normalization=model.normalization))()
                encoded = model.encoder.encode(graph)
                assignment_logits = model.assignment_logits(graph)
                assignment_sum = assignment_sum + F.cross_entropy(assignment_logits, labels)
                assignment_correct += int(assignment_logits.argmax(1).eq(labels).sum())
                assignment_total += len(labels)
                first, last = first.to(encoded.device), last.to(encoded.device)
                table = model.embedding_tables(encoded, first, last)
                scores = model.action_scores(table, indices.long(), features)
                scores = scores.masked_fill(torch.arange(scores.shape[1])[None, :] >= counts[:, None], -torch.inf)
                imitation = (-scores.log_softmax(dim=1)[:, 0] * weights).sum() / weights.sum()
                imitation_losses.append(imitation)
                if len(pairs):
                    quality = model.route_scores(table, ids.long(), route_features, totals)
                    gap = quality[pairs[:, 0].long()] - quality[pairs[:, 1].long()]
                    rank_losses.append(F.softplus(-gap).mean())
                    correct_pairs += int((gap.detach() > 0).sum())
                    pairs_seen += len(pairs)
            imitation = torch.stack(imitation_losses).mean()
            ranking = torch.stack(rank_losses).mean() if rank_losses else imitation.new_zeros(())
            assignment = assignment_sum / max(1, len(imitation_losses))
            loss = (ASSIGNMENT_WEIGHT * assignment + ACTION_WEIGHT * imitation
                    + RANK_WEIGHT * ranking)
            if fitting:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            imitation_sum += float(imitation.detach()) * len(imitation_losses)
            assignment_sum = 0.
            rank_sum += float(ranking.detach()) * len(rank_losses)
            ranked += len(rank_losses)
    imitation = imitation_sum / len(data)
    ranking = rank_sum / ranked if ranked else 0.
    return dict(imitation=imitation, ranking=ranking, assignment=assignment.item() if torch.is_tensor(assignment) else float(assignment),
                total=imitation + RANK_WEIGHT * ranking + ASSIGNMENT_WEIGHT * float(assignment),
                action_accuracy=None, assignment_accuracy=assignment_correct / assignment_total if assignment_total else None,
                rank_accuracy=correct_pairs / pairs_seen if pairs_seen else None)


def write_csv(name, fields, rows):
    import csv
    import io

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(OUTPUT / name, buffer.getvalue())


def fit(model, settings, training, held, train_threads, *, path=None, checkpoint=None):
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=3e-4)
    history, best, best_loss, best_state = [], 0, math.inf, None
    counts = {name: dict(routes=sum(len(row[7]) for row in rows), rank_pairs=sum(len(row[10]) for row in rows))
              for name, rows in (("training", training), ("held", held))}
    if checkpoint:
        history, best = checkpoint["history"], checkpoint["selected_epoch"]
        best_loss, best_state = history[best - 1]["held_total"], checkpoint["state_dict"]
        model.load_state_dict(checkpoint["last_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    with _torch_threads(train_threads):
        for step in range(len(history) + 1, settings["epochs"] + 1):
            started = time.perf_counter()
            order = list(training)
            random.Random(pipeline.TRAINING_SEED + step).shuffle(order)
            train = epoch(model, order, optimizer)
            hold = epoch(model, held)
            ti, tr, loss = train["imitation"], train["ranking"], train["total"]
            hi, hr, held_loss = hold["imitation"], hold["ranking"], hold["total"]
            if not math.isfinite(loss) or not math.isfinite(held_loss):
                raise RuntimeError("Nonfinite route imitation or ranking loss")
            if held_loss < best_loss:
                best, best_loss, best_state = step, held_loss, copy.deepcopy(model.state_dict())
            row = dict(epoch=step, train_assignment=train["assignment"], train_imitation=ti, train_rank=tr,
                       train_total=loss, held_assignment=hold["assignment"], held_imitation=hi,
                       held_rank=hr, held_total=held_loss, held_assignment_accuracy=hold["assignment_accuracy"],
                       held_rank_accuracy=hold["rank_accuracy"],
                       epoch_s=time.perf_counter() - started)
            history.append(row)
            checkpoint = dict(gat_layers=2, settings=settings, history=history, selected_epoch=best,
                              state_dict=best_state, last_state_dict=model.state_dict(),
                              optimizer_state_dict=optimizer.state_dict(), label_counts=counts)
            if path is not None:
                pipeline._save_assignment_checkpoint(path, checkpoint)
            print("TCP_ROUTE_EPOCH", pipeline.experiment.json_text(row), flush=True)
    return checkpoint


def train(workers, train_threads):
    items, teachers = load_teachers()
    source = pipeline._read_assignment_checkpoint(cmax_rank.MODEL, 2)
    previous = source["settings"]
    training_ids, held_ids = previous["training_layouts"], previous["held_train_layouts"]
    usable = {item["name"]: item for item in items if teachers[item["name"]]["final_feasible"] == "1"}
    ids = training_ids + held_ids
    if len(ids) != len(usable) or set(ids) != usable.keys() or not training_ids or not held_ids:
        raise ValueError("The saved Cmax-Rank TRAIN/holdout split does not match the feasible K5 teachers")
    settings = dict(objective=METHOD, epochs=EPOCHS, normalization=previous["normalization"],
                    training_layouts=training_ids, held_train_layouts=held_ids)
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2, settings) if MODEL.exists() else None
    if checkpoint is None or len(checkpoint["history"]) < EPOCHS:
        environment = pipeline.base.resource_info(workers)
        workers = min(pipeline.base.worker_count(environment), len(ids))
        jobs = ((usable[name], teachers.pop(name)) for name in ids)
        print("TCP_ROUTE_PREPARE", len(ids), "layouts", workers, "workers", flush=True)
        prepared = []
        if workers == 1:
            feature_worker()
            for example in map(training_example, jobs):
                prepared.append(tuple(torch.from_numpy(value) for value in example))
        else:
            with ProcessPoolExecutor(workers, initializer=feature_worker) as pool:
                for i, example in enumerate(pool.map(training_example, jobs, chunksize=2), 1):
                    prepared.append(tuple(torch.from_numpy(value) for value in example))
                    if i % 200 == 0:
                        print("TCP_ROUTE_PREPARED", f"{i}/{len(ids)}", flush=True)
        training, held = prepared[:len(training_ids)], prepared[len(training_ids):]
        pairs = sum(len(example[-1]) for example in training)
        print("TCP_ROUTE_LABELS", "train", len(training), "holdout", len(held),
              "directed_plans", sum(len(example[-2]) for example in prepared),
              "train_rank_pairs", pairs, "held_rank_pairs", sum(len(example[-1]) for example in held), flush=True)
        if not pairs:
            raise ValueError("No Cmax ordering pairs in the gradient training subset")
        torch.manual_seed(pipeline.TRAINING_SEED)
        model = JointRouteGAT(FeatureConfig(**settings["normalization"]))
        model.encoder.load_state_dict(source["state_dict"])
        checkpoint = fit(model, settings, training, held,
                         pipeline.base.resource_info(train_threads)["cpu_workers"],
                         path=MODEL, checkpoint=checkpoint)
    write_csv("training_history.csv", HISTORY_FIELDS,
              (dict(row, selected=int(row["epoch"] == checkpoint["selected_epoch"]))
               for row in checkpoint["history"]))
    print("TCP_ROUTE_TRAIN_COMPLETE", len(checkpoint["history"]), "selected_epoch",
          checkpoint["selected_epoch"], MODEL, flush=True)


def decode_lane(problem, model, table, order, rng, width):
    """Beam expansion is scored on each updated partial route, without dispatch."""
    beam = [(0., EMPTY, 0)]
    complete = {}
    for _ in range(problem.count):
        proposals = []
        for cost, partial, covered in beam:
            actions = problem.actions(partial, covered, order)
            indices, features = problem.action_rows(partial, actions, covered)
            logits = model.action_scores(table, torch.from_numpy(indices), torch.from_numpy(features))
            logits = logits.log_softmax(dim=0).numpy()
            if rng is not None:
                logits = logits + rng.gumbel(0., .16, size=len(logits))
            for index in np.argsort(-logits, kind="stable")[:width]:
                proposals.append((cost + float(logits[index]), partial, covered, actions[index]))
        next_beam = {}
        for cost, partial, covered, action in sorted(proposals, key=lambda row: -row[0]):
            extended = problem.insert(partial, action)
            covered |= problem.spans[action[0]]
            if covered == problem.full:
                complete.setdefault(extended, cost)
            else:
                next_beam.setdefault(extended, (cost, extended, covered))
                if len(next_beam) == width:
                    break
        beam = list(next_beam.values())
        if not beam:
            break
    return sorted(complete, key=complete.__getitem__, reverse=True)[:width]


def initialize(workspace, model, seed, *, width=BEAM_WIDTH):
    started = time.perf_counter()
    problem = ExpandedRouteProblem(workspace) if VARIANT == "B" else RouteProblem(workspace)
    rng = np.random.default_rng(seed)
    with torch.inference_mode():
        table = model.embedding_tables(*encode(model.encoder, problem))
        lanes = [decode_lane(problem, model, table, order, rng if i else None, width)
                 for i, order in enumerate(problem.orders)]
        routes = list(dict.fromkeys(plan for lane in lanes for plan in lane))
        if not routes:
            raise RuntimeError("The beam did not construct a complete route")
        full_inputs = [torch.from_numpy(values) for values in problem.complete_inputs(routes)]
        order = model.route_scores(table, full_inputs[0].long(), *full_inputs[1:]).argsort(descending=True).tolist()
    # Include the best action sequence per lane so each construction order has a chance.
    selected = list(dict.fromkeys([*(lane[0] for lane in lanes if lane), *(routes[i] for i in order)]))
    # Reuse the geometric first-position predicate to spend dispatch calls on promising routes.
    ranked = []
    orientations_per_allocation = {}
    for plan in selected:
        owners = tuple(sum(problem.spans[gene // 2] for gene in route) for route in plan)
        variants = orientations_per_allocation.get(owners, 0)
        orientations_per_allocation[owners] = variants + 1
        ranked.append((workspace._initial_conflicts(*arrays(plan)), variants // 2, plan))
    ranked.sort(key=lambda row: row[:2])
    evaluated = []
    start_calls = workspace.evaluations
    tcp_started = time.perf_counter()
    for _, _, plan in ranked[:INITIAL_EVALUATIONS]:
        state = workspace.evaluate(*arrays(plan))
        if state.native_code is None:
            raise ValueError("Beam returned a structurally invalid complete route")
        evaluated.append(state)
    tcp_seconds = time.perf_counter() - tcp_started
    best = max(evaluated, key=_state_score)
    count = workspace.evaluations - start_calls
    return Initialization(best, len(evaluated), count, 0, time.perf_counter() - started), tcp_seconds


def validation_worker():
    pipeline.base.worker_init()
    torch.set_num_threads(1)
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2)
    global _MODEL
    _MODEL = JointRouteGAT(FeatureConfig(**checkpoint["settings"]["normalization"]))
    _MODEL.load_state_dict(checkpoint["state_dict"])
    _MODEL.eval()


def validation_job(item):
    row = dict(split="validation", **comparison.layout_key(item), gat_layers=2, seed=pipeline.SEED,
               evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id)
    try:
        workspace = FixedWorkspace(item["taskset"], pipeline.CONFIG, normalization=_MODEL.normalization)
        initial, tcp = initialize(workspace, _MODEL, pipeline.SEED)
        metrics, _ = pipeline._assignment_vns_result(workspace, initial, VNS6, "GNN-Init + VNS-6 + TCP",
                                                     collect_tcp=True)
        row.update(metrics, initial_tcp_s=tcp, initial_routes=pipeline.experiment.json_text(dict(
            routes=[[workspace.numeric.ids[job] for job in route] for route in initial.state.routes],
            directions=[bits.tolist() for bits in initial.state.bits])))
    except Exception as error:
        row["error"] = repr(error)
    return row


def route_results(items):
    by_id = {item["name"]: item for item in items}
    completed = {}
    for source in pipeline.experiment.read_rows("validation", directory=OUTPUT):
        name = source["layout_id"]
        if (source["error"] or name not in by_id or not comparison.matching_layout(source, by_id[name])
                or source["split"] != "validation" or source["seed"] != str(pipeline.SEED)
                or source["evaluation_policy"] != pipeline.SCOPE.reference_scheduler_policy_id
                or not pipeline._complete_assignment_vns6(source)):
            continue
        row = {key: source[key] for key in (*comparison.KEYS, "runtime_environment")}
        for phase in ("initial", "final"):
            feasible = source[f"{phase}_status"] == "FEASIBLE"
            row[f"{phase}_feasible"] = int(feasible)
            row[f"{phase}_cmax_s"] = comparison.number(source[f"{phase}_cmax_s"], positive=True) if feasible else None
        row.update(zip(comparison.TIMES, (comparison.number(source[key])
                                         for key in ("initialization_s", "vns_s", "total_s"))))
        row["initial_tcp_s"] = comparison.number(source["initial_tcp_s"])
        row["initialization_tcp"] = json.loads(source["initialization_tcp"])
        completed[name] = row
    return completed


def validate(workers):
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2)
    if checkpoint["settings"]["objective"] != METHOD or len(checkpoint["history"]) != EPOCHS:
        raise ValueError("VALIDATION requires the completed route model")
    items = pipeline.validation_inputs()
    complete = set(route_results(items))
    pending = [item for item in items if item["name"] not in complete]
    environment = pipeline.base.resource_info(workers)
    environment["workers"] = min(pipeline.base.worker_count(environment), len(pending))
    env_text = pipeline.experiment.json_text(environment)

    def save(row):
        row["runtime_environment"] = env_text
        pipeline.experiment.append_row("validation", row, directory=OUTPUT, fieldnames=TCP_FIELDS, allow_shards=True)
        if not row.get("error"):
            complete.add(row["layout_id"])
        print("TCP_ROUTE_SAVED", f"{len(complete)}/{len(items)}", row["layout_id"], row.get("initial_cmax_s"),
              row.get("final_cmax_s"), row.get("error", ""), flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, validation_worker, validation_job, save)
    return 0 if len(complete) == len(items) else 1


def saved_results(items):
    return {"route": route_results(items), "original": comparison.read_gnn(items),
            "cmax_rank": cmax_rank.read_validation(items), "hga": comparison.read_hga(items)}


def summarize(items, groups):
    expected = len(items)
    names = {"route": METHOD + "+VNS-6", "original": "原始 GNN+VNS-6",
             "cmax_rank": "Cmax-Rank GNN+VNS-6", "hga": "HGA-Revised-K5"}
    paired = sorted(set.intersection(*(set(rows) for rows in groups.values())))
    if not paired:
        raise ValueError("No completed four-way VALIDATION records to summarize")
    fields = (*comparison.QUALITY, *comparison.TIMES, "runtime_environment")
    write_csv("paired_comparison.csv", (*comparison.KEYS, *(f"{method}_{field}" for method in groups for field in fields),
                                       "route_initial_tcp_s"),
              (dict({key: groups["route"][name][key] for key in comparison.KEYS},
                    **{f"{method}_{field}": rows[name][field] for method, rows in groups.items() for field in fields},
                    route_initial_tcp_s=groups["route"][name]["initial_tcp_s"]) for name in paired))
    checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2)
    selected = checkpoint["selected_epoch"]
    record = checkpoint["history"][selected - 1]
    lines = ["# GNN-TCP-Route 验证结果", "", f"已配对 {len(paired)}/{expected} 组。Cmax 和用时均以秒计。",
             f"训练使用 {len(checkpoint['settings']['training_layouts'])} 组，内部留出 "
             f"{len(checkpoint['settings']['held_train_layouts'])} 组。最低留出损失对应第 {selected} 轮"
             f"（{record['held_total']:.6f}）。"]
    for name, key in (("梯度训练", "training"), ("内部留出", "held")):
        counts = checkpoint["label_counts"][key]
        lines.append(f"{name}使用 {counts['routes']} 条有向路线和 {counts['rank_pairs']} 个 Cmax 排序对。")
    result = {}
    for phase, title in (("initial", "初始化"), ("final", "最终调度")):
        field = f"{phase}_cmax_s"
        lines.extend(["", f"## {title}", "", "| 方法 | 可行率 | Cmax 均值 / 中位数 |", "|---|---:|---:|"])
        for method, rows in groups.items():
            values = [rows[name][field] for name in paired if rows[name][field] is not None]
            lines.append(f"| {names[method]} | {len(values)}/{len(paired)}（{len(values) / len(paired):.2%}） | "
                         f"{comparison.mean_median(values)} |")
        lines.extend(["", "| 新模型对照 | 共同可行 | 胜／平／负 | 胜率 | 平均差（新模型减对照） |",
                      "|---|---:|---:|---:|---:|"])
        for method in ("original", "cmax_rank", "hga"):
            stats = comparison.paired_stats(groups["route"], groups[method], paired, phase)
            rate = f"{stats['wins'] / stats['both']:.2%}" if stats["both"] else "—"
            lines.append(f"| {names[method]} | {stats['both']} | {stats['wins']}／{stats['ties']}／{stats['losses']} | "
                         f"{rate} | {comparison.fmt(stats['mean_gap'])} |")
            result[phase, method] = stats
    lines.extend(["", "## 运行时间", "", "| 方法 | 初始化均值 / 中位数 | 初始化 TCP 评价 | 搜索 | 总计 |",
                  "|---|---:|---:|---:|---:|"])
    for method, rows in groups.items():
        init, search, total = [comparison.mean_median([rows[name][field] for name in paired]) for field in comparison.TIMES]
        tcp = comparison.mean_median([rows[name]["initial_tcp_s"] for name in paired]) if method == "route" else "—"
        lines.append(f"| {names[method]} | {init} | {tcp} | {search} | {total} |")
    lines.extend(["", "新模型的初始化总耗时包含完整候选的 TCP 评价。HGA 搜索使用原 K5 预算。"])
    for method, rows in groups.items():
        profile = comparison.timing_profiles(rows[name] for name in paired)
        labels = [f"{host or '未知主机'} / {cpu or '未知 CPU'} / {workers} 进程 × {threads} 线程（{n} 组）"
                  for (host, cpu, workers, threads), n in profile.items()]
        lines.append(f"- {names[method]} 的耗时来源为 {'；'.join(labels)}。")
    quality = result["initial", "hga"]
    if len(paired) == expected and quality["both"]:
        feasible = [groups["route"][name]["initial_cmax_s"] for name in paired
                    if groups["route"][name]["initial_feasible"]]
        target = mean(groups["hga"][name]["initial_cmax_s"] for name in paired if groups["hga"][name]["initial_feasible"])
        met = mean(feasible) < target and quality["wins"] > quality["losses"]
        lines.extend(["", "## 初始化目标", "",
                      f"新方法可行初值均值为 {mean(feasible):.2f} 秒，HGA 为 {target:.2f} 秒。"
                      f"以初值均值更低且配对胜多于负为准，结果{'达到' if met else '未达到'}目标。",
                      f"新方法与 HGA 共同可行的 {quality['both']} 组，平均配对差 "
                      f"{quality['mean_gap']:+.2f} 秒，胜／平／负为 "
                      f"{quality['wins']}／{quality['ties']}／{quality['losses']}。"])
    if len(paired) == expected:
        counts = [groups["route"][name]["initialization_tcp"] for name in paired]
        lines.append(f"Beam 共评价 {sum(row['native_evaluations'] for row in counts)} 个完整候选。"
                     f"可行 {sum(row['feasible'] for row in counts)} 个，"
                     f"调度死锁 {sum(row['dispatch_deadlock'] for row in counts)} 个，"
                     f"初始位置冲突 {sum(row['initial_tcp_conflict'] for row in counts)} 个。"
                     f"有 {sum(row['feasible'] == 0 for row in counts)} 组在预算内没有可行初值。")
    pipeline.experiment.write_text(OUTPUT / "summary.md", "\n".join(lines) + "\n")
    print("TCP_ROUTE_SUMMARY", f"{len(paired)}/{expected}", OUTPUT / "summary.md", flush=True)
    return 0 if len(paired) == expected else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("status", "train", "validate", "summary"), required=True)
    parser.add_argument("--variant", choices=("A", "B"), default="A")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--train-threads", type=int, default=4)
    args = parser.parse_args()
    global VARIANT, MODEL, OUTPUT
    VARIANT = args.variant
    os.environ["HGA_ROUTE_VARIANT"] = VARIANT
    OUTPUT = OUTPUT / VARIANT
    MODEL = MODEL_ROOT / VARIANT / "route_joint.pt"
    if args.stage == "train":
        train(args.workers, args.train_threads)
    elif args.stage == "validate":
        return validate(args.workers)
    else:
        if args.stage == "status":
            load_teachers()
            pipeline._read_assignment_checkpoint(cmax_rank.MODEL, 2)
        items = pipeline.validation_inputs()
        groups = saved_results(items)
        if args.stage == "summary":
            return summarize(items, groups)
        checkpoint = pipeline._read_assignment_checkpoint(MODEL, 2) if MODEL.exists() else None
        print("TCP_ROUTE_STATUS", {method: len(rows) for method, rows in groups.items()},
              "epochs", len(checkpoint["history"]) if checkpoint else 0, flush=True)
        return 0 if all(len(groups[key]) == len(items) for key in ("original", "cmax_rank", "hga")) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

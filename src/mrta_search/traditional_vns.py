"""Fixed-atom allocation starts and non-neural VNS using the native TCP scheduler."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import json
import math
import random
import time
from pathlib import Path
from statistics import median

import numpy as np
from numba import njit, objmode
from numba.extending import register_jitable
import torch

from mrta_baselines.common import tcp_operation_progress
from mrta_baselines.hga import (
    _insert_fixed_oriented, _materialize_directions, _materialize_segments,
    _merge_fixed_arrays, _move_segments, _oriented_route_cost, _put_oriented, _repair_oriented_first,
)
from mrta_baselines.wag_vns import _home
from mrta_reference.model import ScheduleStatus, TCP_SCIENTIFIC_CONFIG_V1
from mrta_reference.tcp_scheduler import initial_pair_conflict, tcp_fixed_arrays
from .gnn_vns_br import FeatureConfig, State, initial_assignment_graph, route_identity


RELOCATE, SWAP, TWO_OPT, OR_OPT = 7, 8, 9, 10
VNS4 = (RELOCATE, SWAP, TWO_OPT, OR_OPT)
VNS6 = (1, 2, 3, 4, 5, 6)
VNS_ROUNDS = 1000
VNS_EVALUATIONS = 24
CONVERGENCE_ROUNDS = (200, 500, 1000)
INITIAL_CANDIDATES = 16
INITIAL_EVALUATIONS = 32
_HILBERT_GRID = 1 << 16
_HILBERT_MAX = _HILBERT_GRID ** 2 - 1


@contextmanager
def _torch_threads(count):
    """Temporarily select the existing training-thread count."""
    if count < 1:
        raise ValueError('training threads must be positive')
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def fit_training_normalization(dataset='scale1000', *, tasksets=None):
    """Fit the unchanged global reference from TRAIN geometry only."""
    if tasksets is None:
        from mrta_reference.fixed_taskset import generate_taskset
        from mrta_reference.model import ParentWeld

        root = Path(__file__).resolve().parents[2]
        config = TCP_SCIENTIFIC_CONFIG_V1

        def iter_tasksets(split, selected_dataset):
            if split not in ('train', 'validation', 'test'):
                raise ValueError(f'unknown split: {split}')
            if selected_dataset not in ('original', 'scale1000'):
                raise ValueError(f'unknown dataset: {selected_dataset}')
            base = root / 'data/weld_layout/scale1000' if selected_dataset == 'scale1000' else root / 'data/weld_layout'
            with (base / f'{split}.jsonl').open(encoding='utf-8') as stream:
                for line in stream:
                    record = json.loads(line)
                    parents = tuple(ParentWeld(p['parent_id'], tuple(p['start']), tuple(p['end']))
                                    for p in record['parents'])
                    yield record['layout_id'], generate_taskset(parents, config)

        original = {}
        for name, taskset in iter_tasksets('train', 'original'):
            if name in original:
                raise ValueError(f'duplicate original TRAIN layout: {name}')
            original[name] = taskset
        selected = list(original.items())
        if dataset != 'original':
            seen = set()
            for name, taskset in iter_tasksets('train', dataset):
                if name in seen:
                    raise ValueError(f'duplicate scale TRAIN layout: {name}')
                seen.add(name)
                if name in original:
                    if taskset != original[name]:
                        raise ValueError(f'scale TRAIN differs from the original layout with the same key: {name}')
                    continue
                selected.append((name, taskset))
        tasksets = selected

    loads = [sum(TCP_SCIENTIFIC_CONFIG_V1.process_time(t.length) for t in ts.tasks) / 4.
             for _, ts in tasksets]
    if not loads:
        raise ValueError('TRAIN is empty')
    return FeatureConfig(time_ref=max(1., median(loads)))


@dataclass
class Initialization:
    state: State
    candidates: int
    evaluations: int
    repair_evaluations: int
    seconds: float


@dataclass
class VNSResult:
    state: State
    evaluations: int
    convergence: tuple[float | None, ...]
    seconds: float
    tcp_outcomes: tuple[int, int, int, int] = field(default=(0, 0, 0, 0), kw_only=True)
    iterations: int = field(default=0, kw_only=True)
    screened_candidates: int = field(default=0, kw_only=True)
    discarded_candidates: int = field(default=0, kw_only=True)
    checkpoint_seconds: tuple[float | None, ...] = field(default=(), kw_only=True)
    checkpoint_evaluations: tuple[int | None, ...] = field(default=(), kw_only=True)


@njit
def _score(value, code, operations, routes):
    if code == 0 and math.isfinite(value):
        return (3, -value, 0., 0.)
    if code == 2:
        total = 0
        for route in routes:
            total += len(route)
        completed, fraction, end = tcp_operation_progress(operations, total)
        return (2, float(completed), fraction, end)
    return (int(code == 1), 0., 0., 0.)


def _state_score(state):
    return _score(state.value, state.native_code, state.operations, state.routes)


@njit
def _route_from_ownership(atoms, owners, eligible, travel, processing, points, parameters,
                          starts, stops, lookup):
    jobs = [atoms[owners == r] for r in range(4)]
    directions = [np.zeros(len(route), np.int64) for route in jobs]
    jobs, _ = _merge_fixed_arrays(jobs, directions, starts, stops, lookup)
    allowed = np.zeros_like(eligible)
    for r in range(4):
        for job in jobs[r]:
            if not eligible[job, r]:
                raise ValueError('illegal robot assignment')
            allowed[job, r] = True

    routes = [np.empty(0, np.int64) for _ in range(4)]
    bits = [np.empty(0, np.int64) for _ in range(4)]
    nodes = np.concatenate((jobs[0], jobs[1], jobs[2], jobs[3]))
    # Insert longer jobs first with the existing oriented insertion.
    ordered = np.argsort(-processing[nodes], kind='mergesort')
    for index in ordered:
        job = nodes[index]
        r, at, bit = _insert_fixed_oriented(job, routes, bits, allowed, travel, processing,
                                             starts, stops, lookup, True)
        if r < 0:
            raise ValueError('no insertion position for assigned job')
        _put_oriented(routes, bits, job, bit, r, at)
    return _repair_oriented_first(routes, bits, points, travel, parameters, len(processing))


@njit
def _route_from_joint_insertion(atoms, order, penalties, eligible, travel, processing, points,
                                parameters, starts, stops, lookup):
    routes = [np.empty(0, np.int64) for _ in range(4)]
    bits = [np.empty(0, np.int64) for _ in range(4)]
    for index in order:
        node = atoms[index]
        robot, position, bit = _insert_fixed_oriented(
            node, routes, bits, eligible, travel, processing, starts, stops, lookup,
            False, robot_penalty=penalties[index],
        )
        if robot < 0:
            raise ValueError('no legal oriented joint insertion')
        _put_oriented(routes, bits, node, bit, robot, position)
        routes, bits = _merge_fixed_arrays(routes, bits, starts, stops, lookup)
    return _repair_oriented_first(routes, bits, points, travel, parameters, len(processing))


@njit
def _hilbert_index(x, y):
    index, side = 0, _HILBERT_GRID // 2
    while side:
        right, upper = int(bool(x & side)), int(bool(y & side))
        index += side * side * ((3 * right) ^ upper)
        x, y = x & (side - 1), y & (side - 1)
        if not upper:
            if right:
                x, y = side - 1 - x, side - 1 - y
            x, y = y, x
        side //= 2
    return index


@njit
def _hg_order(jobs, travel, home, hilbert, home_index):
    count = len(jobs)
    ordered = np.empty(count, np.int64)
    remaining = np.ones(count, np.bool_)
    moves = np.empty(4 * count * count, np.float64)
    size = 0
    for left in jobs:
        for right in jobs:
            if left != right:
                for a in range(2):
                    for b in range(2):
                        value = travel[left, right, a, b]
                        if value > 0.:
                            moves[size] = value
                            size += 1
    spatial = .5 * np.median(moves[:size]) / _HILBERT_MAX if size else 0.
    previous, previous_bit = -1, 0
    previous_index = home_index
    # The active fixed-task S3a scope has no cross-job process predecessors.
    # All remaining jobs are ready, including siblings assigned to another robot.
    for step in range(count):
        best, best_value, best_move, best_bit = -1, np.inf, np.inf, 0
        for i in range(count):
            if not remaining[i]:
                continue
            job = jobs[i]
            if step:
                a, b = travel[previous, job, previous_bit]
            else:
                a, b = home[job]
            bit = int(b < a)
            move = min(a, b)
            value = move + spatial * abs(hilbert[job] - previous_index)
            if best < 0 or (value, move, job) < (best_value, best_move, jobs[best]):
                best, best_value, best_move, best_bit = i, value, move, bit
        previous, previous_bit = jobs[best], best_bit
        ordered[step] = previous
        previous_index = hilbert[previous]
        remaining[best] = False
    return ordered


@njit
def _hg_directions(routes, travel, home, points, parameters):
    """Optimal suffix per first bit, then the cheapest compatible first-bit vector."""
    traces = [np.empty((0, 2), np.int64) for _ in range(4)]
    first_cost = np.zeros((4, 2))
    for r in range(4):
        route = routes[r]
        if not len(route):
            continue
        next_bit = np.zeros((len(route) - 1, 2), np.int64)
        suffix = np.zeros(2)
        for k in range(len(route) - 2, -1, -1):
            best = np.empty(2)
            for bit in range(2):
                a = travel[route[k], route[k + 1], bit, 0] + suffix[0]
                b = travel[route[k], route[k + 1], bit, 1] + suffix[1]
                next_bit[k, bit] = int(b < a)
                best[bit] = min(a, b)
            suffix = best
        first_cost[r] = home[r, route[0]] + suffix
        traces[r] = next_bit
    first = np.zeros(4, np.int64)
    # Keep the optimal unconstrained vector if these four head jobs cannot
    # satisfy the existing initial TCP predicate by changing directions alone.
    for r in range(4):
        first[r] = int(first_cost[r, 1] < first_cost[r, 0])
    best_cost = np.inf
    for mask in range(16):
        cost, valid = 0., True
        for r in range(4):
            if not len(routes[r]):
                continue
            bit = (mask >> r) & 1
            cost += first_cost[r, bit]
            for s in range(r + 1, 4):
                if len(routes[s]) and initial_pair_conflict(points[routes[r][0], bit],
                        points[routes[s][0], (mask >> s) & 1], r, s, parameters):
                    valid = False
                    break
            if not valid:
                break
        if valid and cost < best_cost:
            best_cost = cost
            for r in range(4):
                first[r] = (mask >> r) & 1
    directions = [np.empty(len(route), np.int64) for route in routes]
    for r in range(4):
        if len(routes[r]):
            directions[r][0] = first[r]
            for k in range(1, len(routes[r])):
                directions[r][k] = traces[r][k - 1, directions[r][k - 1]]
    return directions


@njit
def _hg_tsd_route(atoms, owners, eligible, travel, points, parameters, starts, stops, lookup,
                  home, hilbert, home_index):
    jobs = [atoms[owners == r] for r in range(4)]
    bits = [np.zeros(len(route), np.int64) for route in jobs]
    merged, _ = _merge_fixed_arrays(jobs, bits, starts, stops, lookup)
    routes = [np.empty(0, np.int64) for _ in range(4)]
    for r in range(4):
        for job in merged[r]:
            if not eligible[job, r]:
                raise ValueError("merged job is not reachable by its assigned robot")
        routes[r] = _hg_order(merged[r], travel, home[r], hilbert, home_index[r])
    return routes, _hg_directions(routes, travel, home, points, parameters)


class HilbertSequenceDecoder:
    """Cache geometry shared by all HG-TSD allocations of one layout."""

    def __init__(self, workspace):
        self.w = w = workspace.numeric
        config = workspace.config
        bounds = np.asarray((config.workspace_x, config.workspace_y))
        homes = np.asarray([_home(r, config) for r in range(4)])
        coordinates = np.concatenate((w.points.mean(axis=1), homes))
        normalized = (coordinates - bounds[:, 0]) / (bounds[:, 1] - bounds[:, 0])
        grid = np.rint(normalized.clip(0., 1.) * (_HILBERT_GRID - 1)).astype(np.int64)
        indices = np.asarray([_hilbert_index(x, y) for x, y in grid], dtype=np.int64)
        self.hilbert, self.home_index = indices[:-4], indices[-4:]
        atomic = np.asarray([workspace.atom_index[int(node)] for node in w.atomic_nodes])
        # Merged jobs inherit their two endpoints from the bounding atoms.
        self.home = np.stack((workspace.home_travel[:, atomic[w.fixed_starts], 0],
                              workspace.home_travel[:, atomic[w.fixed_stops - 1], 1]), axis=2)

    def __call__(self, atoms, owners):
        w = self.w
        return _hg_tsd_route(atoms, owners, w.eligible, w.travel, w.points, w.parameters,
                             w.fixed_starts, w.fixed_stops, w.fixed_lookup, self.home, self.hilbert, self.home_index)


def evaluate_ownership(workspace, owners, *, decoder=None):
    atoms = np.asarray(workspace.atom_nodes)
    w = workspace.numeric
    if owners.shape != atoms.shape or np.any((owners < 0) | (owners >= 4)) or not w.eligible[atoms, owners].all():
        raise ValueError("allocation must cover each atom with one reachable robot")
    if decoder is None:
        routes, bits = _route_from_ownership(atoms, owners, w.eligible, w.travel, w.processing, w.points,
                                            w.parameters, w.fixed_starts, w.fixed_stops, w.fixed_lookup)
    else:
        routes, bits = decoder(atoms, owners)
    state = workspace.evaluate(routes, bits)
    if state.native_code is None:
        raise ValueError("constructed allocation failed fixed-route validation")
    return state


def _legacy_ownerships(probabilities, seed):
    sampler = np.random.default_rng(seed)
    cumulative = probabilities.cumsum(axis=1, dtype=np.float64)
    cumulative /= cumulative[:, -1:]
    tried = set()
    for attempt in range(2 * INITIAL_CANDIDATES):
        if attempt == 0:
            owners = probabilities.argmax(axis=1)
        else:
            owners = (sampler.random((len(probabilities), 1)) >= cumulative).sum(axis=1)
        key = tuple(owners)
        if key not in tried:
            tried.add(key)
            yield ("argmax" if attempt == 0 else "probability"), owners
        if len(tried) == INITIAL_CANDIDATES:
            break


def entropy_ownerships(logits, eligible, seed):
    """Return the normalized entropy and distinct legal assignments with their sources."""
    mask = torch.as_tensor(eligible, dtype=torch.bool, device=logits.device)
    options = mask.sum(dim=1)
    if not bool(options.gt(0).all()) or not bool(logits[mask].isfinite().all()):
        raise ValueError("Each task needs finite logits for at least one eligible robot")
    scores = logits.detach().to(torch.float64).masked_fill(~mask, -torch.inf)
    probabilities = scores.softmax(dim=1)
    entropy = torch.special.entr(probabilities).sum(dim=1) / options.clamp_min(2).to(scores.dtype).log()
    entropy = entropy.masked_fill(options.eq(1), 0.).clamp_(0., 1.)
    flexible = options.gt(1)
    average = float(entropy[flexible].mean()) if bool(flexible.any()) else 0.
    n_rand = min(8, max(2, round(2 + 6 * average)))

    tempered = (scores / (1. + .5 * (1. - entropy[:, None]))).softmax(dim=1).numpy()
    probability_cdf = tempered.cumsum(axis=1)
    probability_cdf /= probability_cdf[:, -1:]
    uniform_cdf = np.cumsum(eligible, axis=1, dtype=np.float64)
    uniform_cdf /= uniform_cdf[:, -1:]
    sampler = np.random.default_rng(seed)
    argmax = scores.argmax(dim=1).numpy()
    results = [("argmax", argmax)]
    seen = {tuple(argmax)}
    capacity = min(INITIAL_CANDIDATES, math.prod(options.tolist()))
    probability_limit = max(1, capacity - n_rand)
    for strategy, cdf, limit in (("probability", probability_cdf, probability_limit),
                                 ("random", uniform_cdf, capacity)):
        # Sampling attempts are cheap. Duplicates never reach the route builder.
        for _ in range(8 * INITIAL_CANDIDATES):
            if len(results) >= limit:
                break
            owners = (sampler.random((len(eligible), 1)) >= cdf).sum(axis=1)
            key = tuple(owners)
            if key not in seen:
                seen.add(key)
                results.append((strategy, owners))
    return average, results


def evaluate_assignment_candidates(workspace, seed, model, *, entropy_adaptive=False, sequence_decoder=None):
    """Construct and dispatch the initial allocations without post-dispatch repair."""
    atoms = np.asarray(workspace.atom_nodes)
    w = workspace.numeric
    start_calls = workspace.evaluations
    with torch.inference_mode():
        logits = model(initial_assignment_graph(workspace))
        if entropy_adaptive:
            entropy, ownerships = entropy_ownerships(logits, w.eligible[atoms], seed)
        else:
            ownerships = _legacy_ownerships(logits.softmax(dim=1).numpy(), seed)
    decoder = sequence_decoder(workspace) if sequence_decoder is not None else None
    evaluated = [(strategy, owners, evaluate_ownership(workspace, owners, decoder=decoder))
                 for strategy, owners in ownerships]
    if entropy_adaptive:
        workspace.initialization.update(
            mean_entropy=entropy, unique_candidates=len(evaluated),
            argmax_candidates=sum(source == "argmax" for source, _, _ in evaluated),
            probability_candidates=sum(source == "probability" for source, _, _ in evaluated),
            random_candidates=sum(source == "random" for source, _, _ in evaluated),
            feasible_candidates=sum(state.feasible for _, _, state in evaluated),
            candidate_tcp_evaluations=workspace.evaluations - start_calls,
        )
    return evaluated


def initialize_assignment(workspace, seed, model, *, entropy_adaptive=False, sequence_decoder=None,
                          candidate_observer=None):
    """Evaluate unique GNN allocations with the fixed-route constructor and repair."""
    started = time.perf_counter()
    start_calls = workspace.evaluations
    workspace._evaluated.clear()
    workspace.initialization = {}
    evaluated = evaluate_assignment_candidates(workspace, seed, model, entropy_adaptive=entropy_adaptive,
                                               sequence_decoder=sequence_decoder)
    if candidate_observer is not None:
        candidate_observer(evaluated)
    states = [state for _, _, state in evaluated]
    return _finish_initialization(workspace, states, started, start_calls)


def initialize_hga_joint_assignment(workspace, seed, model):
    """Use GNN probabilities as soft robot costs in HGA's oriented insertion."""
    started = time.perf_counter()
    start_calls = workspace.evaluations
    workspace._evaluated.clear()
    workspace.initialization = {}
    atoms = np.asarray(workspace.atom_nodes, dtype=np.int64)
    w = workspace.numeric
    with torch.inference_mode():
        logits = model(initial_assignment_graph(workspace))
        mask = torch.as_tensor(w.eligible[atoms], device=logits.device)
        if not bool(mask.any(dim=1).all()) or not bool(logits[mask].isfinite().all()):
            raise ValueError('Each atom needs finite logits for its eligible robots')
        probabilities = logits.to(torch.float64).masked_fill(~mask, -torch.inf).softmax(dim=1).cpu().numpy()
    processing = w.processing[atoms]
    penalties = -.05 * np.median(processing) * np.log(probabilities + workspace.config.numeric_epsilon)
    ordered = np.argsort(-processing, kind='stable')
    unique = {}
    for index in range(INITIAL_CANDIDATES):
        if index:
            shuffled = list(range(len(atoms)))
            random.Random(seed + index).shuffle(shuffled)
            ordered = np.asarray(shuffled, dtype=np.int64)
        routes, bits = _route_from_joint_insertion(
            atoms, ordered, penalties, w.eligible, w.travel, w.processing, w.points,
            w.parameters, w.fixed_starts, w.fixed_stops, w.fixed_lookup,
        )
        unique.setdefault(route_identity(routes, bits), (routes, bits))
    states = [workspace.evaluate(routes, bits) for routes, bits in unique.values()]
    if any(state.native_code is None for state in states):
        raise ValueError('joint insertion failed fixed-route validation')
    return _finish_initialization(workspace, states, started, start_calls)


def _finish_initialization(workspace, states, started, start_calls):
    best = max(states, key=_state_score)
    if not best.feasible:
        failures = sorted((state for state in states if state.native_code in (1, 2)),
                          key=_state_score, reverse=True)
        roots = failures[:2]
        first_conflict = next((state for state in failures if state.native_code == 1), None)
        if len(roots) == 2 and roots[1].native_code == 2 and first_conflict is not None:
            roots[1] = first_conflict
        for index, root in enumerate(roots):
            remaining = min(INITIAL_EVALUATIONS - workspace.evaluations + start_calls,
                            16 - workspace.initialization.get('repair_evaluations', 0))
            if remaining <= 0:
                break
            repaired = workspace._repair_deadlocked_initial_state(
                root, math.inf, max_evaluations=max(1, remaining // (len(roots) - index)))
            candidate = repaired if repaired is not None else workspace._initial_repair_witness
            if _state_score(candidate) > _state_score(best):
                best = candidate
    return Initialization(best, len(states), workspace.evaluations - start_calls,
                          workspace.initialization.get('repair_evaluations', 0), time.perf_counter() - started)


@njit
def _relocate_block(rows, source, start, target, gap, count):
    result = list(rows)
    block = rows[source][start:start + count]
    result[source] = np.concatenate((rows[source][:start], rows[source][start + count:]))
    receiver = result[target]
    result[target] = np.concatenate((receiver[:gap], block, receiver[gap:]))
    return result


@njit
def _propose(routes, bits, operator, eligible, starts, stops, lookup):
    """Sample one descriptor and materialize the unchanged fixed-atom runs."""
    ru = np.random.randint(4)
    nu = len(routes[ru])
    if not nu:
        return False, routes, bits
    iu = np.random.randint(nu)
    if operator in (4, TWO_OPT):
        rv = ru
    elif operator <= 6:
        rv = (ru + np.random.randint(1, 4)) % 4
    else:
        rv = np.random.randint(4)
    nv = len(routes[rv])
    new_routes, new_bits = list(routes), list(bits)

    if operator == OR_OPT or (operator == RELOCATE and ru == rv):
        count = np.random.randint(2, 4) if operator == OR_OPT else 1
        if nu < count:
            return False, routes, bits
        start = np.random.randint(nu - count + 1)
        gap = np.random.randint(nv - (count if ru == rv else 0) + 1)
        new_routes = _relocate_block(routes, ru, start, rv, gap, count)
        new_bits = _relocate_block(bits, ru, start, rv, gap, count)
    elif operator == SWAP and ru == rv:
        iv = np.random.randint(nv)
        for rows in (new_routes, new_bits):
            row = rows[ru].copy()
            row[iu], row[iv] = row[iv], row[iu]
            rows[ru] = row
    elif operator == TWO_OPT:
        iv = np.random.randint(nv)
        lo, hi = min(iu, iv), max(iu, iv) + 1
        if hi - lo < 2:
            return False, routes, bits
        segments = ((ru, 0, lo, False), (ru, lo, hi, True), (ru, hi, nu, False))
        new_routes[ru] = _materialize_segments(segments, routes)
        new_bits[ru] = _materialize_directions(segments, bits)
    else:
        move = 1 if operator == RELOCATE else 2 if operator == SWAP else operator
        if not nv and move != 1:
            return False, routes, bits
        iv = np.random.randint(-1, nv) if move == 1 else np.random.randint(nv)
        if (move == 3 and (iu + 1 >= nu or iv + 1 >= nv)) or (move == 4 and iu == iv):
            return False, routes, bits
        portion = np.random.randint(4) if operator == RELOCATE else 0
        old = routes[ru][iu]
        lo, hi = starts[old], stops[old]
        if portion in (1, 2) and hi - lo > 1:
            moved = lookup[lo, lo + 1] if portion == 1 else lookup[hi - 1, hi]
            remaining = lookup[lo + 1, hi] if portion == 1 else lookup[lo, hi - 1]
            source = routes[ru].copy()
            source[iu] = remaining
            new_routes[ru] = source
            _put_oriented(new_routes, new_bits, moved, bits[ru][iu], rv, iv + 1)
        else:
            left, right = _move_segments(routes, move, ru, iu, rv, iv)
            new_routes[ru] = _materialize_segments(left, routes)
            new_bits[ru] = _materialize_directions(left, bits)
            if ru != rv:
                new_routes[rv] = _materialize_segments(right, routes)
                new_bits[rv] = _materialize_directions(right, bits)

    new_routes, new_bits = _merge_fixed_arrays(new_routes, new_bits, starts, stops, lookup)
    for robot in range(4):
        for job in new_routes[robot]:
            if not eligible[job, robot]:
                return False, routes, bits
    return True, new_routes, new_bits


@njit
def _remember_candidate(routes, bits, seen, widths, slot):
    """Compare the actual route and direction sequences within this iteration."""
    at = 0
    for robot in range(4):
        for k in range(len(routes[robot])):
            seen[slot, at] = 2 * routes[robot][k] + bits[robot][k]
            at += 1
        seen[slot, at] = -1
        at += 1
    for old in range(slot):
        if widths[old] == at and np.array_equal(seen[old, :at], seen[slot, :at]):
            return False
    widths[slot] = at
    return True


@njit
def _novel_move(routes, bits, operator, eligible, starts, stops, lookup, seen, widths, slot):
    for _ in range(8):
        valid, proposed, directions = _propose(routes, bits, operator, eligible, starts, stops, lookup)
        if valid and _remember_candidate(proposed, directions, seen, widths, slot):
            return True, proposed, directions
    return False, routes, bits


@njit
def _wall_clock():
    # Use the same monotonic clock as run_vns, only at requested checkpoints.
    with objmode(stamp='float64'):
        stamp = time.perf_counter()
    return stamp


@njit
def _screened_move(routes, bits, operator, eligible, starts, stops, lookup, seen, widths,
                   slot, batch_size, travel, processing, partial=None):
    """Choose one same-neighborhood proposal, without any TCP dispatch.

    The proxy is the existing maximum oriented route time (processing plus
    inter-job empty travel), with no invented TCP waits or home approach.
    The caller discards incomplete K=5 batches without a TCP call.
    """
    chosen_routes, chosen_bits, count = routes, bits, 0
    minimum = math.inf
    for offset in range(batch_size):
        found, proposed, directions = _novel_move(
            routes, bits, operator, eligible, starts, stops, lookup, seen, widths, slot + offset)
        if not found:
            break
        count += 1
        # K=1 keeps the original proposal and random-number stream exactly.
        proxy = 0.
        if batch_size > 1:
            for robot in range(4):
                proxy = max(proxy, _oriented_route_cost(
                    proposed[robot], directions[robot], travel, processing))
        if count == 1 or proxy < minimum:
            chosen_routes, chosen_bits, minimum = proposed, directions, proxy
        if partial is not None and count == partial[0]:
            # A prior incomplete batch can offset all later groups of five.
            # Timestamp the exact prefix, then finish this same batch normally.
            partial[2][partial[1], 0] = _wall_clock()
    return count > 0, chosen_routes, chosen_bits, count


@njit
def _dispatch(routes, bits, points, processing, parameters, code):
    value, operations, completion = tcp_fixed_arrays(routes, bits, points, processing, parameters, code)
    return routes, bits, value, int(code[0]), operations, completion


@register_jitable
def _evaluate_batch(source, operator, move_data, native_data, slot, available, batch_size,
                    outcomes, screened, calls, best, checkpoints, checkpoint, trace, samples):
    eligible, starts, stops, lookup, seen, widths, travel, processing = move_data
    sampling = checkpoint < len(samples)
    offset = checkpoints[checkpoint] - screened if sampling else 0
    if sampling and offset < batch_size:
        found, routes, bits, proposed = _screened_move(
            source[0], source[1], operator, eligible, starts, stops, lookup, seen, widths,
            slot, available, travel, processing, (offset, checkpoint, samples))
    else:
        found, routes, bits, proposed = _screened_move(
            source[0], source[1], operator, eligible, starts, stops, lookup, seen, widths,
            slot, available, travel, processing)
    complete = found and proposed == batch_size
    candidate = source
    if complete:
        points, processing, parameters, code = native_data
        candidate = _dispatch(routes, bits, points, processing, parameters, code)
        status = candidate[3]
        outcomes[status if 0 <= status <= 2 else 3] += 1
    if sampling and proposed >= offset:
        # The budget might end inside a local descent. Its current solution
        # also competes with the outer incumbent when stopping at this prefix.
        value = math.inf
        if best[3] == 0 and math.isfinite(best[2]):
            value = best[2]
        if source[3] == 0 and math.isfinite(source[2]):
            value = min(value, source[2])
        if offset == batch_size:
            samples[checkpoint, 0] = _wall_clock()
            calls += 1
            if candidate[3] == 0 and math.isfinite(candidate[2]):
                value = min(value, candidate[2])
        samples[checkpoint, 1] = calls
        if math.isfinite(value):
            trace[checkpoint] = value
        checkpoint += 1
    return complete, candidate, proposed, checkpoint


@njit
def _search(initial, operators, seed, rounds, budget, checkpoints, eligible, points, processing,
            parameters, starts, stops, lookup, travel, tcp_batch_size, samples=None):
    np.random.seed(seed)
    # Duplicate detection spans just one shake and its local descent. A long
    # K5 run need not reserve a full 200,000-route buffer in every process.
    capacity = min(budget * tcp_batch_size + 1, 256)
    seen = np.empty((capacity, lookup.shape[0] + 4), np.int64)
    widths = np.zeros(capacity, np.int64)
    code = np.empty(1, np.int64)
    move_data = eligible, starts, stops, lookup, seen, widths, travel, processing
    native_data = points, processing, parameters, code
    if samples is None:
        samples = np.empty((0, 2), np.float64)
    outcomes = np.zeros(4, np.int64)  # feasible, initial conflict, deadlock, numeric failure
    trace = np.full(len(checkpoints), np.nan)
    best = (list(initial[0]), list(initial[1]), initial[2], initial[3], list(initial[4]), initial[5])
    best_score = _score(best[2], best[3], best[4], best[0])
    evaluations, shake_index, checkpoint = 0, 0, 0
    screened_candidates, iteration, idle = 0, 0, 0
    screened_mode = tcp_batch_size > 1
    per_neighborhood = 1 if screened_mode else (budget - 1 + len(operators) - 1) // len(operators)

    # Historical mode counts outer VNS cycles. K5 instead has a single global
    # valid-proposal budget, just as HGA-K5 counts offspring before batching.
    while ((not screened_mode and iteration < rounds) or
           (screened_mode and screened_candidates < rounds and evaluations < budget)):
        iteration += 1
        before = screened_candidates
        available = min(tcp_batch_size, rounds - screened_candidates) if screened_mode else 1
        _remember_candidate(best[0], best[1], seen, widths, 0)
        found, local, proposed, checkpoint = _evaluate_batch(
            best, operators[shake_index], move_data, native_data, 1, available, tcp_batch_size,
            outcomes, screened_candidates, evaluations, best, checkpoints, checkpoint, trace, samples)
        cursor = 1 + proposed
        screened_candidates += proposed
        used = 0
        if found:
            local_score = _score(local[2], local[3], local[4], local[0])
            used, neighborhood = 1, 0
            remaining_calls = budget - evaluations if screened_mode else budget
            while (neighborhood < len(operators) and used < remaining_calls
                   and (not screened_mode or screened_candidates < rounds)):
                improved, improvement, score = False, local, local_score
                for _ in range(min(per_neighborhood, remaining_calls - used)):
                    available = min(tcp_batch_size, rounds-screened_candidates) if screened_mode else 1
                    if cursor + available > len(widths):
                        expanded = np.empty((2 * len(widths), seen.shape[1]), np.int64)
                        sizes = np.empty(2 * len(widths), np.int64)
                        expanded[:cursor] = seen[:cursor]
                        sizes[:cursor] = widths[:cursor]
                        seen, widths = expanded, sizes
                        move_data = eligible, starts, stops, lookup, seen, widths, travel, processing
                    found, candidate, proposed, checkpoint = _evaluate_batch(
                        local, operators[neighborhood], move_data, native_data, cursor, available,
                        tcp_batch_size, outcomes, screened_candidates, evaluations + used,
                        best, checkpoints, checkpoint, trace, samples)
                    cursor += proposed
                    screened_candidates += proposed
                    if not found:
                        break
                    used += 1
                    rank = _score(candidate[2], candidate[3], candidate[4], candidate[0])
                    if rank > score:
                        improved, improvement, score = True, candidate, rank
                if improved:
                    local, local_score, neighborhood = improvement, score, 0
                else:
                    neighborhood += 1
            if local_score > best_score:
                best, best_score, shake_index = local, local_score, -1
        evaluations += used
        shake_index = (shake_index + 1) % len(operators)
        idle = idle + 1 if screened_candidates == before else 0
        if screened_mode and idle >= len(operators):
            break  # No legal novel move after a complete six-neighborhood cycle.
        if not screened_mode and checkpoint < len(checkpoints) and iteration == checkpoints[checkpoint]:
            if best[3] == 0 and math.isfinite(best[2]):
                trace[checkpoint] = best[2]
            checkpoint += 1
    actual_iterations = screened_candidates if screened_mode else iteration
    discarded = screened_candidates - evaluations*tcp_batch_size
    return best, evaluations, trace, outcomes, screened_candidates, discarded, actual_iterations


def run_vns(workspace, initial, operators, seed, *, rounds=VNS_ROUNDS, budget=VNS_EVALUATIONS,
            checkpoints=CONVERGENCE_ROUNDS, tcp_batch_size=1):
    """Run the existing VNS flow with either historical or K5 evaluation.

    K=1: rounds counts outer cycles; budget is the per-cycle native-call limit.
    K=5: rounds is a GLOBAL valid-proposal budget; every complete five-proposal
    batch selects one native evaluation. There is no per-cycle 24-call budget.
    A local-neighborhood visit screens one batch; native improvement resets the
    neighborhood to the first, otherwise it advances, as in historical VNS.
    Incomplete batches are discarded and counted, so native calls never exceed
    rounds//5. All acceptance decisions still use native TCP outcomes.
    For K5, checkpoints count proposals. Samples inside a batch precede its
    TCP call and do not change the batch boundaries or the random stream.
    """
    if tcp_batch_size not in (1, 5):
        raise ValueError('VNS TCP batch size must be 1 or 5')
    if tcp_batch_size == 5:
        if budget is not None or rounds < 5 or rounds % 5:
            raise ValueError('K5 requires budget=None and a multiple-of-five proposal budget')
        if any(n <= 0 or n > rounds or n % 5 or (i and n <= checkpoints[i-1])
               for i, n in enumerate(checkpoints)):
            raise ValueError('K5 checkpoints must be increasing multiples of five within the proposal budget')
        native_budget = rounds // tcp_batch_size
    else:
        native_budget = budget
    started = time.perf_counter()
    workspace.validate(initial.routes, initial.bits)
    w = workspace.numeric
    samples = np.full((len(checkpoints) if tcp_batch_size == 5 else 0, 2), np.nan)
    result, evaluations, trace, outcomes, screened, discarded, iterations = _search(
        (initial.routes, initial.bits, initial.value, initial.native_code, initial.operations, initial.completion),
        operators, seed, rounds, native_budget, np.asarray(checkpoints, dtype=np.int64), w.eligible, w.points, w.processing,
        w.parameters, w.fixed_starts, w.fixed_stops, w.fixed_lookup, w.travel, tcp_batch_size, samples)
    routes, bits, value, code, operations, completion = result
    costs, loads = workspace.costs(routes, bits)
    status = {0: ScheduleStatus.FEASIBLE, 1: ScheduleStatus.INFEASIBLE, 2: ScheduleStatus.DEADLOCK}.get(
        code, ScheduleStatus.NUMERIC_FAILURE)
    if code == 0 and not math.isfinite(value):
        status = ScheduleStatus.NUMERIC_FAILURE
    best = State(routes, bits, value, completion, costs, loads, operations, status, native_code=code)
    finished = time.perf_counter()
    if len(samples) and checkpoints[-1] == iterations == rounds:
        samples[-1, 0] = finished
    return VNSResult(best, evaluations, tuple(float(v) if math.isfinite(v) else None for v in trace),
                     finished - started, tcp_outcomes=tuple(map(int, outcomes)),
                     checkpoint_seconds=tuple(float(t) - started if math.isfinite(t) else None for t in samples[:, 0]),
                     checkpoint_evaluations=tuple(int(n) if math.isfinite(n) else None for n in samples[:, 1]),
                     iterations=int(iterations), screened_candidates=int(screened),
                     discarded_candidates=int(discarded))

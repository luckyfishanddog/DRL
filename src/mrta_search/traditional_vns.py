"""Fixed-atom allocation starts and non-neural VNS using the native TCP scheduler."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time

import numpy as np
from numba import njit
import torch

from mrta_baselines.common import tcp_operation_progress
from mrta_baselines.hga import (
    _insert_fixed_oriented, _materialize_directions, _materialize_segments,
    _merge_fixed_arrays, _move_segments, _put_oriented, _repair_oriented_first,
)
from mrta_reference.model import ScheduleStatus
from mrta_reference.tcp_scheduler import tcp_fixed_arrays
from .gnn_vns_br import State, initial_assignment_graph


RELOCATE, SWAP, TWO_OPT, OR_OPT = 7, 8, 9, 10
VNS4 = (RELOCATE, SWAP, TWO_OPT, OR_OPT)
VNS6 = (1, 2, 3, 4, 5, 6)
VNS_ROUNDS = 1000
VNS_EVALUATIONS = 24
CONVERGENCE_ROUNDS = (200, 500, 1000)
INITIAL_CANDIDATES = 16
INITIAL_EVALUATIONS = 32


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


def evaluate_assignment_candidates(workspace, seed, model, *, entropy_adaptive=False):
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
    evaluated = []
    for strategy, owners in ownerships:
        if np.any((owners < 0) | (owners >= 4)) or not w.eligible[atoms, owners].all():
            raise ValueError('allocation must cover each atom with one reachable robot')
        routes, bits = _route_from_ownership(atoms, owners, w.eligible, w.travel, w.processing, w.points,
            w.parameters, w.fixed_starts, w.fixed_stops, w.fixed_lookup)
        state = workspace.evaluate(routes, bits)
        if state.native_code is None:
            raise ValueError('constructed allocation failed fixed-route validation')
        evaluated.append((strategy, owners, state))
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


def initialize_assignment(workspace, seed, model, *, entropy_adaptive=False):
    """Evaluate unique GNN allocations with the fixed-route constructor and repair."""
    started = time.perf_counter()
    start_calls = workspace.evaluations
    workspace._evaluated.clear()
    workspace.initialization = {}
    evaluated = evaluate_assignment_candidates(workspace, seed, model, entropy_adaptive=entropy_adaptive)
    states = [state for _, _, state in evaluated]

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
def _dispatch(routes, bits, points, processing, parameters, code):
    value, operations, completion = tcp_fixed_arrays(routes, bits, points, processing, parameters, code)
    return routes, bits, value, int(code[0]), operations, completion


@njit
def _search(initial, operators, seed, rounds, budget, checkpoints, eligible, points, processing,
            parameters, starts, stops, lookup):
    np.random.seed(seed)
    seen = np.empty((budget + 1, lookup.shape[0] + 4), np.int64)
    widths = np.zeros(budget + 1, np.int64)
    code = np.empty(1, np.int64)
    outcomes = np.zeros(4, np.int64)  # feasible, initial conflict, deadlock, numeric failure
    trace = np.full(len(checkpoints), np.nan)
    best = (list(initial[0]), list(initial[1]), initial[2], initial[3], list(initial[4]), initial[5])
    best_score = _score(best[2], best[3], best[4], best[0])
    evaluations, shake_index, checkpoint = 0, 0, 0
    per_neighborhood = (budget - 1 + len(operators) - 1) // len(operators)

    for iteration in range(1, rounds + 1):
        _remember_candidate(best[0], best[1], seen, widths, 0)
        found, routes, bits = _novel_move(best[0], best[1], operators[shake_index],
            eligible, starts, stops, lookup, seen, widths, 1)
        used = 0
        if found:
            local = _dispatch(routes, bits, points, processing, parameters, code)
            status = local[3]
            outcomes[status if 0 <= status <= 2 else 3] += 1
            local_score = _score(local[2], local[3], local[4], local[0])
            used, neighborhood = 1, 0
            while neighborhood < len(operators) and used < budget:
                improved, improvement, score = False, local, local_score
                for _ in range(min(per_neighborhood, budget - used)):
                    found, routes, bits = _novel_move(local[0], local[1], operators[neighborhood],
                        eligible, starts, stops, lookup, seen, widths, used + 1)
                    if not found:
                        break
                    candidate = _dispatch(routes, bits, points, processing, parameters, code)
                    status = candidate[3]
                    outcomes[status if 0 <= status <= 2 else 3] += 1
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
        if checkpoint < len(checkpoints) and iteration == checkpoints[checkpoint]:
            if best[3] == 0 and math.isfinite(best[2]):
                trace[checkpoint] = best[2]
            checkpoint += 1
    return best, evaluations, trace, outcomes


def run_vns(workspace, initial, operators, seed, *, rounds=VNS_ROUNDS, budget=VNS_EVALUATIONS,
            checkpoints=CONVERGENCE_ROUNDS):
    """Run fixed-budget VNS and return the native timeline of the best visited state."""
    started = time.perf_counter()
    workspace.validate(initial.routes, initial.bits)
    w = workspace.numeric
    result, evaluations, trace, outcomes = _search(
        (initial.routes, initial.bits, initial.value, initial.native_code, initial.operations, initial.completion),
        operators, seed, rounds, budget, checkpoints, w.eligible, w.points, w.processing,
        w.parameters, w.fixed_starts, w.fixed_stops, w.fixed_lookup)
    routes, bits, value, code, operations, completion = result
    costs, loads = workspace.costs(routes, bits)
    status = {0: ScheduleStatus.FEASIBLE, 1: ScheduleStatus.INFEASIBLE, 2: ScheduleStatus.DEADLOCK}.get(
        code, ScheduleStatus.NUMERIC_FAILURE)
    if code == 0 and not math.isfinite(value):
        status = ScheduleStatus.NUMERIC_FAILURE
    best = State(routes, bits, value, completion, costs, loads, operations, status, native_code=code)
    return VNSResult(best, evaluations, tuple(float(v) if math.isfinite(v) else None for v in trace),
                     time.perf_counter() - started, tcp_outcomes=tuple(map(int, outcomes)))

"""Hybrid-VNS-4 with its own fixed-route neighborhoods and native TCP scoring."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
from numba import njit

from mrta_baselines.hga import (
    _materialize_directions, _materialize_segments, _merge_fixed_arrays, _move_segments, _put_oriented,
)
from mrta_reference.model import ScheduleStatus
from .gnn_vns_br import State
from .traditional_vns import (
    CONVERGENCE_ROUNDS, VNS_EVALUATIONS, VNS_ROUNDS, VNSResult,
    _dispatch, _relocate_block, _remember_candidate, _score,
)


RELOCATE, SWAP, TWO_OPT, TAIL_SWAP = range(4)
OPERATOR_NAMES = ('广义 Relocate', 'Swap', '2-opt', '2-opt*')
FEASIBLE_ORDER = (RELOCATE, SWAP, TWO_OPT, TAIL_SWAP)
RECOVERY_ORDER = (TAIL_SWAP, RELOCATE, SWAP, TWO_OPT)
PHASE_NAMES = ('shake', 'descent')


@dataclass
class HybridResult(VNSResult):
    operator_stats: dict


@njit
def _general_relocate(routes, bits, source, target, starts, stops, lookup):
    length = len(routes[source])
    count = np.random.randint(1, min(3, length) + 1)
    start = np.random.randint(length - count + 1)
    gap = np.random.randint(len(routes[target]) - (count if source == target else 0) + 1)
    job = routes[source][start]
    lo, hi = starts[job], stops[job]
    if count == 1 and source != target and hi - lo > 1:
        portion = np.random.randint(4)
        if portion in (1, 2):
            atom = lookup[lo, lo + 1] if portion == 1 else lookup[hi - 1, hi]
            remainder = lookup[lo + 1, hi] if portion == 1 else lookup[lo, hi - 1]
            result, directions = list(routes), list(bits)
            result[source] = routes[source].copy()
            result[source][start] = remainder
            _put_oriented(result, directions, atom, bits[source][start], target, gap)
            return result, directions
    return (_relocate_block(routes, source, start, target, gap, count),
            _relocate_block(bits, source, start, target, gap, count))


@njit
def _swap_jobs(routes, bits, source, target):
    i, j = np.random.randint(len(routes[source])), np.random.randint(len(routes[target]))
    result, directions = list(routes), list(bits)
    for rows, previous in ((result, routes), (directions, bits)):
        rows[source] = previous[source].copy()
        if source != target:
            rows[target] = previous[target].copy()
        rows[source][i], rows[target][j] = previous[target][j], previous[source][i]
    return result, directions


@njit
def _reverse_jobs(routes, bits, robot):
    length = len(routes[robot])
    first, last = np.random.randint(length), np.random.randint(length)
    lo, hi = min(first, last), max(first, last) + 1
    result, directions = list(routes), list(bits)
    if hi - lo > 1:
        result[robot] = routes[robot].copy()
        directions[robot] = bits[robot].copy()
        result[robot][lo:hi] = routes[robot][lo:hi][::-1]
        directions[robot][lo:hi] = 1 - bits[robot][lo:hi][::-1]
    return result, directions


@njit
def _exchange_tails(routes, bits, source, target):
    i, j = np.random.randint(len(routes[source])), np.random.randint(len(routes[target]))
    # Materialize the existing M6 segment definition with its direction genes.
    left, right = _move_segments(routes, 6, source, i, target, j)
    result, directions = list(routes), list(bits)
    result[source] = _materialize_segments(left, routes)
    result[target] = _materialize_segments(right, routes)
    directions[source] = _materialize_directions(left, bits)
    directions[target] = _materialize_directions(right, bits)
    return result, directions


@njit
def _propose_hybrid(routes, bits, operator, eligible, starts, stops, lookup):
    source = np.random.randint(4)
    if not len(routes[source]):
        return False, routes, bits
    if operator == TWO_OPT:
        proposed, directions = _reverse_jobs(routes, bits, source)
    elif operator == TAIL_SWAP:
        target = (source + np.random.randint(1, 4)) % 4
        if not len(routes[target]):
            return False, routes, bits
        proposed, directions = _exchange_tails(routes, bits, source, target)
    else:
        target = np.random.randint(4)
        if operator == RELOCATE:
            proposed, directions = _general_relocate(routes, bits, source, target, starts, stops, lookup)
        else:
            if not len(routes[target]):
                return False, routes, bits
            proposed, directions = _swap_jobs(routes, bits, source, target)
    proposed, directions = _merge_fixed_arrays(proposed, directions, starts, stops, lookup)
    for r in range(4):
        for job in proposed[r]:
            if not eligible[job, r]:
                return False, routes, bits
    return True, proposed, directions


@njit
def _novel_hybrid(routes, bits, operator, eligible, starts, stops, lookup, seen, widths, slot):
    for _ in range(8):
        valid, proposed, directions = _propose_hybrid(routes, bits, operator, eligible, starts, stops, lookup)
        if valid and _remember_candidate(proposed, directions, seen, widths, slot):
            return True, proposed, directions
    return False, routes, bits


@njit(nogil=True)
def _hybrid_search(initial, seed, rounds, budget, checkpoints, eligible, points, processing,
                   parameters, starts, stops, lookup):
    np.random.seed(seed)
    seen = np.empty((budget + 1, lookup.shape[0] + 4), np.int64)
    widths = np.zeros(budget + 1, np.int64)
    code = np.empty(1, np.int64)
    trace = np.full(len(checkpoints), np.nan)
    calls = np.zeros((2, 4), np.int64)
    accepts = np.zeros_like(calls)
    recovered = np.zeros_like(calls)
    gains = np.zeros((2, 4))
    first_recovery_pending = initial[3] == 2
    best = (list(initial[0]), list(initial[1]), initial[2], initial[3], list(initial[4]), initial[5])
    best_score = _score(best[2], best[3], best[4], best[0])
    shake_index, checkpoint = 0, 0
    per_neighborhood = (budget - 1 + len(FEASIBLE_ORDER) - 1) // len(FEASIBLE_ORDER)

    for iteration in range(1, rounds + 1):
        feasible_phase = best_score[0] == 3
        order = FEASIBLE_ORDER if feasible_phase else RECOVERY_ORDER
        operator = order[shake_index]
        _remember_candidate(best[0], best[1], seen, widths, 0)
        found, routes, bits = _novel_hybrid(best[0], best[1], operator, eligible, starts, stops, lookup, seen, widths, 1)
        if found:
            local = _dispatch(routes, bits, points, processing, parameters, code)
            calls[0, operator] += 1
            local_score = _score(local[2], local[3], local[4], local[0])
            if local_score > best_score:
                accepts[0, operator] += 1
                if feasible_phase:
                    gains[0, operator] += best[2] - local[2]
            if first_recovery_pending and local_score[0] == 3:
                recovered[0, operator] += 1
                first_recovery_pending = False

            used, neighborhood = 1, 0
            while neighborhood < len(order) and used < budget:
                operator = order[neighborhood]
                improved, improvement, score = False, local, local_score
                for _ in range(min(per_neighborhood, budget - used)):
                    found, routes, bits = _novel_hybrid(local[0], local[1], operator, eligible, starts, stops, lookup,
                                                        seen, widths, used + 1)
                    if not found:
                        break
                    candidate = _dispatch(routes, bits, points, processing, parameters, code)
                    calls[1, operator] += 1
                    used += 1
                    rank = _score(candidate[2], candidate[3], candidate[4], candidate[0])
                    if first_recovery_pending and rank[0] == 3:
                        recovered[1, operator] += 1
                        first_recovery_pending = False
                    if rank > score:
                        improved, improvement, score = True, candidate, rank
                if improved:
                    accepts[1, operator] += 1
                    # Attribute only this accepted step, including steps in unaccepted outer chains.
                    if feasible_phase and local_score[0] == 3:
                        gains[1, operator] += local[2] - improvement[2]
                    local, local_score, neighborhood = improvement, score, 0
                else:
                    neighborhood += 1
            if local_score > best_score:
                best, best_score, shake_index = local, local_score, -1
        shake_index = (shake_index + 1) % len(order)
        if checkpoint < len(checkpoints) and iteration == checkpoints[checkpoint]:
            if best_score[0] == 3:
                trace[checkpoint] = best[2]
            checkpoint += 1
    return best, trace, calls, accepts, recovered, gains


def run_hybrid_vns(workspace, initial, seed, *, rounds=VNS_ROUNDS, budget=VNS_EVALUATIONS):
    """Evaluate Hybrid using the saved start and return its original winning timeline."""
    started = time.perf_counter()
    workspace.validate(initial.routes, initial.bits)
    w = workspace.numeric
    result, trace, calls, accepts, recovered, gains = _hybrid_search(
        (initial.routes, initial.bits, initial.value, initial.native_code, initial.operations, initial.completion),
        seed, rounds, budget, CONVERGENCE_ROUNDS, w.eligible, w.points, w.processing,
        w.parameters, w.fixed_starts, w.fixed_stops, w.fixed_lookup)
    routes, bits, value, code, operations, completion = result
    costs, loads = workspace.costs(routes, bits)
    status = {0: ScheduleStatus.FEASIBLE, 1: ScheduleStatus.INFEASIBLE, 2: ScheduleStatus.DEADLOCK}.get(
        code, ScheduleStatus.NUMERIC_FAILURE)
    if code == 0 and not math.isfinite(value):
        status = ScheduleStatus.NUMERIC_FAILURE
    state = State(routes, bits, value, completion, costs, loads, operations, status, native_code=code)
    stats = {
        phase: {
            operator: dict(
                tcp_evaluations=int(calls[i, j]), accepted_improvements=int(accepts[i, j]),
                cmax_gain_s=float(gains[i, j]), first_deadlock_recoveries=int(recovered[i, j]),
            )
            for j, operator in enumerate(OPERATOR_NAMES)
        }
        for i, phase in enumerate(PHASE_NAMES)
    }
    return HybridResult(state, int(calls.sum()), tuple(float(x) if math.isfinite(x) else None for x in trace),
                        time.perf_counter() - started, stats)

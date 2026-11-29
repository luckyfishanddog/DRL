"""ITLFOA inner search and task-level serial decoding (Xiao & Lin, 2026).

The paper does not specify roulette weights or a normalization formula. Here
equal lexicographic scores have equal rank weights, and sigma is the population
standard deviation after min-max normalization of those fitness weights.
Infeasible ranking, fixed-atom merging, TCP motion and WAIT checks are explicit
project adaptations. No production dispatcher or other search is called.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time

import numpy as np
from numba import njit

from mrta_reference.model import FixedWeldingBlock, ScheduleStatus, TCP_SCIENTIFIC_CONFIG_V1
from mrta_reference.geometry import robot_is_eligible
from mrta_reference.fixed_taskset import job_id
from mrta_reference.tcp_scheduler import (
    _templates, _first_relevant, numeric_parameters, tcp_conflict, tcp_select_directions,
)
from .wag_vns import _blocks_for, _route_tables
from .hga import _merge_fixed_arrays


POPULATION_SIZE = 40
GENERATIONS = 80
NEIGHBORS = 1
SIGMA_THRESHOLD = .3
REPLACEMENT_RATE = .2
KINDS = ('MOVE', 'SETUP', 'WELD', 'POST', 'WAIT')


@njit
def _blocks_conflict(a, na, b, nb, r, s, sd, dd, eps):
    for i in range(na):
        for j in range(nb):
            if tcp_conflict(a[i], b[j], r, s, sd, dd, eps):
                return True
    return False


@njit
def _against_committed(a, count, r, output, counts, sd, dd, eps):
    for s in range(4):
        if s == r:
            continue
        first = _first_relevant(output[s], counts[s], a[0, 5])
        for j in range(first, counts[s]):
            if output[s, j, 5] > a[count-1, 6]:
                break
            for k in range(count):
                if tcp_conflict(a[k], output[s, j], r, s, sd, dd, eps):
                    return s, int(a[k, 8]), int(output[s, j, 8])
    return -1, -1, -1


@njit
def _wait_row(r, end, output, counts, templates):
    row = np.zeros(9)
    if counts[r]:
        last = output[r, counts[r]-1]
        row[1], row[2], row[5] = last[3], last[4], last[6]
    else:
        row[1], row[2] = templates[r][0, 1], templates[r][0, 2]
    row[3], row[4], row[6], row[8] = row[1], row[2], end, 4.
    row[0] = end-row[5]
    return row


@njit
def _append_wait(r, row, output, counts):
    if row[0] <= 0.:
        return
    k = counts[r]
    if (k and output[r, k-1, 8] == 4. and output[r, k-1, 6] == row[5]
            and output[r, k-1, 3] == row[1] and output[r, k-1, 4] == row[2]):
        output[r, k-1, 6] = row[6]
        output[r, k-1, 0] = row[6]-output[r, k-1, 5]
    else:
        output[r, k] = row
        counts[r] += 1


@njit
def _finish_serial(code, output, counts, completion, remaining, remaining_length,
                   r, s, kind, event_time):
    operations = [output[k, :counts[k]].copy() for k in range(4)]
    return (code, operations, completion.copy(), remaining, max(0., remaining_length),
            max(completion), r, s, kind, event_time)


@njit
def serial_decode_arrays(routes, directions, points, processing, lengths, atom_counts, parameters):
    """Paper 4.2.2: one whole task block per idle robot and completion events.

    MOVE+SETUP+WELD+POST are contiguous, non-preemptive task blocks. Candidate
    conflicts remove the longer remaining-length route's next task. The extra
    physical check is stationary occupancy of temporarily excluded robots until
    the next completion event; a veto only removes an unsafe candidate, never
    retries another ordering. Empty/finally completed routes release their TCP.
    """
    sd, dd, eps = parameters[3], parameters[4], parameters[5]
    templates = [_templates(routes[r], directions[r], points, processing, parameters) for r in range(4)]
    total_jobs, maximum = 0, 0
    for route in routes:
        total_jobs += len(route)
        maximum = max(maximum, len(route))
    output = np.empty((4, 5*total_jobs+8, 9))
    counts = np.zeros(4, np.int64)
    pointer = np.zeros(4, np.int64)
    completion = np.zeros(4)
    suffix = np.zeros((4, maximum+1))
    remaining = 0
    for r in range(4):
        for j in range(len(routes[r])-1, -1, -1):
            node = routes[r][j]
            suffix[r, j] = suffix[r, j+1]+lengths[node]
            remaining += atom_counts[node]
    remaining_length = suffix[:, 0].sum()
    initial = np.zeros((4, 9))
    for r in range(4):
        if len(routes[r]):
            initial[r, 1:3] = templates[r][0, 1:3]
            initial[r, 3:5] = initial[r, 1:3]
    for r in range(4):
        for s in range(r+1, 4):
            if len(routes[r]) and len(routes[s]) and tcp_conflict(initial[r], initial[s], r, s, sd, dd, eps):
                return _finish_serial(1, output, counts, completion, remaining, remaining_length, r, s, 4, 0.)
    scheduled, event_time = 0, 0.
    candidates = np.empty((4, 5, 9))
    sizes = np.zeros(4, np.int64)
    blocked = np.full(4, -1, np.int64)
    blocked_kind = np.full(4, -1, np.int64)
    while scheduled < total_jobs:
        admitted = np.zeros(4, np.bool_)
        last_r, last_s, last_kind = -1, -1, -1
        last_was_wait = False
        for r in range(4):
            if pointer[r] == len(routes[r]) or completion[r] > event_time:
                continue
            j, count = pointer[r], 0
            wait = _wait_row(r, event_time, output, counts, templates)
            if wait[0] > 0.:
                candidates[r, count] = wait
                count += 1
            begin = 0 if j == 0 else 4*j-1
            stop = begin+(3 if j == 0 else 4)
            cursor = event_time
            for k in range(begin, stop):
                row = templates[r][k].copy()
                row[5], row[6] = cursor, cursor+row[0]
                candidates[r, count] = row
                count += 1
                cursor = row[6]
            sizes[r] = count
            other, own_kind, _ = _against_committed(candidates[r], count, r, output, counts, sd, dd, eps)
            blocked[r], blocked_kind[r] = other, own_kind
            admitted[r] = other < 0
            if other >= 0:
                last_r, last_s, last_kind = r, other, own_kind
        # Deterministic repeated pair arbitration, using geometric length only.
        changed = True
        while changed:
            changed = False
            for r in range(4):
                if changed:
                    break
                for s in range(r+1, 4):
                    if admitted[r] and admitted[s] and _blocks_conflict(
                            candidates[r], sizes[r], candidates[s], sizes[s], r, s, sd, dd, eps):
                        a, b = suffix[r, pointer[r]], suffix[s, pointer[s]]
                        tie = abs(a-b) <= eps*max(1., abs(a), abs(b))
                        loser = s if tie or b > a else r  # lower robot ID wins ties
                        admitted[loser] = False
                        changed = True
                        break
        # Excluded robots keep their TCP; validate exactly to the next event.
        # Removing a candidate can change that event, so repeat this finite
        # monotone filtering. There is no re-addition/backtracking/ESS search.
        while True:
            future = np.inf
            for r in range(4):
                if completion[r] > event_time:
                    future = min(future, completion[r])
                if admitted[r]:
                    future = min(future, candidates[r, sizes[r]-1, 6])
            if not math.isfinite(future):
                return _finish_serial(4 if last_was_wait else 2, output, counts, completion, remaining, remaining_length,
                                      last_r, last_s, last_kind, event_time)
            # First representable time after a closed POST endpoint; not an
            # earliest-safe-start priority or a search for a different time.
            next_event = np.nextafter(future, np.inf)
            veto = False
            for r in range(4):
                if admitted[r] or completion[r] > event_time or pointer[r] == len(routes[r]):
                    continue
                waiting = _wait_row(r, next_event, output, counts, templates).reshape((1, 9))
                other, _, kind = _against_committed(waiting, 1, r, output, counts, sd, dd, eps)
                if other >= 0:
                    return _finish_serial(3, output, counts, completion, remaining, remaining_length,
                                          r, other, kind, event_time)
                for s in range(4):
                    if admitted[s] and _blocks_conflict(waiting, 1, candidates[s], sizes[s], r, s, sd, dd, eps):
                        admitted[s] = False
                        last_r, last_s, last_kind = r, s, 4
                        last_was_wait = True
                        veto = True
                        break
                if veto:
                    break
            if not veto:
                break
        for r in range(4):
            if admitted[r]:
                for k in range(sizes[r]):
                    row = candidates[r, k]
                    if row[8] == 4.:
                        _append_wait(r, row, output, counts)
                    else:
                        output[r, counts[r]] = row
                        counts[r] += 1
                node = routes[r][pointer[r]]
                remaining -= atom_counts[node]
                remaining_length -= lengths[node]
                pointer[r] += 1
                completion[r] = candidates[r, sizes[r]-1, 6]
                scheduled += 1
            elif completion[r] <= event_time and pointer[r] < len(routes[r]):
                _append_wait(r, _wait_row(r, next_event, output, counts, templates), output, counts)
        event_time = next_event
    return _finish_serial(0, output, counts, completion, remaining, remaining_length, -1, -1, -1, event_time)


@dataclass
class Decoded:
    feasible: bool
    cmax: float | None
    remaining_tasks: int
    remaining_length: float
    partial_cmax: float
    failure_reason: str
    operations: tuple
    directions: tuple

    @property
    def status(self):
        return ScheduleStatus.FEASIBLE if self.feasible else ScheduleStatus.DEADLOCK

    @property
    def key(self):
        return ((0, self.cmax, 0., 0.) if self.feasible else
                (1, self.remaining_tasks, self.remaining_length, self.partial_cmax))


class InnerWorkspace:
    """The original fixed atoms and their existing legal, mandatory unions."""
    def __init__(self, taskset, config=TCP_SCIENTIFIC_CONFIG_V1):
        if not config.tcp_constraints:
            raise ValueError('ITLFOA experiment requires the current TCP configuration')
        self.taskset, self.config = taskset, config
        atoms = _blocks_for(taskset.parents, taskset.patterns, config)
        if set(atoms) != {t.task_id for t in taskset.tasks}:
            raise ValueError('fixed WAG atom coverage differs')
        blocks, spans = dict(atoms), {}
        offset = 0
        for parent, pattern in zip(taskset.parents, taskset.patterns):
            for lo in range(len(pattern.cuts)-1):
                for hi in range(lo+1, len(pattern.cuts)):
                    name = job_id(parent.parent_id, lo, hi)
                    spans[name] = (offset+lo, offset+hi)
                    if hi > lo+1:
                        blocks[name] = FixedWeldingBlock(parent.parent_id, name, pattern.cuts[lo], pattern.cuts[hi],
                            parent.point(pattern.cuts[lo]), parent.point(pattern.cuts[hi]),
                            tuple(r for r in range(4) if all(r in pattern.fixed_eligible[j] for j in range(lo, hi))))
            offset += len(pattern.cuts)-1
        # Reuse the existing table builder, with a single-layout lifetime.
        self.ids, index, self.points, self.travel, self.processing = _route_tables.__wrapped__(
            tuple(blocks[k] for k in sorted(blocks)), config)
        self.atomic_nodes = np.array([index[t.task_id] for t in taskset.tasks], np.int64)
        self.starts = np.array([spans[name][0] for name in self.ids], np.int64)
        self.stops = np.array([spans[name][1] for name in self.ids], np.int64)
        self.atom_counts = self.stops-self.starts
        self.lookup = np.full((offset, offset+1), -1, np.int64)
        self.lookup[self.starts, self.stops] = np.arange(len(self.ids))
        prefix = np.concatenate(([0.], np.cumsum([t.length for t in taskset.tasks])))
        self.lengths = prefix[self.stops]-prefix[self.starts]
        self.eligible = np.array([[robot_is_eligible(blocks[name], r, config) for r in range(4)]
                                 for name in self.ids], np.bool_).reshape((-1, 4))
        self.parameters = numeric_parameters(config)

    def validate(self, chromosome):
        flat = [n for route in chromosome for n in route]
        if len(chromosome) != 4 or sorted(flat) != sorted(self.atomic_nodes.tolist()):
            raise ValueError('chromosome must contain every fixed atom exactly once')
        if any(not self.eligible[n, r] for r, route in enumerate(chromosome) for n in route):
            raise ValueError('ineligible task assignment')

    def decode(self, chromosome):
        self.validate(chromosome)
        raw = [np.array(route, np.int64) for route in chromosome]
        routes, _ = _merge_fixed_arrays(raw, [np.zeros(len(row), np.int64) for row in raw],
                                       self.starts, self.stops, self.lookup)
        directions = tcp_select_directions(routes, self.travel, self.points, self.parameters)
        code, operations, _, remaining, length, partial, r, s, kind, event_time = serial_decode_arrays(
            routes, directions, self.points, self.processing, self.lengths, self.atom_counts, self.parameters)
        reason = ''
        if code:
            label = ('INITIAL_TCP_CONFLICT' if code == 1 else
                     'WAIT_CONFLICT_BEFORE_NEXT_COMPLETION' if code == 3 else
                     'WAIT_VETO_REMOVED_LAST_CANDIDATE' if code == 4 else 'NO_ADMISSIBLE_TASK_AT_COMPLETION_EVENT')
            reason = f'{label}; t={event_time:.12g}; R{r}/R{s}; operation={KINDS[kind] if kind>=0 else "unknown"}'
        return Decoded(code == 0, float(partial) if code == 0 else None, int(remaining), float(length),
                       float(partial), reason, tuple(operations), tuple(tuple(int(b) for b in row) for row in directions))


def random_chromosome(workspace, rng):
    routes = [[] for _ in range(4)]
    for node in workspace.atomic_nodes:
        available = np.flatnonzero(workspace.eligible[node]).tolist()
        routes[available[0] if len(available) == 1 else rng.choice(available)].append(int(node))
    for route in routes:
        rng.shuffle(route)
    return tuple(tuple(route) for route in routes)


def neighbor(chromosome, eligible, rng, operator=None):
    """One uniformly chosen paper operator; unavailable moves are legal no-ops."""
    routes = [list(route) for route in chromosome]
    operator = rng.randrange(1, 5) if operator is None else operator
    if operator in (1, 2):
        r = rng.randrange(4)
        if len(routes[r]) >= 2:
            a, b = rng.sample(range(len(routes[r])), 2)
            if operator == 1:
                routes[r].insert(b, routes[r].pop(a))
            else:
                routes[r][a], routes[r][b] = routes[r][b], routes[r][a]
    elif operator == 3:
        r = rng.randrange(4)
        if routes[r]:
            a = rng.randrange(len(routes[r]));node = routes[r][a]
            targets = [s for s in range(4) if s != r and eligible[node, s]]
            if targets:
                s = rng.choice(targets)
                routes[r].pop(a);routes[s].insert(rng.randrange(len(routes[s])+1), node)
    elif operator == 4:
        r, s = rng.sample(range(4), 2)
        a = [k for k, node in enumerate(routes[r]) if eligible[node, s]]
        b = [k for k, node in enumerate(routes[s]) if eligible[node, r]]
        if a and b:
            x, y = routes[r].pop(rng.choice(a)), routes[s].pop(rng.choice(b))
            routes[r].insert(rng.randrange(len(routes[r])+1), y)
            routes[s].insert(rng.randrange(len(routes[s])+1), x)
    else:
        raise ValueError('operator must be 1, 2, 3 or 4')
    return tuple(tuple(route) for route in routes)


def rank_weights(decoded):
    order = sorted(range(len(decoded)), key=lambda i: decoded[i].key)
    weights = np.empty(len(decoded))
    previous, rank = None, 0
    for position, i in enumerate(order):
        if decoded[i].key != previous:
            rank, previous = position, decoded[i].key
        weights[i] = len(decoded)-rank
    return weights


def normalized_fitness_std(decoded):
    weights = rank_weights(decoded)
    span = float(weights.max()-weights.min())
    return float(np.std((weights-weights.min())/span)) if span else 0.


@dataclass
class InnerResult:
    initial_feasible_count: int
    final_feasible: bool
    first_feasible_generation: int | None
    best_cmax: float | None
    best_remaining_tasks: int | None
    runtime_s: float
    failure_reason: str
    generations: int
    decoding_calls: int
    replacement_individuals: int
    best_chromosome: tuple
    best_decoded: Decoded


def run_itlfoa_inner(taskset, *, seed, config=TCP_SCIENTIFIC_CONFIG_V1,
                     population_size=POPULATION_SIZE, generations=GENERATIONS):
    """One run. Formal entry always uses the fixed 40/80 paper parameters."""
    if population_size < 1 or generations < 0:
        raise ValueError('positive population size and non-negative generations required')
    started = time.perf_counter()
    workspace, rng = InnerWorkspace(taskset, config), random.Random(seed)
    best, best_bad, first_generation = None, None, None
    calls, replacements = 0, 0
    def evaluate(chromosome, generation):
        nonlocal best, best_bad, first_generation, calls
        decoded = workspace.decode(chromosome);calls += 1
        individual = (chromosome, decoded)
        if best is None or decoded.key < best[1].key:
            best = individual
        if not decoded.feasible and (best_bad is None or decoded.key < best_bad.key):
            best_bad = decoded
        if decoded.feasible and first_generation is None:
            first_generation = generation
        return individual
    population = [evaluate(random_chromosome(workspace, rng), 0) for _ in range(population_size)]
    initial_count = sum(item[1].feasible for item in population)
    for generation in range(1, generations+1):
        children = [evaluate(neighbor(item[0], workspace.eligible, rng), generation) for item in population]
        pool = population+children
        weights = rank_weights([item[1] for item in pool])
        population = [best]+rng.choices(pool, weights=weights, k=population_size-1)
        if normalized_fitness_std([item[1] for item in population]) < SIGMA_THRESHOLD:
            count = min(population_size-1, max(1, round(population_size*REPLACEMENT_RATE)))
            for index in rng.sample(range(1, population_size), count):
                population[index] = evaluate(random_chromosome(workspace, rng), generation)
            replacements += count
            population[0] = best
        if generation % 20 == 0:
            print('ITLFOA_GENERATION', seed, generation, 'feasible', best[1].feasible,
                  'remaining', best[1].remaining_tasks, 'decodes', calls, flush=True)
    return InnerResult(initial_count, best[1].feasible, first_generation, best[1].cmax,
        None if best_bad is None else best_bad.remaining_tasks, time.perf_counter()-started,
        '' if best[1].feasible else best[1].failure_reason, generations, calls, replacements, best[0], best[1])

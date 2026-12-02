"""Regressions for native-feedback, fixed-atom feasible initialization."""
from __future__ import annotations

from dataclasses import replace
import math
import random
import time

import numpy as np
import pytest

from mrta_reference.fixed_taskset import generate_taskset
from mrta_reference.model import ParentWeld, ScheduleStatus, TCP_SCIENTIFIC_CONFIG_V1
from mrta_search import gnn_vns_br as search


CONFIG = TCP_SCIENTIFIC_CONFIG_V1


def empty_routes():
    return [np.empty(0, np.int64) for _ in range(4)]


@pytest.fixture
def workspace():
    parents = (ParentWeld("p", (1., 9.), (7., 9.)),
               ParentWeld("q", (12., 9.), (14., 9.)),
               ParentWeld("r", (1., 2.), (3., 2.)))
    return search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)


def span(workspace, parent, lo=0, hi=None):
    nodes = [workspace.index[t.task_id] for t in workspace.taskset.tasks
             if t.source_parent_id == parent]
    hi = len(nodes) if hi is None else hi
    numeric = workspace.numeric
    return int(numeric.fixed_lookup[numeric.fixed_starts[nodes[lo]],
                                    numeric.fixed_stops[nodes[hi - 1]]])


def one_job(workspace, parent="p", robot=0, *, lo=0, hi=None, direction=0):
    routes, bits = empty_routes(), empty_routes()
    routes[robot] = np.array([span(workspace, parent, lo, hi)], np.int64)
    bits[robot] = np.array([direction], np.int64)
    return routes, bits


def fake_native(monkeypatch, code=0):
    calls = []

    def evaluate(routes, travel, processing, points, parameters, bits, **options):
        calls.append(search.route_identity(routes, bits))
        native_code = code(routes, bits) if callable(code) else code
        options["native_code"][0] = native_code
        operations = [np.empty((0, 9)) for _ in range(4)]
        completion = np.array([10., 0., 0., 0.]) if native_code == 0 else np.zeros(4)
        value = 10. if native_code == 0 else math.inf
        return value, [vector.copy() for vector in bits], operations, completion

    monkeypatch.setattr(search, "_priority_arrays", evaluate)
    return calls


def test_partial_coverage_is_legal_but_not_a_complete_solution(workspace):
    routes, bits = one_job(workspace, hi=2)
    assert workspace.validate_partial(routes, bits)
    with pytest.raises(ValueError):
        workspace.validate(routes, bits)


@pytest.mark.parametrize("violation", ["overlap", "reachability", "direction", "unmerged"])
def test_partial_validation_rejects_structurally_invalid_routes(workspace, violation):
    routes, bits = one_job(workspace, hi=2)
    if violation == "overlap":
        routes[1] = np.array([span(workspace, "p", 1, 2)], np.int64)
        bits[1] = np.array([0], np.int64)
    elif violation == "reachability":
        routes[2], routes[0] = routes[0], routes[2]
        bits[2], bits[0] = bits[0], bits[2]
    elif violation == "direction":
        bits[0][0] = 2
    else:
        routes[0] = np.array([span(workspace, "p", 0, 1), span(workspace, "p", 1, 2)], np.int64)
        bits[0] = np.array([0, 0], np.int64)
    with pytest.raises(ValueError):
        workspace.validate_partial(routes, bits)


@pytest.mark.parametrize("code, expected", [
    (0, ScheduleStatus.FEASIBLE),
    (1, ScheduleStatus.INFEASIBLE),
    (2, ScheduleStatus.DEADLOCK),
    (3, ScheduleStatus.NUMERIC_FAILURE),  # Unknown native code must fail explicitly.
])
def test_native_code_controls_partial_status_even_with_no_operations(workspace, monkeypatch, code, expected):
    calls = fake_native(monkeypatch, code)
    state = workspace.evaluate_partial(*one_job(workspace, hi=2))
    assert state.status is expected
    assert state.native_code == code
    assert not any(len(operations) for operations in state.operations)
    assert len(calls) == 1


def test_complete_partial_result_and_packaging_reuse_native_evaluation(workspace, monkeypatch):
    calls = fake_native(monkeypatch)
    routes, bits = empty_routes(), empty_routes()
    for robot, parent in ((0, "p"), (1, "q"), (2, "r")):
        routes[robot] = np.array([span(workspace, parent)], np.int64)
        bits[robot] = np.array([0], np.int64)
    partial = workspace.evaluate_partial(routes, bits)
    complete = workspace.evaluate(routes, bits)
    packaged = workspace.schedule_result(complete)
    assert partial.feasible and complete.feasible
    assert packaged.status is ScheduleStatus.FEASIBLE
    assert complete.value == partial.value
    assert workspace.evaluations == len(calls) == 1


def test_extensions_preserve_prefixes_and_pair_both_directions(workspace, monkeypatch):
    fake_native(monkeypatch)
    state = workspace.evaluate_partial(*one_job(workspace, hi=2, direction=1))
    old_routes = [route.copy() for route in state.routes]
    old_bits = [bits.copy() for bits in state.bits]
    extensions = workspace._initial_extensions(state, parent_candidates=2, candidate_limit=8)
    assert extensions and len(extensions) <= 8
    directions = {}
    for routes, bits in extensions:
        assert workspace.validate_partial(routes, bits)
        appended = []
        for robot in range(4):
            np.testing.assert_array_equal(routes[robot][:len(old_routes[robot])], old_routes[robot])
            np.testing.assert_array_equal(bits[robot][:len(old_bits[robot])], old_bits[robot])
            appended.extend((robot, int(node), int(bit))
                            for node, bit in zip(routes[robot][len(old_routes[robot]):],
                                                 bits[robot][len(old_bits[robot]):]))
        assert len(appended) == 1
        robot, node, direction = appended[0]
        directions.setdefault((robot, node), set()).add(direction)
    assert all(values == {0, 1} for values in directions.values())
    for before, after in zip(old_routes + old_bits, state.routes + state.bits):
        np.testing.assert_array_equal(before, after)


def test_mrv_expands_restricted_parent_before_flexible_parent(monkeypatch):
    parents = (ParentWeld("restricted", (1., 10.), (3., 10.)),
               ParentWeld("flexible", (12., 6.), (14., 6.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    fake_native(monkeypatch)
    state = workspace.evaluate_partial(empty_routes(), empty_routes())
    extensions = workspace._initial_extensions(state, parent_candidates=1, candidate_limit=8)
    assert extensions
    for routes, _ in extensions:
        selected = [int(node) for route in routes for node in route]
        assert len(selected) == 1
        assert workspace.numeric.ids[selected[0]].startswith("restricted::")


def test_mrv_counts_owner_excluded_by_previous_contiguous_run(monkeypatch):
    parents = (ParentWeld("p", (1., 10.), (7., 10.)),
               ParentWeld("q", (12., 10.), (16., 10.)),
               ParentWeld("near_q", (11., 7.), (17., 7.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    fake_native(monkeypatch)
    state = workspace.evaluate_partial(*one_job(workspace, hi=2))
    # q has two upper-rail owners and more nearby geometry; p has only R1
    # left because extending its R0-owned run would rewrite the prefix.
    extensions = workspace._initial_extensions(state, parent_candidates=1, candidate_limit=8)
    assert extensions
    for routes, bits in extensions:
        assert workspace.validate_partial(routes, bits)
        np.testing.assert_array_equal(routes[0], state.routes[0])
        np.testing.assert_array_equal(bits[0], state.bits[0])
        assert len(routes[1]) == 1 and not len(routes[2]) and not len(routes[3])
        assert workspace.numeric.ids[int(routes[1][0])].startswith("p::")


def test_maximal_runs_and_each_mrv_parent_survive_candidate_truncation(monkeypatch):
    parents = (ParentWeld("left", (1., 10.), (7., 10.)),
               ParentWeld("right", (12., 10.), (18., 10.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    fake_native(monkeypatch)
    state = workspace.evaluate_partial(empty_routes(), empty_routes())
    extensions = workspace._initial_extensions(state, parent_candidates=2, candidate_limit=8)
    assert 0 < len(extensions) <= 8
    selected = {int(node) for routes, _ in extensions for route in routes for node in route}
    for parent in ("left", "right"):
        maximum = span(workspace, parent)
        assert workspace.numeric.fixed_stops[maximum] - workspace.numeric.fixed_starts[maximum] > 1
        assert maximum in selected, f"maximal run for MRV parent {parent} was truncated"


def test_real_tcp_initialization_covers_atoms_once_and_reuses_complete_schedule(monkeypatch):
    parents = (ParentWeld("p", (1., 10.), (7., 10.)),
               ParentWeld("q", (17., 10.), (19., 10.)),
               ParentWeld("r", (1., 2.), (3., 2.)),
               ParentWeld("s", (17., 2.), (19., 2.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    native = search._priority_arrays
    native_calls = []

    def counted_native(*args, **kwargs):
        native_calls.append(1)
        return native(*args, **kwargs)

    monkeypatch.setattr(search, "_priority_arrays", counted_native)
    state = workspace.initialize_feasible(random.Random(7), time.perf_counter() + 60., max_evaluations=100)
    assert state is not None and state.feasible
    assert state.native_code == 0
    assert workspace.validate(state.routes, state.bits)
    coverage = np.zeros(len(workspace.numeric.atomic_nodes), np.int64)
    for route in state.routes:
        for node in route:
            coverage[workspace.numeric.fixed_starts[node]:workspace.numeric.fixed_stops[node]] += 1
    np.testing.assert_array_equal(coverage, np.ones_like(coverage))
    evaluated = workspace.evaluations
    assert 0 < evaluated == len(native_calls) <= 100
    assert workspace.evaluate(state.routes, state.bits) is state
    schedule = workspace.schedule_result(state)
    assert schedule.status is ScheduleStatus.FEASIBLE
    assert schedule.cmax == pytest.approx(state.value)
    assert any(len(operations) for operations in state.operations)
    assert workspace.evaluations == len(native_calls) == evaluated


def test_beam_keeps_a_deadlock_prefix_when_feasible_prefixes_fill_width(workspace, monkeypatch):
    fake_native(monkeypatch)
    feasible = [workspace.evaluate_partial(*one_job(workspace, hi=2, robot=robot))
                for robot in (0, 1)]
    feasible.append(workspace.evaluate_partial(*one_job(workspace, parent="q")))
    base = workspace.evaluate_partial(*one_job(workspace, parent="r", robot=2))
    deadlock = replace(base, value=math.inf, evaluation_status=ScheduleStatus.DEADLOCK, native_code=2)
    selected = workspace._select_initial_beam(feasible + [deadlock], beam_width=3)
    assert len(selected) <= 3
    assert any(state.feasible for state in selected)
    assert any(state.status is ScheduleStatus.DEADLOCK for state in selected)


def test_zero_operation_deadlock_prefix_can_extend_to_complete_feasible(monkeypatch):
    parents = (ParentWeld("p", (1., 10.), (3., 10.)),
               ParentWeld("q", (12., 2.), (14., 2.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    calls = fake_native(monkeypatch, lambda routes, bits: 2 if sum(map(len, routes)) == 1 else 0)

    def extensions(state, parent_candidates=2, candidate_limit=8):
        routes = [route.copy() for route in state.routes]
        bits = [vector.copy() for vector in state.bits]
        robot, parent = (0, "p") if not any(map(len, routes)) else (2, "q")
        routes[robot] = np.array([span(workspace, parent)], np.int64)
        bits[robot] = np.array([0], np.int64)
        return [(routes, bits)]

    monkeypatch.setattr(workspace, "_initial_extensions", extensions)
    state = workspace.initialize_feasible(random.Random(7), time.perf_counter() + 30., max_evaluations=10)
    assert state is not None and state.feasible
    assert workspace.validate(state.routes, state.bits)
    assert workspace.initialization["deadlock_prefixes_retained"] >= 1
    assert len(calls) <= 3


def test_native_evaluation_budget_and_expired_deadline_stop_initialization(workspace, monkeypatch):
    calls = fake_native(monkeypatch)
    state = workspace.initialize_feasible(random.Random(7), time.perf_counter() + 30., max_evaluations=1)
    assert state is None
    assert len(calls) <= 1
    expired_workspace = search.FixedWorkspace(workspace.taskset, CONFIG)
    prior = len(calls)
    assert expired_workspace.initialize_feasible(random.Random(7), time.perf_counter() - 1.) is None
    assert len(calls) == prior


def complete_deadlock(workspace):
    routes, bits = empty_routes(), empty_routes()
    routes[0] = np.array([span(workspace, "p"), span(workspace, "q")], np.int64)
    bits[0] = np.array([1, 0], np.int64)
    routes[2] = np.array([span(workspace, "r")], np.int64)
    bits[2] = np.array([1], np.int64)
    costs, loads = workspace.costs(routes, bits)
    workspace.validate(routes, bits)
    return search.State(routes, bits, math.inf, np.zeros(4), costs, loads,
                        [np.empty((0, 9)) for _ in range(4)],
                        ScheduleStatus.DEADLOCK, native_code=2)


def test_repair_insertion_preserves_whole_jobs_other_order_and_direction(workspace):
    state = complete_deadlock(workspace)
    candidates = workspace._initial_repair_candidates(state, 8)
    insertions = [(routes, bits) for kind, routes, bits in candidates if kind == "INSERTION"]
    assert insertions
    p, q = span(workspace, "p"), span(workspace, "q")
    for routes, bits in insertions:
        assert workspace.validate(routes, bits)
        np.testing.assert_array_equal(routes[0], [q, p])
        assert bits[0][0] == 0  # q's gene must not inherit p's old direction.
        for robot in (1, 2, 3):
            np.testing.assert_array_equal(routes[robot], state.routes[robot])
            np.testing.assert_array_equal(bits[robot], state.bits[robot])
    assert any(tuple(bits[0]) == (0, 1) for _, bits in insertions)
    np.testing.assert_array_equal(state.routes[0], [p, q])
    np.testing.assert_array_equal(state.bits[0], [1, 0])
    assert workspace.evaluations == 0


def test_repair_move_requires_common_eligibility_and_preserves_full_coverage(workspace):
    state = complete_deadlock(workspace)
    moves = [(routes, bits) for kind, routes, bits in workspace._initial_repair_candidates(state, 8)
             if kind == "MOVE"]
    assert moves
    for routes, bits in moves:
        assert workspace.validate(routes, bits)
        for robot, route in enumerate(routes):
            assert np.all(workspace.numeric.eligible[route, robot])
        # The lower-only job cannot move to either upper robot.
        lower = span(workspace, "r")
        assert not any(lower in routes[robot] for robot in (0, 1))
        assert sum(len(route) for route in routes) == 3
    assert workspace.evaluations == 0


def test_repair_slots_keep_other_eligible_receivers_before_repeating_gaps():
    parents = (ParentWeld("p", (8., 6.), (10., 6.)),
               ParentWeld("q", (1., 10.), (2., 10.)),
               ParentWeld("r", (1., 2.), (2., 2.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    state = complete_deadlock(workspace)
    # Only p is pending; the lower robot has submitted its complete job.
    state.operations[2] = np.zeros((3, 9))
    state.operations[2][:, 7] = span(workspace, "r")
    state.operations[2][:, 8] = [1, 2, 3]
    assert workspace._initial_pending(state) == [(0, span(workspace, "p"), 1)]
    moves = [(routes, bits) for kind, routes, bits in workspace._initial_repair_candidates(state, 8)
             if kind == "MOVE"]
    receivers = {robot for routes, _ in moves for robot in range(1, 4)
                 if span(workspace, "p") in routes[robot]}
    assert receivers == {1, 2, 3}
    assert all(workspace.validate(routes, bits) for routes, bits in moves)
    assert workspace.evaluations == 0


def test_repair_move_remerges_contiguous_atoms_and_keeps_other_genes(workspace):
    routes, bits = empty_routes(), empty_routes()
    routes[0] = np.array([span(workspace, "p", 0, 2)], np.int64)
    bits[0] = np.array([1], np.int64)
    routes[1] = np.array([span(workspace, "q"), span(workspace, "p", 2)], np.int64)
    bits[1] = np.array([0, 0], np.int64)
    routes[2] = np.array([span(workspace, "r")], np.int64)
    bits[2] = np.array([1], np.int64)
    costs, loads = workspace.costs(routes, bits)
    state = search.State(routes, bits, math.inf, np.zeros(4), costs, loads,
                         [np.empty((0, 9)) for _ in range(4)], ScheduleStatus.DEADLOCK, native_code=2)
    workspace.validate(routes, bits)
    merged = [(candidate, genes) for kind, candidate, genes in workspace._initial_repair_candidates(state, 8)
              if kind == "MOVE" and not len(candidate[0]) and span(workspace, "p") in candidate[1]]
    assert merged
    for candidate, genes in merged:
        assert workspace.validate(candidate, genes)
        assert sum(len(row) for row in candidate) == 3
        q_location = int(np.flatnonzero(candidate[1] == span(workspace, "q"))[0])
        assert genes[1][q_location] == 0


def test_second_repair_layer_reads_pending_jobs_from_its_new_parent(workspace, monkeypatch):
    state = complete_deadlock(workspace)
    pending = []
    p, q = span(workspace, "p"), span(workspace, "q")
    calls = fake_native(monkeypatch, lambda routes, bits: 0 if len(routes[1]) else 2)

    def candidates(parent, limit):
        pending.append(workspace._initial_pending(parent)[0][1])
        routes, bits = list(parent.routes), list(parent.bits)
        if len(pending) == 1:
            assert limit == 8
            routes[0] = np.array([q, p], np.int64)
            bits[0] = np.array([0, 1], np.int64)
            return [("INSERTION", routes, bits)]
        assert limit == 4 and pending == [p, q]
        routes[0] = np.array([p], np.int64)
        bits[0] = np.array([1], np.int64)
        routes[1] = np.array([q], np.int64)
        bits[1] = np.array([0], np.int64)
        return [("MOVE", routes, bits)]

    monkeypatch.setattr(workspace, "_initial_repair_candidates", candidates)
    recovered = workspace._repair_deadlocked_initial_state(state, time.perf_counter() + 30.)
    assert recovered is not None and recovered.native_code == 0 and recovered.feasible
    assert workspace.validate(recovered.routes, recovered.bits)
    assert workspace.initialization["repair_operation"] == "INSERTION>MOVE"
    assert workspace.initialization["repair_depth"] == 2
    assert workspace.initialization["repair_evaluations"] == len(calls) == 2
    evaluated = workspace.evaluations
    assert workspace.schedule_result(recovered).status is ScheduleStatus.FEASIBLE
    assert workspace.evaluations == evaluated


@pytest.mark.parametrize("budget", [3, 16])
def test_two_layer_repair_caps_roots_calls_and_reuses_route_cache(workspace, monkeypatch, budget):
    state = complete_deadlock(workspace)
    calls = fake_native(monkeypatch, 2)
    generate = workspace._initial_repair_candidates
    visits = []

    def candidates(parent, limit):
        visits.append(limit)
        return generate(parent, limit)

    monkeypatch.setattr(workspace, "_initial_repair_candidates", candidates)
    assert workspace._repair_deadlocked_initial_state(
        state, time.perf_counter() + 30., max_evaluations=budget) is None
    first_calls = len(calls)
    assert 0 < first_calls <= budget
    assert visits[0] == 8 and len(visits) <= 3 and all(limit == 4 for limit in visits[1:])
    assert workspace.initialization["repair_evaluations"] == first_calls
    assert len(set(calls)) == len(calls)
    # A second identical root must use the same route cache; a third is refused.
    workspace._repair_deadlocked_initial_state(state, time.perf_counter() + 30., max_evaluations=budget)
    assert workspace.initialization["repair_roots"] == 2
    assert workspace.initialization["repair_evaluations"] == len(calls) <= 32
    before, generated = len(calls), len(visits)
    assert workspace._repair_deadlocked_initial_state(state, time.perf_counter() + 30.) is None
    assert len(calls) == before and len(visits) == generated


def test_repair_rejects_incomplete_or_ineligible_candidates_without_native_calls(workspace, monkeypatch):
    state = complete_deadlock(workspace)
    bad = one_job(workspace)
    routes, bits = [row.copy() for row in state.routes], [row.copy() for row in state.bits]
    routes[1], routes[2] = routes[2], routes[1]
    bits[1], bits[2] = bits[2], bits[1]
    monkeypatch.setattr(workspace, "_initial_repair_candidates",
                        lambda parent, limit: [("INSERTION", *bad), ("MOVE", routes, bits)])
    calls = fake_native(monkeypatch, 0)
    assert workspace._repair_deadlocked_initial_state(state, time.perf_counter() + 30.) is None
    assert workspace.initialization["repair_evaluations"] == len(calls) == 0
    assert workspace.initialization["structural_invalid_evaluations"] == 2


def test_real_native_deadlock_is_recovered_by_whole_job_move_without_rescheduling():
    parents = (ParentWeld("p", (1., 10.), (6., 10.)),
               ParentWeld("q", (8., 10.), (3., 10.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    routes, bits = empty_routes(), empty_routes()
    for robot, parent in ((0, "p"), (1, "q")):
        routes[robot] = np.array([span(workspace, parent)], np.int64)
        bits[robot] = np.array([0], np.int64)
    original = workspace.evaluate(routes, bits)
    assert original.status is ScheduleStatus.DEADLOCK and original.native_code == 2
    previous = workspace.evaluations
    recovered = workspace._repair_deadlocked_initial_state(original, time.perf_counter() + 60.)
    assert recovered is not None and recovered.feasible and recovered.native_code == 0
    assert workspace.validate(recovered.routes, recovered.bits)
    assert math.isfinite(recovered.value) and any(len(ops) for ops in recovered.operations)
    assert workspace.initialization["repair_operation"] == "MOVE"
    assert 0 < workspace.evaluations-previous == workspace.initialization["repair_evaluations"] <= 16
    assert sum(bool(len(route)) for route in recovered.routes) == 1
    evaluated = workspace.evaluations
    packaged = workspace.schedule_result(recovered)
    assert packaged.status is ScheduleStatus.FEASIBLE and packaged.cmax == recovered.value
    assert workspace.evaluate(recovered.routes, recovered.bits) is recovered
    assert workspace.evaluations == evaluated


def test_initializer_repairs_complete_deadlock_within_its_original_budget(workspace, monkeypatch):
    complete = complete_deadlock(workspace)
    calls = fake_native(monkeypatch, lambda routes, bits: 0 if len(routes[1]) else 2)
    stages = []

    def extensions(prefix, parent_candidates=2, candidate_limit=8):
        stages.append("construct")
        return [(complete.routes, complete.bits)]

    def candidates(parent, limit):
        stages.append("repair")
        routes, bits = list(parent.routes), list(parent.bits)
        routes[0] = np.array([span(workspace, "p")], np.int64)
        bits[0] = np.array([1], np.int64)
        routes[1] = np.array([span(workspace, "q")], np.int64)
        bits[1] = np.array([0], np.int64)
        return [("MOVE", routes, bits)]

    monkeypatch.setattr(workspace, "_initial_extensions", extensions)
    monkeypatch.setattr(workspace, "_initial_repair_candidates", candidates)
    recovered = workspace.initialize_feasible(random.Random(7), time.perf_counter() + 30., max_evaluations=2)
    assert recovered is not None and recovered.feasible and recovered.native_code == 0
    assert workspace.validate(recovered.routes, recovered.bits)
    assert stages == ["construct", "repair"]  # No recursive MRV reconstruction.
    assert workspace.initialization["repair_evaluations"] == 1
    assert workspace.initialization["native_evaluations"] == len(calls) == 2
    assert workspace.initialization["max_evaluations"] == 2
    assert workspace.initialization["repair_operation"] == "MOVE"





@pytest.mark.parametrize("failed_initialization", ["none", "deadlock"])
def test_main_entry_stops_before_gnn_or_neighborhood_search_after_initialization_failure(
        monkeypatch, failed_initialization):
    taskset = generate_taskset((ParentWeld("p", (1., 10.), (3., 10.)),), CONFIG)

    def initialize(workspace, rng, deadline):
        workspace.initialization = {"status": "DEADLOCK", "failure_reason": "BEAM_EXHAUSTED"}
        if failed_initialization == "none":
            return None
        return search.State(empty_routes(), empty_routes(), math.inf,
                            np.zeros(4), np.zeros(4), np.zeros(4),
                            [np.empty((0, 9)) for _ in range(4)],
                            ScheduleStatus.DEADLOCK, native_code=2)

    def forbidden(*args, **kwargs):
        raise AssertionError("GNN and M1-M6 must not recover failed initialization")

    class Model:
        eval = forbidden

    monkeypatch.setattr(search.FixedWorkspace, "initialize_feasible", initialize)
    monkeypatch.setattr(search, "candidate_actions", forbidden)
    monkeypatch.setattr(search, "local_graph", forbidden)
    with pytest.raises(RuntimeError, match="FEASIBLE initialization failed"):
        search.run_gnn_vns_br(taskset, Model(), seed=7, config=CONFIG)



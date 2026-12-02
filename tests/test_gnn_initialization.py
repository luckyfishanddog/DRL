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
        calls.append(tuple(tuple(map(int, route)) for route in routes))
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


@pytest.mark.parametrize("budget, recover, expected_feasible, expected_calls", [
    (3, True, False, 3),  # The retry cannot reset the original budget.
    (4, True, True, 4),
    (6, False, False, 4),  # A failed retry must not start a third pass.
])
def test_feedback_reconstruction_shares_budget_and_reuses_cached_routes(
        monkeypatch, budget, recover, expected_feasible, expected_calls):
    parents = (ParentWeld("p", (1., 10.), (3., 10.)),
               ParentWeld("q", (12., 2.), (14., 2.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)

    def outcome(routes, bits):
        if sum(map(len, routes)) < 2:
            return 0
        return 0 if recover and len(routes[1]) else 2

    calls = fake_native(monkeypatch, outcome)
    passes = []
    original_prefix = one_job(workspace)

    def extensions(state, parent_candidates=2, candidate_limit=8):
        feedback = bool(getattr(workspace, "_initial_priority_parents", ()))
        if not any(map(len, state.routes)):
            passes.append(feedback)
            # Retrying the old prefix exercises a cache hit across passes;
            # the feedback alternative assigns p to its other legal owner.
            return [original_prefix, one_job(workspace, robot=1)] if feedback else [original_prefix]
        routes = [route.copy() for route in state.routes]
        bits = [vector.copy() for vector in state.bits]
        routes[2] = np.array([span(workspace, "q")], np.int64)
        bits[2] = np.array([0], np.int64)
        return [(routes, bits)]

    monkeypatch.setattr(workspace, "_initial_extensions", extensions)
    state = workspace.initialize_feasible(random.Random(7), time.perf_counter() + 30., max_evaluations=budget)
    assert (state is not None and state.feasible) is expected_feasible
    assert passes == [False, True]
    assert workspace.initialization["feedback_reconstructions"] == 1
    assert workspace.initialization["max_evaluations"] == budget
    assert workspace.initialization["native_evaluations"] == workspace.evaluations == len(calls) == expected_calls
    assert len(calls) <= budget and len(set(calls)) == len(calls)
    assert workspace.initialization["deadlock_evaluations"] == 1 + int(not recover)
    workspace.evaluate_partial(*original_prefix)
    assert len(calls) == expected_calls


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


@pytest.mark.parametrize("retry_reaches_complete, expected_code, expected_status, expected_owner", [
    (False, 1, "INFEASIBLE", "R1:"),
    (True, 2, "DEADLOCK", "R2:"),
])
def test_failure_report_uses_one_consistent_witness_across_feedback_passes(
        monkeypatch, retry_reaches_complete, expected_code, expected_status, expected_owner):
    parents = (ParentWeld("p", (1., 10.), (3., 10.)),
               ParentWeld("q", (12., 2.), (14., 2.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)

    def outcome(routes, bits):
        if sum(map(len, routes)) == 1:
            return 2 if len(routes[0]) else 0
        return 1 if len(routes[0]) else 2

    calls = fake_native(monkeypatch, outcome)

    def extensions(state, parent_candidates=2, candidate_limit=8):
        feedback = bool(getattr(workspace, "_initial_priority_parents", ()))
        if not any(map(len, state.routes)):
            return [one_job(workspace, robot=1 if feedback else 0)]
        if feedback and not retry_reaches_complete:
            return []
        routes = [route.copy() for route in state.routes]
        bits = [vector.copy() for vector in state.bits]
        routes[2] = np.array([span(workspace, "q")], np.int64)
        bits[2] = np.array([0], np.int64)
        return [(routes, bits)]

    monkeypatch.setattr(workspace, "_initial_extensions", extensions)
    assert workspace.initialize_feasible(random.Random(7), time.perf_counter() + 30., max_evaluations=10) is None
    report = workspace.initialization
    # A partial deadlock must not overwrite the more complete code-1 witness;
    # at equal complete coverage, the retry's actual code-2 witness wins.
    assert report["deadlock_evaluations"] >= 1
    assert report["initial_conflict_evaluations"] == 1
    assert report["status"] == report["failure_state_status"] == expected_status
    assert report["failure_native_code"] == expected_code
    assert report["failure_coverage"] == len(workspace.numeric.atomic_nodes) == 2
    assert report["failure_posts"] == 0
    assert expected_owner in report["failure_pending"] and "R3:" in report["failure_pending"]
    assert f"native_code={expected_code};" in report["failure_reason"]
    assert f"pending={report['failure_pending']}" in report["failure_reason"]
    assert report["feedback_reconstructions"] == 1
    assert report["native_evaluations"] == len(calls) == 3 + int(retry_reaches_complete)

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


@pytest.mark.parametrize("source", ["restricted_first", "load_travel", "spatial", "randomized_insertion"])
def test_complete_constructors_preserve_atoms_merge_directions_and_real_eligibility(source):
    parents = (ParentWeld("p", (1., 9.), (7., 9.)),
               ParentWeld("q", (12., 9.), (14., 9.)),
               ParentWeld("r", (1., 2.), (3., 2.)))
    taskset = generate_taskset(parents, CONFIG)
    # An asymmetric fixed qualification fixture exposes the spatial bug:
    # p is right-robot-only, q left-robot-only, r lower-right-only.
    allowed = {"p": (1,), "q": (0,), "r": (3,)}
    taskset = replace(taskset, tasks=tuple(replace(task, eligible_robots=allowed[task.source_parent_id])
                                          for task in taskset.tasks))
    workspace = search.FixedWorkspace(taskset, CONFIG)
    routes, bits = workspace._construct_initial(source, random.Random(7))
    assert workspace.validate(routes, bits)
    assert sum(map(len, routes)) == 3  # Five p atoms must become one owned job.
    assert not len(routes[2])
    for robot, route in enumerate(routes):
        for node in route:
            assert workspace.numeric.eligible[node, robot]
            assert all(robot in taskset.tasks[index].eligible_robots for index in workspace.job_atoms[node])
    assert workspace.evaluations == 0


def test_first_complete_feasible_start_returns_before_other_constructors_or_gnn(workspace, monkeypatch):
    complete = complete_deadlock(workspace)
    sources = []
    calls = fake_native(monkeypatch, 0)

    def construct(source, rng, *, deadline=None):
        sources.append(source)
        return complete.routes, complete.bits

    def forbidden(*args, **kwargs):
        raise AssertionError("fast initialization must not evaluate prefixes or run GNN/VNS")

    monkeypatch.setattr(workspace, "_construct_initial", construct)
    monkeypatch.setattr(workspace, "evaluate_partial", forbidden)
    monkeypatch.setattr(workspace, "initialize", forbidden)
    monkeypatch.setattr(search, "candidate_actions", forbidden)
    monkeypatch.setattr(search, "local_graph", forbidden)
    result = workspace.initialize_feasible(random.Random(7), max_evaluations=32)
    assert result is not None and result.feasible and result.native_code == 0
    assert sources == ["restricted_first"]
    assert workspace.validate(result.routes, result.bits)
    assert workspace.initialization["construction_attempts"] == 1
    assert len(calls) == 1
    workspace.schedule_result(result)
    assert len(calls) == 1


def test_spatial_prefers_one_qualified_owner_per_rail_without_fragmenting_long_parents(workspace):
    routes, bits = workspace._construct_initial("spatial", random.Random(7))
    assert workspace.validate(routes, bits)
    assert not len(routes[1]) and not len(routes[3])
    assert span(workspace, "p") in routes[0]
    assert sum(map(len, routes)) == 3
    assert workspace.evaluations == 0


def test_spatial_heavy_outer_and_light_shared_jobs_follow_one_y_sweep():
    parents = (ParentWeld("u_outer", (1., 11.), (5., 11.)),
               ParentWeld("u_inner", (1., 8.), (5., 8.)),
               ParentWeld("l_inner", (1., 4.), (2., 4.)),
               ParentWeld("l_outer", (1., 1.), (2., 1.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    routes, bits = workspace._construct_initial("spatial", random.Random(7))
    assert workspace.validate(routes, bits)
    assert list(routes[0]) == [span(workspace, "u_outer"), span(workspace, "u_inner")]
    assert list(routes[2]) == [span(workspace, "l_inner"), span(workspace, "l_outer")]


def test_six_complete_starts_follow_order_and_use_distinct_restart_rngs(workspace, monkeypatch):
    complete = complete_deadlock(workspace)
    calls = fake_native(monkeypatch, 2)
    traces = []

    def construct(source, rng, *, deadline=None):
        traces.append((source, rng.random()))
        return complete.routes, complete.bits

    monkeypatch.setattr(workspace, "_construct_initial", construct)
    monkeypatch.setattr(workspace, "_repair_deadlocked_initial_state", lambda state, deadline, **kwargs: None)
    # Preserve the existing root witness expected by failure reporting.
    workspace._initial_repair_witness = complete
    assert workspace.initialize_feasible(random.Random(7)) is None
    assert [source for source, _ in traces] == [
        "restricted_first", "load_travel", "spatial",
        "randomized_insertion", "randomized_insertion", "randomized_insertion"]
    assert traces[-1][1] != traces[-2][1]
    assert workspace.initialization["construction_attempts"] == 6
    assert len(workspace._initial_repair_roots) <= 2
    assert len(calls) == 1  # Identical complete routes reuse the native cache.


@pytest.mark.parametrize("budget, expected_success, expected_calls", [(1, False, 1), (7, True, 7)])
def test_fast_initialization_construction_and_repair_share_total_budget(
        workspace, monkeypatch, budget, expected_success, expected_calls):
    complete = complete_deadlock(workspace)
    constructions = []
    calls = fake_native(monkeypatch, lambda routes, bits: 0 if len(routes[1]) else 2)

    def construct(source, rng, *, deadline=None):
        routes, bits = list(complete.routes), [row.copy() for row in complete.bits]
        index = len(constructions)
        bits[0][:] = [index & 1, (index >> 1) & 1]
        bits[2][0] = (index >> 2) & 1
        constructions.append(source)
        return routes, bits

    def candidates(parent, limit):
        routes, bits = list(parent.routes), list(parent.bits)
        routes[0] = np.array([span(workspace, "p")], np.int64)
        bits[0] = np.array([1], np.int64)
        routes[1] = np.array([span(workspace, "q")], np.int64)
        bits[1] = np.array([0], np.int64)
        return [("MOVE", routes, bits)]

    monkeypatch.setattr(workspace, "_construct_initial", construct)
    monkeypatch.setattr(workspace, "_initial_repair_candidates", candidates)
    result = workspace.initialize_feasible(random.Random(7), max_evaluations=budget)
    assert bool(result is not None and result.feasible) is expected_success
    assert len(calls) == workspace.evaluations == expected_calls <= budget
    assert workspace.initialization["repair_evaluations"] == int(expected_success)
    assert len(constructions) <= 6


def test_fast_initialization_expired_deadline_does_not_construct_or_dispatch(workspace, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("deadline must be checked before a new complete construction")

    monkeypatch.setattr(workspace, "_construct_initial", forbidden)
    monkeypatch.setattr(search, "_priority_arrays", forbidden)
    assert workspace.initialize_feasible(random.Random(7), time.perf_counter()-1.) is None
    assert workspace.initialization["status"] == "TIME_LIMIT"
    assert workspace.initialization["native_evaluations"] == 0


def test_incomplete_constructor_output_cannot_reach_native_dispatch(workspace, monkeypatch):
    monkeypatch.setattr(workspace, "_construct_initial", lambda source, rng, **kwargs: one_job(workspace))
    calls = fake_native(monkeypatch, 0)
    assert workspace.initialize_feasible(random.Random(7)) is None
    assert workspace.initialization["status"] == "STRUCTURAL_INVALID"
    assert len(calls) == 0


def test_real_initial_tcp_conflict_enters_first_direction_repair():
    parents = (ParentWeld("p", (1., 10.), (4., 10.)),
               ParentWeld("q", (6., 10.), (9., 10.)))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    routes, bits = empty_routes(), empty_routes()
    routes[0], bits[0] = np.array([span(workspace, "p")], np.int64), np.array([1], np.int64)
    routes[1], bits[1] = np.array([span(workspace, "q")], np.int64), np.array([0], np.int64)
    initial = workspace.evaluate(routes, bits)
    assert initial.status is ScheduleStatus.INFEASIBLE and initial.native_code == 1
    before = workspace.evaluations
    result = workspace._repair_deadlocked_initial_state(initial, time.perf_counter()+30., max_evaluations=8)
    assert result is not None and result.feasible and result.native_code == 0
    assert workspace.validate(result.routes, result.bits)
    assert workspace.initialization["repair_operation"] == "FIRST_TCP"
    assert 0 < workspace.evaluations-before <= 8
    evaluated = workspace.evaluations
    workspace.schedule_result(result)
    assert workspace.evaluate(result.routes, result.bits) is result
    assert workspace.evaluations == evaluated


def test_real_fast_complete_initialization_uses_native_arrays_once(monkeypatch):
    taskset = generate_taskset((ParentWeld("p", (1., 10.), (3., 10.)),
                               ParentWeld("r", (12., 2.), (14., 2.))), CONFIG)
    warm = search.FixedWorkspace(taskset, CONFIG)
    warm.evaluate(*warm._construct_initial("restricted_first", random.Random(0)))
    workspace = search.FixedWorkspace(taskset, CONFIG)
    evaluate, calls = search._priority_arrays, []

    def native(*args, **kwargs):
        calls.append(1)
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(search, "_priority_arrays", native)
    result = workspace.initialize_feasible(random.Random(7), time.perf_counter()+5.)
    assert result is not None and result.feasible and result.native_code == 0
    assert workspace.validate(result.routes, result.bits)
    assert workspace.initialization["attempted_sources"] == ["restricted_first"]
    assert math.isfinite(result.value) and any(len(ops) for ops in result.operations)
    assert workspace.evaluations == len(calls) == 1
    assert workspace.evaluate(result.routes, result.bits) is result
    assert workspace.schedule_result(result).cmax == result.value
    assert workspace.evaluations == 1


def test_new_fast_results_exclude_legacy_beam_successes(monkeypatch):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    runner = importlib.import_module("run_gnn_vns_br")
    old = {"time_limit_s": "60", "evaluation_budget": "5000", "status": "FEASIBLE"}
    current = {"time_limit_s": "5", "evaluation_budget": "32", "status": "DEADLOCK"}
    assert runner._fast_initialization_rows([old, current]) == [current]


def test_init_rerun_all_appends_a_new_attempt_for_an_already_successful_case(monkeypatch):
    import importlib
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    runner = importlib.import_module("run_gnn_vns_br")
    previous = dict(split="train", layout_id="existing", seed="7", attempt="2",
                    status="FEASIBLE", time_limit_s="5", evaluation_budget="32")
    dispatched, saved = [], []
    monkeypatch.setattr(runner, "read_results", lambda **kwargs: [previous.copy()])
    monkeypatch.setattr(runner, "_initialization_selection", lambda split: [("existing", object(), 7)])
    monkeypatch.setattr(runner, "_initialization_warmup", lambda: None)
    monkeypatch.setattr(runner, "_update_initialization_summary", lambda rows: None)
    monkeypatch.setattr(runner, "append_result", lambda row, **kwargs: saved.append(row.copy()))

    def run(job):
        dispatched.append(job)
        return {**previous, "attempt": job[4]}

    monkeypatch.setattr(runner, "_run_initialization_case", run)
    args = SimpleNamespace(dataset="scale1000", init_split="train", init_time_limit=5.,
        init_evaluations=32, init_workers=1, init_limit=None, layouts=None,
        init_retry_failed=False, init_rerun_all=False)
    runner.initialization_experiment(args)
    assert not dispatched and not saved
    args.init_rerun_all = True
    runner.initialization_experiment(args)
    assert len(dispatched) == len(saved) == 1
    assert saved[0]["attempt"] == 3 and previous["attempt"] == "2"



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
    first_limit = min(8, max(1, budget // 2))
    second_limit = min(4, max(1, (budget-first_limit) // 2))
    assert visits[0] == first_limit and len(visits) <= 3 and all(limit == second_limit for limit in visits[1:])
    assert workspace.initialization["repair_evaluations"] == first_calls
    assert len(set(calls)) == len(calls)
    # A second identical root must use the same route cache; a third is refused.
    workspace._repair_deadlocked_initial_state(state, time.perf_counter() + 30., max_evaluations=budget)
    assert workspace.initialization["repair_roots"] == 2
    assert workspace.initialization["repair_evaluations"] == len(calls) <= 16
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







@pytest.mark.parametrize("failed_initialization", ["none", "deadlock", "bad_code", "nonfinite"])
def test_main_entry_stops_before_gnn_or_neighborhood_search_after_initialization_failure(
        monkeypatch, failed_initialization):
    taskset = generate_taskset((ParentWeld("p", (1., 10.), (3., 10.)),), CONFIG)

    def initialize(workspace, rng, deadline):
        workspace.initialization = {"status": "DEADLOCK", "failure_reason": "BEAM_EXHAUSTED"}
        if failed_initialization == "none":
            return None
        return search.State(empty_routes(), empty_routes(), math.inf if failed_initialization != "bad_code" else 10.,
                            np.zeros(4), np.zeros(4), np.zeros(4),
                            [np.empty((0, 9)) for _ in range(4)],
                            ScheduleStatus.FEASIBLE if failed_initialization in ("bad_code", "nonfinite") else ScheduleStatus.DEADLOCK,
                            native_code=0 if failed_initialization == "nonfinite" else 2)

    def forbidden(*args, **kwargs):
        raise AssertionError("GNN and M1-M6 must not recover failed initialization")

    class Model:
        eval = forbidden

    monkeypatch.setattr(search.FixedWorkspace, "initialize_feasible", initialize)
    monkeypatch.setattr(search, "candidate_actions", forbidden)
    monkeypatch.setattr(search, "local_graph", forbidden)
    with pytest.raises(RuntimeError, match="FEASIBLE initialization failed"):
        search.run_gnn_vns_br(taskset, Model(), seed=7, config=CONFIG)



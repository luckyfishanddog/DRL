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


def test_hg_tsd_uses_hilbert_locality_to_break_equal_move_costs():
    from mrta_search.traditional_vns import _HILBERT_GRID, _HILBERT_MAX, _hg_order, _hilbert_index

    end = _HILBERT_GRID - 1
    corners = [_hilbert_index(x, y) for x, y in ((0, 0), (0, end), (end, end), (end, 0))]
    assert corners == [0, _HILBERT_MAX // 3, 2 * _HILBERT_MAX // 3, _HILBERT_MAX]
    route = _hg_order(np.arange(3), np.full((3, 3, 2, 2), 10.),
                      np.array([[0., 0.], [20., 20.], [20., 20.]]),
                      np.array([0, _HILBERT_MAX, 1], np.int64), 0)
    assert route.tolist() == [0, 2, 1]


def test_hg_tsd_preserves_assignment_merges_and_optimal_compatible_directions():
    from itertools import product
    from mrta_search.traditional_vns import HilbertSequenceDecoder

    taskset = generate_taskset((ParentWeld("p", (1., 9.), (7., 9.)),
                                ParentWeld("q", (13., 9.), (15., 9.)),
                                ParentWeld("r", (2., 2.), (3., 2.)),
                                ParentWeld("s", (2., 10.), (4., 10.))), CONFIG)
    workspace = search.FixedWorkspace(taskset, CONFIG)
    owners = np.array([{"p": 0, "q": 1, "r": 2, "s": 0}[task.source_parent_id] for task in taskset.tasks])
    decoder = HilbertSequenceDecoder(workspace)
    routes, directions = decoder(np.asarray(workspace.atom_nodes), owners)
    assert workspace.validate(routes, directions) and sum(map(len, routes)) == 4
    assert all(owners[index] == robot for robot, jobs in enumerate(routes)
               for job in jobs for index in workspace.job_atoms[job])
    repeated = decoder(np.asarray(workspace.atom_nodes), owners)
    assert all(np.array_equal(a, b) for old, new in zip((routes, directions), repeated) for a, b in zip(old, new))

    def move_cost(bits):
        travel = workspace.numeric.travel
        return sum(decoder.home[r, row[0], ds[0]] +
                   sum(travel[a, b, e, f] for a, b, e, f in zip(row[:-1], row[1:], ds[:-1], ds[1:]))
                   for r, (row, ds) in enumerate(zip(routes, bits)) if len(row))

    compatible = []
    for sequence in product((0, 1), repeat=4):
        bits = np.split(np.asarray(sequence), np.cumsum(list(map(len, routes)))[:-1])
        if not workspace._initial_conflicts(routes, bits):
            compatible.append(move_cost(bits))
    assert compatible and workspace._initial_conflicts(routes, directions) == 0
    assert move_cost(directions) == pytest.approx(min(compatible))
    assert workspace.evaluations == 0


def test_hg_tsd_does_not_treat_parent_graph_edges_as_hard_precedence():
    from mrta_search.traditional_vns import HilbertSequenceDecoder

    taskset = generate_taskset((ParentWeld("p", (1., 9.), (11., 9.)),), CONFIG)
    workspace = search.FixedWorkspace(taskset, CONFIG)
    atoms = np.asarray(workspace.atom_nodes)
    owners = np.zeros(len(atoms), np.int64)
    owners[[0, -1]] = 1
    assert len(atoms) > 2 and workspace.parent_edges
    routes, directions = HilbertSequenceDecoder(workspace)(atoms, owners)
    assert workspace.validate(routes, directions)
    assert routes[1].tolist() == [atoms[-1], atoms[0]]
    assert workspace.evaluations == 0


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


def test_native_cache_distinguishes_physical_parameters(workspace, monkeypatch):
    calls=fake_native(monkeypatch)
    routes,bits=one_job(workspace,hi=2)
    first=workspace.evaluate_partial(routes,bits)
    assert workspace.evaluate_partial(routes,bits) is first
    workspace.numeric.parameters[0]*=1.1
    second=workspace.evaluate_partial(routes,bits)
    assert second is not first
    assert len(workspace.numeric.parameters)==7
    assert workspace.evaluations==len(calls)==2


def test_s3a_diagnostic_decodes_cached_trace_without_native_replay(workspace, monkeypatch):
    calls=fake_native(monkeypatch)
    state=workspace.evaluate_partial(*one_job(workspace,hi=2))
    state=replace(state,native_trace=np.array([0.,1.]))
    detail=workspace.diagnostic_record(state)
    assert detail['selected_strategy']=='S3a-only' and detail['completed_jobs']==1
    assert 's2_reason' not in detail and 'fallback_used' not in detail
    assert len(calls)==workspace.evaluations==1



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


def test_best_of_k_uses_native_feasible_cmax_and_evaluates_distinct_complete_starts(workspace, monkeypatch):
    complete = complete_deadlock(workspace)
    constructed, evaluated = [], []
    values = [30., 20., 5., 0., 12., 8.]

    def construct(source, rng, *, deadline=None):
        index = len(constructed)
        routes = [row.copy() for row in complete.routes]
        bits = [row.copy() for row in complete.bits]
        bits[0][:] = [index & 1, (index >> 1) & 1]
        bits[2][0] = (index >> 2) & 1
        constructed.append(source)
        return routes, bits

    def native(routes, travel, processing, points, parameters, bits, **options):
        index = int(bits[0][0] + 2 * bits[0][1] + 4 * bits[2][0])
        evaluated.append(index)
        options["native_code"][0] = 2 if index == 3 else 0
        operations = [np.empty((0, 9)) for _ in range(4)]
        return values[index], bits, operations, np.array([values[index], 0., 0., 0.])

    def forbidden(*args, **kwargs):
        raise AssertionError("a feasible complete candidate must bypass failure repair")

    monkeypatch.setattr(workspace, "_construct_initial", construct)
    monkeypatch.setattr(workspace, "_repair_deadlocked_initial_state", forbidden)
    monkeypatch.setattr(search, "_priority_arrays", native)
    best = workspace.initialize_feasible(random.Random(7), mode="best_of_k")
    assert best is not None and best.feasible and best.native_code == 0
    assert best.value == 5. and workspace.validate(best.routes, best.bits)
    assert evaluated == list(range(6)) and len(constructed) == 6
    assert workspace.initialization["first_feasible_cmax_s"] == 30.
    assert workspace.initialization["initial_native_cmax_s"] == 5.
    assert workspace.initialization["source"] == "spatial"
    assert workspace.initialization["feasible_candidates"] == 5
    assert workspace.initialization["distinct_candidates"] == 6
    before = len(evaluated)
    assert workspace.schedule_result(best).cmax == 5.
    assert len(evaluated) == before


@pytest.mark.parametrize("stop", ["evaluations", "deadline"])
def test_best_of_k_returns_existing_feasible_when_budget_ends(workspace, monkeypatch, stop):
    complete = complete_deadlock(workspace)
    tick, constructed = [0.], []

    def construct(source, rng, *, deadline=None):
        routes = [row.copy() for row in complete.routes]
        bits = [row.copy() for row in complete.bits]
        bits[0][0] = len(constructed) & 1
        constructed.append(source)
        return routes, bits

    calls = fake_native(monkeypatch)
    evaluate = workspace.evaluate

    def dispatch(routes, bits):
        state = evaluate(routes, bits)
        if stop == "deadline":
            tick[0] = 2.
        return state

    monkeypatch.setattr(workspace, "_construct_initial", construct)
    monkeypatch.setattr(workspace, "evaluate", dispatch)
    monkeypatch.setattr(search.time, "perf_counter", lambda: tick[0])
    best = workspace.initialize_feasible(random.Random(7), 1., max_evaluations=1 if stop == "evaluations" else 32,
                                         mode="best_of_k")
    assert best is not None and best.feasible and best.native_code == 0
    assert best.value == 10.
    assert len(calls) == len(constructed) == 1


def test_best_of_k_reuses_identical_complete_routes_without_spending_native_budget(workspace, monkeypatch):
    complete = complete_deadlock(workspace)
    constructed = []

    def construct(source, rng, *, deadline=None):
        constructed.append(source)
        return complete.routes, complete.bits

    monkeypatch.setattr(workspace, "_construct_initial", construct)
    calls = fake_native(monkeypatch)
    best = workspace.initialize_feasible(random.Random(7), mode="best_of_k")
    assert best is not None and best.feasible
    assert len(constructed) == 6 and len(calls) == 1
    assert workspace.initialization["distinct_candidates"] == 1


def test_two_source_neighborhood_uses_actual_completion_and_shared_move_caps():
    parents = tuple(ParentWeld(f"p{i}", (1. + i, 6.), (1.4 + i, 6.)) for i in range(12))
    workspace = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    routes, bits = empty_routes(), empty_routes()
    for robot in range(4):
        routes[robot] = np.array([span(workspace, f"p{i}") for i in range(3 * robot, 3 * robot + 3)], np.int64)
        bits[robot] = np.zeros(3, np.int64)
    costs, loads = workspace.costs(routes, bits)
    state = search.State(routes, bits, 50., np.array([10., 50., 40., 20.]), costs, loads,
                         [np.empty((0, 9)) for _ in range(4)], ScheduleStatus.FEASIBLE, native_code=0)
    assert workspace.validate(routes, bits)
    settings = search.BRConfig(alpha=12, anchors=16, candidates=8, top_k=5, source_robots=2)
    actions = search.candidate_actions(workspace, state, settings, random.Random(7))
    assert actions
    for move in range(1, 7):
        group = [action for action in actions if action.move == move]
        assert 0 < len(group) <= settings.candidates
        assert {action.ru for action in group} == {1, 2}
        # With both sources fully eligible, the shared budget must alternate.
        assert abs(sum(action.ru == 1 for action in group) - sum(action.ru == 2 for action in group)) <= 1
        assert all(workspace.validate(action.routes, action.bits) for action in group)
    assert {action.rv for action in actions} == {0, 1, 2, 3}
    assert workspace.evaluations == 0


def test_search_trajectory_filters_native_failures_and_keeps_best_after_worse_perturbation(monkeypatch):
    from types import SimpleNamespace
    import torch

    def state(index, value, *, status=ScheduleStatus.FEASIBLE, code=0):
        routes, bits = empty_routes(), empty_routes()
        routes[0], bits[0] = np.array([index], np.int64), np.array([0], np.int64)
        return search.State(routes, bits, value, np.array([value, 0., 0., 0.]), np.zeros(4), np.zeros(4),
                            [np.empty((0, 9)) for _ in range(4)], status, native_code=code)

    initial, improved, worse = state(0, 10.), state(1, 8.), state(2, 12.)
    deadlock = state(3, 0., status=ScheduleStatus.DEADLOCK, code=2)
    invalid_native = state(4, 7., code=2)
    by_node = {int(candidate.routes[0][0]): candidate for candidate in
               (initial, improved, worse, deadlock, invalid_native)}

    class Workspace:
        def __init__(self, *args, **kwargs):
            self.evaluations = 0
            self.initialization = {"source": "test"}

        def initialize_feasible(self, *args, **kwargs):
            return initial

        def evaluate(self, routes, bits):
            self.evaluations += 1
            return by_node[int(routes[0][0])]

        def validate(self, routes, bits):
            return True

    def actions(workspace, current, settings, rng):
        successors = {0: (improved, deadlock), 1: (worse, invalid_native), 2: ()}
        return [SimpleNamespace(move=1, routes=candidate.routes, bits=candidate.bits)
                for candidate in successors[int(current.routes[0][0])]]

    class Model:
        def eval(self):
            return self

        def __call__(self, graph):
            return torch.zeros(graph)

    events = []
    monkeypatch.setattr(search, "FixedWorkspace", Workspace)
    monkeypatch.setattr(search, "candidate_actions", actions)
    monkeypatch.setattr(search, "local_graph", lambda workspace, current, actions: len(actions))
    monkeypatch.setattr(search, "ranked_action_indices", lambda scores, indices, *args, **kwargs: indices)
    _, result, stats = search.run_gnn_vns_br(object(), Model(), seed=7, config=CONFIG,
        settings=search.BRConfig(max_rounds=3, perturbations=1),
        state_callback=lambda workspace, current, event: events.append((current, event)))
    assert result is improved and result.value == 8.
    assert stats["accepted"] == 1 and stats["perturbations"] == 1
    assert [(current.value, event) for current, event in events if event != "stagnation"] == [
        (10., "initial"), (8., "improvement"), (12., "perturbation")]
    assert any(event == "stagnation" for _, event in events)
    assert all(current.feasible and current.native_code == 0 and math.isfinite(current.value)
               for current, _ in events)




def test_incremental_training_starts_from_supplied_weights_with_layout_holdout():
    import torch

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        nodes = torch.zeros((5, 12))
        nodes[0, 0], nodes[1:, 1] = 1., 1.
        edges = [(index, index) for index in range(5)] + [(0, index) for index in range(1, 5)]
        groups = torch.tensor([[0, 1, 1, 2], [0, 2, 1, 2], [0, 3, 2, 3]], dtype=torch.long)
        graph = search.LocalGraph(nodes, torch.tensor(edges, dtype=torch.long).T,
            torch.tensor([0] * 5 + [1] * 4), torch.zeros((9, 4)), groups, torch.zeros((3, 16)),
            torch.stack((groups.flatten(), torch.arange(12))), ("a",), ("p",), (0,),
            torch.ones(4, dtype=torch.bool), search.FeatureConfig())
        model = search.make_ranker(with_feasibility=True)
        original = {key: value.clone() for key, value in model.state_dict().items()}
        pairs, labels = torch.tensor([[0, 2]]), torch.tensor([1., 0., 1.])
        with torch.no_grad():
            before = float(search.joint_supervision_loss(model, graph, pairs, labels, .5)[0])
        examples = [(name, graph, pairs, labels) for name in ("layout_0", "layout_1")]
        trained, record = search.train_feasibility_ranker(examples,
            layout_ids=["layout_0", "layout_1"], epochs=1, learning_rate=1.e-4,
            initial_model=model, progress=None)
        assert trained is model and record["incremental"]
        assert record["initial_held_metrics"]["held_train_loss"] == pytest.approx(before)
        assert record["train_layouts"] == ["layout_1"] and record["held_train_layouts"] == ["layout_0"]
        assert any(not torch.equal(original[key], value) for key, value in model.state_dict().items())
        assert model.gat_layers == 2 and record["selected_epoch"] == 1
    finally:
        torch.set_num_threads(previous_threads)


def test_expanded_search_evaluates_score_top_five_per_neighborhood_without_sampling(monkeypatch):
    from types import SimpleNamespace
    import torch

    calls = []

    def state(index, value):
        routes, bits = empty_routes(), empty_routes()
        routes[0], bits[0] = np.array([index], np.int64), np.array([0], np.int64)
        return search.State(routes, bits, value, np.array([value, 0., 0., 0.]), np.zeros(4), np.zeros(4),
                            [np.empty((0, 9)) for _ in range(4)], ScheduleStatus.FEASIBLE, native_code=0)

    initial = state(0, 10.)
    candidates = [(move, rank, state(10 * move + rank, 12.))
                  for move in range(1, 7) for rank in range(8)]

    class Workspace:
        def __init__(self, *args, **kwargs):
            self.evaluations = 0
            self.initialization = {}

        def initialize_feasible(self, *args, **kwargs):
            return initial

        def validate(self, routes, bits):
            return True

        def evaluate(self, routes, bits):
            index = int(routes[0][0])
            calls.append(index)
            self.evaluations += 1
            return state(index, 12.)

    class Model(search.BottleneckGAT):
        def __init__(self):
            super().__init__()
            self.trained = True

        def forward(self, graph):
            return graph

    actions = [SimpleNamespace(move=move, routes=current.routes, bits=current.bits)
               for move, _, current in candidates]
    # Almost equal scores deliberately produce high uncertainty. The expanded
    # configuration must still dispatch the actual score Top-5 for every M.
    scores = torch.tensor([rank * 1.e-9 for _, rank, _ in candidates])
    monkeypatch.setattr(search, "FixedWorkspace", Workspace)
    monkeypatch.setattr(search, "candidate_actions", lambda *args: actions)
    monkeypatch.setattr(search, "local_graph", lambda *args: scores)
    _, best, stats = search.run_gnn_vns_br(object(), Model(), seed=7, config=CONFIG,
        settings=search.BRConfig(alpha=12, anchors=16, candidates=60, top_k=5,
            source_robots=2, perturbations=0, max_rounds=1, uncertainty_sampling=False))
    assert calls == [10 * move + rank for move in range(1, 7) for rank in (7, 6, 5, 4, 3)]
    assert stats["native_evaluations"] == 30 and stats["evaluated_by_move"] == [5] * 6
    assert best is initial and stats["action_uncertainty"] > .99


def test_shared_start_keeps_one_native_restore_and_never_runs_independent_initialization(workspace, monkeypatch):
    from types import SimpleNamespace
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    initial = complete_deadlock(workspace)
    calls = fake_native(monkeypatch, 0)
    # The regular serialization includes whole-job merging and explicit directions.
    from run_fixed_taskset_experiment import solution_record
    payload = solution_record(workspace.solution(initial), initial.bits, CONFIG)
    monkeypatch.setattr(search, "FixedWorkspace", lambda *args, **kwargs: workspace)
    def forbidden(*args, **kwargs):
        raise AssertionError("C must restore A's initial state rather than construct another one")
    monkeypatch.setattr(workspace, "initialize_feasible", forbidden)
    monkeypatch.setattr(search, "candidate_actions", lambda *args: [])
    events = []
    result_ws, state, detail = search.run_gnn_vns_br(workspace.taskset, SimpleNamespace(eval=lambda: None),
        seed=20261129, config=CONFIG, settings=search.BRConfig(max_rounds=1), initial_solution=payload,
        reconstruction_seed=20261129, reconstruction_time_limit=175.,
        state_callback=lambda ws, current, event: events.append(event))
    assert result_ws is workspace and state.feasible and events == ["initial", "stagnation"]
    assert len(calls) == detail["initialization_native_evaluations"] == 1
    assert detail["reconstruction_native_evaluations"] == 0
    assert solution_record(workspace.solution(state), state.bits, CONFIG) == payload
    workspace.schedule_result(state)
    assert len(calls) == 1  # Packaging the final arrays never schedules a second time.


def test_reconstruction_rng_is_independent_of_init_and_has_its_own_175_second_budget(monkeypatch):
    from types import SimpleNamespace
    clock = [0.]
    traces = []
    current = SimpleNamespace(status=ScheduleStatus.FEASIBLE,native_code=0,value=10.,routes=[],bits=[])
    class Workspace:
        def __init__(self, *args, **kwargs):
            self.evaluations=1;self.initialization={}
        def initialize_feasible(self, rng, deadline, **kwargs):
            assert deadline == 5.
            for _ in range(17):rng.random()
            clock[0] += 4.
            return current
        def restore(self, payload):
            clock[0] += 4.
            return current
        def validate(self, *args):return True
    def actions(workspace, state, settings, rng):
        traces.append(rng.random());clock[0] += 174.
        return []
    monkeypatch.setattr(search, "FixedWorkspace", Workspace)
    monkeypatch.setattr(search.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(search, "candidate_actions", actions)
    model=SimpleNamespace(eval=lambda: None)
    for payload in (None,{"routes":"the saved HGA initial state"}):
        clock[0]=0.
        _, _, detail=search.run_gnn_vns_br(object(),model,seed=20261129,config=CONFIG,
            settings=search.BRConfig(time_limit=175.),initial_solution=payload,
            reconstruction_seed=20261129,reconstruction_time_limit=175.)
        assert detail["initialization_runtime_s"] == 4.
        assert detail["reconstruction_runtime_s"] == 174.
        assert detail["termination_reason"] == "LOCAL_OPTIMUM"  # 178 < 4 + 175, despite 178 > 175.
    assert traces == [random.Random(20261129).random()] * 2
    clock[0]=0.;traces.clear()
    search.run_gnn_vns_br(object(),model,seed=20261129,config=CONFIG,
        settings=search.BRConfig(time_limit=175.))
    legacy_rng=random.Random(20261129)
    for _ in range(17):legacy_rng.random()
    assert traces == [legacy_rng.random()]  # Existing callers retain their RNG stream.



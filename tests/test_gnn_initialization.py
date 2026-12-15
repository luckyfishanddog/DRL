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


def test_local_move_pool_preserves_fixed_jobs_and_evaluates_raw_directions(monkeypatch):
    from mrta_search import cmaxrank_fixed_route as fixed
    from mrta_search.local_move_gnn import Start, candidates, evaluate_move, label_selection, surrogate_order

    parents = (ParentWeld('a', (1., 9.), (7., 9.)), ParentWeld('b', (9., 9.), (12., 9.)),
               ParentWeld('c', (1., 1.), (2., 1.)), ParentWeld('d', (2., 2.), (3., 2.)),
               ParentWeld('e', (15., 1.), (16., 1.)))
    w = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    owners = np.array([dict(a=0, b=1, c=2, d=2, e=3)[task.source_parent_id] for task in w.taskset.tasks])
    routes = fixed.canonical_jobs(w, fixed.numeric_owners(w, owners))
    assert len(routes[0]) == 1 < sum(task.source_parent_id == 'a' for task in w.taskset.tasks)
    bits = [np.zeros(len(route), np.int64) for route in routes]
    start = Start.evaluated(w.evaluate(routes, bits))
    assert start.feasible

    def forbidden(*args, **kwargs):
        pytest.fail('local candidate genes must not enter the historical repair')

    monkeypatch.setattr(fixed, '_repair_oriented_first', forbidden)
    before = w.evaluations
    pool = candidates(w, start, seed=7)
    assert len({move.identity() for move in pool}) == len(pool) and w.evaluations == before
    for move in pool:
        new_routes, new_bits = move.genes(start)
        w.validate(new_routes, new_bits)
        assert np.array_equal(fixed.ownership_of(w, new_routes), fixed.numeric_owners(w, owners))
    selected = label_selection(pool, 7)
    assert selected[:4] == surrogate_order(pool)[:4]
    assert len(set(selected)) == len(selected) <= 8

    unsafe = next(move for move in pool if move.robot == 0 and move.bits.tolist() == [1])
    after, label = evaluate_move(w, start, unsafe)
    assert after.status is ScheduleStatus.INFEASIBLE and label is None
    assert after.bits[0].tolist() == [1] and w.evaluations == before + 1
    assert evaluate_move(w, start, unsafe)[0] is after and w.evaluations == before + 1
    feasible = next(move for move in pool if move.robot == 3)
    after, label = evaluate_move(w, start, feasible)
    assert after.feasible and label == pytest.approx(start.cmax - after.value)


def test_local_move_uses_saved_native_robot_times_without_restoring_tcp(monkeypatch):
    import torch
    from pathlib import Path
    from mrta_search.local_move_gnn import ROBOT_COLS, LocalMoveGNN, Start, candidates, move_batch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_k5_cmaxrank_hybrid_fixed_route_vns import route_record

    parents = (ParentWeld('a', (1., 9.), (4., 9.)), ParentWeld('b', (13., 9.), (15., 9.)),
               ParentWeld('c', (1., 1.), (2., 1.)), ParentWeld('d', (15., 1.), (17., 1.)))
    w = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    routes = [np.array([n], np.int64) for n in w.atom_nodes]
    bits = [np.zeros(1, np.int64) for _ in range(4)]
    state = w.evaluate(routes, bits)
    start = Start.evaluated(state)
    restored = Start.archived(route_record(w, state), CONFIG)
    assert restored.timeline == pytest.approx(start.timeline)
    before = w.evaluations
    pool = candidates(w, restored, seed=5)
    batch = move_batch(w, restored, pool)
    assert batch.robots[:, ROBOT_COLS:ROBOT_COLS + 6] == pytest.approx(start.timeline / w.normalization.time_ref)
    assert batch.critical == state.bottleneck
    assert np.any(batch.positions[:, 2] != batch.positions[:, 3])
    with torch.inference_mode():
        feasible, gain = LocalMoveGNN().eval()(batch)
    assert feasible.shape == gain.shape == (len(pool),)
    assert feasible.isfinite().all() and gain.isfinite().all()
    assert w.evaluations == before


def test_directed_weld_graph_preserves_endpoint_geometry_and_risk_edges():
    from mrta_search.tcp_cmax_route_gnn import DirectedWeldGraph, WELD_EDGE_FEATURES, WELD_FEATURES

    parents = (ParentWeld('a', (1., 8.), (7.2, 8.)), ParentWeld('b', (6., 6.), (6., 9.)),
               ParentWeld('c', (6., 5.5), (8., 5.5)), ParentWeld('d', (18., 3.), (18., 9.)))
    w = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    owners = np.array([{'a': 0, 'b': 1, 'c': 2, 'd': 3 if 3 in task.eligible_robots else 1}[task.source_parent_id]
                       for task in w.taskset.tasks])
    graph = DirectedWeldGraph(w, owners)
    a, b, c = (graph.parent_ids.index(parent) for parent in 'abc')
    edge_feature = WELD_EDGE_FEATURES.index
    weld_feature = WELD_FEATURES.index
    assert graph.stops[a] - graph.starts[a] > 1
    assert graph.weld_static[a, weld_feature('long_x_parent')]
    assert graph.weld_static[b, weld_feature('connects_upper')]
    assert graph.weld_static[c, weld_feature('eligible_both_rails')]
    assert graph.weld_static[graph.parent_ids.index('d'), weld_feature('parent_y_split')]
    assert any(i == b and j == c for i, j in graph.edges.T.tolist())
    assert graph.link_features[b, c, :, :, edge_feature('opposing_rail_proximity')].all()
    assert graph.link_features[a, b, :, :, edge_feature('same_rail_order_risk')].all()
    for d in (0, 1):
        for e in (0, 1):
            edge = graph.link_features[a, b, d, e]
            delta = graph.points[b, e] - graph.points[a, 1 - d]
            assert edge[edge_feature('travel')] * graph.time_ref == pytest.approx(np.linalg.norm(delta) / CONFIG.empty_speed)
            assert edge[[edge_feature('dx'), edge_feature('dy')]] * graph.span == pytest.approx(delta)
            assert edge[edge_feature('sine')] == pytest.approx((-1) ** (d + e))
            assert edge[edge_feature('perpendicular')] == 1.
    with pytest.raises(ValueError, match='eligible owner'):
        DirectedWeldGraph(w, np.where(owners == 0, 3, owners))


def test_edge_conditioning_changes_messages_with_fixed_attention():
    import torch
    from mrta_search.tcp_cmax_route_gnn import EdgeConditionedAttention

    layer = EdgeConditionedAttention(hidden=8, heads=2)
    fixed_nodes = torch.zeros((2, 8))
    edges = torch.tensor([[0, 1], [1, 0]])  # One incoming edge per node, so attention is 1.
    condition = torch.zeros((2, 10))
    baseline = layer(fixed_nodes, edges, condition)
    condition[0, 0] = 1.
    changed = layer(fixed_nodes, edges, condition)
    assert torch.equal(changed[0], baseline[0])
    assert changed[1, 0] > baseline[1, 0]


def test_directed_beam_keeps_fixed_jobs_and_native_call_budget(monkeypatch):
    import torch
    from mrta_search.tcp_cmax_route_gnn import (EMPTY_PLAN, DirectedRouteGAT, DirectedWeldGraph,
                                               beam_candidates, insert)

    parents = (ParentWeld('a', (1., 10.), (7., 10.)), ParentWeld('b', (2., 11.), (3., 11.)),
               ParentWeld('c', (13., 10.), (15., 10.)), ParentWeld('d', (1., 2.), (3., 2.)),
               ParentWeld('e', (15., 2.), (17., 2.)))
    w = search.FixedWorkspace(generate_taskset(parents, CONFIG), CONFIG)
    owners = np.array([dict(a=0, b=0, c=1, d=2, e=3)[task.source_parent_id] for task in w.taskset.tasks])
    graph = DirectedWeldGraph(w, owners)
    assert len(graph.jobs) == len(parents) < len(w.taskset.tasks)
    prefix = graph.prefix(EMPTY_PLAN)
    assert len(prefix.actions) == 2 * len(graph.jobs)
    assert all(graph.owners[job] == owner and graph.eligible[job, owner] for job, owner, _, _ in prefix.actions)
    start = prefix.actions[0]
    following = graph.prefix(insert(EMPTY_PLAN, start)).actions
    assert start[0] not in following[:, 0]
    assert set(following[following[:, 1] == start[1], 2]) == {0, 1}
    assert w.evaluations == 0

    def no_prefix_evaluation(*_):
        pytest.fail('budget is reserved for full native TCP evaluations')

    monkeypatch.setattr(w, 'evaluate_partial', no_prefix_evaluation)
    torch.manual_seed(17)
    model = DirectedRouteGAT().eval()
    candidates = beam_candidates(graph, model, width=6, remaining_budget=2)
    assert 1 <= len(candidates) == w.evaluations <= 2
    for candidate in candidates:
        state = candidate.state
        assert w.validate(state.routes, state.bits)
        assert state.feasible and state.native_code == 0
        assert state.value == pytest.approx(state.completion.max())
        routed_atoms = sorted(i for robot, route in enumerate(state.routes) for job in route
                              for i in w.job_atoms[job] if owners[i] == robot)
        assert routed_atoms == list(range(len(w.atom_nodes)))
    again = beam_candidates(graph, model, width=6, remaining_budget=2)
    assert [c.terminal for c in again] == [c.terminal for c in candidates]
    assert w.evaluations == len(candidates)
    assert not beam_candidates(graph, model, remaining_budget=0)


def test_tcp_cmax_shaping_uses_zero_terminal_potential_and_feasibility():
    from mrta_search.tcp_cmax_route_gnn import native_rank, shaped_rewards, terminal_rewards

    zeros = np.zeros(4)
    state = search.State([[]] * 4, [[]] * 4, 1200., zeros, zeros, zeros, [], ScheduleStatus.FEASIBLE)
    assert terminal_rewards(state, 1000.) == (1., -1.2)
    deadlock = replace(state, value=math.inf, evaluation_status=ScheduleStatus.DEADLOCK)
    assert terminal_rewards(deadlock, 1000.) == (0., 0.)
    potential = [-1.4, -1.3, -1.25]
    shaped = shaped_rewards(potential, terminal_rewards(state, 1000.)[1])
    assert shaped == pytest.approx([.1, .05, .05])
    assert shaped.sum() + potential[0] == pytest.approx(-1.2)
    assert shaped_rewards(potential, 0.).sum() + potential[0] == pytest.approx(0.)
    invalid = replace(state, native_code=0, evaluation_status=ScheduleStatus.NUMERIC_FAILURE)
    assert native_rank(invalid)[0] == 0


def test_tcp_cmax_vns_gate_requires_complete_paired_gain_and_budget(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from run_k5_tcp_cmax_graph_route import vns_gate

    old = {str(i): dict(initial_feasible=1, initial_cmax_s=5000.) for i in range(500)}
    new = {key: dict(row, initialization_s=1., total_tcp_evaluations=96) for key, row in old.items()}
    for i in range(25):
        new[str(i)]['initial_cmax_s'] = 4999.
    assert vns_gate(new, old)[0]
    new['0']['total_tcp_evaluations'] = 97
    assert not vns_gate(new, old)[1]['tcp_budget']
    new['0']['total_tcp_evaluations'] = 96
    new['0']['initial_cmax_s'] = 5000.
    assert not vns_gate(new, old)[1]['net_wins_at_least_25']
    new['0'].update(initial_feasible=0, initial_cmax_s=None)
    assert not vns_gate(new, old)[1]['feasible_at_least_hybrid']
    del new['0']
    assert not vns_gate(new, old)[1]['full_validation']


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


def test_vns_k5_screening_selects_best_of_five_with_stable_tie_without_tcp(monkeypatch):
    from mrta_search import traditional_vns as v
    routes = [np.array([0, 1, 2]), *[np.empty(0, np.int64) for _ in range(3)]]
    bits = [np.zeros(len(r), np.int64) for r in routes]
    proposed, costs = [], (30., 20., 4., 4., 10.)
    def novel(base, directions, operator, *args):
        assert base is routes and directions is bits and operator == 3
        index = len(proposed)
        changed = [np.array([(index >> k) & 1 for k in range(3)]), *bits[1:]]
        proposed.append(changed)
        return True, base, changed
    def proxy(route, directions, *args):
        return costs[sum(int(b) << k for k, b in enumerate(directions))] if len(route) else 0.
    def forbidden(*args, **kwargs):
        raise AssertionError('proxy screening must not dispatch TCP')
    monkeypatch.setattr(v, '_novel_move', novel)
    monkeypatch.setattr(v, '_oriented_route_cost', proxy)
    monkeypatch.setattr(v, '_dispatch', forbidden)
    found, selected, chosen, count = v._screened_move.py_func(
        routes, bits, 3, None, None, None, None, None, None, 1, 5, None, None)
    assert found and count == 5 and selected is routes and chosen is proposed[2]


@pytest.mark.parametrize('k,rounds,budget,expected_calls', [(1, 2, 24, 48), (5, 5000, 1000, 1000)])
def test_vns_k5_preserves_native_acceptance_and_neighborhood_reset_with_global_budget(
        monkeypatch, k, rounds, budget, expected_calls):
    from mrta_search import traditional_vns as v
    routes = [np.array([0]), *[np.empty(0, np.int64) for _ in range(3)]]
    bits = [np.zeros(len(r), np.int64) for r in routes]
    operations = [np.empty((0, 9)) for _ in range(4)]
    initial = (routes, bits, 10., 0, operations, np.zeros(4))
    operators, dispatches = [], []
    def proposals(base, directions, operator, *args):
        operators.append(operator)
        return True, base, directions, args[-3]
    def dispatch(rows, directions, *args):
        # The third TCP result improves the local solution and must reset M1.
        value = 5. if len(dispatches) == 2 else 20.
        dispatches.append(value)
        return rows, directions, value, 0, operations, np.full(4, value)
    monkeypatch.setattr(v, '_screened_move', proposals)
    monkeypatch.setattr(v, '_dispatch', dispatch)
    monkeypatch.setattr(v, '_remember_candidate', lambda *args: True)
    result = v._search.py_func(initial, v.VNS6, 7, rounds, budget, (), None, None, None, None,
                              None, None, np.zeros((1, 2), np.int64), None, k)
    best, calls, trace, outcomes, screened, discarded, iterations = result
    assert len(dispatches) == calls == expected_calls
    assert iterations == rounds and screened == k*calls and discarded == 0
    assert outcomes.tolist() == [calls, 0, 0, 0] and best[2] == 5.
    assert not len(trace)
    if k == 5:
        assert operators[:4] == [1, 1, 2, 1]  # shake M1, local M1/M2, reset M1
        assert set(operators) == set(v.VNS6)
    else:
        assert operators[:4] == [1, 1, 1, 1]


def test_vns_k5_discards_incomplete_batches_without_extra_tcp(monkeypatch):
    from mrta_search import traditional_vns as v
    routes = [np.array([0]), *[np.empty(0, np.int64) for _ in range(3)]]
    bits = [np.zeros(len(r), np.int64) for r in routes]
    operations = [np.empty((0, 9)) for _ in range(4)]
    initial = (routes, bits, 10., 0, operations, np.zeros(4))
    batches, calls = [], []
    def proposals(base, directions, operator, *args):
        count = 2 if not batches else args[-3]
        batches.append(count)
        return True, base, directions, count
    def dispatch(rows, directions, *args):
        assert batches[-1] == 5
        calls.append(1)
        return rows, directions, 20., 0, operations, np.full(4, 20.)
    monkeypatch.setattr(v, '_screened_move', proposals)
    monkeypatch.setattr(v, '_dispatch', dispatch)
    monkeypatch.setattr(v, '_remember_candidate', lambda *args: True)
    result = v._search.py_func(initial, v.VNS6, 7, 20, 4, (), None, None, None, None,
                              None, None, np.zeros((1, 2), np.int64), None, 5)
    assert len(calls) == result[1] == 3
    assert result[4:] == (20, 5, 20)  # candidates, discarded, completed iterations


@pytest.mark.parametrize('first_batch, expected_calls', [(2, [0, 1, 2, 3]), (5, [1, 2, 3, 4])])
def test_vns_k5_checkpoint_within_or_after_batch(monkeypatch, first_batch, expected_calls):
    """A partial group must not borrow a TCP result from a later proposal."""
    from mrta_search import traditional_vns as v
    routes = [np.array([0]), *[np.empty(0, np.int64) for _ in range(3)]]
    bits = [np.zeros(len(r), np.int64) for r in routes]
    operations = [np.empty((0, 9)) for _ in range(4)]
    initial = (routes, bits, 10., 0, operations, np.zeros(4))
    proposals, dispatches = [], []
    outcomes = iter([True, True, False] if first_batch == 2 else [])

    def propose(base, directions, *args):
        if not next(outcomes, True):
            return False, base, directions
        proposals.append(base)
        return True, base, directions

    def dispatch(base, directions, *args):
        dispatches.append(len(proposals))
        return base, directions, 10. - len(dispatches), 0, operations, np.zeros(4)

    monkeypatch.setattr(v, '_screened_move', v._screened_move.py_func)
    monkeypatch.setattr(v, '_novel_move', propose)
    monkeypatch.setattr(v, '_oriented_route_cost', lambda *args: 1.)
    monkeypatch.setattr(v, '_remember_candidate', lambda *args: True)
    monkeypatch.setattr(v, '_dispatch', dispatch)
    monkeypatch.setattr(v, '_wall_clock', lambda: float(len(proposals)))
    samples = np.full((4, 2), np.nan)
    result = v._search.py_func(initial, v.VNS6, 7, 20, 4, (5, 10, 15, 20), None, None, None, None,
                              None, None, np.zeros((1, 2), np.int64), None, 5, samples)
    assert samples[:, 0].tolist() == [5, 10, 15, 20]
    assert samples[:, 1].tolist() == expected_calls
    assert result[2].tolist() == [10. - count for count in expected_calls]
    assert dispatches == list(range(7 if first_batch == 2 else 5, 21, 5))


def test_vns_k5_native_job_restores_saved_routes_and_never_calls_hga_or_initializers(monkeypatch):
    import csv
    import io
    import json
    import sys
    from pathlib import Path
    from mrta_search import traditional_vns as v
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_k5_cmaxrank_hybrid_fixed_route_vns as study
    parents = tuple(ParentWeld(f'{r}_{j}', (x+j*.8, y), (x+j*.8+.4, y))
        for r, (x, y) in enumerate(((1.,9.),(12.,9.),(1.,2.),(12.,2.))) for j in range(3))
    taskset = generate_taskset(parents, CONFIG)
    workspace = search.FixedWorkspace(taskset, CONFIG)
    routes = [np.array([workspace.atom_nodes[i] for i, t in enumerate(taskset.tasks)
                        if int(t.source_parent_id.split('_')[0]) == r], np.int64) for r in range(4)]
    bits = [np.zeros(len(r), np.int64) for r in routes]
    initial = workspace.evaluate(routes, bits)
    assert initial.feasible and workspace.validate(routes, bits)
    item = dict(name='vns_k5_native_unit', geometry_seed=731, atoms=len(taskset.tasks), taskset=taskset)
    saved = dict(study.previous.saved_genes(workspace, initial), status='FEASIBLE', initial_feasible='1',
        initial_cmax_s=str(initial.value), initialization_s='0.01', total_tcp_evaluations='96')
    def forbidden(*args, **kwargs):
        raise AssertionError('VNS-K5 must not run HGA, regenerate initialization or write official results')
    for name in ('evaluate_assignment_candidates', 'construct_fixed_routes', 'optimize_fixed_ownership'):
        monkeypatch.setattr(study, name, forbidden)
    monkeypatch.setattr(study.hga, 'run_adapted_hga', forbidden)
    monkeypatch.setattr(study.pipeline.experiment, 'append_row', forbidden)
    run, results = study.previous.run_vns, []
    def checked(ws, state, operators, seed, **options):
        assert operators == v.VNS6 and state.value == initial.value
        assert options == dict(rounds=5000, budget=None, checkpoints=(), tcp_batch_size=5)
        assert all(np.array_equal(a,b) for aa,bb in ((state.routes,routes),(state.bits,bits))
                   for a,b in zip(aa,bb))
        result = run(ws, state, operators, seed, **options)
        assert ws.validate(result.state.routes, result.state.bits)
        results.append(result)
        return result
    monkeypatch.setattr(study.previous, 'run_vns', checked)
    row = study.vns_k5_job((item, saved))
    assert not row['error'], row['error']
    result = results[0]
    assert result.iterations == result.screened_candidates == 5000
    assert 0 < result.evaluations <= 1000 and result.discarded_candidates == 5000-5*result.evaluations
    assert sum(result.tcp_outcomes) == result.evaluations
    assert row['restore_tcp_evaluations'] == 1 and row['initial_tcp_evaluations'] == 96
    assert row['total_tcp_evaluations'] == 97+result.evaluations
    assert row['final_feasible'] and row['final_cmax_s'] <= initial.value
    assert row['method'] == study.VNS_K5_METHOD and 'per_round_budget' not in row
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=study.VNS_K5_FIELDS)
    writer.writeheader(); writer.writerow(row); stream.seek(0)
    encoded = list(csv.DictReader(stream))
    monkeypatch.setattr(study.pipeline.experiment, 'read_rows', lambda *args, **kwargs: encoded)
    assert list(study.read_completed(study.VNS_K5_RESULTS, [item])) == [item['name']]
    lines = []
    study.vns_k5_summary(lines, {}, {}, {}, {})
    assert any('1000次搜索TCP' in line for line in lines)
    # Recording prefixes must preserve the trajectory and match separately
    # truncated searches even if a checkpoint cuts a local descent short.
    steps = (5, 10, 25, 100, 1000, 5000)
    traced = run(workspace, initial, v.VNS6, study.pipeline.SEED, rounds=5000, budget=None,
                 checkpoints=steps, tcp_batch_size=5)
    assert traced.tcp_outcomes == result.tcp_outcomes
    assert traced.checkpoint_seconds[-1] == traced.seconds
    assert np.all(np.diff(traced.checkpoint_seconds) >= 0.)
    for index, n in enumerate(steps):
        prefix = result if n == 5000 else run(workspace, initial, v.VNS6, study.pipeline.SEED,
                                              rounds=n, budget=None, checkpoints=(), tcp_batch_size=5)
        assert traced.convergence[index] == prefix.state.value
        assert traced.checkpoint_evaluations[index] == prefix.evaluations
    assert all(np.array_equal(a, b) for aa, bb in ((traced.state.routes, result.state.routes),
                                                    (traced.state.bits, result.state.bits))
               for a, b in zip(aa, bb))
    # The default interface still executes ordinary VNS with per-cycle calls
    # and native convergence samples, without candidate screening.
    legacy = run(workspace, initial, v.VNS6, 731, rounds=8, budget=24, checkpoints=(4, 8))
    assert legacy.iterations == 8 and 0 < legacy.evaluations <= 8*24
    assert legacy.screened_candidates == legacy.evaluations and legacy.discarded_candidates == 0
    assert len(legacy.convergence) == 2 and legacy.convergence[-1] == legacy.state.value
    assert workspace.validate(legacy.state.routes, legacy.state.bits)

















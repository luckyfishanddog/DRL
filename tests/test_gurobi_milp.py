"""Small joint-MILP and continuous TCP regressions; no production re-dispatch."""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from mrta_reference.fixed_taskset import generate_taskset
from mrta_reference.model import OperationKind, ParentWeld, TCP_SCIENTIFIC_CONFIG_V1
from mrta_reference.solution import block_map
from mrta_reference.tcp_scheduler import tcp_conflict, tcp_forbidden


CONFIG = replace(TCP_SCIENTIFIC_CONFIG_V1, weld_speed=1.0, empty_speed=1.0,
                 t_pre=1.0, t_post=1.0)


@pytest.fixture
def gurobi():
    gp = pytest.importorskip("gurobipy")
    try:
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model(env=env) as model:
                model.addVar(vtype=gp.GRB.BINARY)
                model.optimize()
    except gp.GurobiError as error:
        pytest.skip(f"Gurobi startup/license unavailable: {error}")
    return gp


def _taskset(parents, owners=None):
    taskset = generate_taskset(parents, CONFIG)
    if owners is None:
        return taskset
    return replace(taskset, tasks=tuple(
        replace(task, eligible_robots=tuple(owners[task.source_parent_id]))
        for task in taskset.tasks))


def _solve(taskset):
    from mrta_exact.gurobi_milp import solve_milp
    return solve_milp(taskset, CONFIG, time_limit=30, threads=1, mip_gap=0,
                      output_flag=False)


def _build(taskset):
    from mrta_exact.gurobi_milp import build_milp
    return build_milp(taskset, CONFIG, output_flag=False)


def _solve_built(built):
    from mrta_exact.gurobi_milp import solve_built_milp
    try:
        return solve_built_milp(built, time_limit=30, threads=1, mip_gap=0,
                                output_flag=False)
    finally:
        built.close()


def _node(built, parent, *, robot=None, direction=0, lo=0, hi=1):
    return next(node for node in built.nodes
                if node.parent_id == parent and node.direction == direction
                and node.lo == lo and node.hi == hi
                and (robot is None or node.robot == robot))


def _force(built, *nodes):
    for node in nodes:
        built.model.addConstr(built.selected[node.index] == 1)


def _assert_safe(result, config=CONFIG):
    assert result.optimal, (result.status, result.diagnostics)
    assert result.status == "OPTIMAL"
    assert result.schedule.feasible
    assert result.cmax == pytest.approx(result.schedule.cmax)
    assert result.best_bound == pytest.approx(result.cmax, abs=1e-5)
    assert result.mip_gap == pytest.approx(0.0, abs=1e-8)
    eps = config.numeric_epsilon
    for first, second in combinations(result.schedule.operations, 2):
        if first.robot_id == second.robot_id:
            continue
        def row(op):
            return np.array((op.duration, *op.start, *op.end,
                             op.start_time, op.end_time, 0.0, 0.0))
        assert not tcp_conflict(row(first), row(second), first.robot_id,
                                second.robot_id, config.same_rail_sd,
                                config.opposing_rail_dd, eps), (first, second)
    # Each active robot occupies one uninterrupted chain, including WAIT.
    for robot in range(4):
        operations = sorted((op for op in result.schedule.operations if op.robot_id == robot),
                            key=lambda op: op.sequence_index)
        if not operations:
            assert result.schedule.robot_completion[robot] == 0
            continue
        assert operations[0].start_time == pytest.approx(0.0)
        for first, second in zip(operations, operations[1:]):
            assert first.end_time == pytest.approx(second.start_time, abs=1e-6)
            assert first.end == pytest.approx(second.start)
        assert operations[-1].kind is OperationKind.POST
        assert operations[-1].end_time == pytest.approx(result.schedule.robot_completion[robot])


def test_single_robot_single_weld_has_open_route_and_empty_robots(gurobi):
    taskset = _taskset((ParentWeld("a", (2, 10), (3, 10)),), {"a": (0,)})
    result = _solve(taskset)
    _assert_safe(result)
    assert result.cmax == pytest.approx(3.0)
    assert result.solution.routes[0].block_ids == ("a::seg_000",)
    assert all(not route.block_ids for route in result.solution.routes[1:])
    assert [op.kind for op in result.schedule.operations] == [
        OperationKind.SETUP, OperationKind.WELD, OperationKind.POST]


def test_joint_assignment_uses_two_robots_when_parallelism_reduces_cmax(gurobi):
    taskset = _taskset((ParentWeld("left", (1, 10), (2, 10)),
                        ParentWeld("right", (10, 10), (11, 10))))
    result = _solve(taskset)
    _assert_safe(result)
    assert result.cmax == pytest.approx(3.0)
    assert sum(bool(route.block_ids) for route in result.solution.routes) == 2
    assert not result.solution.routes[2].block_ids
    assert not result.solution.routes[3].block_ids


def test_adjacent_owned_atoms_form_exactly_one_continuous_job(gurobi):
    taskset = _taskset((ParentWeld("long", (1, 10), (7, 10)),), {"long": (0,)})
    assert len(taskset.tasks) == 5  # Current >5m equal-split rule is reused.
    result = _solve(taskset)
    _assert_safe(result)
    assert result.solution.routes[0].block_ids == ("long::job_000_005",)
    assert len(block_map(result.solution, CONFIG)) == 1
    assert result.cmax == pytest.approx(8.0)
    assert sum(op.kind is OperationKind.SETUP for op in result.schedule.operations) == 1
    assert sum(op.kind is OperationKind.POST for op in result.schedule.operations) == 1

    # Even an explicitly requested split must be rejected, independently of
    # whether minimizing setup cost would naturally favor the merged interval.
    built = _build(taskset)
    _force(built, _node(built, "long", robot=0, lo=0, hi=2),
           _node(built, "long", robot=0, lo=2, hi=5))
    rejected = _solve_built(built)
    assert rejected.status == "INFEASIBLE"
    assert rejected.solution is None


def test_direction_is_optimized_jointly_with_travel(gurobi):
    taskset = _taskset((ParentWeld("a", (1, 10), (2, 10)),
                        ParentWeld("b", (5, 10), (4, 10))), {"a": (0,), "b": (0,)})
    result = _solve(taskset)
    _assert_safe(result)
    assert result.cmax == pytest.approx(8.0)
    assert sorted(result.schedule.directions[0]) == [0, 1]
    assert sum(op.duration for op in result.schedule.operations if op.kind is OperationKind.MOVE) == pytest.approx(2)

    built = _build(taskset)
    _force(built, _node(built, "a", robot=0), _node(built, "b", robot=0))
    forward_only = _solve_built(built)
    _assert_safe(forward_only)
    assert forward_only.cmax == pytest.approx(9.0)


def test_owned_run_merging_is_independent_of_proposed_route_positions(gurobi):
    from mrta_exact.gurobi_milp import build_milp
    config = replace(CONFIG, opposing_rail_dd=0.1)
    taskset = generate_taskset((ParentWeld("long", (1, 6), (7, 6)),), config)
    taskset = replace(taskset, tasks=tuple(
        replace(task, eligible_robots=(0,) if task.segment_index in (0, 1, 4) else (2,))
        for task in taskset.tasks))

    built = build_milp(taskset, config, output_flag=False)
    last = _node(built, "long", robot=0, lo=4, hi=5)
    middle = _node(built, "long", robot=2, lo=2, hi=4)
    _force(built, last, middle)
    built.model.addConstr(built.source[last.index] == 1)
    result = _solve_built(built)
    _assert_safe(result, config)
    assert result.solution.routes[0].block_ids == ("long::seg_004", "long::job_000_002")
    assert result.solution.routes[2].block_ids == ("long::job_002_004",)

    # Explicitly separate adjacent owned atoms in the route by an unrelated
    # owned run. Geometric ownership still requires those first atoms to merge.
    built = build_milp(taskset, config, output_flag=False)
    first_atom = _node(built, "long", robot=0, lo=0, hi=1)
    second_atom = _node(built, "long", robot=0, lo=1, hi=2)
    last = _node(built, "long", robot=0, lo=4, hi=5)
    middle = _node(built, "long", robot=2, lo=2, hi=4)
    _force(built, first_atom, second_atom, last, middle)
    built.model.addConstr(built.source[first_atom.index] == 1)
    built.model.addConstr(built.arcs[first_atom.index, last.index] == 1)
    built.model.addConstr(built.arcs[last.index, second_atom.index] == 1)
    rejected = _solve_built(built)
    assert rejected.status == "INFEASIBLE"
    assert rejected.solution is None


def test_zero_setup_post_and_colocated_move_keep_closed_tcp_occupancy(gurobi):
    from mrta_exact.gurobi_milp import build_milp
    config = replace(CONFIG, t_pre=0.0, t_post=0.0)
    taskset = generate_taskset((ParentWeld("a", (1, 10), (2, 10)),
                                ParentWeld("b", (2, 10), (3, 10)),
                                ParentWeld("right", (6.4, 10), (5.4, 10))), config)
    taskset = replace(taskset, tasks=tuple(replace(task, eligible_robots=
        (1,) if task.source_parent_id == "right" else (0,)) for task in taskset.tasks))
    built = build_milp(taskset, config, output_flag=False)
    a, b = _node(built, "a", robot=0), _node(built, "b", robot=0)
    _force(built, a, b, _node(built, "right", robot=1))
    built.model.addConstr(built.source[a.index] == 1)
    built.model.addConstr(built.arcs[a.index, b.index] == 1)
    result = _solve_built(built)
    _assert_safe(result, config)
    assert result.cmax == pytest.approx(2.1, abs=1e-5)
    assert all(op.duration == 0.0 for op in result.schedule.operations
               if op.kind in (OperationKind.SETUP, OperationKind.POST))
    move = next(op for op in result.schedule.operations if op.kind is OperationKind.MOVE)
    assert move.duration == 0.0
    assert move.start == move.end == (2.0, 10.0)


def test_exhausted_time_budget_without_incumbent_is_not_infeasible(gurobi, monkeypatch):
    import mrta_exact.gurobi_milp as milp
    taskset = _taskset((ParentWeld("a", (2, 10), (3, 10)),), {"a": (0,)})
    built = _build(taskset)
    # Advance the clock deterministically beyond the budget before optimize.
    # This exercises termination reporting without relying on machine speed.
    ticks = iter((0.0, 1.0))
    try:
        with monkeypatch.context() as patch:
            patch.setattr(milp.time, "perf_counter", lambda: next(ticks))
            result = milp.solve_built_milp(built, time_limit=0.5, threads=1,
                                           mip_gap=0, output_flag=False)
    finally:
        built.close()
    assert result.status == "TIME_LIMIT"
    assert not result.optimal
    assert result.solution is result.schedule is result.cmax is None
    assert result.best_bound is result.mip_gap is None
    assert result.refinement_rounds == 0


def test_same_rail_directed_spacing_delays_a_weld(gurobi):
    taskset = _taskset((ParentWeld("left", (2, 10), (6, 10)),
                        ParentWeld("right", (10, 10), (8, 10))),
                       {"left": (0,), "right": (1,)})
    built = _build(taskset)
    _force(built, _node(built, "left", robot=0), _node(built, "right", robot=1))
    result = _solve_built(built)
    _assert_safe(result)
    assert result.cmax > 6.0 + 1e-6
    assert any(op.kind is OperationKind.WAIT for op in result.schedule.operations)


def test_cross_rail_continuous_conflict_requires_coordination(gurobi):
    taskset = _taskset((ParentWeld("a", (2, 6), (6, 6)),
                        ParentWeld("b", (10, 6), (6, 6))), {"a": (0,), "b": (2,)})
    built = _build(taskset)
    _force(built, _node(built, "a", robot=0), _node(built, "b", robot=2))
    result = _solve_built(built)
    _assert_safe(result)
    assert result.cmax > 6.0 + 1e-6
    assert any(op.kind is OperationKind.WAIT for op in result.schedule.operations)


def test_initial_wait_cannot_be_crossed_by_other_robots_motion(gurobi):
    taskset = _taskset((ParentWeld("parked", (5, 6), (5, 6.5)),
                        ParentWeld("passing", (1, 6), (6, 6))),
                       {"parked": (0,), "passing": (2,)})
    built = _build(taskset)
    parked, passing = _node(built, "parked", robot=0), _node(built, "passing", robot=2)
    _force(built, parked, passing)
    built.model.addConstr(built.times[parked.index][0] >= 8.0)
    built.model.addConstr(built.times[passing.index][1] == 1.0)
    # SETUP/WELD/POST operations themselves can be disjoint. The prohibited
    # crossing occurs entirely during R0's stationary initial WAIT [0,8].
    result = _solve_built(built)
    assert result.status == "INFEASIBLE", (result.status, result.diagnostics)
    assert result.solution is None


def test_initial_wait_cannot_be_crossed_by_a_move_arc(gurobi):
    taskset = _taskset((ParentWeld("parked", (5, 6), (5, 6.5)),
                        ParentWeld("before", (1, 6), (1, 6.5)),
                        ParentWeld("after", (9, 6), (9, 6.5))),
                       {"parked": (0,), "before": (2,), "after": (2,)})
    built = _build(taskset)
    parked = _node(built, "parked", robot=0)
    before = _node(built, "before", robot=2)
    after = _node(built, "after", robot=2)
    _force(built, parked, before, after)
    built.model.addConstr(built.source[before.index] == 1)
    built.model.addConstr(built.arcs[before.index, after.index] == 1)
    built.model.addConstr(built.times[parked.index][0] >= 15.0)
    built.model.addConstr(built.times[before.index][0] == 0.0)
    built.model.addConstr(built.times[before.index][1] == 1.0)
    built.model.addConstr(built.times[before.index][2] == 1.5)
    built.model.addConstr(built.move_starts[before.index, after.index] == 2.5)
    # All weld locations remain more than DD from the waiting point. Only
    # the selected MOVE between the two R2 welds enters that danger region.
    result = _solve_built(built)
    assert result.status == "INFEASIBLE", (result.status, result.diagnostics)
    assert result.solution is None


def test_initial_deployment_cannot_be_repaired_by_delaying_operations(gurobi):
    taskset = _taskset((ParentWeld("wrong_left", (8, 10), (9, 10)),
                        ParentWeld("wrong_right", (2, 10), (3, 10))),
                       {"wrong_left": (0,), "wrong_right": (1,)})
    built = _build(taskset)
    _force(built, _node(built, "wrong_left", robot=0), _node(built, "wrong_right", robot=1))
    result = _solve_built(built)
    assert result.status == "INFEASIBLE"
    assert result.solution is None


def test_wait_after_post_remains_occupied_until_the_selected_move(gurobi):
    taskset = _taskset((ParentWeld("parked", (5, 6), (5, 6.5)),
                        ParentWeld("later", (5, 10), (5, 10.5)),
                        ParentWeld("before", (1, 6), (1, 6.5)),
                        ParentWeld("after", (9, 6), (9, 6.5))),
                       {"parked": (0,), "later": (0,), "before": (2,), "after": (2,)})
    built = _build(taskset)
    parked = _node(built, "parked", robot=0)
    later = _node(built, "later", robot=0)
    before = _node(built, "before", robot=2)
    after = _node(built, "after", robot=2)
    _force(built, parked, later, before, after)
    for first, second in ((parked, later), (before, after)):
        built.model.addConstr(built.source[first.index] == 1)
        built.model.addConstr(built.arcs[first.index, second.index] == 1)
        for variable, value in zip(built.times[first.index], (0.0, 1.0, 1.5)):
            built.model.addConstr(variable == value)
    built.model.addConstr(built.move_starts[parked.index, later.index] >= 15.0)
    built.model.addConstr(built.move_starts[before.index, after.index] == 2.5)
    # The first R0 POST ends at 2.5. Its TCP must remain at that endpoint
    # until its MOVE at 15, including the entire opposing MOVE crossing.
    result = _solve_built(built)
    assert result.status == "INFEASIBLE", (result.status, result.diagnostics)
    assert result.solution is None


def test_safe_post_to_move_wait_is_exported_without_rescheduling(gurobi):
    taskset = _taskset((ParentWeld("a", (1, 10), (2, 10)),
                        ParentWeld("b", (6, 10), (7, 10)),
                        ParentWeld("far", (15, 1), (16, 1))),
                       {"a": (0,), "b": (0,), "far": (2,)})
    built = _build(taskset)
    a, b = _node(built, "a", robot=0), _node(built, "b", robot=0)
    _force(built, a, b, _node(built, "far", robot=2))
    built.model.addConstr(built.source[a.index] == 1)
    built.model.addConstr(built.arcs[a.index, b.index] == 1)
    for variable, value in zip(built.times[a.index], (0.0, 1.0, 2.0)):
        built.model.addConstr(variable == value)
    built.model.addConstr(built.move_starts[a.index, b.index] == 8.0)
    result = _solve_built(built)
    _assert_safe(result)
    assert result.cmax == pytest.approx(15.0)
    wait = next(op for op in result.schedule.operations
                if op.robot_id == 0 and op.kind is OperationKind.WAIT)
    assert (wait.start_time, wait.end_time) == pytest.approx((3.0, 8.0))
    assert wait.start == wait.end == (2.0, 10.0)
    move = next(op for op in result.schedule.operations
                if op.robot_id == 0 and op.kind is OperationKind.MOVE)
    assert (move.start_time, move.end_time) == pytest.approx((8.0, 12.0))


@pytest.mark.parametrize("robots", [(0, 1), (1, 0), (0, 2), (2, 3)])
def test_continuous_forbidden_interval_matches_tcp_conflict(robots):
    rng = np.random.default_rng(371)
    ra, rb = robots
    for _ in range(80):
        da, db = rng.uniform(0.2, 8, 2)
        points = rng.uniform((0, 0), (20, 12), (4, 2))
        a = np.array((da, *points[0], *points[1], 0.0, da, 0.0, 2.0))
        b = np.array((db, *points[2], *points[3], 0.0, db, 0.0, 0.0))
        lo, hi = tcp_forbidden(a, b, ra, rb, CONFIG.same_rail_sd,
                               CONFIG.opposing_rail_dd, CONFIG.numeric_epsilon)
        for delta in rng.uniform(-da - 1, db + 1, 8):
            a[5], a[6] = delta, delta + da
            actual = tcp_conflict(a, b, ra, rb, CONFIG.same_rail_sd,
                                  CONFIG.opposing_rail_dd, CONFIG.numeric_epsilon)
            assert actual == (lo < delta < hi)


def test_projection_detects_interior_collision_with_safe_endpoints():
    # Both endpoints of the passing TCP are safe; only continuous motion
    # detects its transit through the stationary TCP's danger region.
    a = np.array((0.0, 5.0, 6.0, 5.0, 6.0, 0.0, 0.0, 0.0, 4.0))
    b = np.array((10.0, 0.0, 6.0, 10.0, 6.0, 0.0, 10.0, 0.0, 0.0))
    lo, hi = tcp_forbidden(a, b, 0, 2, CONFIG.same_rail_sd,
                           CONFIG.opposing_rail_dd, CONFIG.numeric_epsilon)
    assert lo == pytest.approx(2.0)
    assert hi == pytest.approx(8.0)
    for time, expected in ((0.0, False), (5.0, True), (10.0, False)):
        a[5] = a[6] = time
        assert tcp_conflict(a, b, 0, 2, CONFIG.same_rail_sd,
                            CONFIG.opposing_rail_dd, CONFIG.numeric_epsilon) == expected


def test_tcp_threshold_boundaries_keep_existing_epsilon_semantics():
    eps = CONFIG.numeric_epsilon
    a = np.array((1.0, 0.0, 6.0, 0.0, 6.0, 0.0, 1.0, 0.0, 1.0))
    b = np.array((1.0, CONFIG.same_rail_sd, 6.0, CONFIG.same_rail_sd,
                  6.0, 0.0, 1.0, 0.0, 1.0))
    assert not tcp_conflict(a, b, 0, 1, CONFIG.same_rail_sd, CONFIG.opposing_rail_dd, eps)
    # Same X separation with the robot IDs reversed violates directed order.
    assert tcp_conflict(a, b, 1, 0, CONFIG.same_rail_sd, CONFIG.opposing_rail_dd, eps)
    b[1] = b[3] = 0.0
    b[2] = b[4] = 6.0 + CONFIG.opposing_rail_dd
    assert not tcp_conflict(a, b, 0, 2, CONFIG.same_rail_sd, CONFIG.opposing_rail_dd, eps)


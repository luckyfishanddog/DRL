from __future__ import annotations

from dataclasses import replace
import math
import random

import pytest

import mrta_reference.scheduler as scheduler_module
from mrta_reference.geometry import generate_y_split_patterns, robot_is_eligible
from mrta_reference.model import Operation, OperationKind, ParentWeld, Route, ScheduleResult, ScheduleStatus, ScientificConfig, SplitKind, SplitPattern
from mrta_reference.scheduler import (
    _remaining_processing_suffix,
    earliest_safe_start_optimized,
    earliest_safe_start_slow,
    reference_schedule_from_templates_optimized,
    reference_schedule_from_templates_slow,
    reference_schedule_optimized,
    reference_schedule_slow,
    relevant_fixed_operations,
)
from mrta_reference.solution import block_map, canonicalize
from mrta_search import SearchConfig, run_bounded_sa_oi


FAST = ScientificConfig(weld_speed=1.0, empty_speed=1.0, t_pre=1.0, t_post=1.0)

TCP_FAST = replace(FAST, interference_model='TCP_SD_DD_V1')


def _spacing_diag_templates(crossing=False):
    import numpy as np
    a=np.array([[10.,0.,7.,10.,7.,0.,10.,0.,2.]])
    b=np.array([[10.,10.,5.,0.,5.,0.,10.,1.,2.]]) if crossing else np.array([[2.,5.,5.,5.,7.,0.,2.,1.,2.]])
    return [a,np.empty((0,9)),b,np.empty((0,9))]


def test_spacing_diag_backtrack_recovers_only_submission_order_and_preserves_default():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_templates,tcp_dispatch_templates_backtrack,numeric_parameters,tcp_conflict
    templates=_spacing_diag_templates();parameters=numeric_parameters(TCP_FAST)
    original=tcp_dispatch_templates(templates,parameters)
    assert original[3]==2
    limited=tcp_dispatch_templates_backtrack(templates,parameters,1)
    assert limited[3:]==(3,1)
    assert limited[2]==pytest.approx(original[2])
    for a,b in zip(original[1],limited[1]):
        np.testing.assert_array_equal(a,b)
    recovered=tcp_dispatch_templates_backtrack(templates,parameters,64)
    assert recovered[3:]==(0,2)
    for r,rows in enumerate(recovered[1]):
        for row in rows:
            if row[8]==4.:
                np.testing.assert_array_equal(row[1:3],row[3:5])
            for s in range(r+1,4):
                assert all(not tcp_conflict(row,other,r,s,*parameters[3:6]) for other in recovered[1][s])
    unchanged=tcp_dispatch_templates(templates,parameters)
    assert unchanged[3]==original[3]
    for a,b in zip(unchanged[1],original[1]):
        np.testing.assert_array_equal(a,b)


def test_spacing_diag_backtrack_initial_conflict_is_not_repaired():
    from mrta_reference.tcp_scheduler import tcp_dispatch_templates_backtrack,numeric_parameters
    templates=_spacing_diag_templates()
    templates[2][0,1:5]=(1.,7.,1.,7.)
    result=tcp_dispatch_templates_backtrack(templates,numeric_parameters(TCP_FAST),64)
    assert result[3:]==(1,0) and not any(len(row) for row in result[1])


def test_spacing_diag_backtrack_exhaustion_is_distinct_from_limit():
    from mrta_reference.tcp_scheduler import tcp_dispatch_templates_backtrack,numeric_parameters
    templates=_spacing_diag_templates(crossing=True);parameters=numeric_parameters(TCP_FAST)
    assert tcp_dispatch_templates_backtrack(templates,parameters,1)[3:]==(3,1)
    assert tcp_dispatch_templates_backtrack(templates,parameters,64)[3:]==(2,2)
    with pytest.raises(ValueError):
        tcp_dispatch_templates_backtrack(templates,parameters,65)


def test_spacing_diag_node_budget_counts_branches_not_normal_commits():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_templates_backtrack,numeric_parameters
    rows=np.array([[1.,0.,10.,0.,10.,float(k),float(k+1),0.,3.] for k in range(80)])
    result=tcp_dispatch_templates_backtrack([rows,*[np.empty((0,9)) for _ in range(3)]],numeric_parameters(TCP_FAST),1)
    assert result[3:]==(0,1) and len(result[1][0])==80


def _tcp_row(operation, node=0):
    import numpy as np
    kinds = (OperationKind.MOVE, OperationKind.SETUP, OperationKind.WELD, OperationKind.POST, OperationKind.WAIT)
    return np.array((operation.duration, *operation.start, *operation.end,
                     operation.start_time, operation.end_time, node, kinds.index(operation.kind)), float)


def _tcp_pair(a, b, expected, config=TCP_FAST):
    from mrta_reference.geometry import operations_conflict
    from mrta_reference.tcp_scheduler import tcp_conflict
    assert operations_conflict(a, b, config) is expected
    assert bool(tcp_conflict(_tcp_row(a), _tcp_row(b), a.robot_id, b.robot_id,
                            config.same_rail_sd, config.opposing_rail_dd, config.numeric_epsilon)) is expected


def _tcp_compare(templates, config=TCP_FAST):
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_templates, numeric_parameters
    from mrta_reference.certifier import certify_template_schedule
    oracle = reference_schedule_from_templates_optimized(templates, config)
    arrays = [np.array([_tcp_row(op, k) for k, op in enumerate(templates.get(r, ()))], float).reshape((-1, 9))
              for r in range(4)]
    value, rows, completion, code = tcp_dispatch_templates(arrays, numeric_parameters(config))
    expected = ScheduleStatus.FEASIBLE if code == 0 else ScheduleStatus.INFEASIBLE if code == 1 else ScheduleStatus.DEADLOCK
    assert oracle.status is expected
    if code == 1:
        return oracle, rows
    assert completion == pytest.approx(oracle.robot_completion, abs=1.e-7)
    assert (math.isfinite(value)) == oracle.feasible
    if oracle.feasible:
        assert value == pytest.approx(oracle.cmax, abs=1.e-7)
        if not any(op.kind is OperationKind.WAIT for group in templates.values() for op in group):
            report = certify_template_schedule(templates, oracle, config)
            assert report.certified, report.errors
    kinds = (OperationKind.MOVE, OperationKind.SETUP, OperationKind.WELD, OperationKind.POST, OperationKind.WAIT)
    for r in range(4):
        python_rows = sorted((op for op in oracle.operations if op.robot_id == r),
                             key=lambda op: (op.start_time, op.end_time, op.sequence_index))
        assert len(rows[r]) == len(python_rows)
        for row, op in zip(rows[r], python_rows):
            assert kinds[int(row[8])] is op.kind
            assert row[:7] == pytest.approx(_tcp_row(op)[:7], abs=1.e-7)
    return oracle, rows


def _tcp_stationary(robot, point, begin=0., end=10., kind=OperationKind.WAIT):
    return Operation(f'R{robot}:stationary', robot, kind, begin, end, point, point, 0)


def _assert_native_matches_legacy_arrays(solution, directions):
    from mrta_baselines.wag_vns import priority_schedule
    actual = scheduler_module.native_schedule(solution, FAST, orientations=directions)
    expected = priority_schedule(solution, FAST,
        directions=tuple(tuple(directions.get(r, ())) for r in range(4)))
    assert actual.status is expected.status
    assert actual.operations == expected.operations
    assert actual.cmax == expected.cmax
    assert actual.robot_completion == expected.robot_completion
    assert actual.directions == expected.directions


def test_tcp_same_rail_spacing_equality_and_y_independence():
    _tcp_pair(_tcp_stationary(0, (1., 10.)), _tcp_stationary(1, (4.5, 10.)), False)
    _tcp_pair(_tcp_stationary(0, (1., 10.)), _tcp_stationary(1, (4.4, 0.)), True)
    _tcp_pair(_tcp_stationary(2, (1., 0.)), _tcp_stationary(3, (4.5, 0.)), False)
    # This also proves the legacy 0.5 x 0.5 rectangle is not overlaid.
    _tcp_pair(_tcp_stationary(0,(1.,10.)),_tcp_stationary(1,(1.2,10.)),False,
              replace(TCP_FAST,same_rail_sd=.1))


def test_tcp_overtaking_is_rejected_continuously():
    moving = Operation('cross-order', 0, OperationKind.MOVE, 0., 10., (1., 10.), (11., 10.), 0)
    _tcp_pair(moving, _tcp_stationary(1, (8., 1.)), True)
    result, _ = _tcp_compare({0: (moving,), 1: (_tcp_stationary(1, (8., 1.)),)})
    assert result.status is ScheduleStatus.DEADLOCK


@pytest.mark.parametrize('dx,dy,expected', [(3., 2.9, True), (3., 3., False),
    (0., 3., False), (3.01, 0., False), (-3., -2.9, True), (0., 0., True)])
def test_tcp_opposing_rectangle_boundaries(dx, dy, expected):
    _tcp_pair(_tcp_stationary(0, (5., 7.)), _tcp_stationary(2, (5.+dx, 7.+dy)), expected)


def test_tcp_numeric_epsilon_boundaries():
    eps = TCP_FAST.numeric_epsilon
    _tcp_pair(_tcp_stationary(0, (1., 10.)), _tcp_stationary(1, (4.5-.5*eps, 10.)), False)
    _tcp_pair(_tcp_stationary(0, (1., 10.)), _tcp_stationary(1, (4.5-10*eps, 10.)), True)
    _tcp_pair(_tcp_stationary(0, (5., 7.)), _tcp_stationary(2, (8.+.5*eps, 7.)), True)
    _tcp_pair(_tcp_stationary(0, (5., 7.)), _tcp_stationary(2, (8., 10.-.5*eps)), False)


def test_tcp_move_weld_conflict_between_safe_endpoints():
    move = Operation('moving', 0, OperationKind.MOVE, 0., 10., (0., 7.), (10., 7.), 0)
    weld = Operation('welding', 2, OperationKind.WELD, 0., 10., (10., 5.), (0., 5.), 0)
    _tcp_pair(move, weld, True)
    # Neither endpoint alone detects this conflict.
    assert abs(move.start[0]-weld.start[0]) > 3.
    assert abs(move.end[0]-weld.end[0]) > 3.
    result, rows = _tcp_compare({0:(move,), 2:(weld,)})
    # Delaying the MOVE would make its current TCP collide with the committed
    # WELD. A stationary WAIT cannot repair that route under this dispatch.
    assert result.status is ScheduleStatus.DEADLOCK


def test_tcp_inserted_wait_stays_at_current_tcp():
    move = Operation('moving', 0, OperationKind.MOVE, 0., 10., (0.,7.), (10.,7.), 0)
    weld = Operation('welding', 2, OperationKind.WELD, 0., 2., (5.,5.), (5.,7.), 0)
    result, rows = _tcp_compare({0:(move,), 2:(weld,)})
    assert result.feasible
    waits = [row for group in rows for row in group if row[8] == 4.]
    assert waits and all(tuple(row[1:3]) == tuple(row[3:5]) for row in waits)
    assert tuple(waits[0][1:3]) == (0.,7.)


def test_tcp_close_x_safe_y_parallel_and_simultaneous_operations():
    result, rows = _tcp_compare({0: (_tcp_stationary(0, (1., 10.)),),
        1: (_tcp_stationary(1, (8., 10.)),), 2: (_tcp_stationary(2, (1., 7.)),),
        3: (_tcp_stationary(3, (8., 7.)),)})
    assert result.feasible and result.cmax == 10.
    assert all(group[0, 5] == 0. for group in rows)


@pytest.mark.parametrize('positions', [((1., 10.), (4., 1.), 1), ((1., 7.), (1., 5.), 2)])
def test_tcp_initial_conflict(positions):
    a, b, r = positions
    result, _ = _tcp_compare({0:(_tcp_stationary(0, a),), r:(_tcp_stationary(r, b),)})
    assert result.status is ScheduleStatus.INFEASIBLE


def test_tcp_zero_duration_and_closed_time_boundary():
    a = _tcp_stationary(0, (1., 7.), 10., 10.)
    b = _tcp_stationary(2, (1., 5.), 0., 10.)
    _tcp_pair(a, b, True)
    _tcp_pair(replace(a, start_time=10.+1.e-6, end_time=10.+1.e-6), b, False)


def test_tcp_opposing_xy_boundary_grazing_is_safe():
    fixed=_tcp_stationary(0,(0.,0.),0.,2.)
    moving=Operation('grazing',2,OperationKind.MOVE,0.,2.,(4.,2.),(2.,4.),0)
    _tcp_pair(fixed,moving,False)


def test_tcp_random_mixed_oracle_and_numba_equivalence():
    rng = random.Random(20261129)
    for case in range(240):
        templates = {}
        for r, point in enumerate(((1.,10.), (15.,10.), (1.,1.), (15.,1.))):
            points = [point]+[(rng.uniform(0.,20.), rng.uniform(0.,12.)) for _ in range(rng.randrange(1,5))]
            ops = []
            cursor = 0.
            for k, (a,b) in enumerate(zip(points, points[1:])):
                kind = OperationKind.MOVE if rng.random() < .5 else OperationKind.WELD
                duration = math.dist(a,b)
                ops.append(Operation(f'R{r}:{k}', r, kind, cursor, cursor+duration, a,b,len(ops)))
                cursor += duration
                if rng.random() < .3:
                    ops.append(Operation(f'R{r}:{k}:SETUP',r,OperationKind.SETUP,cursor,cursor+1.,b,b,len(ops)))
                    cursor += 1.
            templates[r] = tuple(ops)
        _tcp_compare(templates)


def test_tcp_identity_keeps_legacy_configuration_and_scope():
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1, FORMAL_SCOPE_V2
    old = ScientificConfig()
    assert 'same_rail_sd' not in old.scientific_mapping()
    assert 'interference_model' not in old.scientific_mapping()
    assert old.scientific_hash != TCP_SCIENTIFIC_CONFIG_V1.scientific_hash
    assert FORMAL_SCOPE_V2.reference_scheduler_policy_id == 'NATIVE_PRIORITY_FOUR_ROBOTS'
    assert TCP_SCOPE_V1.reference_scheduler_policy_id == 'NATIVE_TCP_OPERATION_EVENT_V1'
    assert TCP_SCOPE_V1.scope_hash != FORMAL_SCOPE_V2.scope_hash


@pytest.mark.parametrize('start,end,expected', [((2.,4.),(2.,8.),.5),
    ((2.,0.),(2.,8.),5./8.), ((2.,4.),(2.,12.),3./8.),
    ((2.,8.),(2.,0.),3./8.)])
def test_tcp_y_shared_band_maximizes_shorter_child(start,end,expected):
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.fixed_taskset import generate_taskset
    config=TCP_SCIENTIFIC_CONFIG_V1
    parent=ParentWeld('Y',start,end)
    assert config.by == (5.,7.)
    pattern,=generate_y_split_patterns(parent,config)
    assert pattern.mandatory and pattern.t == pytest.approx(expected)
    assert 5. <= parent.point(pattern.t)[1] <= 7.
    taskset=generate_taskset((parent,),config)
    # Long splitting happens after Y and retains the optimal regional cut.
    assert any(task.u_end == pytest.approx(expected) for task in taskset.tasks)
    for i in range(1001):
        t=i/1000.
        if 5. <= parent.point(t)[1] <= 7.:
            assert min(t,1.-t) <= min(expected,1.-expected)+1.e-12


@pytest.mark.parametrize('start,end', [((2.,5.),(2.,8.)),((2.,4.),(2.,7.)),((2.,5.),(2.,7.))])
def test_tcp_y_whole_assignment_precedes_splitting(start,end):
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.fixed_taskset import generate_taskset
    config=TCP_SCIENTIFIC_CONFIG_V1
    parent=ParentWeld('whole',start,end)
    assert generate_y_split_patterns(parent,config) == ()
    taskset=generate_taskset((parent,),config)
    assert taskset.statistics['y_split_count'] == 0
    assert len(taskset.tasks)==1


def test_tcp_gnn_wag_hga_and_public_entry_share_numeric_evaluator(monkeypatch):
    import numpy as np
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1, TCP_EVENT_POLICY_ID
    from mrta_reference.tcp_scheduler import tcp_event_arrays
    from mrta_baselines.wag_vns import priority_schedule
    from mrta_baselines.hga import _fixed_native_update, _native_update
    from mrta_search.gnn_vns_br import FixedWorkspace
    from mrta_reference.certifier import certify_schedule
    config=TCP_SCIENTIFIC_CONFIG_V1
    parents=tuple(ParentWeld(f'p{r}',point,(point[0]+1.,point[1])) for r,point in
                  enumerate(((1.,10.),(12.,10.),(1.,1.),(12.,1.))))
    parents+=tuple(ParentWeld(f'q{r}',(point[0]+2.,point[1]),(point[0]+3.,point[1])) for r,point in
                   enumerate(((1.,10.),(12.,10.),(1.,1.),(12.,1.))))
    taskset=generate_taskset(parents,config)
    workspace=FixedWorkspace(taskset,config)
    w=workspace.numeric
    routes=[np.array([workspace.index[f'p{r}::seg_000'],workspace.index[f'q{r}::seg_000']],np.int64) for r in range(4)]
    bits=[np.zeros(2,np.int64) for _ in range(4)]
    def forbidden(*args,**kwargs):
        raise AssertionError('production search called Python oracle')
    monkeypatch.setattr(scheduler_module,'reference_schedule_optimized',forbidden)
    state=workspace.evaluate(routes,bits)
    solution=workspace.solution(state)
    shared=tcp_event_arrays(routes,w.travel,w.processing,w.points,w.parameters,bits)
    gnn_schedule=workspace.schedule_result(state)
    wag_schedule=priority_schedule(solution,config,directions=bits)
    public=scheduler_module.native_schedule(solution,config,scope=TCP_SCOPE_V1,orientations=dict(enumerate(bits)))
    for result in (gnn_schedule,wag_schedule,public):
        assert result.feasible and result.cmax == shared[0]
        assert result.robot_completion == tuple(shared[3])
        assert result.reference_policy_id == TCP_EVENT_POLICY_ID
        certificate=certify_schedule(solution,result,config,scope=TCP_SCOPE_V1)
        assert certificate.certified,certificate.errors
    empty=[np.empty((0,9)) for _ in range(4)]
    value,ops,pairs,_,_=_fixed_native_update(routes,bits,w.points,w.processing,w.parameters,
        empty,np.zeros(2),empty,empty,np.ones(4,np.bool_),math.inf)
    assert value == shared[0]
    for a,b in zip(ops,shared[2]):
        np.testing.assert_array_equal(a,b)
    value,_,ops,_=_native_update(routes,w.travel,w.processing,w.points,w.parameters,bits,
        empty,np.zeros(2),np.ones(4,np.bool_),math.inf)
    assert value == shared[0]
    for a,b in zip(ops,shared[2]):
        np.testing.assert_array_equal(a,b)


def test_tcp_direction_dp_matches_independent_python_rule():
    import numpy as np
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    from mrta_reference.tcp_scheduler import tcp_select_directions,numeric_parameters
    from mrta_baselines.wag_vns import _tables_for
    from mrta_search.direction import optimize_directions_with_initial_feasibility
    config=TCP_SCIENTIFIC_CONFIG_V1
    parents=(ParentWeld('a',(1.,10.),(2.,10.)),ParentWeld('b',(4.,10.),(3.,10.)),
             ParentWeld('c',(12.,1.),(13.,1.)))
    solution=canonicalize(parents,tuple(SplitPattern(p.parent_id,SplitKind.WHOLE) for p in parents),
                          {0:('a::whole','b::whole'),3:('c::whole',)},config,scope=TCP_SCOPE_V1)
    ids,index,points,travel,processing=_tables_for(block_map(solution,config),config)
    routes=[np.array([index[b] for b in route.block_ids],np.int64) for route in solution.routes]
    actual=tcp_select_directions(routes,travel,points,numeric_parameters(config))
    expected=optimize_directions_with_initial_feasibility(solution,config)
    assert tuple(tuple(map(int,bits)) for bits in actual) == expected.directions
    oracle=reference_schedule_optimized(solution,config)
    native=scheduler_module.native_schedule(solution,config,scope=TCP_SCOPE_V1)
    _assert_schedule_equivalent(oracle,native,config)


def test_tcp_other_formal_algorithms_resolve_matching_scope():
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1,FORMAL_SCOPE_V2,scope_for_config
    assert scope_for_config(FORMAL_SCOPE_V2,TCP_SCIENTIFIC_CONFIG_V1) is TCP_SCOPE_V1
    assert scope_for_config(FORMAL_SCOPE_V2,ScientificConfig()) is FORMAL_SCOPE_V2
    assert scope_for_config(None,TCP_SCIENTIFIC_CONFIG_V1) is None


def test_tcp_formal_entry_profiles_and_result_paths_preserve_history(monkeypatch):
    import sys
    from pathlib import Path
    script_directory=str(Path(__file__).resolve().parents[1]/'scripts')
    monkeypatch.syspath_prepend(script_directory)
    import run_fixed_taskset_experiment as entry
    old,old_scope=entry.scientific_profile('native_priority')
    new,new_scope=entry.scientific_profile('tcp_event_v1')
    assert old.by == (5.5,6.5) and not old.tcp_constraints
    assert old_scope.reference_scheduler_policy_id == 'NATIVE_PRIORITY_FOUR_ROBOTS'
    assert new.by == (5.,7.) and new.tcp_constraints
    assert new_scope.reference_scheduler_policy_id == 'NATIVE_TCP_OPERATION_EVENT_V1'
    monkeypatch.setattr(entry,'CONFIG',new)
    monkeypatch.setattr(entry,'EXPERIMENT_SCOPE',new_scope)
    assert not entry.complete_budget({'status':'FEASIBLE','diagnostic':'{}'},'hga')


def test_tcp_formal_task_loader_rebuilds_y_domain_without_historical_snapshot(monkeypatch):
    import io,json
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    import run_fixed_taskset_experiment as entry
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    class GeometryInput:
        def __truediv__(self,component):return self
        def open(self,**kwargs):
            return io.StringIO(json.dumps(dict(layout_id='same_parent_geometry',
                parents=[dict(parent_id='Y',start=[2.,0.],end=[2.,8.])]))+'\n')
        def read_text(self,**kwargs):raise AssertionError('new science read the historical atom snapshot')
    monkeypatch.setattr(entry,'ROOT',GeometryInput())
    monkeypatch.setattr(entry,'CONFIG',TCP_SCIENTIFIC_CONFIG_V1)
    loaded=entry.load_tasksets()
    assert [split for split,_,_ in loaded] == ['train','validation','test']
    for _,_,tasks in loaded:
        assert tasks.patterns[0].cuts == (0.,5./8.,1.)


@pytest.mark.parametrize("index", (0, 2, 3))
@pytest.mark.parametrize("level", (1, 2))
def test_native_observer_reports_current_rule_once(monkeypatch, index, level):
    from mrta_baselines import wag_vns as wag
    from mrta_reference.scheduler import NativeReferenceEvaluator
    solution,directions=_random_solution(random.Random(991+index),index)
    calls=[];kernel=wag._priority_arrays;observed=[]
    def counted(*a,**k):calls.append(1);return kernel(*a,**k)
    monkeypatch.setattr(wag,'_priority_arrays',counted)
    result=NativeReferenceEvaluator(deadlock_observer=lambda *args:observed.append(args[-1]))(
        solution,FAST,orientations=directions if level==1 else None)
    assert calls==[1]
    assert bool(observed)==(result.status is ScheduleStatus.DEADLOCK)
    if result.feasible:assert result.cmax==max(result.robot_completion)


def _assert_schedule_equivalent(slow: ScheduleResult, optimized: ScheduleResult, config=FAST) -> None:
    assert slow.status is optimized.status
    assert slow.directions == optimized.directions
    assert slow.wait_for_graph == optimized.wait_for_graph
    assert slow.diagnostics == optimized.diagnostics
    if slow.cmax is None:
        assert optimized.cmax is None
    else:
        assert slow.cmax == pytest.approx(optimized.cmax)
    assert slow.robot_completion == pytest.approx(optimized.robot_completion)
    assert len(slow.operations) == len(optimized.operations)
    for left, right in zip(slow.operations, optimized.operations):
        assert left.robot_id == right.robot_id
        assert left.kind is right.kind
        assert left.start == pytest.approx(right.start)
        assert left.end == pytest.approx(right.end)
        assert left.start_time == pytest.approx(right.start_time)
        assert left.end_time == pytest.approx(right.end_time)
        assert left.sequence_index == right.sequence_index
        assert left.block_id == right.block_id
        assert left.operation_id == right.operation_id


def _move_templates(robot_id: int, points):
    operations = []
    cursor = 0.0
    for index, (start, end) in enumerate(zip(points, points[1:])):
        duration = math.dist(start, end)
        operations.append(
            Operation(
                f"R{robot_id}:{index}",
                robot_id,
                OperationKind.MOVE,
                cursor,
                cursor + duration,
                start,
                end,
                index,
            )
        )
        cursor += duration
    return tuple(operations)


def _oracle_cases():
    return (
        {
            0: _move_templates(0, ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0))),
            2: _move_templates(2, ((0.0, 6.0), (1.0, 6.0), (2.0, 6.0))),
        },
        {
            0: _move_templates(0, ((2.0, 6.0), (2.0, 1.0), (4.0, 6.0), (3.0, 4.0))),
            2: _move_templates(2, ((1.0, 4.0), (5.0, 4.0), (1.0, 1.0), (2.0, 4.0))),
        },
        {
            0: _move_templates(0, ((4.0, 2.0), (4.0, 5.0), (1.0, 0.0), (6.0, 3.0))),
            2: _move_templates(2, ((0.0, 2.0), (0.0, 0.0), (3.0, 3.0), (0.0, 4.0))),
        },
        {
            0: _move_templates(0, ((5.0, 0.0), (3.0, 4.0), (1.0, 1.0), (1.0, 0.0))),
            2: _move_templates(2, ((4.0, 1.0), (5.0, 0.0), (3.0, 0.0), (1.0, 0.0))),
        },
    )


def test_expired_filter_closed_boundary_and_epsilon_edges() -> None:
    ready = 10.0
    epsilon = FAST.numeric_epsilon

    def fixed(name, end):
        return Operation(name, 1, OperationKind.WAIT, end - 1.0, end, (1.0, 1.0), (1.0, 1.0), 0)

    rows = (
        fixed("equal", ready),
        fixed("minus-half-eps", ready - 0.5 * epsilon),
        fixed("plus-eps", ready + epsilon),
        fixed("expired", ready - 100.0 * epsilon),
        Operation("zero-at-ready", 1, OperationKind.WAIT, ready, ready, (1.0, 1.0), (1.0, 1.0), 0),
    )
    relevant = relevant_fixed_operations(rows, 0, ready, FAST)
    assert {item.operation_id for item in relevant} == {
        "equal",
        "minus-half-eps",
        "plus-eps",
        "zero-at-ready",
    }


def test_interval_sweep_matches_legacy_for_nested_touching_and_random_cases() -> None:
    rng = random.Random(20260928)
    for case in range(500):
        robot = rng.randrange(4)
        ready = rng.uniform(0.0, 10.0)
        duration = rng.choice((0.0, rng.uniform(0.01, 5.0)))
        start = (rng.uniform(0.0, 20.0), rng.uniform(0.0, 12.0))
        end = start if duration == 0.0 else (rng.uniform(0.0, 20.0), rng.uniform(0.0, 12.0))
        template = Operation(f"candidate-{case}", robot, OperationKind.MOVE, 0.0, duration, start, end, 0)
        fixed = []
        for index in range(rng.randrange(0, 12)):
            other = rng.randrange(4)
            begin = rng.uniform(0.0, 15.0)
            fixed_duration = rng.choice((0.0, rng.uniform(0.01, 5.0)))
            point_a = (rng.uniform(0.0, 20.0), rng.uniform(0.0, 12.0))
            point_b = point_a if fixed_duration == 0.0 else (rng.uniform(0.0, 20.0), rng.uniform(0.0, 12.0))
            fixed.append(Operation(f"fixed-{case}-{index}", other, OperationKind.MOVE, begin, begin + fixed_duration, point_a, point_b, index))
        slow = earliest_safe_start_slow(template, ready, fixed, FAST)
        relevant = relevant_fixed_operations(fixed, robot, ready, FAST)
        optimized = earliest_safe_start_optimized(template, ready, relevant, FAST)
        if math.isfinite(slow[0]):
            assert optimized[0] == pytest.approx(slow[0])
        else:
            assert math.isinf(optimized[0])
        assert optimized[1:] == slow[1:]


def test_interval_sweep_explicit_nested_touching_identical_and_infinite(monkeypatch) -> None:
    template = Operation(
        "candidate", 0, OperationKind.MOVE, 0.0, 1.0, (0.0, 0.0), (1.0, 0.0), 0
    )
    fixed = tuple(
        Operation(
            name,
            1,
            OperationKind.WAIT,
            0.0,
            20.0,
            (10.0, 10.0),
            (10.0, 10.0),
            index,
        )
        for index, name in enumerate(("outer", "nested", "chain", "identical"))
    )
    intervals = {
        "outer": ((0.0, 2.0),),
        "nested": ((0.0, 1.0),),
        "chain": ((1.5, 4.0),),
        "identical": ((1.5, 4.0),),
    }

    def projected(*args):
        operation = args[4]
        return intervals[operation.operation_id]

    monkeypatch.setattr(scheduler_module, "forbidden_start_intervals", projected)
    slow = earliest_safe_start_slow(template, 0.0, fixed, FAST)
    optimized = earliest_safe_start_optimized(template, 0.0, fixed, FAST)
    assert slow == optimized
    assert slow[0] > 4.0
    assert slow[1] == (1,)
    assert slow[2] == ("chain", "identical", "nested", "outer")

    monkeypatch.setattr(
        scheduler_module,
        "forbidden_start_intervals",
        lambda *args: ((0.0, math.inf),),
    )
    slow_infinite = earliest_safe_start_slow(template, 0.0, fixed[:1], FAST)
    optimized_infinite = earliest_safe_start_optimized(
        template, 0.0, fixed[:1], FAST
    )
    assert slow_infinite == optimized_infinite
    assert math.isinf(slow_infinite[0])


def test_remaining_processing_suffix_excludes_move_and_matches_legacy_sum() -> None:
    templates = {robot: () for robot in range(4)}
    templates[0] = (
        Operation("setup", 0, OperationKind.SETUP, 0.0, 2.0, (0.0, 0.0), (0.0, 0.0), 0),
        Operation("move", 0, OperationKind.MOVE, 2.0, 7.0, (0.0, 0.0), (5.0, 0.0), 1),
        Operation("weld", 0, OperationKind.WELD, 7.0, 10.0, (5.0, 0.0), (8.0, 0.0), 2),
        Operation("post", 0, OperationKind.POST, 10.0, 14.0, (8.0, 0.0), (8.0, 0.0), 3),
    )
    suffix = _remaining_processing_suffix(templates)[0]
    assert suffix == pytest.approx((9.0, 7.0, 7.0, 4.0, 0.0))


@pytest.mark.parametrize("templates", _oracle_cases())
def test_phase2a_e1_e4_template_differential(templates) -> None:
    slow = reference_schedule_from_templates_slow(templates, FAST)
    optimized = reference_schedule_from_templates_optimized(templates, FAST)
    _assert_schedule_equivalent(slow, optimized)


def test_deadlock_infeasible_and_numeric_failure_differential(monkeypatch) -> None:
    parents = (
        ParentWeld("left-to-right", (1.0, 8.0), (9.0, 8.0)),
        ParentWeld("right-to-left", (10.0, 8.0), (2.0, 8.0)),
    )
    solution = canonicalize(
        parents,
        tuple(SplitPattern(parent.parent_id, SplitKind.WHOLE) for parent in parents),
        {0: ("left-to-right::whole",), 1: ("right-to-left::whole",)},
        FAST,
    )
    slow = reference_schedule_slow(solution, FAST, orientations={0: (0,), 1: (0,)})
    optimized = reference_schedule_optimized(solution, FAST, orientations={0: (0,), 1: (0,)})
    assert slow.status is ScheduleStatus.DEADLOCK
    _assert_schedule_equivalent(slow, optimized)
    assert slow.wait_for_graph
    assert any("blocked by" in item for item in slow.diagnostics)

    bad = {0: (Operation("bad", 1, OperationKind.WAIT, 0.0, 1.0, (0.0, 0.0), (0.0, 0.0), 0),)}
    _assert_schedule_equivalent(
        reference_schedule_from_templates_slow(bad, FAST),
        reference_schedule_from_templates_optimized(bad, FAST),
    )

    valid = {0: _move_templates(0, ((0.0, 0.0), (1.0, 0.0)))}

    def explode(*args, **kwargs):
        raise OverflowError("forced numeric differential")

    monkeypatch.setattr(scheduler_module, "earliest_safe_start_slow", explode)
    slow_numeric = reference_schedule_from_templates_slow(valid, FAST)
    monkeypatch.setattr(scheduler_module, "earliest_safe_start_optimized", explode)
    optimized_numeric = reference_schedule_from_templates_optimized(valid, FAST)
    assert slow_numeric.status is ScheduleStatus.NUMERIC_FAILURE
    _assert_schedule_equivalent(slow_numeric, optimized_numeric)


def _random_solution(rng: random.Random, case: int):
    count = rng.randrange(0, 7)
    parents = []
    patterns = []
    routes = {robot: [] for robot in range(4)}
    for index in range(count):
        y = rng.choice((2.0, 6.0, 10.0))
        x = rng.uniform(0.5, 18.5)
        parent = ParentWeld(f"c{case}-p{index}", (x, y), (x + rng.uniform(0.2, 1.0), y))
        parents.append(parent)
        patterns.append(SplitPattern(parent.parent_id, SplitKind.WHOLE))
    provisional = canonicalize(parents, patterns, {robot: () for robot in range(4)} if not parents else {0: ()}, FAST) if not parents else None
    if parents:
        for parent in parents:
            block_id = f"{parent.parent_id}::whole"
            eligible = [robot for robot in range(4) if (robot < 2 and parent.start[1] >= FAST.by[0]) or (robot >= 2 and parent.start[1] <= FAST.by[1])]
            routes[rng.choice(eligible)].append(block_id)
        for route in routes.values():
            rng.shuffle(route)
        provisional = canonicalize(parents, patterns, routes, FAST)
    directions = {
        robot: tuple(rng.randrange(2) for _ in route.block_ids)
        for robot, route in enumerate(provisional.routes)
    }
    return provisional, directions


def test_hundreds_of_deterministic_random_solution_differentials() -> None:
    rng = random.Random(73013)
    for case in range(300):
        solution, directions = _random_solution(rng, case)
        _assert_schedule_equivalent(
            reference_schedule_slow(solution, FAST, orientations=directions),
            reference_schedule_optimized(solution, FAST, orientations=directions),
        )
        from mrta_baselines.wag_vns import priority_schedule
        baseline = priority_schedule(solution, FAST, tuple(directions[r] for r in range(4)))
        formal = scheduler_module.native_schedule(solution, FAST, orientations=directions)
        _assert_schedule_equivalent(baseline, formal)


@pytest.mark.parametrize("index", range(4))
def test_generic_e1_e4_template_timing_and_certificate(index):
    from mrta_reference.certifier import certify_template_schedule
    templates=_oracle_cases()[index]
    actual=reference_schedule_from_templates_optimized(templates,FAST)
    expected=reference_schedule_from_templates_slow(templates,FAST)
    _assert_schedule_equivalent(expected,actual)
    if actual.feasible:assert certify_template_schedule(templates,actual,FAST).certified


def test_generic_dispatch_failure_states_remain_distinct(monkeypatch):
    blocked=reference_schedule_from_templates_optimized(_oracle_cases()[2],FAST)
    assert blocked.status is ScheduleStatus.DEADLOCK and blocked.cmax is None
    def broken(*a,**k):raise ArithmeticError('numeric fixture')
    monkeypatch.setattr(scheduler_module,'earliest_safe_start_optimized',broken)
    failed=reference_schedule_from_templates_optimized(_oracle_cases()[0],FAST)
    assert failed.status is ScheduleStatus.NUMERIC_FAILURE and failed.cmax is None


def test_generic_dispatch_is_deterministic_without_alternative_search():
    for templates in _oracle_cases():
        first=reference_schedule_from_templates_optimized(templates,FAST)
        second=reference_schedule_from_templates_optimized(templates,FAST)
        assert first.canonical_json()==second.canonical_json()


def _known_recoverable_large_case():
    import json
    from pathlib import Path
    from mrta_reference.model import CanonicalSolution

    corpus = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "data"
            / "development"
            / "f4_deadlock_stress_corpus.json"
        ).read_text(encoding="utf-8")
    )
    entry = next(
        row
        for row in corpus["entries"]
        if row["identity"]
        == "328926b7612633797dbe0ae62b62964bbf0a6765b1ef0d6147305b07a0ec6511"
    )
    payload = entry["canonical_solution"]
    solution = CanonicalSolution(
        tuple(ParentWeld(row[0], tuple(row[1]), tuple(row[2])) for row in payload["parents"]),
        tuple(
            SplitPattern(row[0], SplitKind(row[1]), row[2], row[3], row[4])
            for row in payload["patterns"]
        ),
        tuple(Route(row[0], tuple(row[1])) for row in payload["routes"]),
    )
    values = dict(entry["scientific_config"])
    values["workspace_x"] = tuple(values["workspace_x"])
    values["workspace_y"] = tuple(values["workspace_y"])
    config = ScientificConfig(**values)
    directions = tuple(tuple(row) for row in entry["directions"])
    routes = scheduler_module.build_robot_routes(
        solution, config, {robot: directions[robot] for robot in range(4)}
    )
    templates = {
        route.robot_id: scheduler_module.build_operation_templates(route, config)
        for route in routes
    }
    baseline = scheduler_module._optimized_dispatch_outcome(
        templates, config, directions=directions, collect_trace=True
    )
    return solution, config, directions, templates, baseline


def test_dispatch_rollout_trace_is_deterministic_and_snapshot_matches_root_replay():
    from mrta_reference.dispatch_recovery import ForcedDispatchDecision

    templates = _oracle_cases()[2]
    first = scheduler_module._optimized_dispatch_outcome(
        templates, FAST, collect_trace=True
    )
    second = scheduler_module._optimized_dispatch_outcome(
        templates, FAST, collect_trace=True
    )
    assert first.trace == second.trace
    point = first.trace.branch_points[-1]
    decision = ForcedDispatchDecision(
        point.state.identity, point.ordered_choices[1].identity
    )
    snapshot = scheduler_module._optimized_dispatch_outcome(
        templates,
        FAST,
        initial_state=point.state,
        forced_decisions=(decision,),
        collect_trace=True,
    )
    root = scheduler_module._optimized_dispatch_outcome(
        templates, FAST, forced_decisions=(decision,), collect_trace=True
    )
    assert snapshot.result.canonical_json() == root.result.canonical_json()
    assert snapshot.trace.terminal_depth == root.trace.terminal_depth


def test_complete_rollout_engine_reaches_a_404_template_terminal_state():
    points = ((0.0, 10.0), (10.0, 10.0), (0.0, 2.0), (10.0, 2.0))
    templates = {
        robot: tuple(
            Operation(
                f"R{robot}:{index}",
                robot,
                OperationKind.SETUP,
                float(index),
                float(index + 1),
                points[robot],
                points[robot],
                index,
            )
            for index in range(101)
        )
        for robot in range(4)
    }
    outcome = scheduler_module._optimized_dispatch_outcome(
        templates, FAST, collect_trace=True
    )
    assert sum(len(rows) for rows in templates.values()) == 404
    assert outcome.result.status is ScheduleStatus.FEASIBLE
    assert outcome.trace.terminal_depth == 404


def test_generic_dispatch_trace_contains_only_chosen_rule_branches():
    outcome=scheduler_module._optimized_dispatch_outcome(_oracle_cases()[2],FAST,collect_trace=True)
    assert all(point.chosen_choice_rank==0 for point in outcome.trace.branch_points)
    assert outcome.trace.terminal_depth==sum(outcome.terminal_state.next_index)
    assert outcome.result.status is ScheduleStatus.DEADLOCK


def test_large_generic_dispatch_keeps_selected_rule_result():
    _,config,directions,templates,baseline=_known_recoverable_large_case()
    result=reference_schedule_from_templates_optimized(templates,config,directions=directions)
    _assert_schedule_equivalent(baseline.result,result,config)


def test_prepared_generic_dispatch_matches_direct_baseline():
    _,config,directions,templates,baseline=_known_recoverable_large_case()
    prepared=scheduler_module.prepare_dispatch_problem(templates,config,directions=directions)
    actual=scheduler_module._prepared_dispatch_outcome(prepared,collect_trace=True)
    assert actual.result==baseline.result and actual.trace==baseline.trace


def test_prepared_branch_index_snapshots_are_isolated_and_replay_identically():
    from mrta_reference.dispatch_recovery import ForcedDispatchDecision

    _, config, directions, templates, _ = _known_recoverable_large_case()
    prepared = scheduler_module.prepare_dispatch_problem(
        templates, config, directions=directions
    )
    baseline = scheduler_module._prepared_dispatch_outcome(prepared, collect_trace=True)
    point = baseline.trace.branch_points[-1]
    decision = ForcedDispatchDecision(
        point.state.identity, point.ordered_choices[1].identity
    )
    first = scheduler_module._prepared_dispatch_outcome(
        prepared,
        initial_state=point.state,
        forced_decisions=(decision,),
        collect_trace=True,
    )
    cache_snapshot = {
        key: tuple(tuple(items) for items in value.operations)
        for key, value in prepared.fixed_index_snapshots.items()
    }
    second = scheduler_module._prepared_dispatch_outcome(
        prepared,
        initial_state=point.state,
        forced_decisions=(decision,),
        collect_trace=True,
    )
    assert first == second
    assert cache_snapshot == {
        key: tuple(tuple(items) for items in value.operations)
        for key, value in prepared.fixed_index_snapshots.items()
    }


def test_native_profile_does_not_change_scientific_result():
    solution,directions=_random_solution(random.Random(493),0)
    profile=scheduler_module.SchedulerProfile()
    first=scheduler_module.native_schedule(solution,FAST,orientations=directions)
    second=scheduler_module.native_schedule(solution,FAST,orientations=directions,profile=profile)
    assert first==second and profile.total_time>0
    assert profile.number_of_operations==len(second.operations)


def test_current_native_policy_is_identified_explicitly(monkeypatch):
    from mrta_reference.scope import ACTIVE_FORMAL_SCOPE,NATIVE_PRIORITY_POLICY_ID
    solution,directions=_random_solution(random.Random(732),1)
    result=scheduler_module.native_schedule(solution,FAST,orientations=directions)
    assert ACTIVE_FORMAL_SCOPE.reference_scheduler_policy_id==NATIVE_PRIORITY_POLICY_ID
    assert result.reference_policy_id.startswith('NATIVE_PRIORITY_')


def test_y_split_empty_route_wait_and_same_rail_boundary_differentials() -> None:
    cases = []
    mandatory = ParentWeld("mandatory", (2.0, 5.0), (2.0, 7.0))
    mandatory_pattern = generate_y_split_patterns(mandatory, FAST)[0]
    cases.append(
        canonicalize(
            (mandatory,),
            (mandatory_pattern,),
            {0: ("mandatory::1",), 2: ("mandatory::0",)},
            FAST,
        )
    )
    optional = ParentWeld("optional", (0.0, 6.0), (4.0, 6.0))
    optional_pattern = generate_y_split_patterns(optional, FAST)[0]
    cases.append(
        canonicalize(
            (optional,),
            (optional_pattern,),
            {0: ("optional::0",), 3: ("optional::1",)},
            FAST,
        )
    )
    for solution in cases:
        directions = {robot: tuple(0 for _ in route.block_ids) for robot, route in enumerate(solution.routes)}
        _assert_schedule_equivalent(
            reference_schedule_slow(solution, FAST, orientations=directions),
            reference_schedule_optimized(solution, FAST, orientations=directions),
        )
        baseline = reference_schedule_optimized(solution, FAST, orientations=directions)
        if baseline.feasible:
            _assert_native_matches_legacy_arrays(solution, directions)

    touching = {
        0: _move_templates(0, ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0))),
        1: _move_templates(1, ((2.5, 0.0), (1.5, 0.0), (3.0, 0.0))),
    }
    _assert_schedule_equivalent(
        reference_schedule_from_templates_slow(touching, FAST),
        reference_schedule_from_templates_optimized(touching, FAST),
    )


def test_phase2a_m1_m7_solution_differentials() -> None:
    rows = []

    def whole(parents, routes, directions):
        solution = canonicalize(
            parents,
            tuple(
                SplitPattern(parent.parent_id, SplitKind.WHOLE)
                for parent in parents
            ),
            routes,
            FAST,
        )
        rows.append((solution, directions))

    m1 = (ParentWeld("m1", (1.0, 2.0), (3.0, 2.0)),)
    whole(m1, {2: ("m1::whole",)}, {2: (0,)})

    assignment = (
        ParentWeld("left", (1.0, 2.0), (2.0, 2.0)),
        ParentWeld("right", (9.0, 2.0), (10.0, 2.0)),
    )
    whole(
        assignment,
        {2: ("left::whole",), 3: ("right::whole",)},
        {2: (0,), 3: (0,)},
    )
    whole(
        assignment,
        {2: ("left::whole", "right::whole")},
        {2: (0, 0)},
    )

    route = (
        ParentWeld("a", (1.0, 2.0), (2.0, 2.0)),
        ParentWeld("b", (5.0, 2.0), (4.0, 2.0)),
        ParentWeld("c", (9.0, 2.0), (10.0, 2.0)),
    )
    whole(
        route,
        {2: ("a::whole", "b::whole", "c::whole")},
        {2: (0, 1, 0)},
    )
    whole(
        route,
        {2: ("a::whole", "c::whole", "b::whole")},
        {2: (0, 0, 1)},
    )
    whole(
        route[:2],
        {2: ("a::whole", "b::whole")},
        {2: (0, 0)},
    )
    whole(
        route[:2],
        {2: ("a::whole", "b::whole")},
        {2: (0, 1)},
    )

    optional = ParentWeld("optional-m5", (0.0, 6.0), (4.0, 6.0))
    whole(
        (optional,),
        {0: ("optional-m5::whole",)},
        {0: (0,)},
    )
    optional_pattern = generate_y_split_patterns(optional, FAST)[0]
    optional_solution = canonicalize(
        (optional,),
        (optional_pattern,),
        {0: ("optional-m5::0",), 1: ("optional-m5::1",)},
        FAST,
    )
    rows.append((optional_solution, {0: (0,), 1: (0,)}))

    mandatory = ParentWeld("mandatory-m7", (1.0, 5.0), (1.0, 7.0))
    mandatory_pattern = generate_y_split_patterns(mandatory, FAST)[0]
    mandatory_solution = canonicalize(
        (mandatory,),
        (mandatory_pattern,),
        {0: ("mandatory-m7::1",), 2: ("mandatory-m7::0",)},
        FAST,
    )
    rows.append((mandatory_solution, {0: (0,), 2: (0,)}))

    for solution, directions in rows:
        _assert_schedule_equivalent(
            reference_schedule_slow(solution, FAST, orientations=directions),
            reference_schedule_optimized(solution, FAST, orientations=directions),
        )
        baseline = reference_schedule_optimized(solution, FAST, orientations=directions)
        if baseline.feasible:
            _assert_native_matches_legacy_arrays(solution, directions)

    _assert_schedule_equivalent(
        reference_schedule_from_templates_slow(_oracle_cases()[1], FAST),
        reference_schedule_from_templates_optimized(_oracle_cases()[1], FAST),
    )


def test_fixed_budget_search_trajectory_is_identical() -> None:
    parents = (
        ParentWeld("optional", (0.0, 6.0), (4.0, 6.0)),
        ParentWeld("lower-a", (1.0, 2.0), (3.0, 2.0)),
        ParentWeld("lower-b", (8.0, 2.0), (10.0, 2.0)),
    )
    search_config = SearchConfig(m=42, kdp=6, kref=2, max_iterations=12, time_limit=None)
    slow = run_bounded_sa_oi(parents, FAST, search_config, seed=123, reference_evaluator=reference_schedule_slow)
    optimized = run_bounded_sa_oi(parents, FAST, search_config, seed=123, reference_evaluator=reference_schedule_optimized)
    assert slow.status is optimized.status
    assert slow.best_solution.canonical_hash == optimized.best_solution.canonical_hash
    assert slow.best_directions == optimized.best_directions
    assert slow.best_schedule.cmax == pytest.approx(optimized.best_schedule.cmax)
    assert slow.stats.reference_status_sequence == optimized.stats.reference_status_sequence
    assert slow.stats.proposal_trajectory == optimized.stats.proposal_trajectory
    assert slow.stats.best_improvement_cmax == optimized.stats.best_improvement_cmax


def test_method_independent_sampler_is_deterministic_canonical_and_search_free(
    monkeypatch,
) -> None:
    profiler=sys.modules[__name__]

    def forbidden(*args, **kwargs):
        raise AssertionError("a search heuristic was called by the direct sampler")

    monkeypatch.setattr(profiler, "run_bounded_sa_oi", forbidden)
    monkeypatch.setattr(profiler, "optimize_directions_with_initial_feasibility", forbidden)
    monkeypatch.setattr(profiler, "_construct", forbidden)
    monkeypatch.setattr(profiler, "_patterns", forbidden)
    parents = profiler.development_family("handover_heavy", 20)
    sequences = []
    for _ in range(2):
        sequence = []
        for ordinal in range(8):
            sampled = profiler.sample_method_independent_solution(
                parents,
                FAST,
                master_seed=20260929,
                family="handover_heavy",
                size=20,
                sample_ordinal=ordinal,
            )
            solution, directions, metadata = sampled
            assert canonicalize(
                solution.parents, solution.patterns, solution.routes, FAST
            ).canonical_json == solution.canonical_json
            assert tuple(len(row) for row in directions) == tuple(
                len(route.block_ids) for route in solution.routes
            )
            assert metadata["sampler_policy_id"] == "METHOD_INDEPENDENT_DIRECT_SAMPLER_V1"
            sequence.append((solution.canonical_json, directions, metadata))
        sequences.append(sequence)
    assert sequences[0] == sequences[1]


def test_method_independent_pattern_sampling_selects_kind_before_y_candidate() -> None:
    profiler=sys.modules[__name__]

    parent = ParentWeld("optional-many-y", (1.0, 5.5), (9.0, 10.0))

    class RecordingRng:
        def __init__(self):
            self.calls = []

        def randrange(self, stop):
            self.calls.append(("kind", stop))
            return 1

        def choice(self, values):
            self.calls.append(("candidate", len(values)))
            return values[-1]

    rng = RecordingRng()
    pattern = profiler._sample_formal_pattern(parent, FAST, rng)
    assert pattern.kind is SplitKind.Y_SPLIT
    assert rng.calls[0] == ("kind", 2)
    assert rng.calls[1][0] == "candidate"
    assert rng.calls[1][1] >= 2


def test_method_independent_identity_dedup_and_json_round_trip_are_stable() -> None:
    profiler=sys.modules[__name__]

    parents = profiler.development_family("load_skew", 20)
    solution, directions, metadata = profiler.sample_method_independent_solution(
        parents,
        FAST,
        master_seed=20260929,
        family="load_skew",
        size=20,
        sample_ordinal=3,
    )
    first = profiler._direct_state_exact_key(solution, directions, FAST)
    second = profiler._direct_state_exact_key(solution, directions, FAST)
    assert first == second
    baseline = reference_schedule_optimized(
        solution, FAST, orientations={robot: directions[robot] for robot in range(4)}
    )
    entry = profiler._direct_corpus_entry(
        solution, directions, FAST, metadata, baseline
    )
    import json

    restored = json.loads(json.dumps(entry, sort_keys=True, allow_nan=False))
    assert restored == entry
    assert profiler._solution_from_payload(restored["canonical_solution"]).canonical_json == solution.canonical_json


@pytest.mark.parametrize(
    ("status", "expected"),
    (
        (ScheduleStatus.DEADLOCK, True),
        (ScheduleStatus.FEASIBLE, False),
        (ScheduleStatus.INFEASIBLE, False),
        (ScheduleStatus.NUMERIC_FAILURE, False),
    ),
)
def test_method_independent_corpus_accepts_only_baseline_deadlock(status, expected) -> None:
    profiler=sys.modules[__name__]

    assert profiler._baseline_status_is_collectible(status) is expected


def test_native_scope_has_no_alternative_dispatch_budget():
    from dataclasses import fields
    from mrta_reference.scope import FormalScope
    assert not any('budget' in field.name or 'recovery' in field.name or 'discrepanc' in field.name
                   for field in fields(FormalScope))


# Pure fixtures retained from the retired profiling driver.
import hashlib,json,sys
from dataclasses import asdict
from mrta_reference.model import CanonicalSolution
from mrta_reference.geometry import blocks_for_pattern,whole_eligible_rails
from mrta_search.direction import optimize_directions_with_initial_feasibility
from mrta_search.initialization import _construct,_patterns
METHOD_INDEPENDENT_SAMPLER_POLICY_ID="METHOD_INDEPENDENT_DIRECT_SAMPLER_V1"
def _solution_from_payload(payload: dict[str, object]) -> CanonicalSolution:
    parents = tuple(ParentWeld(row[0], tuple(row[1]), tuple(row[2])) for row in payload["parents"])
    patterns = tuple(
        SplitPattern(row[0], SplitKind(row[1]), row[2], row[3], row[4])
        for row in payload["patterns"]
    )
    routes = tuple(Route(row[0], tuple(row[1])) for row in payload["routes"])
    solution = CanonicalSolution(parents, patterns, routes)
    if solution.canonical_payload() != payload:
        raise RuntimeError("corpus solution did not round-trip canonically")
    return solution

def detect_local_plateaus(
    entries: list[dict[str, object]],
    budgets: tuple[int, ...],
    *,
    tolerance: float = 1.0e-9,
) -> list[int]:
    candidates = []
    available = set(budgets)
    for budget in budgets:
        if 2 * budget not in available or 4 * budget not in available:
            continue
        stable = True
        for entry in entries:
            rows = [entry["replays"][str(value)] for value in (budget, 2 * budget, 4 * budget)]
            if len({row["status"] for row in rows}) != 1:
                stable = False
                break
            if rows[0]["status"] == ScheduleStatus.FEASIBLE.value:
                if not all(row["certified"] for row in rows):
                    stable = False
                    break
                if max(row["Cmax"] for row in rows) - min(row["Cmax"] for row in rows) > tolerance:
                    stable = False
                    break
        if stable:
            candidates.append(budget)
    return candidates

def _rail_x(local: int, total: int) -> float:
    left_count = (total + 1) // 2
    right_count = total // 2
    if local % 2 == 0:
        return 0.7 + 8.0 * (local // 2) / max(1, left_count - 1)
    return 19.2 - 8.0 * (local // 2) / max(1, right_count - 1)

def development_family(name: str, count: int) -> tuple[ParentWeld, ...]:
    parents = []
    per_rail = (count + 1) // 2
    left_count = (per_rail + 1) // 2
    right_count = per_rail // 2
    upper_seen = 0
    lower_seen = 0
    for index in range(count):
        rail_index = index // 2
        upper = index % 2 == 0
        if rail_index % 2 == 0:
            local = rail_index // 2
            x = 0.7 + 8.0 * local / max(1, left_count - 1)
        else:
            local = rail_index // 2
            x = 19.2 - 8.0 * local / max(1, right_count - 1)
        if name == "load_skew":
            upper = index % 4 != 3
            local = upper_seen if upper else lower_seen
            total = count - count // 4 if upper else count // 4
            x = _rail_x(local, total)
            upper_seen += int(upper)
            lower_seen += int(not upper)
            start = (x, 9.0 if upper else 3.0)
            end = (x, 10.0 if upper else 2.0)
        elif name == "spatial_cluster":
            x = 0.7 + (x - 0.7) * 0.25 if rail_index % 2 == 0 else 19.2 - (19.2 - x) * 0.25
            start = (x, 9.0 if upper else 3.0)
            end = (x, 9.25 if upper else 2.75)
        elif name == "handover_heavy":
            local = index // 4
            groups = (count + 3) // 4
            offset = 7.0 * local / max(1, groups - 1)
            x = {
                0: 0.7 + offset,
                1: 19.2 - offset,
                2: 1.3 + offset,
                3: 18.6 - offset,
            }[index % 4]
            start, end = (x, 5.8), (x, 6.2)
        elif name == "interference_stress":
            start = (x, 6.3 if upper else 5.0)
            end = (x, 7.0 if upper else 5.7)
        else:
            raise ValueError(f"unknown development family: {name}")
        parents.append(ParentWeld(f"{name}-{index:03d}", start, end))
    return tuple(parents)

def _direct_sampling_seed(
    master_seed: int, family: str, size: int, sample_ordinal: int
) -> int:
    payload = json.dumps(
        {
            "family": family,
            "master_seed": master_seed,
            "policy": METHOD_INDEPENDENT_SAMPLER_POLICY_ID,
            "sample_ordinal": sample_ordinal,
            "size": size,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")

def _sample_formal_pattern(
    parent: ParentWeld, config: ScientificConfig, rng: random.Random
) -> SplitPattern:
    """Sample pattern kind first so Y candidate multiplicity cannot bias the kind."""
    y_patterns = tuple(
        pattern
        for pattern in generate_y_split_patterns(parent, config)
        if all(
            any(robot_is_eligible(block, robot, config) for robot in range(4))
            for block in blocks_for_pattern(parent, pattern, config)
        )
    )
    whole_eligible = bool(whole_eligible_rails(parent.start, parent.end, config))
    if not whole_eligible:
        if not y_patterns:
            raise ValueError(f"{parent.parent_id}: mandatory Y has no legal candidate")
        return rng.choice(y_patterns)
    if not y_patterns or rng.randrange(2) == 0:
        return SplitPattern(parent.parent_id, SplitKind.WHOLE)
    return rng.choice(y_patterns)

def sample_method_independent_solution(
    parents: tuple[ParentWeld, ...],
    config: ScientificConfig,
    *,
    master_seed: int,
    family: str,
    size: int,
    sample_ordinal: int,
) -> tuple[CanonicalSolution, tuple[tuple[int, ...], ...], dict[str, object]]:
    """Directly sample the formal structural domain without a search heuristic."""
    sampling_seed = _direct_sampling_seed(master_seed, family, size, sample_ordinal)
    rng = random.Random(sampling_seed)
    ordered_parents = tuple(sorted(parents, key=lambda parent: parent.parent_id))
    for structural_draw in range(1, 4097):
        patterns = tuple(
            _sample_formal_pattern(parent, config, rng) for parent in ordered_parents
        )
        blocks = sorted(
            (
                block
                for parent, pattern in zip(ordered_parents, patterns)
                for block in blocks_for_pattern(parent, pattern, config)
            ),
            key=lambda block: block.block_id,
        )
        assigned = [[] for _ in range(4)]
        for block in blocks:
            eligible = tuple(
                robot for robot in range(4) if robot_is_eligible(block, robot, config)
            )
            if not eligible:
                raise ValueError(f"{block.block_id}: no formally eligible robot")
            assigned[rng.choice(eligible)].append(block.block_id)
        for block_ids in assigned:
            block_ids.sort()
            rng.shuffle(block_ids)
        routes = tuple(Route(robot, tuple(assigned[robot])) for robot in range(4))
        try:
            solution = canonicalize(ordered_parents, patterns, routes, config)
        except ValueError:
            # Mandatory-Y children that become adjacent on one robot are not a
            # canonical formal solution. Rejection sampling preserves the
            # direct uniform draws while returning only structural-domain rows.
            continue
        directions = tuple(
            tuple(rng.randrange(2) for _ in route.block_ids)
            for route in solution.routes
        )
        metadata = {
            "sampler_policy_id": METHOD_INDEPENDENT_SAMPLER_POLICY_ID,
            "master_seed": master_seed,
            "stratum": {"family": family, "N": size},
            "sample_ordinal": sample_ordinal,
            "sampling_seed": sampling_seed,
            "structural_draws": structural_draw,
        }
        return solution, directions, metadata
    raise RuntimeError("direct sampler exceeded 4096 deterministic structural draws")

def _direct_state_exact_key(
    solution: CanonicalSolution,
    directions: tuple[tuple[int, ...], ...],
    config: ScientificConfig,
) -> str:
    return json.dumps(
        {
            "canonical_solution_hash": solution.canonical_hash,
            "directions": directions,
            "scientific_config_hash": config.scientific_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

def _direct_corpus_entry(
    solution: CanonicalSolution,
    directions: tuple[tuple[int, ...], ...],
    config: ScientificConfig,
    metadata: dict[str, object],
    baseline,
) -> dict[str, object]:
    exact_key = _direct_state_exact_key(solution, directions, config)
    return {
        "identity": hashlib.sha256(exact_key.encode("utf-8")).hexdigest(),
        "canonical_solution_hash": solution.canonical_hash,
        "canonical_solution": solution.canonical_payload(),
        "directions": [list(row) for row in directions],
        "scientific_config_hash": config.scientific_hash,
        "scientific_config": json.loads(json.dumps(asdict(config), allow_nan=False)),
        **metadata,
        "baseline": {
            "status": baseline.status.value,
            "source": baseline.source,
            "diagnostics": list(baseline.diagnostics),
            "wait_for_graph": [
                [robot, list(blockers)] for robot, blockers in baseline.wait_for_graph
            ],
            "canonical_schedule_hash": hashlib.sha256(
                baseline.canonical_json().encode("utf-8")
            ).hexdigest(),
        },
    }

def _baseline_status_is_collectible(status: ScheduleStatus) -> bool:
    return status is ScheduleStatus.DEADLOCK

def quality_fixture(name: str) -> tuple[tuple[ParentWeld, ...], int, int]:
    cases = {
        "Q1_assignment_trap": (
            (
                ParentWeld("p0", (11.14, 10.0), (12.54, 10.0)),
                ParentWeld("p1", (1.73, 10.0), (3.44, 10.0)),
                ParentWeld("p2", (3.70, 10.0), (4.88, 10.0)),
            ),
            7,
            1,
        ),
        "Q2_route_order_trap": (
            (
                ParentWeld("p0", (7.133, 8.048), (10.143, 11.5)),
                ParentWeld("p1", (10.03, 8.264), (10.365, 8.484)),
                ParentWeld("p2", (13.385, 9.169), (12.862, 9.463)),
                ParentWeld("p3", (12.928, 8.209), (13.724, 8.133)),
            ),
            43,
            8,
        ),
        "Q3_direction_trap": (
            (
                ParentWeld("u", (1.26, 6.33), (5.33, 6.21)),
                ParentWeld("l", (6.26, 5.68), (1.99, 5.79)),
            ),
            3,
            20,
        ),
        "Q4_optional_y_split_trap": (
            (ParentWeld("optional", (0.0, 6.0), (4.0, 6.0)),),
            0,
            10,
        ),
        "Q5_interference_wait_trap": (
            (
                ParentWeld("u", (1.26, 6.33), (5.33, 6.21)),
                ParentWeld("l", (6.26, 5.68), (1.99, 5.79)),
                ParentWeld("d", (2.31, 10.0), (2.59, 10.0)),
            ),
            37,
            12,
        ),
        "Q6_lns_basin_trap": (
            (
                ParentWeld("p0", (1.6988031761970745, 8.06251909281191), (2.507267666737879, 8.024513064718768)),
                ParentWeld("p1", (10.876415580121574, 3.0587891677034196), (11.955019966147066, 3.7709109070254483)),
                ParentWeld("p2", (16.84513432535822, 8.602342619881437), (15.951444969122434, 9.165047149162183)),
                ParentWeld("p3", (6.854207738122211, 1.5241986081119485), (5.40597202291001, 2.096412420693884)),
            ),
            1,
            4,
        ),
    }
    return cases[name]

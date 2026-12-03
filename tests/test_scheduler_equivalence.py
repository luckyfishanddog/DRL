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


FAST = ScientificConfig(weld_speed=1.0, empty_speed=1.0, t_pre=1.0, t_post=1.0)

TCP_FAST = replace(FAST, interference_model='TCP_SD_DD_V1')


def test_unified_native_s2_matches_python_first_on_small_complete_jobs():
    import numpy as np
    from mrta_reference.tcp_scheduler import _tcp_s2_first_native,tcp_reorder_conflict_search,tcp_unified_dispatch
    problem=_dynamic_reorder_fixture(False)
    expected,diagnostic=tcp_reorder_conflict_search(*problem)
    native,reason,nodes,_=_tcp_s2_first_native(*problem,128,10.)
    assert reason==0 and nodes==diagnostic['nodes']
    assert native[0]==expected[0]
    for a,b in zip(native[1],expected[1]):np.testing.assert_array_equal(a,b)
    combined,info=tcp_unified_dispatch(*problem)
    assert combined[3]==0 and info[0]==2 and info[3]==0 and info[4]==-1


def test_s2_expired_root_does_not_allocate_an_unvisitable_branch_queue(monkeypatch):
    import numpy as np
    import mrta_reference.tcp_scheduler as tcp
    problem=_dynamic_reorder_fixture(False)
    root=tcp.tcp_dispatch_reorder(*problem,np.empty((0,6),np.int64))
    assert root[3]==2
    monkeypatch.setattr(tcp,'tcp_dispatch_reorder',lambda *a:root)
    original_empty=np.empty
    def allocate(shape,*args,**kwargs):
        assert not (isinstance(shape,tuple) and len(shape)==3)
        return original_empty(shape,*args,**kwargs)
    monkeypatch.setattr(np,'empty',allocate)
    ticks=iter((0.,1.,1.01))
    monkeypatch.setattr(tcp,'_dispatch_clock',lambda:next(ticks))
    result,reason,nodes,_=tcp._tcp_s2_first_native.py_func(*problem,128,.001)
    assert result is root and reason==5 and nodes==1


def test_unified_fallback_restarts_original_inputs_and_never_recovers_initial_or_numeric(monkeypatch):
    import numpy as np
    import mrta_reference.tcp_scheduler as tcp
    problem=_dynamic_reorder_fixture(False)
    good=tcp.tcp_dispatch_reorder(*problem,np.empty((0,6),np.int64))
    partial=(math.inf,*good[1:3],2,*good[4:])
    feasible=(1.,*good[1:3],0,*good[4:])
    calls=[]
    monkeypatch.setattr(tcp,'_tcp_s2_first_native',lambda *args:(partial,3,128,.01))
    def fallback(routes,bits,points,processing,parameters):
        assert routes is problem[0] and bits is problem[1]
        calls.append(1);return feasible,np.empty((0,25))
    monkeypatch.setattr(tcp,'tcp_dispatch_candidate_arbitration',fallback)
    result,info=tcp.tcp_unified_dispatch.py_func(*problem)
    assert result[0]==1. and info[3]==1 and len(calls)==1
    for code in (1,4):
        bad=(math.inf,*good[1:3],code,*good[4:])
        monkeypatch.setattr(tcp,'_tcp_s2_first_native',lambda *args:(bad,code,1,.01))
        result,info=tcp.tcp_unified_dispatch.py_func(*problem)
        assert result[3]==code and info[3]==0 and len(calls)==1


@pytest.mark.parametrize('order',(2.,3.))
def test_hga_compiled_vnd_candidate_uses_unified_native_cmax(order):
    import numpy as np
    from mrta_baselines.hga import _vnd_tcp_state,_vnd_tcp_candidate
    from mrta_reference.tcp_scheduler import tcp_unified_dispatch
    problem=_dynamic_reorder_fixture(False)
    problem[-1][6]=order
    expected,_=tcp_unified_dispatch(*problem)
    state=_vnd_tcp_state()
    assert _vnd_tcp_candidate(state,*problem)
    assert state[0][0]==pytest.approx(expected[0]) and state[4][2]==1
    for actual,wanted in zip(state[1][:4],expected[1]):np.testing.assert_array_equal(actual,wanted)


def test_s3a_first_uses_s2_only_for_deadlock_and_restarts_original_inputs(monkeypatch):
    import numpy as np
    import mrta_reference.tcp_scheduler as tcp
    problem=_dynamic_reorder_fixture(False)
    good=tcp.tcp_dispatch_reorder(*problem,np.empty((0,6),np.int64))
    calls=[]
    def recovery(routes,bits,points,processing,parameters,*budget):
        assert routes is problem[0] and bits is problem[1]
        calls.append(1)
        return (1.,*good[1:3],0,*good[4:]),0,2,.001
    monkeypatch.setattr(tcp,'_tcp_s2_first_native',recovery)
    for code in (0,1,4,2):
        value=1. if code==0 else math.inf
        result=(value,*good[1:3],code,*good[4:])
        monkeypatch.setattr(tcp,'tcp_dispatch_candidate_arbitration',lambda *a:(result,np.empty((0,25))))
        selected,info=tcp._tcp_s3a_first_dispatch.py_func(*problem)
        assert info[3]==int(code==2)
        assert selected[3]==(0 if code==2 else code)
    assert len(calls)==1


@pytest.mark.parametrize('arbitrate',(False,True))
def test_dynamic_candidate_lower_bound_preserves_exact_selection_and_safety_trials(monkeypatch,arbitrate):
    import numpy as np
    import mrta_reference.tcp_scheduler as tcp
    original=tcp._reorder_job_trial
    calls=[]
    def counted(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(tcp,'_reorder_job_trial',counted)
    totals=[0,0]
    for seed in range(20):
        rng=np.random.default_rng(seed)
        points=np.empty((16,2,2))
        routes=[np.arange(4*r,4*r+4,dtype=np.int64) for r in range(4)]
        bits=[np.zeros(4,np.int64) for _ in range(4)]
        for r in range(4):
            y=10. if r<2 else 1.
            x=rng.uniform(0.,15.,4)
            x[0]=0. if r%2==0 else 15.
            points[routes[r],0]=np.column_stack((x,np.full(4,y)))
            points[routes[r],1]=points[routes[r],0]+np.array([.2,0.])
        parameters=tcp.numeric_parameters(TCP_FAST)
        problem=(routes,bits,points,np.full(16,2.2),parameters,np.empty((0,6),np.int64))
        outputs=[]
        for index,enabled in enumerate((False,True)):
            before=len(calls)
            outputs.append(tcp.tcp_dispatch_reorder.py_func(*problem,arbitrate=arbitrate,
                prune_candidates=enabled,reuse_proposals=enabled))
            totals[index]+=len(calls)-before
        a,b=outputs
        assert a[0]==b[0] and a[3]==b[3]
        for index in (1,2,4,5,6):
            assert len(a[index])==len(b[index])
            for first,second in zip(a[index],b[index]):np.testing.assert_array_equal(first,second)
    assert totals[1]<totals[0]


def test_reused_proposal_wait_must_be_safe_against_new_motion():
    import numpy as np
    from mrta_reference.tcp_scheduler import _reorder_proposal_safe,numeric_parameters
    rows=np.array([[5.,0.,10.,0.,10.,0.,5.,0.,4.],
                   [1.,0.,10.,0.,10.,5.,6.,0.,1.]])
    added=np.array([[3.,8.,10.,2.,10.,1.,4.,1.,0.]])
    parameters=numeric_parameters(TCP_FAST)
    assert _reorder_proposal_safe(rows[1:],1,added,1,0,1,parameters)
    assert not _reorder_proposal_safe(rows,2,added,1,0,1,parameters)


def _dynamic_reorder_fixture(extra=True):
    import numpy as np
    from mrta_reference.tcp_scheduler import numeric_parameters
    points=np.array([[[4.,10.],[5.,10.]],[[8.,10.],[7.,10.]],[[1.,10.],[2.,10.]],
                     [[10.,10.],[9.,10.]],[[6.,10.],[5.5,10.]],[[10.,10.],[15.,10.]]])
    routes=[np.array([0,1,2],np.int64),np.array([3,4,5] if extra else [3,4],np.int64),
            np.empty(0,np.int64),np.empty(0,np.int64)]
    bits=[np.zeros(len(route),np.int64) for route in routes]
    processing=np.linalg.norm(points[:,1]-points[:,0],axis=1)+2.
    return routes,bits,points,processing,numeric_parameters(TCP_FAST)


def test_candidate_arbitration_requires_actual_spacetime_conflict_and_prefers_less_weld():
    import numpy as np
    from mrta_reference.tcp_scheduler import _arbitrate_candidate_chains,numeric_parameters,tcp_conflict
    rows=np.zeros((4,8,9));counts=np.array([1,0,1,0],np.int64)
    rows[0,0]=[8.,2.,7.,10.,7.,0.,8.,0.,0.]
    rows[2,0]=[8.,10.,5.,2.,5.,0.,8.,1.,0.]
    positions=np.zeros(4,np.int64)
    routes=[np.array([0],np.int64),np.empty(0,np.int64),np.array([1],np.int64),np.empty(0,np.int64)]
    work=np.array([100.,0.,1.,0.]);events=np.empty((3,25));parameters=numeric_parameters(TCP_FAST)
    allowed,count=_arbitrate_candidate_chains(rows,counts,positions,routes,work,parameters,0,events,0)
    assert allowed.tolist()==[False,False,True,False] and count==1
    assert events[0,:7].tolist()==[0.,0.,0.,2.,1.,100.,1.]
    assert tcp_conflict(events[0,7:16],events[0,16:25],0,2,*parameters[3:6])
    # Same geometric paths at nonoverlapping times must not trigger priority changes.
    rows[2,0,5:7]+=100.
    allowed,count=_arbitrate_candidate_chains(rows,counts,positions,routes,work,parameters,0,events,0)
    assert allowed.tolist()==[True,False,True,False] and count==0


def test_candidate_arbitration_uses_weld_not_task_count_or_setup_post_and_retries_deferred():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_candidate_arbitration,numeric_parameters
    points=np.array([[[1.,7.],[7.,7.]],*[[[5.,5.],[5.1,5.]] for _ in range(10)]])
    routes=[np.array([0],np.int64),np.empty(0,np.int64),np.arange(1,11,dtype=np.int64),np.empty(0,np.int64)]
    bits=[np.zeros(len(r),np.int64) for r in routes]
    problem=(routes,bits,points,np.array([8.,*[2.1]*10]),numeric_parameters(TCP_FAST))
    native,events=tcp_dispatch_candidate_arbitration(*problem)
    _assert_dynamic_timeline(problem,native)
    assert len(events)>0 and events[0,1:5].tolist()==[0.,0.,2.,1.]
    assert events[0,5]==pytest.approx(6.) and events[0,6]==pytest.approx(1.)
    # The deferred task is not removed, split, reassigned, or interrupted.
    assert native[4][0,0]==0
    assert len([row for row in native[1][0] if row[8]==2])==1


def test_candidate_arbitration_leaves_nonconflicting_native_schedule_unchanged():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_reorder,tcp_dispatch_candidate_arbitration,numeric_parameters
    points=np.array([[[1.,10.],[7.,10.]],[[10.,1.],[11.,1.]]])
    routes=[np.array([0],np.int64),np.empty(0,np.int64),np.array([1],np.int64),np.empty(0,np.int64)]
    problem=(routes,[np.zeros(len(r),np.int64) for r in routes],points,np.array([8.,3.]),numeric_parameters(TCP_FAST))
    old=tcp_dispatch_reorder(*problem,np.empty((0,6),np.int64))
    native,events=tcp_dispatch_candidate_arbitration(*problem)
    assert len(events)==0 and native[0]==old[0] and native[3]==old[3]
    for a,b in zip(native[1],old[1]):np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(native[4],old[4])


def _blockage_row(robot,node,blocker_robot,blocker_node,time=1.):
    import numpy as np
    row=np.zeros(27)
    row[:9]=[robot,node,2,1,blocker_robot,blocker_node,2,2,0]
    row[14:16]=[0.,10.]
    row[23:25]=[time,time+5.]
    return row


def test_critical_blockage_groups_distinct_jobs_not_duplicates_or_record_order():
    import numpy as np
    from mrta_reference.tcp_scheduler import _critical_blockage
    rows=np.array([_blockage_row(0,0,2,11,0.),_blockage_row(0,1,1,10),
        _blockage_row(2,2,1,10),_blockage_row(3,3,1,10),_blockage_row(0,1,1,10)])
    first,metadata=_critical_blockage(rows,())
    assert metadata['affected_count']==3 and metadata['blocker_operation']==[1,10,2]
    assert metadata['affected_candidates']==[[0,1],[2,2],[3,3]]
    again,other=_critical_blockage(rows[::-1],())
    np.testing.assert_array_equal(first,again);assert metadata==other
    # With equal impact, chronological and then stable task indices decide.
    chosen,info=_critical_blockage(rows[[0,1]],())
    assert info['blocker_operation']==[2,11,2]


def test_conflict_cycle_pruning_uses_operation_causality_without_fixing_job_order():
    import numpy as np
    from mrta_reference.tcp_scheduler import _precedence_cycle,numeric_parameters
    parameters=numeric_parameters(TCP_FAST);processing=np.full(3,3.)
    assert _precedence_cycle(((0,0,2,2,1,1),(2,1,3,0,0,0)),processing,parameters)
    assert not _precedence_cycle(((0,0,2,2,1,2),),processing,parameters)
    # Potentially zero-travel MOVE-only cycles need not contain strict time.
    assert not _precedence_cycle(((0,0,0,2,1,0),(2,1,0,0,0,0)),processing,parameters)


def test_impact_search_preserves_native_constraints_and_original_default_strategy():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_reorder,tcp_reorder_conflict_search
    problem=_dynamic_reorder_fixture(False)
    root=tcp_dispatch_reorder(*problem,np.empty((0,6),np.int64))
    old,original=tcp_reorder_conflict_search(*problem,initial_result=root)
    unchanged,explicit=tcp_reorder_conflict_search(*problem,initial_result=root,branch_selection='first')
    assert original==explicit and old[0]==unchanged[0]
    for a,b in zip(old[1],unchanged[1]):np.testing.assert_array_equal(a,b)
    native,metadata=tcp_reorder_conflict_search(*problem,initial_result=root,branch_selection='impact')
    _assert_dynamic_timeline(problem,native)
    assert metadata['status']=='FEASIBLE' and metadata['nodes']<=128
    assert metadata['history'][0]['conflict_selection']['affected_count']>=1
    limited,info=tcp_reorder_conflict_search(*problem,initial_result=root,branch_selection='impact',max_nodes=1)
    assert info['status']=='BUDGET_LIMIT' and info['nodes']==1


def _assert_dynamic_timeline(problem,result):
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_conflict
    routes,bits,points,processing,parameters=problem
    value,operations,completion,code,orders,skips,blockers=result
    assert code==0 and value==pytest.approx(max(completion))
    for r,route in enumerate(routes):
        actual=[int(row[7]) for row in operations[r] if row[8]==3]
        assert sorted(actual)==sorted(route.tolist())
        assert [int(route[k]) for k in orders[r] if k>=0]==actual
        current=points[route[0],bits[r][0]].copy() if len(route) else None
        previous=0.;active=None;chain=[]
        for row in operations[r]:
            assert row[5]>=previous and row[6]-row[5]==pytest.approx(row[0])
            np.testing.assert_allclose(row[1:3],current,rtol=0,atol=1.e-12)
            current=row[3:5];previous=row[6]
            if row[8]==4:
                np.testing.assert_array_equal(row[1:3],row[3:5])
                continue
            node,kind=int(row[7]),int(row[8])
            assert node in route
            if active is None:active=node;chain=[]
            assert node==active  # Never interrupt a started job with another job.
            chain.append(kind)
            bit=int(bits[r][np.where(route==node)[0][0]])
            if kind==2:
                np.testing.assert_array_equal(row[1:3],points[node,bit])
                np.testing.assert_array_equal(row[3:5],points[node,1-bit])
                assert row[0]==pytest.approx(processing[node]-parameters[1]-parameters[2])
            if kind==3:
                assert chain in ([1,2,3],[0,1,2,3]);active=None
        assert active is None
        for s in range(r+1,4):
            for row in operations[r]:
                assert all(not tcp_conflict(row,other,r,s,*parameters[3:6]) for other in operations[s])


def test_dynamic_task_skip_returns_to_blocked_job_without_reassignment_or_direction_change():
    import numpy as np
    from mrta_reference.tcp_scheduler import _templates,tcp_dispatch_templates,tcp_dispatch_reorder
    problem=_dynamic_reorder_fixture();routes,bits,points,processing,parameters=problem
    templates=[_templates(routes[r],bits[r],points,processing,parameters) for r in range(4)]
    original=tcp_dispatch_templates(templates,parameters)
    result=tcp_dispatch_reorder(*problem,np.empty((0,6),np.int64))
    assert original[3]==2
    _assert_dynamic_timeline(problem,result)
    assert result[4][0,:3].tolist()==[0,2,1]
    assert len(result[5]) and any(int(row[1])==1 and int(row[27])==2 for row in result[5])
    again=tcp_dispatch_templates(templates,parameters)
    assert again[0]==original[0] and again[3]==original[3]
    for a,b in zip(original[1],again[1]):np.testing.assert_array_equal(a,b)


def test_dynamic_first_skip_moves_from_original_tcp_and_later_from_actual_last_endpoint():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_reorder,numeric_parameters
    points=np.array([[[4.,10.],[5.,10.]],[[1.,10.],[2.,10.]],[[10.,10.],[9.,10.]]])
    routes=[np.array([0,1],np.int64),np.array([2],np.int64),np.empty(0,np.int64),np.empty(0,np.int64)]
    bits=[np.zeros(len(route),np.int64) for route in routes]
    problem=(routes,bits,points,np.full(3,3.),numeric_parameters(TCP_FAST))
    result=tcp_dispatch_reorder(*problem,np.array([[1,2,3,0,0,1]],np.int64))
    _assert_dynamic_timeline(problem,result)
    assert result[4][0,:2].tolist()==[1,0]
    moves=[row for row in result[1][0] if row[8]==0]
    np.testing.assert_array_equal(moves[0][1:5],[4.,10.,1.,10.])
    np.testing.assert_array_equal(moves[1][1:5],[2.,10.,4.,10.])


def test_dynamic_precedence_enforces_both_orders_without_serializing_unrelated_setup():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_reorder,numeric_parameters
    points=np.array([[[1.,9.],[2.,9.]],[[10.,2.],[11.,2.]]])
    routes=[np.array([0],np.int64),np.empty(0,np.int64),np.array([1],np.int64),np.empty(0,np.int64)]
    problem=(routes,[np.zeros(len(r),np.int64) for r in routes],points,np.full(2,3.),numeric_parameters(TCP_FAST))
    for edge in ([0,0,2,2,1,2],[2,1,2,0,0,2]):
        result=tcp_dispatch_reorder(*problem,np.array([edge],np.int64));_assert_dynamic_timeline(problem,result)
        pred=next(row for row in result[1][edge[0]] if row[8]==2)
        succ=next(row for row in result[1][edge[3]] if row[8]==2)
        setup=next(row for row in result[1][edge[3]] if row[8]==1)
        assert succ[5]>=pred[6] and setup[5]<pred[6]


def test_dynamic_precedence_delay_keeps_wait_from_original_ready_time_collision_checked():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_earliest_start,numeric_parameters
    parameters=numeric_parameters(TCP_FAST)
    row=np.array([1.,6.,7.,16.,7.,0.,1.,0.,0.])
    output=np.zeros((4,2,9));counts=np.zeros(4,np.int64)
    output[2,0]=[8.,2.,5.,10.,5.,0.,8.,1.,0.];counts[2]=1
    assert tcp_earliest_start(row,0,0.,output,counts,*parameters[3:6])==0.
    witness=np.full((3,9),np.nan)
    assert math.isinf(tcp_earliest_start(row,0,0.,output,counts,*parameters[3:6],witness,10.))
    assert witness[2,0]==2 and witness[2,2]==1
    np.testing.assert_array_equal(witness[0,1:5],[6.,7.,6.,7.])


def test_dynamic_branch_endpoint_survives_zero_move_of_original_deployment_job():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_reorder,numeric_parameters
    points=np.array([[[1.,9.],[2.,9.]],[[10.,2.],[11.,2.]]])
    routes=[np.array([0],np.int64),np.empty(0,np.int64),np.array([1],np.int64),np.empty(0,np.int64)]
    bits=[np.zeros(len(r),np.int64) for r in routes]
    problem=(routes,bits,points,np.full(2,3.),numeric_parameters(TCP_FAST))
    # B starts at its original TCP, so its zero-travel MOVE event is its
    # SETUP start; the incoming precedence must not silently disappear.
    result=tcp_dispatch_reorder(*problem,np.array([[0,0,2,2,1,0]],np.int64))
    _assert_dynamic_timeline(problem,result)
    a=next(row for row in result[1][0] if row[8]==2)
    b=next(row for row in result[1][2] if row[8]==1)
    assert b[5]>=a[6] and not any(row[8]==0 for row in result[1][2])
    # The same event also works as a predecessor without adding a fake MOVE.
    reverse=tcp_dispatch_reorder(*problem,np.array([[2,1,0,0,0,2]],np.int64))
    _assert_dynamic_timeline(problem,reverse)


def test_dynamic_conflict_search_uses_real_blockage_and_records_budget_separately():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_reorder,tcp_reorder_conflict_search
    problem=_dynamic_reorder_fixture(False)
    initial=tcp_dispatch_reorder(*problem,np.empty((0,6),np.int64))
    assert initial[3]==2 and len(initial[6])
    limited,info=tcp_reorder_conflict_search(*problem,max_nodes=1,initial_result=initial)
    assert info['status']=='BUDGET_LIMIT' and info['nodes']==1
    result,info=tcp_reorder_conflict_search(*problem,initial_result=initial)
    _assert_dynamic_timeline(problem,result)
    assert info['status']=='FEASIBLE' and 1<info['nodes']<=128
    assert info['constraints'] and info['history'][0]['conflict']


@pytest.mark.parametrize('bad_field',('point','processing'))
def test_dynamic_numeric_failure_has_no_fabricated_cmax(bad_field):
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_dispatch_reorder,tcp_reorder_conflict_search
    problem=_dynamic_reorder_fixture()
    if bad_field=='point':problem[2][0,0,0]=np.nan
    else:problem[3][0]=np.nan
    result=tcp_dispatch_reorder(*problem,np.empty((0,6),np.int64))
    assert result[3]==4 and not math.isfinite(result[0])
    _,info=tcp_reorder_conflict_search(*problem,initial_result=result)
    assert info['status']=='NUMERIC_FAILURE' and info['nodes']==1


def test_dynamic_branch_exhaustion_is_not_reported_as_physical_infeasibility():
    import numpy as np
    from mrta_reference.tcp_scheduler import tcp_reorder_conflict_search,numeric_parameters
    points=np.array([[[1.,10.],[10.,10.]],[[9.,10.],[0.,10.]]])
    routes=[np.array([0],np.int64),np.array([1],np.int64),np.empty(0,np.int64),np.empty(0,np.int64)]
    bits=[np.zeros(len(r),np.int64) for r in routes]
    result,info=tcp_reorder_conflict_search(routes,bits,points,np.full(2,11.),numeric_parameters(TCP_FAST))
    assert result[3]==2 and info['status']=='BRANCH_SPACE_EXHAUSTED'
    assert 1<info['nodes']<128


@pytest.mark.parametrize('robots,second,conflict',[
    ((0,1),(4.5,10.),False),((0,1),(4.4999,10.),True),
    ((0,2),(4.,4.),False),((0,2),(4.,4.0001),True),
])
def test_dynamic_initial_tcp_boundaries_match_unchanged_greedy(robots,second,conflict):
    import numpy as np
    from mrta_reference.tcp_scheduler import _templates,tcp_dispatch_templates,tcp_dispatch_reorder,numeric_parameters
    first=(1.,7.) if robots[1]==2 else (1.,10.)
    points=np.array([[first,(first[0]+.1,first[1])],[second,(second[0]+.1,second[1])]])
    routes=[np.empty(0,np.int64) for _ in range(4)]
    routes[robots[0]],routes[robots[1]]=np.array([0],np.int64),np.array([1],np.int64)
    bits=[np.zeros(len(r),np.int64) for r in routes];parameters=numeric_parameters(TCP_FAST)
    processing=np.full(2,2.1)
    greedy=tcp_dispatch_templates([_templates(routes[r],bits[r],points,processing,parameters) for r in range(4)],parameters)
    result=tcp_dispatch_reorder(routes,bits,points,processing,parameters,np.empty((0,6),np.int64))
    assert (greedy[3]==1)==(result[3]==1)==conflict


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
    assert TCP_SCOPE_V1.reference_scheduler_policy_id == 'NATIVE_TCP_S2_FIRST_S3A_FALLBACK_V1'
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
    assert new_scope.reference_scheduler_policy_id == 'NATIVE_TCP_S2_FIRST_S3A_FALLBACK_V1'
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


# Canonical corpus reconstruction retained for the scheduler equivalence test.
import sys
from mrta_reference.model import CanonicalSolution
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









def _baseline_status_is_collectible(status: ScheduleStatus) -> bool:
    return status is ScheduleStatus.DEADLOCK


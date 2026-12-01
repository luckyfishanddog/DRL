from __future__ import annotations

import pytest


def _fbr_numeric_fixture():
    import numpy as np
    # Nodes 0/1 are adjacent atoms; node 2 is their merged job. Node 3
    # belongs to another parent. Only the native lookup defines unions.
    starts=np.array([0,1,0,2],np.int64);stops=np.array([1,2,2,3],np.int64)
    lookup=np.full((3,4),-1,np.int64)
    for node,(lo,hi) in enumerate(zip(starts,stops)):lookup[lo,hi]=node
    return (np.ones((4,4),np.bool_),np.zeros((4,4,2,2)),np.ones(4),
        np.zeros((4,2,2)),np.array([1.,0.,0.,3.5,3.,1.e-10,1.]),starts,stops,lookup)


def test_fbr_structural_width_does_not_count_two_directions_twice():
    import numpy as np
    import mrta_baselines.hga as h
    e,t,p,pts,params,a,b,lookup=_fbr_numeric_fixture()
    routes=[np.empty(0,np.int64) for _ in range(4)]
    choices=h._fbr_structural_candidates(0,routes,routes,e,t,p,a,b,lookup)
    assert len(choices)==3
    assert len({(int(r),int(k)) for r,k,bit in choices})==3
    assert list(choices[:,0])==[0,1,2]


def test_fbr_merged_job_qualification_is_checked():
    import numpy as np
    import mrta_baselines.hga as h
    e,t,p,pts,params,a,b,lookup=_fbr_numeric_fixture()
    e[2,0]=False
    routes=[np.array([0]),np.empty(0,np.int64),np.empty(0,np.int64),np.empty(0,np.int64)]
    bits=[np.zeros(len(r),np.int64) for r in routes]
    choices=h._fbr_structural_candidates(1,routes,bits,e,t,p,a,b,lookup)
    assert len(choices) and all(r!=0 for r,k,bit in choices)
    for r,k,bit in choices:
        candidate=[x.copy() for x in routes];ds=[x.copy() for x in bits]
        h._put_oriented(candidate,ds,1,bit,r,k)
        candidate,ds=h._merge_fixed_arrays(candidate,ds,a,b,lookup)
        assert all(e[n,robot] for robot,route in enumerate(candidate) for n in route)


@pytest.mark.parametrize('robots,points,reason',[
    ((0,1),(((0.,8.),(1.,8.)),((2.,8.),(3.,8.))),1),
    ((0,2),(((5.,6.),(5.5,6.)),((5.,6.2),(5.5,6.2))),2),
])
def test_fbr_rejects_unavoidable_same_and_cross_rail_heads(robots,points,reason):
    import numpy as np
    import mrta_baselines.hga as h
    routes=[np.empty(0,np.int64) for _ in range(4)]
    for node,r in enumerate(robots):routes[r]=np.array([node])
    bits=[np.zeros(len(r),np.int64) for r in routes]
    params=np.array([1.,0.,0.,3.5,3.,1.e-10,1.])
    valid,_,reasons=h._fbr_head_directions(routes,bits,np.array(points),np.zeros((2,2,2,2)),params)
    assert not valid and reasons&reason


def test_fbr_head_direction_flip_resolves_avoidable_conflict():
    import numpy as np
    import mrta_baselines.hga as h
    from mrta_reference.tcp_scheduler import initial_pair_conflict
    routes=[np.array([0]),np.array([1]),np.empty(0,np.int64),np.empty(0,np.int64)]
    bits=[np.zeros(len(r),np.int64) for r in routes]
    points=np.array([((4.,8.),(5.,8.)),((5.,8.),(9.,8.))])
    params=np.array([1.,0.,0.,3.5,3.,1.e-10,1.])
    assert initial_pair_conflict(points[0,0],points[1,0],0,1,params)
    valid,ds,_=h._fbr_head_directions(routes,bits,points,np.zeros((2,2,2,2)),params)
    assert valid and ds[1][0]==1
    assert not initial_pair_conflict(points[0,ds[0][0]],points[1,ds[1][0]],0,1,params)
    assert bits[1][0]==0


def test_fbr_unchanged_heads_skip_repeated_checks_and_never_dispatch(monkeypatch):
    import numpy as np
    import mrta_baselines.hga as h
    e,t,p,pts,params,a,b,lookup=_fbr_numeric_fixture();calls=[]
    monkeypatch.setattr(h,'_fbr_structural_candidates',lambda node,routes,*args:np.array([[0,len(routes[0]),0]]))
    def heads(routes,bits,*args):calls.append(1);return True,bits,0
    monkeypatch.setattr(h,'_fbr_head_directions',heads)
    monkeypatch.setattr(h,'tcp_fixed_arrays',lambda *args:pytest.fail('dispatch inside insertion'))
    r,d,c=h._fbr_fixed_initialization.py_func(np.array([0,3]),e,t,p,pts,params,a,b,lookup)
    assert len(calls)==1 and c[8]==1 and c[4]==1
    assert list(r[0])==[0,3]


def test_fbr_rollback_restores_atom_and_merge_snapshots(monkeypatch):
    import numpy as np
    import mrta_baselines.hga as h
    e,t,p,pts,params,a,b,lookup=_fbr_numeric_fixture()
    def choices(node,routes,*args):
        return np.array([[0,0,0],[1,0,0]]) if node==1 else np.array([[0,0,0]])
    def heads(routes,bits,*args):
        bad=3 in routes[0] and 2 in routes[0]
        return not bad,bits,1 if bad else 0
    monkeypatch.setattr(h,'_fbr_structural_candidates',choices)
    monkeypatch.setattr(h,'_fbr_head_directions',heads)
    r,d,c=h._fbr_fixed_initialization.py_func(np.array([0,1,3]),e,t,p,pts,params,a,b,lookup)
    assert c[2]==1 and c[1]==1 and c[4]==1
    assert 0 in r[0] and 1 in r[1] and all(2 not in route for route in r)
    atoms=[atom for route in r for node in route for atom in range(a[node],b[node])]
    assert sorted(atoms)==[0,1,2]


@pytest.mark.parametrize('budget',[0,1,6])
def test_fbr_budget_exhaustion_retains_complete_unique_coverage(monkeypatch,budget):
    import numpy as np
    import mrta_baselines.hga as h
    e,t,p,pts,params,a,b,lookup=_fbr_numeric_fixture()
    monkeypatch.setattr(h,'_fbr_head_directions',lambda routes,bits,*args:(False,bits,3))
    r,d,c=h._fbr_fixed_initialization.py_func(np.array([0,1,3]),e,t,p,pts,params,a,b,lookup,
        backtrack_budget=budget)
    assert c[1]<=budget and c[7]<=2 and c[3]==1 and c[4]==0
    assert c[0]<=3+budget
    atoms=[atom for robot,route in enumerate(r) for node in route for atom in range(a[node],b[node])]
    assert sorted(atoms)==[0,1,2]
    assert all(e[node,robot] for robot,route in enumerate(r) for node in route)


def test_fbr_native_failure_observation_uses_this_individual():
    import numpy as np
    import mrta_baselines.hga as h
    rows=np.zeros((1,9));rows[0,8]=3;rows[0,6]=9.
    operations=[rows,*[np.empty((0,9)) for _ in range(3)]]
    native=(float('inf'),None,operations,None)
    outcome,witness=h._initial_native_observation(native,[[0,1],[2],[],[]],('a','b','c'))
    assert outcome=='dispatch_deadlock' and witness['next_tasks']==['b','c',None,None]
    assert witness['completed_post_blocks']==[1,0,0,0]


def test_fbr_initialization_determinism_qualification_native_truth_and_original_isolation():
    import math
    import mrta_baselines.hga as h
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1 as C
    from mrta_reference.scope import TCP_SCOPE_V1 as S
    from mrta_reference.fixed_taskset import expand_routes
    ts,w=_fixed_tcp_hga_fixture()
    settings=h.AdaptedHGAConfig(mu=2,alpha=2,max_iterations=1,vnd_objective='ROUTE_CYCLE',vnd_tcp_candidate_cap=2)
    def run(mode=None):
        kw={} if mode is None else dict(init_mode=mode)
        return h.run_adapted_hga(ts.parents,C,settings,seed=20261129,time_limit=math.inf,
            scope=S,checkpoints=(),fixed_taskset=ts,initialization_only=True,**kw)
    before=run();fbr=run('fbr');again=run('fbr');after=run('original')
    assert before.solution==after.solution and before.directions==after.directions
    assert before.tcp_diagnostics['initialization']==after.tcp_diagnostics['initialization']
    assert fbr.solution==again.solution and fbr.directions==again.directions
    assert fbr.tcp_diagnostics['initialization_individuals']==again.tcp_diagnostics['initialization_individuals']
    assert fbr.iterations==0 and fbr.termination_reason=='INITIALIZATION_ONLY'
    assert fbr.certifier_calls==0 and fbr.tcp_diagnostics['search']['native_evaluations']==0
    assert fbr.accounting['init_fbr_tcp_retries']<=2
    assert fbr.accounting['init_fbr_extra_structure_attempts']<=12
    if fbr.solution is not None:
        atoms=expand_routes(fbr.solution.routes)
        owners={atom:r for r,route in enumerate(atoms) for atom in route}
        assert len(owners)==sum(map(len,atoms))==len(ts.tasks)
        assert all(owners[t.task_id] in t.eligible_robots for t in ts.tasks)
        assert fbr.schedule.feasible and h.priority_schedule(fbr.solution,C,fbr.directions).feasible


def test_fbr_head_filter_does_not_claim_native_feasibility(monkeypatch):
    import math
    import numpy as np
    import mrta_baselines.hga as h
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1 as C
    from mrta_reference.scope import TCP_SCOPE_V1 as S
    ts,_=_fixed_tcp_hga_fixture()
    empty=[np.empty((0,9)) for _ in range(4)]
    def reject(routes,*args):return np.inf,[np.zeros(len(r),np.int64) for r in routes],empty,np.zeros(4)
    monkeypatch.setattr(h,'_priority_arrays',reject)
    import mrta_baselines.wag_vns as wag
    monkeypatch.setattr(wag,'_priority_arrays',reject)
    monkeypatch.setattr(h,'_fbr_retry_candidate',lambda routes,bits,*args:(False,routes,bits,0))
    monkeypatch.setattr(h,'_vnd_oriented_arrays',lambda routes,bits,*args,**kw:(routes,bits,0.,0,0,False,False,0))
    settings=h.AdaptedHGAConfig(mu=1,alpha=2,max_iterations=1,vnd_objective='ROUTE_CYCLE')
    result=h.run_adapted_hga(ts.parents,C,settings,seed=4,time_limit=math.inf,scope=S,
        checkpoints=(),fixed_taskset=ts,init_mode='fbr',initialization_only=True)
    assert result.accounting['init_fbr_head_compatible_individuals']==1
    assert result.schedule is None and not result.tcp_diagnostics['initialization_feasible']
    detail=result.tcp_diagnostics['initialization_individuals'][0]
    assert detail['raw_outcome']==detail['post_vnd_outcome']=='initial_tcp_conflict'


def test_fbr_failed_complete_individual_has_at_most_one_tcp_retry(monkeypatch):
    import math
    import numpy as np
    import mrta_baselines.hga as h
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1 as C
    from mrta_reference.scope import TCP_SCOPE_V1 as S
    ts,_=_fixed_tcp_hga_fixture();calls=[]
    empty=[np.empty((0,9)) for _ in range(4)]
    def native(routes,*args):
        calls.append(1)
        return np.inf,[np.zeros(len(r),np.int64) for r in routes],empty,np.zeros(4)
    def retry(routes,bits,*args):
        ds=[d.copy() for d in bits]
        r=next(r for r in range(4) if len(ds[r]));ds[r][0]=1-ds[r][0]
        return True,routes,ds,1
    monkeypatch.setattr(h,'_priority_arrays',native)
    import mrta_baselines.wag_vns as wag
    monkeypatch.setattr(wag,'_priority_arrays',native)
    monkeypatch.setattr(h,'_fbr_retry_candidate',retry)
    monkeypatch.setattr(h,'_vnd_oriented_arrays',lambda routes,bits,*args,**kw:(routes,bits,0.,0,0,False,False,0))
    settings=h.AdaptedHGAConfig(mu=1,alpha=2,max_iterations=1,vnd_objective='ROUTE_CYCLE')
    result=h.run_adapted_hga(ts.parents,C,settings,seed=4,time_limit=math.inf,scope=S,
        checkpoints=(),fixed_taskset=ts,init_mode='fbr',initialization_only=True)
    assert result.accounting['init_fbr_tcp_retries']==1 and len(calls)==2
    assert result.schedule is None
    detail=result.tcp_diagnostics['initialization_individuals'][0]
    assert detail['raw_outcome']==detail['retry_outcome']=='initial_tcp_conflict'


def test_fbr_raw_and_post_vnd_counts_describe_different_stages(monkeypatch):
    import math
    import numpy as np
    import mrta_baselines.hga as h
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1 as C
    from mrta_reference.scope import TCP_SCOPE_V1 as S
    ts,_=_fixed_tcp_hga_fixture()
    def vnd(routes,bits,*args,**kw):
        kw['native_state'][0][0]=np.inf
        return routes,bits,0.,0,0,False,False,0
    monkeypatch.setattr(h,'_vnd_oriented_arrays',vnd)
    settings=h.AdaptedHGAConfig(mu=1,alpha=2,max_iterations=1,vnd_objective='ROUTE_CYCLE')
    result=h.run_adapted_hga(ts.parents,C,settings,seed=4,time_limit=math.inf,scope=S,
        checkpoints=(),fixed_taskset=ts,init_mode='fbr',initialization_only=True)
    detail=result.tcp_diagnostics['initialization_individuals'][0]
    assert detail['raw_outcome']=='feasible' and detail['post_vnd_outcome']!='feasible'
    assert result.schedule.feasible  # The earlier real native incumbent is retained.


def test_fbr_pilot_selects_existing_forty_layouts_in_ten_strata(tcp_gi_runner):
    from collections import Counter
    items=tcp_gi_runner.fbr_pilot_layouts()
    assert len(items)==40 and len({i['selection']['layout_id'] for i in items})==40
    assert Counter(i['selection']['size_stratum'] for i in items)=={str(k):4 for k in range(1,11)}
    assert all(len(i['taskset'].tasks)==int(i['selection']['atomic_task_count']) for i in items)


def test_fbr_pilot_cli_cannot_enter_full_experiment_or_write_old_results(monkeypatch,tcp_gi_runner):
    import sys
    runner=tcp_gi_runner;seen=[]
    monkeypatch.setattr(sys,'argv',['runner','--stage','fbr-pilot'])
    monkeypatch.setattr(runner,'run_fbr_pilot',lambda **kw:seen.append(kw) or 0)
    monkeypatch.setattr(runner,'ensure_csv',lambda:pytest.fail('old result writer entered'))
    monkeypatch.setattr(runner,'selected_layouts',lambda *args:pytest.fail('old full-run selection entered'))
    assert runner.main()==0 and seen==[dict(per_stratum=4,save=False)]


@pytest.fixture(scope="module")
def spacing250_runner():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/"scripts/run_hga_k2_spacing_0p5_250.py"
    spec=importlib.util.spec_from_file_location("spacing250_runner_test",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def _spacing250_item(name="sample"):
    from types import SimpleNamespace
    return dict(raw=dict(layout_id=name,geometry_seed=123,spacing_m=.5),
        atoms=150,stratum=1,spacing=.5,taskset=SimpleNamespace(parents=()))


def _spacing250_row(runner,method,item=None,initial=True):
    item=_spacing250_item() if item is None else item
    row=runner.common_row(item,method)
    row.update(status="FEASIBLE",iterations=200000,termination_reason="ITERATION_LIMIT",
        result_source="legacy_history" if method==runner.A else "new_full_run",
        runtime_s=100.,initialization_runtime_s=2.,search_runtime_s="" if method==runner.A else 98.,
        reference_calls=200040 if method==runner.A else 300060,
        vnd_native_candidate_evaluations=0 if method==runner.A else 100000,
        tcp_gi_candidate_evaluations=4000 if method==runner.C else 0,
        final_feasible=1,final_deadlock=0,terminal_failure_reason="",native_cmax_s=100.,
        initialization_feasible=0 if initial else "",
        initialization_diagnostics_source="historical_tcp_diagnostics" if method==runner.A else "full_run" if initial else "pending")
    runner.put_phase(row,"search",dict(native_evaluations=200000 if method==runner.A else 300000,
        initial_tcp_conflict=100000,dispatch_deadlock=80000 if method==runner.A else 180000,
        feasible=20000,numeric_failure=0))
    runner.put_phase(row,"initialization",dict(native_evaluations=40 if method==runner.A else 60,
        initial_tcp_conflict=20,dispatch_deadlock=20 if method==runner.A else 40,feasible=0,numeric_failure=0) if initial else None)
    return row


def test_spacing250_real_cohort_and_reusable_methods(spacing250_runner):
    from collections import Counter
    runner=spacing250_runner;items=runner.prepare();history=runner.legacy_records()
    assert len(items)==len({item["raw"]["layout_id"] for item in items})==250
    assert Counter(item["stratum"] for item in items)=={layer:25 for layer in range(1,11)}
    assert runner.EXCLUDED not in {item["raw"]["layout_id"] for item in items}
    assert all(runner.matched_history(item,history) is not None for item in items)
    completed,_=runner.load_results(items)
    assert sum(key[0]==runner.A for key in completed)==250
    assert sum(key[0]==runner.B for key in completed)==50
    assert sum(key[0]==runner.C for key in completed)==0
    jobs=runner.pending_jobs(items,completed)
    assert sum(j["method"]==runner.B and not j["initialization_only"] for j in jobs)==200
    assert sum(j["method"]==runner.C and not j["initialization_only"] for j in jobs)==250
    assert sum(j["initialization_only"] for j in jobs)==50
    assert all(j["method"]!=runner.A for j in jobs)
    assert all(j["initialization_only"] for j in jobs[-50:])


def test_spacing250_selection_does_not_depend_on_quality(spacing250_runner):
    import copy
    runner=spacing250_runner
    history=runner.legacy_records()
    before=[item["raw"]["layout_id"] for item in runner.selected_layouts(history)]
    modified=copy.deepcopy(history)
    for row in modified.values():
        success=row["status"]!="FEASIBLE"
        row.update(status="FEASIBLE" if success else "NO_FEASIBLE_AFTER_FULL_BUDGET",
            native_cmax_s="123.45" if success else "",final_deadlock="0" if success else "1",
            terminal_failure_reason="" if success else "dispatch_deadlock")
    after=[item["raw"]["layout_id"] for item in runner.selected_layouts(modified)]
    assert before==after


def test_spacing250_A_preserves_saved_statistics_and_missing_search_time(spacing250_runner):
    runner=spacing250_runner;history=runner.legacy_records();item=runner.selected_layouts(history)[0]
    saved=runner.matched_history(item,history);row=runner.import_A(item,saved)
    assert "search_runtime_s" not in saved and row["search_runtime_s"]==""
    assert row["runtime_s"]==saved["runtime_s"] and row["initialization_runtime_s"]==saved["initialization_runtime_s"]
    assert row["initialization_feasible"]==saved["initial_feasible"]
    for phase in runner.PHASES:
        assert int(row[phase+".native_evaluations"])==int(saved[phase+"_native_evaluations"])
        assert int(row[phase+".dispatch_deadlock"])==int(saved[phase+"_dispatch_deadlock"])
    assert runner.full_complete(row)


@pytest.mark.parametrize("change",("unlimited","wrong_init","partial","rule_check","no_gi"))
def test_spacing250_does_not_accept_old_unlimited_gi_or_rule_checks(spacing250_runner,change):
    from dataclasses import asdict
    runner=spacing250_runner;row=_spacing250_row(runner,runner.C)
    if change=="unlimited":
        row.update(parameters=runner.base.json_text(asdict(runner.SETTINGS)),vnd_tcp_candidate_cap="None")
    elif change=="wrong_init":row["init_mode"]="original"
    elif change=="partial":row["iterations"]=199999
    elif change=="rule_check":row.update(iterations=0,termination_reason="INITIALIZATION_ONLY")
    else:row["tcp_gi_candidate_evaluations"]=0
    assert not runner.full_complete(row)


@pytest.mark.parametrize("method,initial_feasible",(("B",False),("B",True),("C",False),("C",True)))
def test_spacing250_B_C_worker_enables_both_budgets_and_separates_partial_calls(monkeypatch,spacing250_runner,method,initial_feasible):
    from types import SimpleNamespace
    runner=spacing250_runner;method=getattr(runner,method);item=_spacing250_item();calls=[]
    init=dict(native_evaluations=60,initial_tcp_conflict=20,dispatch_deadlock=35 if initial_feasible else 40,
              feasible=5 if initial_feasible else 0,numeric_failure=0)
    search=dict(native_evaluations=300000,initial_tcp_conflict=100000,dispatch_deadlock=180000,feasible=20000,numeric_failure=0)
    initial=SimpleNamespace(schedule=SimpleNamespace(feasible=True,cmax=80.)) if initial_feasible else None
    result=SimpleNamespace(iterations=200000,termination_reason="ITERATION_LIMIT",
        certifier_calls=0,reference_calls=300060,actual_runtime=100.,initialization_time=2.,search_time=98.,
        initial_candidate=initial,schedule=SimpleNamespace(feasible=True,cmax=100.),
        accounting=dict(vnd_native_candidate_evaluations=100000,vnd_unique_calls=200020,
                        tcp_gi_candidate_evaluations=4000 if method==runner.C else 0),
        tcp_diagnostics=dict(initialization=init,search=search,initialization_feasible=initial_feasible,
                             terminal_failure=None,first_failure={"reason":"dispatch_deadlock"}))
    def execute(parents,config,settings,**kwargs):
        assert config is runner.CONFIG and settings is runner.K2_SETTINGS
        assert settings.vnd_tcp_candidate_cap==2 and settings.max_iterations==200000
        assert settings.vnd_max_passes is None and settings.vnd_candidate_cap is None
        assert (settings.mu,settings.lambda_size,settings.alpha)==(20,10,20)
        calls.append(kwargs);return result
    monkeypatch.setattr(runner.base,"run_adapted_hga",execute)
    monkeypatch.setattr(runner.base,"peak_working_set_mb",lambda:500.)
    row=runner.run_job(dict(item=item,method=method,initialization_only=False,saved=None),{})
    assert calls==[dict(seed=20261129,time_limit=float("inf"),scope=runner.SCOPE,checkpoints=(),
        certify=False,candidate_evaluator=runner.base.priority_schedule,fixed_taskset=item["taskset"],
        init_mode="tcp_gi" if method==runner.C else "original",initialization_only=False)]
    assert runner.full_complete(row) and runner.initial_complete(row)
    assert row["reference_calls"]==300060 and row["initialization.native_evaluations"]==60
    assert row["tcp_gi_candidate_evaluations"]==(4000 if method==runner.C else 0)
    assert row["initial_cmax_s"]==(80. if initial_feasible else "")
    assert row["native_cmax_s"]==100.


def test_spacing250_A_is_never_executed(monkeypatch,spacing250_runner):
    runner=spacing250_runner
    monkeypatch.setattr(runner.base,"run_adapted_hga",lambda *args,**kwargs:pytest.fail("A was rerun"))
    with pytest.raises(ValueError,match="only be read"):
        runner.run_job(dict(item=_spacing250_item(),method=runner.A,initialization_only=False,saved=None),{})


def test_spacing250_reused_B_initialization_keeps_full_times_and_result(monkeypatch,spacing250_runner):
    from types import SimpleNamespace
    runner=spacing250_runner;item=_spacing250_item();saved=_spacing250_row(runner,runner.B,initial=False)
    before=dict(saved)
    result=SimpleNamespace(iterations=0,termination_reason="INITIALIZATION_ONLY",initial_candidate=None,
        certifier_calls=0,reference_calls=60,actual_runtime=3.,
        accounting=dict(vnd_native_candidate_evaluations=40,vnd_unique_calls=20,tcp_gi_candidate_evaluations=0),
        tcp_diagnostics=dict(initialization_feasible=False,
            initialization=dict(native_evaluations=60,initial_tcp_conflict=20,dispatch_deadlock=40,feasible=0,numeric_failure=0),
            search=dict(native_evaluations=0)))
    calls=[]
    def execute(*args,**kwargs):calls.append(kwargs);return result
    monkeypatch.setattr(runner.base,"run_adapted_hga",execute)
    monkeypatch.setattr(runner.base,"peak_working_set_mb",lambda:500.)
    row=runner.run_job(dict(item=item,method=runner.B,initialization_only=True,saved=saved),{})
    assert calls[0]["initialization_only"] is True and calls[0]["init_mode"]=="original"
    assert runner.initial_complete(row) and runner.full_complete(row)
    for key in ("runtime_s","initialization_runtime_s","search_runtime_s","iterations","native_cmax_s",
                "reference_calls","vnd_native_candidate_evaluations","final_feasible","tcp_gi_candidate_evaluations"):
        assert row[key]==before[key]
    assert row["initialization_diagnostic_runtime_s"]==3.


def test_spacing250_resume_cannot_confuse_method_or_cap(monkeypatch,spacing250_runner):
    from dataclasses import asdict
    runner=spacing250_runner;item=_spacing250_item()
    good=_spacing250_row(runner,runner.B)
    wrong=_spacing250_row(runner,runner.C);wrong["parameters"]=runner.base.json_text(asdict(runner.SETTINGS))
    monkeypatch.setattr(runner,"read_csv",lambda path:[good,wrong])
    completed,latest=runner.load_results([item])
    assert len(completed)==1 and len(latest)==2
    jobs=runner.pending_jobs([item],completed)
    assert len(jobs)==1 and jobs[0]["method"]==runner.C and not jobs[0]["initialization_only"]


def test_spacing250_parent_saves_on_interrupt_and_resume_does_not_repeat(monkeypatch,spacing250_runner):
    from concurrent.futures import Future,wait as real_wait
    runner=spacing250_runner;items=[_spacing250_item("r0"),_spacing250_item("r1")]
    completed={};submitted=[];interrupted=[False]
    class Pool:
        def __init__(self,**kwargs):assert kwargs["max_workers"]==1
        def submit(self,function,job,environment):
            submitted.append((job["item"]["raw"]["layout_id"],job["method"]))
            future=Future();future.set_result(_spacing250_row(runner,job["method"],job["item"]));return future
        def shutdown(self,**kwargs):pass
    def wait_once(*args,**kwargs):
        if not interrupted[0]:interrupted[0]=True;raise KeyboardInterrupt
        return real_wait(*args,**kwargs)
    def save(name,row,**kwargs):
        assert name=="results" and kwargs["fieldnames"]==runner.FIELDS
        completed[runner.row_key(row)]=row
    monkeypatch.setattr(runner,"summarize",lambda items:completed)
    monkeypatch.setattr(runner,"ProcessPoolExecutor",Pool)
    monkeypatch.setattr(runner,"wait",wait_once)
    monkeypatch.setattr(runner.base,"append_row",save)
    monkeypatch.setattr(runner.base,"repair_tail",lambda path:None)
    monkeypatch.setattr(runner.base,"resource_info",lambda workers:dict(cpu_workers=1,memory_budget_mb=2048.))
    runner.run(items,1)
    assert len(completed)==1
    runner.run(items,1)
    assert len(completed)==4
    assert submitted==[("r0",runner.B),("r0",runner.C),("r1",runner.B),("r1",runner.C)]


def test_spacing250_report_uses_actual_native_denominator_and_keeps_A_search_blank(monkeypatch,spacing250_runner):
    runner=spacing250_runner;items=[_spacing250_item("s0"),_spacing250_item("s1")]
    completed={}
    for i,item in enumerate(items):
        for method in runner.METHODS:
            row=_spacing250_row(runner,method,item)
            if method==runner.C:
                runner.put_phase(row,"search",dict(native_evaluations=10 if i==0 else 100,
                    initial_tcp_conflict=4 if i==0 else 10,dispatch_deadlock=1 if i==0 else 90,
                    feasible=5 if i==0 else 0,numeric_failure=0))
                row["initialization_feasible"]=1;row["initial_cmax_s"]=80.
            completed[runner.row_key(row)]=row
    captured=[]
    monkeypatch.setattr(runner,"load_results",lambda items:(completed,completed))
    monkeypatch.setattr(runner.base,"write_text",lambda path,text:captured.append(text))
    runner.summarize(items);text=captured[0]
    assert "91/110 (82.727%)" in text
    assert "|原生TCP评价|80|120|120|" in text
    assert "|TCP-GI部分插入TCP评价|不适用|不适用|8000|" in text
    assert "|精确搜索时间|未记录/无样本|" in text
    assert all(label in text for label in ("表1","表2","表3","表4","表5","尚未完成","跨环境","逐排样"))


def test_spacing250_failure_reason_uses_terminal_not_first_failure(monkeypatch,spacing250_runner):
    from types import SimpleNamespace
    runner=spacing250_runner
    result=SimpleNamespace(iterations=200000,termination_reason="ITERATION_LIMIT",certifier_calls=0,
        reference_calls=300060,actual_runtime=100.,initialization_time=2.,search_time=98.,
        schedule=None,initial_candidate=None,
        accounting=dict(vnd_native_candidate_evaluations=100000,vnd_unique_calls=200020,tcp_gi_candidate_evaluations=0),
        tcp_diagnostics=dict(initialization_feasible=False,
            initialization=dict(native_evaluations=60,initial_tcp_conflict=20,dispatch_deadlock=40,feasible=0,numeric_failure=0),
            search=dict(native_evaluations=300000,initial_tcp_conflict=100000,dispatch_deadlock=200000,feasible=0,numeric_failure=0),
            first_failure=dict(reason="dispatch_deadlock"),terminal_failure=dict(reason="initial_tcp_conflict")))
    monkeypatch.setattr(runner.base,"run_adapted_hga",lambda *args,**kwargs:result)
    monkeypatch.setattr(runner.base,"peak_working_set_mb",lambda:500.)
    row=runner.run_job(dict(item=_spacing250_item(),method=runner.B,initialization_only=False,saved=None),{})
    assert runner.full_complete(row) and row["terminal_failure_reason"]=="initial_tcp_conflict"
    assert row["final_deadlock"]==0




@pytest.fixture(scope="module")
def spacing500_runner():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/"scripts/run_hga_tcp_candidate_cap_2_spacing_0p3_500.py"
    spec=importlib.util.spec_from_file_location("spacing500_runner_test",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _spacing500_item():
    from types import SimpleNamespace
    return dict(raw=dict(layout_id="sample",geometry_seed=123,spacing_m=.3),
                atoms=150,stratum=1,spacing=.3,taskset=SimpleNamespace(parents=()))


def _spacing500_row(runner,item=None,feasible=True,cmax=100.):
    item=_spacing500_item() if item is None else item
    row=runner.common_row(item,"HGA-K2")
    row.update(result_source="reused_k2_100",status="FEASIBLE" if feasible else "NO_FEASIBLE_AFTER_FULL_BUDGET",
        iterations=200000,termination_reason="ITERATION_LIMIT",runtime_s=100.,
        initialization_runtime_s=2.,search_runtime_s=98.,reference_calls=300010,
        vnd_native_candidate_evaluations=100000,final_feasible=int(feasible),
        final_deadlock=0,terminal_failure_reason="" if feasible else "unknown",
        native_cmax_s=cmax if feasible else "",initialization_diagnostics_source="pending")
    runner.put_phase(row,"search",dict(native_evaluations=300000,initial_tcp_conflict=200000,
        dispatch_deadlock=99000,feasible=1000,numeric_failure=0))
    return row


def test_spacing500_actual_selection_keeps_all_completed_k2_and_fifty_per_layer(spacing500_runner):
    from collections import Counter
    runner=spacing500_runner
    items=runner.prepare()
    assert len(items)==len({item["raw"]["layout_id"] for item in items})==500
    assert Counter(item["stratum"] for item in items)=={layer:50 for layer in range(1,11)}
    reused=runner.existing_k2()
    retained=[item for item in items if item["raw"]["layout_id"] in reused]
    assert len(retained)==100 and Counter(item["stratum"] for item in retained)=={layer:10 for layer in range(1,11)}
    assert runner.EXCLUDED not in {item["raw"]["layout_id"] for item in items}
    completed,_=runner.load_results(items)
    assert sum(key[0]=="HGA-original" for key in completed)==500
    assert all(runner.full_complete(row) for row in completed.values())
    assert all(row["geometry_seed_source"]=="original_input_layout_id"
               for key,row in completed.items() if key[0]=="HGA-original")


def test_spacing500_selection_is_independent_of_outcome_and_input_order(monkeypatch,spacing500_runner):
    runner=spacing500_runner
    records={f"x{i:04}":dict(layout_id=f"x{i:04}",geometry_seed=i,spacing_m=.3,atoms=i//20+1) for i in range(3000)}
    history={}
    reused={}
    for i,(name,raw) in enumerate(records.items()):
        old=dict(layout_id=name,geometry_seed=i,atomic_task_count=raw["atoms"])
        history[(.3,name,runner.SEED)]=(old,None,None,None)
        if i%30==0:
            reused[name]=dict(geometry_seed=i,atomic_task_count=raw["atoms"],size_stratum=i//300+1)
    monkeypatch.setattr(runner,"make_item",lambda raw:dict(raw=raw,atoms=raw["atoms"],spacing=.3))
    monkeypatch.setattr(runner.base,"check_spacing",lambda *args:None)
    first=runner.select_500(records,history,reused)
    for entry in history.values():
        entry[0].update(final_feasible=0,native_cmax_s=9999999.,terminal_failure_reason="dispatch_deadlock")
    second=runner.select_500(dict(reversed(list(records.items()))),history,reused)
    assert [item["raw"]["layout_id"] for item in first]==[item["raw"]["layout_id"] for item in second]


@pytest.mark.parametrize("remaining,numeric,expected",[(0,None,(0,0)),(2,None,("",2)),(2,1,(1,1))])
def test_spacing500_missing_numeric_category_remains_unclassified(spacing500_runner,remaining,numeric,expected):
    detail=dict(native_evaluations=10+remaining,initial_tcp_conflict=4,dispatch_deadlock=5,feasible=1)
    if numeric is not None:detail["numeric_failure"]=numeric
    result=spacing500_runner.phase_counts(detail)
    assert (result["numeric_failure"],result["unclassified"])==expected


def test_spacing500_rejects_negative_phase_residual(spacing500_runner):
    with pytest.raises(ValueError):
        spacing500_runner.phase_counts(dict(native_evaluations=5,initial_tcp_conflict=4,dispatch_deadlock=5,feasible=1))


def test_spacing500_history_rejects_unlimited_tcp_vnd_even_with_none_parameter(monkeypatch,spacing500_runner):
    import copy,json
    runner=spacing500_runner
    entry=next(iter(runner.history_records().values()))
    saved=copy.deepcopy(entry[1]);detail=json.loads(saved["diagnostic"])
    detail["search_accounting"]["vnd_native_candidate_evaluations"]=1
    saved["diagnostic"]=json.dumps(detail)
    monkeypatch.setattr(runner,"read_csv",lambda path:[saved] if path.name=="hga.csv" else [])
    assert runner.history_records()=={}


def test_spacing500_old_first_failure_is_not_a_terminal_reason(spacing500_runner):
    import copy
    runner=spacing500_runner
    history=runner.history_records()
    item=next(item for item in runner.prepare() if not history[(.3,item["raw"]["layout_id"],runner.SEED)][0]["final_feasible"])
    entry=copy.deepcopy(history[(.3,item["raw"]["layout_id"],runner.SEED)])
    entry[2]["tcp_diagnostics"].pop("terminal_failure",None)
    entry[2]["tcp_diagnostics"]["first_failure"]={"reason":"dispatch_deadlock"}
    row=runner.import_history(item,entry)
    assert row["terminal_failure_reason"]=="unknown" and row["final_deadlock"] is None


@pytest.mark.parametrize("init_only",[False,True])
def test_spacing500_worker_exact_parameters_and_initialization_preserves_full_result(monkeypatch,spacing500_runner,init_only):
    import math
    from types import SimpleNamespace
    runner=spacing500_runner
    item=_spacing500_item()
    saved=_spacing500_row(runner,item)
    before=dict(saved)
    init=dict(native_evaluations=10,initial_tcp_conflict=4,dispatch_deadlock=6,feasible=0,numeric_failure=0)
    search=dict(native_evaluations=0 if init_only else 300000,initial_tcp_conflict=0 if init_only else 200000,
                dispatch_deadlock=0 if init_only else 99000,feasible=0 if init_only else 1000,numeric_failure=0)
    calls=[]
    result=SimpleNamespace(certifier_calls=0,reference_calls=10 if init_only else 300010,
        accounting=dict(tcp_gi_candidate_evaluations=0,vnd_native_candidate_evaluations=20,vnd_unique_calls=20),
        iterations=0 if init_only else 200000,termination_reason="INITIALIZATION_ONLY" if init_only else "ITERATION_LIMIT",
        tcp_diagnostics=dict(initialization=init,search=search,initialization_feasible=False,
            first_failure={"reason":"dispatch_deadlock"},terminal_failure={"reason":"initial_tcp_conflict"}),
        actual_runtime=3.,initialization_time=2.,search_time=1.,schedule=None)
    def call(parents,config,settings,**kwargs):
        calls.append(kwargs)
        assert config is runner.CONFIG and settings is runner.SETTINGS
        assert settings.vnd_tcp_candidate_cap==2 and settings.max_iterations==200000
        assert settings.vnd_candidate_cap is None and settings.vnd_max_passes is None
        assert (settings.mu,settings.lambda_size,settings.alpha,settings.initialization_reference_limit)==(20,10,20,20)
        assert settings.direction_encoding=="EXPLICIT" and settings.vnd_objective=="ROUTE_CYCLE"
        return result
    monkeypatch.setattr(runner.base,"run_adapted_hga",call)
    monkeypatch.setattr(runner.base,"peak_working_set_mb",lambda:500.)
    row=runner.run_job(dict(item=item,initialization_only=init_only,saved=saved if init_only else None),{})
    assert len(calls)==1 and calls[0]["init_mode"]=="original"
    assert calls[0]["initialization_only"] is init_only
    assert calls[0]["seed"]==20261129 and math.isinf(calls[0]["time_limit"])
    assert calls[0]["checkpoints"]==() and calls[0]["certify"] is False
    assert calls[0]["candidate_evaluator"] is runner.base.priority_schedule
    assert runner.full_complete(row) and runner.initial_complete(row)
    if init_only:
        for key in ("runtime_s","initialization_runtime_s","search_runtime_s","iterations","status",
                    "reference_calls","vnd_native_candidate_evaluations","final_feasible","terminal_failure_reason","native_cmax_s"):
            assert row[key]==before[key]
        assert row["initialization_diagnostic_runtime_s"]==3.
        assert row["search.native_evaluations"]==before["search.native_evaluations"]
    else:
        assert row["terminal_failure_reason"]=="initial_tcp_conflict" and row["final_deadlock"]==0


def test_spacing500_initialization_replay_count_mismatch_is_not_silently_used(monkeypatch,spacing500_runner):
    from types import SimpleNamespace
    runner=spacing500_runner;item=_spacing500_item();saved=_spacing500_row(runner,item)
    result=SimpleNamespace(certifier_calls=0,reference_calls=11,iterations=0,termination_reason="INITIALIZATION_ONLY",
        accounting=dict(tcp_gi_candidate_evaluations=0,vnd_native_candidate_evaluations=20,vnd_unique_calls=20),
        tcp_diagnostics=dict(initialization=dict(native_evaluations=11),search=dict(native_evaluations=0)))
    monkeypatch.setattr(runner.base,"run_adapted_hga",lambda *args,**kwargs:result)
    monkeypatch.setattr(runner.base,"peak_working_set_mb",lambda:500.)
    row=runner.run_job(dict(item=item,initialization_only=True,saved=saved),{})
    assert "differs from the saved full run" in row["initialization_diagnostic_error"]
    assert runner.full_complete(row) and not runner.initial_complete(row)


def test_spacing500_resume_updates_diagnostics_without_rescheduling_full_k2(monkeypatch,spacing500_runner):
    runner=spacing500_runner;item=_spacing500_item()
    saved=_spacing500_row(runner,item)
    enriched=dict(saved,initialization_feasible="0",initialization_diagnostics_source="initialization_only_rerun")
    runner.put_phase(enriched,"initialization",dict(native_evaluations=10,initial_tcp_conflict=4,dispatch_deadlock=6,feasible=0,numeric_failure=0))
    failed=dict(saved,initialization_diagnostic_error="interrupted")
    monkeypatch.setattr(runner,"read_csv",lambda path:[saved,failed,enriched])
    completed,_=runner.load_results([item])
    assert len(completed)==1 and runner.pending_jobs([item],completed)==[]
    assert len(runner.pending_jobs([item],{runner.row_key(saved):saved}))==1
    assert runner.pending_jobs([item],{runner.row_key(saved):saved})[0]["initialization_only"] is True
    assert runner.pending_jobs([item],{},only_initialization=True)==[]


def test_spacing500_cmax_uses_per_pair_changes_and_common_feasible_only(spacing500_runner):
    runner=spacing500_runner
    pairs=[({"final_feasible":1,"native_cmax_s":100.},{"final_feasible":1,"native_cmax_s":90.}),
           ({"final_feasible":1,"native_cmax_s":1000.},{"final_feasible":1,"native_cmax_s":1200.}),
           ({"final_feasible":0,"native_cmax_s":""},{"final_feasible":1,"native_cmax_s":100.}),
           ({"final_feasible":1,"native_cmax_s":100.},{"final_feasible":0,"native_cmax_s":""})]
    stats=runner.pair_statistics(pairs)
    assert stats["better"]==stats["worse"]==1 and stats["equal"]==0
    assert sum(stats["changes"])/len(stats["changes"])==pytest.approx(5.)
    assert stats["outcomes"]=={"both":2,"old_only":1,"k2_only":1}




def test_spacing500_parent_saves_inflight_after_interrupt_and_resume_skips_it(monkeypatch,spacing500_runner):
    from concurrent.futures import Future,wait as real_wait
    runner=spacing500_runner
    items=[]
    for number in range(3):
        item=_spacing500_item();item["raw"]=dict(item["raw"],layout_id=f"resume_{number}")
        items.append(item)
    completed={};submitted=[]
    class Pool:
        def __init__(self,**kwargs):assert kwargs["max_workers"]==1
        def submit(self,function,job,environment):
            item=job["item"];submitted.append(item["raw"]["layout_id"])
            row=_spacing500_row(runner,item)
            row.update(initialization_feasible=0,initialization_diagnostics_source="full_run")
            runner.put_phase(row,"initialization",dict(native_evaluations=10,
                initial_tcp_conflict=4,dispatch_deadlock=6,feasible=0,numeric_failure=0))
            future=Future();future.set_result(row);return future
        def shutdown(self,**kwargs):pass
    interrupted=[False]
    def wait_once(*args,**kwargs):
        if not interrupted[0]:
            interrupted[0]=True;raise KeyboardInterrupt
        return real_wait(*args,**kwargs)
    def save(name,row,**kwargs):
        assert name=="results" and kwargs["fieldnames"]==runner.FIELDS
        completed[runner.row_key(row)]=row
    monkeypatch.setattr(runner,"summarize",lambda items:completed)
    monkeypatch.setattr(runner,"ProcessPoolExecutor",Pool)
    monkeypatch.setattr(runner,"wait",wait_once)
    monkeypatch.setattr(runner.base,"append_row",save)
    monkeypatch.setattr(runner.base,"repair_tail",lambda path:None)
    monkeypatch.setattr(runner.base,"resource_info",lambda workers:dict(cpu_workers=1,memory_budget_mb=2048.))
    runner.run_jobs(items,1)
    assert len(completed)==1 and submitted==["resume_0"]
    runner.run_jobs(items,1)
    assert len(completed)==3 and submitted==["resume_0","resume_1","resume_2"]



def test_spacing500_report_compares_paired_rows_and_keeps_unknown_terminal_unknown(monkeypatch,spacing500_runner):
    runner=spacing500_runner
    items=[];completed={}
    for i in range(3):
        item=_spacing500_item();item["raw"]=dict(item["raw"],layout_id=f"report_{i}");items.append(item)
        old=_spacing500_row(runner,item,feasible=i==0)
        old["method"]="HGA-original"
        old["initialization_feasible"]=0;old["initialization_diagnostics_source"]="historical_tcp_diagnostics"
        runner.put_phase(old,"initialization",dict(native_evaluations=10,initial_tcp_conflict=4,dispatch_deadlock=6,feasible=0,numeric_failure=0))
        completed[runner.row_key(old)]=old
        if i<2:
            new=dict(old,method="HGA-K2")
            completed[runner.row_key(new)]=new
    runner.put_phase(completed[("HGA-original","report_0",runner.SEED)],"search",
        dict(native_evaluations=10,initial_tcp_conflict=4,dispatch_deadlock=1,feasible=5,numeric_failure=0))
    runner.put_phase(completed[("HGA-original","report_1",runner.SEED)],"search",
        dict(native_evaluations=100,initial_tcp_conflict=10,dispatch_deadlock=90,feasible=0,numeric_failure=0))
    captured=[]
    monkeypatch.setattr(runner,"load_results",lambda items:(completed,completed))
    monkeypatch.setattr(runner.base,"write_text",lambda path,text:captured.append(text))
    runner.summarize(items)
    text=captured[0]
    assert "旧版完整历史 3/500；K2完整结果 2/500" in text
    assert "91/110 (82.727%)" in text
    assert "原因未知，比例不确定" in text
    assert all(name in text for name in ("表1","表2","表3","表4","表5","跨环境","500组尚未完成"))


def _fixed_tcp_hga_fixture():
    import mrta_baselines.hga as h
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    parents=(ParentWeld('a',(1.,10.),(2.,10.)),ParentWeld('b',(18.,10.),(19.,10.)),
             ParentWeld('c',(1.,2.),(2.,2.)),ParentWeld('d',(18.,2.),(19.,2.)))
    ts=generate_taskset(parents,TCP_SCIENTIFIC_CONFIG_V1)
    w=h._HGAWorkspace(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,TCP_SCOPE_V1,patterns=ts.patterns)
    return ts,w


@pytest.mark.parametrize('outcomes,expected',[
    (((10.,0),),0),
    (((float('inf'),1),(10.,0)),1),
    (((float('inf'),1),(float('inf'),2)),1),
    (((float('inf'),1),(float('inf'),1)),0),
])
def test_tcp_gi_checks_at_most_two_greedy_insertions_and_uses_existing_progress(monkeypatch,outcomes,expected):
    import numpy as np
    import mrta_baselines.hga as h
    routes=[np.array([0]),np.array([1]),np.empty(0,np.int64),np.empty(0,np.int64)]
    bits=[np.zeros(len(route),np.int64) for route in routes]
    starts=np.arange(3,dtype=np.int64);stops=starts+1
    lookup=np.full((4,4),-1,np.int64)
    for node in range(3):lookup[node,node+1]=node
    eligible=np.ones((3,4),np.bool_);travel=np.zeros((3,3,2,2));processing=np.ones(3)
    args=(2,routes,bits,eligible,travel,processing,starts,stops,lookup,False)
    options=h._fixed_insert_candidates(*args)
    np.testing.assert_array_equal(options,np.array([[2,0,0],[2,0,1]]))
    assert h._insert_fixed_oriented(*args)==tuple(options[0])
    calls=[]
    def native(candidate,ds,*unused):
        index=len(calls);calls.append(h._oriented_identity(candidate,ds))
        value,done=outcomes[index];operations=[]
        for route in candidate:
            count=min(done,len(route));done-=count
            rows=np.zeros((count,9));rows[:,8]=3.;rows[:,6]=1.
            operations.append(rows)
        return value,operations,np.zeros(4)
    monkeypatch.setattr(h,'tcp_fixed_arrays',native)
    result=h._tcp_gi_fixed_insertion.py_func(2,routes,bits,eligible,travel,processing,
        np.zeros((3,2,2)),np.ones(7),starts,stops,lookup,False)
    assert result[:3]==tuple(options[expected]) and result[3]==len(calls)==len(outcomes)
    assert len(calls)<=2


def test_tcp_gi_top_candidates_match_materialized_original_greedy_costs():
    import numpy as np
    import mrta_baselines.hga as h
    _,w=_fixed_tcp_hga_fixture()
    routes=[np.empty(0,np.int64) for _ in range(4)];bits=[x.copy() for x in routes]
    for node in w.atomic_nodes:
        options=h._fixed_insert_candidates(node,routes,bits,w.eligible,w.travel,w.processing,
            w.fixed_starts,w.fixed_stops,w.fixed_lookup,False)
        original=h._insert_fixed_oriented(node,routes,bits,w.eligible,w.travel,w.processing,
            w.fixed_starts,w.fixed_stops,w.fixed_lookup,False)
        assert original==tuple(options[0])
        ranked=[]
        current=[h._oriented_route_cost(r,d,w.travel,w.processing) for r,d in zip(routes,bits)]
        for r in range(4):
            for k in range(len(routes[r])+1):
                for bit in (0,1):
                    candidate=[x.copy() for x in routes];ds=[x.copy() for x in bits]
                    h._put_oriented(candidate,ds,int(node),bit,r,k)
                    candidate,ds=h._merge_fixed_arrays(candidate,ds,w.fixed_starts,w.fixed_stops,w.fixed_lookup)
                    if not all(w.eligible[n,robot] for robot,route in enumerate(candidate) for n in route):continue
                    costs=[h._oriented_route_cost(route,directions,w.travel,w.processing)
                           for route,directions in zip(candidate,ds)]
                    ranked.append((max(costs),costs[r]-current[r],r,k,bit))
        ranked.sort()
        assert [tuple(row) for row in options]==[row[2:] for row in ranked[:2]]
        h._put_oriented(routes,bits,int(node),int(original[2]),int(original[0]),int(original[1]))
        routes,bits=h._merge_fixed_arrays(routes,bits,w.fixed_starts,w.fixed_stops,w.fixed_lookup)


@pytest.mark.parametrize('cost',(float('inf'),float('nan')))
def test_tcp_gi_greedy_prefix_preserves_original_nonfinite_sentinel(cost):
    import numpy as np
    import mrta_baselines.hga as h
    routes=[np.empty(0,np.int64) for _ in range(4)];bits=[x.copy() for x in routes]
    lookup=np.full((2,2),-1,np.int64);lookup[0,1]=0
    args=(0,routes,bits,np.ones((1,4),np.bool_),np.zeros((1,1,2,2)),np.array([cost]),
          np.array([0]),np.array([1]),lookup,False)
    assert h._insert_fixed_oriented(*args)==(-1,0,0)
    assert not len(h._fixed_insert_candidates(*args))


def test_tcp_gi_keeps_random_task_order_for_every_initial_individual(monkeypatch):
    import math,random
    import mrta_baselines.hga as h
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    ts,_=_fixed_tcp_hga_fixture();orders=[];OriginalRandom=random.Random
    class ObserveShuffle(OriginalRandom):
        def shuffle(self,values):
            super().shuffle(values);orders.append(tuple(values))
    monkeypatch.setattr(h.random,'Random',ObserveShuffle)
    settings=h.AdaptedHGAConfig(mu=20,lambda_size=10,alpha=2,max_iterations=1,
        initialization_reference_limit=20,vnd_objective='ROUTE_CYCLE')
    results=[]
    for mode in ('original','tcp_gi'):
        orders.clear()
        result=h.run_adapted_hga(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,seed=20261129,
            time_limit=math.inf,scope=TCP_SCOPE_V1,checkpoints=(),certify=False,
            fixed_taskset=ts,init_mode=mode,initialization_only=True)
        results.append((list(orders),result))
        assert len(orders)==20 and result.iterations==0
        assert result.accounting['vnd_unique_calls']+result.accounting['vnd_cache_hits']==20
    assert results[0][0]==results[1][0]
    assert results[0][1].accounting['tcp_gi_candidate_evaluations']==0
    assert 20*len(ts.tasks)<=results[1][1].accounting['tcp_gi_candidate_evaluations']<=40*len(ts.tasks)
    with pytest.raises(ValueError,match='original or tcp_gi'):
        h.run_adapted_hga(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,seed=7,
            time_limit=math.inf,scope=TCP_SCOPE_V1,fixed_taskset=ts,init_mode='iafgi')


@pytest.fixture
def tcp_gi_runner():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/run_hga_tcp_gi_k2_100.py'
    spec=importlib.util.spec_from_file_location('tcp_gi_runner_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def _gi_test_row(runner,job,feasible=True,cmax=100.):
    row=runner.job_row(job);initial=job['phase']=='rule_check'
    row.update(status='FEASIBLE' if feasible else
        'NO_FEASIBLE_INITIALIZATION' if initial else 'NO_FEASIBLE_AFTER_FULL_BUDGET',
        initialization_feasible=int(feasible),initial_cmax_s=cmax if feasible else '',
        final_feasible=int(feasible),final_deadlock=int(not initial and not feasible),
        terminal_failure_reason='' if feasible else 'dispatch_deadlock',native_cmax_s=cmax if feasible else '',
        runtime_s=10.,initialization_runtime_s=10. if initial else 2.,
        search_runtime_s=0. if initial else 8.,tcp_gi_candidate_evaluations=80 if job['method']=='HGA-TCP-GI' else 0,
        vnd_native_candidate_evaluations=50,iterations=0 if initial else 200000,
        termination_reason='INITIALIZATION_ONLY' if initial else 'ITERATION_LIMIT')
    return row


@pytest.mark.parametrize('case',('no_common','worse_cmax','lost_feasibility','noninferior'))
def test_tcp_gi_rule_choice_is_based_on_twenty_actual_initializations(tcp_gi_runner,case):
    runner=tcp_gi_runner;items=[_hga_k2_item(f'rule_{i}') for i in range(20)]
    completed={}
    for job in runner.rule_jobs(items):
        feasible=case!='no_common'
        if case=='lost_feasibility' and job['shortest'] and job['item'] is items[0]:feasible=False
        cmax=101. if case=='worse_cmax' and job['shortest'] and job['item'] is items[0] else 100.
        row=_gi_test_row(runner,job,feasible,cmax)
        assert runner.complete(row)
        completed[runner.key(row)]=row
    choice,reason,pairs=runner.choose_rule(items,completed)
    assert choice==(case=='noninferior') and len(pairs)==20
    if case=='no_common':assert '没有共同可行' in reason


@pytest.mark.parametrize('method',('HGA-original','HGA-TCP-GI'))
def test_tcp_gi_runner_preserves_unlimited_vnd_and_full_ga_settings(monkeypatch,tcp_gi_runner,method):
    from types import SimpleNamespace
    runner=tcp_gi_runner;job=dict(item=_hga_k2_item(),phase='full',method=method,shortest=False);seen=[]
    def run(parents,config,settings,**kwargs):
        seen.append((settings,kwargs))
        assert settings.vnd_tcp_candidate_cap is settings.vnd_candidate_cap is settings.vnd_max_passes is None
        assert settings.mu==20 and settings.max_iterations==200000
        assert kwargs['init_mode']==runner.METHODS[method]
        assert not kwargs['initialization_only'] and kwargs['time_limit']==float('inf')
        return SimpleNamespace(schedule=SimpleNamespace(feasible=True,cmax=100.),
            initial_candidate=SimpleNamespace(metrics=SimpleNamespace(cmax=110.)),
            tcp_diagnostics=dict(terminal_failure=None,initialization_feasible=True),
            accounting=dict(tcp_gi_candidate_evaluations=80 if method=='HGA-TCP-GI' else 0,
                            vnd_native_candidate_evaluations=50),
            actual_runtime=10.,initialization_time=2.,search_time=8.,
            iterations=200000,termination_reason='ITERATION_LIMIT',certifier_calls=0)
    monkeypatch.setattr(runner.hga,'run_adapted_hga',run)
    row=runner.run_job(job,{})
    assert len(seen)==1 and runner.complete(row)
    assert row['tcp_gi_candidate_cap']==(2 if method=='HGA-TCP-GI' else 0)
    assert row['vnd_tcp_candidate_cap']=='None' and row['initial_cmax_s']==110.


def test_tcp_gi_rule_rows_do_not_count_as_formal_and_resume_is_exact(monkeypatch,tmp_path,tcp_gi_runner):
    runner=tcp_gi_runner;item=_hga_k2_item()
    for name,value in (('RESULTS',tmp_path),('CSV_PATH',tmp_path/'results.csv'),('SUMMARY_PATH',tmp_path/'summary.md')):
        monkeypatch.setattr(runner,name,value)
    runner.ensure_csv()
    rule=runner.rule_jobs([item])[0];full=runner.full_jobs([item],False)[0]
    row=_gi_test_row(runner,rule)
    runner.base.append_row('results',row,directory=tmp_path,fieldnames=runner.FIELDS)
    completed,_=runner.read_rows()
    assert runner.key(row) in completed and runner.key(runner.job_row(full)) not in completed
    with runner.CSV_PATH.open('ab') as stream:stream.write(b'incomplete-tail')
    runner.ensure_csv()
    assert not runner.CSV_PATH.read_bytes().endswith(b'incomplete-tail')
    monkeypatch.setattr(runner,'ProcessPoolExecutor',lambda **kwargs:pytest.fail('completed initialization ran again'))
    assert runner.run_jobs([rule],1,[item],[item])


def test_tcp_gi_continues_into_evolution_and_existing_vnd():
    import math
    import mrta_baselines.hga as h
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    ts,_=_fixed_tcp_hga_fixture()
    # A four-task unit fixture, never one of the formal 500 layouts.
    settings=h.AdaptedHGAConfig(mu=2,lambda_size=2,alpha=2,max_iterations=4,
        initialization_reference_limit=2,vnd_objective='ROUTE_CYCLE')
    result=h.run_adapted_hga(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,seed=20261129,
        time_limit=math.inf,scope=TCP_SCOPE_V1,checkpoints=(),certify=False,
        candidate_evaluator=h.priority_schedule,fixed_taskset=ts,init_mode='tcp_gi',initialization_only=False)
    assert result.iterations==4 and result.termination_reason=='ITERATION_LIMIT'
    assert result.accounting['vnd_unique_calls']+result.accounting['vnd_cache_hits']==settings.mu+4
    observed=result.tcp_diagnostics['search']['native_evaluations']
    assert result.reference_calls-result.initial_reference_calls==observed and result.certifier_calls==0
    assert observed>=0  # Actual calls include screened VND proposals; cache hits add none.


def test_neighbor_constraints_m1_all_qualified_robots_slots_and_directions(monkeypatch):
    import numpy as np
    import mrta_baselines.hga as h
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.tcp_scheduler import numeric_parameters
    routes=[np.array([0,1]),np.array([2]),np.empty(0,dtype=np.int64),np.empty(0,dtype=np.int64)]
    bits=[np.zeros(len(route),np.int64) for route in routes]
    travel=np.zeros((3,3,2,2));processing=np.ones(3);eligible=np.ones((3,4),dtype=np.bool_)
    seen=[]
    def reject(state,candidate,ds,*unused):
        if len(candidate[0])==1:
            moved=next(node for node in (0,1) if node not in candidate[0])
            for r in (1,2,3):
                if moved in candidate[r]:
                    k=list(candidate[r]).index(moved);seen.append((moved,r,k,int(ds[r][k])))
        return False
    monkeypatch.setattr(h,'_vnd_tcp_candidate',reject)
    state=h._vnd_tcp_state();h._vnd_tcp_current(state,np.inf,[np.empty((0,9)) for _ in range(4)],routes,np.zeros(4))
    h._vnd_oriented_arrays.py_func(routes,bits,travel,processing,np.zeros((3,2,2)),eligible,np.arange(3),
        np.tile(np.arange(3),(3,1)),numeric_parameters(TCP_SCIENTIFIC_CONFIG_V1),3,0,0,
        h._oriented_scratch(3,3),np.zeros(4,np.int64),route_objective=True,native_state=state)
    expected={(u,r,k,bit) for u in (0,1) for r in (1,2,3) for k in range(len(routes[r])+1) for bit in (0,1)}
    assert expected<=set(seen)


@pytest.mark.parametrize('move',(2,3,5,6))
def test_neighbor_constraints_whole_segments_check_internal_qualification(move):
    import numpy as np
    import mrta_baselines.hga as h
    routes=[np.array([0,1,2,3]),np.empty(0,np.int64),np.array([4,5,6,7]),np.empty(0,np.int64)]
    ds=[np.zeros(len(route),np.int64) for route in routes]
    eligible=np.ones((8,4),np.bool_);scratch=h._oriented_scratch(8,8)
    # Mark an interior atom, not merely the endpoints of a transferred fragment.
    eligible[1,2]=False;eligible[5,0]=False
    for r in range(4):h._refresh_oriented_route(r,routes[r],ds[r],np.zeros((8,8,2,2)),np.ones(8),eligible,scratch)
    iu,iv=(1,1) if move in (2,3) else (0,2) if move==5 else (0,0)
    a,b=h._move_segments(routes,move,0,iu,2,iv)
    assert not np.isfinite(h._oriented_segment_cost(a,0,scratch,np.zeros((8,8,2,2)),np.arange(8)))
    assert not np.isfinite(h._oriented_segment_cost(b,2,scratch,np.zeros((8,8,2,2)),np.arange(8)))
    eligible[:]=True
    for r in range(4):h._refresh_oriented_route(r,routes[r],ds[r],np.zeros((8,8,2,2)),np.ones(8),eligible,scratch)
    assert np.isfinite(h._oriented_segment_cost(a,0,scratch,np.zeros((8,8,2,2)),np.arange(8)))
    assert np.isfinite(h._oriented_segment_cost(b,2,scratch,np.zeros((8,8,2,2)),np.arange(8)))


def test_neighbor_constraints_tcp_veto_and_existing_deadlock_progress(monkeypatch):
    import numpy as np
    import mrta_baselines.hga as h
    routes=[np.array([0,1]),np.array([2,3]),np.empty(0,np.int64),np.empty(0,np.int64)]
    bits=[np.zeros(len(route),np.int64) for route in routes]
    empty=[np.empty((0,9)) for _ in range(4)]
    def operations(count):
        rows=np.zeros((count,9));rows[:,8]=3.;rows[:,6]=np.arange(1,count+1)
        return [rows,*empty[1:]]
    state=h._vnd_tcp_state();h._vnd_tcp_current(state,100.,operations(1),routes,np.ones(4))
    outcomes=iter(((np.inf,operations(2),np.full(4,2.)),(np.inf,operations(2),np.full(4,2.)),
        (np.inf,empty,np.zeros(4)),(90.,operations(4),np.full(4,90.))))
    calls=[]
    def native(*unused):calls.append(1);return next(outcomes)
    monkeypatch.setattr(h,'tcp_fixed_arrays',native)
    assert not h._vnd_tcp_candidate.py_func(state,routes,bits,None,None,None)
    assert state[0][0]==100.
    h._vnd_tcp_current(state,np.inf,operations(1),routes,np.ones(4))
    assert h._vnd_tcp_candidate.py_func(state,routes,bits,None,None,None)
    assert sum(len(rows) for rows in state[1][:4])==2
    assert not h._vnd_tcp_candidate.py_func(state,routes,bits,None,None,None)
    assert h._vnd_tcp_candidate.py_func(state,routes,bits,None,None,None)
    assert state[0][0]==90. and len(calls)==4
    assert list(state[4])==[1,2,1,0]


def test_neighbor_constraints_merged_original_insertion_qualifies_union():
    import numpy as np
    import mrta_baselines.hga as h
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    ts=generate_taskset((ParentWeld('p',(0.,9.),(6.6,9.)),),TCP_SCIENTIFIC_CONFIG_V1)
    w=h._HGAWorkspace(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,TCP_SCOPE_V1,patterns=ts.patterns)
    first,second=map(int,w.atomic_nodes[:2]);union=w.fixed_lookup[w.fixed_starts[first],w.fixed_stops[second]]
    eligible=w.eligible.copy();eligible[union,0]=False
    routes=[np.array([second]),np.empty(0,np.int64),np.empty(0,np.int64),np.empty(0,np.int64)]
    ds=[np.zeros(len(route),np.int64) for route in routes]
    r,_,_=h._insert_fixed_oriented(first,routes,ds,eligible,w.travel,w.processing,w.fixed_starts,w.fixed_stops,w.fixed_lookup,False)
    assert r==1
    choices=h._fixed_insert_candidates(first,routes,ds,eligible,w.travel,w.processing,
        w.fixed_starts,w.fixed_stops,w.fixed_lookup,False)
    assert len(choices)==2 and set(choices[:,0])=={1}



@pytest.mark.parametrize('tcp_cap',(None,2))
def test_neighbor_constraints_full_hga_reuses_initial_and_final_native_arrays(monkeypatch,tcp_cap):
    import math
    import mrta_baselines.hga as h
    import mrta_baselines.wag_vns as wag
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    ts,_=_fixed_tcp_hga_fixture();original=wag._priority_arrays;keys=[]
    def native(routes,travel,processing,points,parameters,ds=None,**kwargs):
        keys.append(tuple(tuple(zip(map(int,route),map(int,bits))) for route,bits in zip(routes,ds)))
        return original(routes,travel,processing,points,parameters,ds,**kwargs)
    def forbidden(*args,**kwargs):
        raise AssertionError('post-VND or final native evaluation was repeated')
    monkeypatch.setattr(wag,'_priority_arrays',native)
    monkeypatch.setattr(h,'_priority_arrays',forbidden)
    settings=h.AdaptedHGAConfig(mu=2,lambda_size=2,alpha=2,max_iterations=3,
        initialization_reference_limit=2,vnd_objective='ROUTE_CYCLE',vnd_tcp_candidate_cap=tcp_cap)
    result=h.run_adapted_hga(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,seed=20261129,
        time_limit=math.inf,scope=TCP_SCOPE_V1,checkpoints=(),certify=False,
        candidate_evaluator=h.priority_schedule,fixed_taskset=ts,init_mode='original')
    assert result.iterations==3 and result.certifier_calls==0
    assert result.schedule is not None and result.schedule.feasible
    assert sum(op.kind.value=='WELD' for op in result.schedule.operations)==len(ts.tasks)
    assert len(keys)==len(set(keys)) and len(keys)<=settings.mu
    assert sum(result.tcp_diagnostics[phase]['native_evaluations'] for phase in ('initialization','search'))==result.reference_calls
    if tcp_cap is not None:
        assert result.accounting['vnd_native_candidate_evaluations']<=tcp_cap*result.accounting['vnd_unique_calls']


@pytest.mark.parametrize('cached_baseline',(False,True))
@pytest.mark.parametrize('second_accept',(False,True))
@pytest.mark.parametrize('tcp_cap',(None,2))
def test_vnd_tcp_budget_spans_passes_and_returns_last_accepted_native(
        monkeypatch,cached_baseline,second_accept,tcp_cap):
    import numpy as np
    import mrta_baselines.hga as h
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.tcp_scheduler import numeric_parameters
    routes=[np.arange(8,dtype=np.int64),*[np.empty(0,np.int64) for _ in range(3)]]
    bits=[np.zeros(len(route),np.int64) for route in routes]
    travel=np.zeros((8,8,2,2));processing=np.ones(8);eligible=np.ones((8,4),np.bool_)
    eligible[0,1]=False  # Screened proposals must not spend the TCP budget.
    state=h._vnd_tcp_state();hits=np.zeros(4,np.int64)
    native_calls=[];candidate_calls=[];passes=[];accepted=[]
    original_collect=h._collect_oriented_candidates
    original_candidate=h._vnd_tcp_candidate.py_func
    def collect(*args):
        passes.append(1)
        return original_collect(*args)
    def native(rs,ds,*unused):
        stamp=len(native_calls)+1
        ops=[]
        for route,directions in zip(rs,ds):
            rows=np.zeros((len(route),9))
            rows[:,0]=route;rows[:,1]=directions;rows[:,6]=stamp;rows[:,8]=3.
            ops.append(rows)
        value=np.inf if len(candidate_calls)==2 and not second_accept else 100.-stamp
        result=value,ops,np.full(4,float(stamp))
        native_calls.append(result)
        return result
    def candidate(st,rs,ds,*args):
        assert all(eligible[node,r] for r,route in enumerate(rs) for node in route)
        candidate_calls.append((len(passes),h._oriented_identity(rs,ds)))
        keep=original_candidate(st,rs,ds,*args)
        if keep:accepted.append((candidate_calls[-1][1],native_calls[-1]))
        return keep
    monkeypatch.setattr(h,'_collect_oriented_candidates',collect)
    monkeypatch.setattr(h,'_vnd_tcp_candidate',candidate)
    monkeypatch.setattr(h,'tcp_fixed_arrays',native)
    if cached_baseline:
        value,ops,completion=native(routes,bits)
        h._vnd_tcp_current(state,value,ops,routes,completion)
    initial_calls=len(native_calls)
    settings=h.AdaptedHGAConfig(vnd_objective='ROUTE_CYCLE',vnd_tcp_candidate_cap=tcp_cap)
    result=h._vnd_oriented_arrays.py_func(routes,bits,travel,processing,np.zeros((8,2,2)),
        eligible,np.arange(8),np.tile(np.arange(8),(8,1)),numeric_parameters(TCP_SCIENTIFIC_CONFIG_V1),
        8,0,0,h._oriented_scratch(8,8),hits,route_objective=True,native_state=state,
        tcp_candidate_cap=settings.vnd_tcp_candidate_cap or 0)
    assert candidate_calls[0][0]==1 and candidate_calls[1][0]==2
    assert len(candidate_calls)==hits[3]
    assert len(native_calls)-initial_calls==len(candidate_calls)+int(not cached_baseline)
    if tcp_cap==2:
        assert len(candidate_calls)==2 and len(passes)==2
        assert result[4]==1+int(second_accept)
        assert not result[5] and not result[6]  # Independent of existing structural caps.
    else:
        assert len(candidate_calls)>2 and len(passes)>2
    identity,expected=accepted[-1]
    assert h._oriented_identity(*result[:2])==identity
    assert tuple(tuple(map(int,route)) for route in state[2][:4])==tuple(
        tuple(node for node,direction in route) for route in identity)
    assert state[0][0]==expected[0]
    for actual,wanted in zip(state[1][:4],expected[1]):np.testing.assert_array_equal(actual,wanted)
    np.testing.assert_array_equal(state[3],expected[2])


@pytest.fixture
def hga_k2_entry():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/run_hga_tcp_candidate_cap_2_validation_100.py'
    spec=importlib.util.spec_from_file_location('hga_k2_validation_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def _hga_k2_item(name='mock_0',spacing=.3):
    from types import SimpleNamespace
    return dict(spacing=spacing,raw=dict(layout_id=name,geometry_seed=11),
        taskset=SimpleNamespace(parents=(),tasks=tuple(range(4))),atoms=4,stratum=1)


def _hga_k2_row(entry,item,*,feasible=True):
    row=entry.base_row(item)
    row.update(status='FEASIBLE' if feasible else 'NO_FEASIBLE_AFTER_FULL_BUDGET',
        iterations=200000,termination_reason='ITERATION_LIMIT',runtime_s=10.,
        initialization_runtime_s=2.,search_runtime_s=8.,reference_calls=21,
        vnd_native_candidate_evaluations=14,final_feasible=int(feasible),
        final_deadlock=int(not feasible),terminal_failure_reason='' if feasible else 'dispatch_deadlock',
        native_cmax_s=900. if feasible else '',worker_peak_rss_mb=100.)
    for key,value in zip(entry.COUNTS,(18,6,6,6)):
        row['search.'+key]=value
    return row


def test_hga_k2_validation_real_selection_and_legacy_matching(hga_k2_entry):
    from collections import Counter
    entry=hga_k2_entry;history=entry.history_rows();items=entry.select_layouts(history)
    assert len(items)==len({entry.item_key(x) for x in items})==200
    assert Counter((x['spacing'],x['stratum']) for x in items)=={
        (spacing,layer):10 for spacing in (.3,.5) for layer in range(1,11)}
    assert all((x['spacing'],x['raw']['layout_id']) not in entry.EXCLUDED for x in items)
    assert all(x['atoms']==len(x['taskset'].tasks) for x in items)
    for item in items:
        old=entry.matching_history(item,history)
        if old is not None:
            assert old['geometry_seed']==item['raw']['geometry_seed']
            assert old['atomic_task_count']==item['atoms']
            if item['spacing']==.3:
                assert old['geometry_seed_source']=='original_input_layout_id'


def test_hga_k2_validation_replacement_stays_in_stratum_and_allows_missing_history(monkeypatch,hga_k2_entry):
    import io,json
    from types import SimpleNamespace
    entry=hga_k2_entry;s=entry
    class Source:
        def __init__(self,n):self.n=n
        def open(self,**kwargs):
            return io.StringIO('\n'.join(json.dumps(dict(layout_id=f'mock_{i:04d}',geometry_seed=i,
                parents=[dict(parent_id=f'p{i+1}',start=[0,0],end=[1,0])])) for i in range(self.n)))
    monkeypatch.setattr(s,'SOURCES',{.3:Source(3000),.5:Source(500)})
    monkeypatch.setattr(s,'generate_taskset',lambda parents,config:
        SimpleNamespace(tasks=range(int(parents[0].parent_id[1:]))))
    monkeypatch.setattr(s,'check_spacing',lambda *args:None)
    items=s.select_existing_layouts(excluded={(.3,'mock_0015')},preferred=lambda item:
        item['stratum']!=10 and int(item['raw']['layout_id'].split('_')[1])%3==0)
    assert len(items)==200 and items[0]['raw']['layout_id']=='mock_0018'
    assert items[90]['raw']['layout_id']=='mock_2715'  # No history in layer 10: keep 10 samples.
    for item in items:
        index=int(item['raw']['layout_id'].split('_')[1]);size=300 if item['spacing']==.3 else 50
        assert (item['stratum']-1)*size<=index<item['stratum']*size


@pytest.mark.parametrize('change',('candidate_feedback','partial','seed','parameters','other_mode'))
def test_hga_k2_validation_rejects_nonlegacy_and_partial_history(hga_k2_entry,change):
    import csv,json
    entry=hga_k2_entry
    path=entry.ROOT/'results/tcp_event_v1/hga_original_spacing_0p5_500.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:
        row=next(r for r in csv.DictReader(stream) if r['method']=='HGA-original')
    assert entry.legacy_row(row,.5) is not None
    if change=='candidate_feedback':
        row['vnd_native_candidate_evaluations']='1'
    elif change=='partial':
        row['iterations']='199999'
    elif change=='seed':
        row['seed']='20261130'
    elif change=='parameters':
        parameters=json.loads(row['parameters']);parameters['vnd_tcp_candidate_cap']=2
        row['parameters']=json.dumps(parameters)
    else:
        row['method']='unsupported';row['init_mode']='unsupported'
    assert entry.legacy_row(row,.5) is None


def test_hga_k2_validation_geometry_join_and_unknown_final_reason(hga_k2_entry):
    import csv,json
    entry=hga_k2_entry
    path=entry.ROOT/'results/tcp_event_v1/scale1000_baselines/hga.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:
        saved=next(r for r in csv.DictReader(stream) if r['status']=='NO_FEASIBLE_AFTER_FULL_BUDGET')
    row=entry.legacy_row(saved,.3)
    assert row is not None and row['geometry_seed'] is None and row['final_deadlock'] is None
    item=_hga_k2_item(row['layout_id']);item['atoms']=row['atomic_task_count']
    history={entry.identity(row):row}
    assert entry.matching_history(item,history)['geometry_seed']==11
    row['geometry_seed']=12
    assert entry.matching_history(item,history) is None
    row['geometry_seed']=None;item['atoms']+=1
    assert entry.matching_history(item,history) is None


@pytest.mark.parametrize('feasible,iterations',((True,200000),(False,200000),(False,123)))
def test_hga_k2_validation_worker_exact_parameters_and_full_budget(monkeypatch,hga_k2_entry,feasible,iterations):
    from types import SimpleNamespace
    entry=hga_k2_entry;item=_hga_k2_item();calls=[]
    def run(parents,config,settings,**kwargs):
        calls.append((parents,config,settings,kwargs))
        return SimpleNamespace(iterations=iterations,
            termination_reason='ITERATION_LIMIT' if iterations==200000 else 'TIME_LIMIT',
            schedule=SimpleNamespace(feasible=True,cmax=900.) if feasible else None,
            actual_runtime=10.,initialization_time=2.,search_time=8.,reference_calls=21,certifier_calls=0,
            accounting=dict(vnd_native_candidate_evaluations=14,vnd_unique_calls=7),
            tcp_diagnostics=dict(terminal_failure=dict(reason='dispatch_deadlock'),
                initialization=dict(native_evaluations=3),search=dict(native_evaluations=18,
                dispatch_deadlock=6,initial_tcp_conflict=6,feasible=6)))
    monkeypatch.setattr(entry,'run_adapted_hga',run)
    row=entry.run_job(item,dict(hostname='unit_test'))
    assert len(calls)==1 and calls[0][2].vnd_tcp_candidate_cap==2
    assert entry.SETTINGS.vnd_tcp_candidate_cap is None
    kwargs=calls[0][3]
    assert kwargs==dict(seed=20261129,time_limit=float('inf'),scope=entry.SCOPE,checkpoints=(),
        certify=False,candidate_evaluator=entry.priority_schedule,fixed_taskset=item['taskset'],
        init_mode='original',initialization_only=False)
    assert entry.complete_row(row)==(iterations==200000)
    assert row['final_deadlock']==int(iterations==200000 and not feasible)
    assert row['native_cmax_s']==(900. if feasible else '')


def test_hga_k2_validation_csv_tail_repair_and_completed_resume(monkeypatch,tmp_path,hga_k2_entry):
    entry=hga_k2_entry;items=[_hga_k2_item(f'mock_{i}') for i in range(2)]
    monkeypatch.setattr(entry,'RESULTS',tmp_path)
    monkeypatch.setattr(entry,'CSV_PATH',tmp_path/'results.csv')
    monkeypatch.setattr(entry,'SUMMARY_PATH',tmp_path/'summary.md')
    entry.ensure_csv()
    entry.append_row('results',_hga_k2_row(entry,items[0]),directory=tmp_path,fieldnames=entry.FIELDS)
    incomplete=entry.base_row(items[1]);incomplete.update(status='INCOMPLETE',iterations=20,error='')
    entry.append_row('results',incomplete,directory=tmp_path,fieldnames=entry.FIELDS)
    with entry.CSV_PATH.open('ab') as stream:stream.write(b'bad,partial')
    completed,latest=entry.read_results(items)
    assert len(completed)==1 and len(latest)==2
    entry.ensure_csv()
    assert entry.CSV_PATH.read_bytes().endswith(b'\n') and b'bad,partial' not in entry.CSV_PATH.read_bytes()
    entry.append_row('results',_hga_k2_row(entry,items[1]),directory=tmp_path,fieldnames=entry.FIELDS)
    monkeypatch.setattr(entry,'ProcessPoolExecutor',lambda **kwargs:pytest.fail('completed row ran again'))
    assert entry.run(items,{},dict(cpu_workers=1,memory_budget_mb=2048.))
    wrong=_hga_k2_row(entry,items[0]);wrong['parameters']=entry.json_text(__import__('dataclasses').asdict(entry.SETTINGS))
    entry.append_row('results',wrong,directory=tmp_path,fieldnames=entry.FIELDS)
    with pytest.raises(ValueError,match='K=2 recipe'):entry.read_results(items)


def test_hga_k2_validation_interrupt_saves_inflight_and_resume_skips_it(monkeypatch,tmp_path,hga_k2_entry):
    from concurrent.futures import Future,wait as real_wait
    entry=hga_k2_entry;items=[_hga_k2_item(f'mock_{i}') for i in range(3)];submitted=[]
    for name,value in (('RESULTS',tmp_path),('CSV_PATH',tmp_path/'results.csv'),('SUMMARY_PATH',tmp_path/'summary.md')):
        monkeypatch.setattr(entry,name,value)
    class Pool:
        def __init__(self,**kwargs):assert kwargs['max_workers']==1
        def submit(self,function,item,environment):
            submitted.append(item['raw']['layout_id']);future=Future()
            future.set_result(_hga_k2_row(entry,item));return future
        def shutdown(self,**kwargs):pass
    first=[True]
    def interrupted_wait(*args,**kwargs):
        if first[0]:
            first[0]=False;raise KeyboardInterrupt
        return real_wait(*args,**kwargs)
    monkeypatch.setattr(entry,'ProcessPoolExecutor',Pool)
    monkeypatch.setattr(entry,'wait',interrupted_wait)
    environment=dict(cpu_workers=1,memory_budget_mb=2048.)
    assert not entry.run(items,{},environment)
    assert len(entry.read_results(items)[0])==1
    assert entry.run(items,{},environment)
    assert len(entry.read_results(items)[0])==3 and submitted==['mock_0','mock_1','mock_2']


def test_hga_k2_validation_rates_use_native_denominator_and_common_feasible_cmax(monkeypatch,tmp_path,hga_k2_entry):
    entry=hga_k2_entry;old=_hga_k2_row(entry,_hga_k2_item());new=dict(old,native_cmax_s=810.)
    failure=_hga_k2_row(entry,_hga_k2_item('failed'),feasible=False)
    failure['final_deadlock']=None
    a=dict(old,**{'search.native_evaluations':10,'search.dispatch_deadlock':1,
        'search.initial_tcp_conflict':4,'search.feasible':5})
    b=dict(failure,**{'search.native_evaluations':100,'search.dispatch_deadlock':90,
        'search.initial_tcp_conflict':10,'search.feasible':0})
    stats=entry.aggregate([a,b])
    assert stats['n']==2 and stats['unknown_terminal']==1
    assert stats['counts']['native_evaluations']==110 and stats['counts']['dispatch_deadlock']==91
    pairs=entry.pair_stats([(old,new),(failure,new),(old,failure)])
    assert pairs['gains']==pairs['losses']==1 and pairs['cmax']==pytest.approx([-10.])
    items=[_hga_k2_item(),_hga_k2_item('failed')]
    historical={entry.identity(row):dict(row,geometry_seed_source='history') for row in (a,b)}
    completed={entry.identity(row):row for row in (a,b)}
    monkeypatch.setattr(entry,'SUMMARY_PATH',tmp_path/'summary.md')
    entry.summarize(items,historical,completed,completed,{})
    text=entry.SUMMARY_PATH.read_text(encoding='utf-8')
    assert '82.727%' in text and all(label in text for label in ('表1','表2','表3','跨环境','率不可确定'))


def test_hga_k2_validation_reads_legacy_continuation_shards(monkeypatch,tmp_path,hga_k2_entry):
    import csv
    entry=hga_k2_entry
    with (entry.ROOT/'results/tcp_event_v1/scale1000_baselines/hga.csv').open(encoding='utf-8-sig',newline='') as stream:
        saved=next(row for row in csv.DictReader(stream) if entry.legacy_row(row,.3) is not None)
    directory=tmp_path/'results/tcp_event_v1/scale1000_baselines'
    directory.mkdir(parents=True)
    for name,row in (('hga.csv',dict(saved,iterations='123')),
                     ('hga_002.csv',dict(saved,layout_id='from_shard'))):
        with (directory/name).open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader();writer.writerow(row)
    monkeypatch.setattr(entry,'ROOT',tmp_path)
    assert set(entry.history_rows())=={(.3,'from_shard',20261129)}


def test_hga_k2_validation_resources_respect_allocation_and_memory(monkeypatch,hga_k2_entry):
    entry=hga_k2_entry
    for key in list(entry.os.environ):
        if key.startswith(('SLURM_','PBS_','LSB_')):monkeypatch.delenv(key)
    monkeypatch.setenv('SLURM_CPUS_PER_TASK','2');monkeypatch.setenv('SLURM_MEM_PER_NODE','2048')
    info=entry.resource_info(40)
    assert info['allocated_cpus']<=2 and info['cpu_workers']<=2
    assert info['memory_budget_mb']<=1638.4 and entry.worker_count(info)==1
    assert all(entry.os.environ[key]=='1' for key in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS',
        'MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))


def test_hga_k2_validation_final_report_does_not_hide_feasibility_loss(monkeypatch,tmp_path,hga_k2_entry):
    entry=hga_k2_entry;items=[];historical={};completed={}
    for spacing in (.3,.5):
        for index in range(100):
            item=_hga_k2_item(f'mock_{spacing}_{index}',spacing);items.append(item)
            old=dict(_hga_k2_row(entry,item),runtime_s=20.,search_runtime_s=18.,geometry_seed_source='history')
            new=_hga_k2_row(entry,item,feasible=not(spacing==.5 and index==0))
            historical[entry.item_key(item)]=old;completed[entry.item_key(item)]=new
    monkeypatch.setattr(entry,'SUMMARY_PATH',tmp_path/'summary.md')
    entry.summarize(items,historical,completed,completed,{})
    text=entry.SUMMARY_PATH.read_text(encoding='utf-8')
    assert '200/200' in text and '旧可行→新失败1' in text
    assert '变化方向不一致' in text and '不能据此全面采用' in text
    assert '无法据此证明严格同机提速' in text


def test_hga_historical_parameters_missing_tcp_cap_mean_unlimited():
    import json
    from dataclasses import asdict,replace
    from pathlib import Path
    import importlib.util
    path=Path(__file__).resolve().parents[1]/'scripts/run_hga_tcp_candidate_cap_2_validation_100.py'
    spec=importlib.util.spec_from_file_location('hga_budget_history',path)
    script=importlib.util.module_from_spec(spec);spec.loader.exec_module(script)
    legacy=asdict(script.SETTINGS);legacy.pop('vnd_tcp_candidate_cap')
    assert script.matching_parameters(json.dumps(legacy))
    assert script.matching_parameters(json.dumps(asdict(script.SETTINGS)))
    assert not script.matching_parameters(json.dumps(legacy),replace(script.SETTINGS,vnd_tcp_candidate_cap=2))
    legacy['alpha']=19
    assert not script.matching_parameters(json.dumps(legacy))


@pytest.mark.parametrize('cap',(0,-1))
def test_hga_tcp_candidate_budget_must_be_positive(cap):
    with pytest.raises(ValueError,match='VND bounds'):
        AdaptedHGAConfig(vnd_tcp_candidate_cap=cap)


def test_neighbor_constraints_fixed_merge_advances_deadlock_and_returns_exact_timeline():
    import numpy as np
    import mrta_baselines.hga as h
    from mrta_baselines.wag_vns import _priority_arrays
    from mrta_reference.fixed_taskset import generate_taskset,expand_routes
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    parents=(ParentWeld('p',(0.,9.),(6.6,9.)),ParentWeld('q',(14.,9.),(20.,9.)),
             ParentWeld('l',(0.,2.),(6.6,2.)),ParentWeld('r',(14.,2.),(20.,2.)))
    ts=generate_taskset(parents,TCP_SCIENTIFIC_CONFIG_V1)
    w=h._HGAWorkspace(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,TCP_SCOPE_V1,patterns=ts.patterns)
    nodes={task.task_id:int(node) for task,node in zip(ts.tasks,w.atomic_nodes)}
    groups={name:[nodes[t.task_id] for t in ts.tasks if t.source_parent_id==name] for name in ('p','q','l','r')}
    routes=[np.array(groups['p'][:1]),np.array(groups['p'][1:]+groups['q']),np.array(groups['l']),np.array(groups['r'])]
    bits=[np.zeros(len(route),np.int64) for route in routes]
    routes,bits=h._merge_fixed_arrays(routes,bits,w.fixed_starts,w.fixed_stops,w.fixed_lookup)
    assert not np.isfinite(_priority_arrays(routes,w.travel,w.processing,w.points,w.parameters,bits)[0])
    state=h._vnd_tcp_state()
    result=h._vnd_oriented_arrays(routes,bits,w.travel,w.processing,w.points,w.eligible,w.vnd_parent_index,
        w.nearest,w.parameters,20,0,0,w.oriented_scratch,np.zeros(4,np.int64),route_objective=True,
        fixed_starts=w.fixed_starts,fixed_stops=w.fixed_stops,fixed_lookup=w.fixed_lookup,native_state=state)
    current,ds=result[:2]
    assert np.isfinite(state[0][0]) and result[4]>0
    expected=_priority_arrays(current,w.travel,w.processing,w.points,w.parameters,ds)
    assert state[0][0]==pytest.approx(expected[0])
    for actual,wanted in zip(state[1][:4],expected[2]):np.testing.assert_array_equal(actual,wanted)
    solution=w.solution(current,w.initial_selected);atoms=expand_routes(solution.routes)
    owned=[atom for route in atoms for atom in route]
    assert len(owned)==len(set(owned))==len(ts.tasks)
    owners={atom:r for r,route in enumerate(atoms) for atom in route}
    assert all(owners[task.task_id] in task.eligible_robots for task in ts.tasks)






@pytest.mark.parametrize('mode',('original','tcp_gi'))
def test_hga_initialization_only_keeps_population_vnd_and_never_enters_ga(monkeypatch,mode):
    import math
    import random
    from dataclasses import replace
    import mrta_baselines.hga as h
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    ts,_=_fixed_tcp_hga_fixture()
    class NoTournament(random.Random):
        def randrange(self,*args,**kwargs):
            raise AssertionError('entered GA tournament/crossover')
    monkeypatch.setattr(h.random,'Random',NoTournament)
    settings=replace(h.AdaptedHGAConfig(vnd_objective='ROUTE_CYCLE'),mu=2,max_iterations=1)
    result=h.run_adapted_hga(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,seed=7,time_limit=math.inf,
        scope=TCP_SCOPE_V1,checkpoints=(),certify=False,candidate_evaluator=h.priority_schedule,
        fixed_taskset=ts,init_mode=mode,initialization_only=True)
    assert result.iterations==0 and result.termination_reason=='INITIALIZATION_ONLY'
    assert result.accounting['vnd_unique_calls']+result.accounting['vnd_cache_hits']==2
    assert result.certifier_calls==0 and result.tcp_diagnostics['search']['native_evaluations']==0
    assert result.reference_calls==result.initial_reference_calls


def test_hga_original_default_keeps_same_initial_candidate():
    import math
    from dataclasses import replace
    import mrta_baselines.hga as h
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    ts,_=_fixed_tcp_hga_fixture()
    settings=replace(h.AdaptedHGAConfig(vnd_objective='ROUTE_CYCLE'),mu=2,max_iterations=1)
    kw=dict(seed=17,time_limit=math.inf,scope=TCP_SCOPE_V1,checkpoints=(),certify=False,
            candidate_evaluator=h.priority_schedule,fixed_taskset=ts)
    default=h.run_adapted_hga(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,**kw)
    explicit=h.run_adapted_hga(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,**kw,init_mode='original')
    only=h.run_adapted_hga(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,**kw,initialization_only=True)
    assert default.reference_calls==explicit.reference_calls and default.directions==explicit.directions
    assert default.schedule.canonical_json()==explicit.schedule.canonical_json()
    assert default.initial_candidate.solution==only.solution
    assert default.initial_candidate.directions==only.directions
    assert default.initial_candidate.metrics.cmax==only.metrics.cmax


def test_global_hga_fixed_insertion_avoids_unconditional_shortest_route():
    import numpy as np
    import mrta_baselines.hga as h
    routes = [np.array([0],np.int64),np.array([1],np.int64),
              np.empty(0,np.int64),np.empty(0,np.int64)]
    bits = [np.zeros(len(r),np.int64) for r in routes]
    processing = np.array([1.,5.,2.])
    travel = np.zeros((3,3,2,2))
    travel[0,2,:,:] = travel[2,0,:,:] = 100.
    # Only reverse orientation is cheap on the already longer R1 route.
    travel[1,2,:,0] = travel[2,1,0,:] = 20.
    eligible = np.array([[1,0,0,0],[0,1,0,0],[1,1,0,0]],np.bool_)
    starts = np.arange(3,dtype=np.int64);stops = starts+1
    lookup = np.full((3,4),-1,np.int64)
    lookup[starts,stops] = starts
    args = (2,routes,bits,eligible,travel,processing,starts,stops,lookup)
    shortest = h._insert_fixed_oriented(*args,True)
    selected = h._insert_fixed_oriented(*args,False)
    assert shortest[0] == 0 and selected[0] == 1 and selected[2] == 1
    peaks=[]
    for r in (0,1):
        for k in range(2):
            for bit in (0,1):
                candidate,ds = [a.copy() for a in routes],[a.copy() for a in bits]
                h._put_oriented(candidate,ds,2,bit,r,k)
                peaks.append(max(h._oriented_route_cost(a,b,travel,processing) for a,b in zip(candidate,ds)))
    h._put_oriented(routes,bits,2,selected[2],selected[0],selected[1])
    assert max(h._oriented_route_cost(a,b,travel,processing) for a,b in zip(routes,bits)) == min(peaks) == 7.
    assert sorted(int(n) for route in routes for n in route) == [0,1,2]
    assert all(eligible[n,r] for r,route in enumerate(routes) for n in route)


def test_global_hga_actual_fixed_initialization_uses_global_insertion(monkeypatch):
    import math
    import mrta_baselines.hga as h
    from mrta_reference.fixed_taskset import generate_taskset,expand_routes
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    from mrta_baselines.wag_vns import priority_schedule
    config = TCP_SCIENTIFIC_CONFIG_V1
    parents = (ParentWeld('a',(1.,10.),(2.,10.)),ParentWeld('b',(18.,10.),(19.,10.)),
               ParentWeld('c',(1.,2.),(2.,2.)),ParentWeld('d',(18.,2.),(19.,2.)))
    ts = generate_taskset(parents,config)
    settings = h.AdaptedHGAConfig(mu=2,lambda_size=2,alpha=2,max_iterations=1,
                                 initialization_reference_limit=2,vnd_objective='ROUTE_CYCLE')
    kwargs = dict(seed=20261129,time_limit=math.inf,scope=TCP_SCOPE_V1,checkpoints=(),
                  certify=False,candidate_evaluator=priority_schedule,fixed_taskset=ts)
    class ReachedFixedInitialization(Exception):
        pass
    def inspect_insertion(*args):
        assert args[-1] is False
        raise ReachedFixedInitialization
    # Stop at the actual Python initialization call before compiled repair/VND;
    # the unmodified complete path below then checks coverage and directions.
    with monkeypatch.context() as patch:
        patch.setattr(h,'_insert_fixed_oriented',inspect_insertion)
        with pytest.raises(ReachedFixedInitialization):
            h.run_adapted_hga(parents,config,settings,**kwargs)
    result = h.run_adapted_hga(parents,config,settings,**kwargs)
    assert result.iterations == 1 and result.solution is not None
    routes = expand_routes(result.solution.routes)
    atoms = [n for route in routes for n in route]
    assert len(atoms) == len(set(atoms)) == len(ts.tasks)
    assert set(atoms) == {t.task_id for t in ts.tasks}
    for route,ds in zip(result.solution.routes,result.directions):
        assert len(route.block_ids) == len(ds) and set(ds) <= {0,1}
        assert all(robot_is_eligible(block_map(result.solution,config)[n],route.robot_id,config)
                   for n in route.block_ids)


def test_fixed_hga_merged_insertion_matches_all_raw_positions_and_directions():
    import numpy as np
    import pytest
    import mrta_baselines.hga as h
    from mrta_reference.model import ParentWeld, ScientificConfig
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.scope import FORMAL_SCOPE_V2
    ts = generate_taskset((ParentWeld('p',(0.,9.),(6.6,9.)),ParentWeld('q',(10.,9.),(12.,9.))))
    w = h._HGAWorkspace(ts.parents,ScientificConfig(),FORMAL_SCOPE_V2,patterns=ts.patterns)
    ix = {name:i for i,name in enumerate(w.ids)}
    raw = [np.array([ix[f'p::seg_{j:03d}'] for j in (0,2,3)],np.int64),
           np.array([ix[f'p::seg_{j:03d}'] for j in (4,5)]+[ix['q::seg_000']],np.int64),
           np.empty(0,np.int64),np.empty(0,np.int64)]
    bits = [np.zeros(len(r),np.int64) for r in raw]
    routes,bits = h._merge_fixed_arrays(raw,bits,w.fixed_starts,w.fixed_stops,w.fixed_lookup)
    node = ix['p::seg_001']
    costs = [h._oriented_route_cost(r,d,w.travel,w.processing) for r,d in zip(routes,bits)]
    for shortest in (False,True):
        available = [r for r in range(4) if w.eligible[node,r]]
        minimum = min(costs[r] for r in available)
        expected = float('inf')
        for r in available:
            if shortest and costs[r] > minimum+1.e-12: continue
            for k in range(len(routes[r])+1):
                for bit in (0,1):
                    candidate,ds = [x.copy() for x in routes],[x.copy() for x in bits]
                    h._put_oriented(candidate,ds,node,bit,r,k)
                    candidate,ds = h._merge_fixed_arrays(candidate,ds,w.fixed_starts,w.fixed_stops,w.fixed_lookup)
                    new_costs = [h._oriented_route_cost(a,b,w.travel,w.processing) for a,b in zip(candidate,ds)]
                    expected = min(expected,new_costs[r]-costs[r] if shortest else max(new_costs))
        r,k,bit = h._insert_fixed_oriented(node,routes,bits,w.eligible,w.travel,w.processing,
                              w.fixed_starts,w.fixed_stops,w.fixed_lookup,shortest)
        candidate,ds = [x.copy() for x in routes],[x.copy() for x in bits]
        h._put_oriented(candidate,ds,node,bit,r,k)
        candidate,ds = h._merge_fixed_arrays(candidate,ds,w.fixed_starts,w.fixed_stops,w.fixed_lookup)
        new_costs = [h._oriented_route_cost(a,b,w.travel,w.processing) for a,b in zip(candidate,ds)]
        actual = new_costs[r]-costs[r] if shortest else max(new_costs)
        assert actual == pytest.approx(expected)
        w.solution(candidate,w.initial_selected)  # complete, legal, maximally merged


def test_fixed_hga_numeric_union_and_repair_preserve_atomic_coverage():
    import numpy as np
    import pytest
    from mrta_reference.fixed_taskset import generate_taskset, expand_routes
    from mrta_reference.model import ParentWeld, ScientificConfig
    from mrta_reference.scope import FORMAL_SCOPE_V2
    from mrta_reference.solution import canonicalize, block_map
    from mrta_baselines.hga import _HGAWorkspace, _merge_fixed_arrays
    from mrta_baselines.wag_vns import generate_wag_assignments, priority_schedule
    c = ScientificConfig()
    ts = generate_taskset((ParentWeld('p',(0.,9.),(6.6,9.)),ParentWeld('q',(10.,9.),(12.,9.))))
    w = _HGAWorkspace(ts.parents,c,FORMAL_SCOPE_V2,patterns=ts.patterns)
    # Allocate alternating runs, scramble provisional order, then compare the
    # optimized numeric representation with the canonical job implementation.
    raw = [w.atomic_nodes[[2,0,1,6]],w.atomic_nodes[[5,3,4]],np.empty(0,np.int64),np.empty(0,np.int64)]
    bits = [np.zeros(len(r),np.int64) for r in raw]
    routes,ds = _merge_fixed_arrays(raw,bits,w.fixed_starts,w.fixed_stops,w.fixed_lookup)
    solution = w.solution(routes,w.initial_selected)
    expected = canonicalize(ts.parents,ts.patterns,{r:tuple(w.ids[i] for i in raw[r]) for r in range(4)},c)
    assert solution == expected
    assert [w.ids[i] for i in routes[0]] == ['p::job_000_003','q::seg_000']
    # Overlapping inherited jobs from the two parents must not duplicate atoms.
    inherited = [routes[0],np.concatenate((routes[0],routes[1])),routes[2],routes[3]]
    inherited_ds = [ds[0],np.concatenate((ds[0],ds[1])),ds[2],ds[3]]
    repaired,directions = w.repair(inherited,w.initial_selected,excluded=1,directions=inherited_ds)
    result = w.solution(repaired,w.initial_selected)
    actual = [a for row in expand_routes(result.routes) for a in row]
    assert sorted(actual) == sorted(t.task_id for t in ts.tasks)
    assert len(actual) == len(set(actual))
    numeric = sum(w.processing[n] for route in repaired for n in route)
    assert numeric == pytest.approx(sum(c.process_time(b.length) for b in block_map(result,c).values()))
    assignments = generate_wag_assignments(ts.parents,ts.patterns,c,max_variants=None,scope=FORMAL_SCOPE_V2)
    assert assignments
    assert all(s.patterns == w.patterns == ts.patterns for s in assignments)
    for s in assignments:
        assert sorted(a for row in expand_routes(s.routes) for a in row) == sorted(t.task_id for t in ts.tasks)


def test_fixed_hga_merged_prefix_bounds_match_unpruned_native_vnd():
    import numpy as np
    import pytest
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import ParentWeld, ScientificConfig
    from mrta_reference.scope import FORMAL_SCOPE_V2
    from mrta_baselines.hga import _HGAWorkspace, _vnd_oriented_arrays
    ts = generate_taskset((ParentWeld('p',(0.,9.),(6.6,9.)),ParentWeld('q',(10.,9.),(12.,9.)),
                           ParentWeld('a',(0.,2.),(3.,2.)),ParentWeld('b',(10.,2.),(12.,2.))))
    w = _HGAWorkspace(ts.parents,ScientificConfig(),FORMAL_SCOPE_V2,patterns=ts.patterns)
    for seed in (17,31):
        rng = np.random.default_rng(seed)
        raw = [[] for _ in range(4)]
        for node in w.atomic_nodes:
            candidates = np.where(w.eligible[node])[0]
            raw[int(rng.choice(candidates))].append(int(node))
        raw = [np.array(r,np.int64) for r in raw]
        directions = [rng.integers(0,2,len(r),dtype=np.int64) for r in raw]
        routes,bits = w.repair(raw,w.initial_selected,directions=directions)
        results = []
        for bounded in (False,True):
            result = _vnd_oriented_arrays(routes,bits,w.travel,w.processing,w.points,w.eligible,
                w.vnd_parent_index,w.nearest,w.parameters,20,0,0,w.oriented_scratch,np.zeros(4,np.int64),
                use_schedule_bound=bounded,fixed_starts=w.fixed_starts,fixed_stops=w.fixed_stops,fixed_lookup=w.fixed_lookup)
            results.append(result)
        assert [tuple(r) for r in results[0][0]] == [tuple(r) for r in results[1][0]]
        assert [tuple(d) for d in results[0][1]] == [tuple(d) for d in results[1][1]]
        assert results[0][2] == pytest.approx(results[1][2])


@pytest.mark.parametrize('route_objective',(False,True))
def test_fixed_hga_fast_path_matches_always_materialized_merged_moves(monkeypatch,route_objective):
    import numpy as np
    import pytest
    import mrta_baselines.hga as h
    from mrta_reference.model import ParentWeld, ScientificConfig
    from mrta_reference.scope import FORMAL_SCOPE_V2
    from mrta_reference.fixed_taskset import generate_taskset
    ts = generate_taskset((ParentWeld('p',(0.,9.),(6.6,9.)),ParentWeld('q',(10.,9.),(12.,9.)),
                           ParentWeld('a',(0.,2.),(3.,2.)),ParentWeld('b',(10.,2.),(12.,2.))))
    w = h._HGAWorkspace(ts.parents,ScientificConfig(),FORMAL_SCOPE_V2,patterns=ts.patterns)
    rng = np.random.default_rng(59)
    raw = [[] for _ in range(4)]
    for n in w.atomic_nodes: raw[int(rng.choice(np.where(w.eligible[n])[0]))].append(n)
    raw = [np.array(r,np.int64) for r in raw]
    bits = [rng.integers(0,2,len(r),dtype=np.int64) for r in raw]
    routes,bits = w.repair(raw,w.initial_selected,directions=bits)
    args = (routes,bits,w.travel,w.processing,w.points,w.eligible,w.vnd_parent_index,w.nearest,
            w.parameters,20,0,0,w.oriented_scratch,np.zeros(4,np.int64))
    kwargs = dict(fixed_starts=w.fixed_starts,fixed_stops=w.fixed_stops,fixed_lookup=w.fixed_lookup,
                  route_objective=route_objective)
    # Interpret the SAME VND with every transferred interval materialized,
    # then compare its exact solution and direction genes to the native path.
    with monkeypatch.context() as patch:
        patch.setattr(h,'_fixed_move_merges',lambda *a:True)
        if route_objective:
            def unexpected_coordination(*a,**k):
                raise AssertionError('original route-cycle VND must not schedule candidates')
            patch.setattr(h,'_fixed_native_update',unexpected_coordination)
        reference = h._vnd_oriented_arrays.py_func(*args,**kwargs)
    actual = h._vnd_oriented_arrays(*args,**kwargs)
    assert [tuple(r) for r in actual[0]] == [tuple(r) for r in reference[0]]
    assert [tuple(d) for d in actual[1]] == [tuple(d) for d in reference[1]]
    assert actual[2] == pytest.approx(reference[2])
    if route_objective:
        assert args[-1][3] == 0

import random

from mrta_baselines.hga import (
    _Individual,
    alpha_nearest,
    apply_hga_neighborhood,
    hga_surrogate,
    initialize_hga_region_seed,
    initialize_hga_solution,
    manage_population,
    mutate_optional_y,
    mutate_legal_pattern,
    normalized_route_edge_distance,
    route_based_crossover,
    AdaptedHGAConfig,
)
from mrta_baselines.wag_vns import transition_legal_pattern
from mrta_reference.geometry import (
    build_legal_pattern_catalog,
    pattern_catalog_hash,
    robot_is_eligible,
)
from mrta_reference.model import (
    FORMAL_SCOPE_V2,
    MoveType,
    ParentWeld,
    Route,
    ScientificConfig,
    SplitKind,
    SplitPattern,
)
from mrta_reference.solution import block_map, canonicalize

# The retained HGA/WAG pattern-catalog regression remains independent of the
# retired SA/LNS search stack.


def _parents():
    return tuple(
        ParentWeld(chr(97 + index), (1.0 + index * 1.5, 9.0), (1.7 + index * 1.5, 9.0))
        for index in range(8)
    )


def _fixture():
    config = ScientificConfig()
    parents = _parents()
    patterns = tuple(SplitPattern(parent.parent_id, SplitKind.WHOLE) for parent in parents)
    solution = canonicalize(
        parents,
        patterns,
        (
            Route(0, ("a::whole", "b::whole", "c::whole", "d::whole")),
            Route(1, ("e::whole", "f::whole", "g::whole", "h::whole")),
            Route(2, ()),
            Route(3, ()),
        ),
        config,
    )
    return config, parents, solution


def _assert_valid(solution, config):
    blocks = block_map(solution, config)
    ids = [item for route in solution.routes for item in route.block_ids]
    assert len(ids) == len(set(ids)) == len(blocks)
    assert set(ids) == set(blocks)
    assert all(
        robot_is_eligible(blocks[item], route.robot_id, config)
        for route in solution.routes
        for item in route.block_ids
    )


def test_v2_three_method_pattern_access_uses_one_catalog_hash():
    config = ScientificConfig()
    parents = (
        ParentWeld("upper", (1.0, 8.0), (5.0, 8.0)),
        ParentWeld("lower", (6.0, 4.0), (10.0, 4.0)),
        ParentWeld("handover", (2.0, 5.0), (3.0, 7.0)),
    )
    catalog = build_legal_pattern_catalog(parents, config, FORMAL_SCOPE_V2)
    expected_hash = pattern_catalog_hash(parents, config, FORMAL_SCOPE_V2)
    assert expected_hash == pattern_catalog_hash(
        tuple(reversed(parents)), config, FORMAL_SCOPE_V2
    )
    initial = initialize_hga_region_seed(
        parents, config, scope=FORMAL_SCOPE_V2
    )
    hga_candidate, hga_kind = mutate_legal_pattern(
        initial,
        config,
        random.Random(7),
        FORMAL_SCOPE_V2,
        family_ordinal=1,
    )
    wag_candidate, wag_kind = transition_legal_pattern(
        initial,
        config,
        random.Random(7),
        FORMAL_SCOPE_V2,
        family_ordinal=1,
    )
    assert hga_kind is wag_kind is SplitKind.X_SPLIT
    assert wag_candidate is not None
    for solution in (hga_candidate, wag_candidate):
        for pattern in solution.patterns:
            assert pattern in catalog[pattern.parent_id]


def test_hga_population_initialization_is_fixed_seed_deterministic_and_eligible():
    config = ScientificConfig()
    parents = _parents()
    first = initialize_hga_solution(parents, config, random.Random(17))
    second = initialize_hga_solution(parents, config, random.Random(17))
    assert first.canonical_json == second.canonical_json
    _assert_valid(first, config)

    region_seed = initialize_hga_region_seed(parents, config)
    _assert_valid(region_seed, config)
    assert region_seed.canonical_json == initialize_hga_region_seed(
        parents, config
    ).canonical_json


def test_route_based_crossover_preserves_every_block_once_and_is_deterministic():
    config, parents, first = _fixture()
    second = canonicalize(
        parents,
        first.patterns,
        (
            Route(0, ("h::whole", "g::whole", "f::whole", "e::whole")),
            Route(1, ("d::whole", "c::whole", "b::whole", "a::whole")),
            Route(2, ()),
            Route(3, ()),
        ),
        config,
    )
    child1 = route_based_crossover(first, second, config, random.Random(99))
    child2 = route_based_crossover(first, second, config, random.Random(99))
    assert child1.canonical_json == child2.canonical_json
    _assert_valid(child1, config)


def test_all_six_hga_neighborhoods_exist_and_preserve_canonical_coverage():
    config, _, solution = _fixture()
    cases = {
        1: ("a::whole", "e::whole"),
        2: ("a::whole", "e::whole"),
        3: ("a::whole", "e::whole"),
        4: ("a::whole", "c::whole"),
        5: ("a::whole", "e::whole"),
        6: ("a::whole", "e::whole"),
    }
    for move, pair in cases.items():
        candidate = apply_hga_neighborhood(solution, move, *pair, config)
        assert candidate is not None, f"M{move} was not constructed"
        _assert_valid(candidate, config)


def test_hga_two_opt_reconnections_follow_the_paper_cut_edges():
    config, _, solution = _fixture()
    m4 = apply_hga_neighborhood(solution, 4, 'a::whole', 'c::whole', config)
    assert m4.routes[0].block_ids == ('a::whole', 'c::whole', 'b::whole', 'd::whole')
    m5 = apply_hga_neighborhood(solution, 5, 'b::whole', 'f::whole', config)
    assert m5.routes[0].block_ids == ('a::whole', 'b::whole', 'f::whole', 'e::whole')
    assert m5.routes[1].block_ids == ('d::whole', 'c::whole', 'g::whole', 'h::whole')
    m6 = apply_hga_neighborhood(solution, 6, 'b::whole', 'f::whole', config)
    assert m6.routes[0].block_ids == ('a::whole', 'b::whole', 'g::whole', 'h::whole')
    assert m6.routes[1].block_ids == ('e::whole', 'f::whole', 'c::whole', 'd::whole')


def test_crossover_missing_insertion_minimizes_cycle_time_before_travel_delta():
    import numpy as np
    from mrta_baselines import hga as h
    config = ScientificConfig()
    parents = (ParentWeld('a', (1., 9.), (2., 9.)), ParentWeld('b', (4., 9.), (5., 9.)),
               ParentWeld('c', (2., 9.), (4., 9.)))
    workspace = h._HGAWorkspace(parents, config, None)
    blocks = h._blocks_for(parents, h.initial_patterns(parents, config), config)
    routes = [['a::whole', 'b::whole'], [], [], []]
    # Inserting c into R0 replaces its 2 m empty arc, making delta smaller
    # there, but inserting it into empty R1 avoids increasing the bottleneck.
    assert h._best_insertion('c::whole', routes, blocks, config, shortest_route_only=False) == (1, 0)
    lookup = {name: i for i, name in enumerate(workspace.ids)}
    arrays = [np.array([lookup[name] for name in route], np.int64) for route in routes]
    assert h._insert_arrays(lookup['c::whole'], arrays, workspace.eligible, workspace.travel,
                             workspace.processing, False) == (1, 0)


def test_alpha_nearness_cap_diversity_population_management_and_optional_y():
    config, _, solution = _fixture()
    assert len(alpha_nearest(solution, "a::whole", 20, config)) == 7
    assert len(alpha_nearest(solution, "a::whole", 3, config)) == 3
    reversed_solution = canonicalize(
        solution.parents,
        solution.patterns,
        tuple(Route(route.robot_id, tuple(reversed(route.block_ids))) for route in solution.routes),
        config,
    )
    distance = normalized_route_edge_distance(solution, reversed_solution)
    assert 0.0 < distance <= 1.0
    assert distance == normalized_route_edge_distance(reversed_solution, solution)
    population = [
        _Individual(solution, hga_surrogate(solution, config)),
        _Individual(reversed_solution, hga_surrogate(reversed_solution, config)),
    ]
    assert len(manage_population(population, 1)) == 1

    optional = ParentWeld("optional", (2.0, 5.9), (5.0, 7.0))
    optional_solution = initialize_hga_solution((optional,), config, random.Random(3))
    mutated = mutate_optional_y(optional_solution, config, random.Random(3))
    assert mutated.patterns[0].kind is SplitKind.Y_SPLIT
    _assert_valid(mutated, config)


def test_hga_defaults_preserve_paper_budget_and_disable_vnd_caps():
    config = AdaptedHGAConfig()
    assert (config.mu, config.lambda_size, config.alpha, config.max_iterations) == (
        20,
        10,
        20,
        200000,
    )
    assert config.initialization_reference_limit == config.mu
    assert config.vnd_candidate_cap is None
    assert config.vnd_max_passes is None
    assert config.vnd_tcp_candidate_cap is None


def test_m1_m6_segment_costs_match_materialized_full_route_costs():
    import numpy as np
    import pytest
    from mrta_baselines import hga as h
    from mrta_baselines.wag_vns import _interval_costs, _array_route_cost, _direction_array
    config, _, solution = _fixture()
    workspace = h._HGAWorkspace(solution.parents, config, None, patterns=solution.patterns)
    routes = workspace.encode(solution)
    summaries = [_interval_costs(route, workspace.travel, workspace.processing) for route in routes]
    nodes = np.full((4, 5), -1, np.int64)
    lengths = np.array([len(route) for route in routes], np.int64)
    matrices = np.zeros((4, 5, 5, 2, 2))
    for r in range(4):
        nodes[r, :lengths[r]] = routes[r]
        matrices[r, :lengths[r], :lengths[r]] = summaries[r]
    invalid = np.zeros((4, 4, 5), np.int64)
    for move in range(1, 7):
        ru, iu, rv, iv = (0, 0, 0, 2) if move == 4 else (0, 0, 1, 0)
        a, b = h._move_segments(routes, move, ru, iu, rv, iv)
        cu, cv = h._raw_move_costs(nodes, lengths, matrices, invalid, workspace.parent_index,
                                   workspace.travel, move, ru, iu, rv, iv)
        for target, segments in ((ru, a), (rv, b)):
            if move == 4 and segments is b:
                continue
            materialized = h._materialize_segments(segments, routes)
            cost = _array_route_cost(materialized, workspace.travel, workspace.processing)
            assert (cu if target == ru else cv) == pytest.approx(cost, abs=1e-8)
            head, head_costs = h._segment_head_costs(segments, nodes, matrices, invalid,
                                                    workspace.parent_index, workspace.travel, target)
            assert head == (materialized[0] if len(materialized) else -1)
            for first in range(2):
                expected, _ = _direction_array(materialized, workspace.travel, workspace.processing, first)
                assert head_costs[first] == pytest.approx(expected, abs=1e-8)
    # Invalid first segments must stay invalid when later segments are joined.
    invalid[0, 0, :] = np.arange(5)
    cu, _ = h._raw_move_costs(nodes, lengths, matrices, invalid, workspace.parent_index,
                              workspace.travel, 2, 0, 2, 1, 0)
    assert cu == float('inf')


def test_unbounded_vnd_stops_only_after_all_six_neighborhoods_have_no_improvement():
    from mrta_baselines import hga as h
    from mrta_baselines.common import BaselineAccounting
    config, _, solution = _fixture()
    accounting = BaselineAccounting()
    result = h.hga_vnd(solution, config, alpha=20, accounting=accounting)
    _assert_valid(result, config)
    assert accounting.vnd_pass_cap_hits == accounting.vnd_candidate_cap_hits == 0
    from mrta_baselines.wag_vns import priority_schedule
    score = priority_schedule(result, config).cmax
    workspace = h._HGAWorkspace(result.parents, config, None, patterns=result.patterns)
    for move in range(1, 7):
        for route in result.routes:
            for u in route.block_ids:
                for v in h.alpha_nearest(result, u, 20, config):
                    candidate = h.apply_hga_neighborhood(result, move, u, v, config)
                    if candidate is not None and h._legal_first_arrays(workspace.encode(candidate), workspace.points, workspace.parameters):
                        native = priority_schedule(candidate, config)
                        assert not native.feasible or native.cmax >= score - 1e-8


def test_hga_first_task_repair_keeps_coverage_and_fixes_same_rail_order():
    from mrta_baselines.hga import repair_first_tasks
    from mrta_search.direction import optimize_directions_with_initial_feasibility, DirectionStatus
    config, parents, solution = _fixture()
    bad = canonicalize(parents, solution.patterns, (Route(0, ('d::whole', 'a::whole')),
                        Route(1, ('b::whole', 'c::whole', 'e::whole', 'f::whole', 'g::whole', 'h::whole')),
                        Route(2, ()), Route(3, ())), config)
    assert optimize_directions_with_initial_feasibility(bad, config).status is not DirectionStatus.FEASIBLE
    repaired = repair_first_tasks(bad, config)
    _assert_valid(repaired, config)
    assert optimize_directions_with_initial_feasibility(repaired, config).status is DirectionStatus.FEASIBLE


def test_native_hga_retries_failed_child_without_spending_iteration_or_calling_coordination(monkeypatch):
    from dataclasses import replace
    import math
    from mrta_baselines import hga as h
    from mrta_baselines import common
    from mrta_baselines.wag_vns import priority_schedule
    parents = (ParentWeld('a', (1., 9.), (2., 9.)), ParentWeld('b', (8., 9.), (9., 9.)))
    original = h._HGAWorkspace.repair
    calls = []
    def repair(self, *args, **kwargs):
        calls.append(None)
        if len(calls) == 3:  # first child after the two initialized individuals
            raise ValueError('deliberately rejected construction')
        return original(self, *args, **kwargs)
    def forbidden(*args, **kwargs):
        raise AssertionError('NATIVE/certifier called inside native HGA')
    monkeypatch.setattr(h._HGAWorkspace, 'repair', repair)
    monkeypatch.setattr(common.NativeReferenceEvaluator, '__call__', forbidden)
    monkeypatch.setattr(common, 'certify_schedule', forbidden)
    result = h.run_adapted_hga_v2(parents, ScientificConfig(),
                                  replace(AdaptedHGAConfig(), mu=2, lambda_size=1, max_iterations=3),
                                  seed=20261110, time_limit=math.inf, checkpoints=(), certify=False,
                                  candidate_evaluator=priority_schedule)
    assert result.iterations == 3
    assert result.termination_reason == 'ITERATION_LIMIT'
    assert result.accounting['construction_rejected'] == 1
    assert result.certifier_calls == 0
    assert result.accounting['vnd_cache_hits'] > 0
    assert result.accounting['vnd_cache_hits'] + result.accounting['vnd_unique_calls'] == 5
    assert result.accounting['vnd_candidate_operations'] == result.accounting['cheap_candidate_operations']
    _assert_valid(result.solution, ScientificConfig())


def test_incremental_native_pair_reuse_matches_full_native_for_all_six_moves():
    import numpy as np
    from mrta_baselines import hga as h
    from mrta_baselines.wag_vns import _priority_arrays
    config, _, solution = _fixture()
    w = h._HGAWorkspace(solution.parents, config, None, patterns=solution.patterns)
    original = w.encode(solution)
    empty_bits = [np.empty(0, np.int64) for _ in range(4)]
    empty_ops = [np.empty((0, 9)) for _ in range(4)]
    _, bits, ops, pairs = h._native_update(original, w.travel, w.processing, w.points, w.parameters,
                                          empty_bits, empty_ops, np.zeros(2), np.ones(4, np.bool_), np.inf)
    for move in range(1, 7):
        for iu in range(len(original[0])):
            rv = 0 if move == 4 else 1
            for iv in range(len(original[rv])):
                if move == 3 and (iu + 1 == len(original[0]) or iv + 1 == len(original[rv])):
                    continue
                a, b = h._move_segments(original, move, 0, iu, rv, iv)
                routes = list(original)
                routes[0] = h._materialize_segments(a, original)
                if move != 4:
                    routes[rv] = h._materialize_segments(b, original)
                dirty = np.array([True, rv == 1, False, False])
                value, ds, os, _ = h._native_update(routes, w.travel, w.processing, w.points, w.parameters,
                                                    bits, ops, pairs, dirty, np.inf)
                expected, ed, eo, _ = _priority_arrays(routes, w.travel, w.processing, w.points, w.parameters)
                assert value == expected
                if np.isfinite(value):
                    for actual, oracle in zip(ds, ed):
                        np.testing.assert_array_equal(actual, oracle)
                    for actual, oracle in zip(os, eo):
                        np.testing.assert_array_equal(actual, oracle)


def test_m4_improves_coordinated_cmax_on_a_nonlongest_route():
    import numpy as np
    import pytest
    from mrta_baselines import hga as h
    from mrta_baselines.wag_vns import _priority_arrays, _array_route_cost
    coordinates = ((3.1896431826810465, .21917399373940183), (3.705434752413466, .6320241177990604),
                   (.9724609631777217, .4744404435755521), (3.1658989239446154, .6575792865855388),
                   (5.09087957129091, .8221933942533106), (8.540593049487441, .5244224216873925),
                   (1.2204224481040233, .5334787799689157), (2.3953114349999427, .8331953740528919))
    config = ScientificConfig()
    parents = tuple(ParentWeld(str(i), (x, 9.), (x + length, 9.)) for i, (x, length) in enumerate(coordinates))
    patterns = tuple(SplitPattern(p.parent_id, SplitKind.WHOLE) for p in parents)
    solution = canonicalize(parents, patterns, (Route(0, tuple(f'{i}::whole' for i in range(4))),
                            Route(1, tuple(f'{i}::whole' for i in range(4, 8))), Route(2, ()), Route(3, ())), config)
    w = h._HGAWorkspace(parents, config, None, patterns=patterns)
    routes = w.encode(solution)
    before = _priority_arrays(routes, w.travel, w.processing, w.points, w.parameters)[0]
    assert _array_route_cost(routes[0], w.travel, w.processing) < _array_route_cost(routes[1], w.travel, w.processing)
    # Isolate intra-route moves with robot eligibility in this kernel fixture.
    # Formal runs continue to use all actual qualifications and all six moves.
    eligible = np.zeros_like(w.eligible)
    for r, route in enumerate(routes):
        eligible[route, r] = True
    result, score, operations, accepted, _, _ = h._vnd_arrays(
        routes, w.travel, w.processing, w.points, eligible, w.parent_index, w.nearest,
        w.parameters, 20, 1, 0, True, w.vnd_scratch)
    assert accepted == 1 and operations > 0
    assert not np.array_equal(result[0], routes[0])
    np.testing.assert_array_equal(result[1], routes[1])
    assert score < before
    assert score == pytest.approx(_priority_arrays(result, w.travel, w.processing, w.points, w.parameters)[0])
    snapshots = [route.copy() for route in routes]
    reused = h._vnd_arrays(routes, w.travel, w.processing, w.points, eligible, w.parent_index, w.nearest,
                          w.parameters, 20, 1, 0, True, w.vnd_scratch, np.zeros(1, np.int64))
    assert reused[1:] == (score, operations, accepted, True, False)
    for actual, expected in zip(reused[0], result):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(routes, snapshots):
        np.testing.assert_array_equal(actual, expected)
    # The old max-independent-route objective cannot see this improvement.
    assert max(_array_route_cost(r, w.travel, w.processing) for r in result) == pytest.approx(
        max(_array_route_cost(r, w.travel, w.processing) for r in routes))


def test_native_incremental_reuse_with_four_nonempty_routes_and_cross_rail_checks():
    import numpy as np
    from mrta_baselines import hga as h
    from mrta_baselines.wag_vns import _priority_arrays
    config = ScientificConfig()
    upper = _parents()
    lower = tuple(ParentWeld('lower_' + p.parent_id, (p.start[0], 3.), (p.end[0], 3.)) for p in upper)
    parents = upper + lower
    patterns = tuple(SplitPattern(p.parent_id, SplitKind.WHOLE) for p in parents)
    solution = canonicalize(parents, patterns, tuple(Route(r, tuple(p.parent_id + '::whole' for p in group))
                            for r, group in enumerate((upper[:4], upper[4:], lower[:4], lower[4:]))), config)
    w = h._HGAWorkspace(parents, config, None, patterns=patterns)
    base = w.encode(solution)
    _, bits, ops, pairs = h._native_update(base, w.travel, w.processing, w.points, w.parameters,
        [np.empty(0, np.int64) for _ in range(4)], [np.empty((0, 9)) for _ in range(4)],
        np.zeros(2), np.ones(4, np.bool_), np.inf)
    rng, feasible = np.random.default_rng(72), 0
    original_bits, original_ops, original_pairs = [a.copy() for a in bits], [a.copy() for a in ops], pairs.copy()
    for trial in range(40):
        routes = [route.copy() for route in base]
        dirty = np.zeros(4, np.bool_)
        for r in ((trial % 4,) if trial % 2 else (0, 2)):
            routes[r] = rng.permutation(routes[r])
            dirty[r] = True
        value, ds, os, _ = h._native_update(routes, w.travel, w.processing, w.points, w.parameters,
                                           bits, ops, pairs, dirty, np.inf)
        oracle, ed, eo, _ = _priority_arrays(routes, w.travel, w.processing, w.points, w.parameters)
        assert value == oracle
        if np.isfinite(value):
            feasible += 1
            for actual, expected in zip(ds, ed):
                np.testing.assert_array_equal(actual, expected)
            for actual, expected in zip(os, eo):
                np.testing.assert_array_equal(actual, expected)
            # A cutoff may suppress only a non-improving result. Both priorities
            # remain available, including when just one reaches the cutoff.
            for limit in (oracle - 1.e-5, oracle + 1.e-5):
                bounded, bd, bo, _ = h._native_update(routes, w.travel, w.processing, w.points, w.parameters,
                                                      bits, ops, pairs, dirty, limit)
                if oracle < limit - 1.e-8:
                    assert bounded == oracle
                    for actual, expected in zip(bo, eo):
                        np.testing.assert_array_equal(actual, expected)
                else:
                    assert bounded >= limit - 1.e-8
    assert feasible > 0
    for actual, expected in zip(bits, original_bits):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(ops, original_ops):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(pairs, original_pairs)
    # The same numeric geometry with overlapping rails must still be rejected
    # exactly as the full native scorer, rather than trusting pair feasibility.
    overlapping = w.points.copy()
    overlapping[base[2], :, 1] = 9.
    overlapping[base[3], :, 1] = 9.
    value, *_ = h._native_update(base, w.travel, w.processing, overlapping, w.parameters,
        bits, ops, pairs, np.ones(4, np.bool_), np.inf)
    assert value == _priority_arrays(base, w.travel, w.processing, overlapping, w.parameters)[0] == np.inf
    # Initialization must retain both pair states even if the first pair is
    # blocked; a later candidate may change that first pair alone.
    blocked = [r.copy() for r in base]
    blocked[0], blocked[1] = blocked[1], blocked[0]
    value, ds, os, ps = h._native_update(blocked, w.travel, w.processing, w.points, w.parameters,
        bits, ops, pairs, np.ones(4, np.bool_), np.inf)
    assert not np.isfinite(value)
    assert ps[1] == pairs[1] and len(ds[2]) and len(ds[3])


def test_native_head_bound_never_discards_an_improving_neighborhood():
    import numpy as np
    from mrta_baselines import hga as h
    from mrta_baselines.wag_vns import _priority_arrays
    config, _, solution = _fixture()
    w = h._HGAWorkspace(solution.parents, config, None, patterns=solution.patterns)
    base = w.encode(solution)
    nodes, lengths, summaries, invalid, prefix, robots, indexes = w.vnd_scratch
    heads, costs = np.full(4, -1, np.int64), np.zeros((4, 2))
    for r in range(4):
        h._refresh_vnd_route(r, base[r], w.travel, w.processing, w.eligible, nodes, lengths,
                             summaries, invalid, prefix, robots, indexes)
        if len(base[r]):
            heads[r] = base[r][0]
            costs[r] = np.min(summaries[r, 0, len(base[r]) - 1], axis=1)
    score, directions, ops, _ = _priority_arrays(base, w.travel, w.processing, w.points, w.parameters)
    checked, rejected = 0, 0
    for move in range(1, 7):
        for iu in range(3):
            for iv in range(3):
                ru, rv = 0, 0 if move == 4 else 1
                if move == 4 and iu == iv:
                    continue
                a, b = h._move_segments(base, move, ru, iu, rv, iv)
                routes, ch, cc = list(base), heads.copy(), costs.copy()
                changed = np.zeros(4, np.bool_)
                for r, segments in ((ru, a),) if move == 4 else ((ru, a), (rv, b)):
                    routes[r] = h._materialize_segments(segments, base)
                    ch[r], cc[r] = h._segment_head_costs(segments, nodes, summaries, invalid,
                                                         w.parent_index, w.travel, r)
                    changed[r] = True
                oracle = _priority_arrays(routes, w.travel, w.processing, w.points, w.parameters)[0]
                for limit in (score, oracle - 1.e-5, oracle + 1.e-5) if np.isfinite(oracle) else (score,):
                    allowed = h._pair_head_bound(0, ch, cc, w.points, w.parameters, ops, directions,
                                                  changed, limit)
                    checked += 1
                    if not allowed:
                        rejected += 1
                        assert oracle >= limit - 1.e-8
                    if oracle < limit - 1.e-8:
                        assert allowed
    assert checked > 60 and rejected > 0


def test_vnd_cache_remains_bounded_when_each_result_introduces_two_keys():
    from mrta_baselines.hga import _remember_vnd
    cache = {}
    for i in range(5000):
        individual = object()
        key, terminal = ('input', i), ('terminal', i)
        _remember_vnd(cache, key, terminal, individual)
        assert len(cache) <= 4096
        assert cache[key] is cache[terminal] is individual
    assert ('input', 0) not in cache
    individual = object()
    _remember_vnd(cache, terminal, terminal, individual)
    assert len(cache) == 4096 and cache[terminal] is individual


def test_symmetric_move_reuse_preserves_full_vnd_and_counts_visited_proposals():
    import numpy as np
    from mrta_baselines import hga as h
    config, _, solution = _fixture()
    w = h._HGAWorkspace(solution.parents, config, None, patterns=solution.patterns)
    routes = w.encode(solution)
    args = (routes, w.travel, w.processing, w.points, w.eligible, w.parent_index, w.nearest,
            w.parameters, 20, 0, 0, True, w.vnd_scratch)
    full = h._vnd_arrays(*args)
    hits = np.zeros(1, np.int64)
    reused = h._vnd_arrays(*args, hits)
    for actual, expected in zip(reused[0], full[0]):
        np.testing.assert_array_equal(actual, expected)
    assert reused[1:] == full[1:]
    assert hits[0] > 0
    for move in (2, 3, 4, 6):
        for iu in range(3):
            for iv in range(3):
                ru, rv = 0, 0 if move == 4 else 1
                if move == 4 and iu == iv:
                    continue
                candidates = []
                for r, i, s, j in ((ru, iu, rv, iv), (rv, iv, ru, iu)):
                    a, b = h._move_segments(routes, move, r, i, s, j)
                    candidate = list(routes)
                    candidate[r] = h._materialize_segments(a, routes)
                    if move != 4:
                        candidate[s] = h._materialize_segments(b, routes)
                    candidates.append(candidate)
                for actual, expected in zip(*candidates):
                    np.testing.assert_array_equal(actual, expected)


def test_interval_head_selection_and_near_tie_fallback_match_full_native():
    import numpy as np
    from mrta_baselines import hga as h
    from mrta_baselines.wag_vns import _direction_array, _priority_arrays
    config, _, solution = _fixture()
    w = h._HGAWorkspace(solution.parents, config, None, patterns=solution.patterns)
    base = w.encode(solution)
    _, bits, ops, pairs = h._native_update(base, w.travel, w.processing, w.points, w.parameters,
        [np.empty(0, np.int64) for _ in range(4)], [np.empty((0, 9)) for _ in range(4)],
        np.zeros(2), np.ones(4, np.bool_), np.inf)
    rng, unique, ties = np.random.default_rng(4869), 0, 0
    for trial in range(40):
        routes = [rng.permutation(route) for route in base]
        costs = np.array([[_direction_array(route, w.travel, w.processing, first)[0]
                           for first in range(2)] for route in routes])
        unique += int(h._unique_pair_heads(routes, 0, costs, w.points, w.parameters)[0] >= 0)
        # Force the conservative fallback even if the estimates are perturbed
        # or tied; it must use the original direction DP and its exact tie rule.
        if trial % 2:
            costs[:] = 0.
            ties += int(h._unique_pair_heads(routes, 0, costs, w.points, w.parameters)[0] < 0)
        actual, ad, ao, _ = h._native_update(routes, w.travel, w.processing, w.points, w.parameters,
            bits, ops, pairs, np.ones(4, np.bool_), np.inf, None, costs)
        expected, ed, eo, _ = _priority_arrays(routes, w.travel, w.processing, w.points, w.parameters)
        assert actual == expected
        if np.isfinite(actual):
            for a, b in zip(ad, ed):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(ao, eo):
                np.testing.assert_array_equal(a, b)
    assert unique > 0 and ties > 0


def test_oriented_six_moves_preserve_or_complement_exactly_the_affected_genes():
    import numpy as np
    from mrta_baselines import hga as h
    routes = [np.arange(4, dtype=np.int64), np.arange(4, 8, dtype=np.int64),
              np.empty(0, np.int64), np.empty(0, np.int64)]
    bits = [np.array([0, 1, 0, 1], np.int64), np.array([1, 0, 1, 0], np.int64),
            np.empty(0, np.int64), np.empty(0, np.int64)]
    expected = {
        1: (((0, 0), (2, 0), (3, 1)), ((4, 1), (5, 0), (1, 1), (6, 1), (7, 0))),
        2: (((0, 0), (5, 0), (2, 0), (3, 1)), ((4, 1), (1, 1), (6, 1), (7, 0))),
        3: (((0, 0), (5, 0), (6, 1), (3, 1)), ((4, 1), (1, 1), (2, 0), (7, 0))),
        4: (((0, 0), (2, 1), (1, 0), (3, 1)), ((4, 1), (5, 0), (6, 1), (7, 0))),
        5: (((0, 0), (1, 1), (5, 1), (4, 0)), ((3, 0), (2, 1), (6, 1), (7, 0))),
        6: (((0, 0), (1, 1), (6, 1), (7, 0)), ((4, 1), (5, 0), (2, 0), (3, 1))),
    }
    for move in range(1, 7):
        ru, iu, rv, iv = (0, 0, 0, 2) if move == 4 else (0, 1, 1, 1)
        a, b = h._move_segments(routes, move, ru, iu, rv, iv)
        candidate, directions = list(routes), list(bits)
        for r, segments in ((ru, a),) if move == 4 else ((ru, a), (rv, b)):
            candidate[r] = h._materialize_segments(segments, routes)
            directions[r] = h._materialize_directions(segments, bits)
        assert h._oriented_identity(candidate, directions)[:2] == expected[move]
    a, _ = h._move_segments(routes, 4, 0, 0, 0, 1)
    np.testing.assert_array_equal(h._materialize_segments(a, routes), routes[0])
    np.testing.assert_array_equal(h._materialize_directions(a, bits), [0, 0, 0, 1])


def test_oriented_interval_costs_equal_materialized_fixed_direction_costs():
    import numpy as np
    import pytest
    from mrta_baselines import hga as h
    config, _, solution = _fixture()
    w = h._HGAWorkspace(solution.parents, config, None, patterns=solution.patterns)
    routes = w.encode(solution)
    bits = [np.arange(len(r), dtype=np.int64) % 2 for r in routes]
    for r in range(4):
        h._refresh_oriented_route(r, routes[r], bits[r], w.travel, w.processing, w.eligible, w.oriented_scratch)
    for move in range(1, 7):
        for iu in range(3):
            for iv in range(3):
                ru, rv = 0, 0 if move == 4 else 1
                if move == 4 and iu == iv:
                    continue
                a, b = h._move_segments(routes, move, ru, iu, rv, iv)
                for r, segments in ((ru, a),) if move == 4 else ((ru, a), (rv, b)):
                    route, directions = h._materialize_segments(segments, routes), h._materialize_directions(segments, bits)
                    expected = h._oriented_route_cost(route, directions, w.travel, w.processing)
                    actual = h._oriented_segment_cost(segments, r, w.oriented_scratch, w.travel, w.parent_index)
                    assert actual == pytest.approx(expected, abs=1.e-8)


def test_fixed_gene_native_updates_match_full_priority_for_all_six_moves():
    import numpy as np
    from mrta_baselines import hga as h
    from mrta_baselines.wag_vns import _priority_arrays
    config, _, solution = _fixture()
    w = h._HGAWorkspace(solution.parents, config, None, patterns=solution.patterns)
    routes = w.encode(solution)
    bits = [np.zeros(len(r), np.int64) for r in routes]
    empty = [np.empty((0, 9)) for _ in range(4)]
    score, ops, pairs, nominal, follows = h._fixed_native_update(routes, bits, w.points, w.processing,
        w.parameters, empty, np.zeros(2), empty, empty, np.ones(4, np.bool_), np.inf)
    assert np.isfinite(score)
    for move in range(1, 7):
        for iu in range(3):
            for iv in range(3):
                ru, rv = 0, 0 if move == 4 else 1
                if move == 4 and iu == iv:
                    continue
                a, b = h._move_segments(routes, move, ru, iu, rv, iv)
                candidate, directions, dirty = list(routes), list(bits), np.zeros(4, np.bool_)
                for r, segments in ((ru, a),) if move == 4 else ((ru, a), (rv, b)):
                    candidate[r], directions[r] = h._materialize_segments(segments, routes), h._materialize_directions(segments, bits)
                    dirty[r] = True
                expected, ed, eo, _ = _priority_arrays(candidate, w.travel, w.processing, w.points, w.parameters, directions)
                for limit in (np.inf, score, expected - 1.e-5, expected + 1.e-5) if np.isfinite(expected) else (np.inf, score):
                    actual, actual_ops, _, _, _ = h._fixed_native_update(candidate, directions, w.points, w.processing,
                        w.parameters, ops, pairs, nominal, follows, dirty, limit)
                    if expected < limit - 1.e-8:
                        assert actual == expected
                        for aa, bb in zip(actual_ops, eo):
                            np.testing.assert_array_equal(aa, bb)
                    else:
                        assert not np.isfinite(actual) or actual >= limit - 1.e-8


def test_oriented_candidate_arrays_preserve_directed_order_and_symmetric_first_encounter():
    import numpy as np
    from mrta_baselines import hga as h
    routes = ([8, 1, 5], [4, 0, 9], [7, 3], [6, 2])
    all_ids = np.array(sum((list(r) for r in routes), []), np.int64)
    lengths = np.array([len(r) for r in routes], np.int64)
    robot, position = np.empty(10, np.int64), np.empty(10, np.int64)
    for r, route in enumerate(routes):
        for i, u in enumerate(route):
            robot[u], position[u] = r, i
    near = np.array([[8, 4, 3], [4, 5, 7], [9, 6, 3], [7, 8, 5], [1, 0, 7],
                     [8, 3, 2], [2, 7, 4], [3, 2, 4], [1, 5, -1], [8, 4, 2]], np.int64)
    candidates = np.empty((6, len(all_ids) * near.shape[1], 2), np.int64)
    counts = np.full(6, -1, np.int64)
    index = {u: i for i, u in enumerate(all_ids)}
    # 9 -> 8 exists, 8 -> 9 does not, and 9 occurs later in all_ids.
    assert index[9] > index[8] and 8 in near[9] and 9 not in near[8]
    for longest in range(4):
        h._collect_oriented_candidates(all_ids, near, robot, position, lengths, longest, candidates, counts)
        for move in range(1, 7):
            expected = []
            for u in all_ids:
                ru, iu = robot[u], position[u]
                if move == 1 and ru != longest:
                    continue
                for v in near[u]:
                    if v < 0:
                        break
                    rv, iv = robot[v], position[v]
                    if move == 1 and ru == rv:
                        continue
                    if move in (2, 3) and (ru == rv or longest not in (ru, rv)):
                        continue
                    if move == 3 and (iu + 1 >= lengths[ru] or iv + 1 >= lengths[rv]):
                        continue
                    if move == 4 and (ru != rv or iu == iv):
                        continue
                    if move in (5, 6) and ru == rv:
                        continue
                    expected.append((int(u), int(v)))
            actual = [tuple(pair) for pair in candidates[move - 1, :counts[move - 1]]]
            assert actual == expected
            if move in (2, 3, 4, 6):
                def first_encounters(pairs):
                    seen, first = set(), []
                    for u, v in pairs:
                        key = frozenset((u, v))
                        if key not in seen:
                            first.append((u, v))
                            seen.add(key)
                    return first
                assert first_encounters(actual) == first_encounters(expected)
            if longest == 0 and move == 2:
                assert (9, 8) in actual


@pytest.mark.parametrize('route_objective', (False, True))
@pytest.mark.parametrize('fixed', (False, True))
def test_oriented_vnd_exhausts_all_six_fixed_gene_neighborhoods(route_objective,fixed):
    import numpy as np
    from mrta_baselines import hga as h
    from mrta_baselines.wag_vns import _priority_arrays
    config, _, solution = _fixture()
    if fixed:
        from mrta_reference.fixed_taskset import generate_taskset
        ts = generate_taskset((ParentWeld('p',(0.,9.),(6.6,9.)),ParentWeld('q',(10.,9.),(12.,9.)),
                               ParentWeld('a',(0.,2.),(3.,2.)),ParentWeld('b',(10.,2.),(12.,2.))))
        w = h._HGAWorkspace(ts.parents,config,FORMAL_SCOPE_V2,patterns=ts.patterns)
        rng = np.random.default_rng(59)
        raw = [[] for _ in range(4)]
        for node in w.atomic_nodes: raw[int(rng.choice(np.where(w.eligible[node])[0]))].append(node)
        routes = [np.array(r,np.int64) for r in raw]
        bits = [np.arange(len(r),dtype=np.int64)%2 for r in routes]
        routes,bits = w.repair(routes,w.initial_selected,directions=bits)
    else:
        w = h._HGAWorkspace(solution.parents, config, None, patterns=solution.patterns)
        routes = w.encode(solution)
        bits = [np.arange(len(r), dtype=np.int64) % 2 for r in routes]
    result = h._vnd_oriented_arrays(routes, bits, w.travel, w.processing, w.points, w.eligible, w.vnd_parent_index,
                                    w.nearest, w.parameters, 20, 0, 0, w.oriented_scratch, np.zeros(1, np.int64),
                                    route_objective=route_objective,fixed_starts=w.fixed_starts,
                                    fixed_stops=w.fixed_stops,fixed_lookup=w.fixed_lookup)
    current, directions, score, operations, _, pass_hit, candidate_hit, _ = result
    assert np.isfinite(score) and operations > 0 and not pass_hit and not candidate_hit
    expected = (max(h._oriented_route_cost(r, d, w.travel, w.processing) for r, d in zip(current, directions))
                if route_objective else
                _priority_arrays(current, w.travel, w.processing, w.points, w.parameters, directions)[0])
    assert score == pytest.approx(expected, abs=1.e-8)
    longest = int(np.argmax([h._oriented_route_cost(r, d, w.travel, w.processing) for r, d in zip(current, directions)]))
    for move in range(1, 7):
        for ru in range(4):
            for rv in range(4):
                if move == 1 and (ru == rv or ru != longest):
                    continue
                if move in (2, 3) and (ru == rv or longest not in (ru, rv)):
                    continue
                if move == 4 and ru != rv or move in (5, 6) and ru == rv:
                    continue
                for iu in range(len(current[ru])):
                    for iv in range(len(current[rv])):
                        if move == 4 and iu == iv or move == 3 and (iu + 1 >= len(current[ru]) or iv + 1 >= len(current[rv])):
                            continue
                        a, b = h._move_segments(current, move, ru, iu, rv, iv)
                        candidate, db = list(current), list(directions)
                        for r, segments in ((ru, a),) if move == 4 else ((ru, a), (rv, b)):
                            candidate[r], db[r] = h._materialize_segments(segments, current), h._materialize_directions(segments, directions)
                        if fixed:
                            candidate,db = h._merge_fixed_arrays(candidate,db,w.fixed_starts,w.fixed_stops,w.fixed_lookup)
                        if any(not w.eligible[n, r] for r, route in enumerate(candidate) for n in route):
                            continue
                        value = (max(h._oriented_route_cost(r, d, w.travel, w.processing) for r, d in zip(candidate, db))
                                 if route_objective else
                                 _priority_arrays(candidate, w.travel, w.processing, w.points, w.parameters, db)[0])
                        assert not np.isfinite(value) or value >= score - 1.e-8


def test_route_cycle_vnd_never_calls_native_coordination(monkeypatch):
    import numpy as np
    from mrta_baselines import hga as h
    config, _, solution = _fixture()
    w = h._HGAWorkspace(solution.parents, config, None, patterns=solution.patterns)
    routes = w.encode(solution)
    bits = [np.arange(len(r), dtype=np.int64) % 2 for r in routes]
    def forbidden(*args, **kwargs):
        raise AssertionError('native coordination called inside route-cycle VND')
    for name in ('_priority_arrays', '_fixed_native_update', '_fixed_native_pair', '_numeric_follow'):
        monkeypatch.setattr(h, name, forbidden)
    hits = np.zeros(4, np.int64)
    result = h._vnd_oriented_arrays.py_func(routes, bits, w.travel, w.processing, w.points, w.eligible,
        w.parent_index, w.nearest, w.parameters, 20, 0, 0, w.oriented_scratch, hits, route_objective=True)
    current, directions, score, operations, _, pass_hit, candidate_hit, _ = result
    assert operations > 0 and hits[3] == 0 and not pass_hit and not candidate_hit
    assert score == pytest.approx(max(h._oriented_route_cost(r, d, w.travel, w.processing)
                                     for r, d in zip(current, directions)), abs=1.e-8)
    _assert_valid(w.solution(current, w.initial_selected), config)
    assert all(len(r) == len(d) for r, d in zip(current, directions))


@pytest.mark.parametrize('fixed', (False, True))
def test_route_cycle_children_use_one_native_evaluation_and_reuse_best_timeline(monkeypatch,fixed):
    from dataclasses import replace
    from mrta_baselines import common, hga as h
    config = ScientificConfig()
    parents = (ParentWeld('a', (1., 9.), (2., 9.)), ParentWeld('b', (8., 9.), (9., 9.)))
    if fixed:
        from mrta_reference.fixed_taskset import generate_taskset,expand_routes
        parents = (ParentWeld('p',(0.,9.),(6.6,9.)),ParentWeld('q',(10.,9.),(12.,9.)),
                   ParentWeld('a',(0.,2.),(3.,2.)),ParentWeld('b',(10.,2.),(12.,2.)))
        ts = generate_taskset(parents,config)
    original, calls = h._priority_arrays, []
    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(result[0])
        return result
    def forbidden(*args, **kwargs):
        raise AssertionError('NATIVE/certifier called inside route-cycle HGA')
    monkeypatch.setattr(h, '_priority_arrays', observed)
    monkeypatch.setattr(common.NativeReferenceEvaluator, '__call__', forbidden)
    monkeypatch.setattr(common, 'certify_schedule', forbidden)
    settings = replace(AdaptedHGAConfig(), mu=3, lambda_size=2, max_iterations=4, vnd_objective='ROUTE_CYCLE')
    if fixed:
        result = h.run_adapted_hga(parents,config,settings,seed=731,time_limit=float('inf'),
            scope=FORMAL_SCOPE_V2,checkpoints=(),certify=False,candidate_evaluator=h.priority_schedule,fixed_taskset=ts)
    else:
        result = h.run_adapted_hga_v2(parents, config, settings, seed=731, time_limit=float('inf'), checkpoints=())
    assert result.iterations == 4 and result.termination_reason == 'ITERATION_LIMIT'
    initial_proposals = min(settings.mu, settings.initialization_reference_limit)
    assert len(calls) == result.reference_calls == settings.mu + result.iterations + initial_proposals
    assert result.accounting['vnd_unique_calls'] + result.accounting['vnd_cache_hits'] == settings.mu + result.iterations
    if not fixed:
        assert result.accounting['vnd_cache_hits'] > 0
    assert result.accounting['vnd_native_candidate_evaluations'] == 0 and result.certifier_calls == 0
    best = result.timely_best
    expected = h.priority_schedule(best.solution, config, best.directions)
    assert best.schedule.cmax == min(calls) == expected.cmax
    assert best.schedule.operations == expected.operations
    if fixed:
        atoms = [a for row in expand_routes(best.solution.routes) for a in row]
        assert sorted(atoms) == sorted(t.task_id for t in ts.tasks)
        assert len(atoms) == len(set(atoms))
        assert best.solution.patterns == ts.patterns


def _oriented_wait_fixture(two_rails=False):
    from mrta_baselines import hga as h
    coordinates = ((3.1896431826810465, .21917399373940183), (3.705434752413466, .6320241177990604),
                   (.9724609631777217, .4744404435755521), (3.1658989239446154, .6575792865855388),
                   (5.09087957129091, .8221933942533106), (8.540593049487441, .5244224216873925),
                   (1.2204224481040233, .5334787799689157), (2.3953114349999427, .8331953740528919))
    rails = (('u', 9.), ('l', 3.)) if two_rails else (('u', 9.),)
    parents = tuple(ParentWeld(prefix + str(i), (x, y), (x + length, y))
                    for prefix, y in rails for i, (x, length) in enumerate(coordinates))
    patterns = tuple(SplitPattern(p.parent_id, SplitKind.WHOLE) for p in parents)
    config = ScientificConfig()
    groups = tuple(Route(r, tuple((('u' if r < 2 else 'l') + str(i) + '::whole')
                                  for i in range(4 * (r % 2), 4 * (r % 2 + 1))))
                   if r < 2 or two_rails else Route(r, ()) for r in range(4))
    solution = canonicalize(parents, patterns, groups, config)
    return h._HGAWorkspace(parents, config, None, patterns=patterns), solution


def test_oriented_vnd_repairs_two_native_rejected_pairs_in_successive_moves():
    import numpy as np
    from mrta_baselines import hga as h
    from mrta_baselines.wag_vns import _priority_arrays
    w, solution = _oriented_wait_fixture(True)
    routes = w.encode(solution)
    directions = [np.array([0, 0, 1, 0], np.int64) for _ in range(4)]
    empty = [np.empty((0, 9)) for _ in range(4)]
    score, _, pairs, _, _ = h._fixed_native_update(routes, directions, w.points, w.processing, w.parameters,
        empty, np.zeros(2), empty, empty, np.ones(4, np.bool_), np.inf)
    assert not np.isfinite(score) and not np.isfinite(pairs).any()
    result = h._vnd_oriented_arrays(routes, directions, w.travel, w.processing, w.points, w.eligible,
        w.parent_index, w.nearest, w.parameters, 20, 0, 0, w.oriented_scratch, np.zeros(3, np.int64))
    current, bits, value, _, accepted, pass_hit, candidate_hit, rejected = result
    assert np.isfinite(value) and rejected == 0 and accepted >= 2
    assert not pass_hit and not candidate_hit
    assert value == _priority_arrays(current, w.travel, w.processing, w.points, w.parameters, bits)[0]


@pytest.mark.parametrize('rejected',[False,True])
def test_priority_progress_is_passive_and_matches_existing_coordinated_pair_rule(rejected):
    import math
    import numpy as np
    from mrta_baselines import hga as h
    w,solution=_oriented_wait_fixture(rejected)
    routes=w.encode(solution)
    directions=[np.array([0,0,1,0][:len(route)],np.int64) for route in routes]
    bits=tuple(tuple(int(b) for b in route) for route in directions)
    original=h.priority_schedule(solution,w.config,directions=bits)
    progress={}
    observed=h.priority_schedule(solution,w.config,directions=bits,progress=progress)
    assert observed.canonical_json()==original.canonical_json() and observed.directions==bits
    empty=[np.empty((0,9)) for _ in range(4)]
    _,_,pairs,_,_=h._fixed_native_update(routes,directions,w.points,w.processing,w.parameters,
        empty,np.zeros(2),empty,empty,np.ones(4,np.bool_),np.inf)
    assert progress['rejected_pairs']==sum(not math.isfinite(value) for value in pairs)


@pytest.mark.parametrize('route_objective', (False, True))
def test_oriented_prefix_bounds_match_complete_native_search_with_waits(route_objective):
    import numpy as np
    from mrta_baselines import hga as h
    from mrta_baselines.wag_vns import _priority_arrays
    w, solution = _oriented_wait_fixture()
    routes = w.encode(solution)
    _, bits, original_ops, _ = _priority_arrays(routes, w.travel, w.processing, w.points, w.parameters)
    assert any(op[8] == 4. for group in original_ops for op in group)
    args = (routes, bits, w.travel, w.processing, w.points, w.eligible, w.parent_index, w.nearest,
            w.parameters, 20, 0, 0, w.oriented_scratch)
    full = h._vnd_oriented_arrays(*args, np.zeros(3, np.int64), False, route_objective=route_objective)
    hits = np.zeros(3, np.int64)
    bounded = h._vnd_oriented_arrays(*args, hits, True, route_objective=route_objective)
    for actual, expected in zip(bounded[0] + bounded[1], full[0] + full[1]):
        np.testing.assert_array_equal(actual, expected)
    assert bounded[2:] == full[2:]
    if route_objective:
        return

    # This small VND need not encounter a reusable failed priority. Exercise a
    # real later gene edit against the independent, complete follower scorer.
    from mrta_baselines.wag_vns import _numeric_follow, _numeric_templates
    empty = [np.empty((0, 9)) for _ in range(4)]
    failures = np.full((4, 2), np.nan)
    score, _, _, nominal, follows = h._fixed_native_update(
        routes, bits, w.points, w.processing, w.parameters, empty, np.zeros(2),
        empty, empty, np.ones(4, np.bool_), np.inf, failure_out=failures)
    assert failures[0, 0] == 10  # reverse priority fails before the final task
    edited_bits = [d.copy() for d in bits]
    edited_bits[0][-1] ^= 1
    costs = np.array([h._oriented_route_cost(r, d, w.travel, w.processing)
                      for r, d in zip(routes, edited_bits)])
    progress = [h._fixed_follow_progress(n, f) for n, f in zip(nominal, follows)]
    assert h._fixed_prefix_reject(1, 0, np.array([3, 4, 0, 0]),
        np.array([True, False, False, False]), nominal, progress, costs, score,
        w.parameters[-1], failures)
    candidate = _numeric_templates(routes[0], edited_bits[0], w.points, w.processing,
                                  *w.parameters[:3])
    _, wait = _numeric_follow(nominal[1], candidate, 1, 0, *w.parameters[3:])
    assert not np.isfinite(wait)


def test_oriented_repair_inherits_genes_and_preserves_all_legal_pattern_families():
    import numpy as np
    from mrta_baselines import hga as h
    config, _, solution = _fixture()
    w = h._HGAWorkspace(solution.parents, config, None, patterns=solution.patterns)
    routes = w.encode(solution)
    bits = [np.arange(len(r), dtype=np.int64) % 2 for r in routes]
    repaired, directions = w.repair(routes, w.initial_selected, directions=bits)
    for actual, expected in zip(repaired + directions, routes + bits):
        np.testing.assert_array_equal(actual, expected)
    inherited, inherited_bits = list(routes), list(bits)
    inherited[0], inherited_bits[0] = routes[1], bits[1]
    repaired, directions = w.repair(inherited, w.initial_selected, 0, directions=inherited_bits)
    donor = dict(zip(routes[1], bits[1]))
    for route, db in zip(repaired, directions):
        for i in range(1, len(route)):
            if route[i] in donor:
                assert db[i] == donor[route[i]]
    _assert_valid(w.solution(repaired, w.initial_selected), config)
    parents = (ParentWeld('upper', (1., 8.), (5., 8.)), ParentWeld('lower', (6., 4.), (10., 4.)),
               ParentWeld('handover', (2., 5.), (3., 7.)))
    w = h._HGAWorkspace(parents, config, FORMAL_SCOPE_V2)
    base_solution = h.initialize_hga_region_seed(parents, config, scope=FORMAL_SCOPE_V2)
    base = w.encode(base_solution)
    bits = [h._greedy_route_directions(route, w.travel) for route in base]
    families = set()
    for parent, options in enumerate(w.options):
        for option in options:
            selected = w.initial_selected.copy()
            selected[parent] = option
            routes, db = w.repair(base, selected, directions=bits)
            _assert_valid(w.solution(routes, selected), config)
            assert all(len(route) == len(d) and np.all((d == 0) | (d == 1)) for route, d in zip(routes, db))
            assert all(w.eligible[n, r] for r, route in enumerate(routes) for n in route)
            families.add(w.patterns[option].kind)
    assert families == {SplitKind.WHOLE, SplitKind.Y_SPLIT, SplitKind.X_SPLIT}


def test_explicit_hga_keeps_existing_finite_budget_callers_without_internal_coordination(monkeypatch):
    from dataclasses import replace
    from mrta_baselines import common, hga as h
    config = ScientificConfig()
    parents = (ParentWeld('a', (1., 9.), (2., 9.)), ParentWeld('b', (8., 9.), (9., 9.)))
    def forbidden(*args, **kwargs):
        raise AssertionError('NATIVE/certifier called inside explicit HGA')
    monkeypatch.setattr(common.NativeReferenceEvaluator, '__call__', forbidden)
    monkeypatch.setattr(common, 'certify_schedule', forbidden)
    settings = replace(AdaptedHGAConfig(), max_iterations=2)
    result = h.run_adapted_hga_v2(parents, config, settings, seed=731, time_limit=60., checkpoints=(60.,))
    assert result.iterations == 2 and result.termination_reason == 'ITERATION_LIMIT'
    assert result.timely_best is not None and result.checkpoints[60.] is not None
    assert result.certifier_calls == 0
    expired = h.run_adapted_hga_v2(parents, config, settings, seed=731, time_limit=1.e-12, checkpoints=())
    assert expired.iterations == 0 and expired.termination_reason == 'TIME_LIMIT'
    assert expired.timely_best is None and expired.certifier_calls == 0


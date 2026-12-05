from __future__ import annotations

import pytest


@pytest.fixture(scope="module")
def s3a_validation_module():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/"scripts/run_s3a_validation_200.py"
    spec=importlib.util.spec_from_file_location("s3a_validation_batch_test",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def _s3a_validation_row(runner,item,method,*,initial=120.,final=100.):
    _,solution,directions=_k2_tiny_teacher(runner.pipeline)
    row=runner.new_row(item,method,{})
    row.update(initial_status="FEASIBLE",final_status="FEASIBLE",initial_cmax_s=initial,final_cmax_s=final,
        initialization_runtime_s=3.,search_runtime_s=4.,runtime_s=7.,shared_initialization_runtime_s=3. if method=="C" else 0.,
        initial_native_evaluations=1,search_native_evaluations=2,native_evaluations=3,
        restore_native_evaluations=int(method=="C"),shared_initial_native_evaluations=int(method=="C"),
        selected_epoch="" if method=="A" else 24,iterations=200000 if method=="A" else 2,
        termination_reason="ITERATION_LIMIT" if method=="A" else "LOCAL_OPTIMUM")
    if method=="A":
        row["initial_solution"]=row["final_solution"]=runner.base.json_text(
            runner.pipeline.experiment.solution_record(solution,directions,runner.CONFIG))
    return runner.finish_costs(row)


def test_s3a_validation_actual_selection_is_200_stratified_nonpilot_and_resumes(monkeypatch,tmp_path,s3a_validation_module):
    from collections import Counter
    runner=s3a_validation_module
    monkeypatch.setattr(runner,"SELECTION",tmp_path/"layout_selection.csv")
    selected=runner.selection()
    assert len(selected)==len({item["name"] for item in selected})==200
    assert Counter(item["stratum"] for item in selected)=={layer:20 for layer in range(1,11)}
    assert not ({item["name"] for item in selected}&{name for name,_ in runner.pipeline.S3A_CASES})
    before=runner.SELECTION.read_bytes()
    assert b"\r\r\n" not in before and len(before.splitlines())==201
    assert [item["name"] for item in runner.selection()]==[item["name"] for item in selected]
    assert runner.SELECTION.read_bytes()==before
    runner.SELECTION.write_bytes(before.replace(b"20261129",b"20261128",1))
    with pytest.raises(ValueError,match="preserved without resampling"):runner.selection()


def test_s3a_validation_a_uses_the_same_full_hga_initial_snapshot_without_extra_tcp(monkeypatch,s3a_validation_module):
    import json
    from types import SimpleNamespace
    runner=s3a_validation_module
    item,solution,directions=_k2_tiny_teacher(runner.pipeline);item["stratum"]=1
    initial_bits=((1,),(0,),(1,),(0,))
    result=SimpleNamespace(certifier_calls=0,initial_candidate=SimpleNamespace(solution=solution,directions=initial_bits,
        schedule=SimpleNamespace(feasible=True,cmax=120.)),schedule=SimpleNamespace(feasible=True,cmax=100.),
        solution=solution,directions=directions,tcp_diagnostics={"initialization_elapsed_s":5.},initialization_time=3.,search_time=9.,actual_runtime=12.,
        initial_reference_calls=40,reference_calls=600040,iterations=200000,termination_reason="ITERATION_LIMIT")
    calls=[]
    def execute(parents,config,settings,**options):
        calls.append(options)
        assert settings is runner.pipeline.SETTINGS and settings.vnd_tcp_candidate_cap==2
        assert options==dict(seed=20261129,time_limit=float("inf"),scope=runner.SCOPE,checkpoints=(),certify=False,
            candidate_evaluator=runner.base.priority_schedule,fixed_taskset=item["taskset"],init_mode="original",initialization_only=False)
        return result
    monkeypatch.setattr(runner.base,"run_adapted_hga",execute)
    row=runner.run_a(item,runner.new_row(item,"A",{}))
    assert len(calls)==1 and row["initial_cmax_s"]==120. and row["final_cmax_s"]==100.
    assert json.loads(row["initial_solution"])["directions"]==[[1],[0],[1],[0]]
    assert json.loads(row["final_solution"])["directions"]==[[0],[0],[0],[0]]
    assert row["initial_native_evaluations"]==40 and row["search_native_evaluations"]==600000
    assert row["initialization_runtime_s"]==5. and row["search_runtime_s"]==7.
    assert runner.complete(row,item,"A")


def test_s3a_validation_initial_cost_includes_existing_evaluator_preparation(monkeypatch,s3a_validation_module):
    from mrta_baselines import common
    runner=s3a_validation_module
    item,_,_=_k2_tiny_teacher(runner.pipeline)
    evaluator=common.CommonBaselineEvaluator(item["taskset"].parents,runner.CONFIG,runner.SCOPE,
        time_limit=float("inf"),checkpoints=(),certify=False,candidate_evaluator=runner.base.priority_schedule)
    evaluator.started=10.
    monkeypatch.setattr(common.time,"perf_counter",lambda:17.)
    evaluator.accounting.reference_calls=40
    evaluator.start_tcp_search()
    assert evaluator.tcp_phase=="search" and evaluator.tcp_diagnostics["initialization_elapsed_s"]==7.
    assert evaluator.tcp_diagnostics["initialization_accounting_snapshot"]["reference_calls"]==40


def test_s3a_validation_c_no_feasible_init_does_not_use_a_final_solution(monkeypatch,s3a_validation_module):
    runner=s3a_validation_module
    item,_,_=_k2_tiny_teacher(runner.pipeline);item["stratum"]=1
    a_row=_s3a_validation_row(runner,item,"A")
    a_row.update(initial_status="NO_FEASIBLE_HGA_INIT",initial_cmax_s="",initial_solution="")
    assert a_row["final_status"]=="FEASIBLE"
    monkeypatch.setattr(runner,"_CHECKPOINT",{"learning":{"full_gnn":{"selected_epoch":24}}},raising=False)
    def forbidden(*args,**kwargs):pytest.fail("C cannot substitute the later GA solution or run another initialization")
    monkeypatch.setattr(runner.search,"run_gnn_vns_br",forbidden)
    row=runner.run_gnn(item,"C",runner.new_row(item,"C",{}),a_row)
    assert row["final_status"]=="NO_FEASIBLE_HGA_INIT" and row["final_cmax_s"]==""
    assert row["runtime_s"]==row["native_evaluations"]==0 and row["end_to_end_runtime_s"]==3.
    assert runner.complete(row,item,"C",24)


def test_s3a_validation_native_c_restore_matches_a_and_reuses_final_arrays(monkeypatch,s3a_validation_module):
    from dataclasses import replace
    runner=s3a_validation_module
    item,solution,directions=_k2_tiny_teacher(runner.pipeline);item["stratum"]=1
    model,checkpoint=runner.model_data()
    monkeypatch.setattr(runner,"_MODEL",model,raising=False);monkeypatch.setattr(runner,"_CHECKPOINT",checkpoint,raising=False)
    monkeypatch.setattr(runner,"BR_SETTINGS",replace(runner.BR_SETTINGS,max_rounds=1))
    monkeypatch.setattr(runner.search,"candidate_actions",lambda *args:[])
    initial=runner.base.priority_schedule(solution,runner.CONFIG,directions=directions)
    assert initial.feasible
    a_row=_s3a_validation_row(runner,item,"A",initial=initial.cmax,final=initial.cmax)
    calls=[];original=runner.search._priority_arrays
    def native(*args,**options):
        calls.append(1);return original(*args,**options)
    def forbidden(*args,**kwargs):pytest.fail("the shared start must bypass independent initialization")
    monkeypatch.setattr(runner.search,"_priority_arrays",native)
    monkeypatch.setattr(runner.search.FixedWorkspace,"initialize_feasible",forbidden)
    row=runner.run_gnn(item,"C",runner.new_row(item,"C",{}),a_row)
    assert len(calls)==row["native_evaluations"]==row["restore_native_evaluations"]==1
    assert row["initial_cmax_s"]==row["final_cmax_s"]==initial.cmax
    assert row["search_native_evaluations"]==0 and row["end_to_end_native_evaluations"]==2
    a_row["initial_cmax_s"]+=1.
    failed=runner.run_case((item,"C",a_row,{}))
    assert failed["final_status"]=="ERROR" and failed["final_cmax_s"]==""
    assert "Cmax/call count differs" in failed["error"] and not runner.complete(failed,item,"C",24)


@pytest.mark.parametrize("native_code,expected",[(1,"INFEASIBLE"),(2,"DEADLOCK"),(4,"NUMERIC_FAILURE"),(None,"NO_FEASIBLE_GNN_INIT")])
def test_s3a_validation_regular_gnn_failures_are_terminal_without_fake_cmax(
        monkeypatch,s3a_validation_module,native_code,expected):
    from types import SimpleNamespace
    runner=s3a_validation_module
    item,_,_=_k2_tiny_teacher(runner.pipeline);item["stratum"]=1
    monkeypatch.setattr(runner,"_CHECKPOINT",{"learning":{"full_gnn":{"selected_epoch":24}}},raising=False)
    monkeypatch.setattr(runner,"_MODEL",object(),raising=False)
    def fail(*args,**options):
        assert options["reconstruction_seed"]==20261129 and options["reconstruction_time_limit"]==175.
        assert options["settings"].top_k==runner.search.BRConfig().top_k and options["settings"].max_rounds==200
        error=runner.search.GNNInitializationError("no feasible initialization")
        error.workspace=SimpleNamespace(evaluations=7,initialization={"failure_native_code":native_code,"status":"TIME_LIMIT"})
        raise error
    monkeypatch.setattr(runner.search,"run_gnn_vns_br",fail)
    row=runner.run_gnn(item,"B",runner.new_row(item,"B",{}),None)
    assert row["final_status"]==expected and row["final_cmax_s"]==row["initial_cmax_s"]==""
    assert row["native_evaluations"]==7 and runner.complete(row,item,"B",24)


def test_s3a_validation_pairwise_signs_and_failed_cmax_are_excluded(s3a_validation_module):
    runner=s3a_validation_module
    item,_,_=_k2_tiny_teacher(runner.pipeline);item["stratum"]=1
    rows={(item["name"],method):_s3a_validation_row(runner,item,method,initial=120. if method=="B" else 100.,
        final={"A":100.,"B":110.,"C":90.}[method]) for method in runner.METHODS}
    c_row=runner.enriched(rows[item["name"],"C"],rows)
    assert c_row["final_vs_a_delta_s"]==-10. and c_row["final_vs_a_relative_pct"]==-10.
    assert c_row["initial_vs_b_relative_pct"]==pytest.approx(-100./6.)
    assert c_row["improvement_relative_pct"]==-10.
    stats=runner.paired(rows,"B","A")
    assert stats["n"]==1 and stats["losses"]==1 and stats["mean_relative_pct"]==10.
    rows[item["name"],"B"].update(final_status="DEADLOCK",final_cmax_s="")
    assert runner.paired(rows,"B","A")["n"]==0
    assert runner.enriched(rows[item["name"],"B"],rows)["final_vs_a_relative_pct"]==""


def test_s3a_validation_resume_keeps_a_and_retries_only_error_phases(monkeypatch,tmp_path,s3a_validation_module):
    from concurrent.futures import Future
    runner=s3a_validation_module
    item,_,_=_k2_tiny_teacher(runner.pipeline);item["stratum"]=1
    monkeypatch.setattr(runner,"DIRECTORY",tmp_path)
    monkeypatch.setattr(runner,"SUMMARY",tmp_path/"summary.md")
    monkeypatch.setattr(runner.base,"worker_count",lambda *args:1)
    calls=[];fail_b=[True]
    class Pool:
        def __init__(self,**kwargs):assert kwargs["max_workers"]==1
        def submit(self,function,job):
            layout,method,a_row,environment=job;calls.append(method)
            if method=="C":
                # A has already been persisted; a crash here cannot lose it.
                saved,_=runner.read_outcomes([item],24)
                assert saved[item["name"],"A"]["iterations"]=="200000"
            row=_s3a_validation_row(runner,layout,method)
            if method=="B" and fail_b[0]:row.update(final_status="ERROR",final_cmax_s="",error="interrupted")
            future=Future();future.set_result(row);return future
        def shutdown(self,**kwargs):pass
    monkeypatch.setattr(runner,"ProcessPoolExecutor",Pool)
    with pytest.raises(RuntimeError,match="ERROR/incomplete"):runner.run([item],{},24)
    assert calls==["A","B","C"]
    saved,latest=runner.read_outcomes([item],24)
    assert set(saved)=={("tiny","A"),("tiny","C")} and latest["tiny","B"]["final_status"]=="ERROR"
    fail_b[0]=False;calls.clear()
    assert runner.run([item],{},24) and calls==["B"]
    saved,_=runner.read_outcomes([item],24)
    assert len(saved)==3 and saved["tiny","C"]["final_vs_b_relative_pct"]=="0.0"
    assert b"\r\r\n" not in (tmp_path/"results.csv").read_bytes()
    calls.clear();assert runner.run([item],{},24) and calls==[]
    # An interrupted physical row is ignored and removed on the next append.
    with (tmp_path/"results.csv").open("ab") as stream:stream.write(b"unfinished,")
    assert len(runner.read_outcomes([item],24)[0])==3
    runner.append(saved["tiny","A"])
    assert b"unfinished" not in (tmp_path/"results.csv").read_bytes()


def test_s3a_validation_dead_worker_is_not_an_algorithm_failure(monkeypatch,tmp_path,s3a_validation_module):
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    runner=s3a_validation_module
    item,_,_=_k2_tiny_teacher(runner.pipeline);item["stratum"]=1
    monkeypatch.setattr(runner,"DIRECTORY",tmp_path);monkeypatch.setattr(runner,"SUMMARY",tmp_path/"summary.md")
    monkeypatch.setattr(runner.base,"worker_count",lambda *args:1)
    class Pool:
        def __init__(self,**kwargs):pass
        def submit(self,*args):
            future=Future();future.set_exception(BrokenProcessPool("initializer could not load model"));return future
        def shutdown(self,**kwargs):pass
    monkeypatch.setattr(runner,"ProcessPoolExecutor",Pool)
    with pytest.raises(BrokenProcessPool):runner.run([item],{},24)
    assert runner.read_outcomes([item],24)==({},{})


def test_s3a_validation_pool_failure_preserves_another_finished_a(monkeypatch,tmp_path,s3a_validation_module):
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    runner=s3a_validation_module
    item,_,_=_k2_tiny_teacher(runner.pipeline);item["stratum"]=1
    items=[item,dict(item,name="second",geometry_seed=2)]
    monkeypatch.setattr(runner,"DIRECTORY",tmp_path);monkeypatch.setattr(runner,"SUMMARY",tmp_path/"summary.md")
    monkeypatch.setattr(runner.base,"worker_count",lambda *args:2)
    class Pool:
        def __init__(self,**kwargs):pass
        def submit(self,function,job):
            layout,method,*_=job;future=Future()
            if layout["name"]=="second":future.set_exception(BrokenProcessPool("another worker died"))
            else:future.set_result(_s3a_validation_row(runner,layout,method))
            return future
        def shutdown(self,**kwargs):pass
    monkeypatch.setattr(runner,"ProcessPoolExecutor",Pool)
    with pytest.raises(BrokenProcessPool):runner.run(items,{},24)
    saved,latest=runner.read_outcomes(items,24)
    assert set(saved)==set(latest)=={("tiny","A")}


def test_s3a_validation_summary_requires_both_start_and_reconstruction_evidence(monkeypatch,tmp_path,s3a_validation_module):
    runner=s3a_validation_module
    item,_,_=_k2_tiny_teacher(runner.pipeline);item["stratum"]=1
    monkeypatch.setattr(runner,"SUMMARY",tmp_path/"summary.md")
    rows={(item["name"],method):_s3a_validation_row(runner,item,method,initial=120. if method=="B" else 100.,
        final={"A":100.,"B":110.,"C":90.}[method]) for method in runner.METHODS}
    runner.summarize([item],rows,rows)
    assert "这些配对结果支持" in runner.SUMMARY.read_text(encoding="utf-8")
    rows[item["name"],"C"].update(final_cmax_s=105.)  # The same starting advantage alone is insufficient.
    runner.summarize([item],rows,rows)
    assert "不能直接归因于独立初始化拖累" in runner.SUMMARY.read_text(encoding="utf-8")


def test_s3a_validation_windows_spawn_loads_existing_model_and_fixed_tasksets(monkeypatch):
    import importlib
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    runner=importlib.import_module("run_s3a_validation_200")
    item,_,_=_k2_tiny_teacher(runner.pipeline);item["stratum"]=1
    a_row=_s3a_validation_row(runner,item,"A")
    a_row.update(initial_status="NO_FEASIBLE_HGA_INIT",initial_cmax_s="",initial_solution="")
    # Two synthetic tasks test the actual Windows process/import/model path.
    # No VALIDATION layout, teacher, labeling or formal HGA/GNN search is run.
    with ProcessPoolExecutor(max_workers=2,initializer=runner.worker_init) as pool:
        futures=[pool.submit(runner.run_case,(dict(item,name=f"synthetic_{i}"),"C",a_row,{})) for i in range(2)]
        rows=[future.result(timeout=180.) for future in futures]
    assert all(row["final_status"]=="NO_FEASIBLE_HGA_INIT" and row["native_evaluations"]==0 for row in rows)
    assert all(row["selected_epoch"]==24 and row["error"]=="" for row in rows)


@pytest.fixture(scope="module")
def k2_training_modules():
    import importlib.util
    from pathlib import Path
    import torch
    torch.set_num_threads(1)
    path=Path(__file__).resolve().parents[1]/"scripts/run_hga_k2_0p5m_train.py"
    spec=importlib.util.spec_from_file_location("k2_training_pipeline_test",path)
    pipeline=importlib.util.module_from_spec(spec);spec.loader.exec_module(pipeline)
    training,search=pipeline.learning_modules()
    return pipeline,training,search


def _k2_small_graph(search):
    import torch
    nodes=torch.zeros((5,12));nodes[0,0]=1.;nodes[1:,1]=1.
    for r in range(4):nodes[r+1,r+2]=1.
    edges=[(i,i) for i in range(5)]+[(0,r) for r in range(1,5)]+[(r,0) for r in range(1,5)]
    groups=torch.tensor([[0,1,1,2],[0,2,1,2],[0,3,2,3]],dtype=torch.long)
    return search.LocalGraph(nodes,torch.tensor(edges,dtype=torch.long).T,
        torch.tensor([0]*5+[1]*8),torch.tensor([[0.,0.,0.,0.]]*5+[[1.,1.,.1,.2]]*8),
        groups,torch.zeros((3,16)),torch.stack((groups.flatten(),torch.arange(12))),
        ("a",),("p",),(0,),torch.ones(4,dtype=torch.bool),search.FeatureConfig())


def _k2_tiny_teacher(pipeline):
    from mrta_reference.model import ParentWeld
    parents=(ParentWeld("a",(1.,10.),(2.,10.)),ParentWeld("b",(18.,10.),(19.,10.)),
             ParentWeld("c",(1.,2.),(2.,2.)),ParentWeld("d",(18.,2.),(19.,2.)))
    taskset=pipeline.base.generate_taskset(parents,pipeline.CONFIG)
    routes={r:[taskset.tasks[r].task_id] for r in range(4)}
    solution=pipeline.experiment.canonicalize(taskset.parents,taskset.patterns,routes,pipeline.CONFIG,scope=pipeline.SCOPE)
    directions=((0,),(0,),(0,),(0,))
    item=dict(name="tiny",geometry_seed=1,atoms=len(taskset.tasks),taskset=taskset)
    return item,solution,directions


def _s3a_complete_failure(pipeline,item):
    row=pipeline.teacher_row(item)
    row.update(status="DEADLOCK",iterations=200000,termination_reason="ITERATION_LIMIT",final_feasible=0,
        runtime_s=10.,terminal_failure_reason="dispatch_deadlock",tcp_gi_candidate_evaluations=0,
        route_available=0,route_missing_reason="no_complete_route_returned")
    return row


def test_s3a_training_paths_and_all_stage_never_read_or_run_old_experiments(monkeypatch,k2_training_modules):
    import sys
    pipeline,_,_=k2_training_modules
    assert pipeline.SCOPE.reference_scheduler_policy_id=="NATIVE_TCP_S3A_ONLY_V1"
    assert pipeline.RESULTS.name=="hga_k2_0p5m_s3a_teachers" and pipeline.LABELS.name=="hga_k2_0p5m_s3a"
    assert pipeline.MODEL.name=="gnn_vns_br_hga_k2_0p5m_s3a.pt"
    calls=[];items=[dict(name="a")]
    monkeypatch.setattr(sys,"argv",["run_hga_k2_0p5m_train.py","--stage","all","--workers","56","--train-threads","56"])
    monkeypatch.setattr(pipeline,"load_inputs",lambda:items)
    monkeypatch.setattr(pipeline,"read_teachers",lambda cohort:{})
    monkeypatch.setattr(pipeline,"audit_environment",lambda workers:calls.append(("audit",workers)))
    def forbidden(*args,**kwargs):pytest.fail("out-of-scope experiment or legacy read")
    for name in ("old_route_audit","s3a_pilot","validation_inputs","train_depths_stage"):
        monkeypatch.setattr(pipeline,name,forbidden)
    monkeypatch.setattr(pipeline,"teachers_stage",lambda cohort,workers:calls.append(("teachers",workers)) or True)
    monkeypatch.setattr(pipeline,"labels_stage",lambda cohort,workers:calls.append(("labels",workers)) or True)
    monkeypatch.setattr(pipeline,"train_stage",lambda cohort,threads:calls.append(("train",threads)) or {})
    monkeypatch.setattr(pipeline,"write_summary",lambda *args,**kwargs:None)
    assert pipeline.main()==0
    assert calls==[("audit",56),("teachers",56),("labels",56),("train",56)]


def test_s3a_training_teacher_resume_rejects_old_policy_errors_and_incomplete(monkeypatch,tmp_path,k2_training_modules):
    from concurrent.futures import Future
    pipeline,_,_=k2_training_modules
    items=[dict(name=name,geometry_seed=index,atoms=4) for index,name in enumerate(("complete","error","incomplete"))]
    monkeypatch.setattr(pipeline,"RESULTS",tmp_path)
    monkeypatch.setattr(pipeline,"write_summary",lambda *args,**kwargs:None)
    monkeypatch.setattr(pipeline.base,"resource_info",lambda workers:dict(cpu_workers=1,memory_budget_mb=2048.))
    for item in items:
        row=_s3a_complete_failure(pipeline,item)
        if item["name"]!="complete":row.update(status=item["name"].upper(),error="interrupted or failed")
        pipeline.experiment.append_row("teachers",row,directory=tmp_path,fieldnames=pipeline.TEACHER_FIELDS,allow_shards=True)
    row=_s3a_complete_failure(pipeline,items[0])
    assert pipeline.valid_teacher(row,items[0])
    assert not pipeline.valid_teacher({**row,"evaluation_policy":"NATIVE_TCP_EVENT_DISPATCH_V1"},items[0])
    called=[]
    class Pool:
        def __init__(self,**kwargs):pass
        def submit(self,fn,item,environment):
            called.append(item["name"]);future=Future();future.set_result(_s3a_complete_failure(pipeline,item));return future
        def shutdown(self,**kwargs):pass
    monkeypatch.setattr(pipeline,"ProcessPoolExecutor",Pool)
    assert pipeline.teachers_stage(items,56) and called==["error","incomplete"]
    assert len(pipeline.read_teachers(items))==3
    assert pipeline.teachers_stage(items,56) and called==["error","incomplete"]


def test_s3a_training_old_teacher_is_rejected_before_native_restoration(monkeypatch,k2_training_modules):
    pipeline,training,_=k2_training_modules;item,_,_=_k2_tiny_teacher(pipeline)
    row=_s3a_complete_failure(pipeline,item)
    monkeypatch.setattr(training,"FixedWorkspace",lambda *args,**kwargs:pytest.fail("old teacher was scheduled"))
    with pytest.raises(ValueError,match="only original-initialized"):
        training.build_k2_supervision("tiny",item["taskset"],{**row,"evaluation_policy":"OLD_POLICY"})
    examples,stats=training.build_k2_supervision("tiny",item["taskset"],row)
    assert examples==[] and stats["route_missing"] and stats["FEASIBLE"]==stats["DEADLOCK"]==0


def test_s3a_training_labels_cross_40_boundaries_use_56_and_resume(monkeypatch,tmp_path,k2_training_modules):
    from concurrent.futures import Future
    from dataclasses import asdict
    import torch
    pipeline,training,search=k2_training_modules
    items=[dict(name=f"item_{i:03d}",geometry_seed=i,atoms=4,taskset=None) for i in range(120)]
    monkeypatch.setattr(pipeline,"LABELS",tmp_path)
    monkeypatch.setattr(pipeline,"read_teachers",lambda cohort:{item["name"]:dict(final_feasible=0) for item in cohort})
    monkeypatch.setattr(training,"fit_training_normalization",lambda **kwargs:search.FeatureConfig())
    monkeypatch.setattr(pipeline.base,"resource_info",lambda workers:dict(cpu_workers=56,memory_budget_mb=100000.))
    monkeypatch.setattr(pipeline.base,"worker_count",lambda *args,**kwargs:56)
    submitted=[];interrupted=[False]
    class InterruptOnce(Future):
        def result(self,*args,**kwargs):
            if not interrupted[0]:interrupted[0]=True;raise KeyboardInterrupt
            return super().result(*args,**kwargs)
    class Pool:
        def __init__(self,**kwargs):assert kwargs["max_workers"]==56
        def submit(self,fn,job):
            item=job[0];submitted.append(item["name"]);future=InterruptOnce()
            future.set_result(dict(layout_id=item["name"],geometry_seed=item["geometry_seed"],atomic_task_count=4,
                examples=[],stats=dict(route_missing=True),worker_peak_rss_mb=500.))
            return future
        def shutdown(self,**kwargs):pass
    monkeypatch.setattr(pipeline,"ProcessPoolExecutor",Pool)
    assert not pipeline.labels_stage(items,56)
    assert len(submitted)==80 and len(list(tmp_path.glob("labels_*.pt")))==2
    first=torch.load(tmp_path/"labels_001.pt",weights_only=True)
    assert first["worker_count"]==56 and pipeline.matches_dispatch_metadata(first)
    assert pipeline.labels_stage(items,56) and pipeline.labels_stage(items,56)
    assert len(submitted)==len(set(submitted))==120
    for path,batch in pipeline.label_batches(items):assert pipeline.read_label_batch(path,batch,asdict(search.FeatureConfig()))
    old=torch.load(tmp_path/"labels_001.pt",weights_only=True);old.pop("evaluation_policy");torch.save(old,tmp_path/"labels_001.pt")
    with pytest.raises(ValueError,match="different cohort"):
        pipeline.labels_stage(items,56)


def test_s3a_training_checkpoint_is_policy_tagged_gat2_and_old_copy_is_not_reused(monkeypatch,tmp_path,k2_training_modules):
    from dataclasses import asdict
    import torch
    pipeline,training,search=k2_training_modules
    graph=_k2_small_graph(search);names=[f"item_{i:04d}" for i in range(3000)]
    examples=[(name,graph,torch.tensor([[0,2]]),torch.tensor([1.,0.,1.])) for name in names[:2]]
    records=[dict(layout_id=name,examples=[1],stats={}) for name in names[:2]]
    monkeypatch.setattr(pipeline,"MODEL",tmp_path/"models/new_s3a.pt")
    monkeypatch.setattr(pipeline,"RESULTS",tmp_path/"results")
    monkeypatch.setattr(training,"ROOT",tmp_path)
    monkeypatch.setattr(pipeline,"label_data",lambda cohort:(examples,records,asdict(graph.normalization)))
    model=pipeline.train_stage([dict(name=name) for name in names],1)
    assert pipeline.matches_dispatch_metadata(model) and model["gat_layers"]==2 and model["with_feasibility"]
    assert model["training"]["epochs"]==24 and model["training"]["seed"]==20261126
    learning=model["learning"]["full_gnn"]
    assert len(learning["train_layouts"])==2400 and len(learning["held_train_layouts"])==600
    assert not set(learning["train_layouts"])&set(learning["held_train_layouts"])
    original=pipeline.MODEL.read_bytes()
    monkeypatch.setattr(pipeline,"label_data",lambda *args:pytest.fail("completed S3a model retrained"))
    assert pipeline.train_stage([],1)["evaluation_policy"]=="NATIVE_TCP_S3A_ONLY_V1"
    assert pipeline.MODEL.read_bytes()==original
    model.pop("evaluation_policy");torch.save(model,pipeline.MODEL)
    with pytest.raises(ValueError,match="another experiment"):
        pipeline.train_stage([],1)


def test_s3a_training_minimal_package_is_reusable_and_imports_without_legacy_data(tmp_path,k2_training_modules):
    import os,subprocess,sys
    pipeline,_,_=k2_training_modules
    target=tmp_path/"transfer";pipeline.prepare_hpc_package(target)
    files={p.relative_to(target) for p in target.rglob("*") if p.is_file()}
    assert all(p.stat().st_size<100000000 for p in target.rglob("*") if p.is_file())
    assert not any(p.suffix in (".pt",".csv",".zip") or '.git' in p.parts or '.venv' in p.parts for p in files)
    from pathlib import Path
    assert {p for p in files if p.suffix==".jsonl"}=={Path("project/data/weld_layout/scale1000_0p5m/train.jsonl")}
    before={p:(target/p).stat().st_mtime_ns for p in files}
    pipeline.prepare_hpc_package(target)
    assert before=={p:(target/p).stat().st_mtime_ns for p in files}
    environment=dict(os.environ);environment.pop("PYTHONPATH",None);environment["PYTHONDONTWRITEBYTECODE"]="1"
    code="import sys;sys.path.insert(0,'scripts');import run_hga_k2_0p5m_train as p;p.audit_environment(56);x=p.load_inputs();assert len(x)==3000 and not p.read_teachers(x);assert p.SCOPE.reference_scheduler_policy_id=='NATIVE_TCP_S3A_ONLY_V1';print('PURE_S3A_PACKAGE_IMPORT_OK')"
    result=subprocess.run([sys.executable,"-B","-X","utf8","-c",code],cwd=target/"project",env=environment,
        capture_output=True,text=True,encoding="utf-8",timeout=90)
    assert result.returncode==0,result.stdout+result.stderr
    assert "PURE_S3A_PACKAGE_IMPORT_OK" in result.stdout


def test_s3a_training_hpc_prepare_merges_existing_root_in_place(monkeypatch,tmp_path,k2_training_modules):
    from pathlib import Path
    pipeline,_,_=k2_training_modules
    source=tmp_path/"source_project";source.mkdir()
    (tmp_path/"commands").mkdir()
    for name in ("prepare_hga_k2_gat2_s3a_hpc.cmd","run_hga_k2_gat2_s3a.cmd"):
        (tmp_path/"commands"/name).write_text("@echo off\n",encoding="utf-8")
    readme=tmp_path/"README_HPC_CMD.md";readme.write_text("# Full instructions\n\n## Earlier records\nPreserve this too.\n",encoding="utf-8")
    script=Path("scripts/entry.py");train=Path("data/train.jsonl")
    for rel,content in ((script,"source code"),(train,"original TRAIN")):
        (source/rel).parent.mkdir(parents=True,exist_ok=True);(source/rel).write_text(content,encoding="utf-8")
    keep=tmp_path/"project/results/old.csv";keep.parent.mkdir(parents=True);keep.write_bytes(b"historical result")
    environment=tmp_path/".venv/keep.txt";environment.parent.mkdir();environment.write_bytes(b"existing environment")
    monkeypatch.setattr(pipeline,"ROOT",source)
    monkeypatch.setattr(pipeline,"TRAIN",source/train)
    monkeypatch.setattr(pipeline,"hpc_source_files",lambda:[script,train])
    before_dirs={p.name for p in tmp_path.iterdir() if p.is_dir()};before_readme=readme.read_bytes()
    pipeline.prepare_hpc_package(tmp_path)
    assert (tmp_path/"project"/script).read_text()=="source code"
    assert (tmp_path/"project"/train).read_text()=="original TRAIN"
    assert keep.read_bytes()==b"historical result" and environment.read_bytes()==b"existing environment"
    assert readme.read_bytes()==before_readme and before_dirs=={p.name for p in tmp_path.iterdir() if p.is_dir()}
    monkeypatch.setattr(pipeline,"ROOT",tmp_path/"project")
    monkeypatch.setattr(pipeline,"TRAIN",tmp_path/"project"/train)
    pipeline.prepare_hpc_package(tmp_path)
    assert keep.read_bytes()==b"historical result" and readme.read_bytes()==before_readme


def test_s3a_training_summary_uses_only_current_results_and_feasible_cmax(monkeypatch,tmp_path,k2_training_modules):
    pipeline,_,_=k2_training_modules
    monkeypatch.setattr(pipeline,"ROOT",tmp_path)
    monkeypatch.setattr(pipeline,"RESULTS",tmp_path/"results")
    monkeypatch.setattr(pipeline,"SUMMARY",tmp_path/"results/summary.md")
    monkeypatch.setattr(pipeline,"LABELS",tmp_path/"labels")
    monkeypatch.setattr(pipeline,"MODEL",tmp_path/"model.pt")
    monkeypatch.setattr(pipeline,"old_route_audit",lambda *args:pytest.fail("legacy cohort read"))
    items=[dict(name=name,geometry_seed=i,atoms=4) for i,name in enumerate(("f","d"))]
    rows={item["name"]:_s3a_complete_failure(pipeline,item) for item in items}
    rows["f"].update(status="FEASIBLE",final_feasible=1,native_cmax_s=20.,runtime_s=2.)
    pipeline.write_summary(items,rows)
    text=pipeline.SUMMARY.read_text(encoding="utf-8")
    assert "可行率 50.00%" in text and "均值 20.000s" in text
    assert "NATIVE_TCP_S3A_ONLY_V1" in text and "尚无" not in text.split("可行原生Cmax：")[1].split("；")[0]


@pytest.mark.parametrize("depth",(1,2,3,4))
def test_k2_depth_joint_training_preserves_split_and_only_changes_encoder(k2_training_modules,depth):
    import torch
    _,_,search=k2_training_modules
    graph=_k2_small_graph(search);names=[f"layout_{i:04d}" for i in range(3000)]
    examples=[(name,graph,torch.tensor([[0,2]]),torch.tensor([1.,0.,1.])) for name in names[:2]]
    model,learning=search.train_feasibility_ranker(examples,layout_ids=names,epochs=2,gat_layers=depth,progress=None)
    assert model.gat_layers==learning["gat_layers"]==depth and model.feasibility is not None
    assert len(learning["train_layouts"])==2400 and len(learning["held_train_layouts"])==600
    assert not set(learning["train_layouts"])&set(learning["held_train_layouts"])
    assert learning["seed"]==20261126 and learning["learning_rate"]==3.e-4
    assert learning["positive_weight"]==.5
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_k2_depth_actual_validation_and_existing_gat2_are_reused(k2_training_modules):
    pipeline,_,search=k2_training_modules
    items=pipeline.validation_inputs()
    assert len(items)==len({item["name"] for item in items})==500
    model,checkpoint=pipeline.load_depth_model(2)
    assert model.gat_layers==2 and checkpoint["teacher"]=="HGA-K2" and checkpoint["with_feasibility"]
    assert checkpoint["dataset"]=="scale1000_0p5m" and checkpoint["training"]["epochs"]==24
    assert sum(p.numel() for p in model.parameters())==28266
    assert pipeline.base.resource_info(56)["cpu_workers"]<=56
    with pytest.raises(ValueError):pipeline.base.resource_info(57)


def test_k2_depth_generic_loader_accepts_current_default_checkpoint(k2_training_modules):
    pipeline,training,_=k2_training_modules
    model,record=training.load_model(path=pipeline.MODEL)
    assert model.gat_layers==2 and model.feasibility is not None and record["teacher"]=="HGA-K2"


def test_k2_depth_train_only_134_persisted_labels_once_and_resume(monkeypatch,tmp_path,k2_training_modules):
    from dataclasses import asdict
    import torch
    pipeline,training,search=k2_training_modules
    monkeypatch.setattr(pipeline,"MODEL",tmp_path/"models/k2.pt")
    monkeypatch.setattr(pipeline,"VALIDATION_RESULTS",tmp_path/"results")
    monkeypatch.setattr(training,"ROOT",tmp_path)
    monkeypatch.setattr(pipeline.base,"resource_info",lambda threads:dict(cpu_workers=1))
    names=[f"layout_{i:04d}" for i in range(3000)];items=[dict(name=name) for name in names]
    graph=_k2_small_graph(search)
    examples=[(name,graph,torch.tensor([[0,2]]),torch.tensor([1.,0.,1.])) for name in names[:2]]
    model,learning=search.train_feasibility_ranker(examples,layout_ids=names,epochs=24,progress=None)
    checkpoint=dict(teacher="HGA-K2",dataset="scale1000_0p5m",teacher_parameters=asdict(pipeline.SETTINGS),
        training=dict(seed=20261126,epochs=24,training_s=.25,total_offline_s=.25),
        models={"full_gnn":model.state_dict()},learning={"full_gnn":learning},gat_layers=2,with_feasibility=True,
        normalization=asdict(graph.normalization),settings=asdict(search.BRConfig()),node_features=search.NODE_FEATURES,
        robot_features=search.ROBOT_FEATURES,edge_features=search.EDGE_FEATURES,edge_relations=search.EDGE_RELATIONS,
        action_features=search.ACTION_FEATURES)
    training._save_training_checkpoint(pipeline.MODEL,checkpoint,model.state_dict(),examples[0][:3])
    before=pipeline.MODEL.read_bytes();reads=[];depths=[]
    monkeypatch.setattr(pipeline,"label_data",lambda items:(reads.append(len(items)) or examples,[],asdict(graph.normalization)))
    def forbidden(*args,**kwargs):pytest.fail("completed teacher or labels regenerated")
    monkeypatch.setattr(pipeline,"teachers_stage",forbidden);monkeypatch.setattr(pipeline,"labels_stage",forbidden)
    original=search.train_feasibility_ranker
    def train(*args,**kwargs):depths.append(kwargs["gat_layers"]);return original(*args,**kwargs)
    monkeypatch.setattr(search,"train_feasibility_ranker",train)
    pipeline.train_depths_stage(items,56);pipeline.train_depths_stage(items,56)
    assert depths==[1,3,4] and reads==[3000] and pipeline.MODEL.read_bytes()==before
    assert {int(row["gat_layers"]) for row in pipeline.experiment_rows("training_depths")}=={1,2,3,4}
    for depth in (1,3,4):
        restored,record=pipeline.load_depth_model(depth,checkpoint)
        assert restored.gat_layers==depth and record["training"]["epochs"]==24


def test_k2_depth_validation_metadata_failures_and_iteration_budget(k2_training_modules):
    pipeline,_,_=k2_training_modules;item,_,_=_k2_tiny_teacher(pipeline)
    row=pipeline.validation_row(item,0,{})
    row.update(status="FEASIBLE",iterations=200000,termination_reason="ITERATION_LIMIT",runtime_s=1.,native_cmax_s=10.)
    assert pipeline.complete_validation_row(row,item,0)
    assert not pipeline.complete_validation_row({**row,"iterations":199999},item,0)
    assert not pipeline.complete_validation_row({**row,"geometry_seed":999},item,0)
    for status in ("DEADLOCK","INFEASIBLE","NUMERIC_FAILURE"):
        assert pipeline.complete_validation_row({**row,"status":status,"native_cmax_s":""},item,0)
        assert not pipeline.complete_validation_row({**row,"status":status},item,0)
    error={**row,"status":"ERROR","termination_reason":"ERROR","iterations":0,"native_cmax_s":"","error":"exception"}
    assert pipeline.complete_validation_row(error,item,0)
    assert not pipeline.complete_validation_row({**error,"termination_reason":"INCOMPLETE"},item,0)


def test_k2_depth_validation_parallel_interrupt_error_retention_and_resume(monkeypatch,tmp_path,k2_training_modules):
    from concurrent.futures import Future
    pipeline,_,_=k2_training_modules
    monkeypatch.setattr(pipeline,"VALIDATION_RESULTS",tmp_path)
    monkeypatch.setattr(pipeline,"validation_summary",lambda items:None)
    monkeypatch.setattr(pipeline.base,"resource_info",lambda workers:dict(cpu_workers=2,memory_budget_mb=4096.))
    items=[dict(name=name,geometry_seed=index,atoms=4) for index,name in enumerate(("a","b"))]
    submissions=[];interrupted=[False]
    class InterruptOnce(Future):
        def result(self,*args,**kwargs):
            if not interrupted[0]:interrupted[0]=True;raise KeyboardInterrupt
            return super().result(*args,**kwargs)
    class Pool:
        def __init__(self,**kwargs):assert kwargs["max_workers"]==2
        def submit(self,fn,job):
            item,depth,environment=job;submissions.append((depth,item["name"]))
            row=pipeline.validation_row(item,depth,environment)
            row.update(status="DEADLOCK",iterations=2,termination_reason="TIME_LIMIT",runtime_s=1.,worker_peak_rss_mb=500.)
            future=InterruptOnce()
            if depth==4 and item["name"]=="b":future.set_exception(RuntimeError("worker error"))
            else:future.set_result(row)
            return future
        def shutdown(self,**kwargs):pass
    monkeypatch.setattr(pipeline,"ProcessPoolExecutor",Pool)
    assert not pipeline.validation_phase(items,"gnn",56)
    assert len(pipeline.completed_validation(items,"gnn"))==2
    with (tmp_path/"gnn_depths.csv").open("ab") as f:f.write(b'partial,unfinished')
    assert pipeline.validation_phase(items,"gnn",56)
    assert pipeline.validation_phase(items,"gnn",56)
    completed=pipeline.completed_validation(items,"gnn")
    assert len(completed)==8 and len(submissions)==len(set(submissions))==8
    assert completed[4,"b"]["status"]=="ERROR" and completed[4,"b"]["native_cmax_s"]==""


def test_k2_depth_hga_history_requires_saved_science_and_cap(monkeypatch,tmp_path,k2_training_modules):
    from dataclasses import asdict
    pipeline,_,_=k2_training_modules
    monkeypatch.setattr(pipeline,"RESULTS",tmp_path/"teachers")
    monkeypatch.setattr(pipeline,"VALIDATION_RESULTS",tmp_path/"validation")
    items=[dict(name=name,geometry_seed=index,atoms=4) for index,name in enumerate(("matching","legacy","missing_science"))]
    rows=[]
    for item in items:
        row=pipeline.validation_row(item,0,{})
        row.update(init_mode="original",status="FEASIBLE",iterations=200000,termination_reason="ITERATION_LIMIT",native_cmax_s=10.)
        if item["name"]=="legacy":row["parameters"]=pipeline.base.json_text({**asdict(pipeline.SETTINGS),"vnd_tcp_candidate_cap":None})
        if item["name"]=="missing_science":row["scientific_parameters"]=""
        rows.append(row)
    for row in rows:pipeline.experiment.append_row("old",row,directory=tmp_path,fieldnames=(*pipeline.VALIDATION_FIELDS,"init_mode"))
    completed={};pipeline.reuse_hga_validation_history(items,completed)
    assert set(completed)=={(0,"matching")}


def test_k2_depth_cmax_pairing_excludes_failed_and_unmatched_layouts(k2_training_modules):
    pipeline,_,_=k2_training_modules
    rows=[dict(layout_id="a",status="FEASIBLE",native_cmax_s=90.,runtime_s=2.),
        dict(layout_id="b",status="FEASIBLE",native_cmax_s=100.,runtime_s=3.),
        dict(layout_id="c",status="DEADLOCK",native_cmax_s="",runtime_s=1.),
        dict(layout_id="d",status="ERROR",native_cmax_s="",runtime_s=1.)]
    base={"a":dict(status="FEASIBLE",native_cmax_s=100.),"b":dict(status="DEADLOCK",native_cmax_s="")}
    result=pipeline.validation_metrics(rows,base)
    assert result["completed"]==4 and result["feasible"]==2 and result["deadlock"]==result["errors"]==1
    assert result["common"]==result["wins"]==1 and result["ties"]==result["losses"]==0
    assert result["gap_pct"]==pytest.approx(-10.) and result["cmax_mean"]==95.


def test_k2_depth_gnn_case_uses_existing_runner_and_cached_final_schedule(monkeypatch,k2_training_modules):
    pipeline,training,search=k2_training_modules
    item,_,_=_k2_tiny_teacher(pipeline)
    model=search.make_ranker(with_feasibility=True)
    checkpoint=dict(learning={"full_gnn":dict(selected_epoch=24)})
    monkeypatch.setattr(pipeline,"_VALIDATION_MODELS",{2:(model,checkpoint)},raising=False)
    calls=[]
    def execute(split,name,taskset,seed,**options):
        calls.append((split,name,taskset,seed,options))
        return dict(status="FEASIBLE",iterations=3,termination_reason="MAX_ROUNDS",runtime_s=2.,native_cmax_s=10.,
            coordination_calls=7,diagnostic=pipeline.base.json_text(dict(selected_epoch=24,final_scheduler_extra_calls=0)))
    monkeypatch.setattr(training,"run_one",execute)
    row=pipeline.validation_job((item,2,{}))
    assert pipeline.complete_validation_row(row,item,2) and row["native_evaluations"]==7
    assert len(calls)==1 and calls[0][:4]==("validation","tiny",item["taskset"],20261129)
    assert "time_limit" not in calls[0][4] and "diagnose" not in calls[0][4]


def test_k2_depth_real_windows_workers_load_hpc_model_and_run_tiny_native_case(monkeypatch,k2_training_modules):
    import importlib
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    pipeline,_,_=k2_training_modules
    project=pipeline.ROOT.parent/"DRL_HPC_TRAIN_PACKAGE/project"
    monkeypatch.syspath_prepend(str(project/"scripts"))
    runner=importlib.import_module("run_hga_k2_0p5m_train")
    assert Path(runner.__file__).resolve()==(project/"scripts/run_hga_k2_0p5m_train.py").resolve()
    item,_,_=_k2_tiny_teacher(runner)
    jobs=[({**item,"name":f"toy_validation_{i}"},2,{}) for i in range(2)]
    with ProcessPoolExecutor(max_workers=2,initializer=runner.validation_worker_init,
            initargs=("gnn",{2:str(runner.MODEL)})) as pool:
        futures=[pool.submit(runner.validation_job,job) for job in jobs]
        rows=[future.result(timeout=180) for future in futures]
    assert all(row["status"]=="FEASIBLE" and row["native_evaluations"]>0 for row in rows),[(r["status"],r["error"]) for r in rows]
    assert all(runner.complete_validation_row(row,job[0],2) for row,job in zip(rows,jobs))
    assert all(row["seed"]==20261129 for row in rows)


def test_k2_depth_worker_startup_failure_is_not_a_completed_layout(monkeypatch,tmp_path,k2_training_modules):
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool
    pipeline,_,_=k2_training_modules
    monkeypatch.setattr(pipeline,"VALIDATION_RESULTS",tmp_path)
    monkeypatch.setattr(pipeline,"validation_summary",lambda items:None)
    monkeypatch.setattr(pipeline.base,"resource_info",lambda workers:dict(cpu_workers=1,memory_budget_mb=2048.))
    class Pool:
        def __init__(self,**kwargs):pass
        def submit(self,*args):
            future=Future();future.set_exception(BrokenProcessPool("initializer failed"));return future
        def shutdown(self,**kwargs):pass
    monkeypatch.setattr(pipeline,"ProcessPoolExecutor",Pool)
    item=dict(name="not_executed",geometry_seed=1,atoms=4)
    with pytest.raises(BrokenProcessPool):pipeline.validation_phase([item],"gnn",56)
    assert pipeline.completed_validation([item],"gnn")=={}


def test_k2_training_actual_3000_train_and_old_250_join(k2_training_modules):
    pipeline,_,_=k2_training_modules
    items=pipeline.load_inputs()
    assert len(items)==len({item["name"] for item in items})==3000
    audit=pipeline.old_route_audit(items)
    assert audit["selected"]==audit["matched"]==len(audit["missing_route_ids"])==250
    assert audit["missing_route_recomputation_authorized"] is True
    assert pipeline.TRAIN.stat().st_size<100000000


@pytest.mark.parametrize('iterations,termination,status',(
    (200000,'ITERATION_LIMIT','FEASIBLE'),(123456,'TIME_LIMIT','TIME_LIMIT')))
def test_s3a_pilot_keeps_full_budget_and_classifies_timeout_separately(
        monkeypatch,k2_training_modules,iterations,termination,status):
    from types import SimpleNamespace
    pipeline,_,_=k2_training_modules
    item,_,_=_k2_tiny_teacher(pipeline)
    calls=[]
    result=SimpleNamespace(schedule=SimpleNamespace(feasible=True,cmax=123.),
        iterations=iterations,termination_reason=termination,certifier_calls=0,
        actual_runtime=3500. if termination=='TIME_LIMIT' else 100.,
        initialization_time=10.,search_time=3490. if termination=='TIME_LIMIT' else 90.,reference_calls=456,
        accounting=dict(tcp_gi_candidate_evaluations=0,vnd_native_candidate_evaluations=2,vnd_unique_calls=2),
        tcp_diagnostics=dict(terminal_failure=None,initialization_feasible=False,initialization={},search={}))
    def execute(parents,config,settings,**kwargs):
        assert settings.max_iterations==200000 and settings.vnd_tcp_candidate_cap==2
        assert (settings.mu,settings.lambda_size,settings.alpha)==(20,10,20)
        assert kwargs['time_limit']==3500. and kwargs['seed']==20261129
        assert kwargs['init_mode']=='original' and kwargs['fixed_taskset'] is item['taskset']
        assert kwargs['certify'] is False and kwargs['checkpoints']==()
        calls.append(1)
        return result
    monkeypatch.setattr(pipeline.base,'run_adapted_hga',execute)
    monkeypatch.setattr(pipeline.base,'peak_working_set_mb',lambda:500.)
    row=pipeline.s3a_job(item,dict.fromkeys(pipeline.S3A_FIELDS,''))
    assert row['status']==status and row['iterations']==iterations and len(calls)==1
    assert row['native_cmax_s']==(123. if status=='FEASIBLE' else '')
    assert row['termination_reason']==termination and row['error']==''


@pytest.mark.parametrize('complete',(True,False))
def test_s3a_pilot_after_old_data_cleanup_reuses_only_complete_matching_results(
        monkeypatch,k2_training_modules,complete):
    pipeline,_,_=k2_training_modules
    class SavedPath:
        def __init__(self,present):self.present=present
        def __truediv__(self,name):return self
        def exists(self):return self.present
        def __str__(self):return 'saved-pilot'
    rows=[dict(layout_id=name,status='FEASIBLE',runtime_s='10',iterations='200000',
        termination_reason='ITERATION_LIMIT',s0_status='DEADLOCK' if i<3 else 'FEASIBLE',
        evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id,seed=str(pipeline.SEED),error='',
        parameters=pipeline.base.json_text(pipeline.asdict(pipeline.SETTINGS)),
        scientific_parameters=pipeline.base.json_text(pipeline.CONFIG.scientific_mapping()))
        for i,(name,_) in enumerate(pipeline.S3A_CASES)]
    if not complete:rows[0].update(status='TIME_LIMIT',iterations='123456',termination_reason='TIME_LIMIT')
    def forbidden(*args,**kwargs):raise AssertionError('completed pilot must not reload or rerun old experiments')
    monkeypatch.setattr(pipeline,'LEGACY_VALIDATION_RESULTS',SavedPath(False))
    monkeypatch.setattr(pipeline,'S3A_PILOT',SavedPath(True))
    monkeypatch.setattr(pipeline,'read_csv',lambda path:rows)
    monkeypatch.setattr(pipeline,'s3a_history',forbidden)
    monkeypatch.setattr(pipeline,'load_inputs',forbidden)
    monkeypatch.setattr(pipeline.base,'run_adapted_hga',forbidden)
    if complete:assert pipeline.s3a_pilot(3)==0
    else:
        with pytest.raises(ValueError,match='complete matching saved pilot'):
            pipeline.s3a_pilot(3)


def test_k2_training_teacher_serializes_original_k2_without_extra_schedule(monkeypatch,k2_training_modules):
    from types import SimpleNamespace
    pipeline,_,_=k2_training_modules
    item,solution,directions=_k2_tiny_teacher(pipeline);calls=[]
    result=SimpleNamespace(solution=solution,directions=directions,schedule=SimpleNamespace(feasible=True,cmax=123.),
        iterations=200000,termination_reason="ITERATION_LIMIT",certifier_calls=0,
        actual_runtime=10.,initialization_time=2.,search_time=8.,reference_calls=200060,
        accounting=dict(tcp_gi_candidate_evaluations=0,vnd_native_candidate_evaluations=2,vnd_unique_calls=2),
        tcp_diagnostics=dict(terminal_failure=None,initialization_feasible=False,
            initialization=dict(native_evaluations=60,initial_tcp_conflict=30,dispatch_deadlock=30,feasible=0,numeric_failure=0),
            search=dict(native_evaluations=200000,initial_tcp_conflict=100000,dispatch_deadlock=99999,feasible=1,numeric_failure=0)))
    def execute(parents,config,settings,**kwargs):
        assert settings is pipeline.SETTINGS and settings.vnd_tcp_candidate_cap==2
        assert settings.max_iterations==200000 and (settings.mu,settings.lambda_size,settings.alpha)==(20,10,20)
        calls.append(kwargs);return result
    monkeypatch.setattr(pipeline.base,"run_adapted_hga",execute)
    monkeypatch.setattr(pipeline.base,"peak_working_set_mb",lambda:500.)
    row=pipeline.teacher_job(item,{})
    assert pipeline.valid_teacher(row,item) and row["route_available"]==1
    assert len(calls)==1 and calls[0]["init_mode"]=="original" and not calls[0]["initialization_only"]
    assert calls[0]["certify"] is False and calls[0]["checkpoints"]==()
    restored,bits=pipeline.experiment.restore_solution(item["taskset"],row)
    assert bits==directions and restored.routes==solution.routes


def test_k2_training_complete_teacher_resume_does_not_run_again(monkeypatch,k2_training_modules):
    pipeline,_,_=k2_training_modules
    item,_,_=_k2_tiny_teacher(pipeline)
    monkeypatch.setattr(pipeline,"read_teachers",lambda items:{item["name"]:{"worker_peak_rss_mb":"500"}})
    monkeypatch.setattr(pipeline,"write_summary",lambda *args,**kwargs:None)
    monkeypatch.setattr(pipeline.base,"resource_info",lambda workers:dict(cpu_workers=1,memory_budget_mb=2048.))
    class Pool:
        def __init__(self,**kwargs):pass
        def submit(self,*args,**kwargs):pytest.fail("completed teacher was recomputed")
        def shutdown(self,**kwargs):pass
    monkeypatch.setattr(pipeline,"ProcessPoolExecutor",Pool)
    assert pipeline.teachers_stage([item],1)


def test_k2_training_feasible_only_pairs_keep_legacy_behavior(k2_training_modules):
    import math,random
    _,_,search=k2_training_modules
    values=[10.,math.inf,12.,math.nan,math.inf]
    pairs=search.ranking_pairs(values,random.Random(1),feasible_only=True)
    assert pairs.tolist()==[[0,2]]
    assert len(search.ranking_pairs(values,random.Random(1)))>len(pairs)


def test_k2_training_dimensions_and_legacy_checkpoint_load(k2_training_modules):
    from pathlib import Path
    pipeline,training,search=k2_training_modules
    assert (len(search.NODE_FEATURES),len(search.ROBOT_FEATURES),len(search.EDGE_FEATURES),
            len(search.ACTION_FEATURES),len(search.EDGE_RELATIONS))==(12,12,4,16,7)
    old=search.make_ranker();new=search.make_ranker(with_feasibility=True)
    assert set(new.state_dict())-set(old.state_dict())=={"feasibility.weight","feasibility.bias"}
    assert sum(p.numel() for p in new.parameters())-sum(p.numel() for p in old.parameters())==273
    from dataclasses import asdict
    checkpoint=dict(gat_layers=2,training=dict(epochs=1),learning={"full_gnn":dict(selected_epoch=1)},
        models={"full_gnn":old.state_dict()},normalization=asdict(search.FeatureConfig()),
        settings=asdict(search.BRConfig()),node_features=search.NODE_FEATURES,robot_features=search.ROBOT_FEATURES,
        edge_features=search.EDGE_FEATURES,edge_relations=search.EDGE_RELATIONS,action_features=search.ACTION_FEATURES)
    restored,_=training.load_model("scale1000",checkpoint=checkpoint)
    assert restored.feasibility is None and restored.gat_layers==2


def test_k2_training_numeric_mask_and_no_deadlock_quality_ranking(k2_training_modules):
    import torch
    _,_,search=k2_training_modules
    graph=_k2_small_graph(search);model=search.make_ranker(with_feasibility=True)
    labels=torch.tensor([1.,0.,-1.]);pairs=torch.empty((0,2),dtype=torch.long)
    loss,feasibility,rank,scores,logits=search.joint_supervision_loss(model,graph,pairs,labels,2.)
    expected=torch.nn.functional.binary_cross_entropy_with_logits(logits[:2],labels[:2],pos_weight=torch.tensor(2.))
    assert torch.allclose(feasibility,expected) and rank.item()==0
    logits.retain_grad();loss.backward()
    assert logits.grad[2]==0
    with pytest.raises(ValueError,match="two FEASIBLE"):
        search.joint_supervision_loss(model,graph,torch.tensor([[0,1]]),labels)


def test_k2_training_joint_training_split_checkpoint_and_reload(monkeypatch,tmp_path,k2_training_modules):
    from dataclasses import asdict
    import torch
    pipeline,training,search=k2_training_modules
    graph=_k2_small_graph(search)
    names=[f"layout_{i:04d}" for i in range(3000)]
    examples=[(name,graph,torch.tensor([[0,2]]),torch.tensor([1.,0.,1.])) for name in names[:10]]
    model,record=search.train_feasibility_ranker(examples,layout_ids=names,epochs=2,progress=None)
    assert len(record["train_layouts"])==2400 and len(record["held_train_layouts"])==600
    assert not set(record["train_layouts"]) & set(record["held_train_layouts"])
    assert record["epochs"]==2 and len(record["history"])==2 and record["parameters"]>0
    checkpoint=dict(training=dict(epochs=2),learning={"full_gnn":record},
        models={"full_gnn":model.state_dict()},gat_layers=2,with_feasibility=True,
        normalization=asdict(graph.normalization),settings=asdict(search.BRConfig()),
        node_features=search.NODE_FEATURES,robot_features=search.ROBOT_FEATURES,
        edge_features=search.EDGE_FEATURES,edge_relations=search.EDGE_RELATIONS,
        action_features=search.ACTION_FEATURES)
    monkeypatch.setattr(training,"ROOT",tmp_path)
    path=tmp_path/"joint.pt"
    training._save_training_checkpoint(path,checkpoint,model.state_dict(),examples[0][:3])
    restored,_=training.load_model("scale1000",path=path)
    with torch.no_grad():scores,logits=restored.predictions(graph)
    assert torch.isfinite(scores).all() and torch.isfinite(logits).all()
    assert path.stat().st_size<100000000


def test_k2_training_pt_data_roundtrip_and_resume_metadata(tmp_path,k2_training_modules):
    from dataclasses import asdict
    import torch
    pipeline,training,search=k2_training_modules
    graph=_k2_small_graph(search);item,_,_=_k2_tiny_teacher(pipeline)
    examples=[("tiny",graph,torch.tensor([[0,2]]),torch.tensor([1.,0.,1.]),
               dict(status=["FEASIBLE","DEADLOCK","FEASIBLE"],native_cmax_s=[10.,None,12.]))]
    record=dict(layout_id="tiny",geometry_seed=1,atomic_task_count=4,
                examples=training.pack_k2_examples(examples),stats={})
    stored=pipeline.stored_record(record)
    data=dict(teacher="HGA-K2",layout_ids=["tiny"],records=[stored],normalization=asdict(graph.normalization),
        teacher_parameters=asdict(pipeline.SETTINGS),candidate_settings=asdict(search.BRConfig()),
        training_seed=pipeline.TRAINING_SEED,**pipeline.dispatch_metadata())
    path=tmp_path/"labels_001.pt";torch.save(data,path)
    loaded=pipeline.read_label_batch(path,[item],asdict(graph.normalization))
    assert loaded["records"][0]["examples"][0]["outcomes"]["native_cmax_s"][1] is None
    assert loaded["records"][0]["examples"][0]["graph"]["nodes"].shape[1]==12
    assert pipeline.read_label_batch(path,[item],asdict(graph.normalization)) is not None


def test_k2_training_csv_shards_and_torn_tail(monkeypatch,tmp_path,k2_training_modules):
    pipeline,_,_=k2_training_modules
    monkeypatch.setattr(pipeline.experiment,"LIMIT",500)
    for i in range(3):
        pipeline.experiment.append_row("teachers",dict(name=str(i),payload="a"*190),
            directory=tmp_path,fieldnames=("name","payload"),allow_shards=True)
    paths=pipeline.experiment.result_paths("teachers",tmp_path)
    assert len(paths)==2 and all(path.stat().st_size<500 for path in paths)
    with paths[-1].open("ab") as f:f.write(b"broken")
    pipeline.experiment.append_row("teachers",dict(name="3",payload="a"),
        directory=tmp_path,fieldnames=("name","payload"),allow_shards=True)
    rows=[row for path in paths for row in pipeline.read_csv(path)]
    assert [row["name"] for row in rows]==["0","1","2","3"]


def test_k2_training_actual_native_labels_reuse_workspace_cache(monkeypatch,k2_training_modules):
    import json
    from dataclasses import asdict
    pipeline,training,search=k2_training_modules
    item,solution,directions=_k2_tiny_teacher(pipeline)
    payload=pipeline.experiment.solution_record(solution,directions,pipeline.CONFIG)
    workspace=search.FixedWorkspace(item["taskset"],pipeline.CONFIG)
    teacher_state=workspace.restore(payload)
    assert teacher_state.feasible
    row=dict(teacher="HGA-K2",init_mode="original",seed=20261129,
        parameters=json.dumps(asdict(pipeline.SETTINGS)),solution=json.dumps(payload),
        final_feasible=1,native_cmax_s=teacher_state.value,evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id)
    monkeypatch.setattr(training,"FixedWorkspace",lambda *args,**kwargs:workspace)
    monkeypatch.setattr(workspace,"initialize",lambda *args,**kwargs:pytest.fail("greedy was used as a teacher source"))
    examples,stats=training.build_k2_supervision("tiny",item["taskset"],row,states_per_teacher=2)
    assert examples and stats["states"]<=2
    assert workspace.evaluations==len(workspace._evaluated)
    assert stats["native_evaluations"]==workspace.evaluations
    for _,graph,pairs,labels,truth in examples:
        assert graph.nodes.shape[1]==12 and graph.edge_attr.shape[1]==4 and graph.action_features.shape[1]==16
        assert (labels[pairs]==1).all()
        assert all(value is None for status,value in zip(truth["status"],truth["native_cmax_s"]) if status!="FEASIBLE")
        for index,(src,dst) in enumerate(graph.edges.T.tolist()):
            if int(graph.relations[index])==1 and src<len(item["taskset"].tasks):
                assert graph.edge_attr[index,0]==float(workspace.numeric.eligible[workspace.atom_nodes[src],dst-len(item["taskset"].tasks)])



from mrta_baselines.common import (
    BaselineBestEvent,
    BaselineStatus,
    CommonBaselineEvaluator,
    solution_telemetry,
)
from mrta_reference.model import ParentWeld, Route, ScientificConfig, SplitKind, SplitPattern
from mrta_reference.scope import FORMAL_SCOPE_V1_1
from mrta_reference.solution import canonicalize



def test_k2_training_failed_teacher_missing_route_is_explicit_and_not_a_greedy_source(monkeypatch,k2_training_modules):
    from types import SimpleNamespace
    from dataclasses import asdict
    import json
    pipeline,training,_=k2_training_modules
    item,_,_=_k2_tiny_teacher(pipeline)
    result=SimpleNamespace(solution=None,directions=None,schedule=None,
        iterations=200000,termination_reason="ITERATION_LIMIT",certifier_calls=0,
        actual_runtime=10.,initialization_time=2.,search_time=8.,reference_calls=200060,
        accounting=dict(tcp_gi_candidate_evaluations=0,vnd_native_candidate_evaluations=2,vnd_unique_calls=2),
        tcp_diagnostics=dict(terminal_failure=dict(reason="dispatch_deadlock"),initialization_feasible=False,
            initialization=dict(native_evaluations=60),search=dict(native_evaluations=200000)))
    monkeypatch.setattr(pipeline.base,"run_adapted_hga",lambda *args,**kwargs:result)
    monkeypatch.setattr(pipeline.base,"peak_working_set_mb",lambda:500.)
    row=pipeline.teacher_job(item,{})
    assert pipeline.valid_teacher(row,item)
    assert row["status"]=="DEADLOCK" and row["native_cmax_s"]=="" and row["route_available"]==0
    monkeypatch.setattr(training,"FixedWorkspace",lambda *args,**kwargs:pytest.fail("missing route invented a teacher"))
    examples,stats=training.build_k2_supervision("tiny",item["taskset"],row)
    assert not examples and stats["route_missing"] is True


def test_k2_training_structural_invalid_is_masked_before_tcp_negative_label(monkeypatch,k2_training_modules):
    from types import SimpleNamespace
    from dataclasses import asdict
    import json,numpy as np
    from mrta_reference.model import ScheduleStatus
    pipeline,training,search=k2_training_modules
    item,_,_=_k2_tiny_teacher(pipeline)
    current=SimpleNamespace(routes=[np.array([0])]+[np.empty(0,dtype=np.int64) for _ in range(3)],
        bits=[np.array([0])]+[np.empty(0,dtype=np.int64) for _ in range(3)],
        feasible=True,value=10.,status=ScheduleStatus.FEASIBLE,native_code=0)
    calls=[]
    class Workspace:
        evaluations=0
        def restore(self,payload):self.evaluations=1;return current
        def validate(self,routes,bits):
            if routes==["bad"]:raise ValueError("ineligible")
        def evaluate(self,routes,bits):
            calls.append(routes);self.evaluations+=1
            return SimpleNamespace(feasible=False,value=float("inf"),status=ScheduleStatus.INFEASIBLE,native_code=1)
    workspace=Workspace()
    bad=SimpleNamespace(routes=["bad"],bits=[])
    good=SimpleNamespace(routes=["good"],bits=[])
    graph=_k2_small_graph(search)
    graph.action_features=graph.action_features[:1];graph.action_nodes=graph.action_nodes[:1]
    graph.action_members=graph.action_members[:,:4]
    monkeypatch.setattr(training,"FixedWorkspace",lambda *args,**kwargs:workspace)
    monkeypatch.setattr(training,"candidate_actions",lambda *args:[bad,good])
    monkeypatch.setattr(training,"local_graph",lambda *args:graph)
    teacher=dict(teacher="HGA-K2",init_mode="original",seed=20261129,
        parameters=json.dumps(asdict(pipeline.SETTINGS)),solution="{}",final_feasible=1,native_cmax_s=10.,
        evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id)
    examples,stats=training.build_k2_supervision("tiny",item["taskset"],teacher,states_per_teacher=1)
    assert calls==[["good"]] and stats["structural_actions_masked"]==1
    assert stats["INFEASIBLE"]==1 and examples[0][3].tolist()==[0.]
    assert examples[0][4]["native_cmax_s"]==[None]



def test_k2_training_controller_checkpoint_is_consumable_by_existing_run_one(monkeypatch,tmp_path,k2_training_modules):
    from dataclasses import asdict
    import torch
    pipeline,training,search=k2_training_modules
    graph=_k2_small_graph(search);names=[f"layout_{i:04d}" for i in range(3000)]
    examples=[(name,graph,torch.tensor([[0,2]]),torch.tensor([1.,0.,1.])) for name in names[:10]]
    records=[dict(layout_id=name,examples=[1],stats=dict(states=1,pairs=1,FEASIBLE=2,DEADLOCK=1)) for name in names[:10]]
    items=[dict(name=name) for name in names]
    monkeypatch.setattr(pipeline,"label_data",lambda cohort:(examples,records,asdict(graph.normalization)))
    monkeypatch.setattr(pipeline,"MODEL",tmp_path/"joint.pt")
    monkeypatch.setattr(pipeline,"RESULTS",tmp_path)
    monkeypatch.setattr(training,"ROOT",tmp_path)
    checkpoint=pipeline.train_stage(items,1)
    assert checkpoint["training"]["total_offline_s"]==checkpoint["training"]["training_s"]
    assert checkpoint["training"]["epochs"]==24
    model,_=training.load_model("scale1000",path=pipeline.MODEL)
    item,solution,bits=_k2_tiny_teacher(pipeline)
    workspace=search.FixedWorkspace(item["taskset"],pipeline.CONFIG)
    state=workspace.restore(pipeline.experiment.solution_record(solution,bits,pipeline.CONFIG))
    calls=workspace.evaluations
    monkeypatch.setattr(training,"run_gnn_vns_br",lambda *args,**kwargs:(workspace,state,dict(rounds=0,termination_reason="TEST")))
    row=training.run_one("train","tiny",item["taskset"],20261129,model=model,
                         checkpoint=checkpoint,dataset="scale1000",source="test")
    assert row["status"]=="FEASIBLE" and workspace.evaluations==calls
    monkeypatch.setattr(pipeline,"label_data",lambda *args:pytest.fail("completed model was retrained"))
    assert pipeline.train_stage(items,1)["teacher"]=="HGA-K2"


def _constraint_runner(monkeypatch):
    import importlib
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('run_hga_tcp_candidate_cap_2_validation_100')


def test_neighbor_validation_selection_is_stratified_deterministic_and_rebuilds_current_tasks(monkeypatch,tmp_path):
    import json
    from types import SimpleNamespace
    m=_constraint_runner(monkeypatch);sources={}
    for spacing,n in ((.3,3000),(.5,500)):
        path=tmp_path/f'{spacing}.jsonl'
        rows=[dict(layout_id=f'layout_{i:04d}',geometry_seed=i,spacing_m=spacing,
            parents=[dict(parent_id=str(i),start=[0.,0.],end=[1.,0.])]) for i in range(n)]
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8');sources[spacing]=path
    monkeypatch.setattr(m,'SOURCES',sources)
    rebuilt=[]
    def tasks(parents,config):
        assert config is m.CONFIG
        rebuilt.append(parents[0].parent_id)
        return SimpleNamespace(tasks=tuple(range(100+int(parents[0].parent_id)%100)))
    monkeypatch.setattr(m,'generate_taskset',tasks)
    checked=[];monkeypatch.setattr(m,'check_spacing',lambda raw,spacing:checked.append((spacing,raw['layout_id'])))
    first=m.select_existing_layouts()
    assert len(rebuilt)==3500 and len(first)==len(checked)==200
    assert all(sum(item['spacing']==gap and item['stratum']==layer for item in first)==10 for gap in sources for layer in range(1,11))
    for path in sources.values():path.write_text('\n'.join(reversed(path.read_text(encoding='utf-8').splitlines()))+'\n',encoding='utf-8')
    again=m.select_existing_layouts()
    key=lambda item:(item['spacing'],item['stratum'],item['raw']['layout_id'],item['atoms'])
    assert list(map(key,first))==list(map(key,again))






def _hga_spacing_runner():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/run_spacing_deadlock_experiment.py'
    spec=importlib.util.spec_from_file_location('hga_spacing_test_runner',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module




def _spacing_raw(index=1):
    return dict(layout_id=f'hga_iafgi_0p5_{index:04d}',geometry_seed=202611290000+index,
        parts=[{}],parents=[dict(parent_id='a',start=[1.,10.],end=[2.,10.])])
















def test_hga_spacing_job_preserves_full_budget_and_phase_statistics(monkeypatch):
    import json
    import math
    from dataclasses import asdict
    from types import SimpleNamespace
    m=_hga_spacing_runner();calls=[];outcomes=iter((True,False))
    settings=asdict(m.AdaptedHGAConfig(vnd_objective='ROUTE_CYCLE'))
    raw=dict(layout_id='sample',geometry_seed=7,parts=[{}],parents=[dict(parent_id='a',start=[1.,10.],end=[2.,10.])],
        total_weld_length_xy_m=1.,minimum_clearance_m=.5)
    old=dict(parameters=json.dumps(settings),diagnostic=json.dumps(dict(size_stratum=1)))
    def forbidden(*a,**k):
        raise AssertionError('WAG must not run')
    monkeypatch.setattr(m,'run_adapted_wag_vns',forbidden)
    def run(parents,config,actual,**kw):
        calls.append(kw);ok=next(outcomes)
        assert config is m.CONFIG and asdict(actual)==settings
        assert actual.max_iterations==200000 and actual.mu==20 and actual.vnd_objective=='ROUTE_CYCLE'
        assert kw['seed']==20261129 and kw['time_limit']==math.inf and kw['scope'] is m.SCOPE
        assert kw['init_mode']=='original' and kw['initialization_only'] is False and kw['certify'] is False
        assert kw['candidate_evaluator'] is m.priority_schedule and kw['checkpoints']==()
        assert len(kw['fixed_taskset'].tasks)==1
        return SimpleNamespace(iterations=200000,termination_reason='ITERATION_LIMIT',certifier_calls=0,
            schedule=SimpleNamespace(feasible=True) if ok else None,reference_calls=200040,actual_runtime=12.5,
            initialization_time=1.25,tcp_diagnostics=dict(initialization_feasible=False,
                terminal_failure=dict(reason='dispatch_deadlock'),
                initialization=dict(native_evaluations=40,initial_tcp_conflict=19,dispatch_deadlock=21,feasible=0,numeric_failure=0),
                search=dict(native_evaluations=200000,initial_tcp_conflict=100000,dispatch_deadlock=99950 if ok else 100000,
                    feasible=50 if ok else 0,numeric_failure=0)))
    monkeypatch.setattr(m,'run_adapted_hga',run)
    good=m.hga_spacing_job((old,raw));bad=m.hga_spacing_job((old,raw))
    assert len(calls)==2 and good['status']=='FEASIBLE' and good['final_deadlock']==0
    assert bad['status']=='NO_FEASIBLE_AFTER_FULL_BUDGET' and bad['final_deadlock']==1
    assert good['search_feasible_evaluations']==50 and bad['search_feasible_evaluations']==0
    assert good['initialization_native_evaluations']==40 and good['search_native_evaluations']==200000
    assert not any('cmax' in key.lower() for key in good)


def test_hga_spacing_input_uses_only_original_ten_and_checks_geometry_seed(monkeypatch):
    import json
    import pytest
    from dataclasses import asdict
    m=_hga_spacing_runner();history=[];original={};new={}
    settings=json.dumps(asdict(m.AdaptedHGAConfig(vnd_objective='ROUTE_CYCLE')))
    for i in range(10):
        name=f'layout_{i}'
        original[name]=dict(geometry_seed=i,spacing_m=.3)
        new[name]=dict(geometry_seed=i,spacing_m=.5,platform_size_xy_m=[20.,12.],minimum_clearance_m=.5)
        history.append(dict(layout_id=name,seed='20261129',parameters=settings,iterations='200000',termination_reason='ITERATION_LIMIT',
            diagnostic=json.dumps(dict(scientific_parameters=m.CONFIG.scientific_mapping(),evaluation_policy=m.SCOPE.reference_scheduler_policy_id))))
    def read(name):
        assert name=='global_init_validation/hga_10'
        return history
    monkeypatch.setattr(m,'read_csv',read)
    assert m.hga_spacing_inputs(original,new)==history
    new['layout_3']['geometry_seed']=300
    with pytest.raises(ValueError,match='geometry_seed'):
        m.hga_spacing_inputs(original,new)


def test_hga_spacing_incomplete_run_is_not_recorded_as_completed(monkeypatch):
    import json
    from dataclasses import asdict
    from types import SimpleNamespace
    m=_hga_spacing_runner()
    raw=dict(layout_id='sample',geometry_seed=7,parts=[],parents=[dict(parent_id='a',start=[1.,10.],end=[2.,10.])],
        total_weld_length_xy_m=1.,minimum_clearance_m=.5)
    old=dict(parameters=json.dumps(asdict(m.AdaptedHGAConfig(vnd_objective='ROUTE_CYCLE'))),diagnostic=json.dumps(dict(size_stratum=1)))
    monkeypatch.setattr(m,'run_adapted_hga',lambda *a,**kw:SimpleNamespace(iterations=0,termination_reason='INITIALIZATION_ONLY',certifier_calls=0))
    result=m.hga_spacing_job((old,raw))
    assert result['status']=='ERROR' and 'incomplete' in result['error']


def test_iafgi_native_initial_cache_reuses_full_results_and_distinguishes_science(monkeypatch):
    import math
    import numpy as np
    import mrta_baselines.wag_vns as w
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    from mrta_reference.tcp_scheduler import numeric_parameters
    c=TCP_SCIENTIFIC_CONFIG_V1
    e=CommonBaselineEvaluator((),c,TCP_SCOPE_V1,time_limit=math.inf,checkpoints=(),certify=False,candidate_evaluator=w.priority_schedule)
    original=w._priority_arrays;calls=[]
    def counted(*args,**kwargs):
        calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(w,'_priority_arrays',counted)
    points=np.array([[[1.,10.],[2.,10.]]]);travel=np.zeros((1,1,2,2))
    processing=np.array([c.process_time(1.)]);p=numeric_parameters(c)
    routes=[np.array([0],np.int64),*[np.empty(0,np.int64) for _ in range(3)]]
    bits=[np.array([0],np.int64),*[np.empty(0,np.int64) for _ in range(3)]]
    args=(routes,travel,processing,points,p,('a',),())
    first=e.native_initial_result(*args,directions=bits)
    again=e.native_initial_result(*args,directions=bits)
    assert first is again and len(calls)==e.accounting.reference_calls==1
    reverse=[np.array([1],np.int64),*bits[1:]]
    e.native_initial_result(*args,directions=reverse)
    changed=processing+1.
    e.native_initial_result(routes,travel,changed,points,p,('a',),(),directions=bits)
    moved=points+.1
    e.native_initial_result(routes,travel,processing,moved,p,('a',),(),directions=bits)
    assert len(calls)==e.accounting.reference_calls==4 and e.accounting.certifier_calls==0



def _itlfoa_workspace(parents, config=None):
    from mrta_baselines.itlfoa_inner import InnerWorkspace
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    return InnerWorkspace(generate_taskset(parents,config or TCP_SCIENTIFIC_CONFIG_V1),
                          config or TCP_SCIENTIFIC_CONFIG_V1)


def _itlfoa_routes(workspace, owners):
    return tuple(tuple(int(node) for node in workspace.atomic_nodes
                       if owners[workspace.ids[node].split('::')[0]]==r) for r in range(4))


def test_itlfoa_initialization_and_all_four_operators_preserve_fixed_atoms_and_eligibility():
    import random
    from dataclasses import replace
    from mrta_baselines.itlfoa_inner import InnerWorkspace,random_chromosome,neighbor
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    parents=(ParentWeld('a',(1.,10.),(2.,10.)),ParentWeld('b',(18.,10.),(19.,10.)),
             ParentWeld('c',(1.,2.),(2.,2.)),ParentWeld('d',(18.,2.),(19.,2.)),
             ParentWeld('e',(8.,6.),(9.,6.)),ParentWeld('f',(11.,6.),(12.,6.)))
    ts=generate_taskset(parents,TCP_SCIENTIFIC_CONFIG_V1)
    fixed={name:r for r,name in enumerate(('a','b','c','d'))}
    ts=replace(ts,tasks=tuple(replace(t,eligible_robots=(fixed[t.source_parent_id],))
                             if t.source_parent_id in fixed else t for t in ts.tasks))
    w=InnerWorkspace(ts);rng=random.Random(7)
    current=random_chromosome(w,rng);changed={op:0 for op in range(1,5)}
    for _ in range(100):
        w.validate(current)
        for op in range(1,5):
            old=current;current=neighbor(current,w.eligible,rng,op)
            changed[op]+=int(old!=current);w.validate(current)
            for r,route in enumerate(current):
                for node in route:
                    parent=w.ids[node].split('::')[0]
                    assert parent not in fixed or r==fixed[parent]
    assert all(changed.values())
    assert random_chromosome(w,random.Random(7))==random_chromosome(w,random.Random(7))


def test_itlfoa_operator_four_exchanges_only_mutually_executable_common_tasks():
    import numpy as np
    from mrta_baselines.itlfoa_inner import neighbor
    class ChosenPair:
        def sample(self,values,n):return [0,1]
        def choice(self,values):return values[0]
        def randrange(self,n):return 0
    eligible=np.array([[1,0,0,0],[0,1,0,0],[1,1,0,0],[1,1,0,0]],bool)
    original=((0,2),(1,3),(),())
    changed=neighbor(original,eligible,ChosenPair(),4)
    assert set(changed[0])=={0,3} and set(changed[1])=={1,2}
    assert original==((0,2),(1,3),(),())
    eligible[3,0]=False
    assert neighbor(original,eligible,ChosenPair(),4)==original


def test_itlfoa_serial_arbitrates_remaining_length_not_processing_and_preserves_blocked_task():
    from dataclasses import replace
    import numpy as np
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.tcp_scheduler import tcp_conflict
    c=replace(TCP_SCIENTIFIC_CONFIG_V1,weld_speed=1.)
    w=_itlfoa_workspace((ParentWeld('a',(0.,9.),(10.,9.)),
                         ParentWeld('b',(8.,9.),(9.,9.)),ParentWeld('c',(18.,9.),(19.,9.))),c)
    routes=_itlfoa_routes(w,{'a':0,'b':1,'c':1})
    assert c.process_time(10.) < 2*c.process_time(1.)  # opposite ordering to geometric length 10 > 2
    result=w.decode(routes)
    assert result.feasible and result.remaining_tasks==0
    setup0=next(op for op in result.operations[0] if op[8]==1)
    setup1=next(op for op in result.operations[1] if op[8]==1)
    post1=next(op for op in result.operations[1] if op[8]==3)
    assert setup1[5]==0. and setup0[5]>post1[6]
    assert sum(op[8]==3 for op in result.operations[0])==1  # nine owned atoms merged exactly as WAG
    assert sum(op[8]==3 for op in result.operations[1])==2
    waits=[op for op in result.operations[0] if op[8]==4]
    assert waits and all(np.array_equal(op[1:3],op[3:5]) for op in waits)
    assert np.array_equal(waits[0][1:3],w.points[routes[0][0],0])
    for r in range(4):
        for s in range(r+1,4):
            assert not any(tcp_conflict(a,b,r,s,c.same_rail_sd,c.opposing_rail_dd,c.numeric_epsilon)
                           for a in result.operations[r] for b in result.operations[s])


def test_itlfoa_serial_wait_veto_and_initial_conflict_return_partial_deadlock():
    w=_itlfoa_workspace((ParentWeld('a',(0.,9.),(6.,9.)),ParentWeld('b',(8.,9.),(0.,9.))))
    result=w.decode(_itlfoa_routes(w,{'a':0,'b':1}))
    assert not result.feasible and 'WAIT_VETO_REMOVED_LAST_CANDIDATE' in result.failure_reason
    assert result.status.value=='DEADLOCK'
    assert result.remaining_tasks==len(w.taskset.tasks) and result.partial_cmax==0.
    assert all(len(ops)==0 for ops in result.operations)
    w=_itlfoa_workspace((ParentWeld('a',(8.,9.),(9.,9.)),ParentWeld('b',(1.,9.),(2.,9.))))
    result=w.decode(_itlfoa_routes(w,{'a':0,'b':1}))
    assert not result.feasible and result.failure_reason.startswith('INITIAL_TCP_CONFLICT')
    assert result.remaining_tasks==2 and result.cmax is None


def test_itlfoa_wait_until_active_completion_must_be_continuously_safe():
    from dataclasses import replace
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    c=replace(TCP_SCIENTIFIC_CONFIG_V1,weld_speed=1.,t_pre=0.,t_post=0.)
    w=_itlfoa_workspace((ParentWeld('a',(0.,9.),(10.,9.)),ParentWeld('b',(18.,12.),(19.,12.)),
                         ParentWeld('c',(8.,7.),(3.,7.)),ParentWeld('d',(0.,1.),(7.,1.))),c)
    result=w.decode(_itlfoa_routes(w,{'a':0,'b':1,'c':2,'d':2}))
    assert not result.feasible and result.failure_reason.startswith('WAIT_CONFLICT_BEFORE_NEXT_COMPLETION')
    assert result.partial_cmax==10.
    assert any(op[8]==4 and op[6]>1. for op in result.operations[2])
    assert all(tuple(op[1:3])==tuple(op[3:5]) for op in result.operations[2] if op[8]==4)


def test_itlfoa_serial_safe_four_way_parallel_and_no_other_dispatcher(monkeypatch):
    import mrta_reference.tcp_scheduler as tcp
    import mrta_reference.certifier as cert
    import mrta_baselines.wag_vns as wag
    def forbidden(*a,**k):raise AssertionError('ITLFOA called a second scheduler or certifier')
    monkeypatch.setattr(tcp,'tcp_dispatch_templates',forbidden)
    monkeypatch.setattr(tcp,'event_schedule',forbidden)
    monkeypatch.setattr(wag,'priority_schedule',forbidden)
    monkeypatch.setattr(wag,'_priority_arrays',forbidden)
    monkeypatch.setattr(cert,'certify_schedule',forbidden)
    w=_itlfoa_workspace((ParentWeld('a',(1.,10.),(2.,10.)),ParentWeld('b',(18.,10.),(19.,10.)),
                         ParentWeld('c',(1.,2.),(2.,2.)),ParentWeld('d',(18.,2.),(19.,2.))))
    result=w.decode(_itlfoa_routes(w,{'a':0,'b':1,'c':2,'d':3}))
    assert result.feasible and result.remaining_tasks==0
    assert result.status.value=='FEASIBLE'
    assert result.cmax==w.config.process_time(1.)
    assert all(next(op[5] for op in rows if op[8]==1)==0. for rows in result.operations)


def test_itlfoa_rank_weights_respect_feasible_cmax_and_infeasible_lexicographic_order():
    from mrta_baselines.itlfoa_inner import Decoded,rank_weights,normalized_fitness_std
    def score(feasible,cmax=None,remaining=1,length=1.,partial=1.):
        return Decoded(feasible,cmax,remaining,length,partial,'',(),())
    values=[score(True,1000.),score(True,2000.),score(False,remaining=1,length=2.,partial=3.),
            score(False,remaining=1,length=2.,partial=4.),score(False,remaining=1,length=3.,partial=0.),
            score(False,remaining=2,length=.1,partial=0.)]
    weights=rank_weights(values)
    assert all(a>b for a,b in zip(weights,weights[1:]))
    assert rank_weights([values[0],values[0]]).tolist()==[2.,2.]
    assert normalized_fitness_std([values[0]]*40)==0.
    assert 0.<normalized_fitness_std(values)<=.5


def test_itlfoa_full_eighty_generations_and_replacements_keep_elite_and_first_feasible(monkeypatch):
    import numpy as np
    import mrta_baselines.itlfoa_inner as m
    class Workspace:
        def __init__(self,*a):
            self.atomic_nodes=np.array([0,1]);self.eligible=np.ones((2,4),bool);self.calls=0
        def decode(self,chromosome):
            self.calls+=1
            feasible=self.calls in (41,42)
            return m.Decoded(feasible,90. if self.calls==42 else 100. if feasible else None,
                             0 if feasible else 2,0. if feasible else 2.,10.,'fixture failure',(),())
    monkeypatch.setattr(m,'InnerWorkspace',Workspace)
    result=m.run_itlfoa_inner(None,seed=7)
    assert result.generations==80 and result.initial_feasible_count==0
    assert result.final_feasible and result.best_cmax==90. and result.first_feasible_generation==1
    assert result.decoding_calls==40+80*40+result.replacement_individuals
    assert result.replacement_individuals<=80*8 and result.replacement_individuals%8==0
    assert result.best_remaining_tasks==2


def test_itlfoa_real_run_is_seeded_and_initial_feasibility_is_recorded():
    from mrta_baselines.itlfoa_inner import run_itlfoa_inner
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    ts=generate_taskset((ParentWeld('a',(1.,6.),(2.,6.)),),TCP_SCIENTIFIC_CONFIG_V1)
    a=run_itlfoa_inner(ts,seed=7,population_size=5,generations=3)
    b=run_itlfoa_inner(ts,seed=7,population_size=5,generations=3)
    assert a.initial_feasible_count==5 and a.final_feasible and a.first_feasible_generation==0
    assert a.best_cmax==b.best_cmax and a.best_chromosome==b.best_chromosome
    assert a.best_remaining_tasks is None and a.failure_reason==''
    assert a.decoding_calls==5+3*5+a.replacement_individuals


def test_itlfoa_runner_loads_exact_saved_wag_fifty_without_running_old_algorithms(monkeypatch):
    import importlib
    import csv
    old=_teacher_runner(monkeypatch)
    def forbidden(*a,**k):raise AssertionError('old baseline rerun')
    monkeypatch.setattr(old,'run_adapted_wag_vns',forbidden)
    monkeypatch.setattr(old,'run_adapted_hga',forbidden)
    r=importlib.import_module('run_itlfoa_inner_50')
    cases,wag=r.load_cases()
    with r.WAG.open(encoding='utf-8',newline='') as stream:
        names=[row['layout_id'] for row in csv.DictReader(stream)]
    assert [name for name,_,_ in cases]==names and len(set(names))==50
    assert [seed for _,_,seed in cases]==list(range(20261129,20261179))
    assert all(len(ts.tasks)==json.loads(wag[name]['diagnostic'])['atomic_tasks'] for name,ts,_ in cases)
    assert r.POPULATION_SIZE==40 and r.GENERATIONS==80


def test_itlfoa_csv_persists_only_own_result_and_can_resume_after_torn_tail(monkeypatch,tmp_path):
    import importlib
    _teacher_runner(monkeypatch);r=importlib.import_module('run_itlfoa_inner_50')
    monkeypatch.setattr(r,'CSV',tmp_path/'itlfoa.csv')
    row=dict(layout_id='a',task_count=2,initial_feasible_count=0,initial_feasible_rate=0.,final_feasible=False,
             first_feasible_generation=None,best_cmax=None,best_remaining_tasks=1,runtime_s=1.,failure_reason='WAIT fixture')
    r.append_row(row)
    assert set(r.read_rows())=={'a'}
    with r.CSV.open('ab') as stream:stream.write(b'torn,tail')
    r.append_row(dict(row,layout_id='b',final_feasible=True,first_feasible_generation=80,best_cmax=123.,failure_reason=''))
    rows=r.read_rows()
    assert set(rows)=={'a','b'} and float(rows['b']['best_cmax'])==123.
    assert len(r.FIELDS)==10


def _teacher_runner(monkeypatch):
    import importlib
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    return importlib.import_module('run_fixed_taskset_experiment')


def _teacher_row(runner, name='train_A', method='wag_vns', status='FEASIBLE', value=100, seed=1):
    return dict(split='train',layout_id=name,method=method,seed=seed,status=status,
        iterations=500 if method=='wag_vns' else 200000,termination_reason='ITERATION_LIMIT',
        native_cmax_s=value if status=='FEASIBLE' else '',cmax_s=value if status=='FEASIBLE' else '',
        diagnostic=runner.json_text(dict(input_adapter=runner.WAG_INPUT_ADAPTER if method=='wag_vns'
                                        else runner.HGA_INPUT_ADAPTER,
            evaluation_policy=runner.EXPERIMENT_SCOPE.reference_scheduler_policy_id,
            scientific_parameters=runner.CONFIG.scientific_mapping())),
        solution=runner.json_text(dict(routes=[['a'],[],[],[]],directions=[[0],[],[],[]])))


def _tcp_paired_row(runner, method='hga', name='train_A', seed=20261129, status='NO_FEASIBLE_AFTER_FULL_BUDGET'):
    import json
    from dataclasses import asdict
    settings=runner.AdaptedWAGConfig() if method=='wag_vns' else runner.AdaptedHGAConfig(vnd_objective='ROUTE_CYCLE')
    return dict(split='train',layout_id=name,seed=seed,method=method,status=status,
        cmax_s=100. if status=='FEASIBLE' else '',native_cmax_s=100. if status=='FEASIBLE' else '',
        runtime_s=1.,iterations=500 if method=='wag_vns' else 200000,termination_reason='ITERATION_LIMIT',
        coordination_calls=10,parameters=json.dumps(asdict(settings)),solution='',diagnostic=json.dumps(dict(
            input_adapter=runner.WAG_INPUT_ADAPTER if method=='wag_vns' else runner.HGA_INPUT_ADAPTER,
            evaluation_policy=runner.TCP_SCOPE_V1.reference_scheduler_policy_id,
            scientific_parameters=runner.TCP_SCIENTIFIC_CONFIG_V1.scientific_mapping())))


def test_tcp_scale1000_selection_and_stratified_repeat_are_deterministic(monkeypatch):
    runner=_teacher_runner(monkeypatch);rows,_=_scale_teacher_fixture()
    names,strata=runner.paired_train_selection(rows)
    assert len(names)==len(set(names))==1000 and 'train_15' in names
    assert all(sum(strata[n]==layer for n in names)==100 for layer in range(1,11))
    assert runner.paired_train_selection(list(reversed(rows)))==(names,strata)
    pilot=runner.paired_pilot_selection(names,strata)
    assert len(pilot)==len(set(pilot))==20 and 'train_15' in pilot
    assert all(sum(strata[n]==layer for n in pilot)==2 for layer in range(1,11))
    failed={n:dict(status='NO_FEASIBLE_AFTER_FULL_BUDGET') for n in names}
    extra=runner.hga_repeat_selection(failed,names,strata)
    assert len(extra)==len(set(extra))==30 and all(sum(strata[n]==i for n in extra)==3 for i in range(1,11))
    one_group={n:r for n,r in failed.items() if strata[n]==1}
    assert len(runner.hga_repeat_selection(one_group,names,strata))==30


def test_tcp_scale1000_full_no_feasible_and_zero_iteration_initialization_are_terminal(monkeypatch):
    import json
    runner=_teacher_runner(monkeypatch)
    row=_tcp_paired_row(runner,status='TIME_LIMIT_NO_FEASIBLE')
    assert runner.complete_budget(row,'hga') and runner.paired_run_complete(row,'hga')
    assert runner.normalize_budget_status(row,'hga')['status']=='NO_FEASIBLE_AFTER_FULL_BUDGET'
    assert row['status']=='TIME_LIMIT_NO_FEASIBLE'
    assert not runner.complete_budget(dict(row,iterations=10,termination_reason='TIME_LIMIT'),'hga')
    wag=_tcp_paired_row(runner,'wag_vns',status='INITIALIZATION_FAILED')
    wag.update(iterations=0,termination_reason='INITIALIZATION_FAILED')
    assert runner.paired_run_complete(wag,'wag_vns') and not runner.complete_budget(wag,'wag_vns')
    detail=json.loads(row['diagnostic']);detail['evaluation_policy']='NATIVE_PRIORITY_FOUR_ROBOTS'
    assert not runner.paired_run_complete(dict(row,diagnostic=json.dumps(detail)),'hga')
    assert not runner.paired_run_complete(_tcp_paired_row(runner,status='FEASIBLE')|{'native_cmax_s':'nan'},'hga')


def test_tcp_scale1000_observer_uses_existing_arrays_and_keeps_one_failure(monkeypatch):
    import math
    import numpy as np
    from mrta_baselines.common import CommonBaselineEvaluator
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    evaluator=CommonBaselineEvaluator((),TCP_SCIENTIFIC_CONFIG_V1,TCP_SCOPE_V1,time_limit=math.inf,checkpoints=(),certify=False)
    routes=[np.array([0]),np.array([1]),np.empty(0,dtype=int),np.empty(0,dtype=int)]
    empty=[np.empty((0,9)) for _ in range(4)];vectors=[np.zeros(len(r),dtype=int) for r in routes]
    evaluator.observe_tcp_native((math.inf,vectors,empty,np.zeros(4)),routes,('a','b'))
    first=evaluator.tcp_diagnostics['first_failure']
    assert first['dispatch_code']==1 and first['completed_weld_blocks']==[0,0,0,0]
    assert first['next_tasks']==['a','b',None,None]
    partial=[np.array([[4.,0.,0.,1.,0.,0.,4.,0.,2.]]),*empty[1:]]
    saved=partial[0].copy()
    evaluator.observe_tcp_native((math.inf,vectors,partial,np.array([4.,0.,0.,0.])),routes,('a','b'))
    evaluator.accounting.reference_calls=2;evaluator.start_tcp_search()
    evaluator.observe_tcp_native((100.,vectors,partial,np.full(4,100.)),routes,('a','b'))
    assert np.array_equal(saved,partial[0]) and evaluator.tcp_diagnostics['first_failure'] is first
    assert evaluator.tcp_diagnostics['initialization']['initial_tcp_conflict']==1
    assert evaluator.tcp_diagnostics['initialization']['dispatch_deadlock']==1
    assert evaluator.tcp_diagnostics['search']['feasible']==1
    other=CommonBaselineEvaluator((),TCP_SCIENTIFIC_CONFIG_V1,TCP_SCOPE_V1,time_limit=math.inf,checkpoints=(),certify=False)
    other.observe_tcp_native((math.inf,vectors,partial,np.zeros(4)),routes,('a','b'))
    witness=other.tcp_diagnostics['first_failure']
    assert witness['dispatch_code']==2 and witness['completed_weld_blocks'][0]==1
    assert witness['next_tasks'][0]=='a' and witness['next_operation_kinds'][0]==3 and witness['executed_end_times'][0]==4.


def test_tcp_scale1000_schedule_observer_recognizes_initial_infeasible_without_rescheduling():
    import math
    from types import SimpleNamespace
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1,ScheduleResult,ScheduleStatus
    from mrta_reference.scope import TCP_SCOPE_V1
    evaluator=CommonBaselineEvaluator((),TCP_SCIENTIFIC_CONFIG_V1,TCP_SCOPE_V1,time_limit=math.inf,checkpoints=(),certify=False)
    solution=SimpleNamespace(routes=tuple(Route(r,('a',) if r==0 else ()) for r in range(4)))
    # The existing TCP wrapper exports dispatch code=1 as INFEASIBLE.
    schedule=ScheduleResult(ScheduleStatus.INFEASIBLE,diagnostics=('initial TCP constraints violated',))
    evaluator.observe_tcp_schedule(schedule,solution)
    assert evaluator.tcp_diagnostics['initialization']['initial_tcp_conflict']==1
    assert evaluator.tcp_diagnostics['initialization']['numeric_failure']==0
    assert evaluator.tcp_diagnostics['first_failure']['dispatch_code']==1
    assert evaluator.accounting.reference_calls==0
    other=CommonBaselineEvaluator((),TCP_SCIENTIFIC_CONFIG_V1,TCP_SCOPE_V1,time_limit=math.inf,
        checkpoints=(),certify=False)
    other.observe_tcp_schedule(ScheduleResult(ScheduleStatus.DEADLOCK),solution)
    assert other.tcp_diagnostics['initialization']['initial_tcp_conflict']==0
    assert other.tcp_diagnostics['initialization']['dispatch_deadlock']==1
    assert other.tcp_diagnostics['first_failure']['dispatch_code']==2
    assert other.accounting.reference_calls==0


def test_tcp_terminal_failure_orders_post_count_ratio_time_and_keeps_first(monkeypatch):
    import math
    import numpy as np
    from types import SimpleNamespace
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1,Operation,OperationKind,ScheduleResult,ScheduleStatus
    from mrta_reference.scope import TCP_SCOPE_V1
    def forbidden(*args,**kwargs):
        raise AssertionError('diagnostics must not dispatch again')
    evaluator=CommonBaselineEvaluator((),TCP_SCIENTIFIC_CONFIG_V1,TCP_SCOPE_V1,
        time_limit=math.inf,checkpoints=(),certify=False,candidate_evaluator=forbidden)
    monkeypatch.setattr(type(evaluator.reference_evaluator),'__call__',forbidden)
    ids=('a','b','c')
    def observe(kinds,end,total=3):
        routes=[np.arange(total,dtype=np.int64),*[np.empty(0,np.int64) for _ in range(3)]]
        operations=[np.array([[1.,0.,0.,0.,0.,float(k),float(k+1),min(k//4,total-1),kind]
                             for k,kind in enumerate(kinds)]).reshape((-1,9)),
                    *[np.empty((0,9)) for _ in range(3)]]
        if len(operations[0]):operations[0][-1,6]=end
        evaluator.observe_tcp_native((math.inf,None,operations,None),routes,ids)
        return evaluator.tcp_diagnostics['terminal_failure']
    initial=observe((),0.)
    first=evaluator.tcp_diagnostics['first_failure']
    assert initial['dispatch_code']==1 and initial['remaining_tasks']==3
    weld_only=observe((2,2,2),100.)
    assert weld_only['completed_tasks']==0 and weld_only['completed_weld_blocks'][0]==3
    one_post=observe((1,2,3,0,1,2),10.)
    assert one_post['completed_tasks']==1 and one_post['remaining_tasks']==2
    assert one_post['completed_weld_blocks'][0]==2 and one_post['completed_post_blocks'][0]==1
    assert one_post['next_tasks'][0]=='b' and one_post['next_operation_kinds'][0]==3
    assert observe((2,2,2),1000.) is one_post
    evaluator.start_tcp_search()
    ratio=observe((1,2,3),5.,total=2)
    assert ratio is not one_post and ratio['phase']=='search' and ratio['total_tasks']==2
    later=observe((1,2,3,4),7.,total=2)
    assert later is not ratio and later['next_operation_kinds'][0]==0
    assert observe((1,2,3,4),7.,total=2) is later
    assert evaluator.tcp_diagnostics['first_failure'] is first
    assert first['dispatch_code']==1 and later['dispatch_code']==2
    # The object observer participates in exactly the same ordering.
    solution=SimpleNamespace(routes=(Route(0,ids),Route(1,()),Route(2,()),Route(3,())))
    operations=tuple(Operation(str(k),0,OperationKind.POST,float(k),float(k+1),
                               (0.,0.),(0.,0.),k,ids[k]) for k in range(2))
    evaluator.observe_tcp_schedule(ScheduleResult(ScheduleStatus.DEADLOCK,operations=operations),solution)
    final=evaluator.tcp_diagnostics['terminal_failure']
    assert final['completed_tasks']==2 and final['total_tasks']==3 and final['remaining_tasks']==1
    assert final['next_tasks'][0]=='c' and final['completed_post_blocks']==[2,0,0,0]
    result=evaluator.finish(method_id='FIXTURE',method_config_hash='fixture',iterations=0,initialization_time=0.)
    assert result.tcp_diagnostics['terminal_failure'] is final
    assert result.tcp_diagnostics['first_failure'] is first
    assert evaluator.accounting.reference_calls==0 and evaluator.accounting.certifier_calls==0


def test_global_init_validation_sampling_is_fixed_stratified_and_keeps_train15(monkeypatch):
    runner=_teacher_runner(monkeypatch);tasksets,_=_scale_teacher_fixture()
    names,strata=runner.paired_train_selection(tasksets)
    for per_group,total in ((5,50),(1,10)):
        chosen=runner.global_init_selection(names,strata,per_group)
        assert len(chosen)==len(set(chosen))==total and 'train_15' in chosen
        assert set(chosen)<=set(names)
        assert all(sum(strata[n]==layer for n in chosen)==per_group for layer in range(1,11))
        assert runner.global_init_selection(names,strata,per_group)==chosen


def test_global_init_validation_resumes_complete_rows_and_continues_after_error(monkeypatch):
    import csv
    import io
    import json
    from types import SimpleNamespace
    runner=_teacher_runner(monkeypatch)
    names=['train_A','train_B','train_C'];strata={n:1 for n in names}
    tasksets=[(n,SimpleNamespace(tasks=(1,),parents=())) for n in names]
    previous=_tcp_paired_row(runner,'wag_vns',names[0],status='FEASIBLE')
    buffer=io.StringIO();writer=csv.DictWriter(buffer,runner.FIELDS)
    writer.writeheader();writer.writerow(previous)
    class ExistingCSV:
        def open(self,**kwargs):return io.StringIO(buffer.getvalue())
    monkeypatch.setattr(runner,'scale3000_tasksets',lambda:(tasksets,set()))
    monkeypatch.setattr(runner,'paired_train_selection',lambda rows:(names,strata))
    monkeypatch.setattr(runner,'global_init_selection',lambda *args:names)
    monkeypatch.setattr(runner,'result_paths',lambda *args:(ExistingCSV(),))
    calls=[];saved=[]
    def job(item,**kwargs):
        calls.append(item[2]);assert kwargs['purpose']=='global_init_validation'
        if item[2]=='train_B':raise RuntimeError('one layout failed')
        row=_tcp_paired_row(runner,'wag_vns',item[2],status='INITIALIZATION_FAILED')
        row.update(iterations=0,termination_reason='INITIALIZATION_FAILED')
        detail=json.loads(row['diagnostic']);detail['tcp_diagnostics']={
            'initialization_feasible':False,'terminal_failure':{'reason':'dispatch_deadlock','completed_tasks':2}}
        row['diagnostic']=json.dumps(detail)
        return row
    monkeypatch.setattr(runner,'baseline_job',job)
    monkeypatch.setattr(runner,'append_row',lambda filename,row,**kwargs:saved.append((filename,row.copy())))
    summary=runner.global_init_validation(('wag_vns',),workers=1)[0]
    assert calls==['train_B','train_C'] and [n for n,_ in saved]==['wag_vns_50']*2
    assert [row['status'] for _,row in saved]==['ERROR','INITIALIZATION_FAILED']
    assert summary['completed']==2 and summary['incomplete']==1
    assert summary['feasible']==1 and summary['initialization_failed']==1 and summary['deadlock']==1


def _tcp_small_taskset():
    from mrta_reference.fixed_taskset import generate_taskset
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    parents=(ParentWeld('a',(1.,10.),(2.,10.)),ParentWeld('b',(18.,10.),(19.,10.)),
             ParentWeld('c',(1.,2.),(2.,2.)),ParentWeld('d',(18.,2.),(19.,2.)))
    return generate_taskset(parents,TCP_SCIENTIFIC_CONFIG_V1)


def test_tcp_scale1000_hga_statistics_do_not_change_small_run(monkeypatch):
    import math
    from mrta_baselines.common import CommonBaselineEvaluator
    from mrta_baselines.hga import AdaptedHGAConfig,run_adapted_hga
    from mrta_baselines.wag_vns import priority_schedule
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    ts=_tcp_small_taskset()
    settings=AdaptedHGAConfig(mu=2,lambda_size=2,alpha=2,max_iterations=4,initialization_reference_limit=2,vnd_objective='ROUTE_CYCLE')
    kwargs=dict(seed=20261129,time_limit=math.inf,scope=TCP_SCOPE_V1,checkpoints=(),certify=False,
                candidate_evaluator=priority_schedule,fixed_taskset=ts)
    enabled=run_adapted_hga(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,**kwargs)
    stats=enabled.tcp_diagnostics
    assert enabled.iterations==4
    assert sum(stats[phase]['native_evaluations'] for phase in ('initialization','search'))==enabled.reference_calls
    assert stats['initialization']['native_evaluations']==enabled.initial_reference_calls
    for phase in ('initialization','search'):
        assert sum(stats[phase][k] for k in ('initial_tcp_conflict','dispatch_deadlock','feasible','numeric_failure'))==stats[phase]['native_evaluations']
    monkeypatch.setattr(CommonBaselineEvaluator,'observe_tcp_native',lambda *a:None)
    monkeypatch.setattr(CommonBaselineEvaluator,'observe_tcp_schedule',lambda *a:None)
    monkeypatch.setattr(CommonBaselineEvaluator,'observe_tcp_vnd',lambda *a:None)
    disabled=run_adapted_hga(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,**kwargs)
    assert enabled.status==disabled.status and enabled.reference_calls==disabled.reference_calls
    assert enabled.directions==disabled.directions
    assert (enabled.schedule.canonical_json() if enabled.schedule else None)==(disabled.schedule.canonical_json() if disabled.schedule else None)


def test_tcp_scale1000_wag_statistics_preserve_small_search_and_snapshot(monkeypatch):
    import math
    from mrta_baselines.common import CommonBaselineEvaluator
    from mrta_baselines.wag_vns import AdaptedWAGConfig,run_adapted_wag_vns,priority_schedule
    from mrta_reference.model import TCP_SCIENTIFIC_CONFIG_V1
    from mrta_reference.scope import TCP_SCOPE_V1
    ts=_tcp_small_taskset();settings=AdaptedWAGConfig(imax=2)
    kwargs=dict(seed=20261129,time_limit=math.inf,scope=TCP_SCOPE_V1,checkpoints=(),certify=False,
                candidate_evaluator=priority_schedule,fixed_taskset=ts)
    enabled=run_adapted_wag_vns(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,**kwargs)
    stats=enabled.tcp_diagnostics
    assert stats['initialization_accounting_snapshot']['reference_calls']==enabled.initial_reference_calls
    assert sum(stats[p]['native_evaluations'] for p in ('initialization','search'))==enabled.reference_calls
    monkeypatch.setattr(CommonBaselineEvaluator,'observe_tcp_native',lambda *a:None)
    monkeypatch.setattr(CommonBaselineEvaluator,'observe_tcp_schedule',lambda *a:None)
    disabled=run_adapted_wag_vns(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,**kwargs)
    assert enabled.status==disabled.status and enabled.iterations==disabled.iterations and enabled.reference_calls==disabled.reference_calls
    assert enabled.directions==disabled.directions
    assert (enabled.schedule.canonical_json() if enabled.schedule else None)==(disabled.schedule.canonical_json() if disabled.schedule else None)


def test_tcp_scale1000_history_import_preserves_original_and_missing_counters(monkeypatch,tmp_path):
    import json
    from types import SimpleNamespace
    runner=_teacher_runner(monkeypatch)
    paths=[runner.RESULTS/f'{m}.csv' for m in ('wag_vns','hga')];before=[p.read_bytes() for p in paths]
    monkeypatch.setattr(runner,'PAIR_RESULTS',tmp_path/'paired')
    ts=SimpleNamespace(tasks=tuple(range(100)),parents=tuple(range(56)))
    runner.seed_paired_history(('wag_vns','hga'),{'train_15':ts},{'train_15':4})
    saved=[(runner.PAIR_RESULTS/f'{m}.csv').read_bytes() for m in ('wag_vns','hga')]
    runner.seed_paired_history(('wag_vns','hga'),{'train_15':ts},{'train_15':4})
    assert saved==[(runner.PAIR_RESULTS/f'{m}.csv').read_bytes() for m in ('wag_vns','hga')]
    assert before==[p.read_bytes() for p in paths]
    hga=runner.read_rows('hga',directory=runner.PAIR_RESULTS)[0]
    assert hga['status']=='NO_FEASIBLE_AFTER_FULL_BUDGET' and json.loads(hga['diagnostic'])['tcp_diagnostics'] is None


def test_tcp_scale1000_append_rotates_without_manifest_and_repairs_tail(monkeypatch,tmp_path):
    runner=_teacher_runner(monkeypatch);monkeypatch.setattr(runner,'PAIR_RESULTS',tmp_path)
    row=_tcp_paired_row(runner);runner.append_row('hga',row,directory=tmp_path)
    size=(tmp_path/'hga.csv').stat().st_size
    with (tmp_path/'hga.csv').open('ab') as stream:stream.write(b'incomplete')
    monkeypatch.setattr(runner,'LIMIT',size+1)
    runner.append_row('hga',dict(row,layout_id='train_B'),directory=tmp_path)
    assert [r['layout_id'] for r in runner.read_rows('hga',directory=tmp_path)]==['train_A','train_B']
    assert (tmp_path/'hga_002.csv').exists() and all(p.stat().st_size<runner.LIMIT for p in tmp_path.glob('*.csv'))


def test_tcp_scale1000_baseline_job_keeps_full_settings_and_correct_status(monkeypatch):
    import math
    from types import SimpleNamespace
    runner=_teacher_runner(monkeypatch);ts=SimpleNamespace(tasks=(1,2),parents=(1,2))
    def result(method,iterations,termination):
        return SimpleNamespace(schedule=None,solution=None,iterations=iterations,termination_reason=termination,
            reference_calls=200040,status=SimpleNamespace(value='TIME_LIMIT_NO_FEASIBLE'),accounting={},diagnostics=(),
            actual_runtime=1.,initialization_time=0.,search_time=1.,initial_reference_calls=40,tcp_diagnostics=None)
    def hga(parents,config,settings,**kwargs):
        assert settings.mu==20 and settings.lambda_size==10 and settings.alpha==20 and settings.max_iterations==200000
        assert settings.direction_encoding=='EXPLICIT' and settings.vnd_objective=='ROUTE_CYCLE'
        assert settings.vnd_max_passes is None and settings.vnd_candidate_cap is None
        assert kwargs['time_limit']==math.inf and kwargs['checkpoints']==() and kwargs['certify'] is False
        assert kwargs['fixed_taskset'] is ts and kwargs['candidate_evaluator'] is runner.priority_schedule
        assert config==runner.TCP_SCIENTIFIC_CONFIG_V1 and kwargs['scope']==runner.TCP_SCOPE_V1
        return result('hga',200000,'ITERATION_LIMIT')
    monkeypatch.setattr(runner,'run_adapted_hga',hga)
    assert runner.baseline_job(('hga','train','train_A',ts,20261129))['status']=='NO_FEASIBLE_AFTER_FULL_BUDGET'
    monkeypatch.setattr(runner,'run_adapted_wag_vns',lambda *a,**kw:result('wag_vns',0,'INITIALIZATION_FAILED'))
    row=runner.baseline_job(('wag_vns','train','train_A',ts,20261129))
    assert row['status']=='INITIALIZATION_FAILED' and row['iterations']==0
    monkeypatch.setattr(runner,'run_adapted_hga',lambda *a,**kw:result('hga',10,'TIME_LIMIT'))
    assert runner.baseline_job(('hga','train','train_A',ts,20261129))['status']=='TIME_LIMIT_NO_FEASIBLE'


def test_tcp_scale1000_pilot_memory_caps_workers_and_repeat_success_does_not_replace_first(monkeypatch,tmp_path):
    import json
    runner=_teacher_runner(monkeypatch)
    row=_tcp_paired_row(runner);detail=json.loads(row['diagnostic']);detail['worker_peak_rss_mb']=500.
    row['diagnostic']=json.dumps(detail)
    completed={('train_A',runner.PAIR_SEED):row}
    monkeypatch.setattr(runner.os,'cpu_count',lambda:128)
    monkeypatch.setattr(runner,'available_memory_mb',lambda:50000.)
    assert runner.measured_workers('hga',['train_A'],completed,56,980)==56
    monkeypatch.setattr(runner,'available_memory_mb',lambda:1000.)
    assert runner.measured_workers('hga',['train_A'],completed,56,980)==1
    assert completed['train_A',runner.PAIR_SEED]['status']=='NO_FEASIBLE_AFTER_FULL_BUDGET'
    rows,_=_scale_teacher_fixture();names,strata=runner.paired_train_selection(rows)
    tasksets={name:ts for name,ts in rows if name in strata};name=names[0]
    hga={(name,runner.PAIR_SEED):_tcp_paired_row(runner,name=name)}
    hga.update({(name,seed):_tcp_paired_row(runner,name=name,seed=seed,status='FEASIBLE') for seed in runner.PAIR_REPEAT_SEEDS})
    wag={(name,runner.PAIR_SEED):_tcp_paired_row(runner,'wag_vns',name=name,status='FEASIBLE')}
    monkeypatch.setattr(runner,'paired_completed_rows',lambda method,names:hga if method=='hga' else wag)
    monkeypatch.setattr(runner,'PAIR_REPORT',tmp_path/'summary.md')
    summary=runner.paired_experiment_summary(tasksets,names,strata)
    assert summary['methods']['hga']['feasible']==0 and summary['methods']['hga']['no_feasible']==1
    assert summary['methods']['hga']['repeat_feasible_runs']==2 and summary['methods']['hga']['repeat_rescued_layouts']==1
    assert summary['paired_cmax']['common_feasible']==0
    assert summary['methods']['hga']['cmax_mean_s'] is None
    assert '|hga/initialization|未记录|未记录|未记录|未记录|未记录|' in runner.PAIR_REPORT.read_text(encoding='utf-8')


def test_tcp_scale1000_runs_pilot_then_980_and_only_targeted_seed_repeats(monkeypatch):
    runner=_teacher_runner(monkeypatch);rows,originals=_scale_teacher_fixture()
    names,strata=runner.paired_train_selection(rows);stored={m:{} for m in ('wag_vns','hga')};calls=[];resources=[]
    monkeypatch.setattr(runner,'scale3000_tasksets',lambda:(rows,originals))
    def seed(methods,*args):
        for m in methods:stored[m]['train_15',runner.PAIR_SEED]=dict(status='FEASIBLE' if m=='wag_vns' else 'NO_FEASIBLE_AFTER_FULL_BUDGET')
    monkeypatch.setattr(runner,'seed_paired_history',seed)
    monkeypatch.setattr(runner,'paired_completed_rows',lambda method,names:stored[method])
    monkeypatch.setattr(runner,'paired_experiment_summary',lambda *a,**kw:{})
    failed=set(names[:2])
    def batch(method,keys,completed,*args):
        new=[key for key in keys if key not in completed];calls.append((method,keys,new))
        for name,seed in new:completed[name,seed]=dict(status='INITIALIZATION_FAILED' if method=='wag_vns' and name in failed else
            'FEASIBLE' if method=='wag_vns' else 'NO_FEASIBLE_AFTER_FULL_BUDGET')
    monkeypatch.setattr(runner,'run_paired_batch',batch)
    def measure(method,pilot,completed,workers,remaining):
        resources.append((method,len(pilot),remaining));return 56
    monkeypatch.setattr(runner,'measured_workers',measure)
    runner.scale1000_baselines(workers=56)
    assert resources==[('wag_vns',20,980),('hga',20,980)]
    assert [(m,len(keys)) for m,keys,_ in calls]==[('wag_vns',20),('wag_vns',1000),('hga',20),('hga',1000),('wag_vns',4),('hga',60)]
    for method in ('wag_vns','hga'):
        first=[key for m,_,new in calls if m==method for key in new if key[1]==runner.PAIR_SEED]
        assert len(first)==len(set(first))==999 and ('train_15',runner.PAIR_SEED) not in first


def test_tcp_scale1000_size_trend_handles_all_failures_and_constant_rates(monkeypatch):
    runner=_teacher_runner(monkeypatch)
    groups=[dict(decile=i,completed=100,no_feasible=20) for i in range(1,11)]
    assert runner._size_trend(groups)['p_two_sided']==1.
    increasing=[dict(decile=i,completed=100,no_feasible=10*i) for i in range(1,11)]
    assert runner._size_trend(increasing)['z']>0 and runner._size_trend(increasing)['p_two_sided']<.05
    assert runner._size_trend([dict(decile=i,completed=100,no_feasible=100) for i in range(1,11)]) is None


def _scale_teacher_fixture():
    from types import SimpleNamespace
    rows=[(f'train_{i:02d}',SimpleNamespace(tasks=tuple(range(100+i)))) for i in range(40)]
    rows += [(f'scale_train_{i:04d}',SimpleNamespace(tasks=tuple(range(80+i%140)))) for i in range(2960)]
    return rows,{name for name,_ in rows[:40]}


def test_scale_teacher_loader_and_ten_strata_keep_originals_unique(monkeypatch):
    import pytest
    runner=_teacher_runner(monkeypatch)
    rows,originals=_scale_teacher_fixture()
    original={name:ts for name,ts in rows if name in originals}
    expanded=dict(rows)
    monkeypatch.setattr(runner,'_train_file',lambda path:expanded if path.parent.name=='scale1000' else original)
    loaded,old=runner.scale3000_tasksets()
    assert len(loaded)==3000 and old==originals
    chosen=runner.hga_training_selection(loaded,old)
    assert len(chosen)==2000 and originals <= chosen
    assert chosen==runner.hga_training_selection(list(reversed(loaded)),old)
    ranked=sorted(loaded,key=lambda item:(len(item[1].tasks),item[0]))
    previous=set(originals)
    for i in range(10):
        group=[name for name,_ in ranked[i*300:(i+1)*300] if name not in originals]
        assert len(chosen & set(group))==196
        previous.update(group[(2*k+1)*len(group)//192] for k in range(96))
    assert len(previous)==1000 and previous <= chosen and len(chosen-previous)==1000
    expanded['train_00']=object()
    with pytest.raises(ValueError,match='differs'):
        runner.scale3000_tasksets()


def test_scale_teacher_train_file_rejects_duplicate_and_nontrain(monkeypatch,tmp_path):
    import pytest
    runner=_teacher_runner(monkeypatch)
    record=dict(layout_id='train_A',split='train',parents=[dict(parent_id='p',start=[1.,9.],end=[2.,9.])])
    path=tmp_path/'train.jsonl'
    path.write_text(runner.json_text(record)+'\n'+runner.json_text(record)+'\n',encoding='utf-8')
    with pytest.raises(ValueError,match='duplicate TRAIN'):
        runner._train_file(path)
    record['split']='test'
    path.write_text(runner.json_text(record)+'\n',encoding='utf-8')
    with pytest.raises(ValueError,match='non-TRAIN'):
        runner._train_file(path)


def test_scale_teacher_budget_and_native_teacher_eligibility(monkeypatch):
    runner=_teacher_runner(monkeypatch)
    for method,budget in [('wag_vns',500),('hga',200000)]:
        row=_teacher_row(runner,method=method)
        assert runner.complete_budget(row,method) and runner.feasible_teacher(row,method)
        dead=dict(row,status='DEADLOCK',native_cmax_s='',solution='')
        assert runner.complete_budget(dead,method) and not runner.feasible_teacher(dead,method)
        for bad in [dict(row,iterations=budget-1),dict(row,termination_reason='TIME_LIMIT'),dict(row,status='ERROR'),
                    dict(row,status='INCOMPLETE'),dict(row,split='validation'),dict(row,split='test')]:
            assert not runner.complete_budget(bad,method)
        for value in ('','nan','inf','0','-1'):
            assert not runner.feasible_teacher(dict(row,native_cmax_s=value,cmax_s='1'),method)
        assert not runner.feasible_teacher(dict(row,solution=runner.json_text(dict(
            routes=[['a'],[],[],[]],directions=[[],[],[],[]]))),method)


def test_scale_teacher_coverage_merges_history_recent_and_retry_results(monkeypatch,tmp_path):
    runner=_teacher_runner(monkeypatch)
    monkeypatch.setattr(runner,'HISTORICAL_RESULTS',tmp_path/'history')
    monkeypatch.setattr(runner,'RESULTS',tmp_path/'recent')
    monkeypatch.setattr(runner,'TEACHER_RESULTS',tmp_path/'new')
    for row in [_teacher_row(runner,value=200),_teacher_row(runner,value=100,seed=2),
                _teacher_row(runner,'train_B',status='DEADLOCK')]:
        runner.append_row('wag_vns',row,directory=runner.HISTORICAL_RESULTS)
    runner.append_row('wag_vns',_teacher_row(runner,'train_C'),directory=runner.RESULTS)
    runner.append_row('wag_vns',dict(_teacher_row(runner,'train_D'),status='ERROR'),directory=runner.TEACHER_RESULTS)
    targets={'train_A','train_B','train_C','train_D'}
    completed,summary=runner.teacher_coverage('wag_vns',targets)
    assert len(completed)==3 and summary['historical_reused']==3 and summary['missing']==['train_D']
    assert summary['error_or_incomplete']==1 and completed['train_A']['native_cmax_s']=='100'
    runner.append_row('wag_vns',_teacher_row(runner,value=80),directory=runner.TEACHER_RESULTS)
    runner.append_row('wag_vns',_teacher_row(runner,'train_D',status='DEADLOCK'),directory=runner.TEACHER_RESULTS)
    completed,summary=runner.teacher_coverage('wag_vns',targets)
    assert len(completed)==4 and summary['DEADLOCK']==2 and summary['new_completed']==1
    assert summary['error_or_incomplete']==0 and completed['train_A']['native_cmax_s']=='80'


def test_scale_teacher_append_repairs_only_partial_tail_and_rotates(monkeypatch,tmp_path):
    runner=_teacher_runner(monkeypatch)
    monkeypatch.setattr(runner,'TEACHER_RESULTS',tmp_path)
    runner.append_row('wag_vns',_teacher_row(runner),directory=tmp_path)
    path=tmp_path/'wag_vns.csv'
    with path.open('ab') as stream:stream.write(b'train,interrupted,"partial\xe4\xb8')
    assert len(runner.read_rows('wag_vns',directory=tmp_path))==1
    runner.append_row('wag_vns',_teacher_row(runner,'train_B'),directory=tmp_path)
    size=path.stat().st_size
    monkeypatch.setattr(runner,'LIMIT',size+10)
    runner.append_row('wag_vns',_teacher_row(runner,'train_C'),directory=tmp_path)
    assert path.stat().st_size==size
    assert (tmp_path/'wag_vns_002.csv').stat().st_size<runner.LIMIT
    assert [r['layout_id'] for r in runner.read_rows('wag_vns',directory=tmp_path)]==['train_A','train_B','train_C']


def test_scale_teacher_batch_skips_completed_and_pairs_deterministic_seeds(monkeypatch):
    runner=_teacher_runner(monkeypatch)
    rows,originals=_scale_teacher_fixture();names={name for name,_ in rows}
    selected=runner.hga_training_selection(rows,originals)
    pending=sorted(selected)[:2];calls=[];saved=[]
    monkeypatch.setattr(runner,'scale3000_tasksets',lambda:(rows,originals))
    def coverage(method,targets):
        done=targets-set(pending) if sum(c[0]==method for c in calls)<2 else targets
        return {name:None for name in done},dict(method=method,missing=sorted(targets-done))
    monkeypatch.setattr(runner,'teacher_coverage',coverage)
    def job(item,**kwargs):
        method,split,name,ts,seed=item;calls.append((method,name,seed,kwargs['purpose']))
        return _teacher_row(runner,name,method,status='DEADLOCK',seed=seed)
    monkeypatch.setattr(runner,'baseline_job',job)
    monkeypatch.setattr(runner,'append_row',lambda method,row,**kwargs:saved.append(row))
    runner.scale3000_teachers(workers=1)
    assert len(calls)==len(saved)==4
    assert [c[0] for c in calls]==['wag_vns','wag_vns','hga','hga']
    assert {c[1]:c[2] for c in calls[:2]}=={c[1]:c[2] for c in calls[2:]}
    for _,name,seed,purpose in calls:
        assert seed==runner.BASE_SEED+sorted(names).index(name) and purpose=='scale3000_teachers'
    calls.clear()
    runner.scale3000_teachers(workers=56,check_only=True)
    assert not calls


def test_scale_teacher_baseline_job_preserves_exact_native_configuration(monkeypatch):
    from types import SimpleNamespace
    from mrta_reference.model import ScheduleStatus
    runner=_teacher_runner(monkeypatch);observed=[]
    def run(parents,config,settings,**kwargs):
        observed.append((settings,kwargs))
        schedule=SimpleNamespace(feasible=False,status=ScheduleStatus.DEADLOCK,robot_completion=(0.,)*4,
                                 waiting_time=0.,diagnostics=())
        return SimpleNamespace(schedule=schedule,solution=None,iterations=settings.imax if hasattr(settings,'imax')
            else settings.max_iterations,termination_reason='ITERATION_LIMIT',reference_calls=1,status=ScheduleStatus.DEADLOCK,
            accounting={},diagnostics=(),actual_runtime=0.,initialization_time=0.,search_time=0.,
            initial_reference_calls=1)
    monkeypatch.setattr(runner,'run_adapted_wag_vns',run);monkeypatch.setattr(runner,'run_adapted_hga',run)
    ts=SimpleNamespace(parents=(),tasks=(1,))
    for method in ('wag_vns','hga'):
        result=runner.baseline_job((method,'train','train_A',ts,7),purpose='scale3000_teachers')
        assert result['status']==('DEADLOCK' if method=='wag_vns' else 'NO_FEASIBLE_AFTER_FULL_BUDGET')
        assert runner.complete_budget(result,method)
    wag,hga=observed[0][0],observed[1][0]
    assert wag.imax==500
    assert (hga.mu,hga.lambda_size,hga.alpha,hga.max_iterations)==(20,10,20,200000)
    assert hga.vnd_objective=='ROUTE_CYCLE' and hga.direction_encoding=='EXPLICIT'
    assert hga.vnd_max_passes is None and hga.vnd_candidate_cap is None
    for _,kw in observed:
        assert kw['time_limit']==float('inf') and kw['checkpoints']==() and kw['certify'] is False
        assert kw['candidate_evaluator'] is runner.priority_schedule and kw['fixed_taskset'] is ts












def test_scale_teacher_parallel_results_are_parent_written_and_errors_remain_retryable(monkeypatch):
    from concurrent.futures import Future
    import pytest
    runner=_teacher_runner(monkeypatch);rows,originals=_scale_teacher_fixture()
    names={n for n,_ in rows};pending=sorted(names)[:2];saved=[];workers=[]
    monkeypatch.setattr(runner,'scale3000_tasksets',lambda:(rows,originals))
    def coverage(method,targets):
        done=targets-set(pending)
        done |= {r['layout_id'] for r in saved if runner.complete_budget(r,method)}
        return {n:None for n in done},dict(method=method,missing=sorted(targets-done))
    monkeypatch.setattr(runner,'teacher_coverage',coverage)
    class Pool:
        def __init__(self,max_workers):workers.append(max_workers)
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def submit(self,fn,item,**kwargs):
            assert fn is runner.baseline_job and kwargs['purpose']=='scale3000_teachers'
            future=Future()
            if item[2]==pending[0]:future.set_exception(RuntimeError('worker failed'))
            else:future.set_result(_teacher_row(runner,item[2],status='DEADLOCK'))
            return future
    monkeypatch.setattr(runner,'ProcessPoolExecutor',Pool)
    monkeypatch.setattr(runner,'append_row',lambda method,row,**kwargs:saved.append(row))
    with pytest.raises(RuntimeError,match='incomplete teacher coverage'):
        runner.scale3000_teachers(('wag_vns',),workers=56)
    assert workers==[56] and {r['status'] for r in saved}=={'ERROR','DEADLOCK'}
    completed,summary=coverage('wag_vns',names)
    assert summary['missing']==[pending[0]] and pending[1] in completed


def test_scale_teacher_cli_uses_56_workers_without_starting_solves(monkeypatch):
    import inspect
    import sys
    runner=_teacher_runner(monkeypatch)
    assert inspect.signature(runner.scale3000_teachers).parameters['workers'].default==56
    observed=[]
    monkeypatch.setattr(runner,'scale3000_teachers',lambda methods,**kwargs:observed.append((methods,kwargs)))
    monkeypatch.setattr(sys,'argv',['run_fixed_taskset_experiment.py','scale3000-teachers','--method','wag_vns','--check-only'])
    runner.main()
    assert observed==[(('wag_vns',),dict(workers=56,check_only=True))]




def _solution():
    config = ScientificConfig()
    parents = (
        ParentWeld("upper", (2.0, 9.0), (3.0, 9.0)),
        ParentWeld("lower", (14.0, 3.0), (15.0, 3.0)),
    )
    patterns = tuple(
        SplitPattern(parent.parent_id, SplitKind.WHOLE) for parent in parents
    )
    solution = canonicalize(
        parents,
        patterns,
        (
            Route(0, ("upper::whole",)),
            Route(1, ()),
            Route(2, ("lower::whole",)),
            Route(3, ()),
        ),
        config,
    )
    return config, parents, solution


def _native_four_task_fixture():
    from mrta_reference.fixed_taskset import generate_taskset
    config=ScientificConfig()
    parents=(ParentWeld('p',(0.,9.),(6.6,9.)),ParentWeld('u',(13.,9.),(14.,9.)),
             ParentWeld('l',(1.,2.),(2.,2.)),ParentWeld('r',(13.,2.),(14.,2.)))
    taskset=generate_taskset(parents,config)
    groups={0:tuple(t.task_id for t in taskset.tasks if t.source_parent_id=='p'),
            1:('u::seg_000',),2:('l::seg_000',),3:('r::seg_000',)}
    return config,taskset,canonicalize(taskset.parents,taskset.patterns,groups,config)


def test_unified_native_interface_calls_only_one_compiled_kernel(monkeypatch):
    import pytest
    from mrta_baselines import wag_vns as wag
    from mrta_reference import scheduler
    from mrta_reference.model import OperationKind
    config,ts,solution=_native_four_task_fixture()
    calls=[];kernel=wag._priority_arrays
    def observed(*a,**k):calls.append(1);return kernel(*a,**k)
    def forbidden(*a,**k):raise AssertionError('Python reference scheduler called by current objective')
    monkeypatch.setattr(wag,'_priority_arrays',observed)
    monkeypatch.setattr(scheduler,'reference_schedule_optimized',forbidden)
    result=scheduler.native_schedule(solution,config,orientations={r:(0,) for r in range(4)})
    assert result.feasible and calls==[1]
    assert result.cmax==max(result.robot_completion)
    assert result.cmax==pytest.approx(config.process_time(6.6))
    assert len(result.directions)==4 and all(d==(0,) for d in result.directions)
    assert sum(op.kind is OperationKind.SETUP for op in result.operations)==4
    assert sum(op.kind is OperationKind.POST for op in result.operations)==4
    assert sum(op.duration for op in result.operations if op.kind is OperationKind.SETUP)==4*20.
    assert sum(op.duration for op in result.operations if op.kind is OperationKind.POST)==4*30.
    assert result.waiting_time==sum(result.robot_waiting_time)
    assert len(ts.tasks)>4 and len(solution.routes[0].block_ids)==1


def test_unified_native_gnn_array_and_public_results_match_without_final_call(monkeypatch):
    import numpy as np
    import pytest
    from mrta_search import gnn_vns_br as br
    from mrta_baselines.wag_vns import priority_schedule
    config,ts,solution=_native_four_task_fixture()
    workspace=br.FixedWorkspace(ts,config)
    routes=[np.array([workspace.index[b] for b in route.block_ids],np.int64) for route in solution.routes]
    bits=[np.zeros(len(route),np.int64) for route in routes]
    calls=[];kernel=br._priority_arrays
    def observed(*a,**k):calls.append(1);return kernel(*a,**k)
    monkeypatch.setattr(br,'_priority_arrays',observed)
    state=workspace.evaluate(routes,bits)
    result=workspace.schedule_result(state)
    assert calls==[1] and workspace.evaluations==1
    public=priority_schedule(solution,config,bits)
    assert result.status==public.status and result.cmax==pytest.approx(public.cmax)
    assert result.robot_completion==pytest.approx(public.robot_completion)
    assert result.directions==public.directions and result.operations==public.operations
    assert result.waiting_time==pytest.approx(public.waiting_time)


def test_unified_native_deadlock_has_no_alternative_dispatch(monkeypatch):
    from mrta_reference import scheduler
    from mrta_reference.model import ScheduleStatus
    from mrta_baselines import wag_vns as wag
    config=ScientificConfig()
    parents=(ParentWeld('a',(10.,9.),(11.,9.)),ParentWeld('b',(1.,9.),(2.,9.)))
    solution=canonicalize(parents,tuple(SplitPattern(p.parent_id,SplitKind.WHOLE) for p in parents),
                          {0:('a::whole',),1:('b::whole',)},config)
    calls=[];kernel=wag._priority_arrays
    def observed(*a,**k):calls.append(1);return kernel(*a,**k)
    def forbidden(*a,**k):raise AssertionError('an alternative Python dispatch was attempted')
    monkeypatch.setattr(wag,'_priority_arrays',observed)
    monkeypatch.setattr(scheduler,'reference_schedule_optimized',forbidden)
    result=scheduler.native_schedule(solution,config,orientations={0:(0,),1:(0,)})
    assert result.status is ScheduleStatus.DEADLOCK and result.cmax is None
    assert calls==[1] and result.diagnostics


def test_deadlock_diagnostic_conflict_flags_keep_order_and_tcp_independent():
    import numpy as np
    from mrta_baselines.wag_vns import _numeric_conflict,_native_conflict_details
    def op(x,y,start=0.,end=10.):return np.array([end-start,x,y,x,y,start,end,0.,2.])
    for a,b,robots,expected in ((op(2,3),op(1,0),(0,1),(True,False)),
        (op(.2,0),op(0,0),(0,1),(True,True)),(op(0,0),op(.5,0),(0,1),(False,True)),
        (op(0,0),op(1,0),(0,1),(False,False)),(op(2,3),op(1,0),(0,2),(False,False)),
        (op(0,0),op(0,0,11.,20.),(0,1),(False,False))):
        flags=_native_conflict_details(a,b,*robots,.5,.5,1.e-10)
        assert flags[:2]==expected
        assert _numeric_conflict(a,b,*robots,.5,.5,1.e-10)==any(expected)


def test_deadlock_diagnostic_priority_arrays_preserve_values_and_actual_branches():
    import numpy as np
    from mrta_baselines.wag_vns import _priority_arrays,NATIVE_DIAGNOSTIC_FIELDS
    routes=[np.array([i],np.int64) for i in range(4)];bits=[np.zeros(1,np.int64) for _ in range(4)]
    base=np.array([[[1.,9.],[2.,9.]],[[10.,9.],[11.,9.]],[[1.,2.],[2.,2.]],[[18.,2.],[19.,2.]]])
    cases=[('FEASIBLE',base.copy(),0)]
    order=base.copy();order[0,:,0]+=12.;cases.append(('ORDER',order,1))
    both=base.copy();both[0]=[[10.,9.],[11.,9.]];both[1]=[[10.2,9.],[11.2,9.]];cases.append(('BOTH',both,1))
    tcp=base.copy();tcp[0]=[[1.,9.],[2.,9.]];tcp[1]=[[1.5,9.],[2.5,9.]];cases.append(('TCP',tcp,1))
    initial=base.copy();initial[0]=[[1.,6.4],[2.,6.4]];initial[2]=[[1.,6.1],[2.,6.1]];cases.append(('CROSS_INITIAL',initial,4))
    cross=base.copy();cross[0]=[[1.,6.4],[5.,6.4]];cross[2]=[[8.,6.1],[2.,6.1]];cases.append(('CROSS_WELD',cross,5))
    wait=base.copy();wait[0]=[[1.,6.4],[9.,6.4]];wait[1]=[[10.,6.4],[2.,6.4]];wait[2]=[[8.,6.1],[10.,6.1]]
    cases.append(('CROSS_WAIT',wait,5))
    follow=base.copy();follow[0]=[[0.,9.],[2.,9.]];follow[1]=[[1.,9.],[-1.,9.]]
    cases.append(('BOTH_PRIORITIES',follow,2))
    for label,points,stage in cases:
        args=(routes,np.zeros((4,4,2,2)),np.full(4,100.),points,np.array([.2,20.,30.,.5,.5,1.e-10]),bits)
        plain=_priority_arrays(*args);trace=np.empty((8,len(NATIVE_DIAGNOSTIC_FIELDS)))
        observed=_priority_arrays(*args,diagnostic=trace)
        assert plain[0]==observed[0],label
        assert all(np.array_equal(a,b) for a,b in zip(plain[1],observed[1])),label
        assert all(np.array_equal(a,b) for a,b in zip(plain[2],observed[2])),label
        assert np.array_equal(plain[3],observed[3]),label
        assert trace[0,2]==stage,(label,trace[0,:4])
        if label in ('ORDER','BOTH','TCP','BOTH_PRIORITIES'):
            assert trace[0,0]==-1 and trace[0,1]==0,label
        if label=='FEASIBLE':assert trace[3,0]==trace[6,0]==0
        if label=='ORDER':assert tuple(trace[1,2:4])==(1.,0.)
        if label=='BOTH':assert tuple(trace[1,2:4])==(1.,1.)
        if label=='TCP':assert tuple(trace[1,2:4])==(0.,1.)
        if label=='CROSS_WAIT':
            assert 4. in trace[7,6:8] and trace[7,3]==1.
            assert trace[7,14]<=trace[7,16]<=trace[7,15]
        if label=='BOTH_PRIORITIES':assert trace[2,0]==trace[3,0]==-1


def test_deadlock_diagnostic_follow_wait_flags_and_current_move_are_separate():
    import numpy as np
    from mrta_baselines.wag_vns import _numeric_follow,NATIVE_DIAGNOSTIC_FIELDS
    for label,y,fixed_end,start,end,expected in (
        ('ORDER',3.,2.,1.,-1.,(1.,0.)),('BOTH',0.,2.,1.,-1.,(1.,1.)),
        ('TCP',0.,0.,.5,.6,(0.,1.))):
        fixed=np.array([[10.,0.,0.,fixed_end,0.,0.,10.,1.,2.]])
        following=np.array([[10.,start,y,end,y,0.,10.,2.,0.]])
        a=_numeric_follow(fixed,following,0,1,.5,.5,1.e-10)
        trace=np.full(len(NATIVE_DIAGNOSTIC_FIELDS),np.nan)
        b=_numeric_follow(fixed,following,0,1,.5,.5,1.e-10,diagnostic=trace)
        assert a[1]==b[1]==np.inf and np.array_equal(a[0],b[0]),label
        assert trace[1]==3 and tuple(trace[2:4])==expected,(label,trace)
        assert trace[6]==4 and trace[26]==0 and trace[7]==2,label
        assert trace[12]==0 and trace[13]>0 and trace[10]<=trace[11],label


def test_native_wait_contributes_to_each_robot_completion():
    import pytest
    from mrta_reference.scheduler import native_schedule
    from mrta_reference.model import OperationKind
    config=ScientificConfig(weld_speed=1.,empty_speed=100.,t_pre=1.,t_post=1.)
    parents=(ParentWeld('a',(1.,9.),(2.,9.)),ParentWeld('b',(17.,9.),(18.,9.)),
             ParentWeld('c',(14.,9.),(20.,9.)))
    solution=canonicalize(parents,tuple(SplitPattern(p.parent_id,SplitKind.WHOLE) for p in parents),
                          {0:('a::whole','b::whole'),1:('c::whole',)},config)
    result=native_schedule(solution,config,orientations={0:(0,0),1:(0,)})
    assert result.feasible and result.waiting_time>0
    for robot in range(4):
        owned=[op for op in result.operations if op.robot_id==robot]
        assert result.robot_completion[robot]==pytest.approx(max((op.end_time for op in owned),default=0.))
        assert result.robot_completion[robot]==pytest.approx(sum(op.duration for op in owned))
    assert result.cmax==max(result.robot_completion)
    assert result.waiting_time==sum(op.duration for op in result.operations if op.kind is OperationKind.WAIT)


def test_native_distinguishes_numeric_failure_from_structural_infeasibility(monkeypatch):
    from mrta_reference import scheduler
    from mrta_reference.model import ScheduleStatus
    from mrta_baselines import wag_vns
    import numpy as np
    config,_,solution=_native_four_task_fixture()
    result=scheduler.native_schedule(solution,config,orientations={0:(2,)})
    assert result.status is ScheduleStatus.INFEASIBLE and result.cmax is None
    def broken(*a,**k):
        return float('nan'),[np.zeros(1,dtype=np.int64) for _ in range(4)],[],np.zeros(4)
    monkeypatch.setattr(wag_vns,'_priority_arrays',broken)
    result=scheduler.native_schedule(solution,config,orientations={r:(0,) for r in range(4)})
    assert result.status is ScheduleStatus.NUMERIC_FAILURE and result.cmax is None


def test_fixed_baseline_entries_reuse_native_schedule_without_final_evaluation(monkeypatch):
    import importlib
    import json
    from pathlib import Path
    from types import SimpleNamespace
    from mrta_reference.scheduler import native_schedule
    from mrta_reference.model import ScheduleStatus
    from mrta_baselines import wag_vns
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts'))
    runner=importlib.import_module('run_fixed_taskset_experiment')
    config,taskset,solution=_native_four_task_fixture()
    schedule=native_schedule(solution,config,orientations={r:(0,) for r in range(4)})
    def forbidden(*a,**k):raise AssertionError('baseline entry repeated native evaluation')
    monkeypatch.setattr(wag_vns,'_priority_arrays',forbidden)
    for method,attr,budget in [('wag_vns','run_adapted_wag_vns',500),('hga','run_adapted_hga',200000)]:
        def fake(parents,config,settings,**kwargs):
            assert kwargs['certify'] is False and kwargs['candidate_evaluator'] is runner.priority_schedule
            if method=='hga':assert settings.vnd_objective=='ROUTE_CYCLE'
            return SimpleNamespace(schedule=schedule,solution=solution,directions=schedule.directions,
                iterations=budget,termination_reason='ITERATION_LIMIT',reference_calls=1,
                status=ScheduleStatus.FEASIBLE,accounting={},diagnostics=(),actual_runtime=.01,
                initialization_time=.005,search_time=.005,initial_reference_calls=1)
        monkeypatch.setattr(runner,attr,fake)
        row=runner.baseline_job((method,'train','toy',taskset,17))
        detail=json.loads(row['diagnostic'])
        assert row['status']=='FEASIBLE' and row['cmax_s']==schedule.cmax
        assert row['coordination_calls']==1 and detail['final_scheduler_extra_calls']==0
        assert detail['final_schedule_reused']


def test_common_baseline_path_uses_formal_scope_direction_and_certifier():
    config, parents, solution = _solution()
    evaluator = CommonBaselineEvaluator(
        parents, config, FORMAL_SCOPE_V1_1, time_limit=2.0, checkpoints=(0.0, 2.0)
    )
    candidate = evaluator.evaluate(solution, source="FIXTURE")
    assert candidate.status is BaselineStatus.COMPLETED
    assert candidate.schedule is not None
    assert candidate.schedule.scope_id == FORMAL_SCOPE_V1_1.scope_id
    assert candidate.schedule.scope_hash == FORMAL_SCOPE_V1_1.scope_hash
    assert candidate.certification is not None and candidate.certification.certified
    assert evaluator.accounting.reference_calls == 1
    assert evaluator.accounting.certifier_calls == 1


def test_precomputed_native_schedule_preserves_metrics_and_avoids_second_call():
    from mrta_baselines.wag_vns import priority_schedule
    config, parents, solution = _solution()
    schedule = priority_schedule(solution, config)
    ordinary = CommonBaselineEvaluator(parents, config, FORMAL_SCOPE_V1_1, time_limit=10.,
                                       certify=False, candidate_evaluator=priority_schedule)
    expected = ordinary.evaluate(solution, source='ORDINARY')
    def forbidden(*args):
        raise AssertionError('duplicate native scheduling')
    reused = CommonBaselineEvaluator(parents, config, FORMAL_SCOPE_V1_1, time_limit=10.,
                                     certify=False, candidate_evaluator=forbidden)
    actual = reused.evaluate(solution, source='REUSED', native_schedule=schedule)
    assert actual.schedule == expected.schedule
    assert actual.directions == expected.directions
    assert actual.metrics == expected.metrics
    assert reused.accounting.reference_calls == 0
    assert reused.best is actual


def test_checkpoint_semantics_do_not_backfill_late_feasible_solution():
    config, parents, _ = _solution()
    evaluator = CommonBaselineEvaluator(
        parents, config, FORMAL_SCOPE_V1_1, time_limit=30.0, checkpoints=(5.0, 30.0, 60.0)
    )
    evaluator.best_events.extend(
        (BaselineBestEvent(6.0, 100.0, "LATE"), BaselineBestEvent(20.0, 90.0, "BETTER"))
    )
    assert evaluator.checkpoint_values() == {5.0: None, 30.0: 90.0, 60.0: None}


def test_native_cache_distinguishes_explicit_directions_on_the_same_order():
    from mrta_baselines.wag_vns import priority_schedule
    config = ScientificConfig()
    parents = (ParentWeld('a', (1., 9.), (2., 9.)), ParentWeld('b', (5., 9.), (6., 9.)))
    patterns = tuple(SplitPattern(p.parent_id, SplitKind.WHOLE) for p in parents)
    solution = canonicalize(parents, patterns, (Route(0, ('a::whole', 'b::whole')),
                            Route(1, ()), Route(2, ()), Route(3, ())), config)
    a = priority_schedule(solution, config, ((0, 0), (), (), ()))
    b = priority_schedule(solution, config, ((1, 0), (), (), ()))
    assert a.feasible and b.feasible and a.cmax != b.cmax
    def forbidden(*args):
        raise AssertionError('precomputed explicit scores must not be recomputed')
    evaluator = CommonBaselineEvaluator(parents, config, FORMAL_SCOPE_V1_1, time_limit=10.,
                                         certify=False, candidate_evaluator=forbidden)
    first = evaluator.evaluate(solution, source='A', native_schedule=a)
    second = evaluator.evaluate(solution, source='B', native_schedule=b)
    again = evaluator.evaluate(solution, source='A_AGAIN', native_schedule=a)
    assert first.schedule == again.schedule == a
    assert second.schedule == b and second.directions != first.directions
    assert evaluator.accounting.reference_calls == 0


def test_experiment_can_use_coordination_without_certifier(monkeypatch):
    import mrta_baselines.common as common
    config, parents, solution = _solution()
    def forbidden(*args, **kwargs):
        raise AssertionError('experiment must not call certify_schedule')
    monkeypatch.setattr(common, 'certify_schedule', forbidden)
    evaluator = CommonBaselineEvaluator(parents, config, FORMAL_SCOPE_V1_1,
                                        time_limit=2., certify=False)
    result = evaluator.evaluate(solution, source='NATIVE_ONLY')
    assert result.status is BaselineStatus.COMPLETED
    assert result.schedule.feasible and result.certification is None
    assert evaluator.accounting.reference_calls == 1
    assert evaluator.accounting.certifier_calls == 0
    assert evaluator.timely_best == result


def test_baseline_keeps_timely_solution_when_late_candidate_updates_native_best():
    from dataclasses import replace

    config, parents, solution = _solution()
    evaluator = CommonBaselineEvaluator(parents, config, FORMAL_SCOPE_V1_1, time_limit=30.0)
    candidate = evaluator.evaluate(solution, source="TIMELY")
    assert candidate.metrics is not None
    late = replace(candidate, completed_at=31.0, source="LATE",
                   metrics=replace(candidate.metrics, cmax=candidate.metrics.cmax - 1.0))
    evaluator._record_best(late)
    result = evaluator.finish(method_id="FIXTURE", method_config_hash="fixture",
                              iterations=1, initialization_time=0.0)
    assert result.best_source == "LATE"
    assert result.timely_best == candidate


def test_failure_has_no_penalty_cmax_and_is_separately_classified():
    config, parents, _ = _solution()
    evaluator = CommonBaselineEvaluator(
        parents, config, FORMAL_SCOPE_V1_1, time_limit=1.0
    )
    evaluator.reject_construction("fixture rejection")
    result = evaluator.finish(
        method_id="FIXTURE",
        method_config_hash="fixture",
        iterations=0,
        initialization_time=0.0,
    )
    assert result.status is BaselineStatus.INITIALIZATION_FAILED
    assert result.metrics is None
    assert result.solution is None
    assert result.termination_reason == "COMPLETED_OTHER"


def test_initial_solution_telemetry_hash_is_canonical_deterministic_and_source_free():
    config, _, solution = _solution()
    directions = ((0,), (), (0,), ())
    first = solution_telemetry(solution, directions, config)
    second = solution_telemetry(solution, directions, config)
    assert first == second
    assert first["initial_solution_hash"] == solution.canonical_hash
    assert first["initial_robot_block_counts"] == [1, 0, 1, 0]
    assert len(first["initial_route_hashes"]) == 4


def test_zr_observer_same_result_and_candidate_replay():
    from dataclasses import asdict
    from mrta_reference.scheduler import NativeReferenceEvaluator
    from mrta_reference.scope import FORMAL_SCOPE_V2
    config, parents, solution = _solution()
    expected = NativeReferenceEvaluator(FORMAL_SCOPE_V2)(solution, config)
    for level in (0, 1, 2):
        with ReferenceTrace("FIXTURE", level) as trace:
            evaluator = CommonBaselineEvaluator(parents, config, FORMAL_SCOPE_V2, time_limit=2.0)
            candidate = evaluator.evaluate(solution, source="FIXTURE_SOURCE")
        assert asdict(candidate.schedule) == asdict(expected)
        if level:
            row = trace.serialize({"instance_id": "fixture", "instance_geometry_hash": "fixture", "tier": "SMALL"})[0]
            assert row["scheduler_duration"] > 0
            assert row["certified"] is True
            assert row["candidate_source"] == "FIXTURE_SOURCE"
            assert row["native_evaluation_time"] == row["scheduler_duration"]
            recovered, cfg, directions = reconstruct(row["replay"])
            assert recovered.canonical_hash == solution.canonical_hash
            assert cfg.scientific_hash == config.scientific_hash
            assert tuple(directions.values()) == expected.directions
        else:
            assert trace.rows == []

def test_zr_observer_exception_explicitly_fails_closed_and_restores():
    import pytest
    from mrta_reference.scheduler import NativeReferenceEvaluator
    original = NativeReferenceEvaluator.__call__
    config, _, solution = _solution()
    def fail(row):
        raise RuntimeError("observer sink failed")
    with pytest.raises(RuntimeError, match="observer sink failed"):
        with ReferenceTrace("FIXTURE", sink=fail):
            NativeReferenceEvaluator(FORMAL_SCOPE_V1_1)(solution, config)
    assert NativeReferenceEvaluator.__call__ is original


import time,traceback,json,hashlib
from functools import wraps
from dataclasses import asdict
from mrta_reference import scheduler
from mrta_reference.model import ParentWeld,Route,SplitPattern,SplitKind,Rail,ScientificConfig,ScheduleStatus
from mrta_reference.scope import FORMAL_SCOPE_V2
from mrta_reference.solution import canonicalize
def digest(v): return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def payload(solution, config, directions):
    return {"parents": [asdict(p) for p in solution.parents], "patterns": [asdict(p) for p in solution.patterns],
            "routes": [asdict(r) for r in solution.routes], "revision": solution.revision,
            "directions": directions, "scientific_config": asdict(config), "scope_id": FORMAL_SCOPE_V2.scope_id,
            "scope_hash": FORMAL_SCOPE_V2.scope_hash}

def reconstruct(data):
    if data["scope_hash"] != FORMAL_SCOPE_V2.scope_hash:
        raise ValueError("replay scope differs")
    config = ScientificConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in data["scientific_config"].items()})
    parents = tuple(ParentWeld(p["parent_id"], tuple(p["start"]), tuple(p["end"])) for p in data["parents"])
    patterns = tuple(SplitPattern(p["parent_id"], SplitKind(p["kind"]), p["t"], p["point_id"], p["mandatory"], None if p["rail"] is None else Rail(p["rail"])) for p in data["patterns"])
    routes = tuple(Route(r["robot_id"], tuple(r["block_ids"])) for r in data["routes"])
    solution = canonicalize(parents, patterns, routes, config, revision=data["revision"], scope=FORMAL_SCOPE_V2)
    return solution, config, {r: tuple(v) for r, v in enumerate(data["directions"])}

class ReferenceTrace:
    """Observe native calls and existing certification without replaying dispatch."""
    def __init__(self, method, level=1, sink=None):
        if level not in (0,1,2):raise ValueError('telemetry level must be 0,1 or 2')
        self.method,self.level,self.sink=method,level,sink
        self.rows,self.errors,self.patches=[],[],[]
        self.source='NATIVE_REFERENCE'

    def patch(self,obj,name,replacement):
        self.patches.append((obj,name,getattr(obj,name)))
        setattr(obj,name,replacement)

    def __enter__(self):
        if self.level==0:return self
        original=scheduler.NativeReferenceEvaluator.__call__
        @wraps(original)
        def reference(evaluator,solution,config,*,orientations=None):
            started=time.perf_counter()
            result=original(evaluator,solution,config,orientations=orientations)
            duration=time.perf_counter()-started
            row=dict(reference_call_index=len(self.rows)+1,method_id=self.method,
                candidate_source=self.source,scheduler_duration=duration,native_evaluation_time=duration,
                schedule_status=result.status.value,Cmax=result.cmax,certified=None,certification_errors=[],
                _solution=solution,_config=config,_schedule=result)
            self.rows.append(row)
            if self.sink is not None:self.sink(row)
            return result
        self.patch(scheduler.NativeReferenceEvaluator,'__call__',reference)
        original_evaluate=CommonBaselineEvaluator.evaluate
        @wraps(original_evaluate)
        def evaluate(evaluator,solution,*args,**kwargs):
            previous=self.source;self.source=kwargs.get('source','NATIVE_REFERENCE')
            before=len(self.rows)
            try:result=original_evaluate(evaluator,solution,*args,**kwargs)
            finally:self.source=previous
            if len(self.rows)>before:
                self.rows[-1]['certified']=bool(result.certification and result.certification.certified)
            return result
        self.patch(CommonBaselineEvaluator,'evaluate',evaluate)
        return self

    def __exit__(self,*exc):
        for obj,name,original in reversed(self.patches):setattr(obj,name,original)

    def serialize(self, entry):
        rows = []
        for raw in self.rows:
            row = {k: v for k, v in raw.items() if not k.startswith("_")}
            solution, config, schedule = raw["_solution"], raw["_config"], raw["_schedule"]
            if schedule.scope_hash != FORMAL_SCOPE_V2.scope_hash:
                raise ValueError("ZR replay artifacts require the frozen V2 scope")
            directions = schedule.directions
            row.update({"instance_id": entry["instance_id"], "instance_geometry_hash": entry["instance_geometry_hash"],
                "N": len(solution.parents), "tier": entry["tier"], "block_count": sum(len(r.block_ids) for r in solution.routes),
                "solution_canonical_hash": solution.canonical_hash, "direction_hash": digest(directions),
                "robot_route_lengths": [len(r.block_ids) for r in solution.routes],
                "WHOLE_count": sum(p.kind is SplitKind.WHOLE for p in solution.patterns),
                "X_count": sum(p.kind is SplitKind.X_SPLIT for p in solution.patterns),
                "Y_count": sum(p.kind is SplitKind.Y_SPLIT for p in solution.patterns),
                "replay": payload(solution, config, directions), "level": self.level})
            # Ordinary compound primary key from the requested identities; no
            # extra hash/contract is needed to identify a unique reference call.
            row["call_identity"] = ":".join((entry["instance_geometry_hash"], row["solution_canonical_hash"], row["direction_hash"]))
            if row["certified"] is None and not schedule.feasible:
                row["certified"] = False
            rows.append(json.loads(json.dumps(row)))
        return rows

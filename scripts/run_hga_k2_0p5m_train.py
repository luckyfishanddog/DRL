"""HGA-K2 0.5m teachers, persisted labels, GAT depth training and independent validation."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
import signal
from statistics import mean, median
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
sys.dont_write_bytecode=True
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["MRTA_SCIENCE_VERSION"]="tcp_event_v1"
for _name in ("NUMBA_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"

import run_hga_tcp_candidate_cap_2_validation_100 as base
import run_fixed_taskset_experiment as experiment
import mrta_baselines.hga as hga

CONFIG,SCOPE,SETTINGS,SEED=base.CONFIG,base.SCOPE,base.K2_SETTINGS,base.SEED
TRAINING_SEED=20261126
TRAIN=ROOT/"data/weld_layout/scale1000_0p5m/train.jsonl"
RESULTS=ROOT/"results/tcp_event_v1/hga_k2_0p5m_teachers"
LABELS=ROOT/"data/gnn_rule_guided/hga_k2_0p5m"
MODEL=ROOT/"models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m.pt"
SUMMARY=RESULTS/"summary.md"
VALIDATION=TRAIN.with_name("validation.jsonl")
VALIDATION_RESULTS=ROOT/"results/tcp_event_v1/hga_k2_0p5m_validation"
LABEL_BATCH=40
LIMIT=100000000
TEACHER_FIELDS=("layout_id","geometry_seed","atomic_task_count","spacing_m","teacher",
    "init_mode","seed","parameters","scientific_configuration","scientific_parameters",
    "evaluation_policy","scope_id","status","iterations","termination_reason","runtime_s",
    "initialization_runtime_s","search_runtime_s","initialization_feasible","final_feasible",
    "terminal_failure_reason","native_cmax_s","solution","route_available","route_missing_reason",
    "reference_calls","vnd_native_candidate_evaluations","tcp_gi_candidate_evaluations",
    "tcp_diagnostics","runtime_environment","worker_peak_rss_mb","error")
EPOCH_FIELDS=("epoch","train_loss","train_feasibility_loss","train_rank_loss","held_train_loss",
    "held_feasibility_loss","held_rank_loss","held_feasibility_accuracy","held_precision",
    "held_recall","held_f1","held_pair_accuracy","held_label_count","held_pair_count","max_gradient_norm")
DEPTH_FIELDS=("gat_layers","best_epoch","train_loss","held_train_loss","held_feasibility_accuracy",
    "held_precision","held_recall","held_f1","held_pair_accuracy","training_s","origin")
VALIDATION_FIELDS=("method","gat_layers","split","layout_id","geometry_seed","spacing_m","atomic_task_count",
    "seed","status","iterations","termination_reason","runtime_s","initialization_runtime_s","search_runtime_s",
    "native_cmax_s","terminal_failure_reason","reference_calls","vnd_native_candidate_evaluations",
    "native_evaluations","selected_epoch","parameters","scientific_configuration","scientific_parameters",
    "evaluation_policy","scope_id","runtime_environment","worker_peak_rss_mb","error")


def load_inputs(path=TRAIN,expected_count=3000):
    rows=[json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if len(rows)!=expected_count or len({row["layout_id"] for row in rows})!=expected_count:
        raise ValueError(f"{path.name}: expected {expected_count} distinct layouts")
    items=[]
    for raw in rows:
        base.check_spacing(raw,.5)
        parents=tuple(base.ParentWeld(p["parent_id"],tuple(p["start"]),tuple(p["end"])) for p in raw["parents"])
        taskset=base.generate_taskset(parents,CONFIG)
        items.append(dict(name=raw["layout_id"],geometry_seed=raw["geometry_seed"],
            atoms=len(taskset.tasks),taskset=taskset))
    return sorted(items,key=lambda item:item["name"])


def old_route_audit(items):
    by_name={item["name"]:item for item in items}
    path=ROOT/"results/tcp_event_v1/hga_k2_spacing_0p5_250/layout_selection.csv"
    if not path.exists():
        return dict(selected=0,matched=0,missing_route_ids=[])
    selected=read_csv(path);missing=[]
    for row in selected:
        item=by_name.get(row["layout_id"])
        if item is None or int(row["geometry_seed"])!=item["geometry_seed"] or int(row["atomic_task_count"])!=item["atoms"]:
            raise ValueError("old 250-layout cohort does not match the new TRAIN")
        missing.append(row["layout_id"])
    # The audited old comparison CSV has no solution column. The user explicitly
    # authorized recomputing old K2 layouts whose full routes were not saved.
    return dict(selected=len(selected),matched=len(selected),missing_route_ids=missing,
                missing_route_recomputation_authorized=True)


def read_csv(path):
    import csv
    csv.field_size_limit(LIMIT)
    return list(csv.DictReader(io.StringIO(base.complete_lines(path))))


def teacher_paths():
    return experiment.result_paths("teachers",RESULTS)


def valid_teacher(row,item):
    try:
        if (row["teacher"]!="HGA-K2" or row["init_mode"]!="original" or int(row["seed"])!=SEED
            or row["layout_id"]!=item["name"] or int(row["geometry_seed"])!=item["geometry_seed"]
            or int(row["atomic_task_count"])!=item["atoms"] or float(row["spacing_m"])!=.5
            or not base.matching_parameters(row["parameters"],SETTINGS)
            or row["scientific_configuration"]!=CONFIG.configuration_id
            or json.loads(row["scientific_parameters"])!=CONFIG.scientific_mapping()
            or row["scope_id"]!=SCOPE.scope_id or row["evaluation_policy"]!=SCOPE.reference_scheduler_policy_id
            or int(row["iterations"])!=200000 or row["termination_reason"]!="ITERATION_LIMIT"
            or row["status"] not in ("FEASIBLE","DEADLOCK","INFEASIBLE","NUMERIC_FAILURE","NO_FEASIBLE_AFTER_FULL_BUDGET")
            or row["error"] or int(row["tcp_gi_candidate_evaluations"])!=0):
            return False
        feasible=int(row["final_feasible"])
        if feasible!=int(row["status"]=="FEASIBLE"):
            return False
        if feasible and (not math.isfinite(float(row["native_cmax_s"])) or float(row["native_cmax_s"])<=0):
            return False
        if not feasible and row["native_cmax_s"]:
            return False
        if int(row["route_available"]):
            payload=json.loads(row["solution"])
            if (len(payload["routes"])!=4 or len(payload["directions"])!=4
                or any(len(route)!=len(bits) or any(bit not in (0,1) for bit in bits)
                       for route,bits in zip(payload["routes"],payload["directions"]))):
                return False
            if set(payload["assignments"])!={task.task_id for task in item["taskset"].tasks}:
                return False
            experiment.restore_solution(item["taskset"],row)  # coverage only, no scheduling
        return True
    except (KeyError,ValueError,TypeError,IndexError,OverflowError):
        return False


def read_teachers(items):
    by_name={item["name"]:item for item in items}
    complete={}
    for path in teacher_paths():
        for row in read_csv(path):
            item=by_name.get(row.get("layout_id"))
            if item is not None and valid_teacher(row,item):
                complete[row["layout_id"]]=row
    return complete


def teacher_row(item):
    return dict.fromkeys(TEACHER_FIELDS,"") | dict(layout_id=item["name"],
        geometry_seed=item["geometry_seed"],atomic_task_count=item["atoms"],spacing_m=.5,
        teacher="HGA-K2",init_mode="original",seed=SEED,parameters=base.json_text(asdict(SETTINGS)),
        scientific_configuration=CONFIG.configuration_id,
        scientific_parameters=base.json_text(CONFIG.scientific_mapping()),
        evaluation_policy=SCOPE.reference_scheduler_policy_id,scope_id=SCOPE.scope_id,
        status="ERROR",iterations=0,termination_reason="ERROR",route_available=0)


def teacher_job(item,environment):
    row=teacher_row(item);started=time.perf_counter()
    try:
        if hga._FIXED_INITIALIZATION_SHORTEST:
            raise ValueError("HGA-K2 teacher requires the unchanged shortest=False initialization")
        with open(os.devnull,"w") as sink,redirect_stdout(sink):
            result=base.run_adapted_hga(item["taskset"].parents,CONFIG,SETTINGS,seed=SEED,
                time_limit=math.inf,scope=SCOPE,checkpoints=(),certify=False,
                candidate_evaluator=base.priority_schedule,fixed_taskset=item["taskset"],
                init_mode="original",initialization_only=False)
        if (result.certifier_calls or result.accounting["tcp_gi_candidate_evaluations"]
            or result.accounting["vnd_native_candidate_evaluations"]>2*result.accounting["vnd_unique_calls"]):
            raise RuntimeError("teacher used an unexpected initialization, certifier, or VND TCP budget")
        feasible=bool(result.schedule is not None and result.schedule.feasible)
        terminal=result.tcp_diagnostics.get("terminal_failure") or {}
        reason="" if feasible else terminal.get("reason") or "unknown"
        status="FEASIBLE" if feasible else "DEADLOCK" if reason=="dispatch_deadlock" else \
               "INFEASIBLE" if reason=="initial_tcp_conflict" else "NO_FEASIBLE_AFTER_FULL_BUDGET"
        payload=experiment.solution_record(result.solution,result.directions,CONFIG)
        diag={phase:result.tcp_diagnostics[phase] for phase in base.PHASES}
        diag["terminal_failure_reason"]=reason
        row.update(status=status,iterations=result.iterations,termination_reason=result.termination_reason,
            runtime_s=result.actual_runtime,initialization_runtime_s=result.initialization_time,
            search_runtime_s=result.search_time,initialization_feasible=int(result.tcp_diagnostics["initialization_feasible"]),
            final_feasible=int(feasible),terminal_failure_reason=reason,
            native_cmax_s=result.schedule.cmax if feasible else "",
            solution=base.json_text(payload) if payload is not None else "",
            route_available=int(payload is not None),route_missing_reason="" if payload is not None else "no_complete_route_returned",
            reference_calls=result.reference_calls,
            vnd_native_candidate_evaluations=result.accounting["vnd_native_candidate_evaluations"],
            tcp_gi_candidate_evaluations=result.accounting["tcp_gi_candidate_evaluations"],
            tcp_diagnostics=base.json_text(diag),runtime_environment=base.json_text(environment))
        if not valid_teacher(row,item):
            row.update(status="INCOMPLETE",error="not a complete prescribed teacher result")
    except Exception as error:
        row.update(status="ERROR",error=repr(error),runtime_s=time.perf_counter()-started)
    row["worker_peak_rss_mb"]=base.peak_working_set_mb()
    return row


def teachers_stage(items,workers):
    complete=read_teachers(items)
    pending=iter(item for item in items if item["name"] not in complete)
    environment=base.resource_info(workers)
    peak=max((float(row["worker_peak_rss_mb"]) for row in complete.values() if row.get("worker_peak_rss_mb")),default=None)
    chosen=base.worker_count(environment,peak);limit=chosen;active={};stopping=False
    print("K2_TEACHERS_START",base.json_text(dict(completed=len(complete),workers=chosen,environment=environment)),flush=True)
    pool=ProcessPoolExecutor(max_workers=chosen,initializer=base.worker_init)
    try:
        exhausted=False
        while not exhausted or active:
            try:
                while not exhausted and len(active)<chosen:
                    item=next(pending,None)
                    if item is None:exhausted=True;break
                    active[pool.submit(teacher_job,item,dict(environment,workers_at_submission=chosen))]=item
                if not active:break
                ready,_=wait(active,timeout=30.,return_when=FIRST_COMPLETED)
                if not ready:print("K2_TEACHERS_WAIT",len(complete),"/",len(items),flush=True)
                for future in ready:
                    item=active[future]
                    try:row=future.result()
                    except Exception as error:row=teacher_row(item);row["error"]=repr(error)
                    experiment.append_row("teachers",row,directory=RESULTS,fieldnames=TEACHER_FIELDS,allow_shards=True)
                    active.pop(future)
                    if valid_teacher(row,item):complete[item["name"]]=row
                    if row.get("worker_peak_rss_mb"):
                        peak=max(peak or 0.,float(row["worker_peak_rss_mb"]))
                        chosen=min(limit,base.worker_count(environment,peak))
                    print("K2_TEACHER_SAVED",item["name"],row["status"],len(complete),"/",len(items),flush=True)
            except KeyboardInterrupt:
                stopping=True;exhausted=True
                for future in list(active):
                    if future.cancel():active.pop(future)
                print("K2_TEACHERS_STOP: saving in-flight results",flush=True)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        write_summary(items,complete)
    if stopping:return False
    if len(complete)!=len(items):
        raise RuntimeError("incomplete/ERROR teacher results remain; inspect and resume")
    return True


def learning_modules():
    import run_gnn_vns_br as training
    import mrta_search.gnn_vns_br as search
    return training,search


def label_worker_init():
    base.worker_init()
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def label_job(job):
    item,row,normalization,seed=job
    training,search=learning_modules()
    examples,stats=training.build_k2_supervision(item["name"],item["taskset"],row,
        seed=seed,normalization=search.FeatureConfig(**normalization),settings=search.BRConfig())
    return dict(layout_id=item["name"],geometry_seed=item["geometry_seed"],atomic_task_count=item["atoms"],
        examples=training.pack_k2_examples(examples),stats=stats,
        worker_peak_rss_mb=base.peak_working_set_mb())


def stored_record(record):
    import numpy as np
    import torch
    stored=dict(record);examples=[]
    for name,graph,pairs,labels,truth in record["examples"]:
        values={key:torch.from_numpy(value) if isinstance(value,np.ndarray) else
                asdict(value) if key=="normalization" else value for key,value in graph.items()}
        examples.append(dict(layout_id=name,graph=values,pairs=torch.from_numpy(pairs),
            feasibility_labels=torch.from_numpy(labels),outcomes=truth))
    stored["examples"]=examples
    return stored


def label_batches(items):
    return [(LABELS/f"labels_{index//LABEL_BATCH+1:03d}.pt",items[index:index+LABEL_BATCH])
            for index in range(0,len(items),LABEL_BATCH)]


def read_label_batch(path,batch,normalization):
    import torch
    if not path.exists():return None
    try:
        data=torch.load(path,map_location="cpu",weights_only=True)
    except Exception as error:
        print("K2_INCOMPLETE_LABEL_SHARD",str(path),type(error).__name__,flush=True)
        return None
    if (data.get("teacher")!="HGA-K2" or data["layout_ids"]!=[item["name"] for item in batch]
        or data["teacher_parameters"]!=asdict(SETTINGS) or data["training_seed"]!=TRAINING_SEED
        or data["normalization"]!=normalization or data["candidate_settings"]!=asdict(learning_modules()[1].BRConfig())):
        raise ValueError("saved label shard has a different cohort or training recipe")
    if ([record["layout_id"] for record in data["records"]]!=data["layout_ids"]
        or any(int(record["geometry_seed"])!=item["geometry_seed"] or int(record["atomic_task_count"])!=item["atoms"]
               for record,item in zip(data["records"],batch))):
        raise ValueError("saved label records differ from the original input layouts")
    return data


def labels_stage(items,workers):
    training,search=learning_modules()
    complete=read_teachers(items)
    if len(complete)!=len(items):
        raise ValueError("all 3000 teacher runs must finish before label generation")
    missing_positive=[name for name,row in complete.items() if int(row["final_feasible"]) and not int(row["route_available"])]
    if missing_positive:
        raise ValueError(f"FEASIBLE teachers have missing routes; no labels started: {missing_positive}")
    normalization=asdict(training.fit_training_normalization(tasksets=[(i["name"],i["taskset"]) for i in items]))
    environment=base.resource_info(workers)
    peak=None;chosen=base.worker_count(environment);limit=chosen;stopping=False
    seeds={item["name"]:TRAINING_SEED+index for index,item in enumerate(items)}
    pool=ProcessPoolExecutor(max_workers=chosen,initializer=label_worker_init)
    LABELS.mkdir(parents=True,exist_ok=True)
    try:
        for path,batch in label_batches(items):
            if read_label_batch(path,batch,normalization) is not None:
                print("K2_LABEL_BATCH_REUSED",path.name,flush=True);continue
            pending=iter(batch);active={};records={};exhausted=False;batch_peak_active=0
            while not exhausted or active:
                try:
                    while not exhausted and len(active)<chosen:
                        item=next(pending,None)
                        if item is None:exhausted=True;break
                        job=(item,complete[item["name"]],normalization,seeds[item["name"]])
                        active[pool.submit(label_job,job)]=item
                    batch_peak_active=max(batch_peak_active,len(active))
                    if not active:break
                    ready,_=wait(active,timeout=30.,return_when=FIRST_COMPLETED)
                    if not ready:print("K2_LABEL_BATCH_WAIT",path.name,len(records),"/",len(batch),flush=True)
                    for future in ready:
                        item=active[future];record=future.result()
                        if record["layout_id"]!=item["name"]:raise RuntimeError("label worker returned another layout")
                        records[item["name"]]=stored_record(record);active.pop(future)
                        if record.get("worker_peak_rss_mb"):
                            peak=max(peak or 0.,record["worker_peak_rss_mb"])
                            chosen=min(limit,base.worker_count(environment,peak))
                except KeyboardInterrupt:
                    stopping=True
                    print("K2_LABEL_STOP: finishing and saving the current fixed batch",flush=True)
            if len(records)!=len(batch):raise RuntimeError("label batch is incomplete")
            import torch
            payload=dict(teacher="HGA-K2",layout_ids=[item["name"] for item in batch],
                records=[records[item["name"]] for item in batch],normalization=normalization,
                teacher_parameters=asdict(SETTINGS),candidate_settings=asdict(search.BRConfig()),
                training_seed=TRAINING_SEED,worker_count=batch_peak_active)
            data=io.BytesIO();torch.save(payload,data)
            if data.tell()>=LIMIT:raise ValueError("label batch exceeds 100MB; no oversized file written")
            path.write_bytes(data.getvalue())
            print("K2_LABEL_BATCH_SAVED",path.name,len(batch),path.stat().st_size,flush=True)
            if stopping:break
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
    return not stopping


def label_data(items):
    import torch
    training,search=learning_modules()
    normalization=asdict(training.fit_training_normalization(tasksets=[(i["name"],i["taskset"]) for i in items]))
    examples=[];records=[]
    for path,batch in label_batches(items):
        data=read_label_batch(path,batch,normalization)
        if data is None:raise ValueError(f"missing or incomplete label batch: {path}")
        records.extend(data["records"])
        for record in data["records"]:
            for example in record["examples"]:
                values=dict(example["graph"]);values["normalization"]=search.FeatureConfig(**values["normalization"])
                examples.append((example["layout_id"],search.LocalGraph(**values),example["pairs"],example["feasibility_labels"]))
    return examples,records,normalization


def train_stage(items,threads):
    import torch
    training,search=learning_modules()
    if MODEL.exists():
        model,checkpoint=training.load_model("scale1000",path=MODEL)
        if (checkpoint.get("teacher")!="HGA-K2" or checkpoint.get("teacher_parameters")!=asdict(SETTINGS)
            or checkpoint.get("dataset")!="scale1000_0p5m"
            or checkpoint.get("training",{}).get("epochs")!=24
            or checkpoint.get("training",{}).get("seed")!=TRAINING_SEED):
            raise ValueError("existing model belongs to another experiment and is preserved")
        print("K2_MODEL_REUSED",str(MODEL),flush=True);return checkpoint
    examples,records,normalization=label_data(items)
    allocation=base.resource_info(threads)
    thread_count=allocation["cpu_workers"]
    def epoch_saved(record):
        experiment.append_row("training",record,directory=RESULTS,fieldnames=EPOCH_FIELDS)
    started=time.perf_counter()
    with training._torch_threads(thread_count):
        model,learning=search.train_feasibility_ranker(examples,
            layout_ids=[item["name"] for item in items],seed=TRAINING_SEED,epochs=24,
            learning_rate=3.e-4,epoch_callback=epoch_saved)
    data_stats=Counter()
    missing=[]
    for record in records:
        for key in ("states","pairs","FEASIBLE","DEADLOCK","INFEASIBLE","NUMERIC_FAILURE","native_evaluations","structural_actions_masked"):
            data_stats[key]+=record["stats"].get(key,0)
        if not record["examples"]:missing.append(record["layout_id"])
    training_seconds=time.perf_counter()-started
    training_record=dict(epochs=24,seed=TRAINING_SEED,training_s=training_seconds,
        total_offline_s=training_seconds,offline_timing_scope="GNN training stage; persisted labels reused",
        training_threads=thread_count,data=dict(data_stats),layouts_without_labels=missing,
        validation_used_for_labels=False,test_used_for_labels=False)
    checkpoint=dict(teacher="HGA-K2",teacher_parameters=asdict(SETTINGS),dataset="scale1000_0p5m",
        training=training_record,gat_layers=2,with_feasibility=True,
        settings=asdict(search.BRConfig()),node_features=search.NODE_FEATURES,robot_features=search.ROBOT_FEATURES,
        edge_features=search.EDGE_FEATURES,edge_relations=search.EDGE_RELATIONS,
        action_features=search.ACTION_FEATURES,normalization=normalization,
        models={"full_gnn":model.state_dict()},learning={"full_gnn":learning})
    training._save_training_checkpoint(MODEL,checkpoint,model.state_dict(),examples[0][:3])
    restored,_=training.load_model("scale1000",path=MODEL)
    with torch.no_grad():
        scores,logits=restored.predictions(examples[0][1])
    if not torch.isfinite(scores).all() or not torch.isfinite(logits).all():
        raise RuntimeError("reloaded joint checkpoint produced nonfinite scores")
    return checkpoint


def write_summary(items,teachers=None,checkpoint=None):
    teachers=read_teachers(items) if teachers is None else teachers
    audit=old_route_audit(items)
    counts=Counter(row["status"] for row in teachers.values())
    routes=sum(int(row["route_available"]) for row in teachers.values())
    environments=[json.loads(row["runtime_environment"]) for row in teachers.values() if row.get("runtime_environment")]
    used_workers=sorted({env.get("workers_at_submission",env.get("cpu_workers")) for env in environments
                         if env.get("workers_at_submission",env.get("cpu_workers")) is not None})
    label_stats=Counter();labelled_layouts=0;layouts_without_labels=[];label_workers=set()
    if LABELS.exists():
        import torch
        for path in sorted(LABELS.glob("labels_*.pt")):
            try:data=torch.load(path,map_location="cpu",weights_only=True)
            except Exception:continue
            label_workers.add(int(data.get("worker_count",0)))
            for record in data["records"]:
                labelled_layouts+=1
                if not record["examples"]:layouts_without_labels.append(record["layout_id"])
                for key in ("states","pairs","FEASIBLE","DEADLOCK","INFEASIBLE","NUMERIC_FAILURE",
                            "native_evaluations","structural_actions_masked"):
                    label_stats[key]+=record["stats"].get(key,0)
    lines=["# HGA-K2 0.5m TRAIN教师与监督训练", "",
        f"TRAIN：{len(items)}/3000，layout_id唯一、spacing=0.5、已通过固定任务集转换。仅使用TRAIN。",
        f"旧250例与TRAIN匹配 {audit['matched']}/250；旧比较CSV没有完整路线。缺失名单为原layout_selection.csv全部250行，已获用户授权重新计算补存solution，原结果不覆盖。",
        "教师仅为original初始化的HGA-K2，200000次有效子代，VND TCP cap=2；无WAG、TCP-GI或其他教师。",
        "", "## 教师结果", "",
        f"完整运行 {len(teachers)}/3000；状态计数："+base.json_text(dict(counts))+"。",
        f"完整路线可用 {routes}；已完成但路线缺失 {len(teachers)-routes}。",
        "实际教师并发进程数记录："+base.json_text(used_workers)+"。",
        "FEASIBLE保存真实原生Cmax；失败Cmax为空。solution使用现有solution_record，包含四机器人路线、方向、原子分配。失败且没有返回完整路线时明确记录，不伪造负状态或使用greedy替代。",
        "", "## 监督数据", "",
        f"持久化分片 {len(list(LABELS.glob('labels_*.pt'))) if LABELS.exists() else 0}/75；每片最多40个排样，单文件严格小于100MB。",
        f"已持久化排样记录 {labelled_layouts}/3000；其中无可用动作标签 {len(layouts_without_labels)}。",
        "已持久化正负标签及排序对计数："+base.json_text(dict(label_stats))+"。",
        "标签实际并发进程数记录："+base.json_text(sorted(label_workers))+"。",
        "每个有完整教师路线的排样：1个原始状态和最多1个受控局部扰动，沿用BRConfig候选规模及M1-M6。一次必要教师状态恢复用于操作反馈，其余候选通过FixedWorkspace现有缓存避免重复调度，无最终认证。",
        "结构性非法动作先屏蔽；FEASIBLE=1，DEADLOCK及结构合法后的初始TCP冲突=0；NUMERIC_FAILURE=-1并排除监督。当前事件调度未返回的同轨/跨轨细分类别不推断。",
        "只在两个FEASIBLE动作之间按真实Cmax建立排序对；失败没有虚构Cmax。分片保存图、动作、可行性标签、状态、原生Cmax（失败为None）和排序对。",
        "", "## GNN", "",
        "节点12维、机器人12维、边4维、动作16维、7种关系保持不变；两层GAT、hidden=64、heads=4，总参数28266（新增可行性头273）。旧checkpoint默认不启用新头并保持加载兼容。",
        "L=BCE+Pairwise；类别权重仅由训练子集统计。固定训练seed=20261126、24轮、Adam lr=3e-4。",
        "按完整layout_id划分2400训练、600内部留出；同一排样所有状态同侧，不使用VALIDATION/TEST。没有可用路线/标签的排样显式记录，不改用其他教师。",
        "教师及已保存标签断点跳过。模型完成后加载验证并跳过；若训练在最终模型保存前中断，复用标签、以固定seed重新训练24轮。", ""]
    if checkpoint is None and MODEL.exists():
        _,checkpoint=learning_modules()[0].load_model("scale1000",path=MODEL)
    if checkpoint is not None:
        training=checkpoint["training"];learning=checkpoint["learning"]["full_gnn"]
        lines += ["## 已完成训练", "",
            "标签计数："+base.json_text(training["data"]),
            f"训练/内部留出排样：{len(learning['train_layouts'])}/{len(learning['held_train_layouts'])}；"
            f"有标签的排样：{len(learning['labelled_train_layouts'])}/{len(learning['labelled_held_train_layouts'])}。",
            f"参数量 {learning['parameters']}；CPU线程 {training['training_threads']}；训练耗时 {training['training_s']:.3f}s。",
            f"checkpoint：{MODEL.relative_to(ROOT).as_posix()}，{MODEL.stat().st_size}字节，已执行重载。",
            "每轮指标："+base.json_text(learning["history"]),
            "没有标签的排样："+base.json_text(training["layouts_without_labels"]),
            "内部留出只反映监督拟合，不代表GNN超过HGA-K2。"]
    else:
        lines += ["训练尚未完成，无正式训练损失、分类指标或checkpoint结果。"]
    lines += ["", "## 设置与输出", "", base.json_text(asdict(SETTINGS)),
        "教师seed=20261129，TCP_SCIENTIFIC_CONFIG_V1 / TCP_SCOPE_V1，time_limit=inf，certify=False。",
        "results/tcp_event_v1/hga_k2_0p5m_teachers/teachers.csv及续片、training.csv、summary.md；"
        "data/gnn_rule_guided/hga_k2_0p5m/labels_*.pt；models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m.pt。"]
    RESULTS.mkdir(parents=True,exist_ok=True)
    base.write_text(SUMMARY,"\n".join(lines)+"\n")


def depth_model_path(depth):
    if depth not in (1,2,3,4):raise ValueError("GAT depth must be 1..4")
    return MODEL if depth==2 else MODEL.with_name(f"{MODEL.stem}_gat{depth}.pt")


def load_depth_model(depth,reference=None):
    training,search=learning_modules()
    model,checkpoint=training.load_model("scale1000",path=depth_model_path(depth),gat_layers=depth)
    learning=checkpoint["learning"]["full_gnn"]
    if (checkpoint.get("teacher")!="HGA-K2" or checkpoint.get("dataset")!="scale1000_0p5m"
        or checkpoint.get("teacher_parameters")!=asdict(SETTINGS) or not checkpoint.get("with_feasibility")
        or checkpoint["training"].get("seed")!=TRAINING_SEED or checkpoint["training"].get("epochs")!=24
        or learning.get("seed")!=TRAINING_SEED or learning.get("epochs")!=24
        or learning.get("learning_rate")!=3.e-4 or checkpoint["settings"]!=asdict(search.BRConfig())):
        raise ValueError(f"GAT-{depth} is not the prescribed HGA-K2 0.5m model; existing file preserved")
    if reference is not None:
        for key in ("normalization","settings","teacher_parameters","node_features","robot_features",
                    "edge_features","edge_relations","action_features"):
            if checkpoint[key]!=reference[key]:raise ValueError(f"GAT-{depth} differs from GAT-2: {key}")
        for key in ("train_layouts","held_train_layouts","labelled_train_layouts","labelled_held_train_layouts",
                    "positive_weight","training_positive_labels","training_negative_labels"):
            if learning[key]!=reference["learning"]["full_gnn"][key]:
                raise ValueError(f"GAT-{depth} uses different supervision: {key}")
    return model,checkpoint


def depth_training_row(depth,checkpoint):
    learning=checkpoint["learning"]["full_gnn"]
    best=next(row for row in learning["history"] if row["epoch"]==learning["selected_epoch"])
    return dict(gat_layers=depth,best_epoch=learning["selected_epoch"],
        **{key:best[key] for key in DEPTH_FIELDS if key in best},
        training_s=checkpoint["training"]["training_s"],origin="reused_GAT2" if depth==2 else "trained_depth")


def experiment_rows(stem):
    return [row for path in experiment.result_paths(stem,VALIDATION_RESULTS) for row in read_csv(path)]


def record_depth_training(depth,checkpoint):
    if any(int(row["gat_layers"])==depth for row in experiment_rows("training_depths")):return
    experiment.append_row("training_depths",depth_training_row(depth,checkpoint),directory=VALIDATION_RESULTS,
        fieldnames=DEPTH_FIELDS,allow_shards=True)


def train_depths_stage(items,threads):
    _,reference=load_depth_model(2)
    names=sorted(item["name"] for item in items)
    learning=reference["learning"]["full_gnn"]
    if (learning["train_layouts"]!=sorted(set(names)-set(names[::5]))
        or learning["held_train_layouts"]!=names[::5]):raise ValueError("GAT-2 TRAIN cohort differs")
    pending=[]
    for depth in (2,1,3,4):
        if depth_model_path(depth).exists():
            _,checkpoint=load_depth_model(depth,reference)
            record_depth_training(depth,checkpoint)
            print("K2_GAT_MODEL_REUSED",depth,str(depth_model_path(depth)),flush=True)
        else:pending.append(depth)
    if not pending:return
    examples,records,normalization=label_data(items)
    if normalization!=reference["normalization"]:raise ValueError("saved TRAIN normalization differs from GAT-2")
    training,search=learning_modules()
    allocation=base.resource_info(threads);thread_count=allocation["cpu_workers"]
    for depth in pending:
        print("K2_GAT_TRAIN_START",depth,"threads",thread_count,flush=True)
        started=time.perf_counter()
        def report(record):
            print("K2_GAT_EPOCH",depth,record["epoch"],record["train_loss"],record["held_train_loss"],flush=True)
        with training._torch_threads(thread_count):
            model,learning=search.train_feasibility_ranker(examples,layout_ids=names,seed=TRAINING_SEED,
                epochs=24,learning_rate=3.e-4,gat_layers=depth,progress=None,epoch_callback=report)
        seconds=time.perf_counter()-started
        checkpoint={key:value for key,value in reference.items() if not key.startswith("inference_source_")}
        checkpoint.update(gat_layers=depth,models={"full_gnn":model.state_dict()},learning={"full_gnn":learning},
            training={**reference["training"],"training_s":seconds,"total_offline_s":seconds,
                "training_threads":thread_count,"runtime_environment":allocation,
                "offline_timing_scope":"GNN depth training; existing teacher and labels reused"})
        training._save_training_checkpoint(depth_model_path(depth),checkpoint,model.state_dict(),examples[0][:3],gat_layers=depth)
        _,checkpoint=load_depth_model(depth,reference)
        record_depth_training(depth,checkpoint)
        print("K2_GAT_TRAIN_DONE",depth,seconds,flush=True)


def validation_inputs():
    items=load_inputs(VALIDATION,expected_count=500)
    train_rows=[json.loads(line) for line in TRAIN.open(encoding="utf-8") if line.strip()]
    if {item["name"] for item in items}&{row["layout_id"] for row in train_rows}:
        raise ValueError("independent VALIDATION overlaps TRAIN layout IDs")
    if {item["geometry_seed"] for item in items}&{row["geometry_seed"] for row in train_rows}:
        raise ValueError("independent VALIDATION repeats a TRAIN geometry seed")
    return items


def validation_row(item,depth,environment):
    training,search=learning_modules() if depth else (None,None)
    return dict.fromkeys(VALIDATION_FIELDS,"") | dict(method=f"GAT-{depth}" if depth else "HGA-K2",
        gat_layers=depth or "",split="validation",layout_id=item["name"],geometry_seed=item["geometry_seed"],
        spacing_m=.5,atomic_task_count=item["atoms"],seed=SEED,status="ERROR",iterations=0,
        termination_reason="ERROR",runtime_s=0.,parameters=base.json_text(asdict(search.BRConfig() if depth else SETTINGS)),
        scientific_configuration=CONFIG.configuration_id,scientific_parameters=base.json_text(CONFIG.scientific_mapping()),
        scope_id=SCOPE.scope_id,evaluation_policy=SCOPE.reference_scheduler_policy_id,
        runtime_environment=base.json_text(environment))


def validation_worker_init(kind,paths):
    base.worker_init()
    global _VALIDATION_MODELS
    _VALIDATION_MODELS={}
    if kind=="gnn":
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        training,_=learning_modules()
        for depth,path in paths.items():
            _VALIDATION_MODELS[depth]=training.load_model("scale1000",path=Path(path),gat_layers=depth)
        # Reuse the existing synthetic compiler warm-up. Otherwise a fresh
        # process can spend the entire unchanged 5s initialization window
        # compiling before it tries any VALIDATION route.
        training._initialization_warmup()


def validation_job(job):
    item,depth,environment=job
    row=validation_row(item,depth,environment);started=time.perf_counter()
    try:
        if not depth:
            result=teacher_job(item,environment)
            row.update({key:result[key] for key in VALIDATION_FIELDS if key in result})
            if result["status"]=="INCOMPLETE":row["termination_reason"]="INCOMPLETE"
            if result["status"]=="NO_FEASIBLE_AFTER_FULL_BUDGET":
                if result["terminal_failure_reason"]=="numeric_failure":row["status"]="NUMERIC_FAILURE"
                else:row.update(status="ERROR",termination_reason="ERROR",error="Unclassified terminal TCP failure: "+result["terminal_failure_reason"])
        else:
            training,_=learning_modules()
            model,checkpoint=_VALIDATION_MODELS[depth]
            with open(os.devnull,"w") as sink,redirect_stdout(sink):
                result=training.run_one("validation",item["name"],item["taskset"],SEED,
                    dataset="scale1000",source="scale1000_0p5m",model=model,checkpoint=checkpoint,
                    trial="hga_k2_gat_depths")
            detail=json.loads(result["diagnostic"])
            row.update(status=result["status"],iterations=result["iterations"],termination_reason=result["termination_reason"],
                runtime_s=result["runtime_s"],native_cmax_s=result["native_cmax_s"] if result["status"]=="FEASIBLE" else "",
                native_evaluations=result["coordination_calls"],selected_epoch=detail["selected_epoch"],
                terminal_failure_reason="" if result["status"]=="FEASIBLE" else result["status"],error="")
    except Exception as error:
        row.update(status="ERROR",termination_reason="ERROR",error=repr(error),runtime_s=time.perf_counter()-started,
            native_cmax_s="")
    row["worker_peak_rss_mb"]=base.peak_working_set_mb()
    return row


def complete_validation_row(row,item,depth):
    try:
        if any(str(row[key])!=str(value) for key,value in dict(layout_id=item["name"],geometry_seed=item["geometry_seed"],
            atomic_task_count=item["atoms"],seed=SEED,split="validation",method=f"GAT-{depth}" if depth else "HGA-K2").items()):return False
        expected=asdict(learning_modules()[1].BRConfig() if depth else SETTINGS)
        if (float(row["spacing_m"])!=.5 or json.loads(row["parameters"])!=expected
            or int(row.get("gat_layers") or 0)!=depth or row["scientific_configuration"]!=CONFIG.configuration_id
            or json.loads(row["scientific_parameters"])!=CONFIG.scientific_mapping()
            or row["scope_id"]!=SCOPE.scope_id or row["evaluation_policy"]!=SCOPE.reference_scheduler_policy_id
            or not math.isfinite(float(row["runtime_s"])) or float(row["runtime_s"])<0):return False
        if row["status"]=="ERROR":
            return bool(row["error"]) and row["termination_reason"]=="ERROR" and not row["native_cmax_s"]
        if row["status"] not in ("FEASIBLE","DEADLOCK","INFEASIBLE","NUMERIC_FAILURE"):return False
        if not depth and (int(row["iterations"])!=200000 or row["termination_reason"]!="ITERATION_LIMIT"):return False
        if depth and (int(row["iterations"])<0 or not row["termination_reason"]):return False
        if row["status"]=="FEASIBLE":return math.isfinite(float(row["native_cmax_s"])) and float(row["native_cmax_s"])>0
        return not row["native_cmax_s"]
    except (KeyError,ValueError,TypeError,OverflowError):return False


def completed_validation(items,kind):
    by_name={item["name"]:item for item in items};completed={}
    for row in experiment_rows("hga_k2" if kind=="hga" else "gnn_depths"):
        name=row.get("layout_id")
        try:depth=int(row.get("gat_layers") or 0)
        except (TypeError,ValueError):continue
        if name in by_name and depth in ((0,) if kind=="hga" else (1,2,3,4)) and complete_validation_row(row,by_name[name],depth):
            completed[depth,name]=row
    return completed


def reuse_hga_validation_history(items,completed):
    by_name={item["name"]:item for item in items}
    for path in sorted(RESULTS.parent.rglob("*.csv")):
        if path.is_relative_to(VALIDATION_RESULTS):continue
        for old in read_csv(path):
            name=old.get("layout_id")
            if name not in by_name or (0,name) in completed or old.get("init_mode")!="original":continue
            required=("geometry_seed","atomic_task_count","spacing_m","seed","parameters","scientific_parameters",
                "scientific_configuration","scope_id","evaluation_policy","iterations","termination_reason","runtime_s","status")
            if any(not old.get(key) for key in required):continue
            try:cap=json.loads(old["parameters"]).get("vnd_tcp_candidate_cap")
            except (ValueError,TypeError):continue
            if cap!=2:continue
            row=validation_row(by_name[name],0,{})
            row.update({key:old[key] for key in VALIDATION_FIELDS if key in old})
            row.update(method="HGA-K2",gat_layers="",split="validation")
            if row["status"]=="NO_FEASIBLE_AFTER_FULL_BUDGET":
                reason=old.get("terminal_failure_reason")
                row["status"]="DEADLOCK" if reason=="dispatch_deadlock" else "INFEASIBLE" if reason=="initial_tcp_conflict" else row["status"]
            if row["status"]!="ERROR" and complete_validation_row(row,by_name[name],0):
                experiment.append_row("hga_k2",row,directory=VALIDATION_RESULTS,fieldnames=VALIDATION_FIELDS,allow_shards=True)
                completed[0,name]=row
                print("K2_VALIDATION_HISTORY_REUSED",name,str(path),flush=True)


def validation_phase(items,kind,workers):
    depths=(0,) if kind=="hga" else (1,2,3,4)
    completed=completed_validation(items,kind)
    if kind=="hga":reuse_hga_validation_history(items,completed)
    pending=[(item,depth) for item in items for depth in depths if (depth,item["name"]) not in completed]
    if not pending:
        print("K2_VALIDATION_REUSED",kind,len(completed),flush=True);return True
    environment=base.resource_info(workers)
    environment["timing"]=("per-run wall time including initialization/search; excludes process startup and existing synthetic compiler warm-up"
        if kind=="gnn" else "result.actual_runtime; cold JIT included in first job per worker")
    peak=max((float(row["worker_peak_rss_mb"]) for row in completed.values() if row.get("worker_peak_rss_mb")),default=None)
    chosen=base.worker_count(environment,peak);limit=chosen
    paths={depth:str(depth_model_path(depth)) for depth in depths if depth}
    print("K2_VALIDATION_START",kind,"pending",len(pending),"workers",chosen,base.json_text(environment),flush=True)
    pool=ProcessPoolExecutor(max_workers=chosen,initializer=validation_worker_init,initargs=(kind,paths))
    pending=iter(pending);active={};exhausted=False;stopping=False
    try:
        while not exhausted or active:
            try:
                while not exhausted and len(active)<chosen:
                    item_depth=next(pending,None)
                    if item_depth is None:exhausted=True;break
                    item,depth=item_depth
                    active[pool.submit(validation_job,(item,depth,dict(environment,workers_at_submission=chosen)))]=item_depth
                if not active:break
                ready,_=wait(active,timeout=30.,return_when=FIRST_COMPLETED)
                if not ready:print("K2_VALIDATION_WAIT",kind,len(completed),"/",len(items)*len(depths),flush=True)
                for future in ready:
                    item,depth=active[future]
                    try:row=future.result()
                    except BrokenProcessPool:raise  # No completed case exists when worker startup failed.
                    except Exception as error:
                        row=validation_row(item,depth,environment);row["error"]=repr(error)
                    if row["layout_id"]!=item["name"] or int(row.get("gat_layers") or 0)!=depth:
                        raise RuntimeError("validation worker returned another layout/depth")
                    experiment.append_row("hga_k2" if kind=="hga" else "gnn_depths",row,
                        directory=VALIDATION_RESULTS,fieldnames=VALIDATION_FIELDS,allow_shards=True)
                    active.pop(future)
                    if complete_validation_row(row,item,depth):completed[depth,item["name"]]=row
                    if row.get("worker_peak_rss_mb"):
                        peak=max(peak or 0.,float(row["worker_peak_rss_mb"]));chosen=min(limit,base.worker_count(environment,peak))
                    print("K2_VALIDATION_SAVED",row["method"],item["name"],row["status"],len(completed),flush=True)
            except KeyboardInterrupt:
                stopping=True;exhausted=True
                for future in list(active):
                    if future.cancel():active.pop(future)
                print("K2_VALIDATION_STOP: saving in-flight results",flush=True)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        validation_summary(items)
    if stopping:return False
    if len(completed)!=len(items)*len(depths):raise RuntimeError("incomplete validation remains; saved outcomes are retained")
    return True


def validation_metrics(rows,baseline):
    feasible=[row for row in rows if row["status"]=="FEASIBLE"]
    values=[float(row["native_cmax_s"]) for row in feasible]
    times=[float(row["runtime_s"]) for row in rows]
    common=[(float(row["native_cmax_s"]),float(baseline[row["layout_id"]]["native_cmax_s"])) for row in feasible
            if row["layout_id"] in baseline and baseline[row["layout_id"]]["status"]=="FEASIBLE"]
    wins=sum(a<b and not math.isclose(a,b,rel_tol=1.e-9,abs_tol=1.e-7) for a,b in common)
    ties=sum(math.isclose(a,b,rel_tol=1.e-9,abs_tol=1.e-7) for a,b in common)
    return dict(completed=len(rows),feasible=len(feasible),deadlock=sum(row["status"]=="DEADLOCK" for row in rows),
        errors=sum(row["status"]=="ERROR" for row in rows),
        infeasible=sum(row["status"]=="INFEASIBLE" for row in rows),numeric=sum(row["status"]=="NUMERIC_FAILURE" for row in rows),
        feasible_rate=len(feasible)/len(rows) if rows else None,
        cmax_mean=mean(values) if values else None,cmax_median=median(values) if values else None,
        runtime_mean=mean(times) if times else None,runtime_median=median(times) if times else None,
        common=len(common),wins=wins,ties=ties,losses=len(common)-wins-ties,
        gap_pct=100*mean((a-b)/b for a,b in common) if common else None)


def validation_summary(items):
    hga=completed_validation(items,"hga");gnn=completed_validation(items,"gnn")
    baseline={name:row for (_,name),row in hga.items()}
    lines=["# HGA-K2 0.5m：GAT深度训练与独立VALIDATION", "",
        f"独立0.5m验证输入 {len(items)}/500，seed={SEED}，使用全部排样。",
        "仅复用现有3000例K2教师、75个标签分片及GAT-2；5个缺失路线的TRAIN保留为空标签记录。",
        "原始0.3m和0.5m的TRAIN/VALIDATION/TEST均保留，TEST不参与本阶段。", "",
        "## 模型训练", "", "| 深度 | 状态 | 最佳epoch | 训练损失 | 内部留出损失 | F1 | Pairwise准确率 | 训练秒 |",
        "|---|---|---:|---:|---:|---:|---:|---:|"]
    def show(value):return "—" if value is None else f"{value:.4f}"
    reference=None
    for depth in (2,1,3,4):
        if depth_model_path(depth).exists():
            _,checkpoint=load_depth_model(depth,reference)
            if depth==2:reference=checkpoint
            row=depth_training_row(depth,checkpoint)
            lines.append(f"| GAT-{depth} | {'已完成并复用' if depth==2 else '已完成'} | {row['best_epoch']} | "
                +" | ".join(show(row[key]) for key in ("train_loss","held_train_loss","held_f1","held_pair_accuracy","training_s"))+" |")
        else:lines.append(f"| GAT-{depth} | 尚未训练 | — | — | — | — | — | — |")
    lines.extend(["", "## 独立验证结果", "",
        "| 方法 | 完成/500 | FEASIBLE | 可行率 | DEADLOCK | INFEASIBLE | NUMERIC_FAILURE | ERROR | 可行Cmax均值/中位数 | 运行秒均值/中位数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"])
    metrics={}
    for depth in (0,1,2,3,4):
        rows=list(hga.values()) if depth==0 else [row for (d,_),row in gnn.items() if d==depth]
        m=validation_metrics(rows,baseline);metrics[depth]=m
        rate="—" if m["feasible_rate"] is None else f"{100*m['feasible_rate']:.2f}%"
        lines.append(f"| {'HGA-K2' if depth==0 else f'GAT-{depth}'} | {m['completed']}/500 | {m['feasible']} | {rate} | "
            f"{m['deadlock']} | {m['infeasible']} | {m['numeric']} | {m['errors']} | "
            f"{show(m['cmax_mean'])}/{show(m['cmax_median'])} | {show(m['runtime_mean'])}/{show(m['runtime_median'])} |")
    lines.extend(["", "| 深度 | 与HGA-K2共同可行 | Cmax胜/平/负 | 平均配对Cmax变化 |",
        "|---|---:|---|---:|"])
    for depth in (1,2,3,4):
        m=metrics[depth]
        lines.append(f"| GAT-{depth} | {m['common']} | {m['wins']}/{m['ties']}/{m['losses']} | {show(m['gap_pct'])} |")
    lines.extend(["", "配对变化=100×mean((GNN Cmax−HGA-K2 Cmax)/HGA-K2 Cmax)，负数表示改善。仅比较相同排样且双方可行的真实Cmax。",
        "可行率按已保存完整尝试数计算；ERROR单列，不能当作派工死锁。失败Cmax为空，未完成/中断任务不计为完成。",
        "运行时间为各排样实际墙钟时间，均值/中位数包含已记录的失败尝试；GNN先复用既有合成小例编译预热，初始化/推理/搜索计时不含进程启动和预热，HGA首任务含冷JIT。资源与口径保存在CSV，不据此声称同预算加速。",
        "HGA-K2：original初始化、200000有效子代、累计VND TCP cap=2；GNN：当前BRConfig和initialize_feasible，保留有限时间/轮次预算。",
        "每个进程Numba/BLAS/Torch单线程，最多56个进程；三个新增深度顺序训练，单个优化器使用实际分配的最多56线程。",
        "CSV按方法/深度、layout_id、geometry_seed、seed、科学配置和参数恢复。已完成失败（含ERROR）保留并跳过；中断且没有完整记录的组合才补算。",
        "旧0.3m四个scale3000模型、深度验证及死锁诊断CSV和专属训练/验证/诊断入口与CMD已清理，通用GNN、初始化与TCP逻辑保留。",
        "新增深度未完成最终checkpoint时重启会复用标签重训该深度，已完成深度和GAT-2不会重训。",
        "不足500例时表格仅表示当前进度，不能用于正式深度优劣结论。"])
    VALIDATION_RESULTS.mkdir(parents=True,exist_ok=True)
    base.write_text(VALIDATION_RESULTS/"summary.md","\n".join(lines)+"\n")
    return metrics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("audit","teachers","labels","train","summary","all",
        "train-depths","validate","validation-summary","depth-audit","depth-all"),default="audit")
    parser.add_argument("--workers",type=int,default=56)
    parser.add_argument("--train-threads",type=int,default=56)
    args=parser.parse_args()
    base.cpu_limit(args.workers);base.cpu_limit(args.train_threads)
    if args.stage in ("train-depths","validate","validation-summary","depth-audit","depth-all"):
        validation=validation_inputs()
        if args.stage in ("train-depths","depth-all"):
            train_depths_stage(load_inputs(),args.train_threads)
        if args.stage=="depth-audit":
            items=load_inputs();teachers=read_teachers(items)
            if len(teachers)!=3000:raise ValueError("complete prescribed K2 teachers are missing; no regeneration is performed")
            examples,records,normalization=label_data(items)
            _,reference=load_depth_model(2)
            if normalization!=reference["normalization"]:raise ValueError("saved label normalization differs")
            record_depth_training(2,reference)
            print("K2_DEPTH_DATA_READY",base.json_text(dict(train=len(items),validation=len(validation),
                teachers=len(teachers),label_shards=len(label_batches(items)),label_states=len(examples),
                empty_label_layouts=[r["layout_id"] for r in records if not r["examples"]],
                environment=base.resource_info(args.workers))),flush=True)
        if args.stage in ("validate","depth-all"):
            _,reference=load_depth_model(2)
            for depth in (1,3,4):load_depth_model(depth,reference)
            if not validation_phase(validation,"hga",args.workers):return 130
            if not validation_phase(validation,"gnn",args.workers):return 130
        validation_summary(validation)
        print("K2_DEPTH_STAGE_DONE",args.stage,str(VALIDATION_RESULTS),flush=True)
        return 0
    items=load_inputs()
    audit=old_route_audit(items)
    print("K2_0P5_TRAIN_AUDIT",base.json_text(dict(records=len(items),old_selected=audit["selected"],
        old_missing_routes=len(audit["missing_route_ids"]),old_route_recomputation_authorized=True,
        configuration=CONFIG.configuration_id,teacher_parameters=asdict(SETTINGS))),flush=True)
    checkpoint=None
    if args.stage in ("teachers","all") and not teachers_stage(items,args.workers):return 130
    if args.stage in ("labels","all") and not labels_stage(items,args.workers):return 130
    if args.stage in ("train","all"):checkpoint=train_stage(items,args.train_threads)
    write_summary(items,checkpoint=checkpoint)
    print("K2_0P5_STAGE_DONE",args.stage,str(SUMMARY),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())


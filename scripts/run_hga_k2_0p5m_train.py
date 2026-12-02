"""HGA-K2-only 0.5m TRAIN teachers, persisted action labels, and joint GNN training."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
import signal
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


def load_inputs(path=TRAIN,expected_count=3000):
    rows=[json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if len(rows)!=expected_count or len({row["layout_id"] for row in rows})!=expected_count:
        raise ValueError("TRAIN count or unique layout IDs differ from 3000")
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("audit","teachers","labels","train","summary","all"),default="audit")
    parser.add_argument("--workers",type=int,default=40)
    parser.add_argument("--train-threads",type=int,default=40)
    args=parser.parse_args()
    base.cpu_limit(args.workers);base.cpu_limit(args.train_threads)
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


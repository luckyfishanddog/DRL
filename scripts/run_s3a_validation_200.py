"""S3a-only paired VALIDATION: full HGA-K2, independent GNN, and shared HGA start."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import csv
import io
import json
import math
import os
from pathlib import Path
import random
from statistics import mean, median
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"src")]
sys.dont_write_bytecode=True
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["MRTA_SCIENCE_VERSION"]="tcp_event_v1"
for name in ("NUMBA_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

import run_hga_k2_0p5m_train as pipeline

training,search=pipeline.learning_modules()
base=pipeline.base
CONFIG,SCOPE,SEED=pipeline.CONFIG,pipeline.SCOPE,20261129
BR_SETTINGS=replace(search.BRConfig(),initialization_mode="first_feasible",time_limit=175.,max_rounds=200)
DIRECTORY=ROOT/"results/tcp_event_v1/s3a_validation_200"
SELECTION=DIRECTORY/"layout_selection.csv"
SUMMARY=DIRECTORY/"summary.md"
METHODS=("A","B","C")
TERMINAL={"FEASIBLE","DEADLOCK","INFEASIBLE","NUMERIC_FAILURE","NO_FEASIBLE_AFTER_FULL_BUDGET",
          "NO_FEASIBLE_GNN_INIT","NO_FEASIBLE_HGA_INIT"}
SELECT_FIELDS=("layout_id","geometry_seed","atomic_task_count","spacing_m","stratum","selection_seed")
PAIR_FIELDS=("final_vs_a_delta_s","final_vs_a_relative_pct","final_vs_b_delta_s","final_vs_b_relative_pct",
    "initial_vs_b_delta_s","initial_vs_b_relative_pct","improvement_delta_s","improvement_relative_pct")
FIELDS=("layout_id","geometry_seed","atomic_task_count","spacing_m","stratum","method","seed","reconstruction_seed",
    "initial_status","final_status","initial_cmax_s","final_cmax_s","initialization_runtime_s","search_runtime_s",
    "runtime_s","shared_initialization_runtime_s","end_to_end_runtime_s","initial_native_evaluations",
    "search_native_evaluations","native_evaluations","restore_native_evaluations","shared_initial_native_evaluations",
    "end_to_end_native_evaluations","iterations","termination_reason","initial_solution","final_solution",
    "parameters","model_path","selected_epoch","evaluation_policy","scope_id","scientific_configuration",
    "scientific_parameters","runtime_environment","worker_peak_rss_mb","error",*PAIR_FIELDS)


def selection():
    items=pipeline.validation_inputs()
    if len(items)!=500 or len({item["name"] for item in items})!=500:raise ValueError("500 distinct VALIDATION layouts required")
    excluded={name for name,_ in pipeline.S3A_CASES}
    if len(excluded)!=6:raise ValueError("expected the existing six S3a Pilot IDs")
    ordered=sorted(items,key=lambda item:(item["atoms"],item["name"]))
    rng=random.Random(SEED);expected=[]
    for layer in range(10):
        group=ordered[layer*50:(layer+1)*50]
        available=[item for item in group if item["name"] not in excluded]
        for item in sorted(rng.sample(available,20),key=lambda item:(item["atoms"],item["name"])):
            expected.append(dict(layout_id=item["name"],geometry_seed=str(item["geometry_seed"]),
                atomic_task_count=str(item["atoms"]),spacing_m="0.5",stratum=str(layer+1),selection_seed=str(SEED)))
    if SELECTION.exists():
        saved=pipeline.read_csv(SELECTION)
        if saved!=expected:raise ValueError("saved 200-layout selection differs; preserved without resampling")
    else:
        buffer=io.StringIO(newline="");writer=csv.DictWriter(buffer,fieldnames=SELECT_FIELDS,lineterminator="\n")
        writer.writeheader();writer.writerows(expected)
        SELECTION.parent.mkdir(parents=True,exist_ok=True);base.write_text(SELECTION,buffer.getvalue())
    by_name={item["name"]:item for item in items}
    return [{**by_name[row["layout_id"]],"stratum":int(row["stratum"])} for row in expected]


def model_data():
    model,checkpoint=training.load_model("scale1000",path=pipeline.MODEL,gat_layers=2)
    if (not pipeline.matches_dispatch_metadata(checkpoint) or checkpoint.get("teacher")!="HGA-K2"
        or checkpoint.get("dataset")!="scale1000_0p5m" or checkpoint.get("with_feasibility") is not True
        or checkpoint.get("teacher_parameters")!=asdict(pipeline.SETTINGS)
        or checkpoint["training"].get("epochs")!=24 or checkpoint["training"].get("seed")!=20261126):
        raise ValueError("the completed S3a HGA-K2 GAT-2 checkpoint is required")
    return model,checkpoint


def parameters(method):
    if method=="A":return dict(search=asdict(pipeline.SETTINGS),init_mode="original",shortest=False)
    return dict(search=asdict(BR_SETTINGS),init_mode="first_feasible" if method=="B" else "HGA_initial_candidate",
        reconstruction_seed=SEED,reconstruction_time_limit_s=175.)


def new_row(item,method,environment):
    return dict.fromkeys(FIELDS,"") | dict(layout_id=item["name"],geometry_seed=item["geometry_seed"],
        atomic_task_count=item["atoms"],spacing_m=.5,stratum=item["stratum"],method=method,seed=SEED,
        reconstruction_seed="" if method=="A" else SEED,initial_status="UNKNOWN",final_status="ERROR",
        parameters=base.json_text(parameters(method)),model_path="" if method=="A" else str(pipeline.MODEL.relative_to(ROOT)),
        evaluation_policy=SCOPE.reference_scheduler_policy_id,scope_id=SCOPE.scope_id,
        scientific_configuration=CONFIG.configuration_id,scientific_parameters=base.json_text(CONFIG.scientific_mapping()),
        runtime_environment=base.json_text(environment))


def positive(value):
    try:return math.isfinite(float(value)) and float(value)>0
    except (ValueError,TypeError):return False


def complete(row,item,method,epoch=None):
    try:
        expected=dict(layout_id=item["name"],geometry_seed=item["geometry_seed"],atomic_task_count=item["atoms"],
            stratum=item["stratum"],method=method,seed=SEED)
        if any(str(row[key])!=str(value) for key,value in expected.items()):return False
        if (float(row["spacing_m"])!=.5 or row["evaluation_policy"]!=SCOPE.reference_scheduler_policy_id
            or row["scope_id"]!=SCOPE.scope_id or row["scientific_configuration"]!=CONFIG.configuration_id
            or json.loads(row["scientific_parameters"])!=CONFIG.scientific_mapping()
            or json.loads(row["parameters"])!=parameters(method) or row["final_status"] not in TERMINAL
            or row["error"] or not row["termination_reason"]):return False
        for prefix in ("initial","final"):
            if (row[prefix+"_status"]=="FEASIBLE")!=positive(row[prefix+"_cmax_s"]):return False
            if row[prefix+"_status"]!="FEASIBLE" and row[prefix+"_cmax_s"] not in ("",None):return False
        for key in ("runtime_s","initialization_runtime_s","search_runtime_s","shared_initialization_runtime_s","end_to_end_runtime_s"):
            if not math.isfinite(float(row[key])) or float(row[key])<0:return False
        for key in ("native_evaluations","initial_native_evaluations","search_native_evaluations","restore_native_evaluations",
                    "shared_initial_native_evaluations","end_to_end_native_evaluations","iterations"):
            if int(row[key])<0:return False
        if int(row["native_evaluations"])!=int(row["initial_native_evaluations"])+int(row["search_native_evaluations"]):return False
        if int(row["end_to_end_native_evaluations"])!=int(row["native_evaluations"])+int(row["shared_initial_native_evaluations"]):return False
        if not math.isclose(float(row["end_to_end_runtime_s"]),float(row["runtime_s"])+float(row["shared_initialization_runtime_s"]),rel_tol=1.e-9,abs_tol=1.e-7):return False
        if method=="A":
            if int(row["iterations"])!=200000 or row["termination_reason"]!="ITERATION_LIMIT":return False
            if row["initial_status"]=="FEASIBLE":
                payload=json.loads(row["initial_solution"])
                if len(payload["routes"])!=4 or len(payload["directions"])!=4:return False
                if any(len(route)!=len(bits) or any(bit not in (0,1) for bit in bits)
                       for route,bits in zip(payload["routes"],payload["directions"])):return False
                pipeline.experiment.restore_solution(item["taskset"],{"solution":payload})  # No native evaluation.
        else:
            if int(row["reconstruction_seed"])!=SEED or int(row["iterations"])>200:return False
            if row["model_path"]!=str(pipeline.MODEL.relative_to(ROOT)):return False
            if epoch is not None and int(row["selected_epoch"])!=epoch:return False
            if method=="C" and row["initial_status"]=="FEASIBLE" and int(row["restore_native_evaluations"])!=1:return False
        return True
    except (KeyError,ValueError,TypeError,IndexError,OverflowError):return False


def read_outcomes(items,epoch=None):
    by_name={item["name"]:item for item in items};finished={};latest={}
    for path in pipeline.experiment.result_paths("results",DIRECTORY):
        for row in pipeline.read_csv(path):
            name=row.get("layout_id");method=row.get("method")
            if name not in by_name or method not in METHODS:continue
            key=name,method;latest[key]=row
            if complete(row,by_name[name],method,epoch):finished[key]=row
    return finished,latest


def finish_costs(row):
    row["end_to_end_runtime_s"]=float(row["runtime_s"])+float(row["shared_initialization_runtime_s"])
    row["end_to_end_native_evaluations"]=int(row["native_evaluations"])+int(row["shared_initial_native_evaluations"])
    return row


def run_a(item,row):
    if pipeline.hga._FIXED_INITIALIZATION_SHORTEST:raise ValueError("HGA original requires shortest=False")
    with open(os.devnull,"w") as sink,redirect_stdout(sink):
        result=base.run_adapted_hga(item["taskset"].parents,CONFIG,pipeline.SETTINGS,seed=SEED,time_limit=math.inf,
            scope=SCOPE,checkpoints=(),certify=False,candidate_evaluator=base.priority_schedule,
            fixed_taskset=item["taskset"],init_mode="original",initialization_only=False)
    if result.certifier_calls:raise RuntimeError("unexpected independent certification")
    initial=result.initial_candidate
    if initial is not None:
        if initial.schedule is None or not initial.schedule.feasible:raise RuntimeError("HGA initial_candidate is not native feasible")
        row.update(initial_status="FEASIBLE",initial_cmax_s=initial.schedule.cmax,
            initial_solution=base.json_text(pipeline.experiment.solution_record(initial.solution,initial.directions,CONFIG)))
    else:row["initial_status"]="NO_FEASIBLE_HGA_INIT"
    feasible=result.schedule is not None and result.schedule.feasible
    reason=(result.tcp_diagnostics.get("terminal_failure") or {}).get("reason","")
    if not reason and getattr(getattr(result,"status",None),"value",None)=="NUMERIC_FAILURE":reason="numeric_failure"
    status="FEASIBLE" if feasible else {"dispatch_deadlock":"DEADLOCK","initial_tcp_conflict":"INFEASIBLE",
        "numeric_failure":"NUMERIC_FAILURE"}.get(reason,"NO_FEASIBLE_AFTER_FULL_BUDGET")
    initialization_runtime=float(result.tcp_diagnostics["initialization_elapsed_s"])
    row.update(final_status=status,final_cmax_s=result.schedule.cmax if feasible else "",
        final_solution=base.json_text(pipeline.experiment.solution_record(result.solution,result.directions,CONFIG)) if feasible else "",
        initialization_runtime_s=initialization_runtime,search_runtime_s=max(0.,result.actual_runtime-initialization_runtime),runtime_s=result.actual_runtime,
        shared_initialization_runtime_s=0.,initial_native_evaluations=result.initial_reference_calls,
        search_native_evaluations=result.reference_calls-result.initial_reference_calls,native_evaluations=result.reference_calls,
        restore_native_evaluations=0,shared_initial_native_evaluations=0,iterations=result.iterations,
        termination_reason=result.termination_reason)
    return finish_costs(row)


def run_gnn(item,method,row,a_row):
    shared_time=float(a_row["initialization_runtime_s"]) if method=="C" else 0.
    shared_calls=int(a_row["initial_native_evaluations"]) if method=="C" else 0
    row.update(shared_initialization_runtime_s=shared_time,shared_initial_native_evaluations=shared_calls,
        selected_epoch=_CHECKPOINT["learning"]["full_gnn"]["selected_epoch"])
    if method=="C" and a_row["initial_status"]!="FEASIBLE":
        row.update(initial_status="NO_FEASIBLE_HGA_INIT",final_status="NO_FEASIBLE_HGA_INIT",runtime_s=0.,
            initialization_runtime_s=0.,search_runtime_s=0.,initial_native_evaluations=0,search_native_evaluations=0,
            native_evaluations=0,restore_native_evaluations=0,iterations=0,termination_reason="NO_FEASIBLE_HGA_INIT")
        return finish_costs(row)
    payload=json.loads(a_row["initial_solution"]) if method=="C" else None
    started=time.perf_counter()
    def observe(workspace,state,event):
        if event!="initial":return
        row.update(initial_status=state.status.value,initial_cmax_s=state.value)
        if method=="C":
            actual=pipeline.experiment.solution_record(workspace.solution(state),state.bits,CONFIG)
            if json.loads(base.json_text(actual))!=payload:raise ValueError("HGA initialization routes/merges/directions changed during restore")
            if workspace.evaluations!=1 or not math.isclose(state.value,float(a_row["initial_cmax_s"]),rel_tol=1.e-9,abs_tol=1.e-7):
                raise ValueError("restored HGA initial Cmax/call count differs")
    try:
        workspace,state,detail=search.run_gnn_vns_br(item["taskset"],_MODEL,seed=SEED,settings=BR_SETTINGS,config=CONFIG,
            initial_solution=payload,reconstruction_seed=SEED,reconstruction_time_limit=175.,state_callback=observe)
    except search.GNNInitializationError as error:
        if method=="C":raise ValueError("a feasible HGA initial snapshot could not be restored") from error
        workspace=error.workspace;info=workspace.initialization
        status={1:"INFEASIBLE",2:"DEADLOCK",4:"NUMERIC_FAILURE"}.get(info.get("failure_native_code"),"NO_FEASIBLE_GNN_INIT")
        elapsed=time.perf_counter()-started
        row.update(initial_status=status,final_status=status,runtime_s=elapsed,initialization_runtime_s=elapsed,
            search_runtime_s=0.,initial_native_evaluations=workspace.evaluations,search_native_evaluations=0,
            native_evaluations=workspace.evaluations,restore_native_evaluations=0,iterations=0,
            termination_reason="INITIALIZATION_FAILED: "+str(info.get("failure_reason",info.get("status","unknown"))))
        return finish_costs(row)
    schedule=workspace.schedule_result(state)  # Cached arrays only; no final dispatch.
    row.update(final_status=schedule.status.value,final_cmax_s=state.value if schedule.feasible else "",
        runtime_s=time.perf_counter()-started,initialization_runtime_s=detail["initialization_runtime_s"],
        search_runtime_s=detail["reconstruction_runtime_s"],initial_native_evaluations=detail["initialization_native_evaluations"],
        search_native_evaluations=detail["reconstruction_native_evaluations"],native_evaluations=workspace.evaluations,
        restore_native_evaluations=1 if method=="C" else 0,iterations=detail["rounds"],termination_reason=detail["termination_reason"])
    return finish_costs(row)


def worker_init():
    base.worker_init()
    import torch
    import warnings
    from numba.core.errors import NumbaPendingDeprecationWarning
    warnings.filterwarnings("ignore",category=NumbaPendingDeprecationWarning)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    global _MODEL,_CHECKPOINT
    _MODEL,_CHECKPOINT=model_data()
    training._initialization_warmup()  # Existing synthetic compiler warm-up; no VALIDATION case is replayed.


def run_case(job):
    item,method,a_row,environment=job
    row=new_row(item,method,environment);started=time.perf_counter()
    try:
        row=run_a(item,row) if method=="A" else run_gnn(item,method,row,a_row)
    except Exception as error:
        row.update(final_status="ERROR",final_cmax_s="",runtime_s=time.perf_counter()-started,
            termination_reason="ERROR",error=repr(error))
    row["worker_peak_rss_mb"]=base.peak_working_set_mb()
    return row


def ensure_csv():
    path=DIRECTORY/"results.csv"
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    if not path.exists() or not path.stat().st_size:
        buffer=io.StringIO(newline="");csv.writer(buffer,lineterminator="\n").writerow(FIELDS)
        base.write_text(path,buffer.getvalue())
    else:
        with path.open(encoding="utf-8",newline="") as stream:
            if next(csv.reader(stream),None)!=list(FIELDS):raise ValueError("unexpected results.csv columns; existing file preserved")


def append(row):
    pipeline.experiment.append_row("results",row,directory=DIRECTORY,fieldnames=FIELDS)


def feasible(row,prefix="final"):
    return row is not None and row.get(prefix+"_status")=="FEASIBLE" and positive(row.get(prefix+"_cmax_s"))


def difference(value,reference):
    return value-reference,100.*(value-reference)/reference


def enriched(row,finished):
    result=dict(row)
    result.update(dict.fromkeys(PAIR_FIELDS,""))
    method=row["method"];name=row["layout_id"]
    if method in ("B","C") and feasible(row) and feasible(row,"initial"):
        result["improvement_delta_s"],result["improvement_relative_pct"]=difference(
            float(row["final_cmax_s"]),float(row["initial_cmax_s"]))
    for reference in (("A",) if method=="B" else ("A","B") if method=="C" else ()):
        other=finished.get((name,reference))
        if method!=reference and feasible(row) and feasible(other):
            result[f"final_vs_{reference.lower()}_delta_s"],result[f"final_vs_{reference.lower()}_relative_pct"]=difference(
                float(row["final_cmax_s"]),float(other["final_cmax_s"]))
    other=finished.get((name,"B"))
    if method=="C" and feasible(row,"initial") and feasible(other,"initial"):
        result["initial_vs_b_delta_s"],result["initial_vs_b_relative_pct"]=difference(
            float(row["initial_cmax_s"]),float(other["initial_cmax_s"]))
    return result


def refresh_derived(finished,latest):
    # A late successful retry can supply a reference for an already finished B/C.
    # Append only the derived columns; never repeat that algorithm run.
    for key,row in list(finished.items()):
        updated=enriched(row,finished)
        if any(str(updated[field])!=str(row.get(field,"")) for field in PAIR_FIELDS):
            append(updated);finished[key]=updated;latest[key]=updated


def paired(finished,method,reference,*,prefix="final",reference_prefix=None):
    reference_prefix=reference_prefix or prefix
    values=[]
    for (name,kind),row in finished.items():
        other=finished.get((name,reference))
        if kind==method and feasible(row,prefix) and feasible(other,reference_prefix):
            value,baseline=float(row[prefix+"_cmax_s"]),float(other[reference_prefix+"_cmax_s"])
            delta,pct=difference(value,baseline)
            values.append((name,delta,pct,math.isclose(value,baseline,rel_tol=1.e-9,abs_tol=1.e-7)))
    return dict(n=len(values),wins=sum(delta<0 and not tied for _,delta,_,tied in values),
        ties=sum(tied for *_,tied in values),losses=sum(delta>0 and not tied for _,delta,_,tied in values),
        mean_delta_s=mean(v[1] for v in values) if values else None,
        median_delta_s=median(v[1] for v in values) if values else None,
        mean_relative_pct=mean(v[2] for v in values) if values else None,
        median_relative_pct=median(v[2] for v in values) if values else None)


def number(value):
    return "—" if value is None else f"{value:.3f}"


def summarize(items,finished,latest,environment=None):
    total=len(items)
    lines=["# S3a-only：200个独立VALIDATION排样的A/B/C配对验证","",
        "A=完整HGA-K2；B=first_feasible独立初始化+GNN；C=同一次A运行的initial_candidate+同一GNN重构。",
        "B/C默认只读使用已有gnn_vns_br_hga_k2_0p5m_s3a.pt（GAT-2）；本入口不执行教师、标签生成或训练。",
        f"固定种子{SEED}，原500例按原子任务数分10层，各层抽20例；排除已有六例S3a Pilot。TRAIN/TEST不参与。",
        "NATIVE_TCP_S3A_ONLY_V1 / TCP_SCOPE_V1，SD=3.5m、DD=3.0m；直接复用原生调度结果，不追加认证或最终重调度。","",
        "## 完成状态和端到端结果","",
        "| 方案 | 完成/目标 | 可行数(完成例中比例) | 死锁 | 其他算法失败 | 执行错误待重试 | 尚未完成 | 平均端到端秒 | 中位端到端秒 | 平均原生调用 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        rows=[row for (name,kind),row in finished.items() if kind==method]
        counts=Counter(row["final_status"] for row in rows)
        errors=sum(key not in finished and key[1]==method and row.get("final_status")=="ERROR"
                   for key,row in latest.items())
        valid=counts["FEASIBLE"];ratio=f"{100.*valid/len(rows):.1f}%" if rows else "—"
        times=[float(row["end_to_end_runtime_s"]) for row in rows]
        calls=[int(row["end_to_end_native_evaluations"]) for row in rows]
        lines.append(f"| {method} | {len(rows)}/{total} | {valid} ({ratio}) | {counts['DEADLOCK']} | "
            f"{len(rows)-valid-counts['DEADLOCK']} | {errors} | {total-len(rows)} | "
            f"{number(mean(times) if times else None)} | {number(median(times) if times else None)} | "
            f"{number(mean(calls) if calls else None)} |")
    missing=sum(row["final_status"]=="NO_FEASIBLE_HGA_INIT" for (name,method),row in finished.items() if method=="C")
    c_rows=[row for (name,method),row in finished.items() if method=="C" and row["final_status"]!="NO_FEASIBLE_HGA_INIT"]
    lines.extend(["",f"C缺少可行HGA初始方案：{missing}例，单列为NO_FEASIBLE_HGA_INIT，不计为派工死锁。",
        "正常算法失败保留并跳过；ERROR和不完整项下次命令重试。尚未完成的项不计为算法失败。",
        "C的端到端时间/调用数包含共享A初始化；runtime_s为C自身恢复+重构成本，search_runtime_s仅为重构循环。",
        "A初始化耗时记录从现有评价器开始到初始化结束的elapsed，包含建表/预处理；A搜索耗时为总耗时减去该完整初始化成本。",
        f"C已实际重构{len(c_rows)}例：平均自身耗时{number(mean(float(row['runtime_s']) for row in c_rows) if c_rows else None)}秒，"
        f"平均重构耗时{number(mean(float(row['search_runtime_s']) for row in c_rows) if c_rows else None)}秒。",
        "A固定200000有效子代、不按时间提前停止；B初始化上限5秒；B/C重构各175秒、最多200轮。它们并非相同搜索预算。",
        "同例B/C在初始化结束后重新设置相同重构随机种子，初始化消耗的随机数不影响重构起点。",
        "各进程仅一次编译预热和加载已有模型，不包含在逐例在线耗时中。","",
        "微例未覆盖的HGA JIT编译如在首例发生，仍计入该例原始时间，不额外扣除；不同搜索预算下不作严格同预算提速结论。","",
        "## 共同可行排样的Cmax配对","",
        "统一为本方案减参照，负值表示本方案Cmax更低。百分比先逐例计算，再求均值/中位数。","",
        "| 比较 | 共同可行 | 胜/平/负 | 平均差秒 | 中位差秒 | 平均相对变化% | 中位相对变化% |",
        "|---|---:|---|---:|---:|---:|---:|"])
    comparisons={}
    for method,reference in (("B","A"),("C","A"),("C","B")):
        stats=paired(finished,method,reference);comparisons[method,reference]=stats
        lines.append(f"| {method}−{reference} | {stats['n']} | {stats['wins']}/{stats['ties']}/{stats['losses']} | "
            f"{number(stats['mean_delta_s'])} | {number(stats['median_delta_s'])} | "
            f"{number(stats['mean_relative_pct'])} | {number(stats['median_relative_pct'])} |")
    lines.extend(["","## 初值与各自重构降幅","",
        "| 比较 | 配对数 | 胜/平/负 | 平均差秒 | 中位差秒 | 平均相对变化% | 中位相对变化% |",
        "|---|---:|---|---:|---:|---:|---:|"])
    initial=paired(finished,"C","B",prefix="initial")
    gains={method:paired(finished,method,method,reference_prefix="initial") for method in ("B","C")}
    for label,stats in [("C初值−B初值",initial),*((f"{method}终值−自身初值",gains[method]) for method in ("B","C"))]:
        lines.append(f"| {label} | {stats['n']} | {stats['wins']}/{stats['ties']}/{stats['losses']} | "
            f"{number(stats['mean_delta_s'])} | {number(stats['median_delta_s'])} | "
            f"{number(stats['mean_relative_pct'])} | {number(stats['median_relative_pct'])} |")
    lines.extend(["","## 本轮三个问题","",
        "1. B对A：独立GNN的端到端结果见共同可行表，同时保留全部算法失败，不能只看可行子集。",
        "2. C对A：C严格使用A初始化快照，比较两种搜索的终值；A的遗传搜索预算与GNN时间预算不同。",
        "3. C对B：同一GNN、更换初始化后的收益由终值、初值及各自降幅共同判断。"])
    if len(finished)!=total*3:
        lines.append(f"当前仅完成{len(finished)}/{total*3}个组合，证据尚不足以作出200例总体结论；未执行的正式实验不能由测试或训练指标替代。")
        if environment and environment.get("hostname","").upper()=="LAPTOP-QE98CMQQ":
            lines.append("当前检查发生在8核本地笔记本，未连接远程HPC。增量入口、固定清单及已有训练材料已放入现有DRL_HPC_TRAIN_PACKAGE；正式验证需在目标HPC执行commands\\run_s3a_validation_200.cmd。")
    else:
        ca,ba,cb=comparisons["C","A"],comparisons["B","A"],comparisons["C","B"]
        if (ca["n"] and ba["n"] and ca["wins"]>ca["n"]/2 and ba["losses"]>ba["n"]/2
            and cb["n"] and cb["wins"]>cb["n"]/2 and initial["n"] and initial["median_delta_s"]<0
            and gains["C"]["n"] and gains["C"]["median_delta_s"]<0):
            lines.append("在本批共同可行样本及实际预算内，C多数优于A和B、B多数落后于A，C初值更低且C自身重构降幅的中位数为负；这些配对结果支持‘GNN能改善从HGA初始化出发的解，独立初始化拖累端到端表现’的解释。上表同时给出B自身降幅及全部失败比例，不能将相关性推广为其他数据或预算下的因果结论。")
        else:
            lines.append("本批数据未同时满足C多数优于A/B、B多数落后于A、C初值更低且C自身重构有中位改善的证据条件，不能直接归因于独立初始化拖累；结论仅限本批200例及实际预算。")
    lines.extend(["","逐例差值与相对百分比保存在results.csv；失败Cmax留空。文件可能保留ERROR尝试及仅补齐配对列的修订行，统计按(layout_id, method)最后一条完整结果去重，不重跑已完成组合。",
        "A的initial_solution/final_solution使用原有solution_record格式；C严格核对归属、四条路线、连续合并、方向和初始Cmax，恢复仅调用一次原生TCP并计数。"])
    if environment:lines.extend(["","当前检查环境（正式结果的运行环境逐行保存在CSV中）：",f"`{base.json_text(environment)}`"])
    SUMMARY.parent.mkdir(parents=True,exist_ok=True);base.write_text(SUMMARY,"\n".join(lines)+"\n")


def next_method(item,finished,attempted):
    name=item["name"]
    for method in METHODS:
        key=name,method
        if key in finished or key in attempted:continue
        if method=="C" and (name,"A") not in finished:continue
        return method
    return None


def run(items,environment,epoch):
    ensure_csv();finished,latest=read_outcomes(items,epoch);refresh_derived(finished,latest)
    pending=deque(item for item in items if next_method(item,finished,set()))
    if not pending:
        summarize(items,finished,latest,environment);return True
    peak=max((float(row["worker_peak_rss_mb"]) for row in latest.values() if positive(row.get("worker_peak_rss_mb"))),default=None)
    chosen=base.worker_count(environment,peak);pool_limit=chosen;active={};attempted=set();stopping=False
    print("S3A_RUN",base.json_text(dict(completed=len(finished),target=3*len(items),workers=chosen,environment=environment)),flush=True)
    pool=ProcessPoolExecutor(max_workers=chosen,initializer=worker_init)
    try:
        while pending or active:
            try:
                while pending and len(active)<chosen and not stopping:
                    item=pending.popleft();method=next_method(item,finished,attempted)
                    if method is None:continue
                    attempted.add((item["name"],method))
                    context=dict(environment,workers_at_submission=chosen)
                    future=pool.submit(run_case,(item,method,finished.get((item["name"],"A")),context))
                    active[future]=(item,method)
                if not active:break
                ready,_=wait(active,timeout=30.,return_when=FIRST_COMPLETED)
                if not ready:print("S3A_WAIT",len(active),"active",len(finished),"/",3*len(items),flush=True)
                # Persist successful ready phases before propagating a failure in
                # another process, so a finished A is not discarded with that pool.
                ready=sorted((future for future in active if future.done()),
                    key=lambda future:not future.cancelled() and isinstance(future.exception(),BrokenProcessPool))
                for future in ready:
                    if future.cancelled():active.pop(future);continue
                    item,method=active[future]
                    try:row=future.result()
                    except BrokenProcessPool:raise  # Nothing unexecuted is counted as a completed experiment.
                    except Exception as error:
                        row=new_row(item,method,environment);row.update(termination_reason="ERROR",error=repr(error))
                    if row.get("layout_id")!=item["name"] or row.get("method")!=method:raise RuntimeError("worker returned another case")
                    row=enriched(row,finished);append(row);active.pop(future)
                    key=item["name"],method;latest[key]=row
                    if complete(row,item,method,epoch):finished[key]=row
                    elif row.get("final_status")!="ERROR":
                        print("S3A_INCOMPLETE",item["name"],method,"saved for inspection; rerun to retry",flush=True)
                    refresh_derived(finished,latest)
                    if positive(row.get("worker_peak_rss_mb")):
                        peak=max(peak or 0.,float(row["worker_peak_rss_mb"]));chosen=min(pool_limit,base.worker_count(environment,peak))
                    if not stopping and next_method(item,finished,attempted):pending.appendleft(item)
                    print("S3A_PROGRESS",len(finished),"/",3*len(items),item["name"],method,row["final_status"],row.get("runtime_s"),flush=True)
                    summarize(items,finished,latest,environment)
            except KeyboardInterrupt:
                stopping=True;pending.clear()
                for future in list(active):
                    if future.cancel():active.pop(future)
                print("S3A_STOP: no new work; finishing and saving active phases. Rerun the same CMD to resume.",flush=True)
    finally:
        pool.shutdown(wait=True,cancel_futures=True);summarize(items,finished,latest,environment)
    if stopping:return False
    if len(finished)!=3*len(items):raise RuntimeError("ERROR/incomplete combinations remain; rerun the same CMD to retry only those items")
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("audit","run","summary"),default="audit")
    parser.add_argument("--workers",type=int,default=56,help="maximum allocated, memory-limited single-thread processes")
    args=parser.parse_args();environment=base.resource_info(args.workers)
    import torch
    environment.update(torch=torch.__version__,timing="per-case native algorithm runtime; worker startup/model loading/synthetic compile warm-up excluded")
    print("S3A_ENVIRONMENT",base.json_text(environment),flush=True)
    items=selection();ensure_csv()
    if args.stage=="run":
        if environment["hostname"].upper()=="LAPTOP-QE98CMQQ":raise RuntimeError("formal experiments must run on the HPC, not the local laptop")
        model,checkpoint=model_data();epoch=checkpoint["learning"]["full_gnn"]["selected_epoch"];del model
        return 0 if run(items,environment,epoch) else 130
    epoch=None
    if args.stage=="audit":
        model,checkpoint=model_data();epoch=checkpoint["learning"]["full_gnn"]["selected_epoch"];del model
        print("S3A_MODEL",base.json_text(dict(path=str(pipeline.MODEL),gat_layers=2,selected_epoch=epoch,
            policy=SCOPE.reference_scheduler_policy_id,existing_only=True)),flush=True)
    finished,latest=read_outcomes(items,epoch);refresh_derived(finished,latest);summarize(items,finished,latest,environment)
    print("S3A_SELECTION",base.json_text(dict(selected=len(items),strata=dict(Counter(item["stratum"] for item in items)),
        excluded=[name for name,_ in pipeline.S3A_CASES],completed=len(finished),target=len(items)*3)),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())

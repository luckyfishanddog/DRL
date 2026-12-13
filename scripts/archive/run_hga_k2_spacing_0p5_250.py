"""250 existing 0.5m layouts: saved HGA, VND-K2, and TCP-GI plus VND-K2."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"scripts"), str(Path(__file__).resolve().parent)]
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for _name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import mrta_baselines.hga as hga
import run_hga_tcp_candidate_cap_2_spacing_0p3_500 as shared

base = shared.base
CONFIG, SCOPE, SEED = base.CONFIG, base.SCOPE, base.SEED
SETTINGS, K2_SETTINGS = base.SETTINGS, base.K2_SETTINGS
A, B, C = "HGA-original", "HGA-K2-original", "HGA-K2-TCP-GI"
METHODS = {A:"original", B:"original", C:"tcp_gi"}
COMPARISONS = ((A,B), (A,C), (B,C))
SOURCE = ROOT/"results/tcp_event_v1/hga_iafgi_spacing_0p5_500_layouts.jsonl"
HISTORY = ROOT/"results/tcp_event_v1/hga_original_spacing_0p5_500.csv"
RESULTS = ROOT/"results/tcp_event_v1/hga_k2_spacing_0p5_250"
CSV_PATH = RESULTS/"results.csv"
SELECTION_PATH = RESULTS/"layout_selection.csv"
SUMMARY_PATH = RESULTS/"summary.md"
EXCLUDED = "hga_iafgi_0p5_0361"
PHASES, COUNTS = shared.PHASES, shared.COUNTS
read_csv, write_csv, put_phase = shared.read_csv, shared.write_csv, shared.put_phase
FIELDS = ("layout_id","geometry_seed","spacing_m","atomic_task_count","size_stratum",
    "method","init_mode","seed","initialization_rule","tcp_feedback","vnd_tcp_candidate_cap",
    "tcp_gi_candidate_cap","parameters","scientific_configuration","scientific_parameters",
    "scope_id","evaluation_policy","result_source","history_source","status","iterations",
    "termination_reason","runtime_s","initialization_runtime_s","search_runtime_s",
    "reference_calls","vnd_native_candidate_evaluations","tcp_gi_candidate_evaluations",
    "initialization_feasible","initial_cmax_s","initialization_diagnostics_source",
    "initialization_diagnostic_runtime_s","initialization_diagnostic_error",
    *(phase+"."+key for phase in PHASES for key in COUNTS),
    "final_feasible","final_deadlock","terminal_failure_reason","native_cmax_s",
    "runtime_environment","worker_peak_rss_mb","error")
SELECTION_FIELDS = ("layout_id","geometry_seed","atomic_task_count","size_stratum",
    "spacing_m","history_matched","history_source","reused_B")


def row_key(row):
    return row["method"], row["layout_id"], int(row["seed"])


def common_row(item, method):
    return dict.fromkeys(FIELDS, "") | dict(
        layout_id=item["raw"]["layout_id"], geometry_seed=item["raw"]["geometry_seed"],
        spacing_m=.5, atomic_task_count=item["atoms"], size_stratum=item["stratum"],
        method=method, init_mode=METHODS[method], seed=SEED, initialization_rule="peak",
        tcp_feedback="offspring_only" if method==A else "vnd_cap_2",
        vnd_tcp_candidate_cap="None" if method==A else 2,
        tcp_gi_candidate_cap=2 if method==C else 0,
        parameters=base.json_text(asdict(SETTINGS if method==A else K2_SETTINGS)),
        scientific_configuration=CONFIG.configuration_id,
        scientific_parameters=base.json_text(CONFIG.scientific_mapping()),
        scope_id=SCOPE.scope_id, evaluation_policy=SCOPE.reference_scheduler_policy_id,
        tcp_gi_candidate_evaluations=0, status="ERROR", iterations=0, termination_reason="ERROR")


def initial_complete(row):
    if not shared.initial_complete(row):
        return False
    if row["method"]!=A and int(row["initialization_feasible"]):
        try:
            return math.isfinite(float(row["initial_cmax_s"])) and float(row["initial_cmax_s"])>0
        except (ValueError, TypeError):
            return False
    return True


def full_complete(row):
    try:
        method=row["method"]
        if (method not in METHODS or row["init_mode"]!=METHODS[method]
            or int(row["seed"])!=SEED or float(row["spacing_m"])!=.5
            or row["layout_id"]==EXCLUDED or row["initialization_rule"]!="peak"
            or not base.matching_parameters(row["parameters"], SETTINGS if method==A else K2_SETTINGS)
            or row["scientific_configuration"]!=CONFIG.configuration_id
            or json.loads(row["scientific_parameters"])!=CONFIG.scientific_mapping()
            or row["scope_id"]!=SCOPE.scope_id
            or row["evaluation_policy"]!=SCOPE.reference_scheduler_policy_id
            or int(row["iterations"])!=200000 or row["termination_reason"]!="ITERATION_LIMIT"
            or row["status"] not in ("FEASIBLE","NO_FEASIBLE_AFTER_FULL_BUDGET") or row.get("error")):
            return False
        if method==A:
            if (row["tcp_feedback"]!="offspring_only"
                or str(row["vnd_tcp_candidate_cap"])!="None"
                or int(row["vnd_native_candidate_evaluations"])!=0
                or int(row["search.native_evaluations"])!=200000):
                return False
        elif row["tcp_feedback"]!="vnd_cap_2" or int(row["vnd_tcp_candidate_cap"])!=2:
            return False
        gi=int(row["tcp_gi_candidate_evaluations"])
        if int(row["tcp_gi_candidate_cap"])!=(2 if method==C else 0):
            return False
        if (gi<0 or gi>2*K2_SETTINGS.mu*int(row["atomic_task_count"])
            or (method!=C and gi) or (method==C and gi==0)):
            return False
        counts=[int(row["search."+key]) for key in COUNTS if row["search."+key]!=""]
        if min(counts)<0 or sum(counts[1:])!=counts[0]:
            return False
        feasible=int(row["final_feasible"])
        if (feasible!=int(row["status"]=="FEASIBLE")
            or int(row["final_deadlock"])!=int(not feasible and row["terminal_failure_reason"]=="dispatch_deadlock")):
            return False
        if not feasible and not row["terminal_failure_reason"]:
            return False
        for name in ("runtime_s","initialization_runtime_s","search_runtime_s"):
            if row[name]=="" and method==A and name=="search_runtime_s":
                continue
            value=float(row[name])
            if not math.isfinite(value) or value<0:
                return False
        if float(row["runtime_s"])<=0:
            return False
        return not feasible or (math.isfinite(float(row["native_cmax_s"])) and float(row["native_cmax_s"])>0)
    except (KeyError, ValueError, TypeError, OverflowError):
        return False


def legacy_records():
    rows=read_csv(HISTORY)
    if len(rows)!=500 or len({row["layout_id"] for row in rows})!=500:
        raise ValueError("need the original 500 distinct saved HGA-original results")
    return {row["layout_id"]:row for row in rows}


def matched_history(item, history):
    row=history.get(item["raw"]["layout_id"])
    if row is None or not base.legacy_complete_row(row,spacing=.5):
        return None
    try:
        if (int(row["geometry_seed"])!=item["raw"]["geometry_seed"]
            or int(row["atomic_task_count"])!=item["atoms"]
            or int(row["search_native_evaluations"])!=200000
            or int(row.get("vnd_native_candidate_evaluations") or 0)!=0):
            return None
        # New unlimited TCP-VND is not evidence for the historical path.
        if ("vnd_tcp_candidate_cap" in json.loads(row["parameters"])
            and "vnd_native_candidate_evaluations" not in row):
            return None
        return row
    except (ValueError, TypeError, KeyError):
        return None


def selected_layouts(history):
    pool=base.select_existing_layouts(sources={.5:SOURCE},per_stratum=50)
    matched={item["raw"]["layout_id"]:matched_history(item,history) for item in pool}
    selected=[]
    for layer in range(10):
        group=pool[layer*50:(layer+1)*50];used=set()
        for point in range(25):
            start=(2*point+1)*len(group)//50
            chosen=next((item for item in group[start:]+group[:start]
                if item["raw"]["layout_id"]!=EXCLUDED
                and item["raw"]["layout_id"] not in used
                and matched[item["raw"]["layout_id"]] is not None),None)
            if chosen is None:
                raise ValueError(f"stratum {layer+1} lacks 25 matched histories after exclusion")
            used.add(chosen["raw"]["layout_id"]);selected.append(chosen)
    print("HGA_0P5_HISTORY_MATCHED",sum(row is not None for row in matched.values()),"/500",flush=True)
    return selected


def reusable_B(items):
    by_name={item["raw"]["layout_id"]:item for item in items}
    result={}
    for row in read_csv(base.CSV_PATH):
        item=by_name.get(row["layout_id"])
        if float(row["spacing_m"])!=.5 or item is None or not base.complete_row(row):
            continue
        if (int(row["geometry_seed"])!=item["raw"]["geometry_seed"]
            or int(row["atomic_task_count"])!=item["atoms"]
            or int(row["size_stratum"])!=item["stratum"]):
            raise ValueError("saved K2 differs from selected input")
        if row["layout_id"] in result:
            raise ValueError("duplicate complete reusable K2 layout")
        result[row["layout_id"]]=row
    return result


def import_A(item, saved):
    row=common_row(item,A)
    row.update(status=saved["status"], iterations=saved["iterations"],
        termination_reason=saved["termination_reason"], result_source="legacy_history",
        history_source=HISTORY.relative_to(ROOT).as_posix(), parameters=saved["parameters"],
        initialization_feasible=saved["initial_feasible"],
        initialization_diagnostics_source="historical_tcp_diagnostics",
        initial_cmax_s=saved.get("initial_cmax_s",""),
        runtime_s=saved["runtime_s"], initialization_runtime_s=saved["initialization_runtime_s"],
        search_runtime_s=saved.get("search_runtime_s") or "",
        reference_calls=saved.get("reference_calls") or saved.get("coordination_calls",""),
        vnd_native_candidate_evaluations=0, final_feasible=int(saved["status"]=="FEASIBLE"),
        final_deadlock=saved["final_deadlock"],
        terminal_failure_reason="" if saved["status"]=="FEASIBLE" else saved["terminal_failure_reason"] or "unknown",
        native_cmax_s=saved["native_cmax_s"] if saved["status"]=="FEASIBLE" else "",
        runtime_environment=saved.get("runtime_environment",""),
        worker_peak_rss_mb=saved.get("worker_peak_rss_mb",""))
    for phase in PHASES:
        put_phase(row,phase,{key:saved[phase+"_"+("feasible_evaluations" if key=="feasible" else key)]
                            for key in base.OUTCOMES+("native_evaluations",)})
    if not full_complete(row) or not initial_complete(row):
        raise ValueError("incomplete historical A result")
    return row


def import_B(item,saved):
    row=common_row(item,B)
    row.update({key:value for key,value in saved.items() if key in FIELDS})
    row.update(method=B,init_mode="original",result_source="reused_k2_100",
        history_source=base.CSV_PATH.relative_to(ROOT).as_posix(),
        initialization_diagnostics_source="pending")
    put_phase(row,"initialization",None)
    put_phase(row,"search",{key:saved["search."+key] for key in base.COUNTS})
    if not full_complete(row):
        raise ValueError("incomplete reusable B result")
    return row


def load_results(items):
    expected={item["raw"]["layout_id"]:item for item in items}
    completed,latest={},{}
    for row in read_csv(CSV_PATH):
        item=expected.get(row["layout_id"])
        if item is None or any(int(row[key])!=value for key,value in (
            ("geometry_seed",item["raw"]["geometry_seed"]),("atomic_task_count",item["atoms"]),
            ("size_stratum",item["stratum"]))):
            raise ValueError("saved result differs from selected input")
        key=row_key(row)
        latest[key]=row
        if full_complete(row):
            previous=completed.get(key)
            if previous is None or initial_complete(row) or not initial_complete(previous):
                completed[key]=row
    return completed,latest


def prepare():
    if hga._FIXED_INITIALIZATION_SHORTEST:
        raise ValueError("this experiment requires the existing shortest=False rule")
    history=legacy_records()
    items=selected_layouts(history)
    if SELECTION_PATH.exists():
        rows=read_csv(SELECTION_PATH)
        planned=[(item["raw"]["layout_id"],item["raw"]["geometry_seed"],item["atoms"],item["stratum"]) for item in items]
        saved=[(row["layout_id"],int(row["geometry_seed"]),int(row["atomic_task_count"]),int(row["size_stratum"])) for row in rows]
        if saved!=planned:
            raise ValueError("saved cohort differs from deterministic selection")
    else:
        reused=reusable_B(items)
        results=[];selection=[]
        for item in items:
            name=item["raw"]["layout_id"]
            results.append(import_A(item,matched_history(item,history)))
            if name in reused:
                results.append(import_B(item,reused[name]))
            selection.append(dict(layout_id=name,geometry_seed=item["raw"]["geometry_seed"],
                atomic_task_count=item["atoms"],size_stratum=item["stratum"],spacing_m=.5,
                history_matched=1,history_source=HISTORY.relative_to(ROOT).as_posix(),
                reused_B=int(name in reused)))
        if CSV_PATH.exists() and CSV_PATH.stat().st_size:
            raise ValueError("results exist without the selected cohort")
        write_csv(SELECTION_PATH,SELECTION_FIELDS,selection)
        write_csv(CSV_PATH,FIELDS,results)
    if (len(items)!=250 or len({item["raw"]["layout_id"] for item in items})!=250
        or Counter(item["stratum"] for item in items)!={layer:25 for layer in range(1,11)}):
        raise ValueError("need 250 distinct layouts, 25 per size stratum")
    completed,_=load_results(items)
    if sum(key[0]==A for key in completed)!=250:
        raise ValueError("not all 250 A histories are complete")
    return items


def pending_jobs(items,completed):
    full=[];diagnostics=[]
    for item in items:
        for method in (B,C):
            saved=completed.get((method,item["raw"]["layout_id"],SEED))
            if saved is None:
                full.append(dict(item=item,method=method,initialization_only=False,saved=None))
            elif not initial_complete(saved):
                diagnostics.append(dict(item=item,method=method,initialization_only=True,saved=saved))
    # Diagnostic replays do not prewarm kernels before the new timed full runs.
    return full+diagnostics


def run_job(job,environment):
    item,method,init_only=job["item"],job["method"],job["initialization_only"]
    if method not in (B,C):
        raise ValueError("A must only be read from completed history")
    row=dict(job["saved"]) if init_only else common_row(item,method)
    started=time.perf_counter()
    try:
        if hga._FIXED_INITIALIZATION_SHORTEST:
            raise ValueError("shortest rule changed")
        with open(os.devnull,"w") as sink,redirect_stdout(sink):
            result=base.run_adapted_hga(item["taskset"].parents,CONFIG,K2_SETTINGS,
                seed=SEED,time_limit=math.inf,scope=SCOPE,checkpoints=(),certify=False,
                candidate_evaluator=base.priority_schedule,fixed_taskset=item["taskset"],
                init_mode=METHODS[method],initialization_only=init_only)
        diag=result.tcp_diagnostics
        gi=int(result.accounting["tcp_gi_candidate_evaluations"])
        if (result.certifier_calls or gi>2*K2_SETTINGS.mu*item["atoms"]
            or (method==B and gi) or (method==C and gi==0)):
            raise RuntimeError("unexpected certification or TCP-GI insertion accounting")
        if result.accounting["vnd_native_candidate_evaluations"]>2*result.accounting["vnd_unique_calls"]:
            raise RuntimeError("VND TCP candidate cap exceeded")
        if result.reference_calls!=sum(diag[phase]["native_evaluations"] for phase in PHASES):
            raise RuntimeError("partial insertions were mixed into full-individual phase accounting")
        initial=result.initial_candidate
        initial_schedule=initial.schedule if initial is not None else None
        initial_feasible=bool(diag["initialization_feasible"])
        if initial_feasible!=bool(initial_schedule is not None and initial_schedule.feasible):
            raise RuntimeError("initialization feasibility must come from a complete individual")
        if init_only:
            if result.iterations!=0 or result.termination_reason!="INITIALIZATION_ONLY":
                raise RuntimeError("initialization diagnostic entered GA")
            expected=int(row["reference_calls"])-int(row["search.native_evaluations"])
            if int(diag["initialization"]["native_evaluations"])!=expected:
                raise RuntimeError("initialization replay differs from the saved full run")
            row.update(initialization_diagnostic_runtime_s=result.actual_runtime,
                initialization_diagnostics_source="initialization_only_rerun",
                initialization_diagnostic_error="")
        else:
            feasible=bool(result.schedule is not None and result.schedule.feasible)
            terminal=diag.get("terminal_failure") or {}
            reason="" if feasible else terminal.get("reason") or "unknown"
            full=result.iterations==200000 and result.termination_reason=="ITERATION_LIMIT"
            row.update(status=("FEASIBLE" if feasible else "NO_FEASIBLE_AFTER_FULL_BUDGET") if full else "INCOMPLETE",
                result_source="new_full_run",iterations=result.iterations,termination_reason=result.termination_reason,
                runtime_s=result.actual_runtime,initialization_runtime_s=result.initialization_time,
                search_runtime_s=result.search_time,reference_calls=result.reference_calls,
                vnd_native_candidate_evaluations=result.accounting["vnd_native_candidate_evaluations"],
                tcp_gi_candidate_evaluations=gi,final_feasible=int(feasible),
                final_deadlock=int(not feasible and reason=="dispatch_deadlock"),
                terminal_failure_reason=reason,native_cmax_s=result.schedule.cmax if feasible else "",
                runtime_environment=base.json_text(environment),initialization_diagnostics_source="full_run")
            put_phase(row,"search",diag["search"])
            if not full_complete(row):
                row["error"]="not a completed prescribed 200000-offspring run"
        row.update(initialization_feasible=int(initial_feasible),
            initial_cmax_s=initial_schedule.cmax if initial_feasible else "")
        put_phase(row,"initialization",diag["initialization"])
        if not initial_complete(row):
            raise RuntimeError("inconsistent initialization statistics")
    except Exception as error:
        if init_only:
            row["initialization_diagnostic_error"]=repr(error)
        else:
            row.update(status="ERROR",error=repr(error),runtime_s=time.perf_counter()-started,
                       final_feasible="",final_deadlock="",native_cmax_s="")
    row["worker_peak_rss_mb"]=base.peak_working_set_mb()
    return row


def environment_key(row):
    try:
        saved=json.loads(row.get("runtime_environment") or "null")
        if not isinstance(saved,dict):
            return None
        keys=("hostname","cpu_model","os","python","numpy","numba","threads_per_worker")
        if any(saved.get(key) in (None,"") for key in keys):
            return None
        return tuple(str(saved[key]).strip() for key in keys)
    except (ValueError,TypeError):
        return None


def summarize(items):
    completed,latest=load_results(items)
    groups={method:[row for key,row in completed.items() if key[0]==method] for method in METHODS}
    def pair_rows(first,second):
        return [(completed[(first,item["raw"]["layout_id"],SEED)],
                 completed[(second,item["raw"]["layout_id"],SEED)]) for item in items
                if (first,item["raw"]["layout_id"],SEED) in completed
                and (second,item["raw"]["layout_id"],SEED) in completed]
    def frac(value,total):
        return "未记录/无样本" if not total else f"{value}/{total} ({100.*value/total:.3f}%)"
    def two(values):
        return "未记录/无样本" if not values else f"{mean(values):.6f} / {median(values):.6f}"
    def finite_values(rows,key):
        return [float(row[key]) for row in rows if row.get(key) not in ("",None)
                and math.isfinite(float(row[key]))]
    header="|指标|"+"|".join(METHODS)+"|"
    separator="|---|---:|---:|---:|"
    lines=["# 0.5m：250组HGA-original、K2-original与K2-TCP-GI", "",
        "A为历史每完整子代一次TCP；B为original初始化+VND K=2；C为TCP-GI插入K=2+VND K=2。当前None不是旧版一次TCP，本次不运行None。",
        "原500个排样按当前原子任务数量及layout_id排序，10层各50个，每层中点均匀抽取25个，同层顺延替换排除0361和不匹配历史；不按实验结果挑选。",
        "阶段性报告按各组实际完成数显示比例，未完成不算失败。250例全部完成后比例分母为250。CSV按(method,layout_id,seed)读取最新完整记录，同键初始化补充不计为额外完整运行。",
        "初始化统计包含20个完整个体及原有VND；TCP-GI部分插入评价只单列计数，不分类为完整调度死锁，不加入阶段评价总数。",
        "旧20组shortest规则检查不重跑，40条rule_check不计入本次实验；两组新运行均保持shortest=False。",
        "", "## 表1：初始化结果", "", header,separator]
    initial={method:[row for row in groups[method] if initial_complete(row)] for method in METHODS}
    lines.append("|有完整初始化统计|"+ "|".join(str(len(initial[m]))+"/250" for m in METHODS)+"|")
    def phase_table(phase,rows_by_method):
        counts={method:{key:sum(int(row[phase+"."+key]) for row in rows_by_method[method]
                                 if row[phase+"."+key] not in ("",None)) for key in COUNTS} for method in METHODS}
        for label,key in (("原生TCP评价","native_evaluations"),("派工死锁","dispatch_deadlock"),
            ("初始TCP冲突","initial_tcp_conflict"),("可行评价","feasible"),
            ("数值异常（已记录）","numeric_failure"),("未分类","unclassified")):
            cells=[]
            for method in METHODS:
                value=counts[method]
                cells.append("未记录/无样本" if not rows_by_method[method] else str(value[key])
                    if key=="native_evaluations" else frac(value[key],value["native_evaluations"]))
            lines.append("|"+label+"|"+"|".join(cells)+"|")
    phase_table("initialization",initial)
    lines.append("|初始化可行排样及可行率|"+ "|".join(frac(sum(int(r["initialization_feasible"]) for r in initial[m]),
                                                                 len(initial[m])) for m in METHODS)+"|")
    lines.append("|完整可行初解Cmax均值 / 中位(s)|"+ "|".join(two([float(r["initial_cmax_s"]) for r in initial[m]
        if int(r["initialization_feasible"]) and r["initial_cmax_s"]!=""]) for m in METHODS)+"|")
    lines.append("|TCP-GI部分插入TCP评价|不适用|不适用|"+
                 (str(sum(int(r["tcp_gi_candidate_evaluations"]) for r in groups[C])) if groups[C] else "未记录/无样本")+"|")
    lines += ["", "## 表2：搜索阶段", "", header,separator]
    phase_table("search",groups)
    lines += ["", "## 表3：最终可行性", "", header,separator]
    lines.append("|完整完成|"+ "|".join(str(len(groups[m]))+"/250" for m in METHODS)+"|")
    lines.append("|最终可行|"+ "|".join(frac(sum(int(r["final_feasible"]) for r in groups[m]),len(groups[m])) for m in METHODS)+"|")
    for reason,label in (("dispatch_deadlock","终局派工死锁"),("initial_tcp_conflict","终局初始TCP冲突"),("other","其他/未知失败")):
        cells=[]
        for method in METHODS:
            failed=[row for row in groups[method] if not int(row["final_feasible"])]
            number=sum(row["terminal_failure_reason"]==reason if reason!="other" else
                       row["terminal_failure_reason"] not in ("dispatch_deadlock","initial_tcp_conflict") for row in failed)
            unknown=sum(row["terminal_failure_reason"] in ("","unknown") for row in failed)
            cells.append(f"已记录{number}，另有{unknown}例原因未知，率不可确定" if reason!="other" and unknown
                         else frac(number,len(groups[method])))
        lines.append("|"+label+"|"+"|".join(cells)+"|")
    lines += ["", "终局失败原因只读terminal_failure，绝不使用first_failure。", "",
        "|配对（前→后）|完整配对|两者均可行|仅前者|仅后者|均失败|",
        "|---|---:|---:|---:|---:|---:|"]
    statistics={}
    for first,second in COMPARISONS:
        pairs=pair_rows(first,second)
        stats=shared.pair_statistics(pairs);statistics[(first,second)]=stats
        outcomes=stats["outcomes"]
        lines.append(f"|{first} → {second}|{len(pairs)}/250|{outcomes['both']}|{outcomes['old_only']}|{outcomes['k2_only']}|{outcomes['neither']}|")
    lines += ["", "## 表4：运行时间", "",
        "单位秒，各格均值 / 中位数。A的精确search_runtime_s未记录时保持空缺，不用总时间减初始化时间补造。A的历史硬件与本次不同，仅作跨环境参考，不宣称同机加速。",
        "B复用的完整结果来自既有HPC批次，其完整计时保持原值。B/C是否同机以实际环境记录一致数为准；即使同机，分批、并发负载和首次JIT也会影响时间。初始化补诊断的耗时单列，不加入完整运行时间。",
        "", header,separator]
    for label,key in (("总运行时间","runtime_s"),("初始化时间","initialization_runtime_s"),("精确搜索时间","search_runtime_s")):
        lines.append("|"+label+"|"+ "|".join(two(finite_values(groups[m],key)) for m in METHODS)+"|")
    for label,key in (("VND候选TCP评价总数","vnd_native_candidate_evaluations"),("完整调度reference_calls","reference_calls")):
        lines.append("|"+label+"|"+ "|".join(str(sum(int(r[key]) for r in groups[m] if r[key]!=""))
                                          if groups[m] else "未记录/无样本" for m in METHODS)+"|")
    bc_pairs=pair_rows(B,C)
    same=sum(environment_key(a) is not None and environment_key(a)==environment_key(b) for a,b in bc_pairs)
    ratios=[float(b["runtime_s"])/float(a["runtime_s"]) for a,b in bc_pairs]
    lines += ["", f"B/C完整配对 {len(bc_pairs)}，硬件及版本记录一致 {same}；C/B逐排样总时间比均值/中位："+two(ratios)+"。",
        "", "## 表5：共同可行排样Cmax", "",
        "逐排样变化=(后−前)/前×100%，负数更好；容差rel_tol=1e-9、abs_tol=1e-8。仅比较两者共同可行排样，不给失败排样填Cmax。",
        "", "|比较（后 vs 前）|共同可行|后者更好|更差|基本相同|更好比例|相对变化均值 / 中位(%)|前Cmax均值 / 中位(s)|后Cmax均值 / 中位(s)|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for first,second in COMPARISONS:
        stats=statistics[(first,second)]
        n=len(stats["changes"])
        lines.append(f"|{second} vs {first}|{n}|{stats['better']}|{stats['worse']}|{stats['equal']}|"+
            frac(stats["better"],n)+"|"+two(stats["changes"])+"|"+two(stats["old_costs"])+"|"+two(stats["new_costs"])+"|")
    lines += ["", "## 结论", ""]
    if any(len(groups[m])!=250 for m in METHODS):
        lines.append("尚未完成三组各250例，不能给出本次正式优劣结论。当前仅保留已有记录的阶段性统计。")
    else:
        for first,second in COMPARISONS:
            rates=[sum(int(r["final_feasible"]) for r in groups[m])/250 for m in (first,second)]
            dead=[sum(int(r["search.dispatch_deadlock"]) for r in groups[m])/
                  sum(int(r["search.native_evaluations"]) for r in groups[m]) for m in (first,second)]
            stats=statistics[(first,second)]
            lines.append(f"{second}相对{first}：最终可行率{rates[0]:.3%} → {rates[1]:.3%}；搜索派工死锁率{dead[0]:.3%} → {dead[1]:.3%}；"
                         "共同可行Cmax逐排样变化均值/中位(%)："+two(stats["changes"])+"。")
        c_initial=initial[C]
        lines.append("TCP-GI完整初始化可行排样："+frac(sum(int(r["initialization_feasible"]) for r in c_initial),250)+
                     "；部分插入可行不能替代这个指标。C/B运行时间比均值/中位："+two(ratios)+"。")
        stats=statistics[(B,C)]
        c_feasible=sum(int(r["final_feasible"]) for r in groups[C])
        b_feasible=sum(int(r["final_feasible"]) for r in groups[B])
        if c_feasible<b_feasible or (stats["changes"] and mean(stats["changes"])>0):
            lines.append("TCP-GI在最终可行性或共同可行Cmax均值上出现退化，不宜直接替代K2-original。")
        else:
            lines.append("结果支持保留TCP-GI+K2作为预算变体；采用时应同时考察上述Cmax尾部、初始化开销和实测总时间，不能单凭可行率或某类候选比例宣布全面改进。")
    jobs=pending_jobs(items,completed)
    lines += ["", "## 进度与参数", "",
        "完整结果："+ "；".join(f"{m} {len(groups[m])}/250" for m in METHODS)+"。",
        f"待运行B完整 {sum(j['method']==B and not j['initialization_only'] for j in jobs)}；"
        f"C完整 {sum(j['method']==C and not j['initialization_only'] for j in jobs)}；"
        f"待补初始化诊断 {sum(j['initialization_only'] for j in jobs)}。",
        f"ERROR/未完成方法记录 {sum(key not in completed for key in latest)}；初始化诊断错误 "
        f"{sum(bool(row.get('initialization_diagnostic_error')) for row in completed.values())}。",
        base.json_text(asdict(K2_SETTINGS)),
        f"seed={SEED}；TCP_SCIENTIFIC_CONFIG_V1；TCP_SCOPE_V1；shortest=False；"
        "time_limit=inf；checkpoints=()；certify=False；完整运行initialization_only=False。",
        "最多40个单线程worker，遵守实际CPU分配、亲和性及内存限制。"]
    base.write_text(SUMMARY_PATH,"\n".join(lines)+"\n")
    return completed


def run(items,requested):
    completed=summarize(items)
    jobs=pending_jobs(items,completed)
    if not jobs:
        print("HGA_0P5_250_NOTHING_PENDING",flush=True)
        return
    environment=base.resource_info(requested)
    peak=max((float(row["worker_peak_rss_mb"]) for row in completed.values()
              if row.get("worker_peak_rss_mb")),default=None)
    chosen=base.worker_count(environment,peak);pool_limit=chosen
    print("HGA_0P5_250_START",base.json_text(dict(jobs=len(jobs),workers=chosen,environment=environment)),flush=True)
    pending=deque(jobs);active={};stopping=False
    pool=ProcessPoolExecutor(max_workers=chosen,initializer=base.worker_init)
    base.repair_tail(CSV_PATH)
    try:
        while pending or active:
            try:
                while pending and len(active)<chosen:
                    job=pending.popleft()
                    active[pool.submit(run_job,job,dict(environment,workers_at_submission=chosen))]=job
                ready,_=wait(active,timeout=30.,return_when=FIRST_COMPLETED)
                if not ready:
                    print("HGA_0P5_250_WAIT",len(active),"active",len(pending),"pending",flush=True)
                for future in ready:
                    job=active[future]
                    try:
                        row=future.result()
                    except Exception as error:
                        row=dict(job["saved"]) if job["initialization_only"] else common_row(job["item"],job["method"])
                        row["initialization_diagnostic_error" if job["initialization_only"] else "error"]=repr(error)
                    if row_key(row)!=(job["method"],job["item"]["raw"]["layout_id"],SEED):
                        raise RuntimeError("worker returned another method/layout")
                    base.append_row("results",row,directory=RESULTS,fieldnames=FIELDS)
                    active.pop(future)
                    if row.get("worker_peak_rss_mb"):
                        peak=max(peak or 0.,float(row["worker_peak_rss_mb"]))
                        chosen=min(pool_limit,base.worker_count(environment,peak))
                    print("HGA_0P5_250_SAVED",row["layout_id"],row["method"],
                          "init_diagnostic" if job["initialization_only"] else "full",
                          row.get("initialization_diagnostic_error") or row.get("error") or row["status"],flush=True)
                    summarize(items)
            except KeyboardInterrupt:
                stopping=True;pending.clear()
                for future in list(active):
                    if future.cancel():active.pop(future)
                print("HGA_0P5_250_STOP: saving in-flight cases; use the same command to resume.",flush=True)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        completed=summarize(items)
    if not stopping and pending_jobs(items,completed):
        raise RuntimeError("ERROR/incomplete cases remain; inspect CSV and resume")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("prepare","run","summary"),default="prepare")
    parser.add_argument("--workers",type=int,default=40)
    args=parser.parse_args()
    base.cpu_limit(args.workers)
    items=prepare()
    summarize(items)
    if args.stage=="run":
        run(items,args.workers)
    completed,_=load_results(items);jobs=pending_jobs(items,completed)
    print("HGA_0P5_250_READY",base.json_text(dict(layouts=len(items),
        complete={m:sum(key[0]==m for key in completed) for m in METHODS},
        pending_B_full=sum(j["method"]==B and not j["initialization_only"] for j in jobs),
        pending_C_full=sum(j["method"]==C and not j["initialization_only"] for j in jobs),
        pending_initialization=sum(j["initialization_only"] for j in jobs))),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())


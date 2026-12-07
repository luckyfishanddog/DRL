"""S3a-only HGA-K2 pilot, teachers, labels, GAT training and validation."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import redirect_stdout, nullcontext
import csv
from dataclasses import asdict, replace
import io
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import signal
from statistics import mean, median, pstdev
import sys
import tempfile
import time
from types import SimpleNamespace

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
LEGACY_RESULTS=ROOT/"results/tcp_event_v1/hga_k2_0p5m_teachers"
LEGACY_MODEL=ROOT/"models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m.pt"
LEGACY_VALIDATION_RESULTS=ROOT/"results/tcp_event_v1/hga_k2_0p5m_validation"
RESULTS=ROOT/"results/tcp_event_v1/hga_k2_0p5m_s3a_teachers"
LABELS=ROOT/"data/gnn_rule_guided/hga_k2_0p5m_s3a"
MODEL=ROOT/"models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m_s3a.pt"
ASSIGNMENT_MODEL=ROOT/"models/tcp_event_v1/gnn_init_vns/assignment.pt"
ASSIGNMENT_VALIDATION=ROOT/"experiments/gnn_init_vns"
ASSIGNMENT_DEPTH_RESULTS=ROOT/"experiments/gnn_depth_sensitivity"
ASSIGNMENT_DEPTHS=(1, 3, 4)
ASSIGNMENT_TEST_RESULTS=ROOT/"experiments/test_gnn_init_vns"
ASSIGNMENT_TEST_DEPTHS=(3, 2)
TEST_BASELINES=ROOT/"experiments/test_baselines"
HYBRID_RESULTS="hybrid_vns_4"
HYBRID_FIELDS=(
    "layout_id", "atomic_task_count", "seed", "initial_status", "initial_cmax_s", "final_status", "final_cmax_s",
    "iterations", "restoration_evaluations", "vns_evaluations", "restoration_s", "vns_s", "runtime_s",
    "cmax_200_s", "cmax_500_s", "cmax_1000_s", "operator_stats", "solution",
)
ASSIGNMENT_METHODS=("B", "C")
ASSIGNMENT_FIELDS=("layout_id", "atomic_task_count", "seed", "elapsed_s", *ASSIGNMENT_METHODS, "solutions")
ASSIGNMENT_DEPTH_FIELDS=(
    "split", "layout_id", "geometry_seed", "atomic_task_count", "gat_layers", "seed", "evaluation_policy",
    "method", "initial_source", "initial_status", "initial_cmax_s", "final_status", "final_cmax_s",
    "improvement_percent", "iterations", "cmax_200_s", "cmax_500_s", "cmax_1000_s",
    "initialization_candidates", "initialization_evaluations", "repair_evaluations", "vns_evaluations",
    "initialization_s", "vns_s", "total_s", "solution",
)
ASSIGNMENT_TEST_FIELDS=(*ASSIGNMENT_DEPTH_FIELDS, "runtime_environment", "error")
ASSIGNMENT_HGA_FIELDS=(
    "layout_id", "geometry_seed", "atomic_task_count", "seed", "status", "iterations", "termination_reason",
    "initialization_feasible", "initial_cmax_s", "native_cmax_s", "initialization_runtime_s", "search_runtime_s",
    "runtime_s", "reference_calls", "initial_reference_calls", "parameters", "evaluation_policy",
    "terminal_failure_reason", "solution", "timeline", "error",
)
TEST_HGA_FIELDS=("split", *ASSIGNMENT_HGA_FIELDS, "batch_started_ns", "batch_elapsed_s")
SUMMARY=RESULTS/"summary.md"
VALIDATION=TRAIN.with_name("validation.jsonl")
TEST=TRAIN.with_name("test.jsonl")
VALIDATION_RESULTS=ROOT/"results/tcp_event_v1/hga_k2_0p5m_s3a_validation"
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


def load_inputs(path=TRAIN,expected_count=3000,*,wanted=None):
    rows=[json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if expected_count is None:
        expected_count = len(rows)
        if not expected_count:
            raise ValueError(f"{path.name}: no layouts")
    if len(rows)!=expected_count or len({row["layout_id"] for row in rows})!=expected_count:
        raise ValueError(f"{path.name}: expected {expected_count} distinct layouts")
    items=[]
    for raw in rows:
        if wanted is not None and raw['layout_id'] not in wanted:continue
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


def dispatch_metadata():
    return dict(evaluation_policy=SCOPE.reference_scheduler_policy_id,scope_id=SCOPE.scope_id,
        scientific_configuration=CONFIG.configuration_id,scientific_parameters=CONFIG.scientific_mapping())


def matches_dispatch_metadata(data):
    return all(data.get(key)==value for key,value in dispatch_metadata().items())


def audit_environment(workers):
    import struct
    import torch
    import numpy as np
    import numba
    from mrta_reference.tcp_scheduler import numeric_parameters
    if sys.version_info<(3,11) or struct.calcsize("P")!=8:raise RuntimeError("Python 3.11+ x64 is required")
    for name,version,minimum in (("NumPy",np.__version__,(1,24)),("Numba",numba.__version__,(0,68)),
                                 ("PyTorch",torch.__version__,(2,0))):
        if tuple(int(part) for part in version.split(".")[:2])<minimum:raise RuntimeError(f"{name} {version} is below the existing project requirement")
    if SCOPE.reference_scheduler_policy_id!="NATIVE_TCP_S3A_ONLY_V1" or numeric_parameters(CONFIG)[-1]!=4.:
        raise RuntimeError("this entry requires the existing S3a-only native dispatcher")
    torch.set_num_threads(1)
    environment=base.resource_info(workers);environment["torch"]=torch.__version__
    print("S3A_ENVIRONMENT",base.json_text(environment),flush=True)
    return environment


def hpc_source_files():
    files=[Path("scripts")/name for name in ("run_hga_k2_0p5m_train.py","run_hga_tcp_candidate_cap_2_validation_100.py",
        "run_fixed_taskset_experiment.py","run_gnn_vns_br.py")]
    files += [path.relative_to(ROOT) for path in sorted((ROOT/"src/mrta_reference").glob("*.py"))]
    files += [Path("src/mrta_baselines")/name for name in ("__init__.py","common.py","hga.py","wag_vns.py")]
    files += [Path("src/mrta_search")/name for name in ("__init__.py","direction.py","gnn_vns_br.py")]
    return files+[Path("pyproject.toml"),Path("README.md"),TRAIN.relative_to(ROOT)]


def prepare_hpc_package(destination):
    destination=destination.resolve()
    package=ROOT.parent
    if not (package/"commands/run_hga_k2_gat2_s3a.cmd").exists():package=ROOT.parent/"DRL_HPC_TRAIN_PACKAGE"
    if destination==ROOT or (destination in ROOT.parents and destination!=package.resolve()):
        raise ValueError("HPC preparation must not replace the source project")
    inputs={Path("project")/rel:ROOT/rel for rel in hpc_source_files()}
    for name in ("prepare_hga_k2_gat2_s3a_hpc.cmd","run_hga_k2_gat2_s3a.cmd"):
        inputs[Path("commands")/name]=package/"commands"/name
    inputs[Path("README_HPC_CMD.md")]=package/"README_HPC_CMD.md"
    copied=0
    for rel,source in inputs.items():
        if not source.is_file():raise FileNotFoundError(source)
        if source.stat().st_size>=LIMIT:raise ValueError(f"package file exceeds 100MB: {rel}")
        target=destination/rel
        if source.resolve()==target.resolve():continue
        content=source.read_bytes()
        if target.exists() and target.read_bytes()==content:continue
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(content);copied+=1
    print("S3A_HPC_PACKAGE_READY",str(destination),"files",len(inputs),"copied_or_updated",copied,
        "TRAIN_bytes",TRAIN.stat().st_size,"existing_environment_and_other_files_preserved",flush=True)
    return destination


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


def teacher_job(item,environment,*,include_timeline=False,time_limit=math.inf):
    row=teacher_row(item);started=time.perf_counter()
    try:
        if hga._FIXED_INITIALIZATION_SHORTEST:
            raise ValueError("HGA-K2 teacher requires the unchanged shortest=False initialization")
        with open(os.devnull,"w") as sink,(nullcontext() if include_timeline else redirect_stdout(sink)):
            result=base.run_adapted_hga(item["taskset"].parents,CONFIG,SETTINGS,seed=SEED,
                time_limit=time_limit,scope=SCOPE,checkpoints=(),certify=False,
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
        if include_timeline:
            row['timeline']=base.json_text(experiment.schedule_record(result.schedule))
            initial = result.initial_candidate
            row['initial_cmax_s'] = initial.schedule.cmax if initial is not None and initial.schedule.feasible else ""
            row['initial_reference_calls'] = result.initial_reference_calls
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
        or not matches_dispatch_metadata(data)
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
    LABELS.mkdir(parents=True,exist_ok=True)
    batches={path:batch for path,batch in label_batches(items)
             if read_label_batch(path,batch,normalization) is None}
    if not batches:
        print("K2_LABEL_BATCHES_REUSED",len(label_batches(items)),flush=True);return True
    pending=deque((path,item) for path,batch in batches.items() for item in batch)
    records={};active={};started_batches=set();peak_active=0
    pool=ProcessPoolExecutor(max_workers=chosen,initializer=label_worker_init)
    try:
        while pending or active:
            try:
                while pending and len(active)<chosen:
                    path,item=pending[0]
                    if stopping and path not in started_batches:break
                    pending.popleft();started_batches.add(path)
                    job=(item,complete[item["name"]],normalization,seeds[item["name"]])
                    active[pool.submit(label_job,job)]=(path,item)
                peak_active=max(peak_active,len(active))
                if not active:break
                ready,_=wait(active,timeout=30.,return_when=FIRST_COMPLETED)
                if not ready:print("K2_LABEL_WAIT",len(active),"active; pending",len(pending),flush=True)
                for future in ready:
                    path,item=active[future];record=future.result()
                    if record["layout_id"]!=item["name"]:raise RuntimeError("label worker returned another layout")
                    records.setdefault(path,{})[item["name"]]=stored_record(record);active.pop(future)
                    if record.get("worker_peak_rss_mb"):
                        peak=max(peak or 0.,record["worker_peak_rss_mb"])
                        chosen=min(limit,base.worker_count(environment,peak))
                    batch=batches[path]
                    if len(records[path])==len(batch):
                        import torch
                        payload=dict(teacher="HGA-K2",layout_ids=[i["name"] for i in batch],
                            records=[records[path][i["name"]] for i in batch],normalization=normalization,
                            teacher_parameters=asdict(SETTINGS),candidate_settings=asdict(search.BRConfig()),
                            training_seed=TRAINING_SEED,worker_count=peak_active,**dispatch_metadata())
                        data=io.BytesIO();torch.save(payload,data)
                        if data.tell()>=LIMIT:raise ValueError("label batch exceeds 100MB; no oversized file written")
                        path.write_bytes(data.getvalue());records.pop(path)
                        print("K2_LABEL_BATCH_SAVED",path.name,len(batch),path.stat().st_size,flush=True)
            except KeyboardInterrupt:
                stopping=True
                print("K2_LABEL_STOP: finishing and saving only the already-started batches",flush=True)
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
            or checkpoint.get("training",{}).get("seed")!=TRAINING_SEED
            or checkpoint.get("gat_layers")!=2 or checkpoint.get("with_feasibility") is not True
            or not matches_dispatch_metadata(checkpoint)):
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
            learning_rate=3.e-4,epoch_callback=epoch_saved,gat_layers=2)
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
        validation_used_for_labels=False,test_used_for_labels=False,runtime_environment=allocation)
    checkpoint=dict(teacher="HGA-K2",teacher_parameters=asdict(SETTINGS),dataset="scale1000_0p5m",
        training=training_record,gat_layers=2,with_feasibility=True,
        settings=asdict(search.BRConfig()),node_features=search.NODE_FEATURES,robot_features=search.ROBOT_FEATURES,
        edge_features=search.EDGE_FEATURES,edge_relations=search.EDGE_RELATIONS,
        action_features=search.ACTION_FEATURES,normalization=normalization,
        models={"full_gnn":model.state_dict()},learning={"full_gnn":learning},**dispatch_metadata())
    training._save_training_checkpoint(MODEL,checkpoint,model.state_dict(),examples[0][:3])
    restored,_=training.load_model("scale1000",path=MODEL)
    with torch.no_grad():
        scores,logits=restored.predictions(examples[0][1])
    if not torch.isfinite(scores).all() or not torch.isfinite(logits).all():
        raise RuntimeError("reloaded joint checkpoint produced nonfinite scores")
    return checkpoint


def _build_assignment_example(job):
    item, teacher, normalization = job
    import torch
    from mrta_search.gnn_vns_br import FixedWorkspace, initial_assignment_graph

    workspace = FixedWorkspace(item['taskset'], CONFIG, normalization=normalization)
    graph = initial_assignment_graph(workspace)
    assigned = json.loads(teacher['solution'])['assignments']
    labels = torch.tensor([assigned[atom] for atom in graph.task_ids], dtype=torch.long)
    eligible = torch.from_numpy(workspace.numeric.eligible[list(graph.atom_nodes)]).bool()
    if not len(labels) or ((labels < 0) | (labels >= 4)).any() or not eligible.gather(1, labels[:, None]).all():
        raise ValueError(f"{item['name']}: invalid teacher robot assignment")
    # NumPy serialization keeps worker results independent of shared Torch storages.
    return tuple(tensor.numpy() for tensor in
                 (graph.nodes, graph.edges, graph.relations, graph.edge_attr, graph.feedback_valid, labels))


def _assignment_batch(examples, normalization):
    import torch

    nodes, edges, relations, attributes, feedback, labels = zip(*examples)
    shifted_edges = []
    offset = 0
    for features, edge in zip(nodes, edges):
        shifted_edges.append(edge + offset)
        offset += len(features)
    graph = SimpleNamespace(
        nodes=torch.cat(nodes), edges=torch.cat(shifted_edges, dim=1), relations=torch.cat(relations),
        edge_attr=torch.cat(attributes), feedback_valid=torch.cat(feedback), normalization=normalization,
    )
    counts = torch.tensor([len(layout) for layout in labels], dtype=torch.long)
    return graph, torch.cat(labels), counts


def _assignment_loss(model, graph, labels, counts, spatial_weight):
    import torch
    from torch.nn import functional as F
    from mrta_search.gnn_vns_br import EDGE_RELATIONS

    logits = model(graph)
    groups = torch.arange(len(counts)).repeat_interleave(counts)
    node_to_task = graph.nodes[:, 0].long().cumsum(0) - 1
    spatial = graph.relations == EDGE_RELATIONS.index('space_neighbor')
    source, target = node_to_task[graph.edges[:, spatial]]
    eligible = logits.ne(-torch.inf)
    same_owner = labels[source].eq(labels[target])
    common_robot = (eligible[source] & eligible[target]).any(dim=1)
    distance_m = graph.edge_attr[spatial].amin(dim=1) * graph.normalization.time_ref * CONFIG.empty_speed
    weights = (same_owner & common_robot) / (1 + distance_m)
    probabilities = logits.softmax(dim=1)
    differences = (probabilities[source] - probabilities[target]).square().sum(dim=1)
    spatial_groups = groups[source]
    zeros = logits.new_zeros(len(counts))
    cross_entropy = F.cross_entropy(logits, labels, reduction='none')
    classification = zeros.index_add(0, groups, cross_entropy) / counts
    consistency = (zeros.index_add(0, spatial_groups, weights * differences)
                   / zeros.index_add(0, spatial_groups, weights).clamp_min(torch.finfo(logits.dtype).tiny))
    return (classification + spatial_weight * consistency).mean(), logits


def _assignment_epoch(model, examples, settings, optimizer=None):
    import torch

    total_loss, correct, task_count = 0., 0, 0
    batch_size = settings['batch_size']
    model.train(optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(examples), batch_size):
            graph, labels, counts = _assignment_batch(examples[start:start + batch_size], model.normalization)
            loss, logits = _assignment_loss(model, graph, labels, counts, settings['spatial_weight'])
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            else:
                correct += int(logits.argmax(dim=1).eq(labels).sum())
                task_count += len(labels)
            total_loss += float(loss.detach()) * len(counts)
    return total_loss / len(examples), correct / task_count if task_count else None


def _save_assignment_checkpoint(path, checkpoint):
    import torch

    payload = io.BytesIO()
    torch.save(checkpoint, payload)
    if payload.tell() >= LIMIT:
        raise ValueError('assignment checkpoint would exceed 100MB')
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(payload.getbuffer())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _assignment_depth_model_path(depth):
    return ASSIGNMENT_MODEL if depth == 2 else ASSIGNMENT_MODEL.with_name(f'assignment_gat{depth}.pt')


def _read_assignment_checkpoint(path, depth, settings=None):
    import torch

    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('gat_layers', 2) != depth or (settings is not None and checkpoint['settings'] != settings):
        raise ValueError(f'{path}: saved assignment model settings differ')
    return checkpoint


def _assignment_training_examples(items, settings, workers, train_threads, started, *, teachers=None):
    import torch
    from mrta_search.gnn_vns_br import FeatureConfig

    normalization = FeatureConfig(**settings['normalization'])
    if teachers is None:
        teachers = {name: row for name, row in read_teachers(items).items()
                    if row['status'] == 'FEASIBLE' and row['route_available'] == '1'}
    missing = [i['name'] for i in items if i['name'] not in teachers]
    if missing:
        raise ValueError(f'{len(missing)} usable S3a teachers missing (first layouts: {missing[:5]})')
    workers = min(base.worker_count(base.resource_info(workers)), len(items))
    train_threads = base.resource_info(train_threads)['cpu_workers']
    read_s = time.perf_counter() - started
    graph_started = time.perf_counter()
    print('ASSIGNMENT_BUILD_GRAPHS', len(items), 'workers', workers, flush=True)
    jobs = ((item, teachers[item['name']], normalization) for item in items)
    if workers == 1:
        raw_examples = list(map(_build_assignment_example, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            raw_examples = list(pool.map(_build_assignment_example, jobs, chunksize=4))
    examples = [tuple(map(torch.from_numpy, row)) for row in raw_examples]
    del raw_examples
    held_count = len(settings['held_train_layouts'])
    held, training = examples[:held_count], examples[held_count:]
    timing = dict(read_s=read_s, graph_s=time.perf_counter() - graph_started, graph_workers=workers,
                  train_threads=train_threads)
    print('ASSIGNMENT_DATA', base.json_text(dict(layouts=len(examples), train=len(training), holdout=len(held),
          atoms=sum(len(row[-1]) for row in examples), **timing)), flush=True)
    return training, held, timing


def _fit_assignment_model(data, settings, *, depth, path=None, checkpoint=None):
    import copy
    import torch
    from mrta_search.gnn_vns_br import AssignmentGAT, FeatureConfig
    from run_gnn_vns_br import _torch_threads

    training, held, timing = data
    seed = settings['seed']
    torch.manual_seed(seed)
    model = AssignmentGAT(normalization=FeatureConfig(**settings['normalization']), gat_layers=depth)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
    history, best_epoch, best_loss, best_state = [], 0, math.inf, None
    if checkpoint is not None:
        model.load_state_dict(checkpoint['last_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        history, best_epoch, best_state = checkpoint['history'], checkpoint['selected_epoch'], checkpoint['state_dict']
        best_loss = history[best_epoch - 1]['held_loss']
        print('ASSIGNMENT_RESUME', depth, len(history), flush=True)
    with _torch_threads(timing['train_threads']):
        for epoch in range(len(history) + 1, settings['epochs'] + 1):
            order = list(training)
            random.Random(seed + epoch).shuffle(order)
            epoch_started = time.perf_counter()
            train_loss, _ = _assignment_epoch(model, order, settings, optimizer=optimizer)
            train_s = time.perf_counter() - epoch_started
            held_loss, held_accuracy = _assignment_epoch(model, held, settings)
            if not math.isfinite(held_loss) or not math.isfinite(train_loss):
                raise RuntimeError(f'nonfinite assignment loss in epoch {epoch}')
            if held_loss < best_loss:
                best_epoch, best_loss, best_state = epoch, held_loss, copy.deepcopy(model.state_dict())
            record = dict(epoch=epoch, train_loss=train_loss, held_loss=held_loss, held_accuracy=held_accuracy,
                          train_s=train_s, epoch_s=time.perf_counter() - epoch_started)
            history.append(record)
            checkpoint = dict(
                gat_layers=depth, settings=settings, history=history, selected_epoch=best_epoch, state_dict=best_state,
                last_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                timing=timing, **dispatch_metadata(),
            )
            if path is not None:
                _save_assignment_checkpoint(path, checkpoint)
            print('ASSIGNMENT_EPOCH', base.json_text(dict(gat_layers=depth, **record)), flush=True)
    return checkpoint


def assignment_train_stage(args):
    """Supervise atomic ownership directly from the saved 0.5m teachers."""
    from run_gnn_vns_br import fit_training_normalization

    started = time.perf_counter()
    print('ASSIGNMENT_READ_TRAIN', str(TRAIN), flush=True)
    items = load_inputs()
    if args.assignment_benchmark_layouts is not None:
        items.sort(key=lambda item: (item['atoms'], item['name']))
        count = args.assignment_benchmark_layouts
        items = [items[(2 * i + 1) * len(items) // (2 * count)] for i in range(count)]
    random.Random(TRAINING_SEED).shuffle(items)
    held_count = max(1, len(items) // 10)
    training_items = items[held_count:]
    normalization = fit_training_normalization(tasksets=[(i['name'], i['taskset']) for i in training_items])
    benchmark = args.assignment_benchmark_epochs > 0
    settings = dict(
        epochs=args.assignment_benchmark_epochs if benchmark else 24, seed=TRAINING_SEED,
        learning_rate=3.e-4, spatial_weight=.02, batch_size=args.assignment_batch_size,
        normalization=asdict(normalization), training_layouts=[i['name'] for i in training_items],
        held_train_layouts=[i['name'] for i in items[:held_count]],
    )
    path = None if benchmark else ASSIGNMENT_MODEL
    checkpoint = _read_assignment_checkpoint(path, 2, settings) if path is not None and path.exists() else None
    if checkpoint is not None and len(checkpoint['history']) == settings['epochs']:
        print('ASSIGNMENT_MODEL_COMPLETE', str(path), flush=True)
        return
    data = _assignment_training_examples(items, settings, args.workers, args.train_threads, started)
    checkpoint = _fit_assignment_model(data, settings, depth=2, path=path, checkpoint=checkpoint)
    print('ASSIGNMENT_DONE', base.json_text(dict(selected_epoch=checkpoint['selected_epoch'],
        total_s=time.perf_counter() - started, output=None if benchmark else str(path))), flush=True)


def _train_assignment_depths(reference, workers, train_threads):
    settings = reference['settings']
    checkpoints = {2: reference}
    pending = {}
    for depth in ASSIGNMENT_DEPTHS:
        path = _assignment_depth_model_path(depth)
        saved = _read_assignment_checkpoint(path, depth, settings) if path.exists() else None
        if saved is not None and len(saved['history']) == settings['epochs']:
            checkpoints[depth] = saved
            print('ASSIGNMENT_MODEL_COMPLETE', str(path), flush=True)
        else:
            pending[depth] = (path, saved)
    if pending:
        started = time.perf_counter()
        by_name = {item['name']: item for item in load_inputs()}
        ordered_names = settings['held_train_layouts'] + settings['training_layouts']
        if len(ordered_names) != len(by_name) or set(ordered_names) != by_name.keys():
            raise ValueError('the GAT-2 training split does not match the current TRAIN')
        data = _assignment_training_examples(
            [by_name[name] for name in ordered_names], settings, workers, train_threads, started,
        )
        for depth, (path, checkpoint) in pending.items():
            checkpoints[depth] = _fit_assignment_model(data, settings, depth=depth, path=path, checkpoint=checkpoint)
            print('ASSIGNMENT_MODEL_COMPLETE', str(path), flush=True)
    return checkpoints


def write_summary(items,teachers=None,checkpoint=None):
    teachers=read_teachers(items) if teachers is None else teachers
    counts=Counter(row["status"] for row in teachers.values())
    routes=sum(int(row["route_available"]) for row in teachers.values())
    feasible=[row for row in teachers.values() if row["status"]=="FEASIBLE"]
    times=[float(row["runtime_s"]) for row in teachers.values()]
    values=[float(row["native_cmax_s"]) for row in feasible]
    environments=[json.loads(row["runtime_environment"]) for row in teachers.values() if row.get("runtime_environment")]
    used_workers=sorted({env.get("workers_at_submission",env.get("cpu_workers")) for env in environments
                         if env.get("workers_at_submission",env.get("cpu_workers")) is not None})
    label_stats=Counter();labelled_layouts=0;layouts_without_labels=[];label_workers=set();shards=0
    if LABELS.exists():
        training,search=learning_modules()
        normalization=asdict(training.fit_training_normalization(tasksets=[(i["name"],i["taskset"]) for i in items]))
        for path,batch in label_batches(items):
            data=read_label_batch(path,batch,normalization)
            if data is None:continue
            shards+=1;label_workers.add(int(data.get("worker_count",0)))
            for record in data["records"]:
                labelled_layouts+=1
                if not record["examples"]:layouts_without_labels.append(record["layout_id"])
                for key in ("states","pairs","FEASIBLE","DEADLOCK","INFEASIBLE","NUMERIC_FAILURE",
                            "native_evaluations","structural_actions_masked"):
                    label_stats[key]+=record["stats"].get(key,0)
    def statistics(numbers):
        return "尚无完整结果" if not numbers else f"均值 {mean(numbers):.3f}s，中位数 {median(numbers):.3f}s"
    rate=f"{len(feasible)/len(teachers):.2%}" if teachers else "尚无完整结果"
    lines=["# S3a-only：3000组HGA-K2教师与GAT-2监督训练", "",
        f"策略 {SCOPE.reference_scheduler_policy_id}；TCP_SCOPE_V1；仅使用0.5m TRAIN {len(items)}/3000。",
        "沿用原始layout_id、geometry_seed及现有固定任务集转换；不生成新排样，不改原子拆分。VALIDATION/TEST不参与教师、标签、归一化或训练。",
        "S3a-only直接仲裁，无S2-first/S2回退/S3b；SD=3.5m、DD=3.0m及连续操作安全规则保持当前实现。",
        "本轮不读取、删除或覆盖旧策略目录，不将旧结果作为当前完成记录；本次全体3000例重新搜索。", "",
        "## 教师结果", "",
        f"完整200000有效子代：{len(teachers)}/3000；可行 {len(feasible)}；死锁 {counts['DEADLOCK']}；可行率 {rate}。",
        "完整结果状态计数："+base.json_text(dict(counts))+"；ERROR/INCOMPLETE不计完成，恢复时补算。",
        f"完整路线可用 {routes}；已完成但没有完整路线 {len(teachers)-routes}。",
        "教师总运行时间："+statistics(times)+"；累计 "+f"{sum(times):.3f}s（各排样累计，不是并行墙钟时间）。",
        "可行原生Cmax："+statistics(values)+"；失败Cmax为空。",
        "实际教师worker数："+base.json_text(used_workers)+"；环境和计时口径保留在CSV中。",
        "original、shortest=False、mu=20、lambda=10、alpha=20、200000有效子代、累计VND TCP cap=2；time_limit=inf、checkpoints=()、certify=False。",
        "使用已有solution_record保存四机器人路线、分配和方向；复用HGA最后原生数组，不追加最终调度或独立认证。", "",
        "## 监督标签", "",
        f"有效分片 {shards}/75，每40个排样一片，单文件小于100MB；已保存 {labelled_layouts}/3000 排样记录。",
        "实际标签worker数："+base.json_text(sorted(label_workers))+"；跨分片最多56任务并发，每worker内Torch/Numba/BLAS单线程。",
        "标签与状态计数："+base.json_text(dict(label_stats))+"。",
        f"没有候选标签的排样 {len(layouts_without_labels)}："+base.json_text(layouts_without_labels)+"。",
        "有完整教师路线时使用原始状态及最多1个受控局部扰动，沿用现有M1-M6动作与缓存。结构非法动作先屏蔽。",
        "FEASIBLE=1，DEADLOCK/INFEASIBLE=0，NUMERIC_FAILURE=-1且排除损失；仅在两个FEASIBLE候选之间根据真实Cmax建立排序对。",
        "失败无路线时保留空标签记录，不用WAG或贪心替代；空标签排样不算负样本。", "",
        "## GAT-2", "",
        "节点/机器人12维、边4维、动作16维、7种关系；两层GAT，hidden=64，heads=4，原有双头BCE+Pairwise。",
        "完整layout_id固定划分2400训练/600内部留出，seed=20261126、Adam lr=3e-4、24轮；类别权重只用训练子集。"]
    if checkpoint is None and MODEL.exists():checkpoint=learning_modules()[0].load_model("scale1000",path=MODEL)[1]
    if checkpoint is not None:
        if not matches_dispatch_metadata(checkpoint):raise ValueError("summary cannot use a checkpoint from another dispatch policy")
        training=checkpoint["training"];learning=checkpoint["learning"]["full_gnn"]
        best=next(record for record in learning["history"] if record["epoch"]==learning["selected_epoch"])
        lines += [f"已完成 {training['epochs']}轮，最佳epoch={learning['selected_epoch']}，实际Torch线程={training['training_threads']}，训练耗时={training['training_s']:.3f}s。",
            "最佳epoch指标："+base.json_text(best)+"。",
            "有标签训练/留出排样："+str(len(learning['labelled_train_layouts']))+"/"+str(len(learning['labelled_held_train_layouts']))+"。",
            f"模型：{MODEL.relative_to(ROOT).as_posix()}；{MODEL.stat().st_size}字节，保存后已重载验证。",
            "完整逐轮指标见同目录training.csv；内部留出只反映监督拟合，不代表优于HGA-K2。"]
    else:lines += ["训练尚未完成，无正式训练损失、内部留出指标或新checkpoint。"]
    lines += ["", "## 输出与恢复", "", base.json_text(asdict(SETTINGS)),
        f"教师seed={SEED}；科学配置={CONFIG.configuration_id}；策略={SCOPE.reference_scheduler_policy_id}。",
        f"教师/逐轮指标/唯一汇总：{RESULTS.relative_to(ROOT).as_posix()}/teachers*.csv、training.csv、summary.md。",
        f"标签：{LABELS.relative_to(ROOT).as_posix()}/labels_001.pt至labels_075.pt；模型：{MODEL.relative_to(ROOT).as_posix()}。",
        "CSV逐条flush并按100MB续片。当前策略完整教师和分片直接复用；中断后补未完成项，训练在最终保存前中断则复用标签重训24轮。",
        "本阶段不运行Pilot、500例验证、初始化50/100实验或其他GAT深度。未完成不能宣称正式实验结论。"]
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


def _assignment_validation_order(items):
    ordered = sorted(items, key=lambda item: (item['atoms'], item['name']))
    strata = [experiment._midpoint_sample(ordered[i:i + 50], 5) for i in range(0, 500, 50)]
    pilot = [item for layer in zip(*strata) for item in layer]
    used = {item['name'] for item in pilot}
    return pilot + [item for item in ordered if item['name'] not in used]


def _load_assignment_model(depth, *, path=None):
    from mrta_search.gnn_vns_br import AssignmentGAT, FeatureConfig

    checkpoint = _read_assignment_checkpoint(_assignment_depth_model_path(depth) if path is None else path, depth)
    model = AssignmentGAT(normalization=FeatureConfig(**checkpoint['settings']['normalization']), gat_layers=depth)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()


def _assignment_worker_init(path=None):
    import torch
    from numba import set_num_threads

    global _ASSIGNMENT_MODEL
    set_num_threads(1)
    torch.set_num_threads(1)
    _ASSIGNMENT_MODEL = _load_assignment_model(2, path=path)


def _assignment_start(item, model):
    from mrta_search.gnn_vns_br import FixedWorkspace
    from mrta_search.traditional_vns import initialize_assignment

    workspace = FixedWorkspace(item['taskset'], CONFIG, normalization=model.normalization)
    initial = initialize_assignment(workspace, SEED, model)
    saved = dict(routes=[[workspace.numeric.ids[n] for n in route] for route in initial.state.routes],
                 directions=[bits.tolist() for bits in initial.state.bits])
    return workspace, initial, saved


def _assignment_vns_result(workspace, initial, operators, method):
    from mrta_search.traditional_vns import run_vns, CONVERGENCE_ROUNDS, VNS_ROUNDS

    result = run_vns(workspace, initial.state, operators, SEED)
    start_cmax = initial.state.value if initial.state.feasible else None
    end_cmax = result.state.value if result.state.feasible else None
    improvement = 100 * (start_cmax - end_cmax) / start_cmax if start_cmax and end_cmax is not None else None
    metrics = dict(
        method=method, initial_source='gnn', initial_status=initial.state.status.value,
        initial_cmax_s=start_cmax, final_status=result.state.status.value, final_cmax_s=end_cmax,
        improvement_percent=improvement, iterations=VNS_ROUNDS,
        **{f'cmax_{n}_s': value for n, value in zip(CONVERGENCE_ROUNDS, result.convergence)},
        initialization_candidates=initial.candidates, initialization_evaluations=initial.evaluations,
        repair_evaluations=initial.repair_evaluations, vns_evaluations=result.evaluations,
        initialization_s=initial.seconds, vns_s=result.seconds, total_s=initial.seconds + result.seconds,
    )
    schedule = workspace.schedule_result(result.state)
    solution = experiment.solution_record(workspace.solution(result.state), result.state.bits, CONFIG)
    solution['timeline'] = [
        [op.robot_id, op.kind.value, op.start_time, op.end_time, op.start, op.end, op.block_id]
        for op in schedule.operations
    ]
    return metrics, solution


def _assignment_validation_job(item):
    from mrta_search.traditional_vns import VNS4, VNS6

    started = time.perf_counter()
    workspace, initial, start_routes = _assignment_start(item, _ASSIGNMENT_MODEL)
    saved = dict(gnn=start_routes)
    row = dict(layout_id=item['name'], atomic_task_count=item['atoms'], seed=SEED)
    for group, (method, operators) in zip(ASSIGNMENT_METHODS, (
            ('GNN-Init + VNS-4 + TCP', VNS4),
            ('GNN-Init + VNS-6 + TCP', VNS6))):
        metrics, saved[group] = _assignment_vns_result(workspace, initial, operators, method)
        row[group] = experiment.json_text(metrics)
    row['elapsed_s'] = time.perf_counter() - started
    row['solutions'] = experiment.json_text(saved)
    return row


def _assignment_results():
    complete = {}
    for stem in ('gnn_vns', 'results'):
        for row in experiment.read_rows(stem, directory=ASSIGNMENT_VALIDATION):
            name = row['layout_id']
            if name in complete or not row.get('solutions') or any(not row.get(g) for g in ASSIGNMENT_METHODS):
                continue
            complete[name] = {group: json.loads(row[group]) for group in ASSIGNMENT_METHODS}
            if stem == 'results':
                prior = json.loads(row['solutions'])
                row = {field: row[field] for field in ASSIGNMENT_FIELDS}
                row['elapsed_s'] = ''
                row['solutions'] = experiment.json_text({key: prior[key] for key in ('gnn', *ASSIGNMENT_METHODS)})
                experiment.append_row('gnn_vns', row, directory=ASSIGNMENT_VALIDATION,
                                      fieldnames=ASSIGNMENT_FIELDS, allow_shards=True)
    return complete


def _assignment_hga_job(item):
    # Reuse the complete K2 solver and its already returned S3a schedule.
    with open(os.devnull, 'w') as sink, redirect_stdout(sink):
        result = teacher_job(item, {}, include_timeline=True)
    return {field: result.get(field, '') for field in ASSIGNMENT_HGA_FIELDS}


def _complete_assignment_hga(row):
    return (str(row['iterations']) == str(SETTINGS.max_iterations)
            and row['termination_reason'] == 'ITERATION_LIMIT' and not row['error']
            and str(row['seed']) == str(SEED)
            and row['evaluation_policy'] == SCOPE.reference_scheduler_policy_id
            and base.matching_parameters(row['parameters'], SETTINGS))


def _assignment_hga_results():
    return {
        row['layout_id']: row for row in experiment.read_rows('hga_k2', directory=ASSIGNMENT_VALIDATION)
        if _complete_assignment_hga(row)
    }


def _assignment_validation_summary(complete, hga_rows, pilot):
    from mrta_search.traditional_vns import CONVERGENCE_ROUNDS

    def average(values):
        present = [v for v in values if v is not None]
        return f'{mean(present):.2f}' if present else '—'

    metrics = {group: {name: record[group] for name, record in complete.items()} for group in ASSIGNMENT_METHODS}
    metrics['HGA-K2'] = {}
    for name, row in hga_rows.items():
        start = float(row['initial_cmax_s']) if row['initial_cmax_s'] else None
        end = float(row['native_cmax_s']) if row['native_cmax_s'] else None
        metrics['HGA-K2'][name] = dict(
            method='HGA-K2', initial_cmax_s=start, final_cmax_s=end,
            improvement_percent=100 * (start - end) / start if start and end is not None else None,
            initialization_s=float(row['initialization_runtime_s']), search_s=float(row['search_runtime_s']),
            total_s=float(row['runtime_s']),
        )
    paired = complete.keys() & hga_rows.keys()
    labels = {'HGA-K2': 'HGA-K2', 'B': 'B GNN-Init + VNS-4 + TCP', 'C': 'C GNN-Init + VNS-6 + TCP'}
    text = [
        '# GNN-Init-VNS 配对验证',
        '',
        f'B/C 已完成 {len(complete)}/500 组，HGA-K2 已完成 {len(hga_rows)}/500 组。'
        f'三组齐备 {len(paired)}/500，首批分层样本三组齐备 {len(pilot & paired)}/50。',
        'HGA-K2 每例执行 200,000 个有效子代。B/C 共用同一份 GNN 初始解，各运行 1,000 轮 VNS，'
        '每轮最多 24 次完整 S3a TCP 评价。',
        '均值取可行例。配对差值取两种方法在同排样均可行的结果。',
        '',
        '| 方法 | 初始可行 | 最终可行 | 初始平均 Cmax（秒） | 最终平均 Cmax（秒） | 平均改善率（%） | 平均初始化（秒） | 平均搜索（秒） | 平均总计（秒） |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for group, label in labels.items():
        rows = list(metrics[group].values())
        start = [row['initial_cmax_s'] for row in rows]
        end = [row['final_cmax_s'] for row in rows]
        search_field = 'search_s' if group == 'HGA-K2' else 'vns_s'
        average_fields = [average(row[field] for row in rows) for field in
                          ('improvement_percent', 'initialization_s', search_field, 'total_s')]
        text.append(f"| {label} | {sum(v is not None for v in start)}/{len(rows)} | "
                    f"{sum(v is not None for v in end)}/{len(rows)} | {average(start)} | {average(end)} | "
                    f"{' | '.join(average_fields)} |")
    text.extend([
        '', '| 比较 | 最终共同可行 | 平均最终 Cmax 差值（秒） |',
        '|---|---:|---:|',
    ])
    for reference, trial in (('HGA-K2', 'B'), ('HGA-K2', 'C'), ('B', 'C')):
        before, after = metrics[reference], metrics[trial]
        field = 'final_cmax_s'
        pairs = [after[name][field] - before[name][field] for name in sorted(before.keys() & after.keys())
                 if before[name][field] is not None and after[name][field] is not None]
        text.append(f"| {trial} − {reference} | {len(pairs)} | {average(pairs)} |")
    text.extend([
        '', '| VNS 轮次 | B 平均 Cmax（可行数） | C 平均 Cmax（可行数） |',
        '|---|---:|---:|',
    ])
    for iteration in CONVERGENCE_ROUNDS:
        columns = []
        for group in ASSIGNMENT_METHODS:
            viable = [record[group][f'cmax_{iteration}_s'] for record in complete.values()
                      if record[group][f'cmax_{iteration}_s'] is not None]
            columns.append(f'{average(viable)} ({len(viable)})')
        text.append(f"| {iteration} | {' | '.join(columns)} |")
    text.extend([
        '',
        'gnn_vns CSV 每行保存同一排样的 B/C 指标、共用初始解和两组最终解。时间线每项依次为机器人编号、'
        '操作类型、开始秒数、结束秒数、起点坐标、终点坐标和关联作业。hga_k2 CSV 独立保存 HGA-K2 的结果及时间线。',
        '',
    ])
    experiment.write_text(ASSIGNMENT_VALIDATION / 'summary.md', '\n'.join(text))


def _run_assignment_jobs(pending, pilot, workers, initializer, job, save, *, threaded=False, initargs=()):
    if not pending:
        return
    environment = base.resource_info(workers)
    workers = min(environment['cpu_workers'] if threaded else base.worker_count(environment), len(pending))
    print('ASSIGNMENT_PENDING', getattr(job, '__name__', type(job).__name__),
          len(pending), 'layouts', workers, 'workers', flush=True)
    if workers == 1:
        if initializer is not None:
            initializer(*initargs)
        for item in pending:
            save(job(item))
        return
    batches = (pending,)
    if pilot:
        batches = ([item for item in pending if item['name'] in pilot],
                   [item for item in pending if item['name'] not in pilot])
    executor = ThreadPoolExecutor if threaded else ProcessPoolExecutor
    with executor(max_workers=workers, initializer=initializer, initargs=initargs) as pool:
        for batch in batches:
            remaining = iter(batch[workers:])
            active = {pool.submit(job, item) for item in batch[:workers]}
            while active:
                ready, active = wait(active, return_when=FIRST_COMPLETED)
                for future in ready:
                    save(future.result())
                    item = next(remaining, None)
                    if item is not None:
                        active.add(pool.submit(job, item))


def assignment_validation_stage(cases, workers, phase):
    ASSIGNMENT_VALIDATION.mkdir(parents=True, exist_ok=True)
    ordered = _assignment_validation_order(validation_inputs())
    pilot = {item['name'] for item in ordered[:50]}
    complete = _assignment_results()
    hga_rows = _assignment_hga_results()
    started = time.perf_counter()

    def save_gnn(row):
        experiment.append_row('gnn_vns', row, directory=ASSIGNMENT_VALIDATION,
                              fieldnames=ASSIGNMENT_FIELDS, allow_shards=True)
        groups = {group: json.loads(row[group]) for group in ASSIGNMENT_METHODS}
        complete[row['layout_id']] = groups
        print('ASSIGNMENT_VNS_SAVED', row['layout_id'], len(complete), round(row['elapsed_s'], 2),
              experiment.json_text({g: [r['initial_cmax_s'], r['final_cmax_s'], r['vns_evaluations']]
                                    for g, r in groups.items()}), flush=True)

    def save_hga(row):
        experiment.append_row('hga_k2', row, directory=ASSIGNMENT_VALIDATION,
                              fieldnames=ASSIGNMENT_HGA_FIELDS, allow_shards=True)
        if _complete_assignment_hga(row):
            hga_rows[row['layout_id']] = row
        print('ASSIGNMENT_HGA_SAVED', row['layout_id'], len(hga_rows), row['iterations'], row['status'],
              row['native_cmax_s'], row['error'], flush=True)

    selected = ordered[:cases]
    try:
        if phase in ('gnn', 'all'):
            pending = [item for item in selected if item['name'] not in complete]
            _run_assignment_jobs(pending, pilot, workers, _assignment_worker_init, _assignment_validation_job, save_gnn)
        if phase in ('hga', 'all'):
            pending = [item for item in selected if item['name'] not in hga_rows]
            _run_assignment_jobs(pending, pilot, workers, base.worker_init, _assignment_hga_job, save_hga)
            if any(item['name'] not in hga_rows for item in selected):
                raise RuntimeError('incomplete HGA-K2 layouts remain in the saved output')
    finally:
        _assignment_validation_summary(complete, hga_rows, pilot)
    print('ASSIGNMENT_VALIDATION_COMPLETE', 'GNN pairs', len(complete), 'HGA-K2 layouts', len(hga_rows),
          'wall_s', round(time.perf_counter() - started, 2),
          str(ASSIGNMENT_VALIDATION), flush=True)


def _complete_assignment_vns6(row):
    from mrta_search.traditional_vns import INITIAL_EVALUATIONS, VNS_EVALUATIONS, VNS_ROUNDS

    return (row['method'] == 'GNN-Init + VNS-6 + TCP' and row['initial_source'] == 'gnn'
            and int(row['iterations']) == VNS_ROUNDS
            and 0 <= int(row['initialization_evaluations']) <= INITIAL_EVALUATIONS
            and 0 <= int(row['vns_evaluations']) <= VNS_EVALUATIONS * VNS_ROUNDS
            and (row['final_cmax_s'] not in (None, '')) == (row['final_status'] == 'FEASIBLE'))


def _assignment_depth_reference(items):
    cohort = {item['name']: item for item in items}
    results = {}
    for row in experiment.read_rows('gnn_vns', directory=ASSIGNMENT_VALIDATION):
        name = row['layout_id']
        if name not in cohort:
            continue
        metrics = json.loads(row['C'])
        if (name in results or int(row['seed']) != SEED or int(row['atomic_task_count']) != cohort[name]['atoms']
                or not _complete_assignment_vns6(metrics)):
            raise ValueError(f'{name}: saved GAT-2 VNS-6 result differs from the depth experiment')
        results[name] = metrics
    if results.keys() != cohort.keys():
        raise ValueError('the saved GAT-2 VNS-6 results do not cover VALIDATION')
    return results


def _assignment_depth_worker_init(depths=ASSIGNMENT_DEPTHS):
    import torch
    from numba import set_num_threads

    global _ASSIGNMENT_DEPTH_MODELS
    set_num_threads(1)
    torch.set_num_threads(1)
    if depths == ASSIGNMENT_TEST_DEPTHS and torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _ASSIGNMENT_DEPTH_MODELS = {depth: _load_assignment_model(depth) for depth in depths}


def _assignment_depth_job(item, split):
    from mrta_search.traditional_vns import VNS6

    depth = item['gat_layers']
    workspace, initial, start = _assignment_start(item, _ASSIGNMENT_DEPTH_MODELS[depth])
    metrics, solution = _assignment_vns_result(workspace, initial, VNS6, 'GNN-Init + VNS-6 + TCP')
    return dict(
        split=split, layout_id=item['name'], geometry_seed=item['geometry_seed'],
        atomic_task_count=item['atoms'], gat_layers=depth, seed=SEED, evaluation_policy=SCOPE.reference_scheduler_policy_id,
        **metrics, solution=experiment.json_text(dict(gnn=start, final=solution)),
    )


def _assignment_depth_validation_job(item):
    return _assignment_depth_job(item, 'validation')


def _matches_assignment_vns6_result(row, item, depth, split):
    return (row['split'] == split and int(row['gat_layers']) == depth and int(row['seed']) == SEED
            and int(row['geometry_seed']) == item['geometry_seed']
            and int(row['atomic_task_count']) == item['atoms']
            and row['evaluation_policy'] == SCOPE.reference_scheduler_policy_id
            and bool(row['solution']) and _complete_assignment_vns6(row))


def _read_assignment_depth_results(items):
    cohort = {item['name']: item for item in items}
    complete = {}
    for row in experiment.read_rows('results', directory=ASSIGNMENT_DEPTH_RESULTS):
        name, depth = row['layout_id'], int(row['gat_layers'])
        item = cohort.get(name)
        if item is not None and depth in ASSIGNMENT_DEPTHS and _matches_assignment_vns6_result(
                row, item, depth, 'validation'):
            complete[depth, name] = {key: value for key, value in row.items() if key != 'solution'}
    return complete


def _write_assignment_depth_history(checkpoints):
    fields = ('gat_layers', 'epoch', 'train_loss', 'held_loss', 'held_accuracy', 'train_s', 'epoch_s')
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for depth, checkpoint in sorted(checkpoints.items()):
        for epoch in checkpoint['history']:
            writer.writerow(dict(gat_layers=depth, **epoch))
    experiment.write_text(ASSIGNMENT_DEPTH_RESULTS/'training_history.csv', buffer.getvalue())


def _assignment_depth_summary(total, complete, checkpoints):
    def numbers(rows, field):
        return [float(row[field]) for row in rows if row[field] not in ('', None)]

    def display(values, calculation=mean):
        return f'{calculation(values):.2f}' if values else '—'

    baseline = {name: row for (depth, name), row in complete.items() if depth == 2}
    lines = [
        '# AssignmentGAT 层数敏感性实验',
        '',
        f'已读取 {len(complete)}/{4 * total} 条 VALIDATION 记录，其中 GAT-2 的 {len(baseline)} 条来自',
        '`experiments/gnn_init_vns/gnn_vns.csv` 的 C 组。新深度的逐例结果保存在 `results*.csv`。',
        '四组使用同一套训练设置和 VNS-6。模型按 TRAIN 内部留出损失选择最佳轮次。',
        '',
        '| GAT 层数 | 参数量 | 训练轮数 | 最佳轮次 | 最佳留出损失 | 训练耗时（秒） |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for depth, checkpoint in sorted(checkpoints.items()):
        history = checkpoint['history']
        best = checkpoint['selected_epoch']
        parameters = sum(weights.numel() for weights in checkpoint['state_dict'].values())
        lines.append(f'| {depth} | {parameters} | {len(history)} | {best} | '
                     f'{history[best - 1]["held_loss"]:.6f} | {sum(row["epoch_s"] for row in history):.2f} |')
    lines.extend([
        '',
        '训练耗时为训练与内部留出评估的各轮累计。三个新模型在本次训练阶段共享同一份构图结果。',
        'GAT-2 的计时来自原实验，包含本机先行样本和 56 核 HPC 续跑记录。不同机器取各自记录的实测值。',
        '',
        '| GAT 层数 | 完成数 | 初始可行 | 最终可行 | 初始平均 Cmax（秒） | 最终平均 Cmax（秒） | '
        '最终 Cmax 总体标准差 | 平均初始化（秒） | 平均搜索（秒） | 平均在线总计（秒） |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    paired = []
    for depth in (1, 2, 3, 4):
        rows = {name: row for (layers, name), row in complete.items() if layers == depth}
        start = numbers(rows.values(), 'initial_cmax_s')
        end = numbers(rows.values(), 'final_cmax_s')
        n = len(rows)
        timing = [display(numbers(rows.values(), key)) for key in ('initialization_s', 'vns_s', 'total_s')]
        lines.append(f'| {depth} | {n}/{total} | {len(start)}/{n} | {len(end)}/{n} | {display(start)} | '
                     f'{display(end)} | {display(end, pstdev)} | {" | ".join(timing)} |')
        if depth == 2:
            continue
        deltas = []
        win = tie = loss = 0
        for name in rows.keys() & baseline.keys():
            a, b = rows[name]['final_cmax_s'], baseline[name]['final_cmax_s']
            if a in (None, '') or b in (None, ''):
                continue
            a, b = float(a), float(b)
            deltas.append(100 * (b - a) / b)
            win += a < b - 1.e-8
            tie += abs(a - b) <= 1.e-8
            loss += a > b + 1.e-8
        paired.append(f'| {depth} | {len(deltas)} | {display(deltas)} | {win} | {tie} | {loss} |')
    lines.extend([
        '',
        '只在同一排样两组均可行时计算相对 GAT-2 的改善率和胜平负。平局容差为 1e-8 秒。',
        '',
        '| GAT 层数 | 与 GAT-2 共同可行 | 平均 Cmax 改善率（%） | 胜 | 平 | 负 |',
        '|---:|---:|---:|---:|---:|---:|',
        *paired, '',
    ])
    experiment.write_text(ASSIGNMENT_DEPTH_RESULTS/'summary.md', '\n'.join(lines))


def assignment_depth_sensitivity_stage(workers, train_threads):
    reference = _read_assignment_checkpoint(ASSIGNMENT_MODEL, 2)
    if len(reference['history']) != reference['settings']['epochs'] or not matches_dispatch_metadata(reference):
        raise ValueError('the reference AssignmentGAT checkpoint is incomplete or uses another TCP configuration')
    items = validation_inputs()
    baseline = _assignment_depth_reference(items)
    complete = {(2, name): metrics for name, metrics in baseline.items()}
    complete.update(_read_assignment_depth_results(items))
    ASSIGNMENT_DEPTH_RESULTS.mkdir(parents=True, exist_ok=True)
    print('ASSIGNMENT_DEPTH_REFERENCE', len(baseline), 'saved GAT-2 results', flush=True)
    checkpoints = _train_assignment_depths(reference, workers, train_threads)
    _write_assignment_depth_history(checkpoints)
    pending = [item | dict(gat_layers=depth) for item in items for depth in ASSIGNMENT_DEPTHS
               if (depth, item['name']) not in complete]

    def save(row):
        experiment.append_row('results', row, directory=ASSIGNMENT_DEPTH_RESULTS,
                              fieldnames=ASSIGNMENT_DEPTH_FIELDS, allow_shards=True)
        key = row['gat_layers'], row['layout_id']
        complete[key] = {field: value for field, value in row.items() if field != 'solution'}
        print('ASSIGNMENT_DEPTH_SAVED', *key, len(complete), row['final_status'], row['final_cmax_s'], flush=True)

    try:
        _run_assignment_jobs(pending, set(), workers, _assignment_depth_worker_init,
                             _assignment_depth_validation_job, save)
    finally:
        _assignment_depth_summary(len(items), complete, checkpoints)
    print('ASSIGNMENT_DEPTH_COMPLETE', len(complete), str(ASSIGNMENT_DEPTH_RESULTS), flush=True)


def _hga_k2_test_job(item):
    return dict(split='test', **_assignment_hga_job(item))


def _hga_k2_test_summary(total, complete, latest, batches, wall_s):
    rows = list(complete.values())
    feasible = [row for row in rows if row['status'] == 'FEASIBLE']
    values = [float(row['native_cmax_s']) for row in feasible]
    initial_feasible = sum(int(row['initialization_feasible']) for row in rows)
    failures = Counter(row['status'] for row in rows if row['status'] != 'FEASIBLE')
    pending = Counter(row['status'] for name, row in latest.items() if name not in complete)

    def describe(operation, series):
        return f'{operation(series):.2f}' if series else '—'

    def statuses(values):
        return '、'.join(f'{status} {count}' for status, count in sorted(values.items())) or '0'

    lines = [
        '# HGA-K2 独立 TEST 实验',
        '',
        f'TEST 共 {total} 组。完成 200,000 个有效子代的排样 {len(rows)} 组，'
        f'待续算 {total - len(rows)} 组。',
        '使用 original 初始化、VND TCP 评价预算 K=2、种子 20261129 和 S3a-only TCP 调度。',
        '',
        f'- 初始可行 {initial_feasible}/{len(rows)}，最终可行 {len(feasible)}/{len(rows)}。',
        f'- 预算完整的失败状态为 {statuses(failures)}。已保存的异常或未满预算状态为 {statuses(pending)}。',
        f'- 最终可行 Cmax 的均值、中位数和总体标准差分别为 '
        f'{describe(mean, values)}、{describe(median, values)} 和 {describe(pstdev, values)} 秒。',
        f'- 平均初始化、搜索和总运行时间分别为 '
        f'{describe(mean, [float(row["initialization_runtime_s"]) for row in rows])}、'
        f'{describe(mean, [float(row["search_runtime_s"]) for row in rows])} 和 '
        f'{describe(mean, [float(row["runtime_s"]) for row in rows])} 秒。',
        f'- 已记录的并行批次墙钟累计 {sum(batches.values()):.2f} 秒，按各次启动至最后一次结果落盘统计。',
    ]
    if wall_s is not None:
        lines.append(f'- 本次并行批次实际墙钟 {wall_s:.2f} 秒。')
    lines.extend(['', '逐例 CSV 保留已返回的焊接路线、任务归属、显式方向及原生时间线。', ''])
    experiment.write_text(TEST_BASELINES/'hga_k2_summary.md', '\n'.join(lines))


def _read_hga_k2_test_results(items):
    cohort = {item['name']: item for item in items}
    complete, latest, batches = {}, {}, {}
    for row in experiment.read_rows('hga_k2', directory=TEST_BASELINES):
        name = row['layout_id']
        item = cohort.get(name)
        if (item is None or row['split'] != 'test' or str(row['seed']) != str(SEED)
                or int(row['geometry_seed']) != item['geometry_seed']
                or int(row['atomic_task_count']) != item['atoms']):
            continue
        latest[name] = row
        if _complete_assignment_hga(row):
            complete[name] = row
        batch = row['batch_started_ns']
        batches[batch] = max(batches.get(batch, 0.), float(row['batch_elapsed_s']))
    return complete, latest, batches


def hga_k2_test_stage(workers):
    items = load_inputs(TEST, expected_count=None)
    TEST_BASELINES.mkdir(parents=True, exist_ok=True)
    complete, latest, batches = _read_hga_k2_test_results(items)
    pending = [item for item in items if item['name'] not in complete]
    started_ns = time.time_ns()
    started = time.perf_counter()
    print('HGA_K2_TEST', 'layouts', len(items), 'saved', len(complete), 'pending', len(pending), flush=True)

    def save(row):
        row['batch_started_ns'] = started_ns
        row['batch_elapsed_s'] = time.perf_counter() - started
        experiment.append_row('hga_k2', row, directory=TEST_BASELINES,
                              fieldnames=TEST_HGA_FIELDS, allow_shards=True)
        name = row['layout_id']
        latest[name] = row
        if _complete_assignment_hga(row):
            complete[name] = row
        batches[started_ns] = row['batch_elapsed_s']
        print('HGA_K2_TEST_SAVED', name, len(complete), row['iterations'], row['status'], row['error'], flush=True)

    try:
        _run_assignment_jobs(pending, set(), workers, None, _hga_k2_test_job, save)
    finally:
        wall_s = time.perf_counter() - started if pending else None
        _hga_k2_test_summary(len(items), complete, latest, batches, wall_s)
    if len(complete) != len(items):
        raise RuntimeError('HGA-K2 TEST has unfinished layouts in the saved result directory')
    print('HGA_K2_TEST_COMPLETE', len(complete), str(TEST_BASELINES), flush=True)


def _assignment_test_job(item):
    try:
        return _assignment_depth_job(item, 'test') | dict(error='')
    except Exception as error:
        return dict.fromkeys(ASSIGNMENT_TEST_FIELDS, '') | dict(
            split='test', layout_id=item['name'], geometry_seed=item['geometry_seed'],
            atomic_task_count=item['atoms'], gat_layers=item['gat_layers'], seed=SEED,
            evaluation_policy=SCOPE.reference_scheduler_policy_id, final_status='ERROR', error=repr(error),
        )


def _read_assignment_test_results(items):
    cohort = {item['name']: item for item in items}
    complete = {}
    for depth in ASSIGNMENT_TEST_DEPTHS:
        for row in experiment.read_rows(f'gat{depth}_vns6', directory=ASSIGNMENT_TEST_RESULTS):
            name = row['layout_id']
            item = cohort.get(name)
            if item is not None and not row.get('error') and _matches_assignment_vns6_result(row, item, depth, 'test'):
                complete[depth, name] = {key: value for key, value in row.items() if key != 'solution'}
    return complete


def _assignment_test_summary(total, complete, hga_rows):
    from mrta_search.traditional_vns import CONVERGENCE_ROUNDS

    def numbers(rows, field):
        return [float(row[field]) for row in rows if row[field] not in ('', None)]

    def display(values, statistic=mean):
        return f'{statistic(values):.2f}' if values else '—'

    def rate(count):
        return f'{count}/{total} ({count / total:.1%})'

    labels = {0: 'HGA-K2', 2: 'GAT-2 + VNS-6', 3: 'GAT-3 + VNS-6'}
    by_method = {
        0: {name: dict(
            initial_cmax_s=row['initial_cmax_s'], final_cmax_s=row['native_cmax_s'],
            initialization_s=row['initialization_runtime_s'], vns_s=row['search_runtime_s'], total_s=row['runtime_s'],
        ) for name, row in hga_rows.items()},
        **{depth: {name: row for (g, name), row in complete.items() if depth == g} for depth in ASSIGNMENT_TEST_DEPTHS},
    }
    lines = [
        '# GAT-3 与 GAT-2 独立 TEST',
        '',
        f'两组 GNN 各以 {total} 个 TEST 排样为分母。当前保存 {len(complete)}/{2 * total} 条完整结果。'
        'HGA-K2 使用同一批排样的历史 TEST 记录。',
        'Cmax 按可行解统计，时间按各组已完成排样统计。GNN 各运行 1,000 轮 VNS-6，每轮至多 24 次完整 TCP 评价。',
        '',
        '| 方法 | 完成数 | 初始可行率 | 最终可行率 | 初始平均 Cmax | 最终平均 Cmax | 最终 Cmax 中位数 | '
        '最终 Cmax 总体标准差 | 平均初始化 | 平均搜索 | 平均在线耗时 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for depth, rows in by_method.items():
        initial = numbers(rows.values(), 'initial_cmax_s')
        final = numbers(rows.values(), 'final_cmax_s')
        timing = [display(numbers(rows.values(), field)) for field in ('initialization_s', 'vns_s', 'total_s')]
        lines.append(
            f'| {labels[depth]} | {len(rows)}/{total} | {rate(len(initial))} | {rate(len(final))} | '
            f'{display(initial)} | {display(final)} | {display(final, median)} | {display(final, pstdev)} | '
            f'{" | ".join(timing)} |'
        )
    environments = Counter()
    for row in complete.values():
        info = json.loads(row['runtime_environment'])
        environments[info['hostname'], info['cpu_model']] += 1
    lines.extend(['', 'Cmax 和耗时单位均为秒。HGA-K2 耗时取自原 TEST 实验，GNN 耗时随记录保存运行环境。'])
    for (host, cpu), count in sorted(environments.items()):
        lines.append(f'- {host}（{cpu.strip()}）贡献 {count} 条 GNN 计时记录。')
    lines.extend([
        '', '收敛表各单元格为平均 Cmax（秒）和可行排样数。', '',
        '| VNS 轮次 | GAT-3 + VNS-6 | GAT-2 + VNS-6 |',
        '|---:|---:|---:|',
    ])
    for iteration in CONVERGENCE_ROUNDS:
        result = [numbers(by_method[g].values(), f'cmax_{iteration}_s') for g in ASSIGNMENT_TEST_DEPTHS]
        lines.append(f'| {iteration} | ' + ' | '.join(f'{display(x)} / {len(x)}' for x in result) + ' |')
    lines.extend([
        '',
        '配对只使用同一排样上双方均可行的结果。平均改善率按每例相对对照组的 Cmax 降幅计算，平局容差为 1e-8 秒。',
        '',
        '| 方法 | 对照 | 共同可行 | 胜 | 平 | 负 | 平均 Cmax 改善率（%） |',
        '|---|---|---:|---:|---:|---:|---:|',
    ])
    for depth, reference in ((3, 2), (3, 0), (2, 0)):
        candidate, baseline = by_method[depth], by_method[reference]
        improvements = []
        win = tie = loss = 0
        for name in sorted(candidate.keys() & baseline.keys()):
            a, b = candidate[name]['final_cmax_s'], baseline[name]['final_cmax_s']
            if a in ('', None) or b in ('', None):
                continue
            a, b = float(a), float(b)
            delta = b - a
            improvements.append(100 * delta / b)
            tie += abs(delta) <= 1.e-8
            win += delta > 1.e-8
            loss += delta < -1.e-8
        lines.append(f'| {labels[depth]} | {labels[reference]} | {len(improvements)} | '
                     f'{win} | {tie} | {loss} | {display(improvements)} |')
    experiment.write_text(ASSIGNMENT_TEST_RESULTS/'summary.md', '\n'.join(lines) + '\n')


def assignment_test_stage(workers, pilot=False):
    items = load_inputs(TEST, expected_count=500)
    hga_rows, _, _ = _read_hga_k2_test_results(items)
    if len(hga_rows) != len(items):
        raise ValueError('the saved HGA-K2 TEST results do not cover the current TEST')
    gat2 = _read_assignment_checkpoint(_assignment_depth_model_path(2), 2)
    gat3 = _read_assignment_checkpoint(_assignment_depth_model_path(3), 3, gat2['settings'])
    if any(len(ck['history']) != ck['settings']['epochs'] or not matches_dispatch_metadata(ck) for ck in (gat2, gat3)):
        raise ValueError('TEST requires completed AssignmentGAT models using the current S3a configuration')

    ASSIGNMENT_TEST_RESULTS.mkdir(parents=True, exist_ok=True)
    complete = _read_assignment_test_results(items)
    selected = [min(items, key=lambda item: (item['atoms'], item['name']))] if pilot else items
    pending = [item | dict(gat_layers=depth) for item in selected for depth in ASSIGNMENT_TEST_DEPTHS
               if (depth, item['name']) not in complete]
    print('ASSIGNMENT_TEST', len(items), 'layouts', len(complete), 'saved', len(pending), 'pending', flush=True)
    environment = base.resource_info(workers)
    provenance = experiment.json_text({key: environment[key] for key in ('hostname', 'cpu_model', 'threads_per_worker')})

    def save(row):
        depth, name = row['gat_layers'], row['layout_id']
        row['runtime_environment'] = provenance
        experiment.append_row(f'gat{depth}_vns6', row, directory=ASSIGNMENT_TEST_RESULTS,
                              fieldnames=ASSIGNMENT_TEST_FIELDS, allow_shards=True)
        if not row['error'] and _complete_assignment_vns6(row):
            complete[depth, name] = {key: value for key, value in row.items() if key != 'solution'}
        print('ASSIGNMENT_TEST_SAVED', depth, name, row['final_status'], row['final_cmax_s'], row['error'], flush=True)

    try:
        _run_assignment_jobs(pending, set(), workers, _assignment_depth_worker_init, _assignment_test_job,
                             save, initargs=(ASSIGNMENT_TEST_DEPTHS,))
    finally:
        _assignment_test_summary(len(items), complete, hga_rows)
    if any((depth, item['name']) not in complete for item in selected for depth in ASSIGNMENT_TEST_DEPTHS):
        raise RuntimeError('GNN TEST has unfinished layouts in the saved result directory')
    print('ASSIGNMENT_TEST_COMPLETE', len(complete), str(ASSIGNMENT_TEST_RESULTS), flush=True)


def _hybrid_sources(items):
    saved = {}
    for row in experiment.read_rows('gnn_vns', directory=ASSIGNMENT_VALIDATION):
        history = {key: json.loads(row[key]) for key in ASSIGNMENT_METHODS}
        saved[row['layout_id']] = dict(
            initial=json.loads(row['solutions'])['gnn'], seed=int(row['seed']), history=history,
        )
    if saved.keys() != {item['name'] for item in items}:
        raise ValueError('Hybrid validation requires the saved GNN start for every VALIDATION layout')
    return saved


def _hybrid_validation_job(item):
    from mrta_search.gnn_vns_br import FixedWorkspace
    from mrta_search.hybrid_vns import CONVERGENCE_ROUNDS, VNS_ROUNDS, run_hybrid_vns

    tick = time.perf_counter()
    workspace = FixedWorkspace(item['taskset'], CONFIG)
    initial = workspace.restore(item['initial'])
    restoration_s = time.perf_counter() - tick
    previous = item['history']['B']
    if initial.status.value != previous['initial_status'] or (
        initial.feasible and not math.isclose(initial.value, previous['initial_cmax_s'], rel_tol=1.e-10)
    ):
        raise ValueError(f"{item['name']}: restored start differs from the recorded S3a result")
    result = run_hybrid_vns(workspace, initial, item['seed'])
    final = result.state
    schedule = workspace.schedule_result(final)
    solution = experiment.solution_record(workspace.solution(final), final.bits, CONFIG)
    solution['timeline'] = [
        [op.robot_id, op.kind.value, op.start_time, op.end_time, op.start, op.end, op.block_id]
        for op in schedule.operations
    ]
    return dict(
        layout_id=item['name'], atomic_task_count=item['atoms'], seed=item['seed'], iterations=VNS_ROUNDS,
        initial_status=initial.status.value, initial_cmax_s=initial.value if initial.feasible else '',
        final_status=final.status.value, final_cmax_s=final.value if final.feasible else '',
        restoration_evaluations=workspace.evaluations, vns_evaluations=result.evaluations,
        restoration_s=restoration_s, vns_s=result.seconds, runtime_s=restoration_s + result.seconds,
        **{f'cmax_{n}_s': value if value is not None else '' for n, value in zip(CONVERGENCE_ROUNDS, result.convergence)},
        operator_stats=experiment.json_text(result.operator_stats), solution=experiment.json_text(solution),
    )


def _hybrid_validation_summary(complete, sources):
    from mrta_search.hybrid_vns import CONVERGENCE_ROUNDS, OPERATOR_NAMES, PHASE_NAMES

    if not complete:
        return
    hga = _assignment_hga_results()
    names = sorted(complete)
    methods = ('GNN+VNS-4', 'GNN+VNS-6', 'HGA-K2', 'Hybrid-VNS-4')
    vns_methods = (methods[0], methods[1], methods[3])
    records = {method: {} for method in methods}

    def blank_number(value):
        return float(value) if value not in ('', None) else None

    def display_mean(values):
        finite = [value for value in values if value is not None]
        return f'{mean(finite):.2f}' if finite else '—'

    for name in names:
        history, hybrid = sources[name]['history'], complete[name]
        for method, key in zip(methods[:2], ASSIGNMENT_METHODS):
            records[method][name] = history[key]
        reference = hga[name]
        records[methods[2]][name] = dict(
            final_cmax_s=blank_number(reference['native_cmax_s']),
            vns_s=float(reference['search_runtime_s']), total_s=float(reference['runtime_s']),
        )
        records[methods[3]][name] = dict(
            final_cmax_s=blank_number(hybrid['final_cmax_s']),
            vns_s=float(hybrid['vns_s']), total_s=float(hybrid['runtime_s']),
            **{f'cmax_{n}_s': blank_number(hybrid[f'cmax_{n}_s']) for n in CONVERGENCE_ROUNDS},
        )
    deadlocked = {name for name in names if complete[name]['initial_status'] == 'DEADLOCK'}
    cmax = {method: {name: row['final_cmax_s'] for name, row in rows.items()}
            for method, rows in records.items()}
    tolerance = 1.e-8
    wins, shared = Counter(), Counter()
    for name in names:
        best = min(cmax[method][name] for method in methods if cmax[method][name] is not None)
        first = [method for method in methods if cmax[method][name] is not None
                 and abs(cmax[method][name] - best) <= tolerance]
        (wins if len(first) == 1 else shared).update(first)

    lines = [
        '# Hybrid-VNS-4 配对验证',
        '',
        f'已完成 {len(names)}/500 组。四种方法的统计使用这批相同的排样。',
        'Hybrid 每例复用已保存的 GNN 路线和方向，恢复一次 S3a 初始状态，再运行 1,000 轮。'
        '每轮至多 24 次完整 TCP 评价。',
        '可行方案优于失败方案。双方可行时，比较 Cmax，差值不超过 1e-8 秒计为并列。',
        '',
        '| 方法 | 最终可行 | 最终平均 Cmax（秒） | 独占最优 | 并列最优 | 平均搜索（秒） | 平均总计（秒） |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for method in methods:
        count = sum(value is not None for value in cmax[method].values())
        rows = records[method].values()
        lines.append(f'| {method} | {count}/{len(names)} | {display_mean(cmax[method].values())} | '
                     f'{wins[method]} | {shared[method]} | {display_mean(r["vns_s"] for r in rows)} | '
                     f'{display_mean(r["total_s"] for r in rows)} |')
    lines.extend([
        '',
        '历史方法使用原实验保存的运行时间。Hybrid 总计包含工作区构建、初始状态恢复和搜索，'
        '计入首次编译等待。先行样本与续跑样本的耗时按各自运行环境记录并汇总。',
        '',
        '| 方法 1 | 方法 2 | 方法 1 胜 | 方法 2 胜 | 并列可行 | 均失败 | 共同可行 | Cmax 平均差（1 − 2，秒） |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ])
    for left, right in combinations(methods, 2):
        left_wins = right_wins = ties = both_failed = 0
        differences = []
        for name in names:
            a, b = cmax[left][name], cmax[right][name]
            if a is None and b is None:
                both_failed += 1
            elif a is None:
                right_wins += 1
            elif b is None:
                left_wins += 1
            else:
                differences.append(a - b)
                if abs(a - b) <= tolerance:
                    ties += 1
                elif a < b:
                    left_wins += 1
                else:
                    right_wins += 1
        lines.append(f'| {left} | {right} | {left_wins} | {right_wins} | {ties} | {both_failed} | '
                     f'{len(differences)} | {display_mean(differences)} |')
    lines.extend([
        '',
        f'各单元格依次为平均 Cmax（秒）、可行数、恢复的初始死锁数。初始死锁共 {len(deadlocked)} 组。',
        '',
        f"| 轮次 | {' | '.join(vns_methods)} |",
        '|---|---:|---:|---:|',
    ])
    for n in CONVERGENCE_ROUNDS:
        columns = []
        for method in vns_methods:
            field = f'cmax_{n}_s'
            rows = records[method]
            viable = {name for name, row in rows.items() if row[field] is not None}
            columns.append(f'{display_mean(rows[name][field] for name in names)} / '
                           f'{len(viable)} / {len(viable & deadlocked)}')
        lines.append(f"| {n} | {' | '.join(columns)} |")

    stats = [json.loads(complete[name]['operator_stats']) for name in names]
    lines.extend([
        '',
        '扰动改善按扰动前后的直接得分比较。局部下降按实际接受的单步计数。Cmax 改善量只累加可行阶段的'
        '可行到可行单步，包括最终未被全局接受的下降链。首次恢复归给直接产生第一个可行候选的算子。',
        '',
        '| 阶段 | 算子 | TCP 评价 | 改善接受 | 累计局部 Cmax 改善（秒） | 首次死锁恢复 |',
        '|---|---|---:|---:|---:|---:|',
    ])
    for phase, label in zip(PHASE_NAMES, ('扰动', '局部下降')):
        for operator in OPERATOR_NAMES:
            rows = [row[phase][operator] for row in stats]
            evaluations = sum(r['tcp_evaluations'] for r in rows)
            accepts = sum(r['accepted_improvements'] for r in rows)
            gain = sum(r['cmax_gain_s'] for r in rows)
            recoveries = sum(r['first_deadlock_recoveries'] for r in rows)
            lines.append(f'| {label} | {operator} | {evaluations} | {accepts} | {gain:.2f} | {recoveries} |')
    experiment.write_text(ASSIGNMENT_VALIDATION / f'{HYBRID_RESULTS}_summary.md', '\n'.join(lines) + '\n')


def hybrid_validation_stage(cases, workers):
    started = time.perf_counter()
    items = _assignment_validation_order(validation_inputs())
    sources = _hybrid_sources(items)
    # Select the smallest layout in each initial status for the functional runs.
    by_size = sorted(items, key=lambda item: (item['atoms'], item['name']))
    smoke = [next(i for i in by_size if sources[i['name']]['history']['B']['initial_status'] == status)
             for status in ('FEASIBLE', 'DEADLOCK')]
    pilot = {item['name'] for item in smoke}
    ordered = smoke + [item for item in items if item['name'] not in pilot]
    complete = {
        row['layout_id']: {key: value for key, value in row.items() if key != 'solution'}
        for row in experiment.read_rows(HYBRID_RESULTS, directory=ASSIGNMENT_VALIDATION)
    }
    pending = [item | sources[item['name']] for item in ordered[:cases] if item['name'] not in complete]

    def save(row):
        experiment.append_row(HYBRID_RESULTS, row, directory=ASSIGNMENT_VALIDATION,
                              fieldnames=HYBRID_FIELDS, allow_shards=True)
        complete[row['layout_id']] = {key: value for key, value in row.items() if key != 'solution'}
        print('HYBRID_SAVED', len(complete), row['layout_id'], row['initial_status'], row['final_status'],
              row['final_cmax_s'], row['vns_evaluations'], round(row['vns_s'], 2), flush=True)

    try:
        _run_assignment_jobs(pending, pilot, workers, None, _hybrid_validation_job, save, threaded=True)
    finally:
        _hybrid_validation_summary(complete, sources)
    print('HYBRID_COMPLETE', len(complete), 'wall_s', round(time.perf_counter() - started, 2), flush=True)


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


UNIFIED=ROOT/'results/tcp_event_v1/unified_scheduler_pilot'
UNIFIED_FIELDS=('phase','split','layout_id','geometry_seed','atomic_tasks','seed','attempt','status',
    'cmax_s','runtime_s','iterations','termination_reason','evaluations','vnd_evaluations','accepted',
    'initial_feasible','old_status','old_cmax_s','old_runtime_s','old_evaluations','original_deadlock',
    'missing_route','policy','parameters','solution','timeline','diagnostic','error')


def unified_rows():
    path=UNIFIED/'results.csv'
    return read_csv(path) if path.exists() else []


def unified_latest():
    return {(r['phase'],r['layout_id']):r for r in unified_rows()}


def unified_append(row):
    previous=[r for r in unified_rows() if (r['phase'],r['layout_id'])==(row['phase'],row['layout_id'])]
    row['attempt']=1+max((int(r['attempt']) for r in previous),default=0)
    experiment.append_row('results',row,directory=UNIFIED,fieldnames=UNIFIED_FIELDS)
    print('UNIFIED_RESULT',base.json_text({k:v for k,v in row.items() if k not in ('solution','timeline','diagnostic','parameters')}),flush=True)


def unified_row(item,phase,split,old=None):
    old=old or {}
    return dict.fromkeys(UNIFIED_FIELDS,'')|dict(phase=phase,split=split,layout_id=item['name'],
        geometry_seed=item['geometry_seed'],atomic_tasks=item.get('atoms',''),seed=SEED,status='ERROR',
        old_status=old.get('status',''),old_cmax_s=old.get('native_cmax_s',''),old_runtime_s=old.get('runtime_s',''),
        old_evaluations=old.get('native_evaluations',old.get('reference_calls','')),
        original_deadlock=int(old.get('status')=='DEADLOCK'),policy=SCOPE.reference_scheduler_policy_id,
        parameters=base.json_text(dict(search=asdict(SETTINGS),dispatch=dict(order='S3A_ONLY'))))


def unified_selection():
    """Select fixed complete-layout strata from old records, without rescheduling."""
    import numpy as np
    saved=unified_latest()
    previous=[r for (phase,_),r in saved.items() if phase=='T1']
    old=read_csv(LEGACY_RESULTS/'teachers.csv') if (LEGACY_RESULTS/'teachers.csv').exists() else [
        dict(layout_id=r['layout_id'],geometry_seed=r['geometry_seed'],atomic_task_count=r['atomic_tasks'],
             status=r['old_status'],native_cmax_s=r['old_cmax_s'],runtime_s=r['old_runtime_s'],
             reference_calls=r['old_evaluations'],route_available=str(int(bool(r['solution']))),solution=r['solution'])
        for r in previous]
    failed=[row for row in old if row['status']=='DEADLOCK']
    if len(old) not in (50,3000) or len(failed)!=5:raise ValueError('the old teachers or completed pilot cohort is required')
    feasible=sorted((row for row in old if row['status']=='FEASIBLE' and row['route_available']=='1'),
        key=lambda r:(int(r['atomic_task_count']),r['layout_id']))
    selected=list(failed)
    for group in np.array_split(np.arange(len(feasible)),5):
        selected.extend(feasible[int(group[i])] for i in np.linspace(0,len(group)-1,9,dtype=int))
    teachers={r['layout_id']:r for r in selected}
    train=load_inputs(wanted=set(teachers))
    history=LEGACY_VALIDATION_RESULTS/'gnn_depths.csv'
    validation_old=({r['layout_id']:r for r in read_csv(history) if r['gat_layers']=='2'} if history.exists() else
        {r['layout_id']:dict(layout_id=r['layout_id'],geometry_seed=r['geometry_seed'],
             atomic_task_count=r['atomic_tasks'],status=r['old_status'],native_cmax_s=r['old_cmax_s'],
             runtime_s=r['old_runtime_s'],native_evaluations=r['old_evaluations'])
         for (phase,_),r in saved.items() if phase=='GAT2'})
    if len(validation_old) not in (50,500):raise ValueError('the old validation rows or completed pilot cohort is required')
    ordered=sorted(validation_old.values(),key=lambda r:(int(r['atomic_task_count']),r['layout_id']))
    chosen=[]
    for group in np.array_split(np.arange(len(ordered)),10):
        chosen.extend(ordered[int(group[i])]['layout_id'] for i in np.linspace(0,len(group)-1,5,dtype=int))
    validation=load_inputs(VALIDATION,500,wanted=set(chosen))
    if len(train)!=50 or len(validation)!=50:raise ValueError('expected 50 TRAIN and 50 VALIDATION layouts')
    for item in train:
        row=teachers[item['name']]
        if item['geometry_seed']!=int(row['geometry_seed']) or item['atoms']!=int(row['atomic_task_count']):
            raise ValueError('old teacher and unchanged fixed taskset differ')
    return train,teachers,validation,validation_old


def unified_warmup(*,hga_search=False):
    import numpy as np
    from mrta_reference.tcp_scheduler import numeric_parameters,tcp_unified_dispatch
    empty=[np.empty(0,np.int64) for _ in range(4)]
    tcp_unified_dispatch(empty,empty,np.empty((0,2,2)),np.empty(0),numeric_parameters(CONFIG))
    if hga_search:
        from mrta_reference.model import ParentWeld
        from mrta_reference.fixed_taskset import generate_taskset
        ts=generate_taskset((ParentWeld('_compile_upper',(1.,10.),(2.,10.)),
            ParentWeld('_compile_lower',(10.,2.),(11.,2.))),CONFIG)
        with open(os.devnull,'w') as sink,redirect_stdout(sink):
            result=base.run_adapted_hga(ts.parents,CONFIG,replace(SETTINGS,max_iterations=1),seed=SEED,
                time_limit=math.inf,scope=SCOPE,checkpoints=(),certify=False,
                candidate_evaluator=base.priority_schedule,fixed_taskset=ts,init_mode='original')
        if result.iterations!=1 or result.certifier_calls:raise RuntimeError('native HGA compiler warm-up failed')




def unified_rescore(train,teachers,*,phase='T1'):
    import numpy as np
    from mrta_baselines.wag_vns import _tables_for,_schedule_from_arrays
    from mrta_reference.solution import block_map
    from mrta_reference.tcp_scheduler import numeric_parameters,tcp_unified_dispatch
    done=unified_latest();unified_warmup()
    for item in train:
        name=item['name']
        if (phase,name) in done:continue
        old=teachers[name];row=unified_row(item,phase,'train',old)
        if old.get('route_available')!='1' or not old.get('solution'):
            row.update(status='NO_SAVED_ROUTE',missing_route=1,runtime_s=0.,evaluations=0,
                termination_reason='old teacher has no complete route; no replacement is fabricated')
            unified_append(row);continue
        started=time.perf_counter()
        solution,bits=experiment.restore_solution(item['taskset'],old)
        ids,index,points,travel,processing=_tables_for(block_map(solution,CONFIG),CONFIG)
        routes=[np.array([index[j] for j in route.block_ids],np.int64) for route in solution.routes]
        vectors=[np.array(v,np.int64) for v in bits]
        parameters=numeric_parameters(CONFIG)
        native,info=tcp_unified_dispatch(routes,vectors,points,processing,parameters)
        code=int(native[3]);status={0:'FEASIBLE',1:'INFEASIBLE',2:'DEADLOCK',4:'NUMERIC_FAILURE'}[code]
        schedule=_schedule_from_arrays(native[0],vectors,native[1],native[2],ids,SCOPE.reference_scheduler_policy_id)
        row.update(status=status,cmax_s=native[0] if code==0 else '',runtime_s=time.perf_counter()-started,
            evaluations=1,termination_reason=status,missing_route=0,solution=old['solution'],
            timeline=base.json_text(experiment.schedule_record(schedule)),diagnostic=base.json_text(dict(dispatch_info=info.tolist())))
        unified_append(row)


def unified_worker_init():
    base.worker_init();unified_warmup(hga_search=True)






def unified_hga_job(job):
    item,old=job[:2]
    phase=job[2] if len(job)>2 else 'T2'
    print('UNIFIED_HGA_LAYOUT_START',item['name'],item['atoms'],flush=True)
    result=teacher_job(item,base.resource_info(1),include_timeline=True,time_limit=1800.)
    row=unified_row(item,phase,'train',old)
    row.update(status=result['status'],cmax_s=result['native_cmax_s'],runtime_s=result['runtime_s'],
        iterations=result['iterations'],termination_reason=result['termination_reason'],
        evaluations=result['reference_calls'],vnd_evaluations=result['vnd_native_candidate_evaluations'],
        initial_feasible=result['initialization_feasible'],solution=result['solution'],timeline=result.get('timeline',''),
        diagnostic=result['tcp_diagnostics'],error=result['error'])
    return row


def unified_hga(train,teachers,workers,alongside_gat=None,*,phase='T2'):
    done=unified_latest()
    pending=[item for item in train if (phase,item['name']) not in done or done[phase,item['name']]['status'] in ('ERROR','INCOMPLETE','INTERRUPTED')]
    if not pending:return
    allocation=base.resource_info(workers);count=allocation['cpu_workers']
    print('UNIFIED_HGA_START',base.json_text(dict(layouts=len(pending),workers=count,iterations=200000,environment=allocation)),flush=True)
    with ProcessPoolExecutor(max_workers=count,initializer=unified_worker_init) as pool:
        futures={pool.submit(unified_hga_job,(item,teachers[item['name']],phase)):item['name'] for item in pending}
        def collect(completed):
            for future in completed:
                row=future.result();unified_append(row);del futures[future]
                unified_summary()
        if alongside_gat is not None:
            unified_gat(*alongside_gat,on_case=lambda:collect([future for future in futures if future.done()]))
        while futures:
            completed,_=wait(futures,timeout=30,return_when=FIRST_COMPLETED)
            if not completed:
                print('UNIFIED_HGA_RUNNING',len(futures),'layouts pending',flush=True)
            collect(completed)


def unified_gat(validation,old,on_case=None):
    training,_=learning_modules()
    model,checkpoint=training.load_model('scale1000',path=LEGACY_MODEL,gat_layers=2)
    training._initialization_warmup();done=unified_latest()
    for item in validation:
        name=item['name']
        if ('GAT2',name) in done:continue
        with open(os.devnull,'w') as sink,redirect_stdout(sink):
            result=training.run_one('validation',name,item['taskset'],SEED,dataset='scale1000',
                source='scale1000_0p5m',model=model,checkpoint=checkpoint,trial='unified_scheduler_diagnostic',include_timeline=True)
        detail=json.loads(result['diagnostic']);row=unified_row(item,'GAT2','validation',old[name])
        row.update(status=result['status'],cmax_s=result['native_cmax_s'] if result['status']=='FEASIBLE' else '',
            runtime_s=result['runtime_s'],iterations=result['iterations'],termination_reason=result['termination_reason'],
            evaluations=result['coordination_calls'],accepted=detail['accepted'],parameters=result['parameters'],
            solution=result['solution'],timeline=result['timeline'],diagnostic=result['diagnostic'])
        unified_append(row)
        if on_case is not None:on_case()
        unified_summary()


def unified_summary():
    import numpy as np
    rows=list(unified_latest().values())
    lines=['# 统一S2-first + S3a-fallback：端到端Pilot','',
        '共享入口保持S2-first、S3a兜底，S2采用first且最多128节点；初始TCP冲突/数值异常不走普通死锁恢复。已完成COMBINED/T1/GAT2使用100ms软时间预算，其HGA长跑因小时级成本已停止。当前按单例200000有效子代、30分钟以内目标标定更严格预算；下列短跑使用各自注明的参数。',
        '未改变SD=3.5m、DD=3.0m、epsilon、方向基因、固定切分/资格/原子合并。原始候选路线及固定方向与实际解码执行顺序分别保存。最终复用已算时间线，不做独立认证或重复终评。','',
        '|阶段|完成/50|FEASIBLE|其他状态|运行秒中位/最大|', '|---|---:|---:|---|---:|']
    phases=['COMBINED','T1','T2','GAT2']+sorted({r['phase'] for r in rows if '_S3A_' in r['phase'] and not r['phase'].startswith('PROFILE_')})
    for phase in phases:
        group=[r for r in rows if r['phase']==phase];status=Counter(r['status'] for r in group)
        times=[float(r['runtime_s']) for r in group]
        lines.append(f"|{phase}|{len(group)}/50|{status.pop('FEASIBLE',0)}|{dict(status)}|{median(times) if times else 0:.6f}/{max(times,default=0):.6f}|")
    combined=[r for r in rows if r['phase']=='COMBINED']
    if combined:
        times=[float(r['runtime_s']) for r in combined]
        kept=sum(r['status']=='FEASIBLE' and not int(r['original_deadlock']) for r in combined)
        fallback=sum(json.loads(r['diagnostic'])['dispatch_info'][3] for r in combined)
        recovered=sum(r['status']=='FEASIBLE' and json.loads(r['diagnostic'])['dispatch_info'][0]==3 for r in combined)
        lines.extend(['',f'组合调度：实际保留原19可行{kept}/19；S3a兜底调用{int(fallback)}次，实际成功{recovered}次。时间均值/中位/P95/最大：{mean(times):.6f}/{median(times):.6f}/{np.percentile(times,95):.6f}/{max(times):.6f}秒。'])
    index={(r['phase'],r['layout_id']):r for r in rows}
    for phase in sorted({r['phase'] for r in rows if r['phase'].startswith('T2_S3A_')}):
        group=[r for r in rows if r['phase']==phase]
        stopped=[r for r in group if r['status']=='INTERRUPTED']
        if stopped:
            total_wall=max(json.loads(r['diagnostic']).get('total_wall_s',0.) for r in stopped)
            lines.extend(['',f'用户要求总墙钟超过30分钟全部停止；本轮在{total_wall:.2f}秒（{total_wall/60:.3f}分钟）终止全部父子进程，没有后台实验继续运行。中断记录中的子代数和搜索时间是最后日志下界，未取得最终路线/时间线，不作为完整教师或算法判优依据。'])
        lines.extend(['',f'{phase}：200000有效子代实测速，单例目标≤1800秒；未完成预算的记录不计入有效教师。','',
            '|排样|状态|已记录子代|已记录搜索分钟|旧Cmax|旧路线新调度Cmax|新HGA Cmax|',
            '|---|---|---:|---:|---:|---:|---:|'])
        for r in group:
            t1=index.get((phase.replace('T2_','T1_',1),r['layout_id']),{})
            prefix='≥' if r['status']=='INTERRUPTED' else ''
            lines.append(f"|{r['layout_id']}|{r['status']}|{prefix}{r['iterations']}|{prefix}{float(r['runtime_s'])/60:.3f}|{r['old_cmax_s']}|{t1.get('cmax_s','')}|{r['cmax_s'] or '未完成'}|")
        within=sum(int(r['iterations'])==200000 and float(r['runtime_s'])<=1800 for r in group)
        lines.append(f'已记录{len(group)}例，其中{within}例同时完成200000有效子代并在30分钟以内。INCOMPLETE的Cmax仅为中途已找到方案，不用于完整预算判优；调度失败或搜索限额耗尽均不证明物理无解。')
    pairs=[(r,index['T1',r['layout_id']]) for r in rows if r['phase']=='T2' and ('T1',r['layout_id']) in index
        and r['status']=='FEASIBLE' and index['T1',r['layout_id']]['status']=='FEASIBLE']
    if pairs:
        change=[100*(float(a['cmax_s'])/float(b['cmax_s'])-1) for a,b in pairs]
        differences=[float(a['cmax_s'])-float(b['cmax_s']) for a,b in pairs]
        lines.extend(['',f'T2对T1共同可行{len(pairs)}例，Cmax胜/平/负={sum(x< -1e-7 for x in differences)}/{sum(abs(x)<=1e-7 for x in differences)}/{sum(x>1e-7 for x in differences)}；平均/中位配对变化={mean(change):+.4f}%/{median(change):+.4f}%。'])
    failed=[r for r in rows if r['phase']=='T1' and int(r['original_deadlock'])]
    if failed:
        lines.extend(['','原5个死锁教师：以下T2列指已停止的100ms批跑，新策略见上方实测速表。','', '|排样|原子任务数|T1|T2|T2 Cmax|T2秒|',
            '|---|---:|---|---|---:|---:|'])
        for original in failed:
            result=index.get(('T2',original['layout_id']),{})
            lines.append(f"|{original['layout_id']}|{original['atomic_tasks']}|{original['status']}|{result.get('status','未完成/已停止')}|{result.get('cmax_s','')}|{result.get('runtime_s','')}|")
    gat=[r for r in rows if r['phase']=='GAT2' and r['status']=='FEASIBLE' and r['old_cmax_s']]
    if gat:
        change=[100*(float(r['cmax_s'])/float(r['old_cmax_s'])-1) for r in gat]
        differences=[float(r['cmax_s'])-float(r['old_cmax_s']) for r in gat]
        lines.extend(['',f'GAT-2与旧版本共同可行{len(gat)}例，Cmax胜/平/负={sum(x< -1e-7 for x in differences)}/{sum(abs(x)<=1e-7 for x in differences)}/{sum(x>1e-7 for x in differences)}；平均/中位配对Cmax变化={mean(change):+.4f}%/{median(change):+.4f}%。',
            f"共同可行Cmax旧/新均值={mean(float(r['old_cmax_s']) for r in gat):.3f}/{mean(float(r['cmax_s']) for r in gat):.3f}秒；旧/新运行秒均值={mean(float(r['old_runtime_s']) for r in gat):.3f}/{mean(float(r['runtime_s']) for r in gat):.3f}。",
            f"本次VNS接受次数合计={sum(int(r['accepted']) for r in gat)}；调度评价次数旧/新合计={sum(int(r['old_evaluations']) for r in gat)}/{sum(int(r['evaluations']) for r in gat)}。旧CSV未保存VNS接受次数，不能补造旧值或计算其变化。",
            '旧checkpoint只用于诊断，不是新调度目标下训练完成的模型。直接恢复checkpoint的BRConfig配置；本阶段未修改网络、特征、M1–M6或BRConfig默认值。旧/新运行时间来自不同机器及并发条件，不解释为纯调度器速度比。'])
    total=sum(float(r['runtime_s']) for r in rows if r['phase']=='T2')
    n=sum(r['phase']=='T2' for r in rows)
    cost=(f'T2已记录计算秒数合计={total:.3f}；按当前{n}例均值外推3000例单进程计算小时={total/n*3000/3600:.3f}。'
          if n else 'T2尚无完成200000有效子代的案例，暂不能按完整案例外推3000例成本。')
    probes=[r for r in rows if r['phase'].startswith('PROFILE_')]
    if probes:
        lines.extend(['','性能短跑（每例2000有效子代，不计入完整T2）：','',
            '|策略/预算|排样|可行状态|实测秒|调度次数|S2累计秒|S3a累计秒|线性外推200000次/分钟|',
            '|---|---|---|---:|---:|---:|---:|---:|'])
        for r in probes:
            detail=json.loads(r['diagnostic']);projected=detail['linear_200000_s']/60
            measured=[detail.get('tcp',{}).get(p,{}).get('dispatch_cost',{}) for p in ('initialization','search')]
            s2=f"{sum(x.get('s2_seconds',0) for x in measured):.3f}" if any(measured) else '—'
            s3=f"{sum(x.get('s3a_seconds',0) for x in measured):.3f}" if any(measured) else '—'
            lines.append(f"|{r['phase']}|{r['layout_id']}|{r['status']}|{float(r['runtime_s']):.3f}|{r['evaluations']}|{s2}|{s3}|{projected:.2f}|")
        lines.append('短跑外推含初始化开销，后续种群分布与缓存命中会变化；不能替代200000有效子代的实测。100ms慢批跑已因小时级开销终止，没有完整T2结果。当前先标定S2-first的严格预算，S3a-first仅作备选。')
    dispatch_probes=[r for r in rows if r['phase'].startswith('DISPATCH_S2_')]
    if dispatch_probes:
        lines.extend(['','S2严格限时、S3a兜底：固定输入预算测量','',
            '|S2时间预算|完成|可行|保留原19例|耗时均值/P95/最大ms|相对100ms共同可行Cmax平均变化|',
            '|---|---:|---:|---:|---:|---:|'])
        for phase in sorted({r['phase'] for r in dispatch_probes}):
            group=[r for r in dispatch_probes if r['phase']==phase]
            changes=[100*(float(r['cmax_s'])/float(index['COMBINED',r['layout_id']]['cmax_s'])-1)
                for r in group if r['status']=='FEASIBLE' and index['COMBINED',r['layout_id']]['status']=='FEASIBLE']
            times=[float(r['runtime_s'])*1000 for r in group]
            kept=sum(r['status']=='FEASIBLE' and not int(r['original_deadlock']) for r in group)
            lines.append(f"|{phase}|{len(group)}|{sum(r['status']=='FEASIBLE' for r in group)}|{kept}|{mean(times):.3f}/{np.percentile(times,95):.3f}/{max(times):.3f}|{mean(changes) if changes else 0:+.3f}%|")
    lines.extend(['',cost+'完整50例完成前不作全量教师重跑判断。',
        'TRAIN取全部5个原死锁及2995份完整可行路线的5个任务数量分层、每层9份；VALIDATION按任务数量分为10层、每层5份。相同排样、固定切分及原随机种子均复用，没有重新生成几何。',
        'T1对5个旧DEADLOCK教师若无完整保存路线，记NO_SAVED_ROUTE、不伪造路线或Cmax；T2独立检验这5例能否由新搜索恢复。',
        'results.csv保存必要路线、方向、主评价器已返回时间线及诊断；没有另建清单、哈希或模型文件。',''])
    UNIFIED.mkdir(parents=True,exist_ok=True);base.write_text(UNIFIED/'summary.md','\n'.join(lines))


def unified_pilot(args):
    if args.unified_phase=='summary':unified_summary();return
    train,teachers,validation,old=unified_selection()
    print('UNIFIED_SELECTION',base.json_text(dict(train=[i['name'] for i in train],validation=[i['name'] for i in validation],
        original_deadlocks=[name for name,row in teachers.items() if row['status']=='DEADLOCK'])),flush=True)
    if args.unified_phase in ('rescore','all'):unified_rescore(train,teachers);unified_summary()
    if args.unified_phase=='gat':unified_gat(validation,old);unified_summary()
    if args.unified_phase in ('hga','all'):
        unified_hga(train,teachers,args.workers,alongside_gat=(validation,old) if args.unified_phase=='all' else None)
        if args.unified_phase=='all' and any(('GAT2',i['name']) not in unified_latest() for i in validation):
            unified_gat(validation,old)
        unified_summary()


S3A_PILOT=ROOT/'results/tcp_event_v1/hga_k2_0p5m_s3a_pilot'
S3A_CASES=(('scale_validation_0129',155),('scale_validation_0136',135),
    ('scale_validation_0347',127),('scale_validation_0012',155),
    ('scale_validation_0015',135),('scale_validation_0009',127))
S3A_FIELDS=('layout_id','geometry_seed','atomic_task_count','seed','s0_status','s0_cmax_s',
    's0_runtime_s','s0_evaluation_policy','status','native_cmax_s','runtime_s',
    'initialization_runtime_s','search_runtime_s','iterations','termination_reason',
    'initialization_feasible','terminal_failure_reason','reference_calls',
    'vnd_native_candidate_evaluations','native_phase_counts','parameters',
    'scientific_parameters','evaluation_policy','runtime_environment','worker_peak_rss_mb','error')


def s3a_history():
    rows=read_csv(LEGACY_VALIDATION_RESULTS/'hga_k2.csv')
    if len(rows)!=500 or len({r['layout_id'] for r in rows})!=500:
        raise ValueError('expected the existing 500 distinct S0 validation results')
    for row in rows:
        if (row['evaluation_policy']!='NATIVE_TCP_OPERATION_EVENT_V1'
            or int(row['iterations'])!=200000 or row['termination_reason']!='ITERATION_LIMIT'
            or int(row['seed'])!=SEED or not base.matching_parameters(row['parameters'],SETTINGS)
            or json.loads(row['scientific_parameters'])!=CONFIG.scientific_mapping()):
            raise ValueError('historical result is not the prescribed original S0 HGA-K2')
    if Counter(r['status'] for r in rows)!=Counter(FEASIBLE=497,DEADLOCK=3):
        raise ValueError('historical 497/3 outcomes differ')
    return rows


def s3a_row(item,old,environment):
    return dict.fromkeys(S3A_FIELDS,'') | dict(layout_id=item['name'],
        geometry_seed=item['geometry_seed'],atomic_task_count=item['atoms'],seed=SEED,
        s0_status=old['status'],s0_cmax_s=old['native_cmax_s'],s0_runtime_s=old['runtime_s'],
        s0_evaluation_policy=old['evaluation_policy'],status='PENDING',iterations=0,
        parameters=base.json_text(asdict(SETTINGS)),
        scientific_parameters=base.json_text(CONFIG.scientific_mapping()),
        evaluation_policy=SCOPE.reference_scheduler_policy_id,
        runtime_environment=base.json_text(environment))


def s3a_job(item,row):
    started=time.perf_counter()
    row=dict(row)
    try:
        if hga._FIXED_INITIALIZATION_SHORTEST:
            raise ValueError('original HGA initialization requires shortest=False')
        result=base.run_adapted_hga(item['taskset'].parents,CONFIG,SETTINGS,seed=SEED,
            time_limit=3500.,scope=SCOPE,checkpoints=(),certify=False,
            candidate_evaluator=base.priority_schedule,fixed_taskset=item['taskset'],
            init_mode='original',initialization_only=False)
        terminal=result.tcp_diagnostics.get('terminal_failure') or {}
        feasible=bool(result.schedule is not None and result.schedule.feasible)
        complete=result.iterations==200000 and result.termination_reason=='ITERATION_LIMIT'
        reason='' if feasible else terminal.get('reason') or 'unknown'
        status=('FEASIBLE' if feasible else 'DEADLOCK' if reason=='dispatch_deadlock'
            else 'INFEASIBLE' if reason=='initial_tcp_conflict' else 'NUMERIC_FAILURE'
            if reason=='numeric_failure' else 'NO_FEASIBLE_AFTER_FULL_BUDGET')
        if not complete:
            status='TIME_LIMIT' if result.termination_reason=='TIME_LIMIT' else 'INCOMPLETE'
        row.update(status=status,native_cmax_s=result.schedule.cmax if complete and feasible else '',
            runtime_s=result.actual_runtime,initialization_runtime_s=result.initialization_time,
            search_runtime_s=result.search_time,iterations=result.iterations,
            termination_reason=result.termination_reason,
            initialization_feasible=int(result.tcp_diagnostics['initialization_feasible']),
            terminal_failure_reason=reason,reference_calls=result.reference_calls,
            vnd_native_candidate_evaluations=result.accounting['vnd_native_candidate_evaluations'],
            native_phase_counts=base.json_text({p:result.tcp_diagnostics[p] for p in base.PHASES}))
        if (result.certifier_calls or result.accounting['tcp_gi_candidate_evaluations']
            or result.accounting['vnd_native_candidate_evaluations']>2*result.accounting['vnd_unique_calls']):
            raise RuntimeError('unexpected certification, initialization or VND budget')
    except Exception as error:
        row.update(status='ERROR',termination_reason='ERROR',error=repr(error),
            runtime_s=time.perf_counter()-started,native_cmax_s='')
    row['worker_peak_rss_mb']=base.peak_working_set_mb()
    return row


def s3a_acceptance(rows):
    finished=[r for r in rows if r['status']!='PENDING']
    times=[float(r['runtime_s']) for r in finished if r['runtime_s']!='']
    feasible=[r for r in rows if r['status']=='FEASIBLE']
    return (len(feasible)>=4,
        sum(r['s0_status']=='FEASIBLE' for r in feasible)==3,
        sum(r['s0_status']=='DEADLOCK' for r in feasible)>=1,
        sum(int(r['iterations'])==200000 and r['termination_reason']=='ITERATION_LIMIT' for r in rows)==6,
        len(times)==6 and median(times)<=1800.,len(times)==6 and max(times)<=3500.,
        len(finished)==6 and all(r['status'] not in ('NUMERIC_FAILURE','ERROR') for r in rows))


def s3a_summary(latest,history):
    rows=[latest[name] for name,_ in S3A_CASES]
    finished=[r for r in rows if r['status']!='PENDING']
    times=[float(r['runtime_s']) for r in finished if r['runtime_s']!='']
    feasible=[r for r in rows if r['status']=='FEASIBLE']
    retained=sum(r['s0_status']=='FEASIBLE' for r in feasible)
    recovered=sum(r['s0_status']=='DEADLOCK' for r in feasible)
    complete=sum(int(r['iterations'])==200000 and r['termination_reason']=='ITERATION_LIMIT' for r in rows)
    checks=s3a_acceptance(rows)
    passed=all(checks)
    historical_times=[float(r['runtime_s']) for r in history]
    historical_cmax=[float(r['native_cmax_s']) for r in history if r['status']=='FEASIBLE']
    lines=['# HGA-K2 S3a-only 六组端到端实验','',
        '统一入口直接调用既有 S3a；无 S2、分支恢复或其他回退。轻量路径关闭仲裁事件记录。',
        '固定原始 VALIDATION 几何、任务集、种子20261129；μ20、λ10、α20、200000有效子代；原初始化、EXPLICIT、ROUTE_CYCLE、VND TCP cap=2、certify=False。',
        'SD=3.5m、DD=3.0m、完整X/Y与连续MOVE/SETUP/WELD/POST/WAIT检查保持不变。','',
        '历史 S0 的 NATIVE_TCP_OPERATION_EVENT_V1 对应保留的 tcp_dispatch_templates 固定顺序贪心；历史参数、几何种子及预算匹配，直接读取，未重算。',
        f'历史500组：497/500可行（99.4%）、3死锁；耗时均值{mean(historical_times):.3f}s，中位{median(historical_times):.3f}s，最大{max(historical_times):.3f}s；可行Cmax均值{mean(historical_cmax):.3f}s，中位{median(historical_cmax):.3f}s。',
        '历史CPU为AMD EPYC 7763（40并发）；本次本地CPU、并发及库版本见CSV。每个worker首例计入冷JIT，后续复用编译。硬件不同，不把耗时比解释为纯软件加速比。','',
        '|排样|原子数|S0状态|S0 Cmax(s)|S0耗时(s)|S3a状态|S3a Cmax(s)|初始化(s)|搜索(s)|总耗时(s)|有效子代|',
        '|---|---:|---|---:|---:|---|---:|---:|---:|---:|---:|']
    def number(value):return '' if value=='' else f'{float(value):.3f}'
    for r in rows:
        lines.append('|'+ '|'.join((r['layout_id'],str(r['atomic_task_count']),r['s0_status'],
            number(r['s0_cmax_s']),number(r['s0_runtime_s']),r['status'],number(r['native_cmax_s']),
            number(r['initialization_runtime_s']),number(r['search_runtime_s']),number(r['runtime_s']),str(r['iterations'])))+'|')
    lines+=['',f'已结束{len(finished)}/6；S0选定样本3/6可行；S3a-only {len(feasible)}/6（{len(feasible)/6:.1%}）；保留原可行{retained}/3；恢复原死锁{recovered}/3；完整200000子代{complete}/6。']
    if times:lines.append(f'已结束样本总耗时：均值{mean(times):.3f}s，中位{median(times):.3f}s，最大{max(times):.3f}s。目标单例1800s，硬上限3500s；TIME_LIMIT不计为完整实验或调度死锁。')
    for r in finished:
        if r['status']!='FEASIBLE':lines.append(f"- {r['layout_id']}: {r['status']}，子代{r['iterations']}，结束原因{r['termination_reason']}，原生失败原因{r['terminal_failure_reason']}；{r['error']}")
    lines+=['',f'七项验收（依任务书顺序）：{list(checks)}。'+('全部通过。' if passed else '未全部通过；实验尚在运行。' if len(finished)<6 else '未通过，暂停全量教师生成。'),
        '旧训练、验证数据及S0显式对照实现尚未清理；只有六组全部结束且七项全部通过才执行条件清理。',
        '本阶段未运行全量3000教师、GNN训练、独立50组实验或S0重算；未生成独立认证、备份和额外诊断文件。','']
    S3A_PILOT.mkdir(parents=True,exist_ok=True)
    experiment.write_text(S3A_PILOT/'summary.md','\n'.join(lines))
    return passed


def s3a_pilot(workers):
    latest={r['layout_id']:r for r in read_csv(S3A_PILOT/'results.csv')}
    if not (LEGACY_VALIDATION_RESULTS/'hga_k2.csv').exists():
        rows=[latest[name] for name,_ in S3A_CASES if name in latest]
        if (len(rows)==6 and all(s3a_acceptance(rows))
            and all(r['evaluation_policy']==SCOPE.reference_scheduler_policy_id
                and int(r['seed'])==SEED and not r.get('error')
                and base.matching_parameters(r['parameters'],SETTINGS)
                and json.loads(r['scientific_parameters'])==CONFIG.scientific_mapping() for r in rows)
            and (S3A_PILOT/'summary.md').exists()):
            # Cleanup removes old S0 data only after a completed successful pilot.
            # Its six paired metrics and 500-case aggregate remain in these outputs.
            print('S3A_PILOT_REUSED',base.json_text(dict(passed=True,completed=6,
                results=str(S3A_PILOT))),flush=True)
            return 0
        raise ValueError('old S0 data were removed and a complete matching saved pilot is unavailable')
    history=s3a_history();old={r['layout_id']:r for r in history}
    wanted=dict(S3A_CASES)
    items=load_inputs(VALIDATION,500,wanted=wanted)
    if len(items)!=6:raise ValueError('six existing validation layouts are required')
    for item in items:
        record=old[item['name']]
        if (item['atoms']!=wanted[item['name']] or item['geometry_seed']!=int(record['geometry_seed'])
            or int(record['atomic_task_count'])!=item['atoms']):
            raise ValueError('fixed geometry seed or atomic task count differs')
    environment=base.resource_info(min(workers,3))
    chosen=max(1,min(3,base.worker_count(environment)))
    environment['workers']=chosen
    for item in items:
        if item['name'] not in latest:
            row=s3a_row(item,old[item['name']],environment)
            experiment.append_row('results',row,directory=S3A_PILOT,fieldnames=S3A_FIELDS)
            latest[item['name']]=row
    s3a_summary(latest,history)
    pending=[item for name,_ in S3A_CASES for item in items
        if item['name']==name and latest[name]['status']=='PENDING']
    print('S3A_PILOT_START',base.json_text(dict(workers=chosen,pending=len(pending),environment=environment)),flush=True)
    with ProcessPoolExecutor(max_workers=chosen,initializer=base.worker_init) as pool:
        active={pool.submit(s3a_job,item,latest[item['name']]):item for item in pending}
        while active:
            ready,_=wait(active,timeout=30.,return_when=FIRST_COMPLETED)
            if not ready:print('S3A_PILOT_WAIT',len(active),flush=True)
            for future in ready:
                item=active.pop(future)
                try:row=future.result()
                except Exception as error:
                    row=dict(latest[item['name']],status='ERROR',termination_reason='ERROR',error=repr(error))
                experiment.append_row('results',row,directory=S3A_PILOT,fieldnames=S3A_FIELDS)
                latest[item['name']]=row
                s3a_summary(latest,history)
                print('S3A_PILOT_SAVED',item['name'],row['status'],row['iterations'],row['runtime_s'],flush=True)
    passed=s3a_summary(latest,history)
    print('S3A_PILOT_DONE',base.json_text(dict(passed=passed,results=str(S3A_PILOT))),flush=True)
    return 0 if passed else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("audit","teachers","labels","train","summary","all",
        "train-depths","validate","validation-summary","depth-audit","depth-all","s3a-pilot","prepare-hpc",
        "assignment-train","assignment-validate","hybrid-validate","assignment-depth-sensitivity","hga-k2-test",
        "assignment-test"),
        default="audit")
    parser.add_argument("--workers",type=int,default=56)
    parser.add_argument("--train-threads",type=int,default=56)
    parser.add_argument("--hpc-directory",type=Path,help="HPC root containing commands/project; used only by prepare-hpc")
    parser.add_argument("--assignment-batch-size", type=int, default=8, help="layouts per assignment training batch")
    parser.add_argument("--assignment-benchmark-epochs", type=int, default=0, help="time training without saving a model")
    parser.add_argument("--assignment-benchmark-layouts", type=int, help="sample by task count for an assignment benchmark")
    parser.add_argument("--assignment-validation-cases", type=int, default=50,
                        help="complete this many paired layouts, up to all 500, reusing saved layouts")
    parser.add_argument("--assignment-validation-phase", choices=("all","gnn","hga","summary"), default="all",
                        help="run the GNN VNS pair, the full HGA-K2 group, or summarize saved results")
    parser.add_argument("--hybrid-cases", type=int, default=500, help="number of saved GNN starts to run with Hybrid-VNS-4")
    parser.add_argument("--assignment-test-pilot", action="store_true",
                        help="run both GAT depths on the smallest TEST layout and retain the full results")
    args=parser.parse_args()
    base.cpu_limit(args.workers);base.cpu_limit(args.train_threads)
    if args.stage == "assignment-test":
        assignment_test_stage(args.workers, pilot=args.assignment_test_pilot)
        return 0
    if args.stage == "assignment-depth-sensitivity":
        assignment_depth_sensitivity_stage(args.workers, args.train_threads)
        return 0
    if args.stage == "hga-k2-test":
        hga_k2_test_stage(args.workers)
        return 0
    if args.stage == "hybrid-validate":
        if not 1 <= args.hybrid_cases <= 500:
            parser.error("Hybrid validation cases must be in 1..500")
        hybrid_validation_stage(args.hybrid_cases, args.workers)
        return 0
    if args.stage == "assignment-validate":
        if not 1 <= args.assignment_validation_cases <= 500:
            parser.error("assignment validation cases must be in 1..500")
        assignment_validation_stage(args.assignment_validation_cases, args.workers, args.assignment_validation_phase)
        return 0
    if args.stage == "assignment-train":
        if args.assignment_batch_size < 1 or args.assignment_benchmark_epochs < 0:
            parser.error("assignment batch size must be positive and benchmark epochs must be nonnegative")
        if args.assignment_benchmark_layouts is not None and (
                not args.assignment_benchmark_epochs or not 2 <= args.assignment_benchmark_layouts <= 3000):
            parser.error("assignment benchmark layouts must be in 2..3000 and require benchmark epochs")
        assignment_train_stage(args)
        return 0
    if args.stage=="prepare-hpc":
        if args.hpc_directory is None:parser.error("prepare-hpc requires --hpc-directory")
        prepare_hpc_package(args.hpc_directory);return 0
    if args.stage=='s3a-pilot':return s3a_pilot(args.workers)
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
    audit_environment(args.workers)
    items=load_inputs()
    print("S3A_0P5_TRAIN_AUDIT",base.json_text(dict(records=len(items),complete_teachers=len(read_teachers(items)),
        evaluation_policy=SCOPE.reference_scheduler_policy_id,configuration=CONFIG.configuration_id,
        teacher_parameters=asdict(SETTINGS),teachers=str(RESULTS),labels=str(LABELS),model=str(MODEL))),flush=True)
    checkpoint=None
    if args.stage in ("teachers","all") and not teachers_stage(items,args.workers):return 130
    if args.stage in ("labels","all") and not labels_stage(items,args.workers):return 130
    if args.stage in ("train","all"):checkpoint=train_stage(items,args.train_threads)
    write_summary(items,checkpoint=checkpoint)
    print("K2_0P5_STAGE_DONE",args.stage,str(SUMMARY),flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())


"""Bounded scheduler validation; stdout only, no training or historical writes.

Run with the project interpreter, -B, from DRL. Results are emitted as one
REPORT_JSON line so the caller can save only the approved report artifact.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name] = '1'
warnings.filterwarnings('ignore', category=Warning, module='numba')

import numpy as np
from numba import set_num_threads
from mrta_reference.model import (ScientificConfig, TCP_SCIENTIFIC_CONFIG_V1, ParentWeld,
                                  Operation, OperationKind, ScheduleStatus)
from mrta_reference.scope import TCP_SCOPE_V1, TCP_EVENT_POLICY_ID, FORMAL_SCOPE_V2
from mrta_reference.fixed_taskset import generate_taskset
from mrta_reference.scheduler import reference_schedule_from_templates_optimized
from mrta_reference.tcp_scheduler import numeric_parameters, tcp_event_arrays, tcp_dispatch_templates
from mrta_baselines.wag_vns import _legacy_priority_arrays, _numeric_templates, _schedule_from_arrays

CONFIG = TCP_SCIENTIFIC_CONFIG_V1
KINDS = (OperationKind.MOVE, OperationKind.SETUP, OperationKind.WELD, OperationKind.POST, OperationKind.WAIT)


def layouts(split='train'):
    with (ROOT/f'data/weld_layout/{split}.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            yield row['layout_id'], tuple(ParentWeld(p['parent_id'],tuple(p['start']),tuple(p['end'])) for p in row['parents'])


def templates_from_arrays(rows):
    return {r:tuple(Operation(f'R{r}:T{k}', r, KINDS[int(row[8])], float(row[5]), float(row[6]),
                    tuple(row[1:3]), tuple(row[3:5]), k, str(int(row[7])))
                    for k,row in enumerate(group)) for r,group in enumerate(rows)}


def summary(times):
    values = np.array(times)
    return dict(count=len(times), median_ms=float(np.median(values))*1000.,
                p95_ms=float(np.percentile(values,95))*1000.,
                evaluations_per_second=len(times)/float(values.sum()), total_s=float(values.sum()))


def benchmark(count):
    from mrta_search.gnn_vns_br import FixedWorkspace
    from mrta_baselines.hga import _merge_fixed_arrays
    dataset = sorted(layouts(),key=lambda row:(len(row[1]),row[0]))
    chosen = [dataset[round((len(dataset)-1)*q/3)] for q in range(4)]
    candidates=[]
    rng=random.Random(20261129)
    # Four TRAIN sizes, chosen before evaluating any schedule. Every candidate
    # uses complete fixed task coverage. No historical DEADLOCK influences it.
    for group,(name,parents) in enumerate(chosen):
        size=len(parents)
        taskset=generate_taskset(parents,CONFIG)
        workspace=FixedWorkspace(taskset,CONFIG)
        base,bits=workspace._construct_initial('spatial',rng)
        w=workspace.numeric
        for number in range(count//4+int(group<count%4)):
            routes=[r.copy() for r in base]
            vectors=[d.copy() for d in bits]
            if number:
                r=number%4
                if len(routes[r])>2:
                    a,b=rng.sample(range(1,len(routes[r])),2)
                    routes[r][a],routes[r][b]=routes[r][b],routes[r][a]
                    vectors[r][a],vectors[r][b]=vectors[r][b],vectors[r][a]
            routes,vectors=_merge_fixed_arrays(routes,vectors,w.fixed_starts,w.fixed_stops,w.fixed_lookup)
            workspace.validate(routes,vectors)
            # Half of the batch exercises complete schedules in disjoint
            # reachable corridors. The other half preserves actual TRAIN
            # geometry, including illegal initial placement and deadlocks.
            if number % 2 == 0:
                from types import SimpleNamespace
                points=np.empty((size,2,2));synthetic_routes=[[] for _ in range(4)]
                for node in range(size):
                    robot=node%4;synthetic_routes[robot].append(node)
                    x=(.5 if robot%2==0 else 12.)+rng.uniform(0.,4.)
                    y=(9. if robot<2 else .5)+rng.uniform(0.,1.5)
                    if number % 50 == 2:
                        y=6.8 if robot<2 else 5.2
                        if node < 4:
                            x=(.5,12.,4.,15.5)[robot]
                    points[node]=((x,y),(x+.3+rng.uniform(0.,.4),y))
                processing=np.linalg.norm(points[:,1]-points[:,0],axis=1)/CONFIG.weld_speed+CONFIG.t_pre+CONFIG.t_post
                travel=np.empty((size,size,2,2))
                for a in range(2):
                    for b in range(2):
                        travel[:,:,a,b]=np.linalg.norm(points[:,1-a,None]-points[None,:,b],axis=-1)/CONFIG.empty_speed
                candidate_w=SimpleNamespace(points=points,processing=processing,travel=travel)
                routes=[np.array(row,np.int64) for row in synthetic_routes]
                vectors=[np.zeros(len(row),np.int64) for row in routes]
                origin='analytic_dynamic_TCP' if number%50==2 else 'analytic_feasible_corridors'
            else:
                candidate_w=w;origin='TRAIN_fixed_task_candidates'
            templates=[_numeric_templates(routes[r],vectors[r],candidate_w.points,candidate_w.processing,
                       CONFIG.empty_speed,CONFIG.t_pre,CONFIG.t_post) for r in range(4)]
            candidates.append((name,len(parents),routes,vectors,candidate_w,templates,origin))
    old=numeric_parameters(ScientificConfig());new=numeric_parameters(CONFIG)
    _,_,routes,bits,w,templates,_=candidates[0]
    cold={}
    for label,fn in [('A_legacy_numba',lambda:_legacy_priority_arrays(routes,w.travel,w.processing,w.points,old,bits)),
                     ('C_tcp_numba',lambda:tcp_event_arrays(routes,w.travel,w.processing,w.points,new,bits))]:
        start=time.perf_counter();fn();cold[label]=time.perf_counter()-start
        print('COLD_JIT',label,cold[label],flush=True)
    # Warm both branches (feasible and blocked) before collecting samples.
    timings={key:[] for key in ('A_legacy_numba','B_python_tcp_oracle','C_tcp_numba')}
    by_size={key:{} for key in timings}
    statuses={key:{} for key in timings}
    by_origin={key:{} for key in timings}
    mismatches=[]
    for i,(name,size,routes,bits,w,templates,origin) in enumerate(candidates):
        # Independent Python conversion is outside the dispatch timing; Numba
        # A/C include their template construction. No solution cache is timed.
        python_templates=templates_from_arrays(templates)
        calls=[('A_legacy_numba',lambda:_legacy_priority_arrays(routes,w.travel,w.processing,w.points,old,bits)),
               ('B_python_tcp_oracle',lambda:reference_schedule_from_templates_optimized(python_templates,CONFIG)),
               ('C_tcp_numba',lambda:tcp_event_arrays(routes,w.travel,w.processing,w.points,new,bits))]
        # Rotate execution order to distribute thermal/cache/order effects.
        results={}
        for label,fn in calls[i%3:]+calls[:i%3]:
            started=time.perf_counter();result=fn();elapsed=time.perf_counter()-started
            timings[label].append(elapsed);by_size[label].setdefault(size,[]).append(elapsed)
            by_origin[label].setdefault(origin,[]).append(elapsed)
            if label=='B_python_tcp_oracle':status=result.status.value
            else:status='FEASIBLE' if math.isfinite(result[0]) else 'FAILED'
            statuses[label][status]=statuses[label].get(status,0)+1
            results[label]=result
        oracle=results['B_python_tcp_oracle'];native=results['C_tcp_numba']
        native_status=('FEASIBLE' if math.isfinite(native[0]) else 'INFEASIBLE'
                       if not any(len(row) for row in native[2]) else 'DEADLOCK')
        same_timeline=True
        for r in range(4):
            ordered=sorted((op for op in oracle.operations if op.robot_id==r),
                           key=lambda op:(op.start_time,op.end_time,op.sequence_index))
            if len(ordered)!=len(native[2][r]):
                same_timeline=False;break
            for op,raw in zip(ordered,native[2][r]):
                if (KINDS[int(raw[8])] is not op.kind or not np.allclose(raw[:7],
                    (op.duration,*op.start,*op.end,op.start_time,op.end_time),rtol=1.e-10,atol=1.e-8)):
                    same_timeline=False;break
        if (oracle.status.value != native_status or not same_timeline
                or not np.allclose(oracle.robot_completion,native[3],rtol=1.e-10,atol=1.e-8)):
            mismatches.append(dict(index=i,layout=name,oracle=oracle.status.value,native=native[0] if math.isfinite(native[0]) else None))
        if (i+1)%100==0:print('BENCHMARK_PROGRESS',i+1,count,flush=True)
    tables={key:summary(values) for key,values in timings.items()}
    ratio=dict(median=tables['C_tcp_numba']['median_ms']/tables['A_legacy_numba']['median_ms'],
               p95=tables['C_tcp_numba']['p95_ms']/tables['A_legacy_numba']['p95_ms'])
    return dict(candidate_count=count,selection='TRAIN parent-count quartiles; 50% real fixed tasks, 48% analytic feasible corridors, 2% analytic dynamic TCP; seeded routes',
                layouts=[dict(layout_id=n,weld_count=len(p)) for n,p in chosen],
                compilation_including_first_call_s=cold,timings=tables,
                by_weld_count={key:{str(size):summary(values) for size,values in groups.items()} for key,groups in by_size.items()},
                status_counts=statuses,oracle_mismatches=mismatches,ratios=ratio,
                by_candidate_origin={key:{origin:summary(values) for origin,values in groups.items()} for key,groups in by_origin.items()},
                performance_target_passed=ratio['median']<=1.3 and ratio['p95']<=1.5,
                timing_scope='uncached complete numeric evaluation; Python templates prebuilt; input directions identical',
                science_A=ScientificConfig().scientific_mapping(),science_B_C=CONFIG.scientific_mapping())


def history():
    """Reconstruct only the eleven recorded cases, disclose metric agreement."""
    import torch
    from mrta_search import gnn_constructor as gnn
    import run_gnn_weld_layout as old_entry
    from mrta_reference.scheduler import native_schedule, reference_schedule_optimized
    torch.set_num_threads(1)
    csv.field_size_limit(100_000_000)
    path=ROOT/'results/gnn_weld_layout_comparison.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:
        recorded=[row for row in csv.DictReader(stream) if row['status']=='DEADLOCK']
    source=dict(layouts('test'))
    checkpoint=torch.load(ROOT/'models/gnn_weld_layout.pt',map_location='cpu',weights_only=False)
    models={}
    for name in ('GNN_VNEXT','GNN_VNEXT_WORKLOAD'):
        model=gnn.VNextGNN(workload_lookahead=name.endswith('WORKLOAD'))
        model.load_state_dict(checkpoint['models'][name]['state_dict'])
        models[name]=model.eval()
    cases=[]
    for row in recorded:
        name,method=row['layout_id'],row['method'];parents=source[name]
        started=time.perf_counter()
        result=(old_entry.rule_beam(parents) if method=='RULE/BEAM' else
                gnn.construct_vnext_gnn(parents,models[method],ScientificConfig()))
        case=dict(layout_id=name,method=method,recorded_status=row['status'],
                  original_full_routes_saved=False)
        if result.solution is None:
            case.update(reconstruction='FAILED',reason=result.rejection_reason)
        else:
            from mrta_reference.scheduler import build_robot_routes,build_operation_templates
            routes=build_robot_routes(result.solution,ScientificConfig(),dict(enumerate(result.directions)))
            templates={r.robot_id:build_operation_templates(r,ScientificConfig()) for r in routes}
            processing=[sum(op.duration for op in templates[r] if op.kind in (OperationKind.SETUP,OperationKind.WELD,OperationKind.POST)) for r in range(4)]
            movement=[sum(op.duration for op in templates[r] if op.kind is OperationKind.MOVE) for r in range(4)]
            agreement=all(math.isclose(processing[r],float(row[f'processing_r{r}_s']),abs_tol=1.e-6,rel_tol=1.e-9)
                          and math.isclose(movement[r],float(row[f'move_r{r}_s']),abs_tol=1.e-6,rel_tol=1.e-9) for r in range(4))
            directions=dict(enumerate(result.directions))
            legacy=native_schedule(result.solution,ScientificConfig(),scope=FORMAL_SCOPE_V2,orientations=directions)
            # Scheduler-only replay retains historical weld jobs. A separate
            # call records compatibility with the new mandatory Y task domain.
            oracle=reference_schedule_from_templates_optimized(templates,CONFIG)
            raw=[np.array([(op.duration,*op.start,*op.end,op.start_time,op.end_time,k,KINDS.index(op.kind))
                  for k,op in enumerate(templates[r])],float).reshape((-1,9)) for r in range(4)]
            value,operations,completion,code=tcp_dispatch_templates(raw,numeric_parameters(CONFIG))
            new_status=ScheduleStatus.FEASIBLE if code==0 else ScheduleStatus.INFEASIBLE if code==1 else ScheduleStatus.DEADLOCK
            new_domain=native_schedule(result.solution,CONFIG,scope=TCP_SCOPE_V1,orientations=directions)
            if new_status is not oracle.status or not np.allclose(completion,oracle.robot_completion,atol=1.e-7,rtol=1.e-9):
                raise AssertionError('historical replay disagrees with independent oracle')
            case.update(reconstruction='AGGREGATE_METRICS_MATCH' if agreement else 'METRICS_MISMATCH',
                        aggregate_metrics_match=agreement,legacy_native_status=legacy.status.value,
                        new_status=new_status.value,new_cmax_s=value if code==0 else None,oracle_status=oracle.status.value,
                        reason=list(oracle.diagnostics),new_task_domain_status=new_domain.status.value,
                        task_domain_reason=list(new_domain.diagnostics),processing_s=processing,move_s=movement,
                        caveat='Historical B32 dispatch is no longer present; metric equality is necessary but does not prove route identity.')
        case['elapsed_s']=time.perf_counter()-started;cases.append(case)
        print('HISTORY',name,method,case.get('reconstruction'),case.get('new_status'),flush=True)
    return dict(source=str(path.relative_to(ROOT)),recorded_count=len(recorded),cases=cases,
                reconstructed_metrics_match=sum(c.get('aggregate_metrics_match',False) for c in cases),
                reconstructed_new_feasible=sum(c.get('new_status')=='FEASIBLE' for c in cases),
                verified_exact_route_recovery_count=None,
                limitation='Original CSV lacks routes/directions and original B32 was removed before this upgrade. Exact historical recovery cannot be certified from aggregate metrics.')


def experiments(budget):
    import torch
    from mrta_search.gnn_vns_br import BRConfig,run_gnn_vns_br
    from mrta_baselines.wag_vns import AdaptedWAGConfig,run_adapted_wag_vns,priority_schedule
    from mrta_baselines.hga import AdaptedHGAConfig,run_adapted_hga
    from run_gnn_vns_br import load_model
    from mrta_reference.scheduler import native_schedule
    from mrta_reference.certifier import certify_schedule
    torch.set_num_threads(1)
    dataset=sorted(layouts(),key=lambda row:(len(row[1]),row[0]))
    # Small/median TRAIN layouts; no new test selection, fitting or checkpoint.
    selected=[dataset[0],dataset[len(dataset)//2]]
    model,checkpoint=load_model('scale1000')
    warm_parents=tuple(ParentWeld(f'w{r}',p,(p[0]+1.,p[1])) for r,p in
                       enumerate(((1.,10.),(12.,10.),(1.,1.),(12.,1.))))
    warm_taskset=generate_taskset(warm_parents,CONFIG)
    warm_started=time.perf_counter()
    run_gnn_vns_br(warm_taskset,model,seed=0,settings=replace(BRConfig(),time_limit=3600.,max_rounds=1),config=CONFIG)
    for runner,settings in ((run_adapted_wag_vns,replace(AdaptedWAGConfig(),imax=1)),
                           (run_adapted_hga,replace(AdaptedHGAConfig(),max_iterations=1,mu=2,lambda_size=1,vnd_objective='ROUTE_CYCLE'))):
        runner(warm_parents,CONFIG,settings,seed=0,time_limit=math.inf,scope=TCP_SCOPE_V1,
               checkpoints=(),certify=False,candidate_evaluator=priority_schedule,fixed_taskset=warm_taskset)
    warm_s=time.perf_counter()-warm_started
    print('ALGORITHM_WARMUP',warm_s,flush=True)
    results=[]
    for name,parents in selected:
        taskset=generate_taskset(parents,CONFIG)
        for method in ('GNN','WAG+VNS','HGA'):
            started=time.perf_counter()
            if method=='GNN':
                workspace,state,detail=run_gnn_vns_br(taskset,model,seed=20261129,
                    settings=replace(BRConfig(),time_limit=budget,max_rounds=1_000_000),config=CONFIG)
                schedule=workspace.schedule_result(state);solution=workspace.solution(state)
                calls=workspace.evaluations;termination=detail['termination_reason']
                directions=dict(enumerate(tuple(tuple(map(int,d)) for d in state.bits)))
            else:
                settings=(replace(AdaptedWAGConfig(),imax=1_000_000) if method=='WAG+VNS' else
                          replace(AdaptedHGAConfig(),max_iterations=1_000_000,vnd_objective='ROUTE_CYCLE'))
                runner=run_adapted_wag_vns if method=='WAG+VNS' else run_adapted_hga
                result=runner(parents,CONFIG,settings,seed=20261129,time_limit=budget,scope=TCP_SCOPE_V1,
                    checkpoints=(budget,),certify=False,candidate_evaluator=priority_schedule,fixed_taskset=taskset)
                best=result.timely_best
                if best is None:
                    results.append(dict(layout_id=name,method=method,budget_s=budget,
                        elapsed_s=time.perf_counter()-started,status='NO_TIMELY_FEASIBLE_SOLUTION',
                        calls=result.reference_calls,termination=result.termination_reason));continue
                solution,schedule=best.solution,best.schedule
                calls=result.reference_calls;termination=result.termination_reason
                directions=dict(enumerate(best.directions))
            elapsed=time.perf_counter()-started
            verified=native_schedule(solution,CONFIG,scope=TCP_SCOPE_V1,orientations=directions)
            certificate=certify_schedule(solution,schedule,CONFIG,scope=TCP_SCOPE_V1)
            row=dict(layout_id=name,weld_count=len(parents),method=method,budget_s=budget,elapsed_s=elapsed,
                     status=schedule.status.value,cmax_s=schedule.cmax,coordination_calls=calls,
                     termination=termination,policy=schedule.reference_policy_id,
                     common_evaluator_equal=verified.status is schedule.status and verified.cmax==schedule.cmax
                         and verified.robot_completion==schedule.robot_completion,
                     independently_certified=certificate.certified,certificate_errors=list(certificate.errors))
            results.append(row);print('EXPERIMENT',json.dumps(row),flush=True)
    return dict(budget_s=budget,scope_id=TCP_SCOPE_V1.scope_id,configuration_id=CONFIG.configuration_id,
                warmup_excluded_s=warm_s,checkpoint='models/gnn_vns_br_atomic_16d_scale3000.pt (read only; no retraining)',results=results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=('benchmark','history','experiments'),required=True)
    parser.add_argument('--count',type=int,default=3000)
    parser.add_argument('--budget',type=float,default=60.)
    args=parser.parse_args();set_num_threads(1)
    started=time.perf_counter()
    result=(benchmark(args.count) if args.phase=='benchmark' else history() if args.phase=='history' else experiments(args.budget))
    print('REPORT_JSON '+json.dumps(dict(phase=args.phase,elapsed_s=time.perf_counter()-started,
          interpreter=sys.executable,configuration_id=CONFIG.configuration_id,scope_id=TCP_SCOPE_V1.scope_id,
          scheduler_policy=TCP_EVENT_POLICY_ID,result=result),allow_nan=False),flush=True)


if __name__=='__main__':main()

"""20 paired initialization checks, then 100 current-HGA / TCP-GI pairs."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from dataclasses import asdict
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'),str(ROOT/'scripts')]
sys.dont_write_bytecode = True
for _name in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import mrta_baselines.hga as hga
import run_hga_tcp_candidate_cap_2_validation_100 as base

CONFIG,SCOPE,SEED,SETTINGS = base.CONFIG,base.SCOPE,base.SEED,base.SETTINGS
RESULTS = ROOT/'results/tcp_event_v1/hga_tcp_gi_k2_100'
CSV_PATH,SUMMARY_PATH = RESULTS/'results.csv',RESULTS/'summary.md'
METHODS = {'HGA-original':'original','HGA-TCP-GI':'tcp_gi'}
SOURCES = {.5:ROOT/'results/tcp_event_v1/hga_iafgi_spacing_0p5_500_layouts.jsonl'}
FIELDS = ('phase','layout_id','geometry_seed','atomic_task_count','size_stratum',
    'method','init_mode','seed','initialization_rule','parameters','scientific_configuration',
    'evaluation_policy','vnd_tcp_candidate_cap','tcp_gi_candidate_cap','status',
    'initialization_feasible','initial_cmax_s','final_feasible','final_deadlock','terminal_failure_reason',
    'initialization_runtime_s','search_runtime_s','runtime_s','tcp_gi_candidate_evaluations',
    'vnd_native_candidate_evaluations','native_cmax_s','iterations','termination_reason',
    'runtime_environment','worker_peak_rss_mb','error')


def selected_layouts(count):
    return base.select_existing_layouts(sources=SOURCES,per_stratum=count//10)


def key(row):
    return row['phase'],row['layout_id'],row['method'],row['initialization_rule'],int(row['seed'])


def job_row(job):
    item=job['item'];rule='shortest' if job['shortest'] else 'peak'
    return dict(phase=job['phase'],layout_id=item['raw']['layout_id'],
        geometry_seed=item['raw']['geometry_seed'],atomic_task_count=item['atoms'],
        size_stratum=item['stratum'],method=job['method'],init_mode=METHODS[job['method']],
        seed=SEED,initialization_rule=rule,parameters=base.json_text(asdict(SETTINGS)),
        scientific_configuration=CONFIG.configuration_id,evaluation_policy=SCOPE.reference_scheduler_policy_id,
        vnd_tcp_candidate_cap='None',tcp_gi_candidate_cap=2 if job['method']=='HGA-TCP-GI' else 0,
        status='ERROR',initialization_feasible='',initial_cmax_s='',final_feasible='',final_deadlock='',
        native_cmax_s='',terminal_failure_reason='',iterations=0,termination_reason='ERROR',error='')


def complete(row):
    try:
        init=row['phase']=='rule_check'
        if (row['phase'] not in ('rule_check','full') or row['method'] not in METHODS
            or row['init_mode']!=METHODS[row['method']] or int(row['seed'])!=SEED
            or row['initialization_rule'] not in ('peak','shortest')
            or json.loads(row['parameters'])!=asdict(SETTINGS)
            or row['scientific_configuration']!=CONFIG.configuration_id
            or row['evaluation_policy']!=SCOPE.reference_scheduler_policy_id
            or row['vnd_tcp_candidate_cap']!='None' or row['error']
            or int(row['tcp_gi_candidate_cap'])!=(2 if row['method']=='HGA-TCP-GI' else 0)
            or int(row['iterations'])!=(0 if init else 200000)
            or row['termination_reason']!=('INITIALIZATION_ONLY' if init else 'ITERATION_LIMIT')):
            return False
        if row['status'] not in ('FEASIBLE','NO_FEASIBLE_INITIALIZATION','NO_FEASIBLE_AFTER_FULL_BUDGET'):
            return False
        feasible=int(row['final_feasible'])
        if (feasible!=int(row['status']=='FEASIBLE') or int(row['initialization_feasible']) not in (0,1)
            or int(row['final_deadlock'])!=int(not init and not feasible and
                                             row['terminal_failure_reason']=='dispatch_deadlock')):
            return False
        calls=int(row['tcp_gi_candidate_evaluations'])
        if calls<0 or (row['method']=='HGA-original' and calls):
            return False
        times=[float(row[name]) for name in ('runtime_s','initialization_runtime_s','search_runtime_s')]
        if not all(math.isfinite(value) and value>=0 for value in times):
            return False
        if abs(times[0]-times[1]-times[2])>1.e-6*max(1.,times[0]):
            return False
        return not feasible or (math.isfinite(float(row['native_cmax_s'])) and float(row['native_cmax_s'])>0)
    except (KeyError,ValueError,TypeError):
        return False


def read_rows():
    completed,latest={},{}
    for row in csv.DictReader(base.complete_lines(CSV_PATH).splitlines()):
        if json.loads(row['parameters'])!=asdict(SETTINGS):
            raise ValueError('saved experiment has different HGA parameters')
        latest[key(row)]=row
        if complete(row):
            completed.setdefault(key(row),row)
    return completed,latest


def ensure_csv():
    RESULTS.mkdir(parents=True,exist_ok=True)
    base.repair_tail(CSV_PATH)
    if not CSV_PATH.exists() or not CSV_PATH.stat().st_size:
        with CSV_PATH.open('w',encoding='utf-8',newline='') as stream:
            csv.DictWriter(stream,fieldnames=FIELDS).writeheader();stream.flush()


def rule_jobs(items):
    return [dict(item=item,phase='rule_check',method='HGA-original',shortest=shortest)
            for item in items for shortest in (False,True)]


def full_jobs(items,shortest):
    return [dict(item=item,phase='full',method=method,shortest=shortest)
            for item in items for method in METHODS]


def choose_rule(items,completed):
    pairs=[]
    for item in items:
        rows=[completed.get(key(job_row(job))) for job in rule_jobs([item])]
        if any(row is None for row in rows):
            return False,'20组对照未完整，不能判定改善，保留shortest=False。',pairs
        pairs.append(tuple(rows))
    before=sum(int(a['initialization_feasible']) for a,b in pairs)
    after=sum(int(b['initialization_feasible']) for a,b in pairs)
    common=[(float(a['native_cmax_s']),float(b['native_cmax_s'])) for a,b in pairs
            if int(a['initialization_feasible']) and int(b['initialization_feasible'])]
    if after<before:
        return False,'shortest=True降低初始化可行数量，保留shortest=False。',pairs
    if not common:
        return False,'没有共同可行初解，证据不足，保留shortest=False。',pairs
    if any(b>a+1.e-8 for a,b in common):
        return False,'共同可行排样中存在初始Cmax变差，保留shortest=False。',pairs
    return True,'20组中未观察初始化可行性退化，共同可行初始Cmax全部不劣，采用shortest=True。',pairs


def run_job(job,environment):
    row=job_row(job);row['runtime_environment']=base.json_text(environment)
    item=job['item'];initialization_only=job['phase']=='rule_check'
    saved_rule=hga._FIXED_INITIALIZATION_SHORTEST
    hga._FIXED_INITIALIZATION_SHORTEST=job['shortest']
    started=time.perf_counter()
    try:
        with open(os.devnull,'w') as sink,redirect_stdout(sys.stdout if job.get('show_progress') else sink):
            result=hga.run_adapted_hga(item['taskset'].parents,CONFIG,SETTINGS,
                seed=SEED,time_limit=math.inf,scope=SCOPE,checkpoints=(),certify=False,
                candidate_evaluator=hga.priority_schedule,fixed_taskset=item['taskset'],
                init_mode=METHODS[job['method']],initialization_only=initialization_only,
                method_id='HGA_TCP_GI_K2' if job['method']=='HGA-TCP-GI' else hga.METHOD_ID)
        feasible=result.schedule is not None and result.schedule.feasible
        terminal=result.tcp_diagnostics['terminal_failure'] or {}
        initial=result.initial_candidate
        row.update(status='FEASIBLE' if feasible else
            'NO_FEASIBLE_INITIALIZATION' if initialization_only else 'NO_FEASIBLE_AFTER_FULL_BUDGET',
            initialization_feasible=int(result.tcp_diagnostics['initialization_feasible']),
            initial_cmax_s=initial.metrics.cmax if initial is not None else '',
            final_feasible=int(feasible),final_deadlock=int(not initialization_only and
                result.iterations==200000 and not feasible and terminal.get('reason')=='dispatch_deadlock'),
            terminal_failure_reason='' if feasible else terminal.get('reason','no_feasible_candidate'),
            native_cmax_s=result.schedule.cmax if feasible else '',runtime_s=result.actual_runtime,
            initialization_runtime_s=result.initialization_time,search_runtime_s=result.search_time,
            tcp_gi_candidate_evaluations=result.accounting['tcp_gi_candidate_evaluations'],
            vnd_native_candidate_evaluations=result.accounting['vnd_native_candidate_evaluations'],
            iterations=result.iterations,termination_reason=result.termination_reason)
        if result.certifier_calls or row['tcp_gi_candidate_evaluations']>2*SETTINGS.mu*item['atoms']:
            raise RuntimeError('unexpected certification or insertion TCP budget exceeded')
        if not complete(row):
            row.update(status='INCOMPLETE',error='not a completed prescribed experiment')
    except Exception as error:
        row.update(status='ERROR',error=repr(error),runtime_s=time.perf_counter()-started,
                   final_feasible='',final_deadlock='',native_cmax_s='')
    finally:
        hga._FIXED_INITIALIZATION_SHORTEST=saved_rule
    row['worker_peak_rss_mb']=base.peak_working_set_mb()
    return row


def summarize(check_items,items):
    completed,latest=read_rows()
    shortest,decision,pairs=choose_rule(check_items,completed)
    def value(values,fn=mean):
        return '无记录' if not values else f'{fn(values):.6f}'
    def rate(a,n):
        return '无完成样本' if not n else f'{a}/{n} ({100.*a/n:.2f}%)'
    lines=['# HGA-TCP-GI（插入K=2）与当前HGA-original','',
        '两组VND均为vnd_tcp_candidate_cap=None；插入K=2不限制VND。'
        '旧版每个完整子代一次TCP的500条历史仅保留作参考，不作为本次严格配对对照。',
        '', '## 20组初始化插入规则对照','',decision,
        '|规则|完成初始化对照|初始化可行|可行初始Cmax均值/中位(s)|',
        '|---|---:|---:|---:|']
    for flag,label in ((False,'shortest=False'),(True,'shortest=True')):
        rows=[completed[key(job_row(job))] for job in rule_jobs(check_items)
              if job['shortest']==flag and key(job_row(job)) in completed]
        costs=[float(row['native_cmax_s']) for row in rows if int(row['initialization_feasible'])]
        lines.append(f'|{label}|{len(rows)}/20|{rate(len(costs),len(rows))}|{value(costs)} / {value(costs,median)}|')
    shared=[(float(a['native_cmax_s']),float(b['native_cmax_s'])) for a,b in pairs
            if int(a['initialization_feasible']) and int(b['initialization_feasible'])]
    changes=[(b/a-1)*100. for a,b in shared]
    lines += ['',f'共同可行初解{len(shared)}组；True/False初始Cmax相对变化均值/中位：'
              f'{value(changes)} / {value(changes,median)}%。','',
        '## 100组正式配对','',
        '|指标|HGA-original（当前VND）|HGA-TCP-GI（插入K=2）|','|---|---:|---:|']
    groups={}
    for method in METHODS:
        groups[method]=[completed[key(job_row(job))] for job in full_jobs(items,shortest)
            if job['method']==method and key(job_row(job)) in completed]
    for label,fn in (
        ('完整完成',lambda rows:f'{len(rows)}/100'),
        ('初始化可行',lambda rows:rate(sum(int(r['initialization_feasible']) for r in rows),len(rows))),
        ('最终可行',lambda rows:rate(sum(int(r['final_feasible']) for r in rows),len(rows))),
        ('最终派工死锁',lambda rows:rate(sum(int(r['final_deadlock']) for r in rows),len(rows))),
        ('可行Cmax均值/中位(s)',lambda rows:
            value([float(r['native_cmax_s']) for r in rows if int(r['final_feasible'])])+' / '+
            value([float(r['native_cmax_s']) for r in rows if int(r['final_feasible'])],median)),
        ('初始化时间均值/中位(s)',lambda rows:value([float(r['initialization_runtime_s']) for r in rows])+' / '+
            value([float(r['initialization_runtime_s']) for r in rows],median)),
        ('总时间均值/中位(s)',lambda rows:value([float(r['runtime_s']) for r in rows])+' / '+
            value([float(r['runtime_s']) for r in rows],median)),
        ('插入TCP候选调用总数',lambda rows:str(sum(int(r['tcp_gi_candidate_evaluations']) for r in rows)))):
        lines.append(f'|{label}|'+ '|'.join(fn(groups[method]) for method in METHODS)+'|')
    outcomes=Counter();common=[]
    for item in items:
        a,b=[completed.get(key(job_row(job))) for job in full_jobs([item],shortest)]
        if a is None or b is None:continue
        fa,fb=bool(int(a['final_feasible'])),bool(int(b['final_feasible']))
        outcomes['both' if fa and fb else 'original_only' if fa else 'tcp_gi_only' if fb else 'neither']+=1
        if fa and fb:common.append((float(b['native_cmax_s'])/float(a['native_cmax_s'])-1)*100.)
    full_count=sum(len(rows) for rows in groups.values())
    lines += ['',f'完成正式运行{full_count}/200，完成配对{sum(outcomes.values())}/100。'
        '初始化规则检查的40次运行不计入正式实验。',
        f'两者均可行{outcomes["both"]}；仅original可行{outcomes["original_only"]}；'
        f'仅TCP-GI可行{outcomes["tcp_gi_only"]}；均不可行{outcomes["neither"]}。',
        f'共同可行Cmax相对变化（GI/original−1）均值/中位：{value(common)} / {value(common,median)}%。',
        'ERROR及未完成记录不计算法失败；终局死锁只按完整200000次后无可行解且'
        'terminal_failure.reason=dispatch_deadlock判定，不能用候选死锁次数代替。',
        f'当前ERROR/未完成记录数：{sum(k not in completed for k in latest)}。',
        '部分路线TCP只计入tcp_gi_candidate_evaluations，不记作完整个体评价；'
        '最终直接使用HGA返回的native schedule，不在结束后重新调度。',
        '运行时间包含每进程首次JIT，实际环境保存在每条runtime_environment中。','',
        '## 参数','',base.json_text(asdict(SETTINGS)),
        f'seed={SEED}；TCP_SCIENTIFIC_CONFIG_V1 / TCP_SCOPE_V1；'
        'time_limit=inf；checkpoints=()；certify=False；direction_encoding=EXPLICIT；'
        '完整实验initialization_only=False。',
        '', '## 原始100个0.5m排样','',
        '|规模层|layout_id|geometry_seed|原子任务数|','|---:|---|---:|---:|']
    lines += [f'|{item["stratum"]}|{item["raw"]["layout_id"]}|{item["raw"]["geometry_seed"]}|{item["atoms"]}|' for item in items]
    base.write_text(SUMMARY_PATH,'\n'.join(lines)+'\n')
    return shortest,full_count


def run_jobs(jobs,workers,check_items,items):
    completed,_=read_rows()
    for job in jobs:
        saved=completed.get(key(job_row(job)))
        if saved is not None:
            planned=job_row(job)
            if any(int(saved[name])!=planned[name] for name in
                   ('geometry_seed','atomic_task_count','size_stratum')):
                raise ValueError('saved layout differs from the original input')
    pending=deque(job for job in jobs if key(job_row(job)) not in completed)
    if not pending:return True
    environment=base.resource_info(workers)
    peak=max((float(row['worker_peak_rss_mb']) for row in completed.values()
              if row.get('worker_peak_rss_mb')),default=None)
    chosen=base.worker_count(environment,peak)
    print('TCP_GI_START',base.json_text(dict(pending=len(pending),workers=chosen,environment=environment)),flush=True)
    active={};stopping=False;pool_limit=chosen
    pool=ProcessPoolExecutor(max_workers=chosen,initializer=base.worker_init)
    try:
        while pending or active:
            try:
                while pending and len(active)<chosen:
                    job=pending.popleft()
                    active[pool.submit(run_job,job,dict(environment,workers_at_submission=chosen))]=job
                ready,_=wait(active,timeout=30.,return_when=FIRST_COMPLETED)
                if not ready:print('TCP_GI_WAIT',len(active),'active',len(pending),'pending',flush=True)
                for future in ready:
                    job=active[future]
                    try:row=future.result()
                    except Exception as error:
                        row=job_row(job);row['error']=repr(error)
                    if key(row)!=key(job_row(job)):raise RuntimeError('worker returned another experiment')
                    base.append_row('results',row,directory=RESULTS,fieldnames=FIELDS)
                    active.pop(future)
                    if complete(row):completed.setdefault(key(row),row)
                    if row.get('worker_peak_rss_mb'):
                        peak=max(peak or 0.,float(row['worker_peak_rss_mb']))
                        chosen=min(pool_limit,base.worker_count(environment,peak))
                    print('TCP_GI_SAVED',row['phase'],row['layout_id'],row['method'],row['initialization_rule'],
                          row['status'],row.get('runtime_s'),flush=True)
                    summarize(check_items,items)
            except KeyboardInterrupt:
                stopping=True;pending.clear()
                for future in list(active):
                    if future.cancel():active.pop(future)
                print('TCP_GI_STOP: saving in-flight jobs; rerun to resume.',flush=True)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        summarize(check_items,items)
    if stopping:return False
    completed,_=read_rows()
    if any(key(job_row(job)) not in completed for job in jobs):
        raise RuntimeError('ERROR/incomplete prescribed cases remain; inspect CSV and resume')
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('prepare','rule-check','benchmark','run','summary'),default='prepare')
    parser.add_argument('--workers',type=int,default=40)
    args=parser.parse_args()
    check_items,items=selected_layouts(20),selected_layouts(100)
    ensure_csv()
    if args.stage in ('prepare','summary'):
        summarize(check_items,items);return 0
    if not run_jobs(rule_jobs(check_items),args.workers,check_items,items):return 130
    shortest,_=summarize(check_items,items)
    if args.stage=='rule-check':return 0
    jobs=full_jobs(items[:1] if args.stage=='benchmark' else items,shortest)
    if args.stage=='benchmark':
        for job in jobs:job['show_progress']=True
    if not run_jobs(jobs,1 if args.stage=='benchmark' else args.workers,check_items,items):return 130
    completed,_=read_rows()
    measured=[completed[key(job_row(job))] for job in jobs if key(job_row(job)) in completed]
    if measured:
        environment=base.resource_info(args.workers);workers=base.worker_count(environment)
        estimate=200*mean(float(row['runtime_s']) for row in measured)/workers/3600.
        print('TCP_GI_ESTIMATED_FULL_BATCH_HOURS',round(estimate,3),'workers',workers,
              'reference estimate; shared load/JIT may differ',flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())

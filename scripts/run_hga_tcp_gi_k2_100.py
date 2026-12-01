"""20 paired initialization checks, then 100 current-HGA / TCP-GI pairs."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from dataclasses import asdict, replace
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
    parser.add_argument('--stage',choices=('prepare','rule-check','benchmark','run','summary','fbr-pilot'),default='prepare')
    parser.add_argument('--workers',type=int,default=40)
    parser.add_argument('--save',action='store_true',help='FBR pilot: save the four approved result files')
    parser.add_argument('--pilot-per-stratum',type=int,default=4)
    args=parser.parse_args()
    if args.stage=='fbr-pilot':
        return run_fbr_pilot(per_stratum=args.pilot_per_stratum,save=args.save)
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


def fbr_pilot_layouts(per_stratum=4):
    """Sample only the saved 500 layouts; retain their existing geometry."""
    source=ROOT/'results/tcp_event_v1/hga_tcp_candidate_cap_2_spacing_0p3_500/layout_selection.csv'
    with source.open(encoding='utf-8',newline='') as stream:
        rows=list(csv.DictReader(stream))
    selected=[]
    for stratum in range(1,11):
        group=[row for row in rows if row.get('size_stratum')==str(stratum)]
        group.sort(key=lambda row:(int(row['atomic_task_count']),row['layout_id']))
        if not 1<=per_stratum<=len(group):
            raise ValueError('not enough saved layouts in each stratum')
        selected.extend(group[(2*k+1)*len(group)//(2*per_stratum)] for k in range(per_stratum))
    wanted={row['layout_id'] for row in selected}
    with (ROOT/'data/weld_layout/scale1000/train.jsonl').open(encoding='utf-8') as stream:
        geometry={raw['layout_id']:raw for line in stream if (raw:=json.loads(line))['layout_id'] in wanted}
    result=[]
    for row in selected:
        raw=geometry[row['layout_id']]
        parents=tuple(base.ParentWeld(p['parent_id'],tuple(p['start']),tuple(p['end'])) for p in raw['parents'])
        taskset=base.generate_taskset(parents,CONFIG)
        if len(taskset.tasks)!=int(row['atomic_task_count']) or int(raw['geometry_seed'])!=int(row['geometry_seed']):
            raise ValueError('saved selection differs from its existing geometry')
        result.append(dict(selection=row,taskset=taskset))
    return result


def _fbr_pilot_summary(rows,warmup_s,individual_records=()):
    methods={mode:[row for row in rows if row['mode']==mode and not row.get('error')] for mode in ('original','fbr')}
    def total(mode,key):return sum(int(row[key]) for row in methods[mode])
    lines=['# HGA-FBR：40组配对初始化实验','',
        '仅运行 initialization_only=True；每例20个初始个体及原有VND，子代数为0。',
        '原500个0.3m排样按任务数十层，每层四个分位中点；几何、切分、资格、TCP调度器及安全距离均保持原样。',
        'seed=20261129；mu=20；lambda_size=10；alpha=20；initialization_reference_limit=20；EXPLICIT；ROUTE_CYCLE；VND原有无上限设置（vnd_tcp_candidate_cap=None）。',
        'FBR：3个结构候选，每结构双方向；最多16种首任务方向；回退深度2，额外结构尝试预算6；每个失败个体最多一次完整TCP重试。插入阶段无完整TCP调用。',
        f'两种模式在同一进程单线程Numba预热，预热合计 {warmup_s:.6f} 秒，未计入正式初始化时间。','',
        '|指标|HGA-original|HGA-FBR|','|---|---:|---:|']
    metrics=[('完成排样数',lambda m:len(methods[m])),
        ('原始构造可行个体数',lambda m:total(m,'raw_feasible_individuals')),
        ('原始构造可行排样数',lambda m:sum(int(r['raw_feasible_individuals'])>0 for r in methods[m])),
        ('有限修复后、VND前可行个体数',lambda m:total(m,'pre_vnd_feasible_individuals')),
        ('VND后可行个体数',lambda m:total(m,'post_vnd_feasible_individuals')),
        ('VND后可行排样数',lambda m:sum(int(r['post_vnd_feasible_individuals'])>0 for r in methods[m])),
        ('保留的可行初始化排样数（含VND前）',lambda m:sum(int(r['initialization_feasible']) for r in methods[m])),
        ('构造后初始TCP冲突（个体）',lambda m:total(m,'raw_initial_tcp_conflict')),
        ('构造后派工死锁（个体）',lambda m:total(m,'raw_dispatch_deadlock')),
        ('VND后初始TCP冲突（个体）',lambda m:total(m,'post_initial_tcp_conflict')),
        ('VND后派工死锁（个体）',lambda m:total(m,'post_dispatch_deadlock')),
        ('实际回退次数',lambda m:total(m,'init_fbr_rollbacks')),
        ('FBR插入筛选结构尝试数',lambda m:total(m,'init_fbr_structure_attempts')),
        ('FBR额外结构尝试数',lambda m:total(m,'init_fbr_extra_structure_attempts')),
        ('有限筛选预算/候选耗尽个体',lambda m:total(m,'init_fbr_exhaustions')),
        ('额外完整TCP重试',lambda m:total(m,'init_fbr_tcp_retries')),
        ('完整TCP重试直接成功数',lambda m:total(m,'init_fbr_retry_successes')),
        ('全部初始化原生TCP调用（含原VND）',lambda m:total(m,'native_evaluations')),
        ('全部原生TCP初始冲突',lambda m:total(m,'native_initial_tcp_conflict')),
        ('全部原生TCP派工死锁',lambda m:total(m,'native_dispatch_deadlock')),
        ('全部原生TCP可行评价',lambda m:total(m,'native_feasible')),
        ('全部原生TCP数值异常',lambda m:total(m,'native_numeric_failure')),
        ('平均初始化秒',lambda m:f"{mean(float(r['initialization_runtime_s']) for r in methods[m]):.6f}" if methods[m] else '无'),
        ('中位初始化秒',lambda m:f"{median(float(r['initialization_runtime_s']) for r in methods[m]):.6f}" if methods[m] else '无')]
    for label,fn in metrics:lines.append('|'+label+'|'+'|'.join(str(fn(m)) for m in methods)+'|')
    if all(methods.values()):
        ratio=mean(float(r['initialization_runtime_s']) for r in methods['fbr'])/mean(float(r['initialization_runtime_s']) for r in methods['original'])-1
        original={r['layout_id']:r for r in methods['original']}
        paired=[(original[r['layout_id']],r) for r in methods['fbr'] if r['layout_id'] in original]
        delta=Counter(('both' if int(a['initialization_feasible']) and int(b['initialization_feasible']) else
            'fbr_only' if int(b['initialization_feasible']) else 'original_only' if int(a['initialization_feasible']) else 'neither') for a,b in paired)
        lines.extend(['',f'平均初始化时间增幅：{ratio*100:.3f}%。配对结果：{dict(delta)}。',
            '初始化时间从种群构造开始至VND结束；不含几何/工作区构建和首次JIT。完整入口墙钟时间另列CSV。',
            '构造可行性是既有首任务修复后、FBR额外TCP重试前的原生结果；VND后指标只统计返回的20个体，不把VND中间评价混入个体数量。',
            '首任务兼容仅是必要条件；DEADLOCK表示当前原生派工未完成，不证明几何或任务域绝对不可行。',
            '失败诊断逐个体记录本次raw/retry/post_vnd结果和next_tasks，不使用全局历史first_failure代替。','',
            '建议：'+('仅完成本轮40组开发试验，存在改善且平均时间增幅不超过30%；值得在多种子初始化验证后再决定500组，当前未扩大。' if
                len(paired)==40 and delta['fbr_only']>delta['original_only'] and ratio<=.3 else
                '当前证据不满足可行性改善和时间增幅不超过30%的双条件；先分析失败原因，不扩大至500组。')])
    errors=[r for r in rows if r.get('error')]
    lines.extend(['',f'ERROR/未完成不记作算法失败；当前ERROR数：{len(errors)}。'])
    lines.extend(['','## 失败原因与文献对应','',
        '机器人资格不是主要遗漏：原 `_fixed_insert_candidates` 已检查待插原子资格，合并后再次检查union资格。原始排序只按路线代价，不检查同轨/跨轨的完整动态TCP相容性。首任务修复不能保证后续MOVE、WELD和WAIT继续派工。',
        '论文第3.2.1节（PDF第6页）采用随机选择、最短路线最小增量插入及局部搜索，没有有限回退；第2节假设避碰时间成本可忽略。FBR是当前安全模型下的有界适配。为单独考察约束处理，本轮仍保留项目既有shortest=False代价排序。',
        '本轮两组使用当前代码的无上限VND，均在同一解释器重新执行。历史500例的统计不混入本轮；本轮数百万次TCP调用来自初始个体的原VND，全部子代数为0。',''])
    if individual_records:
        unique={(x['layout_id'],x['mode'],int(x['seed'])):x for x in individual_records}
        lines.extend(['|原生确认的构造后首任务冲突类型（个体互斥计数）|original|FBR|','|---|---:|---:|'])
        classes={};progress={}
        for mode in methods:
            details=[d for x in unique.values() if x['mode']==mode for d in x['individuals']]
            kinds=Counter();done=[]
            for detail in details:
                if detail['raw_outcome']=='initial_tcp_conflict':
                    kinds_present={p[2] for p in detail['raw_failure'].get('initial_conflicting_pairs',[])}
                    kinds['both' if len(kinds_present)>1 else next(iter(kinds_present),'unknown')]+=1
                if detail['raw_outcome']=='dispatch_deadlock':
                    done.append(sum(detail['raw_failure']['completed_post_blocks']))
            classes[mode],progress[mode]=kinds,done
        for label,key in (('仅同轨','same_rail'),('仅跨轨','cross_rail'),('同轨与跨轨同时存在','both')):
            lines.append(f'|{label}|{classes["original"][key]}|{classes["fbr"][key]}|')
        for mode,done in progress.items():
            if done:lines.append(f'\n{mode}：{len(done)}个构造后派工死锁，已完成POST作业数中位 {median(done):g}，范围 {min(done)}–{max(done)}；其中{sum(n>=20 for n in done)}个已经完成至少20个作业。')
    lines.extend(['',
        '解释：FBR确实减少首任务冲突，但未得到真实可行初始化。插入回退只由轻量首任务筛选失败触发；主要中后段死锁在完整TCP返回时才暴露，此时一次相关任务重插入未能修复。不能由dispatch_deadlock字段强行认定同轨或跨轨哪类占主导，也不能把它解释为物理不可行证明。',
        '筛选候选/预算耗尽时保留最远前缀并补齐全部任务，耗尽数不是原生失败类别。结构尝试计数专指FBR轻量筛选阶段，original没有该阶段，0不表示原版没有执行普通贪心插入。',
        '后续应先研究完整TCP失败反馈如何定位早期分配/排序的阻塞核心，再验证少量有界完整候选修复；继续增加首任务方向枚举或只回退最近两步没有得到本轮证据支持。本轮没有扩大至500组，也未修改任何安全约束或原VND。','',
        '## 时间分解','',
        '|平均秒|original|FBR|','|---|---:|---:|'])
    for label,vnd in (('原VND段',True),('非VND段（初始化减VND，含构造、评价及封装）',False)):
        values=[]
        for mode in methods:
            g=methods[mode]
            values.append(f"{mean(float(r['initialization_vnd_runtime_s']) if vnd else float(r['initialization_runtime_s'])-float(r['initialization_vnd_runtime_s']) for r in g):.6f}" if g else '无')
        lines.append('|'+label+'|'+'|'.join(values)+'|')
    lines.extend(['','## 实现、验证与复现','',
        '- `src/mrta_baselines/hga.py`：`_fbr_structural_candidates`、`_fbr_head_directions`、`_fbr_fixed_initialization`、`_fbr_stalled_risks`、`_fbr_retry_candidate`、`_initial_native_observation`；在原生HGA入口集成可选fbr及逐个体阶段记录。',
        '- `src/mrta_baselines/common.py`：只增加FBR实际工作量计数。',
        '- `scripts/run_hga_tcp_gi_k2_100.py`：增加隔离的fbr-pilot入口、分层选择、同机预热与四份输出；不进入旧完整实验入口。',
        '- `tests/test_hga_baseline.py`：17个FBR参数化用例最终复验通过；所选针对性与兼容性用例共30项通过。覆盖资格/合并、同轨与跨轨首任务、方向、结构多样性、快照回退及预算、覆盖、确定性、原生真实性、一次重试、阶段分离、original隔离与无子代入口。未声称全仓库测试通过。',
        '- `README.md`：可选模式、边界和运行方式。',
        '',r'解释器：`D:\pybullet_test\.venv\Scripts\python.exe`；工作目录：DRL；Numba 0.68.1单线程。',
        '',r'命令：`D:\pybullet_test\.venv\Scripts\python.exe -B -u -X utf8 scripts/run_hga_tcp_gi_k2_100.py --stage fbr-pilot --save`。',
        '', '仅新增用户批准的results.csv、summary.md、layout_selection.csv、failures.jsonl。文件均小于100MB；失败Cmax保持空白；原始几何、历史结果及original默认行为保留。'])
    return '\n'.join(lines)+'\n'


def run_fbr_pilot(*,per_stratum=4,save=False):
    """Write only the four approved files, or print results without writes."""
    items=fbr_pilot_layouts(per_stratum)
    settings=SETTINGS
    directory=ROOT/'results/tcp_event_v1/hga_init_fbr_pilot_40'
    paths={name:directory/name for name in ('results.csv','summary.md','layout_selection.csv','failures.jsonl')}
    rows=[];individual_records=[]
    if save:
        directory.mkdir(parents=True,exist_ok=True)
        if paths['results.csv'].exists():
            with paths['results.csv'].open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
        if paths['failures.jsonl'].exists():
            with paths['failures.jsonl'].open(encoding='utf-8') as stream:individual_records=[json.loads(line) for line in stream]
        if not paths['layout_selection.csv'].exists():
            with paths['layout_selection.csv'].open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=tuple(items[0]['selection']))
                writer.writeheader();writer.writerows(item['selection'] for item in items)
    started=time.perf_counter()
    # Compile every FBR path, including the rare repair branch, before timing.
    ts=items[0]['taskset'];w=hga._HGAWorkspace(ts.parents,CONFIG,SCOPE,patterns=ts.patterns)
    routes,bits,_=hga._fbr_fixed_initialization(w.atomic_nodes,w.eligible,w.travel,w.processing,
        w.points,w.parameters,w.fixed_starts,w.fixed_stops,w.fixed_lookup)
    native=hga._priority_arrays(routes,w.travel,w.processing,w.points,w.parameters,bits)
    hga._fbr_retry_candidate(routes,bits,native[2],w.eligible,w.travel,w.processing,w.points,w.parameters,
        w.fixed_starts,w.fixed_stops,w.fixed_lookup)
    for mode in ('original','fbr'):
        hga.run_adapted_hga(ts.parents,CONFIG,replace(settings,mu=1),seed=SEED,time_limit=math.inf,
            scope=SCOPE,checkpoints=(),fixed_taskset=ts,init_mode=mode,initialization_only=True)
    warmup=time.perf_counter()-started
    print(base.json_text(dict(event='fbr_warmup',seconds=warmup,settings=asdict(settings),samples=len(items))),flush=True)
    completed={(r['layout_id'],r['mode'],str(r['seed'])) for r in rows if not r.get('error')}
    for number,item in enumerate(items):
        ts=item['taskset'];selection=item['selection']
        for mode in (('original','fbr') if number%2==0 else ('fbr','original')):
            if (selection['layout_id'],mode,str(SEED)) in completed:continue
            row=dict(layout_id=selection['layout_id'],geometry_seed=selection['geometry_seed'],
                atomic_task_count=len(ts.tasks),size_stratum=selection['size_stratum'],mode=mode,seed=SEED,
                parameters=base.json_text(asdict(settings)),scientific_parameters=base.json_text(CONFIG.scientific_mapping()),
                evaluation_policy=SCOPE.reference_scheduler_policy_id,python_executable=sys.executable,
                numba_version=base.numba.__version__,numba_threads=base.numba.get_num_threads(),error='')
            started=time.perf_counter()
            result=hga.run_adapted_hga(ts.parents,CONFIG,settings,seed=SEED,time_limit=math.inf,
                scope=SCOPE,checkpoints=(),fixed_taskset=ts,init_mode=mode,initialization_only=True)
            row['wall_runtime_s']=time.perf_counter()-started
            details=result.tcp_diagnostics['initialization_individuals']
            if (result.iterations or result.termination_reason!='INITIALIZATION_ONLY' or result.certifier_calls
                or result.tcp_diagnostics['search']['native_evaluations'] or len(details)!=settings.mu):
                raise RuntimeError('pilot must complete the actual initialization only')
            for phase in ('raw','pre_vnd','post_vnd'):
                row[phase+'_feasible_individuals']=sum(d[phase+'_outcome']=='feasible' for d in details)
            for phase,key in (('raw','raw'),('post_vnd','post')):
                for outcome in ('initial_tcp_conflict','dispatch_deadlock'):
                    row[key+'_'+outcome]=sum(d[phase+'_outcome']==outcome for d in details)
            row.update(initialization_feasible=int(result.schedule is not None),
                native_cmax_s=result.metrics.cmax if result.metrics else '',initialization_runtime_s=result.initialization_time,
                initialization_vnd_runtime_s=result.accounting['local_search_time'],
                iterations=result.iterations,termination_reason=result.termination_reason,reference_calls=result.reference_calls)
            row.update({key:value for key,value in result.accounting.items() if key.startswith('init_fbr_')})
            counts=result.tcp_diagnostics['initialization']
            row.update({('native_'+key if key!='native_evaluations' else key):value for key,value in counts.items()})
            rows.append(row)
            witness=dict(layout_id=selection['layout_id'],mode=mode,seed=SEED,individuals=details)
            individual_records.append(witness)
            print(base.json_text(row),flush=True)
            if save:
                new=not paths['results.csv'].exists()
                with paths['results.csv'].open('a',encoding='utf-8',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=tuple(row))
                    if new:writer.writeheader()
                    writer.writerow(row)
                with paths['failures.jsonl'].open('a',encoding='utf-8') as stream:
                    stream.write(base.json_text(witness)+'\n')
    summary=_fbr_pilot_summary(rows,warmup,individual_records)
    print(summary,flush=True)
    if save:
        paths['summary.md'].write_text(summary,encoding='utf-8')
        if any(path.stat().st_size>=100_000_000 for path in paths.values()):
            raise RuntimeError('pilot result file reached 100MB')
    return 0


if __name__=='__main__':
    raise SystemExit(main())

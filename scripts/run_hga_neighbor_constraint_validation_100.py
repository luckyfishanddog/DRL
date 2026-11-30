"""Existing 0.3/0.5 m layouts: 100 each, two full TCP-constrained HGA runs each."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from itertools import combinations
import math
from pathlib import Path
from statistics import mean, median
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_hga_iafgi_spacing_500 as base
from mrta_baselines.hga import run_adapted_hga
from mrta_baselines.wag_vns import priority_schedule
from mrta_reference.fixed_taskset import generate_taskset
from mrta_reference.model import ParentWeld
from run_fixed_taskset_experiment import append_row,json_text,write_text,available_memory_mb,peak_working_set_mb
import json

CONFIG,SCOPE,SETTINGS,SEED=base.CONFIG,base.SCOPE,base.SETTINGS,base.SEED
METHODS=base.METHODS
RESULTS=ROOT/'results/tcp_event_v1/hga_neighbor_constraint_validation_100'
CSV_PATH=RESULTS/'results.csv'
SUMMARY_PATH=RESULTS/'summary.md'
SOURCES={.3:ROOT/'data/weld_layout/scale1000/train.jsonl',
         .5:ROOT/'results/tcp_event_v1/hga_iafgi_spacing_0p5_500_layouts.jsonl'}
FIELDS=base.FIELDS+('size_stratum','search_runtime_s','initialization_vnd_runtime_s','search_vnd_runtime_s')


def check_spacing(raw,spacing):
    if raw['platform_size_xy_m']!=[20.,12.] or raw['spacing_m']!=spacing:
        raise ValueError(f'{raw["layout_id"]}: wrong platform/spacing')
    bounds=[part['bounds_xyxy_m'] for part in raw['parts']]
    for x,y,right,top in bounds:
        if not (math.isfinite(x+y+right+top) and -1e-8<=x<right<=20.+1e-8 and -1e-8<=y<top<=12.+1e-8):
            raise ValueError('invalid/outside-platform part rectangle')
    clearance=min((math.hypot(max(ax-br,bx-ar,0.),max(ay-bt,by-at,0.))
        for (ax,ay,ar,at),(bx,by,br,bt) in combinations(bounds,2)),default=math.inf)
    if clearance<spacing-1e-8 or abs(clearance-raw['minimum_clearance_m'])>1e-8:
        raise ValueError('actual rectangle clearance differs from the saved spacing')


def select_layouts(*,excluded=(),preferred=None):
    """Keep midpoint strata; optional replacements stay in the same stratum."""
    selected=[]
    excluded=set(excluded)
    for spacing,path in SOURCES.items():
        rows=[json.loads(line) for line in path.open(encoding='utf-8')]
        if len(rows)!=(3000 if spacing==.3 else 500) or len({row['layout_id'] for row in rows})!=len(rows):
            raise ValueError('existing source count/unique layout IDs differ from 3000/500')
        ranked=[]
        for raw in rows:
            parents=tuple(ParentWeld(p['parent_id'],tuple(p['start']),tuple(p['end'])) for p in raw['parents'])
            taskset=generate_taskset(parents,CONFIG)
            ranked.append((len(taskset.tasks),raw['layout_id'],raw,taskset))
        ranked.sort(key=lambda item:item[:2])
        for stratum in range(10):
            group=ranked[stratum*len(ranked)//10:(stratum+1)*len(ranked)//10]
            used=set()
            for k in range(10):
                start=(2*k+1)*len(group)//20
                available=[entry for entry in group[start:]+group[:start]
                    if entry[1] not in used and (spacing,entry[1]) not in excluded]
                if not available:raise ValueError('not enough unused layouts in this size stratum')
                chosen=available[0]
                if preferred is not None:
                    chosen=next((entry for entry in available if preferred(dict(spacing=spacing,
                        raw=entry[2],taskset=entry[3],stratum=stratum+1,atoms=entry[0]))),chosen)
                atoms,name,raw,ts=chosen
                used.add(name)
                check_spacing(raw,spacing)
                selected.append(dict(spacing=spacing,raw=raw,taskset=ts,stratum=stratum+1,atoms=atoms))
    if len(selected)!=200 or len({(x['spacing'],x['raw']['layout_id']) for x in selected})!=200:
        raise ValueError('need 200 distinct spacing/layout combinations')
    return selected


def identity(row):
    return float(row['spacing_m']),row['layout_id'],row['method'],int(row['seed'])


def read_results(selected):
    expected={(x['spacing'],x['raw']['layout_id']):x for x in selected}
    completed,latest={},{}
    for row in csv.DictReader(base.complete_lines(CSV_PATH).splitlines()):
        key=identity(row);item=expected.get(key[:2])
        if item is None or row['method'] not in METHODS or key[3]!=SEED:
            raise ValueError('unexpected spacing/layout/method/seed in the new result CSV')
        if int(row['geometry_seed'])!=item['raw']['geometry_seed'] or int(row.get('atomic_task_count') or item['atoms'])!=item['atoms']:
            raise ValueError('saved result geometry/taskset differs from the selected layout')
        latest[key]=row
        if base.complete_row(row,spacing=key[0]):
            if key in completed:raise ValueError(f'duplicate complete result: {key}')
            completed[key]=row
    return completed,latest


def ensure_csv():
    RESULTS.mkdir(parents=True,exist_ok=True)
    base.repair_tail(CSV_PATH)
    if not CSV_PATH.exists() or not CSV_PATH.stat().st_size:
        with CSV_PATH.open('w',encoding='utf-8',newline='') as stream:
            csv.DictWriter(stream,fieldnames=FIELDS).writeheader();stream.flush()


def run_job(item,method):
    from numba import set_num_threads
    set_num_threads(1)
    raw,ts=item['raw'],item['taskset']
    row=base.base_row(raw,method)
    row.update(spacing_m=item['spacing'],atomic_task_count=len(ts.tasks),size_stratum=item['stratum'])
    started=time.perf_counter()
    print('HGA_CONSTRAINT_START',item['spacing'],raw['layout_id'],method,flush=True)
    try:
        result=run_adapted_hga(ts.parents,CONFIG,SETTINGS,seed=SEED,time_limit=math.inf,scope=SCOPE,
            checkpoints=(),certify=False,candidate_evaluator=priority_schedule,fixed_taskset=ts,
            init_mode=METHODS[method],initialization_only=False)
        diag=result.tcp_diagnostics;terminal=diag['terminal_failure'] or {}
        feasible=result.schedule is not None and result.schedule.feasible
        full=result.iterations==200000 and result.termination_reason=='ITERATION_LIMIT'
        row.update(status=('FEASIBLE' if feasible else 'NO_FEASIBLE_AFTER_FULL_BUDGET') if full else 'INCOMPLETE',
            iterations=result.iterations,termination_reason=result.termination_reason,
            initial_feasible=int(diag['initialization_feasible']),
            final_deadlock=int(full and not feasible and terminal.get('reason')=='dispatch_deadlock'),
            terminal_failure_reason='' if feasible else terminal.get('reason','no_feasible_candidate'),
            native_cmax_s=result.schedule.cmax if feasible else '',coordination_calls=result.reference_calls,
            runtime_s=result.actual_runtime,initialization_runtime_s=result.initialization_time,
            search_runtime_s=result.search_time,
            initialization_vnd_runtime_s=diag['initialization_vnd_runtime_s'],
            search_vnd_runtime_s=diag['search_vnd_runtime_s'])
        for phase in base.PHASES:
            for key in ('native_evaluations',*base.OUTCOMES):
                row[phase+'_'+('feasible_evaluations' if key=='feasible' else key)]=diag[phase][key]
        if result.certifier_calls:raise RuntimeError('unexpected independent certification')
        if full and not base.complete_row(row,spacing=item['spacing']):raise RuntimeError('inconsistent full-budget statistics')
        if not full:row['error']='incomplete budget; not counted as an experimental failure'
    except Exception as error:
        row.update(status='ERROR',final_deadlock=0,error=repr(error),runtime_s=time.perf_counter()-started)
    row['worker_peak_rss_mb']=peak_working_set_mb()
    return row


def history_rows():
    history={}
    directory=ROOT/'results/tcp_event_v1/scale1000_baselines'
    paths=([directory/'hga.csv'] if (directory/'hga.csv').exists() else [])+sorted(directory.glob('hga_[0-9][0-9][0-9].csv'))
    for path in paths:
        for row in csv.DictReader(base.complete_lines(path).splitlines()):
            if int(row.get('iterations') or 0)!=200000 or row.get('termination_reason')!='ITERATION_LIMIT' or int(row['seed'])!=SEED:
                continue
            detail=json.loads(row.get('diagnostic') or '{}')
            if detail.get('scientific_parameters')!=CONFIG.scientific_mapping() or detail.get('evaluation_policy')!=SCOPE.reference_scheduler_policy_id:
                continue
            if not base.matching_parameters(row.get('parameters') or '{}',SETTINGS):continue
            if row['status'] not in ('FEASIBLE','NO_FEASIBLE_AFTER_FULL_BUDGET','TIME_LIMIT_NO_FEASIBLE'):continue
            history[.3,row['layout_id'],'HGA-original',SEED]=row
    path=ROOT/'results/tcp_event_v1/hga_iafgi_spacing_0p5_500.csv'
    for row in csv.DictReader(base.complete_lines(path).splitlines()):
        if base.complete_row(row):history[identity(row)]=row
    return history


def summarize(selected):
    completed,latest=read_results(selected);old=history_rows()
    def fmt(value):return '未完成/无记录' if value is None else f'{value:.3f}' if isinstance(value,float) else str(value)
    def pct(a,n):return '未完成/无记录' if not n else f'{100.*a/n:.3f}%'
    lines=['# HGA资格与TCP邻域约束：200排样、400次完整验证','',
        '从既有0.3 m TRAIN与0.5 m数据各确定100个，不重新排样；以当前TCP配置重建任务集后，按原子数分10层，每层取10个中点样本。',
        'HGA-original与HGA-IAFGI在每个排样上以seed=20261129各运行一次，200000次有效子代、mu=20、lambda=10、alpha=20、EXPLICIT、ROUTE_CYCLE、完整无额外上限M1–M6。',
        '使用TCP_SCIENTIFIC_CONFIG_V1 / TCP_SCOPE_V1；无限时、无checkpoints、无认证，返回的原生数组直接复用。',
        '资格先作硬过滤，路线代价预筛后才作TCP检查；可行状态拒绝死锁候选。死锁状态允许路线峰值不增加且POST完成数/完成比例/已执行结束时间严格改善的候选。',
        '0.3 m与0.5 m来自独立排样，不能把两组比较解释为严格的净距因果实验。',
        '', '|间距/方法|完成/100|初始化可行数/率|最终可行数/率|最终派工死锁|其他终局失败|ERROR/未完成|可行Cmax均值/中位数(s)|运行均值/中位数(s)|',
        '|---|---:|---:|---:|---:|---|---:|---|---|']
    aggregates={}
    for spacing in SOURCES:
        for method in METHODS:
            rows=[row for key,row in completed.items() if key[0]==spacing and key[2]==method]
            n=len(rows);initial=sum(int(row['initial_feasible']) for row in rows);feasible=sum(row['status']=='FEASIBLE' for row in rows)
            dead=sum(int(row['final_deadlock']) for row in rows)
            costs=[float(row['native_cmax_s']) for row in rows if row['status']=='FEASIBLE'];times=[float(row['runtime_s']) for row in rows]
            errors=sum(row['status']=='ERROR' for key,row in latest.items() if key[0]==spacing and key[2]==method and key not in completed)
            other=dict(Counter(row['terminal_failure_reason'] for row in rows if row['status']!='FEASIBLE' and not int(row['final_deadlock'])))
            phases={phase:{key:sum(int(row[phase+'_'+('feasible_evaluations' if key=='feasible' else key)]) for row in rows)
                for key in ('native_evaluations',*base.OUTCOMES)} for phase in base.PHASES}
            aggregate=dict(completed=n,initial_feasible=initial,feasible=feasible,final_deadlock=dead,phases=phases)
            aggregates[spacing,method]=aggregate
            costs_text=fmt(mean(costs) if costs else None)+' / '+fmt(median(costs) if costs else None)
            times_text=fmt(mean(times) if times else None)+' / '+fmt(median(times) if times else None)
            lines.append(f'|{spacing}/{method}|{n}/100|{initial} / {pct(initial,n)}|{feasible} / {pct(feasible,n)}|{dead}|{other}|{errors}/{100-n}|{costs_text}|{times_text}|')
    lines += ['', 'ERROR与未完成运行不计为样本失败。最终派工死锁仅计完整预算后无可行解且已有terminal_failure.reason=dispatch_deadlock的样本。',
        '', '## 阶段候选与实际耗时','', '|间距/方法/阶段|原生评价|初始TCP冲突|派工死锁|可行评价|数值异常|候选派工死锁率|阶段VND累计秒|阶段总均值/中位秒|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for (spacing,method),group in aggregates.items():
        for phase,counts in group['phases'].items():
            seconds=sum(float(row[phase+'_vnd_runtime_s']) for key,row in completed.items() if key[0]==spacing and key[2]==method)
            phase_times=[float(row[phase+'_runtime_s']) for key,row in completed.items() if key[0]==spacing and key[2]==method]
            timing=fmt(mean(phase_times) if phase_times else None)+' / '+fmt(median(phase_times) if phase_times else None)
            lines.append(f'|{spacing}/{method}/{phase}|'+ '|'.join(str(counts[key]) for key in ('native_evaluations',*base.OUTCOMES))+f'|{pct(counts["dispatch_deadlock"],counts["native_evaluations"])}|{seconds:.3f}|{timing}|')
    lines += ['', '候选计数只计实际原生调用；包含通过预筛的邻域候选，完整个体缓存命中不追加调度。VND耗时按初始化/进化阶段分别计时，包含其中TCP评价；运行耗时包含进程内首次JIT。候选死锁不等于终局排样失败。',
        '', '## 同一排样的初始化方法配对','', '|间距|完成配对|均可行|仅original可行|仅IAFGI可行|均失败|', '|---|---:|---:|---:|---:|---:|']
    for spacing in SOURCES:
        counts=Counter()
        for item in selected:
            if item['spacing']!=spacing:continue
            keys=[(spacing,item['raw']['layout_id'],method,SEED) for method in METHODS]
            if not all(key in completed for key in keys):continue
            a,b=(completed[key]['status']=='FEASIBLE' for key in keys)
            counts['both' if a and b else 'original_only' if a else 'iafgi_only' if b else 'neither']+=1
        lines.append(f'|{spacing}|{sum(counts.values())}|{counts["both"]}|{counts["original_only"]}|{counts["iafgi_only"]}|{counts["neither"]}|')
    lines += ['', '## 修改前后已有结果的必要配对','', '|间距/方法|匹配历史数|旧失败→新可行|旧可行→新失败|共同可行Cmax相对变化中位数|','|---|---:|---:|---:|---:|']
    for spacing in SOURCES:
        for method in METHODS:
            matches=[key for key in completed if key[0]==spacing and key[2]==method and key in old]
            gains=sum(old[key]['status']!='FEASIBLE' and completed[key]['status']=='FEASIBLE' for key in matches)
            losses=sum(old[key]['status']=='FEASIBLE' and completed[key]['status']!='FEASIBLE' for key in matches)
            ratios=[100.*(float(completed[key]['native_cmax_s'])/float(old[key]['native_cmax_s'])-1.) for key in matches
                if completed[key]['status']=='FEASIBLE' and old[key]['status']=='FEASIBLE' and old[key].get('native_cmax_s')]
            change=f'{median(ratios):.3f}%' if ratios else '无匹配可行记录'
            lines.append(f'|{spacing}/{method}|{len(matches)}|{gains}|{losses}|{change}|')
    lines += ['', '历史仅按相同spacing/layout_id/method/seed及相同科学参数配对；未匹配者不强行比较。新目录的恢复不读取历史完成键，历史结果不覆盖、不重跑。',
        '', '## 规模分布与选择清单','', '|间距/规模层|数量|当前原子任务范围|','|---|---:|---|']
    for spacing in SOURCES:
        for stratum in range(1,11):
            counts=[item['atoms'] for item in selected if item['spacing']==spacing and item['stratum']==stratum]
            lines.append(f'|{spacing}/{stratum}|{len(counts)}|{min(counts)}–{max(counts)}|')
    lines += ['', '|间距|规模层|layout_id|geometry_seed|当前原子任务数|','|---|---:|---|---:|---:|']
    lines += [f'|{item["spacing"]}|{item["stratum"]}|{item["raw"]["layout_id"]}|{item["raw"]["geometry_seed"]}|{item["atoms"]}|' for item in selected]
    lines += ['', '## 当前结论','']
    if len(completed)<400:
        lines.append(f'已完成{len(completed)}/400次，尚不能给出最终验证结论。正式完整运行由40进程HPC命令执行，本地仅作单元与小型端到端检查。')
    else:
        for (spacing,method),group in aggregates.items():
            phases=group['phases'];main=max(phases,key=lambda p:phases[p]['initial_tcp_conflict']+phases[p]['dispatch_deadlock'])
            lines.append(f'{spacing} m {method}：初始化可行{group["initial_feasible"]}/100，最终可行{group["feasible"]}/100，终局派工死锁{group["final_deadlock"]}例。候选失败评价较多的阶段为{main}；这与终局样本失败分别统计。')
        lines.append('资格与TCP检查已在原算子内执行；是否改善以以上同排样历史配对和实际可行率为准，不将候选死锁减少单独当成最终质量提升，也不把原生失败解释为物理无解。')
    write_text(SUMMARY_PATH,'\n'.join(lines)+'\n')
    print('HGA_CONSTRAINT_SUMMARY',json_text(dict(completed=len(completed),target=400,
        groups={f'{spacing}/{method}':stats for (spacing,method),stats in aggregates.items()})),flush=True)
    return completed


def run(selected,workers):
    ensure_csv();completed,_=read_results(selected)
    pending=iter((item,method) for item in selected for method in METHODS
        if (item['spacing'],item['raw']['layout_id'],method,SEED) not in completed)
    memory=available_memory_mb();budget=.8*memory if memory is not None else None
    peaks=[float(row['worker_peak_rss_mb']) for row in completed.values() if row.get('worker_peak_rss_mb')]
    peak=max(peaks,default=None);chosen=base.memory_workers(workers,budget,peak)
    print('HGA_CONSTRAINT_RUN',json_text(dict(completed=len(completed),total=400,workers=chosen,max_workers=workers,threads_per_worker=1)),flush=True)
    pool=ProcessPoolExecutor(max_workers=base.cpu_limit(workers));active={};exhausted=False
    try:
        while active or not exhausted:
            while len(active)<chosen and not exhausted:
                job=next(pending,None)
                if job is None:exhausted=True;break
                active[pool.submit(run_job,*job)]=job
            if not active:continue
            ready,_=wait(active,timeout=30.,return_when=FIRST_COMPLETED)
            if not ready:print('HGA_CONSTRAINT_WAIT',len(active),'active',len(completed),'/400',flush=True)
            for future in ready:
                item,method=active.pop(future)
                try:row=future.result()
                except Exception as error:
                    row=base.base_row(item['raw'],method);row.update(spacing_m=item['spacing'],status='ERROR',error=repr(error))
                key=(item['spacing'],item['raw']['layout_id'],method,SEED)
                if identity(row)!=key:raise RuntimeError('worker returned another spacing/layout/method/seed')
                append_row(CSV_PATH.stem,row,directory=RESULTS,fieldnames=FIELDS)
                if base.complete_row(row,spacing=item['spacing']):completed[key]=row
                if row.get('worker_peak_rss_mb'):
                    peak=max(peak or 0.,float(row['worker_peak_rss_mb']));chosen=base.memory_workers(workers,budget,peak)
                print('HGA_CONSTRAINT_PROGRESS',len(completed),'/400',*key,row['status'],flush=True)
                summarize(selected)
    finally:
        for future in active:future.cancel()
        pool.shutdown(wait=True,cancel_futures=True)
        completed=summarize(selected)
    if len(completed)!=400:raise RuntimeError('incomplete/error combinations remain; rerun the same command to resume')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','prepare','run','summary'),default='all')
    parser.add_argument('--workers',type=int,default=40)
    args=parser.parse_args();base.cpu_limit(args.workers)
    selected=select_layouts()
    if args.stage in ('all','run'):run(selected,args.workers)
    else:ensure_csv();summarize(selected)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('Interrupted; completed spacing/layout/method/seed rows are kept. Rerun to resume.',flush=True)
        raise SystemExit(130)

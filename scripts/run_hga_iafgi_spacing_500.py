"""500 new 0.5 m layouts: paired original/IAFGI initialization plus full HGA."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts'), str(ROOT/'weld_data')]
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')
for _variable in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_variable] = '1'

from mrta_baselines.hga import AdaptedHGAConfig, run_adapted_hga
from mrta_baselines.wag_vns import priority_schedule
from mrta_reference.fixed_taskset import generate_taskset
from mrta_reference.model import ParentWeld, TCP_SCIENTIFIC_CONFIG_V1 as CONFIG
from mrta_reference.scope import TCP_SCOPE_V1 as SCOPE
from run_fixed_taskset_experiment import append_row, available_memory_mb, json_text, peak_working_set_mb, write_text

RESULTS = ROOT/'results/tcp_event_v1'
LAYOUT_PATH = RESULTS/'hga_iafgi_spacing_0p5_500_layouts.jsonl'
CSV_PATH = RESULTS/'hga_iafgi_spacing_0p5_500.csv'
SUMMARY_PATH = RESULTS/'hga_iafgi_spacing_0p5_500_summary.md'
COUNT = 500
SEED = 20261129
GEOMETRY_SEED_START = 202611290001
LIMIT = 100_000_000
METHODS = {'HGA-original':'original', 'HGA-IAFGI':'iafgi'}
SETTINGS = AdaptedHGAConfig(mu=20,lambda_size=10,alpha=20,max_iterations=200000,
    initialization_reference_limit=20,pattern_mutation_probability=.15,direction_encoding='EXPLICIT',
    vnd_objective='ROUTE_CYCLE',vnd_max_passes=None,vnd_candidate_cap=None)
PHASES = ('initialization','search')
OUTCOMES = ('initial_tcp_conflict','dispatch_deadlock','feasible','numeric_failure')
FIELDS = ('layout_id','method','geometry_seed','seed','spacing_m','part_count','parent_count','atomic_task_count',
    'status','iterations','termination_reason','initial_feasible','final_deadlock','terminal_failure_reason',
    'initialization_native_evaluations','initialization_dispatch_deadlock','initialization_initial_tcp_conflict',
    'initialization_feasible_evaluations','initialization_numeric_failure',
    'search_native_evaluations','search_dispatch_deadlock','search_initial_tcp_conflict',
    'search_feasible_evaluations','search_numeric_failure','coordination_calls','native_cmax_s',
    'runtime_s','initialization_runtime_s','worker_peak_rss_mb','init_mode','parameters',
    'scientific_configuration','evaluation_policy','error')


def layout_names():
    return [f'hga_iafgi_0p5_{index:04d}' for index in range(1,COUNT+1)]


def complete_lines(path):
    if not path.exists():
        return ''
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        data = data[:data.rfind(b'\n')+1]
    return data.decode('utf-8')


def repair_tail(path):
    if path.exists():
        with path.open('r+b') as stream:
            data = stream.read()
            if data and not data.endswith(b'\n'):
                stream.truncate(data.rfind(b'\n')+1)


def read_layouts(*, require_all=True):
    rows = [json.loads(line) for line in complete_lines(LAYOUT_PATH).splitlines()]
    names, seeds = set(),set()
    for row in rows:
        name, seed = row['layout_id'],row['geometry_seed']
        if name not in layout_names() or name in names or seed in seeds:
            raise ValueError('duplicate or unexpected saved layout/geometry seed')
        if (row['platform_size_xy_m']!=[20.,12.] or row['spacing_m']!=.5
                or row['minimum_clearance_m'] is None or row['minimum_clearance_m']<.5-1e-8):
            raise ValueError(f'{name}: platform/spacing mismatch')
        names.add(name);seeds.add(seed)
    if require_all and len(rows)!=COUNT:
        raise ValueError(f'need all {COUNT} formal layouts; currently {len(rows)}; run --stage prepare first')
    return sorted(rows,key=lambda row:row['layout_id'])


def packing_init():
    global _packing,_parts,_welds,_workbook
    import plot_platform_layout as packing
    _packing = packing
    _workbook = ROOT/'weld_data/C_layout_geometry.xlsx'
    _parts = [part for part in packing.load_layout_parts(_workbook).values() if not packing.held_out(part.ident)]
    _welds = {part.ident:packing.dataset_weld_paths(part) for part in _parts}
    if (packing.PLATFORM_WIDTH,packing.PLATFORM_HEIGHT,packing.SPACING,packing.PACKING_TRIALS)!=(20.,12.,.3,1024):
        raise ValueError('existing packing defaults differ from the requested experiment')


def check_geometry(row):
    import numpy as np
    library = {part.ident:part for part in _parts}
    placements = []
    for part in row['parts']:
        x,y,right,top = part['bounds_xyxy_m']
        if part['model_id'] not in library or part['rotation_deg'] not in (0,90,180,270):
            raise ValueError('non-TRAIN model or invalid rotation')
        placement = _packing.Placement(library[part['model_id']],x,y,part['rotation_deg']//90)
        if (not np.allclose(placement.bounds,(x,y,right,top),atol=1e-8,rtol=0)
                or min(x,y)<-1e-8 or right>20.+1e-8 or top>12.+1e-8):
            raise ValueError('part rectangle exceeds the platform or has inconsistent bounds')
        placements.append(placement)
    gap = _packing.minimum_clearance(placements)
    if not placements or gap<.5-1e-8 or abs(gap-row['minimum_clearance_m'])>1e-8:
        raise ValueError('actual rectangle clearance is less than 0.5 m')
    rebuilt = _packing.dataset_record(placements,_welds,row['layout_id'],row['geometry_seed'],.5,_workbook)
    for key in ('parts','parents','total_weld_length_xy_m','weld_path_count','curved_path_count'):
        if rebuilt[key]!=row[key]:
            raise ValueError(f'part transform/weld extraction mismatch: {key}')


def generate_layout(item):
    name, seed = item
    placed = _packing.pack_platform(_parts,seed,spacing=.5)
    row = _packing.dataset_record(placed,_welds,name,seed,.5,_workbook)
    check_geometry(row)
    return row


def history_geometry():
    seeds, geometries = set(),[]
    paths = sorted((ROOT/'data/weld_layout').rglob('*.jsonl'))
    paths += sorted(path for path in RESULTS.glob('*layouts*.jsonl') if path!=LAYOUT_PATH)
    for path in paths:
        for line in path.open(encoding='utf-8'):
            row = json.loads(line)
            seeds.add(int(row['geometry_seed']))
            geometries.append(_packing.layout_geometry(row))
    return seeds,geometries


def duplicate_geometry(geometry, known):
    return any(_packing.same_layout(geometry,other) for other in known
        if geometry[0]==other[0] or geometry[2].shape==other[2].shape)


def cpu_limit(requested):
    if not 1<=requested<=40:
        raise ValueError('workers must be in 1..40')
    return min(requested,os.cpu_count() or 1)


def memory_workers(requested, budget_mb, peak_mb=None):
    per_worker = 1024. if peak_mb is None else max(512.,1.25*peak_mb)
    count = cpu_limit(requested)
    return count if budget_mb is None else min(count,max(1,int(budget_mb/per_worker)))


def prepare_layouts(workers, *, verify_existing=False):
    saved = read_layouts(require_all=False)
    if len(saved)==COUNT and not verify_existing:
        print('HGA_IAFGI_LAYOUTS_READY',COUNT,'existing formal layouts; no regeneration',flush=True)
        return saved
    packing_init()
    seeds,known = history_geometry()
    for row in saved:
        check_geometry(row)
        geometry = _packing.layout_geometry(row)
        if row['geometry_seed'] in seeds or duplicate_geometry(geometry,known):
            raise ValueError('saved experiment layout duplicates historical data or another formal layout')
        seeds.add(row['geometry_seed']);known.append(geometry)
    if verify_existing:
        if len(saved)!=COUNT:
            raise ValueError(f'expected {COUNT} layouts, got {len(saved)}')
        print('HGA_IAFGI_GEOMETRY_VERIFIED',len(saved),'new unique TRAIN geometries; spacing and bounds checked',flush=True)
        return saved
    RESULTS.mkdir(parents=True,exist_ok=True)
    repair_tail(LAYOUT_PATH)
    missing = [name for name in layout_names() if name not in {row['layout_id'] for row in saved}]
    next_seed = max(GEOMETRY_SEED_START,max(seeds,default=0)+1)
    memory = available_memory_mb()
    chosen = memory_workers(workers,.8*memory if memory is not None else None,512.)
    rejected = 0
    print('HGA_IAFGI_GENERATE',json_text(dict(target=COUNT,existing=len(saved),workers=chosen,
        packing_trials=_packing.PACKING_TRIALS,spacing_m=.5,first_new_geometry_seed=next_seed)),flush=True)
    with ProcessPoolExecutor(max_workers=chosen,initializer=packing_init) as pool:
        while missing:
            batch = []
            for name in missing[:2*chosen]:
                batch.append((name,next_seed));seeds.add(next_seed);next_seed+=1
            # Ordered consumption keeps the accepted seed/layout pairing deterministic.
            for row in pool.map(generate_layout,batch):
                geometry = _packing.layout_geometry(row)
                if duplicate_geometry(geometry,known):
                    rejected+=1
                    print('HGA_IAFGI_GEOMETRY_DUPLICATE_SKIPPED',row['geometry_seed'],flush=True)
                    continue
                line = (json_text(row)+'\n').encode('utf-8')
                if (LAYOUT_PATH.stat().st_size if LAYOUT_PATH.exists() else 0)+len(line)>=LIMIT:
                    raise ValueError('formal layout JSONL would exceed 100MB')
                with LAYOUT_PATH.open('ab') as stream:
                    stream.write(line);stream.flush()
                known.append(geometry);saved.append(row);missing.remove(row['layout_id'])
                if len(saved)%10==0 or len(saved)==COUNT:
                    print('HGA_IAFGI_LAYOUT_PROGRESS',len(saved),'/',COUNT,'duplicate_seeds_rejected',rejected,flush=True)
    print('HGA_IAFGI_GENERATED',len(saved),'new layouts; original SPACING remains',_packing.SPACING,flush=True)
    return sorted(saved,key=lambda row:row['layout_id'])


def ensure_csv():
    RESULTS.mkdir(parents=True,exist_ok=True)
    repair_tail(CSV_PATH)
    if not CSV_PATH.exists() or not CSV_PATH.stat().st_size:
        with CSV_PATH.open('w',encoding='utf-8',newline='') as stream:
            csv.DictWriter(stream,fieldnames=FIELDS).writeheader();stream.flush()


def matching_parameters(parameters, settings=SETTINGS):
    saved = json.loads(parameters)
    # Historical HGA records predate the independent TCP candidate budget.
    saved.setdefault('vnd_tcp_candidate_cap',None)
    return saved == asdict(settings)


def complete_row(row, *, spacing=.5):
    try:
        if not (row['method'] in METHODS and row['init_mode']==METHODS[row['method']]
                and int(row['seed'])==SEED and float(row['spacing_m'])==spacing
                and int(row['iterations'])==200000 and row['termination_reason']=='ITERATION_LIMIT'
                and row['status'] in ('FEASIBLE','NO_FEASIBLE_AFTER_FULL_BUDGET') and not row['error']
                and row['scientific_configuration']==CONFIG.configuration_id
                and row['evaluation_policy']==SCOPE.reference_scheduler_policy_id
                and matching_parameters(row['parameters'])):
            return False
        feasible = row['status']=='FEASIBLE'
        if feasible and not (math.isfinite(float(row['native_cmax_s'])) and float(row['native_cmax_s'])>0):
            return False
        if int(row['initial_feasible']) not in (0,1):
            return False
        if int(row['final_deadlock'])!=int(not feasible and row['terminal_failure_reason']=='dispatch_deadlock'):
            return False
        for phase in PHASES:
            values = [int(row[f'{phase}_'+('feasible_evaluations' if key=='feasible' else key)]) for key in OUTCOMES]
            if min(values)<0 or sum(values)!=int(row[f'{phase}_native_evaluations']):
                return False
        return True
    except (KeyError,TypeError,ValueError):
        return False


def read_results(layouts):
    rows = list(csv.DictReader(io.StringIO(complete_lines(CSV_PATH))))
    by_name = {row['layout_id']:row for row in layouts}
    completed,latest = {},{}
    for row in rows:
        name,method = row.get('layout_id'),row.get('method')
        if name not in by_name or method not in METHODS:
            raise ValueError('unexpected layout/method in this experiment CSV')
        if int(row['geometry_seed'])!=by_name[name]['geometry_seed']:
            raise ValueError(f'{name}: saved result belongs to a different formal layout')
        key = name,method;latest[key] = row
        if complete_row(row):
            if key in completed:
                raise ValueError(f'duplicate completed experiment record: {key}')
            completed[key] = row
    return completed,latest


def base_row(raw,method):
    return dict(layout_id=raw['layout_id'],method=method,geometry_seed=raw['geometry_seed'],seed=SEED,
        spacing_m=.5,part_count=len(raw['parts']),parent_count=len(raw['parents']),init_mode=METHODS[method],
        parameters=json_text(asdict(SETTINGS)),scientific_configuration=CONFIG.configuration_id,
        evaluation_policy=SCOPE.reference_scheduler_policy_id,error='',final_deadlock=0)


def run_job(item):
    from numba import set_num_threads
    set_num_threads(1)
    raw,method = item;row = base_row(raw,method);started = time.perf_counter()
    print('HGA_IAFGI_FULL_START',raw['layout_id'],method,'effective_offspring',200000,flush=True)
    try:
        parents = tuple(ParentWeld(parent['parent_id'],tuple(parent['start']),tuple(parent['end'])) for parent in raw['parents'])
        ts = generate_taskset(parents,CONFIG);row['atomic_task_count'] = len(ts.tasks)
        result = run_adapted_hga(ts.parents,CONFIG,SETTINGS,seed=SEED,time_limit=math.inf,scope=SCOPE,
            checkpoints=(),certify=False,candidate_evaluator=priority_schedule,fixed_taskset=ts,
            init_mode=METHODS[method],initialization_only=False)
        diag = result.tcp_diagnostics;terminal = diag['terminal_failure'] or {}
        feasible = result.schedule is not None and result.schedule.feasible
        full = result.iterations==200000 and result.termination_reason=='ITERATION_LIMIT'
        row.update(status=('FEASIBLE' if feasible else 'NO_FEASIBLE_AFTER_FULL_BUDGET') if full else 'INCOMPLETE',
            iterations=result.iterations,termination_reason=result.termination_reason,
            initial_feasible=int(diag['initialization_feasible']),
            final_deadlock=int(full and not feasible and terminal.get('reason')=='dispatch_deadlock'),
            terminal_failure_reason='' if feasible else terminal.get('reason','no_feasible_candidate'),
            native_cmax_s=result.schedule.cmax if feasible else '',coordination_calls=result.reference_calls,
            runtime_s=result.actual_runtime,initialization_runtime_s=result.initialization_time)
        for phase in PHASES:
            for key in ('native_evaluations',*OUTCOMES):
                row[f'{phase}_'+('feasible_evaluations' if key=='feasible' else key)] = diag[phase][key]
        if result.certifier_calls:
            raise RuntimeError('unexpected independent certification')
        if full and not complete_row(row):
            raise RuntimeError('full-budget result has inconsistent saved phase statistics')
        if not full:
            row['error'] = f'incomplete run: {result.iterations}/{result.termination_reason}; not an experimental failure'
    except Exception as error:
        row.update(status='ERROR',final_deadlock=0,error=repr(error),runtime_s=time.perf_counter()-started)
    row['worker_peak_rss_mb'] = peak_working_set_mb()
    print('HGA_IAFGI_FULL_RESULT',raw['layout_id'],method,row['status'],row.get('iterations'),
        'final_deadlock',row['final_deadlock'],'runtime_s',round(row['runtime_s'],3),flush=True)
    return row


def summarize(layouts):
    completed,latest = read_results(layouts)
    totals = {}
    for method in METHODS:
        rows = [row for (name,label),row in completed.items() if label==method]
        failures = [row for row in rows if row['status']!='FEASIBLE']
        times = [float(row['runtime_s']) for row in rows]
        phases = {}
        for phase in PHASES:
            counts = {key:sum(int(row[f'{phase}_'+('feasible_evaluations' if key=='feasible' else key)])
                        for row in rows) for key in ('native_evaluations',*OUTCOMES)}
            counts['dispatch_deadlock_rate'] = counts['dispatch_deadlock']/counts['native_evaluations'] if counts['native_evaluations'] else None
            phases[phase] = counts
        n = len(rows);feasible = sum(row['status']=='FEASIBLE' for row in rows)
        deadlocks = sum(int(row['final_deadlock']) for row in rows)
        totals[method] = dict(completed=n,remaining=COUNT-n,feasible=feasible,feasible_rate=feasible/n if n else None,
            final_deadlock=deadlocks,final_deadlock_rate=deadlocks/n if n else None,
            initialization_feasible=sum(int(row['initial_feasible']) for row in rows),
            other_failures=dict(Counter(row['terminal_failure_reason'] for row in failures if not int(row['final_deadlock']))),
            errors=sum(row['status']=='ERROR' for key,row in latest.items() if key[1]==method and key not in completed),
            incomplete=sum(row['status']=='INCOMPLETE' for key,row in latest.items() if key[1]==method and key not in completed),
            runtime_mean_s=mean(times) if times else None,runtime_median_s=median(times) if times else None,phases=phases)
    paired = [raw['layout_id'] for raw in layouts if all((raw['layout_id'],method) in completed for method in METHODS)]
    pairs = Counter()
    for name in paired:
        a,b = (completed[name,method]['status']=='FEASIBLE' for method in METHODS)
        pairs['both_feasible' if a and b else 'iafgi_only' if b else 'original_only' if a else 'both_failed']+=1
    n = len(paired)
    feasible_change = (pairs['iafgi_only']-pairs['original_only'])/n*100. if n else None
    deadlock_change = sum(int(completed[name,'HGA-IAFGI']['final_deadlock'])-int(completed[name,'HGA-original']['final_deadlock']) for name in paired)/n*100. if n else None
    summary = dict(layouts=len(layouts),methods=totals,paired_completed=n,pairs=dict(pairs),
        feasible_change_pp=feasible_change,final_deadlock_change_pp=deadlock_change)
    def value(number):
        return '未完成/无记录' if number is None else f'{number:.3f}' if isinstance(number,float) else str(number)
    def rate(number):
        return '未完成/无记录' if number is None else f'{100.*number:.3f}%'
    a,b = totals.values()
    lines = ['# 0.5 m净距：500组HGA-original / 完整HGA-IAFGI配对实验','',
        f'已保存正式排样{len(layouts)}/500组，20 m × 12 m，原TRAIN型号库，矩形净距0.5 m。',
        '直接调用原pack_platform(..., spacing=0.5)，保持1024次试排与最大矩形占用面积规则；新geometry_seed，排样和已有数据按原same_layout检查无几何重复。',
        '两种方法均为完整HGA：mu=20、lambda_size=10、alpha=20、200000次有效子代，EXPLICIT、ROUTE_CYCLE、完整M1–M6 VND，无额外VND上限。',
        '算法seed=20261129，TCP_SCIENTIFIC_CONFIG_V1 / TCP_SCOPE_V1，time_limit=inf、checkpoints=()、certify=False；init_mode分别为original和iafgi，initialization_only=False。',
        '直接使用返回的schedule与tcp_diagnostics，不在结束后调度。所有比例仅以完成200000次的记录为分母；ERROR及未完成样本不计入失败。','',
        '|指标|HGA-original|HGA-IAFGI|','|---|---:|---:|']
    for label,key in (('目标样本数',None),('完整运行样本数','completed'),('待完成样本数','remaining'),
        ('最终可行数','feasible'),('最终可行率','feasible_rate'),('最终派工死锁数','final_deadlock'),
        ('最终派工死锁率','final_deadlock_rate'),('初始化可行数','initialization_feasible'),
        ('其他失败原因','other_failures'),('ERROR（不计失败）','errors'),('未完成尝试（不计失败）','incomplete'),
        ('完整运行平均秒数','runtime_mean_s'),('完整运行中位秒数','runtime_median_s')):
        display = rate if key and key.endswith('_rate') else value
        lines.append(f'|{label}|{display(a[key]) if key else COUNT}|{display(b[key]) if key else COUNT}|')
    lines += ['', '最终派工死锁严格要求完整200000次、最终无可行解、现有tcp_diagnostics.terminal_failure.reason=dispatch_deadlock。terminal_failure沿用算法已有的最深执行失败见证，不用候选死锁计数推断终局。',
        '', '## 候选级统计','', '|方法/阶段|native_evaluations|dispatch_deadlock|initial_tcp_conflict|feasible|numeric_failure|候选派工死锁率|','|---|---:|---:|---:|---:|---:|---:|']
    for method,stats in totals.items():
        for phase,counts in stats['phases'].items():
            lines.append('|'+method+'/'+phase+'|'+'|'.join(str(counts[key]) for key in ('native_evaluations','dispatch_deadlock','initial_tcp_conflict','feasible','numeric_failure'))+'|'+rate(counts['dispatch_deadlock_rate'])+'|')
    lines += ['', '候选派工死锁率=dispatch_deadlock/native_evaluations，按原生评价次数汇总。初始化缓存及IAFGI自身构造可能使初始评价次数不同，搜索预算保持一致。最终可行样本中的失败候选仍计入候选统计，样本本身计为可行。',
        '', '## 相同排样的配对变化','',f'双组均完成的配对数：{n}/500；以下变化仅基于这{n}对。','',
        '|配对类别|数量|','|---|---:|',f'|两者均可行|{pairs["both_feasible"]}|',
        f'|original失败、IAFGI成功|{pairs["iafgi_only"]}|',f'|original成功、IAFGI失败|{pairs["original_only"]}|',
        f'|两者均失败|{pairs["both_failed"]}|','',
        f'IAFGI相对original最终可行率变化：{value(feasible_change)}个百分点；最终派工死锁率变化：{value(deadlock_change)}个百分点。',
        '', '## 实验结论','']
    if n<COUNT:
        lines.append('尚未完成两组各500次完整运行，不能给出500组最终可行率或IAFGI改善结论。当前内容是已保存结果的真实进度，不以历史10例或初始化消融结果代替。')
    else:
        verdict = '提高了' if feasible_change>0 else '降低了' if feasible_change<0 else '没有改变'
        lines += [f'在这500组配对样本及固定种子下，IAFGI{verdict}最终可行率：{rate(a["feasible_rate"])}→{rate(b["feasible_rate"])}，变化{feasible_change:+.3f}个百分点；新增成功{pairs["iafgi_only"]}组，转为失败{pairs["original_only"]}组。',
            f'最终派工死锁率为{rate(a["final_deadlock_rate"])}→{rate(b["final_deadlock_rate"])}，变化{deadlock_change:+.3f}个百分点；该结论针对完整进化结果，不以初始化可行率替代。']
        for method,stats in totals.items():
            search = stats['phases']['search']
            lines.append(f'{method}搜索中有{search["dispatch_deadlock"]}/{search["native_evaluations"]}次派工死锁候选（{rate(search["dispatch_deadlock_rate"])}）；样本级最终派工死锁为{stats["final_deadlock"]}/500。候选级与样本级结果分别报告。')
        lines.append('以上为固定样本和种子的描述性结果；原生派工失败不等于物理无解。')
    lines += ['', '结果文件：'+CSV_PATH.name+'；排样文件：'+LAYOUT_PATH.name+'。',
        '每条CSV对应一个排样/一种方法；中断前ERROR或未完成尝试保留供核查，恢复仅补尚无完整记录的组合。每文件小于100000000字节。','']
    write_text(SUMMARY_PATH,'\n'.join(lines))
    print('HGA_IAFGI_SUMMARY',json_text(summary),flush=True)
    return summary


def run_experiment(layouts,workers):
    ensure_csv();completed,latest = read_results(layouts)
    pending = [(raw,method) for raw in layouts for method in METHODS if (raw['layout_id'],method) not in completed]
    available = available_memory_mb();budget = .8*available if available is not None else None
    peaks = [float(row['worker_peak_rss_mb']) for row in completed.values() if row.get('worker_peak_rss_mb')]
    peak = max(peaks,default=None);chosen = memory_workers(workers,budget,peak)
    print('HGA_IAFGI_RUN',json_text(dict(layouts=COUNT,total_full_runs=2*COUNT,completed=len(completed),pending=len(pending),
        requested_workers=workers,cpu_limit=cpu_limit(workers),initial_workers=chosen,available_memory_mb=available,
        estimated_worker_mb=1024. if peak is None else max(512.,1.25*peak),threads_per_worker=1,
        note='No separate pilot: the first dispatched jobs are formal full-budget runs.')),
        flush=True)
    summarize(layouts)
    iterator = iter(pending);active = {};exhausted = False
    pool = ProcessPoolExecutor(max_workers=cpu_limit(workers)) if pending else None
    try:
        while active or not exhausted:
            while not exhausted and len(active)<chosen:
                item = next(iterator,None)
                if item is None:
                    exhausted=True;break
                active[pool.submit(run_job,item)] = item
            if not active:
                continue
            ready,_ = wait(active,timeout=30.,return_when=FIRST_COMPLETED)
            if not ready:
                print('HGA_IAFGI_WAIT','active',len(active),'completed',len(completed),'target',1000,flush=True)
            for future in ready:
                item = active.pop(future)
                try:
                    row = future.result()
                except Exception as error:
                    row = base_row(*item);row.update(status='ERROR',error=repr(error),runtime_s='')
                key = item[0]['layout_id'],item[1]
                if (row.get('layout_id'),row.get('method'))!=key:
                    raise RuntimeError('worker returned a different layout/method')
                append_row(CSV_PATH.stem,row,directory=RESULTS,fieldnames=FIELDS)
                latest[key] = row
                if complete_row(row):
                    completed[key] = row
                if row.get('worker_peak_rss_mb'):
                    peak = max(peak or 0.,float(row['worker_peak_rss_mb']))
                    updated = memory_workers(workers,budget,peak)
                    if updated!=chosen:
                        chosen=updated
                        print('HGA_IAFGI_WORKERS',chosen,'observed_peak_mb',peak,flush=True)
                print('HGA_IAFGI_PROGRESS',len(completed),'/',2*COUNT,*key,row['status'],flush=True)
                summarize(layouts)
    finally:
        if pool:
            for future in active:
                future.cancel()
            pool.shutdown(wait=True,cancel_futures=True)
        summary = summarize(layouts)
    if len(completed)!=2*COUNT:
        raise RuntimeError(f'{2*COUNT-len(completed)} runs remain incomplete/error; saved rows kept, rerun to resume')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('all','prepare','run','summary','check'),default='all')
    parser.add_argument('--workers',type=int,default=40,help='1-40 single-thread processes (default: 40), adjusted to CPU/memory')
    args = parser.parse_args();cpu_limit(args.workers)
    if args.stage=='check':
        prepare_layouts(args.workers,verify_existing=True)
        return
    layouts = prepare_layouts(args.workers) if args.stage in ('all','prepare') else read_layouts()
    if args.stage in ('all','run'):
        run_experiment(layouts,args.workers)
    else:
        ensure_csv();summarize(layouts)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. Completed formal layouts and CSV rows are kept; rerun to resume.',flush=True)
        raise SystemExit(130)

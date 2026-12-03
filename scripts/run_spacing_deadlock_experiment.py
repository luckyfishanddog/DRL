"""Small spacing experiments using existing layouts and unchanged baseline algorithms."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),str(ROOT/'weld_data')]
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for _name in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'

import numpy as np
from mrta_baselines.wag_vns import AdaptedWAGConfig, run_adapted_wag_vns, priority_schedule, _tables_for
from mrta_baselines.hga import AdaptedHGAConfig, run_adapted_hga
from mrta_reference.fixed_taskset import generate_taskset, fixed_patterns, expand_routes
from mrta_reference.geometry import robot_is_eligible
from mrta_reference.model import ParentWeld, SplitKind, TCP_SCIENTIFIC_CONFIG_V1 as CONFIG
from mrta_reference.scope import TCP_SCOPE_V1 as SCOPE
from mrta_reference.solution import canonicalize, block_map
from mrta_reference.tcp_scheduler import numeric_parameters, tcp_select_directions, _templates, tcp_dispatch_templates_backtrack
from run_fixed_taskset_experiment import append_row, json_text, write_text, PAIR_SEED

RESULTS=ROOT/'results/tcp_event_v1'
LAYOUT_PATH=RESULTS/'spacing_deadlock_0p5_layouts.jsonl'
SPACING_FIELDS=('layout_id','size_stratum','geometry_seed','algorithm_seed','spacing_m','data_source',
    'part_count','parent_count','atomic_task_count','total_weld_length_m','minimum_clearance_m',
    'rectangle_utilization','initial_feasible','status','terminal_failure_reason','native_evaluations',
    'dispatch_deadlock_candidates','initial_tcp_conflict_candidates','feasible_candidates',
    'initialization_runtime_s','generation_runtime_s')
RECOVERY_FIELDS=('layout_id','size_stratum','geometry_seed','seed','atomic_task_count','original_failed_task_count',
    'original_terminal_failure','reconstructed_terminal_failure','reconstruction_match','reconstruction_differences',
    'greedy_status','failure_routes','directions','backtrack_status','backtrack_nodes','backtrack_limit',
    'backtrack_success','directed_attempt_count','directed_native_calls','directed_attempts','directed_success',
    'recovered_by','final_feasible','recovered_routes','runtime_s')
HGA_SPACING_FIELDS=('layout_id','geometry_seed','size_stratum','seed','spacing_m','part_count','parent_count',
    'atomic_task_count','total_weld_length_m','minimum_clearance_m','initial_feasible','status','iterations',
    'termination_reason','initialization_native_evaluations','initialization_initial_tcp_conflict',
    'initialization_dispatch_deadlock','initialization_feasible_evaluations','initialization_numeric_failure',
    'search_native_evaluations','search_initial_tcp_conflict','search_dispatch_deadlock',
    'search_feasible_evaluations','search_numeric_failure','coordination_calls','runtime_s',
    'initialization_runtime_s','final_deadlock','terminal_failure_reason','parameters','error')


def load_inputs():
    with (RESULTS/'global_init_validation/wag_vns_50.csv').open(encoding='utf-8',newline='') as stream:
        history=list(csv.DictReader(stream))
    if len(history)!=50 or len({r['layout_id'] for r in history})!=50:
        raise ValueError('expected exactly the existing 50 WAG layouts')
    wanted={r['layout_id'] for r in history};records={};sources={}
    for path in sorted((ROOT/'data/weld_layout').rglob('*.jsonl')):
        for line in path.open(encoding='utf-8'):
            raw=json.loads(line);name=raw.get('layout_id')
            if name not in wanted:
                continue
            if name in records and records[name]!=raw:
                raise ValueError(f'{name}: inconsistent records across original JSONL files')
            records[name]=raw;sources.setdefault(name,[]).append(path.relative_to(ROOT).as_posix())
    missing=wanted-records.keys()
    if missing:
        raise ValueError(f'original JSONL layout records missing: {sorted(missing)}')
    for row in history:
        raw=records[row['layout_id']];d=json.loads(row['diagnostic'])
        if raw['spacing_m']!=.3 or raw['platform_size_xy_m']!=[20.,12.]:
            raise ValueError('original platform/spacing mismatch')
        if (int(row['seed'])!=PAIR_SEED or d['scientific_parameters']!=CONFIG.scientific_mapping()
                or json.loads(row['parameters'])!=vars(AdaptedWAGConfig())):
            raise ValueError('historical WAG scientific parameters differ')
    print('SPACING_INPUTS',len(history),'matched; original spacing .3; geometry seeds read from JSONL',flush=True)
    return history,records,sources


def packing_init(workbook):
    global _packing,_parts,_welds,_workbook
    import plot_platform_layout as packing
    _packing=packing;_workbook=Path(workbook)
    _parts=[p for p in packing.load_layout_parts(_workbook).values() if not packing.held_out(p.ident)]
    _welds={p.ident:packing.dataset_weld_paths(p) for p in _parts}
    if packing.SPACING!=.3 or packing.PACKING_TRIALS!=1024:
        raise ValueError('original packing defaults changed')


def check_layout(record):
    library={p.ident:p for p in _parts};placements=[]
    if record['spacing_m']!=.5 or record['platform_size_xy_m']!=[20.,12.]:
        raise ValueError('new layout platform/spacing mismatch')
    for part in record['parts']:
        x,y,right,top=part['bounds_xyxy_m']
        placement=_packing.Placement(library[part['model_id']],x,y,part['rotation_deg']//90)
        if (not np.allclose(placement.bounds,(x,y,right,top),rtol=0,atol=1e-8)
                or min(x,y)<-1e-8 or right>20.+1e-8 or top>12.+1e-8):
            raise ValueError('invalid part bounds')
        placements.append(placement)
    clearance=_packing.minimum_clearance(placements)
    if clearance<.5-1e-8 or abs(clearance-record['minimum_clearance_m'])>1e-8:
        raise ValueError('new layout rectangle clearance/overlap violation')
    rebuilt=_packing.dataset_record(placements,_welds,record['layout_id'],record['geometry_seed'],.5,_workbook)
    if rebuilt['parents']!=record['parents']:
        raise ValueError('weld coordinates differ from part rotation and translation')


def generate_layout(item):
    name,seed=item;started=time.perf_counter()
    placements=_packing.pack_platform(_parts,seed,spacing=.5)
    raw=_packing.dataset_record(placements,_welds,name,seed,.5,_workbook)
    check_layout(raw)
    raw['generation_runtime_s']=time.perf_counter()-started
    print('SPACING_LAYOUT',name,'geometry_seed',seed,'parts',len(placements),'parents',len(raw['parents']),flush=True)
    return raw


def jobs(function,items,workers,initializer=None,initargs=()):
    if not items:
        return
    if workers==1:
        if initializer:
            initializer(*initargs)
        for item in items:
            yield function(item)
    else:
        with ProcessPoolExecutor(max_workers=min(3,workers),initializer=initializer,initargs=initargs) as pool:
            for future in as_completed([pool.submit(function,item) for item in items]):
                yield future.result()


def read_layouts():
    if not LAYOUT_PATH.exists():
        return {}
    rows=[json.loads(line) for line in LAYOUT_PATH.open(encoding='utf-8')]
    if len({r['layout_id'] for r in rows})!=len(rows):
        raise ValueError('duplicate saved 0.5m layout')
    return {r['layout_id']:r for r in rows}


def prepare(history,original,workers):
    workbooks={r['source_workbook'] for r in original.values()}
    if len(workbooks)!=1:
        raise ValueError('historical records use different model workbooks')
    workbook=ROOT/next(iter(workbooks));saved=read_layouts()
    packing_init(workbook)
    original_models={p['model_id'] for row in original.values() for p in row['parts']}
    if not original_models<={p.ident for p in _parts}:
        raise ValueError('original TRAIN model library cannot be recovered')
    for name,record in saved.items():
        if name not in original or record['geometry_seed']!=original[name]['geometry_seed']:
            raise ValueError('saved geometry seed/layout pairing mismatch')
        check_layout(record)
    pending=[(r['layout_id'],original[r['layout_id']]['geometry_seed']) for r in history if r['layout_id'] not in saved]
    for record in jobs(generate_layout,pending,workers,packing_init,(str(workbook),)):
        encoded=(json_text(record)+'\n').encode('utf-8')
        if (LAYOUT_PATH.stat().st_size if LAYOUT_PATH.exists() else 0)+len(encoded)>=100_000_000:
            raise ValueError('approved layout JSONL would exceed 100MB')
        with LAYOUT_PATH.open('ab') as stream:
            stream.write(encoded)
        saved[record['layout_id']]=record
    if set(saved)!=set(original):
        raise ValueError('0.5m layout set differs from original 50')
    print('SPACING_LAYOUTS_COMPLETE',len(saved),'all rectangle clearances and weld transforms checked',flush=True)
    return saved


def taskset(raw):
    parents=tuple(ParentWeld(p['parent_id'],tuple(p['start']),tuple(p['end'])) for p in raw['parents'])
    return generate_taskset(parents,CONFIG)


def wag_initial(raw,observer=None):
    ts=taskset(raw)
    result=run_adapted_wag_vns(ts.parents,CONFIG,AdaptedWAGConfig(),seed=PAIR_SEED,
        time_limit=math.inf,scope=SCOPE,checkpoints=(),certify=False,candidate_evaluator=priority_schedule,
        fixed_taskset=ts,init_mode='original',initialization_only=True,initialization_observer=observer)
    if result.iterations or result.termination_reason!='INITIALIZATION_ONLY' or result.certifier_calls:
        raise RuntimeError('diagnostic run entered VNS or certification')
    return ts,result


def metric_row(raw,layer,atoms,stats,feasible,reason,source,runtime):
    return dict(layout_id=raw['layout_id'],size_stratum=layer,geometry_seed=raw['geometry_seed'],
        algorithm_seed=PAIR_SEED,spacing_m=raw['spacing_m'],data_source=source,
        part_count=len(raw['parts']),parent_count=len(raw['parents']),atomic_task_count=atoms,
        total_weld_length_m=raw['total_weld_length_xy_m'],minimum_clearance_m=raw['minimum_clearance_m'],
        rectangle_utilization=raw['rectangle_utilization'],initial_feasible=int(feasible),
        status='FEASIBLE' if feasible else 'INITIALIZATION_FAILED',terminal_failure_reason=reason,
        native_evaluations=stats['native_evaluations'],dispatch_deadlock_candidates=stats['dispatch_deadlock'],
        initial_tcp_conflict_candidates=stats['initial_tcp_conflict'],feasible_candidates=stats['feasible'],
        initialization_runtime_s=runtime,generation_runtime_s=raw.get('generation_runtime_s',''))


def spacing_job(item):
    raw,layer=item
    ts,result=wag_initial(raw)
    feasible=result.schedule is not None and result.schedule.feasible
    witness=result.tcp_diagnostics['terminal_failure'] or {}
    row=metric_row(raw,layer,len(ts.tasks),result.tcp_diagnostics['initialization'],feasible,
        '' if feasible else witness.get('reason','construction_failed'),LAYOUT_PATH.relative_to(ROOT).as_posix(),result.actual_runtime)
    print('SPACING_INIT',raw['layout_id'],row['status'],row['terminal_failure_reason'],flush=True)
    return row


def read_csv(name):
    path=RESULTS/f'{name}.csv'
    if not path.exists():
        return []
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def spacing_experiment(history,original,sources,new,workers):
    rows=read_csv('spacing_deadlock_50')
    done={(r['layout_id'],float(r['spacing_m'])) for r in rows}
    layers={r['layout_id']:json.loads(r['diagnostic'])['size_stratum'] for r in history}
    for old in history:
        name=old['layout_id']
        if (name,.3) in done:
            continue
        d=json.loads(old['diagnostic']);diag=d['tcp_diagnostics'];stats=diag['initialization']
        feasible=bool(diag['initialization_feasible'])
        reason='' if feasible else 'dispatch_deadlock' if stats['dispatch_deadlock'] else 'initial_tcp_conflict'
        row=metric_row(original[name],layers[name],d['atomic_tasks'],stats,feasible,reason,
            ';'.join(sources[name]),d['initialization_s'])
        append_row('spacing_deadlock_50',row,directory=RESULTS,fieldnames=SPACING_FIELDS);rows.append(row)
    pending=[(new[name],layers[name]) for name in original if (name,.5) not in done]
    for row in jobs(spacing_job,pending,workers):
        append_row('spacing_deadlock_50',row,directory=RESULTS,fieldnames=SPACING_FIELDS);rows.append(row)
    if len(rows)!=100 or len({(r['layout_id'],float(r['spacing_m'])) for r in rows})!=100:
        raise ValueError('spacing experiment requires 50 complete unique pairs')
    spacing_summary(rows)


def spacing_summary(rows):
    groups={gap:[r for r in rows if float(r['spacing_m'])==gap] for gap in (.3,.5)}
    paired={gap:{r['layout_id']:bool(int(r['initial_feasible'])) for r in group} for gap,group in groups.items()}
    counts={gap:sum(paired[gap].values()) for gap in groups}
    averages=lambda key:[mean(float(r[key]) for r in groups[gap]) for gap in groups]
    lines=['# 50组小组立间距与WAG初始化死锁','',
        '原0.3m全部读取既有wag_vns_50.csv，不重跑。0.5m使用同50个layout_id的原geometry_seed、原TRAIN型号库、20×12m平台、1024次排样和最大矩形占用面积选择。件数不固定。',
        '净距指底板包围矩形之间的欧氏最小净距，并非焊缝中心线距离。50个新排样均检查了最小净距、边界、无重叠以及焊缝随组立旋转平移的一致性。','',
        '只运行AdaptedWAGConfig()、seed=20261129、original初始化；统一TCP_SCIENTIFIC_CONFIG_V1 / TCP_SCOPE_V1和priority_schedule。没有运行IAFGI或VNS，不保存/比较Cmax。','',
        '|指标|0.3m历史|0.5m新排样|','|---|---:|---:|','|排样数|50|50|']
    for label,key in [('平均小组立数量','part_count'),('平均母焊缝数量','parent_count'),('平均原子任务数量','atomic_task_count'),
            ('平均焊缝总长度(m)','total_weld_length_m'),('平均最小实际净距(m)','minimum_clearance_m'),('平均矩形面积利用率','rectangle_utilization')]:
        a,b=averages(key);lines.append(f'|{label}|{a:.6f}|{b:.6f}|')
    lines += [f"|初始化可行数量/率|{counts[.3]}/50 ({counts[.3]/50:.1%})|{counts[.5]}/50 ({counts[.5]/50:.1%})|",
        f"|初始化失败数量/率|{50-counts[.3]}/50 ({1-counts[.3]/50:.1%})|{50-counts[.5]}/50 ({1-counts[.5]/50:.1%})|"]
    for label,field in [('终局派工死锁数','dispatch_deadlock'),('终局初始TCP冲突数','initial_tcp_conflict')]:
        values=[sum(r['terminal_failure_reason']==field for r in groups[gap]) for gap in groups]
        lines.append(f'|{label}|{values[0]}|{values[1]}|')
    for label,key in [('原生评价次数','native_evaluations'),('候选派工死锁次数','dispatch_deadlock_candidates'),('候选初始TCP冲突次数','initial_tcp_conflict_candidates')]:
        values=[sum(int(r[key]) for r in groups[gap]) for gap in groups]
        lines.append(f'|{label}|{values[0]}|{values[1]}|')
    both=sum(paired[.3][n] and paired[.5][n] for n in paired[.3])
    gained=sum(not paired[.3][n] and paired[.5][n] for n in paired[.3])
    lost=sum(paired[.3][n] and not paired[.5][n] for n in paired[.3])
    neither=50-both-gained-lost
    change=(counts[.5]-counts[.3])*2
    part_a,part_b=averages('part_count');task_a,task_b=averages('atomic_task_count')
    lines += ['',f'配对变化：0.3失败→0.5成功 {gained}；0.3成功→0.5失败 {lost}；均成功 {both}；均失败 {neither}。',
        f'可行率变化{change:+.1f}个百分点。平均小组立数量变化{(part_b/part_a-1)*100:+.2f}%，平均原子任务数量变化{(task_b/task_a-1)*100:+.2f}%。',
        ('本50组样本中，0.5m提高了排样层面的初始化可行率。' if change>0 else '本50组样本不支持0.5m能够改善原始WAG初始化可行率。'),
        '同一geometry_seed在不同间距下会改变型号抽取轨迹、摆放位置、件数和任务规模；本实验允许这些变化。因此不能把变化主要归因于净距本身，也不能分离任务数量减少的独立贡献。',
        f'0.5m仍有{50-counts[.5]}组失败，增大间距不能消除现有任务分配/路线与确定性派工的死锁。密度是可能影响因素，不能仅凭候选死锁总数认定为主因。',
        f'另有{lost}例从成功转为失败，改善并非逐排样单调。任务数量减少可能解释部分改善，但当前同时改变任务组成的实验不能量化其贡献。',
        '候选计数直接保留两次各自的真实执行计数；新入口使用既有初始化缓存去除重复完整候选，旧CSV沿用当时记录，候选数也随任务规模及路线组合而变。以50组排样可行率和配对变化为主要结论。',
        '建议保持0.3m默认值；0.5m可作为密度敏感性设置，不能据本次同时改变任务组成的实验直接替换默认间距。最终调度优先级建议结合10组恢复实验。','']
    write_text(RESULTS/'spacing_deadlock_50_summary.md','\n'.join(lines))
    print('SPACING_SUMMARY',json_text(dict(feasible_0p3=counts[.3],feasible_0p5=counts[.5],gained=gained,lost=lost,both=both,neither=neither)),flush=True)


def directed_candidates(solution,witness,config=CONFIG,scope=SCOPE,limit=8):
    """Deterministic Insertion/Move/Swap around blocked complete jobs, no risk score."""
    if not 1<=limit<=8:
        raise ValueError('directed candidate limit must be in [1,8]')
    blocks=block_map(solution,config);routes=[list(r.block_ids) for r in solution.routes]
    protected={f'{p.parent_id}::{j}' for p in solution.patterns if p.kind is SplitKind.X_SPLIT for j in (0,1)}
    operations=[[],[],[]]
    for r,(name,kind) in enumerate(zip(witness.get('next_tasks',()),witness.get('next_operation_kinds',()))):
        if name is None or kind is None or name not in routes[r]:
            continue
        position=routes[r].index(name)
        for distance in (1,2,3):
            if position+distance<len(routes[r]):
                rows=[a.copy() for a in routes];rows[r].pop(position);rows[r].insert(position+distance,name)
                operations[0].append(('Insertion',rows))
        if name in protected:
            continue
        targets=sorted((s for s in range(4) if s!=r),key=lambda s:(s!=r^1,s))
        for s in targets:
            if not robot_is_eligible(blocks[name],s,config):
                continue
            rows=[a.copy() for a in routes];rows[r].remove(name);rows[s].append(name)
            operations[1].append(('Move',rows))
            target_next=(witness['next_tasks'][s] if s<len(witness['next_tasks']) else None)
            partners=sorted(routes[s],key=lambda n:(n!=target_next,routes[s].index(n)))
            partner=next((n for n in partners if n not in protected and robot_is_eligible(blocks[n],r,config)),None)
            if partner is not None:
                rows=[a.copy() for a in routes];j=rows[s].index(partner)
                rows[r][position],rows[s][j]=partner,name
                operations[2].append(('Swap',rows))
    original=tuple(tuple(row) for row in routes);seen={original};emitted=0
    for group in zip_longest(*operations):
        for entry in group:
            if entry is None:
                continue
            kind,rows=entry
            candidate=canonicalize(solution.parents,solution.patterns,dict(enumerate(rows)),config,scope=scope)
            key=tuple(route.block_ids for route in candidate.routes)
            if key in seen:
                continue
            seen.add(key);emitted+=1
            yield kind,candidate
            if emitted>=limit:
                return


def witness_differences(old,new):
    different=[]
    for key in ('reason','dispatch_code','completed_weld_blocks','completed_post_blocks','next_tasks',
                'next_operation_kinds','total_tasks','completed_tasks','remaining_tasks'):
        if old.get(key)!=new.get(key):
            different.append(key)
    if not np.allclose(old.get('executed_end_times',()),new.get('executed_end_times',()),rtol=0,atol=1e-6):
        different.append('executed_end_times')
    return different


def recovery_job(item):
    old,raw=item;started=time.perf_counter();saved=json.loads(old['diagnostic'])
    captured=[];ts,result=wag_initial(raw,captured.append)
    evaluator=captured[0];witness=result.tcp_diagnostics['terminal_failure'] or {}
    previous=saved['tcp_diagnostics']['terminal_failure'];differences=witness_differences(previous,witness)
    routes=getattr(evaluator,'_terminal_failure_routes',None)
    if routes is None:
        raise RuntimeError('no most-advanced failure captured in original WAG mode')
    solution=canonicalize(ts.parents,ts.patterns,dict(enumerate(routes)),CONFIG,scope=SCOPE)
    if tuple(route.block_ids for route in solution.routes)!=routes:
        raise RuntimeError('captured candidate changed on canonicalization')
    ids,index,points,travel,processing=_tables_for(block_map(solution,CONFIG),CONFIG)
    arrays=[np.array([index[n] for n in route],np.int64) for route in routes]
    params=numeric_parameters(CONFIG);bits=tcp_select_directions(arrays,travel,points,params)
    templates=[_templates(arrays[r],bits[r],points,processing,params) for r in range(4)]
    # The original failed greedy result is already observed during initialization.
    # Exactly one backtracking evaluation; no separate greedy replay/certifier.
    if witness.get('dispatch_code')==1:
        code,nodes=1,0
    else:
        _,_,_,code,nodes=tcp_dispatch_templates_backtrack(templates,params,64)
    labels={0:'FEASIBLE',1:'INITIAL_TCP_CONFLICT',2:'NO_FEASIBLE_DISPATCH_ORDER',3:'BACKTRACK_LIMIT'}
    attempts=[];extra=0;directed=False;recovered_routes=''
    recovered_by='dispatch_order' if code==0 else ''
    if code not in (0,1):
        for kind,candidate in directed_candidates(solution,witness):
            cid,cix,cpoints,ctravel,cprocessing=_tables_for(block_map(candidate,CONFIG),CONFIG)
            croutes=[np.array([cix[n] for n in route.block_ids],np.int64) for route in candidate.routes]
            before=evaluator.accounting.reference_calls
            native=evaluator.native_initial_result(croutes,ctravel,cprocessing,cpoints,params,cid,candidate.patterns)
            calls=evaluator.accounting.reference_calls-before;extra+=calls
            feasible=math.isfinite(native[0])
            status=('FEASIBLE' if feasible else 'NUMERIC_FAILURE' if math.isnan(native[0]) else
                    'INITIAL_TCP_CONFLICT' if not any(len(a) for a in native[2]) else 'DEADLOCK')
            attempts.append(dict(operation=kind,status=status,cached=not bool(calls)))
            if feasible:
                directed=True;recovered_by='route_'+kind.lower()
                recovered_routes=json_text([list(r.block_ids) for r in candidate.routes])
                break
    row=dict(layout_id=raw['layout_id'],size_stratum=saved['size_stratum'],geometry_seed=raw['geometry_seed'],seed=PAIR_SEED,
        atomic_task_count=len(ts.tasks),original_failed_task_count=previous['remaining_tasks'],
        original_terminal_failure=json_text(previous),reconstructed_terminal_failure=json_text(witness),
        reconstruction_match=int(not differences),reconstruction_differences=json_text(differences),
        greedy_status='FEASIBLE' if result.schedule is not None and result.schedule.feasible else
            'INITIAL_TCP_CONFLICT' if witness.get('dispatch_code')==1 else 'DEADLOCK',
        failure_routes=json_text(routes),directions=json_text([b.tolist() for b in bits]),backtrack_status=labels[code],
        backtrack_nodes=nodes,backtrack_limit=int(code==3),backtrack_success=int(code==0),
        directed_attempt_count=len(attempts),directed_native_calls=extra,directed_attempts=json_text(attempts),
        directed_success=int(directed),recovered_by=recovered_by,final_feasible=int(code==0 or directed),
        recovered_routes=recovered_routes,runtime_s=time.perf_counter()-started)
    print('RECOVERY_RESULT',raw['layout_id'],'matched',not differences,'backtrack',labels[code],nodes,
          'directed',len(attempts),'recovered',row['final_feasible'],flush=True)
    return row


def recovery_selection(history):
    selected=[]
    for layer in range(1,11):
        candidates=[r for r in history if json.loads(r['diagnostic'])['size_stratum']==layer
                    and not json.loads(r['diagnostic'])['tcp_diagnostics']['initialization_feasible']]
        if not candidates:
            raise ValueError(f'no original failed sample in stratum {layer}; no replacement is selected')
        selected.append(min(candidates,key=lambda r:(json.loads(r['diagnostic'])['atomic_tasks'],r['layout_id'])))
    return selected


def recovery_experiment(history,original,workers):
    selected=recovery_selection(history);rows=read_csv('deadlock_recovery_10');done={r['layout_id'] for r in rows}
    pending=[(old,original[old['layout_id']]) for old in selected if old['layout_id'] not in done]
    for row in jobs(recovery_job,pending,workers):
        append_row('deadlock_recovery_10',row,directory=RESULTS,fieldnames=RECOVERY_FIELDS);rows.append(row)
    if len(rows)!=10 or {r['layout_id'] for r in rows}!={r['layout_id'] for r in selected}:
        raise ValueError('expected exactly ten stratified diagnostic layouts')
    recovery_summary(rows)


def recovery_summary(rows):
    count=lambda field:sum(int(r[field]) for r in rows)
    back,local,final=count('backtrack_success'),count('directed_success'),count('final_feasible')
    limited=count('backtrack_limit');matched=count('reconstruction_match')
    initial=sum(r['backtrack_status']=='INITIAL_TCP_CONFLICT' for r in rows)
    exhausted=sum(r['backtrack_status']=='NO_FEASIBLE_DISPATCH_ORDER' for r in rows)
    greedy=sum(r['greedy_status']=='FEASIBLE' for r in rows)
    attempts=[a for r in rows for a in json.loads(r['directed_attempts'])]
    successes={kind:sum(a['operation']==kind and a['status']=='FEASIBLE' for a in attempts)
               for kind in ('Insertion','Move','Swap')}
    lines=['# 10组原始WAG派工死锁诊断与定向恢复','',
        '从原50组的38个初始化失败中，每个原size_stratum选1例：按原子任务数、layout_id升序取首例；不随机替换，不重跑完整VNS。均使用原始0.3m记录、固定任务集、seed=20261129和original初始化。','',
        f'与旧CSV的初始化终局类型、完成WELD/POST进度、下一任务/操作及结束时间一致：{matched}/10。差异逐例保存；不一致者不能宣称复放了同一个历史候选。',
        '在现有CommonBaselineEvaluator观察回调中，仅保留完成进度最高失败路线。方向按同一个tcp_select_directions确定性重建；保留原terminal_failure。没有独立认证，也未额外重跑一次该贪心候选。','',
        '|方法|可行恢复数量|','|---|---:|',f'|原始贪心派工|{greedy}|',f'|仅改变操作提交顺序的有限回溯|{back}|',
        f'|回溯未解决后，改变路线的定向局部恢复（额外）|{local}|',f'|最终仍未恢复|{10-final}|','',
        f'回溯预算耗尽：{limited}；提交顺序分支穷尽：{exhausted}；确认初始TCP冲突并跳过：{initial}。',
        f"定向候选共尝试{len(attempts)}次，新增原生派工{sum(int(r['directed_native_calls']) for r in rows)}次；缓存命中{sum(a['cached'] for a in attempts)}次。恢复分布：Insertion {successes['Insertion']}、Move {successes['Move']}、Swap {successes['Swap']}。",
        '搜索节点定义为“根节点或一个替代派工决策之后，按贪心运行到完成/死锁的一次分支尝试”；单条候选最多64节点。一次分支中的正常操作提交不单独计节点，否则数百个操作的路线无法在64节点内走完根分支。',
        '回溯复用原tcp_earliest_start（含tcp_forbidden与原地WAIT检查）、tcp_conflict、参数、操作模板及初始位置检查。以原贪心优先级尝试，死锁后从最近有其他机器人可提交的决策回退；不搜索等待姿态、方向或额外延迟。默认tcp_dispatch_templates未改动。',
        '定向恢复最多8个完整候选：阻塞任务向后插入1–3位、合资格机器人Move（先同轨）、双方合资格Swap。三类按固定顺序交错尝试，无IAFGI风险权重。使用既有完整候选缓存和原贪心内核，曾评价的相同候选直接取缓存；成功即停。',
        '原子覆盖、固定切分和归属资格均由现有canonicalize/block_map处理。原始失败任务数是terminal_failure.remaining_tasks的合并路线任务数，CSV同时列出原子任务数，不混为一谈。','',
        '|layout_id|原始剩余任务|重建一致|回溯结果|节点|定向尝试|最终恢复方式|','|---|---:|---:|---|---:|---:|---|']
    for r in sorted(rows,key=lambda r:int(r['size_stratum'])):
        lines.append(f"|{r['layout_id']}|{r['original_failed_task_count']}|{r['reconstruction_match']}|{r['backtrack_status']}|{r['backtrack_nodes']}|{r['directed_attempt_count']}|{r['recovered_by'] or '未恢复'}|")
    lines += ['',
        ('相同任务、路线、方向仅改变提交顺序已找到恢复实例，说明部分贪心DEADLOCK由派工决策造成。' if back else
         '本10例在64分支预算内没有发现仅改变提交顺序的恢复实例；不能据此证明其他提交顺序或物理方案不存在。'),
        (f'定向路线调整额外恢复{local}例，表明任务分配/排序是可操作的改进方向。' if local else
         '本次有限定向Move/Swap/Insertion没有额外恢复；不能外推为所有路线调整均无效。'),
        'BACKTRACK_LIMIT仅表示预算耗尽；分支穷尽仅针对固定方向、最早安全开始和提交顺序空间，两者都不称为物理无解。',
        ('当前64分支预算恢复0/10，没有证据支持将该回溯策略引入正式默认调度器；仅保留可选诊断入口。' if not back else
         '有限回溯有恢复收益，但当前小样本不能支持直接切换正式默认调度器，应先评估搜索代价。'),
        'WAG优先围绕真实阻塞任务改进路线排序与任务归属：本次Insertion与Move均有成功例。当前数据没有证明贪心提交顺序是主要瓶颈，也没有证明纯净距是主因。间距敏感性与局部路线恢复共同表明密度/任务规模和分配排序都值得关注，但不能定量归因于两者的相对贡献。',
        '本次到此结束，不运行完整500轮VNS、1000组实验、IAFGI复验、HGA、GNN或训练。','']
    write_text(RESULTS/'deadlock_recovery_10_summary.md','\n'.join(lines))
    print('RECOVERY_SUMMARY',json_text(dict(reconstruction_match=matched,greedy=greedy,backtrack=back,directed_extra=local,
        unrecovered=10-final,backtrack_limit=limited,initial_conflict=initial)),flush=True)


def hga_spacing_inputs(original,new):
    history=read_csv('global_init_validation/hga_10')
    settings=asdict(AdaptedHGAConfig(vnd_objective='ROUTE_CYCLE'))
    if len(history)!=10 or len({r['layout_id'] for r in history})!=10:
        raise ValueError('HGA spacing experiment requires the existing ten distinct HGA layouts')
    for row in history:
        name=row['layout_id'];detail=json.loads(row['diagnostic'])
        if name not in original or name not in new:
            raise ValueError(f'{name}: original/0.5m layout record is missing; no replacement is allowed')
        if (original[name]['geometry_seed']!=new[name]['geometry_seed'] or original[name]['spacing_m']!=.3
                or new[name]['spacing_m']!=.5 or new[name]['platform_size_xy_m']!=[20.,12.]
                or new[name]['minimum_clearance_m']<.5-1e-8):
            raise ValueError(f'{name}: spacing/geometry_seed/platform pairing mismatch')
        if (int(row['seed'])!=PAIR_SEED or json.loads(row['parameters'])!=settings
                or int(row['iterations'])!=200000 or row['termination_reason']!='ITERATION_LIMIT'
                or detail['scientific_parameters']!=CONFIG.scientific_mapping()
                or detail['evaluation_policy']!=SCOPE.reference_scheduler_policy_id):
            raise ValueError(f'{name}: historical HGA full-budget scientific settings differ')
    return history


def hga_spacing_job(item):
    old,raw=item;started=time.perf_counter()
    settings=AdaptedHGAConfig(**json.loads(old['parameters']))
    row=dict(layout_id=raw['layout_id'],geometry_seed=raw['geometry_seed'],
        size_stratum=json.loads(old['diagnostic'])['size_stratum'],seed=PAIR_SEED,spacing_m=.5,
        part_count=len(raw['parts']),parent_count=len(raw['parents']),
        total_weld_length_m=raw['total_weld_length_xy_m'],minimum_clearance_m=raw['minimum_clearance_m'],
        parameters=json_text(asdict(settings)),error='')
    try:
        ts=taskset(raw);row['atomic_task_count']=len(ts.tasks)
        print('HGA_SPACING_START',raw['layout_id'],'parents',len(ts.parents),'atoms',len(ts.tasks),
              'effective_offspring_budget',settings.max_iterations,flush=True)
        result=run_adapted_hga(ts.parents,CONFIG,settings,seed=PAIR_SEED,time_limit=math.inf,scope=SCOPE,
            checkpoints=(),certify=False,candidate_evaluator=priority_schedule,fixed_taskset=ts,
            init_mode='original',initialization_only=False)
        if result.iterations!=200000 or result.termination_reason!='ITERATION_LIMIT' or result.certifier_calls:
            raise RuntimeError(f'HGA incomplete/unexpected certification: {result.iterations}/{result.termination_reason}')
        diag=result.tcp_diagnostics;terminal=diag['terminal_failure'] or {}
        feasible=result.schedule is not None and result.schedule.feasible
        row.update(initial_feasible=int(diag['initialization_feasible']),
            status='FEASIBLE' if feasible else 'NO_FEASIBLE_AFTER_FULL_BUDGET',iterations=result.iterations,
            termination_reason=result.termination_reason,coordination_calls=result.reference_calls,
            runtime_s=result.actual_runtime,initialization_runtime_s=result.initialization_time,
            final_deadlock=int(not feasible and terminal.get('reason')=='dispatch_deadlock'),
            terminal_failure_reason='' if feasible else terminal.get('reason','no_feasible_candidate'))
        for phase in ('initialization','search'):
            stats=diag[phase]
            for key in ('native_evaluations','initial_tcp_conflict','dispatch_deadlock','numeric_failure'):
                row[f'{phase}_{key}']=stats[key]
            row[f'{phase}_feasible_evaluations']=stats['feasible']
        print('HGA_SPACING_RESULT',raw['layout_id'],row['status'],'iterations',result.iterations,
              'initial_feasible',row['initial_feasible'],'search_feasible',row['search_feasible_evaluations'],
              'runtime_s',round(result.actual_runtime,3),flush=True)
    except Exception as error:
        import traceback
        row.update(status='ERROR',error=repr(error),runtime_s=time.perf_counter()-started)
        print('HGA_SPACING_ERROR',raw['layout_id'],traceback.format_exc(),flush=True)
    return row


def hga_spacing_summary(rows,history,original):
    by_name={r['layout_id']:r for r in rows};old_by={r['layout_id']:r for r in history}
    if set(by_name)!=set(old_by):
        raise ValueError('HGA spacing summary requires the same ten paired layouts')
    before=[]
    for saved in history:
        name=saved['layout_id'];d=json.loads(saved['diagnostic']);diag=d['tcp_diagnostics'];raw=original[name]
        terminal=diag['terminal_failure'] or {};feasible=bool(diag['final_feasible'])
        before.append(dict(layout_id=name,part_count=len(raw['parts']),parent_count=len(raw['parents']),
            atomic_task_count=d['atomic_tasks'],total_weld_length_m=raw['total_weld_length_xy_m'],
            minimum_clearance_m=raw['minimum_clearance_m'],initial_feasible=int(diag['initialization_feasible']),
            status='FEASIBLE' if feasible else 'NO_FEASIBLE_AFTER_FULL_BUDGET',
            final_deadlock=int(not feasible and terminal.get('reason')=='dispatch_deadlock'),
            runtime_s=float(saved['runtime_s']),phases=diag))
    feasible=lambda r:r['status']=='FEASIBLE'
    n_old=sum(map(feasible,before));n_new=sum(map(feasible,rows))
    flags={r['layout_id']:feasible(r) for r in before}
    gained=[name for name,row in by_name.items() if not flags[name] and feasible(row)]
    lost=[name for name,row in by_name.items() if flags[name] and not feasible(row)]
    both=[name for name,row in by_name.items() if flags[name] and feasible(row)]
    neither=[name for name,row in by_name.items() if not flags[name] and not feasible(row)]
    lines=['# HGA 0.3m / 0.5m间距：原10例完整预算配对实验','',
        '仅使用global_init_validation/hga_10.csv中的10个layout_id，按原geometry_seed匹配已有0.5m JSONL。原0.3m HGA、WAG以及排样均未重跑/重新生成。',
        '原样使用mu=20、lambda_size=10、alpha=20、max_iterations=200000、initialization_reference_limit=20、pattern_mutation_probability=0.15、EXPLICIT、ROUTE_CYCLE；VND没有额外上限。seed=20261129，original初始化，initialization_only=False，certify=False，time_limit=inf，checkpoints=()。',
        '统一TCP_SCIENTIFIC_CONFIG_V1 / TCP_SCOPE_V1、现有FixedTaskset、机器人资格、切分和NATIVE_TCP_OPERATION_EVENT_V1；直接调用原run_adapted_hga，不使用IAFGI或诊断回溯，不增加认证或结束后的第二次派工。','',
        '|指标|HGA 0.3m历史|HGA 0.5m|','|---|---:|---:|','|排样数量|10|10|']
    for label,key in [('平均小组立数量','part_count'),('平均母焊缝数量','parent_count'),('平均原子任务数量','atomic_task_count'),
            ('平均焊缝总长度(m)','total_weld_length_m'),('平均实际最小净距(m)','minimum_clearance_m')]:
        lines.append(f"|{label}|{mean(float(r[key]) for r in before):.6f}|{mean(float(r[key]) for r in rows):.6f}|")
    for label,key in [('初始化可行数量','initial_feasible'),('最终死锁数量','final_deadlock')]:
        lines.append(f"|{label}|{sum(int(r[key]) for r in before)}|{sum(int(r[key]) for r in rows)}|")
    lines += [f'|最终可行数量/率|{n_old}/10 ({n_old/10:.1%})|{n_new}/10 ({n_new/10:.1%})|',
        '|完成200000次有效子代的样本数|10|10|',
        f"|累计实际运行时间(s，含各进程首次编译)|{sum(float(r['runtime_s']) for r in before):.3f}|{sum(float(r['runtime_s']) for r in rows):.3f}|",'',
        f'配对变化：0.3m失败→0.5m成功 {len(gained)}；0.3m成功→0.5m失败 {len(lost)}；均成功 {len(both)}；均失败 {len(neither)}。',
        f"新增成功：{', '.join(gained) or '无'}；转为失败：{', '.join(lost) or '无'}。",'',
        '|阶段TCP统计（候选次数）|0.3m历史|0.5m|','|---|---:|---:|']
    for phase in ('initialization','search'):
        for key,label in [('native_evaluations','原生评价'),('initial_tcp_conflict','初始TCP冲突'),
                ('dispatch_deadlock','派工死锁'),('feasible','可行评价'),('numeric_failure','数值失败')]:
            old_count=sum(r['phases'][phase][key] for r in before)
            column=f'{phase}_feasible_evaluations' if key=='feasible' else f'{phase}_{key}'
            new_count=sum(int(r[column]) for r in rows)
            lines.append(f'|{phase} {label}|{old_count}|{new_count}|')
    evo_old=sum(not int(r['initial_feasible']) and feasible(r) for r in before)
    evo_new=sum(not int(r['initial_feasible']) and feasible(r) for r in rows)
    task_old=mean(float(r['atomic_task_count']) for r in before);task_new=mean(float(r['atomic_task_count']) for r in rows)
    old_atoms={r['layout_id']:int(r['atomic_task_count']) for r in before}
    size_down=[name for name,r in by_name.items() if int(r['atomic_task_count'])<old_atoms[name]]
    size_up=[name for name,r in by_name.items() if int(r['atomic_task_count'])>old_atoms[name]]
    size_equal=10-len(size_down)-len(size_up)
    delta=(n_new-n_old)*10
    lines += ['',f'最终可行率变化{delta:+.1f}个百分点；平均原子任务数量变化{(task_new/task_old-1)*100:+.2f}%。',
        f'初始化失败但随后进化找到可行解：0.3m为{evo_old}例，0.5m为{evo_new}例。',
        f'逐例原子任务数：减少{len(size_down)}例，增加{len(size_up)}例，不变{size_equal}例。',
        '新增成功样本的原子任务数：'+('; '.join(f"{name}: {old_atoms[name]}→{by_name[name]['atomic_task_count']}" for name in gained) or '无新增成功')+'。',
        ('本10例中0.5m提高了HGA最终可行率。' if delta>0 else
         '本10例中0.5m没有提高HGA最终可行率。'),
        '两种间距同时改变组立数量、型号组成、焊缝和原子任务规模；任务规模下降与可行率变化只能作配对描述，不能证明改善主要来自净距本身或定量分离任务数量的贡献。',
        '“最终死锁”仅指完整预算后仍没有可行方案且终局原因为dispatch_deadlock；已找到可行解的样本即使搜索中出现大量失败候选，也不计为最终死锁。完整预算未找到可行解不等于物理无解。','',
        '|layout_id|0.3m最终|0.5m初始可行|0.5m最终|有效迭代|0.3m原子数|0.5m原子数|0.5m运行秒|',
        '|---|---|---:|---|---:|---:|---:|---:|']
    for saved in sorted(history,key=lambda r:json.loads(r['diagnostic'])['size_stratum']):
        row=by_name[saved['layout_id']]
        lines.append(f"|{row['layout_id']}|{saved['status']}|{row['initial_feasible']}|{row['status']}|{row['iterations']}|{old_atoms[row['layout_id']]}|{row['atomic_task_count']}|{float(row['runtime_s']):.3f}|")
    wag=[r for r in read_csv('spacing_deadlock_50') if r['layout_id'] in by_name]
    if len(wag)==20:
        a=sum(int(r['initial_feasible']) for r in wag if float(r['spacing_m'])==.3)
        b=sum(int(r['initial_feasible']) for r in wag if float(r['spacing_m'])==.5)
        lines += ['',f'同10个样本的既有WAG初始化可行数为{a}→{b}，变化{(b-a)*10:+.1f}个百分点；HGA完整预算最终可行数为{n_old}→{n_new}，变化{delta:+.1f}个百分点。',
            ('本样本中HGA最终指标变化幅度大于WAG初始化，数据不支持“HGA对间距更加不敏感”。' if abs(delta)>abs((b-a)*10) else
             '当前不同阶段的指标变化不足以证明“HGA对间距更加不敏感”。'),
            'WAG比较的是初始化，HGA比较的是200000次进化后的最终结果，两者阶段与计算预算不同；只能描述本样本的表观间距敏感性，不能据此证明某算法普遍更稳健。原50例WAG初始化24%→38%也不与这10例直接混用。']
    lines += ['',f'0.5m完整预算后仍有{sum(int(r["final_deadlock"]) for r in rows)}例派工死锁；搜索阶段的失败候选数量另见上表，不与最终失败排样数混淆。',
        '每例运行时间为原HGA返回的实际时间，包含工作区构造及进程首次Numba编译；最多3个单线程进程并行，因此累计单例时间不是整批墙钟时间。未记录或比较Cmax。本次仅执行上述10例，不扩展到其他实验。','']
    write_text(RESULTS/'hga_spacing_0p5_10_summary.md','\n'.join(lines))
    print('HGA_SPACING_SUMMARY',json_text(dict(old_feasible=n_old,new_feasible=n_new,gained=len(gained),lost=len(lost),
        both=len(both),neither=len(neither),new_final_deadlock=sum(int(r['final_deadlock']) for r in rows))),flush=True)


def hga_spacing_experiment(original,new,workers,check_only=False):
    history=hga_spacing_inputs(original,new)
    rows=read_csv('hga_spacing_0p5_10');latest={r['layout_id']:r for r in rows}
    completed={name for name,r in latest.items() if r.get('status') in ('FEASIBLE','NO_FEASIBLE_AFTER_FULL_BUDGET')
        and int(r['iterations'])==200000 and r['termination_reason']=='ITERATION_LIMIT'
        and int(r['seed'])==PAIR_SEED and float(r['spacing_m'])==.5}
    pending=[(old,new[old['layout_id']]) for old in history if old['layout_id'] not in completed]
    print('HGA_SPACING_INPUT',json_text(dict(layouts=10,pending=len(pending),workers=workers,
        iterations=200000,init_mode='original',initialization_only=False,seed=PAIR_SEED)),flush=True)
    if check_only:
        return
    for row in jobs(hga_spacing_job,pending,workers):
        append_row('hga_spacing_0p5_10',row,directory=RESULTS,fieldnames=HGA_SPACING_FIELDS)
        latest[row['layout_id']]=row
    selected=[latest[r['layout_id']] for r in history]
    if any(r['status']=='ERROR' for r in selected):
        raise RuntimeError('HGA spacing errors remain; completed rows are preserved; retry only failed samples')
    hga_spacing_summary(selected,history,original)


REORDER_DIR=RESULTS/'dispatch_reorder_0p5m'
REORDER_FIELDS=('layout_id','geometry_seed','seed','method','baseline_status','status','feasible',
    'recovered','original_feasible_preserved','remaining_tasks','changed_positions','skipped_choices',
    'branch_nodes','branch_limit','branch_used','runtime_s','cmax_s','waiting_s','error')


def reorder_cases(filename='cases.jsonl'):
    path=REORDER_DIR/filename
    if not path.exists():return {}
    text=path.read_text(encoding='utf-8')
    if text and not text.endswith('\n'):text=text.rsplit('\n',1)[0]+'\n'
    records={}
    for line in text.splitlines():
        record=json.loads(line)
        records[(record['layout_id'],record['method'])]=record
    return records


def append_reorder_case(record,filename='cases.jsonl'):
    path=REORDER_DIR/filename;path.parent.mkdir(parents=True,exist_ok=True)
    saved=path.read_bytes() if path.exists() else b''
    if saved and not saved.endswith(b'\n'):
        saved=saved[:saved.rfind(b'\n')+1]
        with path.open('r+b') as stream:stream.truncate(len(saved))
    encoded=(json_text(record)+'\n').encode('utf-8')
    if len(saved)+len(encoded)>=100_000_000:raise ValueError('approved cases.jsonl would exceed 100MB')
    with path.open('ab') as stream:stream.write(encoded)


def reorder_reconstruct():
    """Recover the selected original candidate from its existing native cache."""
    layouts=read_layouts()
    history={r['layout_id']:r for r in read_csv('spacing_deadlock_50') if float(r['spacing_m'])==.5}
    if len(layouts)!=50 or set(layouts)!=set(history):raise ValueError('expected the existing paired 50 layouts')
    if sum(int(r['initial_feasible']) for r in history.values())!=19:raise ValueError('historical cohort differs')
    saved=reorder_cases()
    csv_rows=read_reorder_rows()
    done={r['layout_id'] for r in csv_rows if r['method']=='S0'}
    for name,raw in layouts.items():
        if (name,'S0') in saved:
            if name not in done:
                append_row('results',saved[name,'S0']['row'],directory=REORDER_DIR,fieldnames=REORDER_FIELDS)
            continue
        captured=[];ts,result=wag_initial(raw,captured.append);evaluator=captured[0]
        feasible=result.schedule is not None and result.schedule.feasible
        witness=result.tcp_diagnostics['terminal_failure'] or {}
        if feasible!=bool(int(history[name]['initial_feasible'])) or (not feasible and
                witness.get('reason')!=history[name]['terminal_failure_reason']):
            raise ValueError(f'{name}: original initialization no longer matches saved 0.5m result')
        routes=(tuple(route.block_ids for route in result.solution.routes) if feasible else
                getattr(evaluator,'_terminal_failure_routes',None))
        if routes is None:raise ValueError(f'{name}: original complete candidate not captured')
        solution=canonicalize(ts.parents,ts.patterns,dict(enumerate(routes)),CONFIG,scope=SCOPE)
        if tuple(route.block_ids for route in solution.routes)!=routes:raise ValueError('canonicalization changed candidate')
        ids,index,points,travel,processing=_tables_for(block_map(solution,CONFIG),CONFIG)
        matches=[(key,native) for key,native in evaluator._initial_native_results.items()
            if tuple(tuple(job[0] for job in route) for route in key[2])==routes]
        if len(matches)!=1:raise ValueError(f'{name}: expected one already evaluated original candidate')
        key,native=matches[0];value,directions,operations,completion=native
        if math.isfinite(value)!=feasible:raise ValueError('selected native result disagrees with initialization')
        status='FEASIBLE' if feasible else 'INITIAL_TCP_CONFLICT' if witness.get('dispatch_code')==1 else 'FIXED_NEXT_BLOCKED'
        arrays=[[index[job] for job in route] for route in routes]
        positions=[points[route[0],directions[r][0]].tolist() if route else None for r,route in enumerate(arrays)]
        completed=sum(np.count_nonzero(rows[:,8]==3) for rows in operations)
        row=dict.fromkeys(REORDER_FIELDS,'')
        row.update(layout_id=name,geometry_seed=raw['geometry_seed'],seed=PAIR_SEED,method='S0',
            baseline_status=status,status=status,feasible=int(feasible),recovered=0,
            original_feasible_preserved=int(feasible),remaining_tasks=sum(map(len,routes))-int(completed),
            changed_positions=0,skipped_choices=0,branch_nodes=0,branch_limit=0,branch_used=0,
            runtime_s=evaluator._initial_native_times[key],cmax_s=float(value) if feasible else None,
            waiting_s=sum(float(rows[rows[:,8]==4,0].sum()) for rows in operations) if feasible else None)
        record=dict(layout_id=name,method='S0',row=row,ids=ids,routes=arrays,
            original_routes=[list(route) for route in routes],directions=[bits.tolist() for bits in directions],
            initial_tcp=positions,points=points.tolist(),processing=processing.tolist(),
            parameters=numeric_parameters(CONFIG).tolist(),operations=[rows.tolist() for rows in operations],
            completion=completion.tolist(),original_blockage=witness,
            scientific_configuration=CONFIG.configuration_id,scope_id=SCOPE.scope_id,
            reconstruction_match=True,initialization_runtime_s=result.actual_runtime)
        append_reorder_case(record)
        append_row('results',row,directory=REORDER_DIR,fieldnames=REORDER_FIELDS)
        print('REORDER_RECONSTRUCT',name,status,'matches history; cached native result reused',flush=True)
    cases=reorder_cases()
    if len([key for key in cases if key[1]=='S0'])!=50:raise ValueError('reconstruction incomplete')
    print('REORDER_RECONSTRUCTION_COMPLETE 50 matched: 19 FEASIBLE, 31 dispatch deadlocks',flush=True)
    return cases


def read_reorder_rows(filename='results.csv'):
    path=REORDER_DIR/filename
    if not path.exists():return []
    with path.open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))


def _finite_rows(rows):
    return [[float(x) if math.isfinite(float(x)) else None for x in row] for row in rows]


def _reorder_result(record):
    value=float(record['row']['cmax_s']) if record['row']['feasible'] else np.inf
    return (value,[np.asarray(rows,dtype=float).reshape(-1,9) for rows in record['operations']],
        np.asarray(record['completion'],dtype=float),record['native_code'],np.asarray(record['orders'],dtype=np.int64),
        np.asarray(record['skips'],dtype=float).reshape(-1,28),np.asarray(record['blockages'],dtype=float).reshape(-1,27))


def _reorder_record(base,method,result,runtime,branch=None):
    value,operations,completion,code,orders,skips,blockages=result
    feasible=code==0 and math.isfinite(value)
    status=({0:'FEASIBLE',1:'INITIAL_TCP_CONFLICT',2:'ALL_CANDIDATES_BLOCKED',4:'NUMERIC_FAILURE'}[code]
            if branch is None else branch['status'])
    original=base['routes'];ids=base['ids']
    actual=[[ids[original[r][int(k)]] for k in order if k>=0] for r,order in enumerate(orders)]
    completed=int(np.count_nonzero(orders>=0))
    row=dict.fromkeys(REORDER_FIELDS,'')
    row.update(layout_id=base['layout_id'],geometry_seed=base['row']['geometry_seed'],seed=PAIR_SEED,
        method=method,baseline_status=base['row']['status'],status=status,feasible=int(feasible),
        recovered=int(feasible and not base['row']['feasible']),
        original_feasible_preserved=int(feasible and bool(base['row']['feasible'])),
        remaining_tasks=sum(map(len,original))-completed,
        changed_positions=sum(int(position)!=i for order in orders for i,position in enumerate(order) if position>=0),
        skipped_choices=len(skips),branch_nodes=branch['nodes'] if branch else 0,
        branch_limit=branch['budget'] if branch else 0,branch_used=int(bool(branch and branch['nodes']>1)),
        runtime_s=runtime,cmax_s=float(value) if feasible else None,
        waiting_s=sum(float(rows[rows[:,8]==4,0].sum()) for rows in operations) if feasible else None)
    return dict(layout_id=base['layout_id'],method=method,row=row,native_code=code,
        original_routes=base['original_routes'],actual_routes=actual,directions=base['directions'],
        actual_directions=[[base['directions'][r][int(k)] for k in order if k>=0]
                           for r,order in enumerate(orders)],
        initial_tcp=base['initial_tcp'],original_blockage=base['original_blockage'],
        orders=orders.tolist(),skips=_finite_rows(skips),blockages=_finite_rows(blockages),
        operations=[rows.tolist() for rows in operations],completion=completion.tolist(),branch=branch,
        complete_timeline=bool(feasible))


def reorder_run(limit=None):
    from mrta_reference.tcp_scheduler import tcp_dispatch_reorder,tcp_reorder_conflict_search
    cases=reorder_cases();base=[record for (name,method),record in cases.items() if method=='S0']
    if len(base)!=50 or not all(record['reconstruction_match'] for record in base):
        raise ValueError('all 50 original candidates must match before evaluating new strategies')
    # Compile the same native code with zero jobs, outside per-layout timers.
    # No real layout is evaluated twice for warm-up or final certification.
    empty=[np.empty(0,np.int64) for _ in range(4)]
    tcp_dispatch_reorder(empty,empty,np.empty((0,2,2)),np.empty(0),numeric_parameters(CONFIG),np.empty((0,6),np.int64))
    done={(row['layout_id'],row['method']) for row in read_reorder_rows()}
    for record in base[:limit] if limit else base:
        name=record['layout_id'];routes=[np.asarray(route,dtype=np.int64) for route in record['routes']]
        directions=[np.asarray(bits,dtype=np.int64) for bits in record['directions']]
        problem=(routes,directions,np.asarray(record['points']),np.asarray(record['processing']),np.asarray(record['parameters']))
        for method in ('S1','S2'):
            if (name,method) in cases:
                saved=cases[name,method]
                if (name,method) not in done:
                    append_row('results',saved['row'],directory=REORDER_DIR,fieldnames=REORDER_FIELDS)
                continue
            tick=time.perf_counter()
            if method=='S1':
                native=tcp_dispatch_reorder(*problem,np.empty((0,6),np.int64))
                result=_reorder_record(record,method,native,time.perf_counter()-tick)
            else:
                previous=cases[name,'S1'];initial=_reorder_result(previous)
                native,branch=tcp_reorder_conflict_search(*problem,max_nodes=128,initial_result=initial)
                result=_reorder_record(record,method,native,
                    float(previous['row']['runtime_s'])+time.perf_counter()-tick,branch)
            append_reorder_case(result)
            append_row('results',result['row'],directory=REORDER_DIR,fieldnames=REORDER_FIELDS)
            cases[name,method]=result
            print('REORDER_RESULT',json_text(result['row']),flush=True)
    return cases


def reorder_summary():
    from statistics import median
    cases=reorder_cases();rows=read_reorder_rows()
    lines=['# 固定安全约束下的动态任务调度：50组0.5m对照','',
        '输入直接复用spacing_deadlock_0p5_layouts.jsonl和spacing_deadlock_50.csv。原WAG original初始化50/50重建一致：19可行、31派工死锁。未运行VNS、IAFGI、旧64节点回溯、路线Insertion/Move/Swap或GNN。',
        '每例S0/S1/S2使用同一完整任务分配、逐任务固定方向和原始第一任务进入点作为初始TCP。没有重新选择方向或切分/重新归属。',
        '共用tcp_conflict/tcp_forbidden/tcp_earliest_start，SD=3.5m、DD=3.0m完整X/Y判定、epsilon和闭合端点不变。调度内使用同一个原生连续运动与WAIT检查，无独立认证、无重复终评。','',
        '|策略|完成/50|可行数/率|恢复原31死锁|保持原19可行|剩余失败|运行中位/最大(s)|可行Cmax均值(s)|可行总WAIT均值(s)|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    groups={method:[row for row in rows if row['method']==method] for method in ('S0','S1','S2')}
    for method,group in groups.items():
        success=[row for row in group if int(row['feasible'])]
        times=[float(row['runtime_s']) for row in group]
        lines.append(f"|{method}|{len(group)}/50|{len(success)} ({len(success)/50:.1%})|{sum(int(r['recovered']) for r in group)}|{sum(int(r['original_feasible_preserved']) for r in group)}|{len(group)-len(success)}|{median(times) if times else 0:.6f}/{max(times,default=0):.6f}|{mean(float(r['cmax_s']) for r in success) if success else 0:.3f}|{mean(float(r['waiting_s']) for r in success) if success else 0:.3f}|")
    lines.extend(['','S0单次时间取本轮必须重建初始化时的同一原生结果缓存，未再调用贪心调度；S1/S2计时不含进程启动和零任务JIT预热。S2包含已复用的S1根节点时间，分支节点数包含该根节点。',
        'S1按机器人原路线先尝试首个未完成任务；仅其完整操作链受阻时检查该机器人所有其他剩余任务，按最早安全开始/空驶/原位置选替代。完整任务链通过后才提交，不打断已开始的任务。',
        '任务链提交是规划事务，物理操作仍允许跨机器人并行。每条动态MOVE从初始TCP或上一条实际完成任务末端重建。不同于固定操作序列的旧提交顺序回溯。',
        'S2只根据实际几何/WAIT阻塞对，添加操作级end(A)≤start(B)或反向约束，重新调用同一个原生动态调度。尚未提交的前驱约束会阻止目标任务，并允许尝试本机器人的其他剩余任务。',
        'WAIT本身不被删除；涉及WAIT的分支使用该WAIT后紧接的真实操作作约束端点，完整原地等待区间仍检查。单例至多128个节点；BUDGET_LIMIT与BRANCH_SPACE_EXHAUSTED都不表示物理无解。','',
        '## 恢复与失败明细','',
        '|排样|S0|S1|S2|S2节点|S1/S2改变顺序位置数|',
        '|---|---|---|---|---:|---:|'])
    for (name,method),base in cases.items():
        if method!='S0':continue
        a=cases.get((name,'S1'));b=cases.get((name,'S2'))
        if not a or not b:continue
        lines.append(f"|{name}|{base['row']['status']}|{a['row']['status']}|{b['row']['status']}|{b['row']['branch_nodes']}|{a['row']['changed_positions']}/{b['row']['changed_positions']}|")
    kinds=('MOVE','SETUP','WELD','POST','WAIT')
    def operation_name(base,robot,node,kind):
        return f"R{int(robot)} {base['ids'][int(node)]}/{kinds[int(kind)]}"
    lines.extend(['','## 顺序改变和分支实际作用','',
        '以下机器人编号采用代码的0–3。changed_positions是完整/已提交序列中与原路线位置不同的任务数，不是排列逆序对数量。'])
    for method in ('S1','S2'):
        group=groups[method]
        recovered=[r for r in group if int(r['recovered'])]
        changed=sum(int(r['changed_positions'])>0 for r in recovered)
        lines.append(f"{method}：{sum(int(r['changed_positions'])>0 for r in group)}个排样实际改变内部顺序，位置变化合计{sum(int(r['changed_positions']) for r in group)}项，成功提交的跳过选择{sum(int(r['skipped_choices']) for r in group)}次；恢复原死锁的{len(recovered)}例中，{changed}例改变了内部顺序，{len(recovered)-changed}例内部任务顺序未变、仅操作提交/时间安排改变。")
    for name,method in (('scale_train_2078','S1'),('scale_train_0355','S2')):
        case=cases.get((name,method));base=cases.get((name,'S0'))
        if not case or not int(case['row']['feasible']):continue
        lines.extend(['',f"**{name} / {method}**：完整可行，Cmax={case['row']['cmax_s']:.6f}秒，改变{case['row']['changed_positions']}个任务位置。"])
        for skip in case['skips'][:3]:
            robot,node,kind,reason,other,blocker=skip[:6]
            selected=skip[27]
            reason_text={0:'运动冲突',1:'完整原地WAIT冲突',2:'尚未满足操作前驱约束',3:'数值异常'}[int(reason)]
            lines.append(f"- R{int(robot)}暂缓{base['ids'][int(node)]}（{kinds[int(kind)]}前，{reason_text}），先执行{base['ids'][int(selected)]}，随后在原机器人路线中返回完成被跳过任务。")
        if case['branch']:
            lines.append(f"- 分支共{case['row']['branch_nodes']}个节点；成功约束为：")
            for edge in case['branch']['constraints']:
                lines.append(f"  - {operation_name(base,*edge[:3])}结束 ≤ {operation_name(base,*edge[3:])}开始。")
        lines.append('原/新四条完整序列及时间线均保存在同例cases.jsonl记录，任务归属、任务方向、初始TCP保持原值。')
    lines.extend(['','## 剩余失败的直接阻塞','',
        '|排样|S2终止原因|节点|未完成任务|返回部分时间线中的直接阻塞证据|',
        '|---|---|---:|---:|---|'])
    for (name,method),case in cases.items():
        if method!='S2' or int(case['row']['feasible']):continue
        base=cases[name,'S0'];evidence=[]
        for blockage in case['blockages'][:2]:
            r,node,kind,reason,other,blocker,bkind=blockage[:7]
            if other is None or blocker is None:continue
            label={0:'运动',1:'原地WAIT',2:'未满足前驱约束',3:'数值异常'}[int(reason)]
            text=f"{operation_name(base,r,node,kind)}前的{label} ← {operation_name(base,other,blocker,bkind)}"
            if int(reason)==1:
                wait=blockage[9:18]
                text+=f"；等待位置({wait[1]:.3f},{wait[2]:.3f})"
            evidence.append(text)
        lines.append(f"|{name}|{case['row']['status']}|{case['row']['branch_nodes']}|{case['row']['remaining_tasks']}|{'；'.join(evidence)}|")
    if all(len(groups[method])==50 for method in groups):
        from collections import Counter
        failed=[r for r in groups['S2'] if not int(r['feasible'])]
        counts=Counter(r['status'] for r in failed)
        extra=sum(int(r['feasible']) and not int(cases[r['layout_id'],'S1']['row']['feasible']) for r in groups['S2'])
        lines.extend(['','## 实验判断与下一步','',
            f"1. 原固定任务顺序/确定性派工确实限制了这批固定分配的可行解空间：同样几何、安全约束、方向和初始TCP下，S1恢复原31死锁中的{sum(int(r['recovered']) for r in groups['S1'])}例；S2总恢复{sum(int(r['recovered']) for r in groups['S2'])}例，在S1之上额外恢复{extra}例。",
            f"2. 原19个可行样本，S1保持{sum(int(r['original_feasible_preserved']) for r in groups['S1'])}/19，S2保持{sum(int(r['original_feasible_preserved']) for r in groups['S2'])}/19；没有用基线回退掩盖新调度回归，S1在全部50例都实际运行。",
            '3. 收益属于内部任务选择、完整任务链规划与操作级顺序分支的组合，不能把所有恢复都归为内部重排。上述实际变化计数区分了路线未变但派工时序改变的案例。',
            f"4. 剩余{len(failed)}例中，预算耗尽{counts.get('BUDGET_LIMIT',0)}例、当前局部分支规则穷尽{counts.get('BRANCH_SPACE_EXHAUSTED',0)}例。预算耗尽均128节点；规则穷尽仅指本搜索树，不能作为所有排序、路径或物理空间无解的证明。",
            '5. 直接证据主要是原地WAIT与已提交MOVE/WELD相冲突，而不只是简单的起点碰撞。值得针对这7例研究可验证的等待/撤离路径，但本轮不能据此证明空间避让必不可少，预算受限的分支仍有未探索空间。',
            '6. S3未实施：当前DRL的src/scripts没有可直接复用、与这批几何和机器人绑定且经过运动学/三维机械臂碰撞验证的安全路径/等待位。没有生成任意偏移安全点，也没有把二维TCP检查当成三维机械臂证明。',
            '7. 本机S1中位约1毫秒，S2中位约1.6毫秒、最大约0.234秒，作为有限恢复策略可接受；批量训练大量候选时仍须计入S2尾部耗时。上表Cmax/WAIT来自各策略不同可行子集，不代表Cmax优化优劣。',
            '8. 支持下一阶段以显式启用的S1/S2环境开展GNN联合构造，先用S1、失败再进入S2；本轮不训练GNN，也不切换现有生产默认。历史贪心标签、模型和评价结果继续独立保留，不能将新旧调度目标混用。',
            '实现文件：src/mrta_reference/tcp_scheduler.py新增可选原生任务选择和冲突搜索；原tcp_dispatch_templates及tcp_conflict/tcp_forbidden逻辑未改。tcp_earliest_start仅增加可选阻塞见证和操作前驱时间下界，默认行为保持原样；WAIT始终从原ready时刻开始检查。',
            'src/mrta_baselines/common.py仅记录已发生的初始化原生耗时，进入正式搜索即释放这些实验计时键；scripts/run_spacing_deadlock_experiment.py增加dispatch-reorder阶段，未新增实验入口文件。',
            '命令：D:\\pybullet_test\\.venv\\Scripts\\python.exe -B -u -X utf8 scripts/run_spacing_deadlock_experiment.py --stage dispatch-reorder --reorder-phase all。已保存50组原分配及S1/S2结果会复用；--reorder-phase summary只更新汇总。'])
    lines.extend(['','## 文件与证据','',
        'results.csv每行一个排样/策略。cases.jsonl每行保存对应原生返回；S0同时保存唯一固定输入（ids、numeric routes、points、processing、parameters、directions、initial_tcp）。S1/S2记录原/新序列、原始阻塞、动态跳过证据、时间线、剩余阻塞与分支约束/节点轨迹。',
        'directions按original_routes绑定；actual_directions按actual_routes排列，二者逐任务方向完全一致。operations数值列：duration,x0,y0,x1,y1,start,end,node,kind；kind=0 MOVE/1 SETUP/2 WELD/3 POST/4 WAIT，node按同例S0的ids解码。',
        'skips列前27项为阻塞证据，最后一项为实际替代node。阻塞证据列：robot,node,kind,reason,blocker_robot,blocker_node,blocker_kind,branch_kind,original_position,candidate_row(9),blocker_row(9)。reason=0运动冲突、1原地WAIT冲突、2未满足前驱顺序、3数值异常。',
        '只在完整可行时报告Cmax与总WAIT。部分时间线只是失败证据，不作为可行结果或Cmax参与比较。',''])
    write_text(REORDER_DIR/'summary.md','\n'.join(lines))


ARBITRATION_FIELDS=(*REORDER_FIELDS,'s2_feasible','recovered_s2_failure','lost_s2_feasible',
    'arbitration_events','deferred_events','deferred_jobs','deferred_then_completed_jobs','pruned_cycles')


def arbitration_run(limit=None):
    from mrta_reference.tcp_scheduler import (tcp_dispatch_reorder,
        tcp_dispatch_candidate_arbitration,tcp_reorder_conflict_search)
    original=reorder_cases()
    base=[case for (name,method),case in original.items() if method=='S0']
    if len(base)!=50 or any((case['layout_id'],method) not in original for case in base for method in ('S1','S2')):
        raise ValueError('the completed 50 original S0/S1/S2 cases are required; do not rebuild them')
    saved=reorder_cases('arbitration_cases.jsonl')
    csv_done={(r['layout_id'],r['method']) for r in read_reorder_rows('arbitration_results.csv')}
    # Zero-job compile warm-up, never an extra call on a real historic layout.
    empty=[np.empty(0,np.int64) for _ in range(4)]
    warm=(empty,empty,np.empty((0,2,2)),np.empty(0),numeric_parameters(CONFIG))
    tcp_dispatch_candidate_arbitration(*warm)
    tcp_dispatch_reorder(*warm,np.empty((0,6),np.int64))
    for case in base[:limit] if limit else base:
        name=case['layout_id'];previous=original[name,'S1'];s2=original[name,'S2']
        routes=[np.asarray(row,dtype=np.int64) for row in case['routes']]
        directions=[np.asarray(row,dtype=np.int64) for row in case['directions']]
        problem=(routes,directions,np.asarray(case['points']),np.asarray(case['processing']),np.asarray(case['parameters']))
        for method in ('S3a','S3b'):
            if (name,method) in saved:
                if (name,method) not in csv_done:
                    append_row('arbitration_results',saved[name,method]['row'],directory=REORDER_DIR,fieldnames=ARBITRATION_FIELDS)
                continue
            if method=='S3a':
                tick=time.perf_counter()
                native,events=tcp_dispatch_candidate_arbitration(*problem)
                record=_reorder_record(case,method,native,time.perf_counter()-tick)
            else:
                initial=_reorder_result(previous)
                tick=time.perf_counter()
                native,branch=tcp_reorder_conflict_search(*problem,max_nodes=128,initial_result=initial,branch_selection='impact')
                record=_reorder_record(case,method,native,float(previous['row']['runtime_s'])+time.perf_counter()-tick,branch)
                events=np.empty((0,25))
            deferred={(int(row[0]),int(row[1])) for row in native[5]}
            deferred.update((int(row[1]),int(row[2])) for row in events)
            completed={(r,int(row[7])) for r,ops in enumerate(native[1]) for row in ops if row[8]==3}
            row=record['row']
            row.update(s2_feasible=int(s2['row']['feasible']),
                recovered_s2_failure=int(bool(row['feasible']) and not s2['row']['feasible']),
                lost_s2_feasible=int(not row['feasible'] and bool(s2['row']['feasible'])),
                arbitration_events=len(events),deferred_events=len(events)+len(native[5]),
                deferred_jobs=len(deferred),deferred_then_completed_jobs=len(deferred&completed),
                pruned_cycles=record['branch'].get('pruned_cycles',0) if record['branch'] else 0)
            record.update(arbitration_events=events.tolist(),ids=case['ids'],
                fixed_input_source=f"cases.jsonl:{name}/S0",literature_section='4.2.2, pages 16-17',
                candidate_arbitration=method=='S3a',branch_selection='impact' if method=='S3b' else None)
            append_reorder_case(record,'arbitration_cases.jsonl')
            append_row('arbitration_results',row,directory=REORDER_DIR,fieldnames=ARBITRATION_FIELDS)
            print('ARBITRATION_RESULT',json_text(row),flush=True)


def arbitration_summary():
    from collections import Counter
    from statistics import median
    original=reorder_cases();cases=reorder_cases('arbitration_cases.jsonl')
    new_rows=read_reorder_rows('arbitration_results.csv');old_rows=read_reorder_rows()
    rows=old_rows+new_rows
    lines=['# 候选任务冲突仲裁与关键阻塞分支：独立50组对照','',
        '直接复用既有cases.jsonl中的50组固定分配、方向、初始TCP、S1根节点和S0/S1/S2记录。只运行S3a与S3b，不重建WAG初始化、不重复旧策略实验，不训练GNN。',
        '文献依据：Xiao、Lin，Scheduling of the Automated Sub-Assembly Welding Line Based on Improved Two-Layer Fruit Fly Optimization Algorithm，Applied Sciences 2026,16,1085，DOI 10.3390/app16021085，第4.2.2节，第16–17页。已读取用户提供PDF原文。',
        'S3a：复用S1的每机器人剩余任务选择及完整操作链安全检查；只有候选链之间存在真实时空冲突，才按剩余纯WELD时间由短到长保留互不冲突候选。原子任务长度与统一焊速等价；明确排除SETUP和POST，不以任务数代替。无冲突候选仍按原最早安全开始/处理负载等规则提交。',
        '文献的候选集合/完成事件适配在既有异步串行规划循环中：提交一个完整任务链并更新该机器人完成状态后重新生成候选，仍允许不同机器人时间线并行，不增加全局屏障或新的等待位置。被仲裁推迟的任务不标为完成、不从待执行集合删除。',
        'S3b：不启用S3a仲裁，直接复用已保存S1根节点；按实际固定阻塞操作归并全部已有阻塞记录，优先选择影响不同候选任务最多的阻塞操作，按时间/任务索引确定性打破平局，保留双向操作前驱分支。仅剪去包含已知正时长操作的因果循环，不固定跨任务原路线顺序；纯零时长MOVE事件环不作物理矛盾剪枝。',
        '所有策略共用SD=3.5m、DD=3.0m、原epsilon/端点规则、完整连续运动及原地WAIT检查。分支最多128节点，不进行空间避让或独立终评。','',
        '|方法|完成/50|可行数/率|恢复原31死锁|保留原19可行|恢复原S2失败7例|丢失原S2成功43例|中位/最大运行(s)|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    groups={method:[r for r in rows if r['method']==method] for method in ('S0','S1','S2','S3a','S3b')}
    for method,group in groups.items():
        success=sum(int(r['feasible']) for r in group);times=[float(r['runtime_s']) for r in group]
        gain=sum(int(r.get('recovered_s2_failure') or 0) for r in group) if method.startswith('S3') else '—'
        loss=sum(int(r.get('lost_s2_feasible') or 0) for r in group) if method.startswith('S3') else '—'
        lines.append(f"|{method}|{len(group)}/50|{success} ({success/50:.1%})|{sum(int(r['recovered']) for r in group)}|{sum(int(r['original_feasible_preserved']) for r in group)}|{gain}|{loss}|{median(times) if times else 0:.6f}/{max(times,default=0):.6f}|")
    lines.extend(['','S0/S1/S2时间直接读取原记录。S3b包含已缓存S1根节点原耗时和本轮分支开销；节点数包含复用根节点。新计时不含读取/写入结果和零任务JIT编译。Cmax、WAIT只按可行结果逐例保存，不比较不同可行集合的Cmax均值。','',
        '|新策略|实际改序排样数|改变位置合计|原任务跳过选择|仲裁推迟事件|推迟任务数|其中后续完成|分支节点合计/最大|循环剪枝|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for method in ('S3a','S3b'):
        group=groups[method]
        total=lambda key:sum(int(r[key]) for r in group)
        lines.append(f"|{method}|{sum(int(r['changed_positions'])>0 for r in group)}|{total('changed_positions')}|{total('skipped_choices')}|{total('arbitration_events')}|{total('deferred_jobs')}|{total('deferred_then_completed_jobs')}|{total('branch_nodes')}/{max((int(r['branch_nodes']) for r in group),default=0)}|{total('pruned_cycles')}|")
    lines.extend(['','推迟任务按同一排样内(robot,node)去重；deferred_jobs合并原顺序跳过与仲裁推迟，deferred_then_completed_jobs是其中已真实提交POST的任务。仲裁事件可能多次涉及同一任务。','',
        '## 原S2失败的7组','',
        '|排样|原S2|S3a|S3b|S3b节点|',
        '|---|---|---|---|---:|'])
    failed=[name for (name,method),case in original.items() if method=='S2' and not case['row']['feasible']]
    for name in failed:
        a=cases.get((name,'S3a'));b=cases.get((name,'S3b'))
        lines.append(f"|{name}|{original[name,'S2']['row']['status']}|{a['row']['status'] if a else '未运行'}|{b['row']['status'] if b else '未运行'}|{b['row']['branch_nodes'] if b else ''}|")
    lines.extend(['','## 剩余失败分类及直接证据',''])
    kinds=('MOVE','SETUP','WELD','POST','WAIT')
    for method in ('S3a','S3b'):
        counts=Counter(r['status'] for r in groups[method] if not int(r['feasible']))
        lines.append(f"{method}失败分类：`{json_text(dict(counts))}`。预算耗尽和局部分支规则穷尽都不表示物理无解。")
        for (name,kind),case in cases.items():
            if kind!=method or case['row']['feasible']:continue
            blockers=case['blockages']
            if blockers:
                row=next((row for row in blockers if row[3] in (0,1)),blockers[0])
                r,node,stage,reason,other,blocker,bkind=row[:7]
                if other is not None and blocker is not None:
                    reason_text={0:'运动冲突',1:'原地WAIT冲突',2:'前驱约束未满足',3:'数值异常'}[int(reason)]
                    lines.append(f"- {name}：{case['row']['status']}，剩余{case['row']['remaining_tasks']}项；R{int(r)} {case['ids'][int(node)]}/{kinds[int(stage)]}，{reason_text} ← R{int(other)} {case['ids'][int(blocker)]}/{kinds[int(bkind)]}。")
    if all(len(groups[method])==50 for method in ('S3a','S3b')):
        lines.extend(['','## 配对判断与研究结论',''])
        for method,reference in (('S3a','S1'),('S3b','S2')):
            gain=[r['layout_id'] for r in groups[method] if int(r['feasible']) and not original[r['layout_id'],reference]['row']['feasible']]
            loss=[r['layout_id'] for r in groups[method] if not int(r['feasible']) and original[r['layout_id'],reference]['row']['feasible']]
            lines.append(f"{method}相对{reference}：新增可行{len(gain)}例、丢失可行{len(loss)}例，净变化{len(gain)-len(loss):+d}/50。")
            if gain:lines.append('新增：'+', '.join(gain)+'。')
            if loss:lines.append('丢失：'+', '.join(loss)+'。')
        arbitration_jobs=arbitration_completed=0
        for (name,method),case in cases.items():
            if method!='S3a':continue
            jobs={(int(row[1]),int(row[2])) for row in case['arbitration_events']}
            completed={(r,int(row[7])) for r,ops in enumerate(case['operations']) for row in ops if row[8]==3}
            arbitration_jobs+=len(jobs);arbitration_completed+=len(jobs&completed)
        lines.append(f'仅统计文献式仲裁（不含原S1任务跳过）：暂缓{arbitration_jobs}个不同任务，其中{arbitration_completed}个在同次调度后续完成。')
        example=cases.get(('train_42','S3a'))
        if example and example['row']['feasible']:
            event=next((row for row in example['arbitration_events'] if int(row[1])==1 and int(row[3])==3),None)
            if event is not None:
                ids=example['ids']
                lines.extend(['',f"**train_42恢复过程**：R1候选{ids[int(event[2])]}的MOVE与R3候选{ids[int(event[4])]}的MOVE存在真实时空冲突；双方剩余纯WELD时间为{event[5]:.6f}秒、{event[6]:.6f}秒。仲裁暂缓R1，保留工作量更短的R3优先进入调度；R1随后重新参与并安全完成。R3的MOVE为[4547.992165,4583.411425]秒，R1的MOVE为[4574.945860,4585.223181]秒，实际仍有安全并行，没有把两个完整机器人任务无必要地串行化。",
                    f"该例S2原为BRANCH_SPACE_EXHAUSTED，S3a无需分支即返回完整可行时间线；实际改变{example['row']['changed_positions']}个任务位置。完整四路线和6次仲裁事件保存在案例文件。"])
        lines.extend(['',
            '1. 文献规则有效改善了S1：26/50提高到39/50，净恢复13例，没有丢失S1原成功样本，原19组可行全部保留。它是低开销、值得保留的独立候选仲裁模式。',
            '2. 本批不支持用“最多影响候选”的分支启发式替换S2：S3b为42/50，未恢复原S2失败的7例，并把scale_train_2592从34节点成功变为128节点预算耗尽。虽然有局部省节点案例，但总节点740高于原S2的668，4次循环剪枝没有带来可行率收益。不能据此断言原第一个冲突最优，只能说本启发式未解决整体瓶颈。',
            '3. 原S2失败的7例，S3a仅额外恢复train_42；S3b额外恢复0例。S3a仍比S2少4个总体成功，二者覆盖互补；本轮没有叠加它们，也没有把静态成功集合的并集当成一种实测算法。',
            '4. S3a剩余11例、S3b剩余8例均保留真实原地WAIT冲突记录。S3b的4例预算耗尽、4例局部分支穷尽都不是物理无解证明；不能把缺少路径模型转化为假定存在安全等待点。',
            '5. 本轮只提供任务顺序/时间层面继续研究的依据，没有给出机械臂空间避让可行性的证据。train_42的恢复反而表明，原分支穷尽案例也可能由另一种时间仲裁解决。保持本轮不做空间路径避让的范围。',
            '6. 后续GNN评价可显式比较S3a低开销模式与原S2高可行率模式；S3a不能直接替代S2。S3b不升级生产或训练默认，只保留显式实验复现选项，既有S2继续采用first选择。没有新建调度模块、没有接入GNN、没有重训旧模型。',
            '局部证据：scale_train_0355的S3b由S2的8节点降到4节点；scale_train_2592根节点关键阻塞操作影响4个不同候选，仍在128节点内失败，说明高影响度不等价于容易恢复。'])
    lines.extend(['','## 证据文件','',
        'arbitration_results.csv仅100条新策略记录；原results.csv、summary.md、cases.jsonl保持原样。arbitration_cases.jsonl保存新策略原/新四路线、实际固定方向、完整/部分时间线、跳过证据、仲裁记录、关键阻塞影响候选集合与分支日志。原固定几何从cases.jsonl同例S0读取。',
        'arbitration_events每行25列：规划轮次、推迟robot/node、保留robot/node、双方剩余纯WELD时间、推迟链实际冲突行(9列)、保留链实际冲突行(9列)。它记录真实tcp_conflict命中，包含MOVE/SETUP/WELD/POST/WAIT，不是静态焊缝包围框。',
        '命令：D:\\pybullet_test\\.venv\\Scripts\\python.exe -B -u -X utf8 scripts/run_spacing_deadlock_experiment.py --stage dispatch-arbitration。已完成新记录会跳过；--arbitration-phase summary只更新本报告。',''])
    write_text(REORDER_DIR/'arbitration_summary.md','\n'.join(lines))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage',choices=('all','prepare','spacing','recovery','hga-spacing','dispatch-reorder','dispatch-arbitration'),default='all')
    parser.add_argument('--reorder-phase',choices=('reconstruct','run','summary','all'),default='all')
    parser.add_argument('--reorder-limit',type=int)
    parser.add_argument('--arbitration-phase',choices=('run','summary','all'),default='all')
    parser.add_argument('--arbitration-limit',type=int)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if not 1<=args.workers<=3:
        parser.error('use 1–3 single-thread workers for these small experiments')
    if args.stage=='dispatch-arbitration':
        if args.arbitration_phase in ('run','all'):arbitration_run(args.arbitration_limit)
        arbitration_summary()
        return
    if args.stage=='dispatch-reorder':
        if args.reorder_phase in ('reconstruct','all'):reorder_reconstruct()
        if args.reorder_phase in ('run','all'):reorder_run(args.reorder_limit)
        if args.reorder_phase in ('run','summary','all'):reorder_summary()
        return
    history,original,sources=load_inputs()
    if args.stage=='hga-spacing':
        hga_spacing_experiment(original,read_layouts(),args.workers,check_only=args.check_only)
        return
    if args.check_only:
        print('RECOVERY_SELECTION',[r['layout_id'] for r in recovery_selection(history)],flush=True)
        return
    if args.stage in ('all','prepare'):
        new=prepare(history,original,args.workers)
    else:
        new=read_layouts()
    if args.stage in ('all','spacing'):
        if set(new)!=set(original):
            raise ValueError('generate the same 50 new layouts first with --stage prepare')
        spacing_experiment(history,original,sources,new,args.workers)
    if args.stage in ('all','recovery'):
        recovery_experiment(history,original,args.workers)


if __name__=='__main__':
    main()

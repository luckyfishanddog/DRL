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


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--stage',choices=('all','prepare','spacing','recovery','hga-spacing'),default='all')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if not 1<=args.workers<=3:
        parser.error('use 1–3 single-thread workers for these small experiments')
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

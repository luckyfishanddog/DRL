"""Shared HGA-K2 supervision, checkpoint I/O, and current GNN inference.

The retired 0.3m WAG/HGA depth experiments have no entry point here.
Depth training and independent 0.5m validation use run_hga_k2_0p5m_train.py.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import csv
from dataclasses import asdict, fields, replace
import io
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ.setdefault('MRTA_SCIENCE_VERSION','tcp_event_v1')
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[name]='1'

import numpy as np
import torch
from numba import set_num_threads
from mrta_reference.scope import TCP_SCOPE_V1
from mrta_reference.fixed_taskset import generate_taskset
from mrta_reference.model import ParentWeld, ScheduleStatus, TCP_SCIENTIFIC_CONFIG_V1
from mrta_search.gnn_vns_br import (
    ACTION_FEATURES, EDGE_FEATURES, EDGE_RELATIONS, NODE_FEATURES, ROBOT_FEATURES,
    BRConfig, FeatureConfig, FixedWorkspace, LocalGraph, candidate_actions,
    local_graph, make_ranker, ranking_pairs, run_gnn_vns_br,
)
from run_fixed_taskset_experiment import (
    CONFIG, FIELDS, LIMIT, json_text, solution_record, SCIENCE_VERSION, EXPERIMENT_SCOPE,
)

WEIGHTS=SCALE_WEIGHTS=ROOT/'models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m.pt'
SCALE_DATA=ROOT/'data/weld_layout/scale1000'
OUTPUT_FIELDS=('trial',*FIELDS)
SCALE_FIELDS=('dataset','variant',*OUTPUT_FIELDS)
INIT_CSV=ROOT/'results/tcp_event_v1/gnn_initialization/initialization.csv'
INIT_SUMMARY=INIT_CSV.with_name('summary.md')
INIT_FIELDS=('split','layout_id','seed','attempt','atomic_tasks','status','cmax_s',
    'runtime_s','native_evaluations','failure_reason','covered_atoms','completed_posts',
    'initial_conflict_evaluations','deadlock_evaluations','numeric_failure_evaluations',
    'structural_invalid_evaluations','time_limit_s','evaluation_budget','repair_evaluations','repair_operation')


def iter_tasksets(split, dataset='original'):
    """Stream new layouts through the unchanged fixed splitter; no data copy."""
    if split not in ('train', 'validation', 'test'):
        raise ValueError(f'unknown split: {split}')
    if dataset not in ('original', 'scale1000'):
        raise ValueError(f'unknown dataset: {dataset}')
    base = SCALE_DATA if dataset == 'scale1000' else ROOT / 'data/weld_layout'
    with (base / f'{split}.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            parents = tuple(ParentWeld(p['parent_id'], tuple(p['start']), tuple(p['end']))
                            for p in record['parents'])
            yield record['layout_id'], generate_taskset(parents, CONFIG)



def training_tasksets(dataset='original'):
    original = {}
    for name, taskset in iter_tasksets('train'):
        if name in original:
            raise ValueError(f'duplicate original TRAIN layout: {name}')
        original[name] = taskset
    yield from original.items()
    if dataset == 'original':
        return
    seen = set()
    for name, taskset in iter_tasksets('train', dataset):
        if name in seen:
            raise ValueError(f'duplicate scale TRAIN layout: {name}')
        seen.add(name)
        if name in original:
            if taskset != original[name]:
                raise ValueError(f'scale TRAIN differs from the original layout with the same key: {name}')
            continue
        yield name, taskset



def fit_training_normalization(dataset='scale1000', *, tasksets=None):
    """One global reference fitted from TRAIN geometry, without scheduling."""
    loads = [sum(CONFIG.process_time(t.length) for t in ts.tasks) / 4.
             for _, ts in (training_tasksets(dataset) if tasksets is None else tasksets)]
    if not loads:
        raise ValueError('TRAIN is empty')
    return FeatureConfig(time_ref=max(1., median(loads)))



def read_results(dataset='original', *, path=None):
    if path is None:raise ValueError('an explicit result path is required')
    if not path.exists():
        return []
    csv.field_size_limit(LIMIT)
    text = path.read_text(encoding='utf-8')
    if text and not text.endswith('\n'):
        text = text.rsplit('\n', 1)[0] + '\n'
    return list(csv.DictReader(io.StringIO(text)))



def append_result(row, dataset='original', *, path=None, fieldnames=None):
    if path is None:raise ValueError('an explicit result path is required')
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = path.read_bytes() if path.exists() else b''
    if saved and not saved.endswith(b'\n'):
        # A stopped append may leave only its final physical line incomplete.
        saved = saved[:saved.rfind(b'\n') + 1]
        with path.open('r+b') as stream:
            stream.truncate(len(saved))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer,fieldnames=fieldnames or (SCALE_FIELDS if dataset == 'scale1000' else OUTPUT_FIELDS))
    if not saved:
        writer.writeheader()
    writer.writerow(row)
    text = buffer.getvalue()
    if len(saved) + len(text.encode('utf-8')) >= LIMIT:
        raise ValueError('GNN-VNS-BR CSV would exceed 100MB')
    with path.open('a', encoding='utf-8', newline='') as stream:
        stream.write(text)
        stream.flush()



def _initialization_selection(split):
    """Select geometry only; saved baseline routes never enter construction."""
    if split == 'train':
        source = ROOT / 'results/tcp_event_v1/global_init_validation/wag_vns_50.csv'
        with source.open(encoding='utf-8-sig', newline='') as stream:
            selected = [(row['layout_id'], int(row['seed'])) for row in csv.DictReader(stream)]
        if len(selected) != 50 or len({name for name, _ in selected}) != 50:
            raise ValueError('the existing WAG selection must contain exactly 50 distinct TRAIN layouts')
        requested = dict(selected)
        tasksets = {}
        with (SCALE_DATA / 'train.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                record = json.loads(line)
                name = record['layout_id']
                if name not in requested:
                    continue
                if name in tasksets:
                    raise ValueError(f'duplicate TRAIN geometry: {name}')
                parents = tuple(ParentWeld(p['parent_id'], tuple(p['start']), tuple(p['end']))
                                for p in record['parents'])
                tasksets[name] = generate_taskset(parents, CONFIG)
        missing = requested.keys() - tasksets.keys()
        if missing:
            raise ValueError(f'missing selected TRAIN geometry: {sorted(missing)}')
        return [(name, tasksets[name], seed) for name, seed in selected]
    if split != 'validation':
        raise ValueError('initialization experiments accept TRAIN or VALIDATION only')
    ordered = sorted(iter_tasksets('validation', 'scale1000'),
                     key=lambda item: (len(item[1].tasks), item[0]))
    if len(ordered) != 500 or len({name for name, _ in ordered}) != 500:
        raise ValueError('independent initialization validation requires the existing 500 distinct layouts')
    # Ten equal-frequency atomic-task-count strata, ten fixed quantiles each.
    # This selection observes geometry only and is independent of outcomes.
    selected = []
    for stratum in range(10):
        group = ordered[stratum * len(ordered) // 10:(stratum + 1) * len(ordered) // 10]
        selected.extend((*group[(2 * quantile + 1) * len(group) // 20], 20261129)
                        for quantile in range(10))
    return selected



def _latest_initializations(rows):
    latest = {}
    for row in rows:
        key = row['split'], row['layout_id'], int(row['seed'])
        if key not in latest or int(row['attempt']) > int(latest[key]['attempt']):
            latest[key] = row
    return latest



def _fast_initialization_rows(rows):
    """Old 60s/5000-call Beam records are history, not new greedy results."""
    return [row for row in rows if 0 < float(row.get('time_limit_s') or 0) <= 5.
            and 0 < int(row.get('evaluation_budget') or 0) <= 32]



def _initialization_warmup():
    """Compile this same native evaluator outside the per-layout time budget."""
    set_num_threads(1)
    torch.set_num_threads(1)
    taskset = generate_taskset((ParentWeld('_init_warmup_upper', (1., 10.), (7., 10.)),
                               ParentWeld('_init_warmup_upper_2', (12., 9.), (14., 9.)),
                               ParentWeld('_init_warmup_lower', (15., 2.), (16., 2.))), CONFIG)
    workspace = FixedWorkspace(taskset, CONFIG)
    for source in ('restricted_first', 'load_travel', 'spatial', 'randomized_insertion'):
        routes, bits = workspace._construct_initial(source, random.Random(0))
        state = workspace.evaluate(routes, bits)
    # Compile the static insertion/materialization helpers as well as the
    # native kernel. This synthetic warm-up is not a dataset experiment.
    warm = replace(state, evaluation_status=ScheduleStatus.DEADLOCK, native_code=2,
                   operations=[np.empty((0, 9)) for _ in range(4)])
    workspace._initial_repair_candidates(warm, 4)



def _run_initialization_case(job):
    split, name, taskset, seed, attempt, time_limit, evaluation_budget = job
    started = time.perf_counter()
    workspace = None
    info = {}
    status, cmax, failure = 'STRUCTURAL_INVALID', '', ''
    try:
        workspace = FixedWorkspace(taskset, CONFIG)
        state = workspace.initialize_feasible(
            rng=random.Random(seed), deadline=started + time_limit,
            max_evaluations=evaluation_budget)
        info = workspace.initialization
        if state is not None:
            workspace.validate(state.routes, state.bits)
            if state.status is not ScheduleStatus.FEASIBLE or state.native_code != 0:
                raise ValueError('initializer returned a complete state without native FEASIBLE status')
            if not math.isfinite(state.value):
                raise ArithmeticError('native FEASIBLE initialization has a non-finite Cmax')
            status, cmax = ScheduleStatus.FEASIBLE.value, state.value
        else:
            observed = info.get('status', 'DEADLOCK')
            status = observed.value if isinstance(observed, ScheduleStatus) else str(observed)
            failure = str(info.get('failure_reason', 'initialization did not find a complete FEASIBLE route'))
    except (ArithmeticError, FloatingPointError) as exc:
        status, failure = ScheduleStatus.NUMERIC_FAILURE.value, f'{type(exc).__name__}: {exc}'
    except (ValueError, IndexError, TypeError) as exc:
        status, failure = 'STRUCTURAL_INVALID', f'{type(exc).__name__}: {exc}'
    if workspace is not None:
        info = workspace.initialization
    row = dict(split=split, layout_id=name, seed=seed, attempt=attempt, atomic_tasks=len(taskset.tasks),
               status=status, cmax_s=cmax, runtime_s=time.perf_counter() - started,
               native_evaluations=workspace.evaluations if workspace is not None else 0,
               failure_reason=failure, covered_atoms=info.get('covered_atoms', 0),
               completed_posts=info.get('completed_posts', 0),
               time_limit_s=time_limit, evaluation_budget=evaluation_budget,
               repair_evaluations=info.get('repair_evaluations', 0),
               repair_operation=info.get('repair_operation', ''))
    for field in ('initial_conflict_evaluations', 'deadlock_evaluations',
                  'numeric_failure_evaluations', 'structural_invalid_evaluations'):
        row[field] = info.get(field, 0)
    return row



def _update_initialization_summary(rows):
    latest = list(_latest_initializations(_fast_initialization_rows(rows)).values())
    lines = ['# GNN-VNS-BR 快速完整贪心初始化', '',
        '只统计本轮5秒/最多32次评价的新记录；旧MRV Beam及局部修复结果全部保留在原CSV，不混入本轮可行率。',
        '顺序：restricted_first → load_travel → spatial → randomized_insertion → 最多两次不同随机种子重启。',
        '最多六个完整候选，找到第一个完整native_code=0、有限Cmax的方案立即返回，不优化初始Cmax。',
        '最多保留两个code=1/2完整失败候选，复用首项修复和两层Insertion/Move；修复合计至多16次，计入原32次/5秒。',
        '科学配置、任务切分、资格、原生TCP、GNN及M1～M6不变。没有前缀Beam扩展、额外认证、教师路线或训练。',
        '计时包括数值工作空间和初始化；首次原生及现有构造工具编译使用微型排样预热，不计入单排样耗时。',
        'P95采用numpy.percentile的95%线性分位数；TRAIN和VALIDATION选择沿用现有固定layout_id/seed。', '',
        '| 指标 | TRAIN | VALIDATION |', '|---|---:|---:|']
    groups = {split: [row for row in latest if row['split'] == split] for split in ('train', 'validation')}
    passed = {}
    for split, target, minimum in (('train', 50, 50), ('validation', 100, 95)):
        group = groups[split]
        passed[split] = len(group) == target and sum(row['status'] == 'FEASIBLE' for row in group) >= minimum
    def metrics(group, target):
        times = [float(row['runtime_s']) for row in group]
        count = sum(row['status'] == 'FEASIBLE' for row in group)
        return [f'{len(group)}/{target}', str(count), f'{count/len(group):.2%}' if group else '—',
                f'{median(times):.6f}' if times else '—',
                f'{float(np.percentile(times,95)):.6f}' if times else '—',
                f'{max(times):.6f}' if times else '—',
                f'{median(int(row["native_evaluations"]) for row in group):g}' if group else '—',
                str(max(int(row['native_evaluations']) for row in group)) if group else '—',
                str(max(int(row.get('repair_evaluations') or 0) for row in group)) if group else '—']
    train, validation = metrics(groups['train'],50), metrics(groups['validation'],100)
    labels = ('实际排样数/目标','可行初始解数量','可行率','中位初始化时间(s)','P95初始化时间(s)',
              '最大初始化时间(s)','原生评价次数中位数','最大原生评价次数','最大局部修复评价次数')
    lines.extend(f'| {label} | {left} | {right} |' for label,left,right in zip(labels,train,validation))
    lines.extend(['', '## 失败状态与逐例原因', '',
                  '| 数据集 | DEADLOCK | 初始TCP冲突 | STRUCTURAL_INVALID | NUMERIC_FAILURE | TIME_LIMIT | EVALUATION_LIMIT |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for split, group in groups.items():
        counts = [sum(row['status'] == status for row in group) for status in
                  ('DEADLOCK','INFEASIBLE','STRUCTURAL_INVALID','NUMERIC_FAILURE','TIME_LIMIT','EVALUATION_LIMIT')]
        lines.append(f'| {split.upper()} | ' + ' | '.join(map(str,counts)) + ' |')
    lines.extend(['', '| split | layout_id | seed | 状态 | 实际失败位置及原因 |',
                  '|---|---|---:|---|---|'])
    for row in latest:
        if row['status'] != 'FEASIBLE':
            reason = str(row['failure_reason']).replace('|','/').replace('\n',' ')
            lines.append(f'| {row["split"]} | {row["layout_id"]} | {row["seed"]} | {row["status"]} | {reason} |')
    lines.extend(['', 'pending是下一项尚未提交的操作，不是已经确定的冲突因果对。',
                  '失败Cmax为空；DEADLOCK仅说明当前构造及有限候选未成功，不证明物理不可行。', '',
                  '## 验收判断', '',
                  '达到TRAIN 50/50与VALIDATION至少95/100。' if all(passed.values()) else
                  '尚未达到最终验收。TRAIN不足50/50时不启动VALIDATION；不能用旧成功记录或测试通过替代本轮实验成功。', ''])
    text = '\n'.join(lines)
    if len(text.encode('utf-8')) >= LIMIT:
        raise ValueError('initialization summary would exceed 100MB')
    INIT_SUMMARY.write_text(text, encoding='utf-8')



def initialization_experiment(args):
    """Run just the native initializer and append each completed layout."""
    if (not CONFIG.tcp_constraints or CONFIG != TCP_SCIENTIFIC_CONFIG_V1
            or SCIENCE_VERSION != 'tcp_event_v1' or EXPERIMENT_SCOPE != TCP_SCOPE_V1):
        raise ValueError('init-only requires the unchanged TCP_EVENT_V1 scientific configuration and scope')
    if args.dataset != 'scale1000':
        raise ValueError('init-only uses the existing scale1000 TRAIN and independent VALIDATION')
    if not 0 < args.init_time_limit <= 5 or not 1 <= args.init_evaluations <= 32:
        raise ValueError('fast initialization limits must be positive and at most 5s / 32 native evaluations')
    if not 1 <= args.init_workers <= 61:
        raise ValueError('init-workers must be in 1..61 on Windows')
    if args.init_limit is not None and not 1 <= args.init_limit <= 50:
        raise ValueError('init-limit must select 1..50 existing TRAIN layouts')
    if args.init_split != 'train' and (args.init_limit is not None or args.layouts is not None):
        raise ValueError('partial selection is available only for TRAIN; independent VALIDATION is fixed at 100')
    rows = read_results(path=INIT_CSV)
    splits = ('train', 'validation') if args.init_split == 'all' else (args.init_split,)
    for split in splits:
        latest = _latest_initializations(_fast_initialization_rows(rows))
        historical = _latest_initializations(rows)
        if split == 'validation':
            train_keys = {('train', name, seed) for name, _, seed in _initialization_selection('train')}
            if any(key not in latest or latest[key]['status'] != 'FEASIBLE' for key in train_keys):
                raise ValueError('independent VALIDATION starts only after the selected TRAIN cases reach 50/50 FEASIBLE')
        selected = _initialization_selection(split)
        if args.layouts is not None:
            names = set(args.layouts)
            if len(names) != len(args.layouts) or names - {name for name, _, _ in selected}:
                raise ValueError('--layouts must be distinct members of the existing 50 TRAIN cases')
            selected = [item for item in selected if item[0] in names]
        if args.init_limit is not None:
            selected = selected[:args.init_limit]
        jobs = []
        for name, taskset, seed in selected:
            previous = latest.get((split, name, seed))
            if previous is not None and not args.init_rerun_all and not (args.init_retry_failed and previous['status'] != 'FEASIBLE'):
                print('BR_INIT_REUSED', split, name, seed, previous['status'], flush=True)
                continue
            old = historical.get((split, name, seed))
            attempt = int(old['attempt']) + 1 if old is not None else 1
            jobs.append((split, name, taskset, seed, attempt, args.init_time_limit, args.init_evaluations))
        def save(row):
            print('BR_INIT_RESULT', json_text(row), flush=True)
            append_result(row, path=INIT_CSV, fieldnames=INIT_FIELDS)
            rows.append(row)
            _update_initialization_summary(rows)
        if jobs and args.init_workers == 1:
            _initialization_warmup()
            for job in jobs:
                save(_run_initialization_case(job))
        elif jobs:
            with ProcessPoolExecutor(max_workers=args.init_workers, initializer=_initialization_warmup) as pool:
                pending = {pool.submit(_run_initialization_case, job) for job in jobs}
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        save(future.result())
        _update_initialization_summary(rows)
    print('BR_INIT_SUMMARY', str(INIT_SUMMARY), flush=True)



def build_k2_supervision(name, taskset, teacher, *, seed=20261126,
                         settings=BRConfig(), normalization=FeatureConfig(), states_per_teacher=2):
    """Only the saved HGA-K2 state and bounded M1--M6 perturbations are sources."""
    expected=json.loads(teacher['parameters'])
    if (teacher.get('init_mode')!='original' or expected.get('vnd_tcp_candidate_cap')!=2
        or teacher.get('teacher')!='HGA-K2' or int(teacher.get('seed',0))!=20261129):
        raise ValueError('this supervision accepts only original-initialized HGA-K2 teachers')
    stats=dict(layout_id=name,teacher_route_available=0,states=0,pairs=0,FEASIBLE=0,
        DEADLOCK=0,INFEASIBLE=0,NUMERIC_FAILURE=0,structural_actions_masked=0,
        native_evaluations=0,teacher_restore_evaluations=0,candidate_native_evaluations=0)
    payload=teacher.get('solution')
    if not payload or payload in ('null',''):
        stats['route_missing']=True
        return [],stats
    workspace=FixedWorkspace(taskset,CONFIG,normalization=normalization)
    # One necessary state restoration supplies the operation timeline for graph feedback.
    current=workspace.restore(json.loads(payload) if isinstance(payload,str) else payload)
    stats['teacher_restore_evaluations']=workspace.evaluations
    if current.feasible!=bool(int(teacher['final_feasible'])) or (current.feasible and not math.isclose(
            current.value,float(teacher['native_cmax_s']),rel_tol=1.e-9,abs_tol=1.e-8)):
        raise ValueError('restored teacher disagrees with its saved native result')
    stats['teacher_route_available']=1
    rng=random.Random(seed);examples=[];seen=set()
    for _ in range(states_per_teacher):
        identity=tuple((tuple(r),tuple(d)) for r,d in zip(current.routes,current.bits))
        if (identity in seen or current.status is not ScheduleStatus.FEASIBLE or
                current.native_code != 0 or not math.isfinite(current.value)):
            break
        seen.add(identity)
        actions=[]
        for action in candidate_actions(workspace,current,settings,rng):
            try:
                workspace.validate(action.routes,action.bits)
            except (ValueError,IndexError):
                stats['structural_actions_masked']+=1
                continue
            actions.append(action)
        if not actions:break
        before=workspace.evaluations
        outcomes=[workspace.evaluate(action.routes,action.bits) for action in actions]
        stats['candidate_native_evaluations']+=workspace.evaluations-before
        labels=torch.tensor([1. if state.status is ScheduleStatus.FEASIBLE else
            -1. if state.status is ScheduleStatus.NUMERIC_FAILURE else 0. for state in outcomes])
        for state in outcomes:stats[state.status.value]+=1
        pairs=ranking_pairs(outcomes,rng,feasible_only=True)
        if (labels>=0).any():
            examples.append((name,local_graph(workspace,current,actions),pairs,labels,
                dict(status=[state.status.value for state in outcomes],
                     native_cmax_s=[state.value if state.feasible else None for state in outcomes])))
            stats['states']+=1;stats['pairs']+=len(pairs)
        usable=[state for state in outcomes if state.status is ScheduleStatus.FEASIBLE
                and state.native_code == 0 and math.isfinite(state.value)]
        if not usable:break
        current=rng.choice(usable)
    stats['native_evaluations']=workspace.evaluations
    return examples,stats



def pack_k2_examples(examples):
    packed=_pack_label_examples([example[:3] for example in examples])
    return [(*record,example[3].detach().cpu().numpy().copy(),example[4] if len(example)>4 else {})
            for record,example in zip(packed,examples)]



def unpack_k2_examples(packed):
    triples=_unpack_label_examples([record[:3] for record in packed])
    return [(*triple,torch.from_numpy(record[3]) if isinstance(record[3],np.ndarray) else record[3])
            for triple,record in zip(triples,packed)]



@contextmanager
def _torch_threads(count):
    if count < 1:
        raise ValueError('training threads must be positive')
    previous = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(previous)



def _pack_label_examples(examples):
    """Transfer ordinary NumPy arrays, avoiding many shared Tensor handles."""
    packed = []
    for name,graph,pairs in examples:
        values = {}
        for field in fields(graph):
            value = getattr(graph,field.name)
            values[field.name] = value.detach().cpu().numpy().copy() if isinstance(value,torch.Tensor) else value
        packed.append((name,values,pairs.detach().cpu().numpy().copy()))
    return packed



def _unpack_label_examples(packed):
    return [(name,LocalGraph(**{key:torch.from_numpy(value) if isinstance(value,np.ndarray) else value
                              for key,value in values.items()}),torch.from_numpy(pairs))
            for name,values,pairs in packed]



def _save_training_checkpoint(path, checkpoint, expected, example, *, gat_layers=2, variant='full_gnn'):
    """Save one completed model, without replacing an existing checkpoint."""
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError('model outputs must stay inside DRL')
    payload = io.BytesIO()
    torch.save(checkpoint,payload)
    if payload.tell() >= LIMIT:
        raise ValueError('model would exceed 100MB')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:
        stream.write(payload.getvalue())
    restored,_ = load_model('scale1000' if 'models' in checkpoint else 'original',variant,
                            path=path,gat_layers=gat_layers)
    actual = restored.state_dict()
    if expected.keys() != actual.keys() or any(not torch.equal(expected[k],actual[k]) for k in expected):
        raise RuntimeError('checkpoint parameters were not restored exactly')
    name,graph,_ = example
    with torch.inference_mode():
        scores = restored(graph)
    if scores.shape != (len(graph.action_features),) or not torch.isfinite(scores).all():
        raise RuntimeError('reloaded checkpoint produced invalid TRAIN scores')
    print('BR_CHECKPOINT_VERIFIED',json_text(dict(path=str(path),bytes=path.stat().st_size,
          gat_layers=gat_layers,layout_id=name,parameters_restored=True,actions=len(scores),
          node_features=len(NODE_FEATURES),robot_features=len(ROBOT_FEATURES),
          edge_features=len(EDGE_FEATURES),action_features=len(ACTION_FEATURES),finite_scores=True)),flush=True)



def check_model_features(checkpoint):
    if (tuple(checkpoint.get('node_features', ())) != NODE_FEATURES
            or tuple(checkpoint.get('robot_features', ())) != ROBOT_FEATURES
            or tuple(checkpoint.get('edge_relations', ())) != EDGE_RELATIONS
            or tuple(checkpoint.get('edge_features', ())) != EDGE_FEATURES
            or tuple(checkpoint.get('action_features', ())) != ACTION_FEATURES
            or 'normalization' not in checkpoint):
        raise ValueError('incompatible checkpoint: atomic heterograph requires '
                         f'{len(NODE_FEATURES)} node/{len(EDGE_FEATURES)} edge/{len(ACTION_FEATURES)} action features; '
                         'historical weights are preserved, not adapted or overwritten')
    FeatureConfig(**checkpoint['normalization'])



def load_model(dataset='original', variant='full_gnn', *, checkpoint=None, path=None, gat_layers=None):
    if checkpoint is None:
        selected_path = Path(path or (SCALE_WEIGHTS if dataset == 'scale1000' else WEIGHTS))
        if CONFIG.tcp_constraints and path is None and not selected_path.exists():
            # Inference may read a historical checkpoint; training always writes
            # to the new version's path and cannot replace the historical file.
            selected_path = ROOT/'models'/selected_path.name
        checkpoint = torch.load(selected_path,
                                 map_location='cpu', weights_only=False)
        if CONFIG.tcp_constraints:
            checkpoint['inference_source_path']=str(selected_path)
            checkpoint['inference_source_science']=('TCP_SCIENTIFIC_CONFIG_V1' if
                selected_path.parent.name=='tcp_event_v1' else 'LEGACY_CHECKPOINT_READ_ONLY')
    check_model_features(checkpoint)
    if dataset == 'original' and checkpoint.get('variant', 'full_gnn') != variant:
        raise ValueError('requested ranking variant differs from the saved model')
    training = checkpoint.get('training', {})
    learning = (checkpoint.get('learning', {}).get(variant, {}) if 'models' in checkpoint
                else training.get('learning', {}))
    if training.get('epochs', 0) < 1 or learning.get('selected_epoch', 0) < 1:
        raise ValueError('checkpoint has no completed training record')
    depth = checkpoint.get('gat_layers',2)
    if gat_layers is not None and depth != gat_layers:
        raise ValueError(f'checkpoint depth {depth} differs from requested GAT-{gat_layers}')
    model = make_ranker(variant,normalization=FeatureConfig(**checkpoint['normalization']),gat_layers=depth,
                        with_feasibility=checkpoint.get('with_feasibility',False))
    model.load_state_dict(checkpoint['models'][variant] if 'models' in checkpoint else checkpoint['model'])
    model.eval(); model.trained = True
    return model, checkpoint



def run_one(split, name, taskset, seed, *, trial='main', time_limit=None, model=None, checkpoint=None,
            dataset='original', source='original', variant='full_gnn', diagnose=False):
    if dataset == 'original' and split != 'train':
        raise ValueError('this round runs TRAIN smoke only; VALIDATION and TEST are untouched')
    started = time.perf_counter()
    if model is None:
        model, checkpoint = load_model(dataset, variant)
    else:
        check_model_features(checkpoint)
    settings = BRConfig(**checkpoint['settings'])
    if time_limit is not None:
        settings = replace(settings, time_limit=time_limit)
    options = dict(seed=seed,settings=settings,config=CONFIG)
    if diagnose:
        options['diagnose'] = True
    workspace,state,diagnostic = run_gnn_vns_br(taskset,model,**options)
    if diagnose:
        diagnostic['native_failure'] = workspace.diagnostic_record(state)
    solution = workspace.solution(state)
    schedule = workspace.schedule_result(state)  # Reuse native arrays; no final scheduling call.
    learning = checkpoint['learning'][variant] if 'models' in checkpoint else checkpoint['training']['learning']
    diagnostic.update(final_schedule_reused=True, final_scheduler_extra_calls=0,
                      formal_diagnostics=schedule.diagnostics,
                      robot_completion=schedule.robot_completion, waiting_s=schedule.waiting_time,
                      robot_waiting_s=schedule.robot_waiting_time,
                      native_feasible=state.feasible, selected_epoch=learning['selected_epoch'],
                      offline_training_s=checkpoint['training']['total_offline_s'],
                      input_adapter='FIXED_ATOMIC_HETEROGAT',
                      evaluation_policy=EXPERIMENT_SCOPE.reference_scheduler_policy_id,
                      scientific_configuration=CONFIG.configuration_id,scope_id=EXPERIMENT_SCOPE.scope_id,
                      scientific_parameters=CONFIG.scientific_mapping(),
                      checkpoint_path=checkpoint.get('inference_source_path'),
                      checkpoint_science=checkpoint.get('inference_source_science','LEGACY_CHECKPOINT_READ_ONLY'),
                      single_thread=True, cold_jit_included=True)
    method = f'gnn_vns_br_{variant}_atomic_scale3000' if dataset == 'scale1000' else 'gnn_vns_br_atomic'
    row = dict(trial=trial, split=split, layout_id=name, seed=seed, method=method,
               status=schedule.status.value, cmax_s=schedule.cmax if schedule.feasible else None,
               native_cmax_s=state.value if state.feasible else None,
               runtime_s=time.perf_counter() - started, iterations=diagnostic['rounds'],
               termination_reason=diagnostic['termination_reason'], coordination_calls=workspace.evaluations,
               parameters=json_text(asdict(settings)), diagnostic=json_text(diagnostic),
               solution=json_text(solution_record(solution, state.bits)))
    if dataset == 'scale1000':
        row.update(dataset=source, variant=variant)
    print('BR_RESULT', json_text({k: v for k, v in row.items() if k not in ('solution', 'diagnostic')}), flush=True)
    return row



PILOT_DIR=ROOT/'results/tcp_event_v1/gnn_local_pilot'
PILOT_CSV=PILOT_DIR/'results.csv'
PILOT_SUMMARY=PILOT_DIR/'summary.md'
PILOT_DATA=PILOT_DIR/'trajectory_supervision.pt'
PILOT_MODEL=ROOT/'models/tcp_event_v1/gnn_vns_br_trajectory_pilot.pt'
PILOT_FIELDS=('split','layout_id','geometry_seed','atomic_tasks','size_group','seed','scheme',
    'status','initial_cmax_s','first_initial_cmax_s','final_cmax_s','improvement_pct',
    'hga_cmax_s','gap_hga_pct','baseline_cmax_s','gap_baseline_pct','runtime_s',
    'native_evaluations','initial_source','initial_candidates','initial_distinct_candidates','initial_native_evaluations',
    'initial_runtime_s','rounds','accepted','perturbations','time_limit_s','states','labels','pairs','error')


def _pilot_settings(scheme):
    expanded=scheme in ('Neighborhood','Init+Neighborhood','Full','Trajectory')
    return BRConfig(alpha=12 if expanded else 8,anchors=16 if expanded else 12,
        candidates=60 if expanded else 40,top_k=5 if expanded else 3,max_rounds=200,
        perturbations=5 if expanded else 3,time_limit=20.,source_robots=2 if expanded else 1,
        initialization_mode='first_feasible' if scheme=='Neighborhood' else 'best_of_k',
        uncertainty_sampling=not expanded)


def _pilot_selection():
    """Fixed quantiles of the existing 0.5m inputs; never generate geometry."""
    import run_hga_k2_0p5m_train as existing
    train=existing.load_inputs()
    validation=existing.load_inputs(existing.VALIDATION,500)
    teachers=existing.read_teachers(train)
    hga={r['layout_id']:r for r in existing.read_csv(existing.VALIDATION_RESULTS/'hga_k2.csv')}
    baseline={r['layout_id']:r for r in existing.read_csv(existing.VALIDATION_RESULTS/'gnn_depths.csv')
              if int(r['gat_layers'])==2}
    old=read_results(path=INIT_CSV)
    excluded={split:{r['layout_id'] for r in old if r['split']==split}
              for split in ('train','validation')}
    excluded['train'].update(('train_12','train_04','train_27','train_35',
                              'train_36','train_29','train_28','train_14'))
    def select(items,counts,split):
        ordered=sorted(items,key=lambda item:(item['atoms'],item['name']))
        groups=np.array_split(np.arange(len(ordered)),3)
        selected=[]
        for group,count,label in zip(groups,counts,('small','medium','large')):
            eligible=[]
            for index in group:
                item=ordered[int(index)];name=item['name']
                if name in excluded[split]:continue
                if split=='train':
                    row=teachers.get(name,{})
                    usable=row.get('status')=='FEASIBLE' and row.get('route_available')=='1'
                else:
                    usable=all(rows.get(name,{}).get('status')=='FEASIBLE' for rows in (hga,baseline))
                if usable:eligible.append(item)
            if len(eligible)<count:raise ValueError(f'not enough {split}/{label} saved complete results')
            for index in np.linspace(0,len(eligible)-1,count,dtype=int):
                selected.append(dict(eligible[int(index)],size_group=label))
        return selected
    return select(train,(10,10,10),'train'),select(validation,(6,7,7),'validation'),teachers,hga,baseline


def _pilot_save_data(data):
    payload=io.BytesIO();torch.save(data,payload)
    if payload.tell()>=LIMIT:raise ValueError('pilot supervision would exceed 100MB')
    PILOT_DATA.parent.mkdir(parents=True,exist_ok=True)
    PILOT_DATA.write_bytes(payload.getvalue())


def _pilot_row(item,split,scheme,state=None,diagnostic=None):
    row=dict.fromkeys(PILOT_FIELDS,'')
    row.update(split=split,layout_id=item['name'],geometry_seed=item['geometry_seed'],
        atomic_tasks=item['atoms'],size_group=item['size_group'],seed=20261129,scheme=scheme)
    if state is None:return row
    diagnostic=diagnostic or {};initial=diagnostic.get('initialization',{})
    initial_value=diagnostic.get('initial_native_cmax_s')
    row.update(status=state.status.value,initial_cmax_s=initial_value,
        first_initial_cmax_s=initial.get('first_feasible_native_cmax_s'),
        final_cmax_s=state.value if state.feasible else None,
        improvement_pct=100*(initial_value-state.value)/initial_value if initial_value and state.feasible else None,
        runtime_s=diagnostic.get('search_runtime_s'),native_evaluations=diagnostic.get('native_evaluations'),
        initial_source=initial.get('source'),initial_candidates=initial.get('construction_attempts'),
        initial_distinct_candidates=initial.get('distinct_candidates'),
        initial_native_evaluations=initial.get('native_evaluations'),initial_runtime_s=initial.get('runtime_s'),
        rounds=diagnostic.get('rounds'),accepted=diagnostic.get('accepted'),
        perturbations=diagnostic.get('perturbations'),time_limit_s=20.)
    return row


def _pilot_collect(item,teacher,model):
    normalization=model.normalization
    teacher_workspace=FixedWorkspace(item['taskset'],CONFIG,normalization=normalization)
    teacher_state=teacher_workspace.restore(json.loads(teacher['solution']))
    if (not teacher_state.feasible or teacher_state.native_code!=0 or
        not math.isclose(teacher_state.value,float(teacher['native_cmax_s']),rel_tol=1.e-9,abs_tol=1.e-8)):
        raise ValueError(f"{item['name']}: saved teacher restoration disagrees")
    visited=[]
    def capture(workspace,state,event):
        if not state.feasible or state.native_code!=0 or not math.isfinite(state.value):
            raise ValueError('only true native-feasible states can enter the trajectory')
        visited.append((state,event))
    workspace,result,diagnostic=run_gnn_vns_br(item['taskset'],model,seed=20261129,
        settings=_pilot_settings('Trajectory'),config=CONFIG,state_callback=capture)
    # One teacher plus up to four different actually visited search states.
    chosen=[(teacher_state,['teacher'])]
    def retain(state,event):
        identity=tuple((tuple(r),tuple(d)) for r,d in zip(state.routes,state.bits))
        for prior,events in chosen:
            if identity==tuple((tuple(r),tuple(d)) for r,d in zip(prior.routes,prior.bits)):
                if event not in events:events.append(event)
                return
        if len(chosen)<5:chosen.append((state,[event]))
    for event in ('initial','improvement','perturbation','stagnation'):
        candidates=[s for s,e in visited if e==event]
        if candidates:retain(candidates[-1] if event!='initial' else candidates[0],event)
    for state,event in visited:retain(state,event)
    rng=random.Random(20261126);examples=[];states=[]
    stats=dict(states=0,pairs=0,FEASIBLE=0,DEADLOCK=0,INFEASIBLE=0,NUMERIC_FAILURE=0,
               candidate_native_evaluations=0,teacher_restore_evaluations=teacher_workspace.evaluations)
    for state,events in chosen:
        # Teacher timeline already restored once; all labels share the search workspace cache.
        workspace.validate(state.routes,state.bits)
        actions=candidate_actions(workspace,state,_pilot_settings('Trajectory'),rng)
        if not actions:continue
        before=workspace.evaluations
        outcomes=[workspace.evaluate(action.routes,action.bits) for action in actions]
        stats['candidate_native_evaluations']+=workspace.evaluations-before
        labels=torch.tensor([1. if outcome.feasible else -1. if
            outcome.status is ScheduleStatus.NUMERIC_FAILURE else 0. for outcome in outcomes])
        pairs=ranking_pairs(outcomes,rng,feasible_only=True)
        for outcome in outcomes:stats[outcome.status.value]+=1
        truth=dict(status=[outcome.status.value for outcome in outcomes],
            native_cmax_s=[outcome.value if outcome.feasible else None for outcome in outcomes],
            state_status=state.status.value,state_native_cmax_s=state.value,sources=events,
            routes=state.routes,bits=state.bits)
        examples.append((item['name'],local_graph(workspace,state,actions),pairs,labels,truth))
        states.append(dict(sources=events,native_cmax_s=state.value,actions=len(actions),pairs=len(pairs)))
        stats['states']+=1;stats['pairs']+=len(pairs)
    stats['search_native_evaluations']=diagnostic['native_evaluations']
    row=_pilot_row(item,'train','Trajectory',result,diagnostic)
    row.update(states=stats['states'],labels=sum(stats[k] for k in ('FEASIBLE','DEADLOCK','INFEASIBLE','NUMERIC_FAILURE')),
               pairs=stats['pairs'])
    return dict(layout_id=item['name'],geometry_seed=item['geometry_seed'],size_group=item['size_group'],
        examples=pack_k2_examples(examples),states=states,stats=stats,row=row)


def _pilot_data_stage(train,validation,teachers,model):
    keys=lambda items:[dict(layout_id=i['name'],geometry_seed=i['geometry_seed'],
                            atomic_tasks=i['atoms'],size_group=i['size_group']) for i in items]
    data=(torch.load(PILOT_DATA,map_location='cpu',weights_only=False) if PILOT_DATA.exists() else
        dict(train_selection=keys(train),validation_selection=keys(validation),records=[],
             settings=asdict(_pilot_settings('Trajectory')),normalization=asdict(model.normalization),
             seed=20261129,training_seed=20261126,train_layouts=[],
             held_train_layouts=sorted(i['name'] for i in train)[::5]))
    if data['train_selection']!=keys(train) or data['validation_selection']!=keys(validation):
        raise ValueError('saved pilot selection differs from current fixed selection')
    held=set(data['held_train_layouts']);data['train_layouts']=sorted(i['name'] for i in train if i['name'] not in held)
    saved={record['layout_id'] for record in data['records']}
    csv_saved={r['layout_id'] for r in read_results(path=PILOT_CSV) if r['split']=='train'}
    for record in data['records']:
        if record['layout_id'] not in csv_saved:
            append_result(record['row'],path=PILOT_CSV,fieldnames=PILOT_FIELDS)
    for item in train:
        if item['name'] in saved:continue
        started=time.perf_counter();record=_pilot_collect(item,teachers[item['name']],model)
        record['label_collection_runtime_s']=time.perf_counter()-started
        data['records'].append(record);_pilot_save_data(data)
        append_result(record['row'],path=PILOT_CSV,fieldnames=PILOT_FIELDS)
        print('BR_PILOT_DATA',json_text(dict(completed=len(data['records']),layout_id=item['name'],
            **record['stats'],runtime_s=record['label_collection_runtime_s'],bytes=PILOT_DATA.stat().st_size)),flush=True)
    return data


def _pilot_train_stage(data,model,checkpoint):
    import copy
    from mrta_search.gnn_vns_br import train_feasibility_ranker
    expected={item['layout_id'] for item in data['train_selection']}
    actual={record['layout_id'] for record in data['records'] if record['examples']}
    if len(expected)!=30 or len(data['records'])!=30 or actual!=expected:
        raise ValueError('complete supervision from the selected 30 TRAIN layouts is required')
    if PILOT_MODEL.exists():
        restored,saved=load_model('scale1000',path=PILOT_MODEL)
        learning=saved['learning']['full_gnn']
        if set(learning['train_layouts'])|set(learning['held_train_layouts'])!=expected:
            raise ValueError('existing pilot model was trained on a different layout cohort')
        return restored,saved
    examples=[example for record in data['records'] for example in unpack_k2_examples(record['examples'])]
    started=time.perf_counter()
    tuned,learning=train_feasibility_ranker(examples,layout_ids=[r['layout_id'] for r in data['records']],
        seed=20261126,epochs=12,learning_rate=1.e-4,initial_model=model,
        progress=lambda tag,row:print(tag,json_text(row),flush=True))
    updated=copy.deepcopy(checkpoint)
    updated.update(dataset='scale1000_0p5m_trajectory_pilot',settings=asdict(_pilot_settings('Full')),
                   teacher='HGA-K2 + native-feasible search trajectories')
    updated['models']['full_gnn']={k:v.detach().cpu().clone() for k,v in tuned.state_dict().items()}
    updated['learning']['full_gnn']=learning
    updated['training']=dict(epochs=12,seed=20261126,training_s=time.perf_counter()-started,
        total_offline_s=time.perf_counter()-started,incremental_source=str(WEIGHTS.relative_to(ROOT)),
        training_threads=1,validation_used_for_labels=False,test_used_for_labels=False,
        states=sum(r['stats']['states'] for r in data['records']),
        pairs=sum(r['stats']['pairs'] for r in data['records']))
    _save_training_checkpoint(PILOT_MODEL,updated,tuned.state_dict(),examples[0][:3])
    return load_model('scale1000',path=PILOT_MODEL)


def _pilot_validation_stage(validation,hga,baseline,original,tuned):
    done={(r['layout_id'],r['scheme']) for r in read_results(path=PILOT_CSV) if r['split']=='validation'}
    for item in validation:
        name=item['name'];reference=float(hga[name]['native_cmax_s']);old=baseline[name]
        if (name,'Baseline') not in done:
            row=_pilot_row(item,'validation','Baseline')
            row.update(status=old['status'],final_cmax_s=old['native_cmax_s'],
                hga_cmax_s=reference,gap_hga_pct=100*(float(old['native_cmax_s'])/reference-1),
                baseline_cmax_s=old['native_cmax_s'],gap_baseline_pct=0.,runtime_s=old['runtime_s'],
                native_evaluations=old['native_evaluations'],rounds=old['iterations'],
                time_limit_s=json.loads(old['parameters'])['time_limit'])
            append_result(row,path=PILOT_CSV,fieldnames=PILOT_FIELDS)
        for scheme in ('Init','Neighborhood','Init+Neighborhood','Full'):
            if (name,scheme) in done:continue
            row=_pilot_row(item,'validation',scheme);tick=time.perf_counter()
            try:
                workspace,state,diagnostic=run_gnn_vns_br(item['taskset'],tuned if scheme=='Full' else original,
                    seed=20261129,settings=_pilot_settings(scheme),config=CONFIG)
                row=_pilot_row(item,'validation',scheme,state,diagnostic)
                if state.feasible:
                    row.update(hga_cmax_s=reference,gap_hga_pct=100*(state.value/reference-1),
                        baseline_cmax_s=old['native_cmax_s'],gap_baseline_pct=100*(state.value/float(old['native_cmax_s'])-1))
            except Exception as error:
                row.update(status='ERROR',error=f'{type(error).__name__}: {error}',runtime_s=time.perf_counter()-tick)
            append_result(row,path=PILOT_CSV,fieldnames=PILOT_FIELDS)
            print('BR_PILOT_RESULT',json_text(row),flush=True)


def _pilot_summary_stage():
    rows=read_results(path=PILOT_CSV)
    data=torch.load(PILOT_DATA,map_location='cpu',weights_only=False) if PILOT_DATA.exists() else None
    checkpoint=torch.load(PILOT_MODEL,map_location='cpu',weights_only=False) if PILOT_MODEL.exists() else None
    lines=['# GNN-VNS-BR 本地轨迹 Pilot','',
        '仅使用已有0.5m TRAIN/VALIDATION；固定seed=20261129。无教师重跑、无标签75分片重建、无原GAT-2重跑、无TEST/HPC。',
        'Baseline直接复用历史GAT-2结果，其上限180秒，实际时间列直接保留；新四方案统一20秒含最多5秒初始化。因此历史Baseline并非严格同上限消融。',
        '历史Baseline未保存初始Cmax，留空；First Feasible与Best-of-6的初值配对取同seed的新Neighborhood与Init记录。',
        '失败Cmax为空；DEADLOCK不表示物理不可行；复用原生评价数组，无最终重复调度。','',
        '|方案|完成/20|可行率|Cmax均值/中位(s)|对原GAT-2胜/平/负|对HGA-K2胜/平/负|时间均值/中位(s)|原生评价均值|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    def numbers(group,key):return [float(r[key]) for r in group if r.get(key) not in ('',None)]
    def wl(group,key):
        differences=[float(r['final_cmax_s'])-float(r[key]) for r in group if r.get(key) not in ('',None) and r.get('final_cmax_s') not in ('',None)]
        return f"{sum(d< -1.e-7 for d in differences)}/{sum(abs(d)<=1.e-7 for d in differences)}/{sum(d>1.e-7 for d in differences)}"
    def avgmed(values):return f'{np.mean(values):.3f}/{median(values):.3f}' if values else '—'
    for scheme in ('Baseline','Init','Neighborhood','Init+Neighborhood','Full'):
        group=[r for r in rows if r['split']=='validation' and r['scheme']==scheme]
        feasible=[r for r in group if r['status']=='FEASIBLE']
        calls=numbers(group,'native_evaluations')
        lines.append(f"|{scheme}|{len(group)}/20|{100*len(feasible)/len(group) if group else 0:.1f}%|{avgmed(numbers(feasible,'final_cmax_s'))}|{wl(feasible,'baseline_cmax_s')}|{wl(feasible,'hga_cmax_s')}|{avgmed(numbers(group,'runtime_s'))}|{np.mean(calls) if calls else 0:.1f}|")
    new={(r['layout_id'],r['scheme']):r for r in rows if r['split']=='validation'}
    paired=[(r,new[(name,'Init')]) for (name,scheme),r in new.items()
            if scheme=='Neighborhood' and (name,'Init') in new and r['initial_cmax_s'] and new[(name,'Init')]['initial_cmax_s']]
    lines.extend(['','## 初始化配对','',f'VALIDATION实际配对 {len(paired)}/20。'])
    if paired:
        first=[float(a['initial_cmax_s']) for a,b in paired];best=[float(b['initial_cmax_s']) for a,b in paired]
        lines.extend([f'First Feasible初始Cmax均值/中位：{avgmed(first)}；Best-of-6：{avgmed(best)}。',
            f'Best-of-6胜/平/负：{sum(b<a-1.e-7 for a,b in zip(first,best))}/{sum(abs(b-a)<=1.e-7 for a,b in zip(first,best))}/{sum(b>a+1.e-7 for a,b in zip(first,best))}；平均配对变化 {np.mean([100*(b/a-1) for a,b in zip(first,best)]):.3f}%。'])
        first_rows=[r for r in rows if r['split']=='validation' and r['scheme']=='Neighborhood']
        best_rows=[r for r in rows if r['split']=='validation' and r['scheme']=='Init']
        lines.extend([f"初始化可行数：First Feasible {sum(bool(r['initial_cmax_s']) for r in first_rows)}/20；Best-of-6 {sum(bool(r['initial_cmax_s']) for r in best_rows)}/20。",
            f"两者初始化原生调用均值：{np.mean(numbers(first_rows,'initial_native_evaluations')):.1f}/{np.mean(numbers(best_rows,'initial_native_evaluations')):.1f}；初始化秒均值：{np.mean(numbers(first_rows,'initial_runtime_s')):.6f}/{np.mean(numbers(best_rows,'initial_runtime_s')):.6f}。",
            'initial_candidates表示实际构造尝试数，initial_distinct_candidates表示去重后的完整方案数；并不保证存在6个可行方案。'])
    train_rows=[r for r in rows if r['split']=='train' and r['scheme']=='Trajectory']
    train_first=numbers(train_rows,'first_initial_cmax_s');train_best=numbers(train_rows,'initial_cmax_s')
    if train_rows:
        lines.extend([f'TRAIN首个可行/Best-of-6初值有效数：{len(train_first)}/30、{len(train_best)}/30；初始Cmax均值/中位：{avgmed(train_first)}、{avgmed(train_best)}。',
            'TRAIN的首个可行值是同一次Best-of-6构造中先遇到的原生可行方案，无额外初始化调度。'])
    if data:
        totals={key:sum(r['stats'].get(key,0) for r in data['records']) for key in
                ('states','pairs','FEASIBLE','DEADLOCK','INFEASIBLE','NUMERIC_FAILURE','candidate_native_evaluations')}
        total_labels=sum(totals[k] for k in ('FEASIBLE','DEADLOCK','INFEASIBLE','NUMERIC_FAILURE'))
        sources={key:sum(key in example[4]['sources'] for record in data['records'] for example in record['examples'])
                 for key in ('teacher','initial','improvement','perturbation','stagnation')}
        lines.extend(['','## 训练数据与微调','',f"实际TRAIN {len(data['records'])}/30；每组最多5个不同完整可行状态，共{total_labels}个候选标签。统计：`{json_text(totals)}`。",
            f"完整layout划分训练/内部留出：{len(data['train_layouts'])}/{len(data['held_train_layouts'])}。A教师、B最佳初始化及C实际改进/扰动/停滞状态按路线与方向去重。",
            f"来源标记计数：`{json_text(sources)}`；同一路线可兼具多个访问事件标记，不能将标记数相加当成状态数。",
            '候选由推理共用的candidate_actions生成，双源每邻域共享60；失败候选无Cmax，NUMERIC_FAILURE=-1不入排序；pair只比较两FEASIBLE。'])
        lines.extend(['','固定样本：',f"TRAIN：{', '.join(i['layout_id'] for i in data['train_selection'])}",
            f"VALIDATION：{', '.join(i['layout_id'] for i in data['validation_selection'])}"])
    if checkpoint:
        learning=checkpoint['learning']['full_gnn'];selected=learning['history'][learning['selected_epoch']-1]
        lines.extend(['',f"原GAT-2权重增量微调12轮，lr=1e-4，两层hidden64/heads4和12/4/16维特征不变。最佳epoch={learning['selected_epoch']}，训练秒={checkpoint['training']['training_s']:.3f}。",
            f"初始内部留出指标：`{json_text(learning.get('initial_held_metrics',{}))}`；最佳epoch指标：`{json_text(selected)}`。",
            '内部留出排序改善须与独立搜索Cmax结果分别判断，不能以训练拟合推断超越教师。'])
    def comparison(scheme,reference):
        pairs=[(r,new[(name,reference)]) for (name,kind),r in new.items() if kind==scheme
            and (name,reference) in new and r['final_cmax_s'] and new[(name,reference)]['final_cmax_s']]
        deltas=[float(a['final_cmax_s'])-float(b['final_cmax_s']) for a,b in pairs]
        change=[100*(float(a['final_cmax_s'])/float(b['final_cmax_s'])-1) for a,b in pairs]
        tally=f"{sum(d< -1.e-7 for d in deltas)}/{sum(abs(d)<=1.e-7 for d in deltas)}/{sum(d>1.e-7 for d in deltas)}"
        return len(pairs),tally,float(np.mean(change)) if change else None
    lines.extend(['','## 搜索改善与配对解释','',
        '配对变化=100×mean((本方案Cmax−同例参考Cmax)/同例参考Cmax)，正数表示变差；它与两个Cmax总体均值的比值不同。',
        '|方案|初始到最终平均改善|对原GAT-2平均配对变化|对HGA-K2平均配对差距|',
        '|---|---:|---:|---:|'])
    for scheme in ('Init','Neighborhood','Init+Neighborhood','Full'):
        group=[r for r in rows if r['split']=='validation' and r['scheme']==scheme and r['final_cmax_s']]
        if group:
            lines.append(f"|{scheme}|{np.mean(numbers(group,'improvement_pct')):.3f}%|{np.mean(numbers(group,'gap_baseline_pct')):+.3f}%|{np.mean(numbers(group,'gap_hga_pct')):+.3f}%|")
    for scheme,reference in (('Init+Neighborhood','Init'),('Full','Init+Neighborhood')):
        count,tally,change=comparison(scheme,reference)
        if count:lines.append(f'{scheme} 对 {reference}：{count}例，胜/平/负={tally}，平均配对变化={change:+.3f}%。')
    lines.extend(['',
        'Best-of-6继续使用同一seed的随机流完成后续构造，额外消耗的随机数会改变之后的锚点/探索序列。因此初值相同时，Init与Baseline或Neighborhood的终值差异不能归为初始化Cmax改善。',
        '扩展邻域同时调整源机器人、alpha、anchors、候选数、Top-K、扰动数，并按本轮要求关闭不确定性替换、严格评价Top-5；本实验评价整个扩展配置，不能单独识别双源的因果贡献。'])
    if all(sum(r['split']=='validation' and r['scheme']==scheme for r in rows)==20
           for scheme in ('Baseline','Init','Neighborhood','Init+Neighborhood','Full')):
        full_count,full_tally,full_change=comparison('Full','Baseline')
        _,neighborhood_tally,neighborhood_change=comparison('Init+Neighborhood','Init')
        _,tuned_tally,tuned_change=comparison('Full','Init+Neighborhood')
        no_initial_gain=bool(paired) and all(abs(float(a['initial_cmax_s'])-float(b['initial_cmax_s']))<=1.e-7 for a,b in paired)
        lines.extend(['','## 最终判断','',
            ('1. Best-of-6暂不作为默认：本批初值完全相同，初始化多做约一倍原生调用；保留消融入口。' if no_initial_gain else
             '1. Best-of-6的初值收益以以上逐例配对为准，需同时权衡实际初始化时间与调用。'),
            f"2. 轨迹监督改善内部留出拟合；独立Full对未微调Init+Neighborhood为{tuned_tally}，配对平均{tuned_change:+.3f}%，没有稳定的最终Cmax收益。",
            f"3. 双机器人扩展配置对相同Best-of-6的Init为{neighborhood_tally}，配对平均{neighborhood_change:+.3f}%，本批不支持作为质量升级。",
            f"4. Full对原GAT-2为{full_tally}，平均配对变化{full_change:+.3f}%；{'没有实际总体提升' if full_change>=0 else '平均配对Cmax有所改善，但仍须考虑单seed和历史预算差异'}。",
            '5. 暂不建议迁移HPC直接扩量。先解决可行初值多样性、由两台活跃机器人转向更多机器人时的协调重分配，以及有限Top-K中可行改进动作的命中。',
            'spatial静态构造优先每轨单机器人以降低冲突；空目标路线主要靠M1启动，而其他交换邻域需要非空目标，限制了单步可行重分配的连接性。这是基于实现与本批初值的瓶颈推断，不是物理不可行证明。',
            '本CSV未保存逐构造native状态，不能从全选spatial推断其他构造全部失败；训练状态/候选的真实分类见已保存监督数据。'])
    lines.extend(['','## 实现与执行','',
        '- src/mrta_search/gnn_vns_br.py：initialize_feasible两模式、candidate_actions双源共享预算、run_gnn_vns_br可行轨迹回调和全局最优保留、train_feasibility_ranker原权重微调。',
        '- scripts/run_gnn_vns_br.py：build_k2_supervision只以可行状态继续，新增现有入口的pilot阶段、固定选择、监督保存/续跑、微调及四新方案实测。',
        '- tests/test_gnn_initialization.py覆盖选优/去重/截止、双源预算、严格Top-5、失败状态过滤、扰动保优和增量训练；tests/test_baseline_common.py仅修正旧mock的native_code。',
        '- 指定解释器D:\\pybullet_test\\.venv\\Scripts\\python.exe，在DRL下执行；每进程Numba/BLAS/Torch单线程。合成小例JIT预热不计入单例搜索时间，未追加最终调度。',
        '- 复用命令：python -B -u -X utf8 scripts/run_gnn_vns_br.py pilot-all；已保存layout/方案会跳过。仅刷新汇总用pilot-summary，不运行算法。'])
    lines.extend(['','## HPC复制清单（本轮未迁移）','',
        '- 代码：DRL/src/原有Python包（含当前mrta_search、mrta_baselines、mrta_reference），scripts/run_gnn_vns_br.py、run_fixed_taskset_experiment.py、run_hga_k2_0p5m_train.py、run_hga_tcp_candidate_cap_2_validation_100.py，以及项目现有pyproject.toml依赖说明。',
        '- 模型：models/tcp_event_v1/gnn_vns_br_hga_k2_0p5m.pt、gnn_vns_br_trajectory_pilot.pt。',
        '- 数据：本目录trajectory_supervision.pt、results.csv；data/weld_layout/scale1000_0p5m/train.jsonl和validation.jsonl；results/tcp_event_v1/hga_k2_0p5m_teachers/teachers.csv；results/tcp_event_v1/hga_k2_0p5m_validation/hga_k2.csv和gnn_depths.csv。',
        '- 若复现同一选样还需results/tcp_event_v1/gnn_initialization/initialization.csv，用于排除此前50/100组；无需复制TEST或其他历史实验产物。',
        '- 本阶段不需要复制或重建75份旧标签分片。',''])
    text='\n'.join(lines)
    if len(text.encode('utf-8'))>=LIMIT:raise ValueError('summary exceeds 100MB')
    PILOT_SUMMARY.write_text(text,encoding='utf-8')
    print('BR_PILOT_SUMMARY',str(PILOT_SUMMARY),flush=True)


def local_pilot(args):
    if args.stage=='pilot-summary':
        _pilot_summary_stage();return
    train,validation,teachers,hga,baseline=_pilot_selection()
    print('BR_PILOT_SELECTION',json_text(dict(train=[i['name'] for i in train],
        validation=[i['name'] for i in validation],train_atoms=[i['atoms'] for i in train],
        validation_atoms=[i['atoms'] for i in validation])),flush=True)
    if args.pilot_check_only:return
    _initialization_warmup()
    original,checkpoint=load_model('scale1000',path=WEIGHTS)
    if args.stage in ('pilot-data','pilot-all'):
        data=_pilot_data_stage(train,validation,teachers,original)
    else:
        data=torch.load(PILOT_DATA,map_location='cpu',weights_only=False)
    if args.stage in ('pilot-train','pilot-all'):
        tuned,_=_pilot_train_stage(data,original,checkpoint)
        # The warm-start object was trained in place; reload unchanged original weights for ablations.
        original,_=load_model('scale1000',path=WEIGHTS)
    elif args.stage=='pilot-validate':
        tuned,_=load_model('scale1000',path=PILOT_MODEL)
    if args.stage in ('pilot-validate','pilot-all'):
        _pilot_validation_stage(validation,hga,baseline,original,tuned)
    _pilot_summary_stage()


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('stage',choices=('init-only','pilot-data','pilot-train','pilot-validate','pilot-summary','pilot-all'))
    parser.add_argument('--dataset',choices=('original','scale1000'),default='scale1000')
    parser.add_argument('--layouts',nargs='+')
    parser.add_argument('--init-split',choices=('train','validation','all'),default='train')
    parser.add_argument('--init-limit',type=int)
    parser.add_argument('--init-time-limit',type=float,default=5.)
    parser.add_argument('--init-evaluations',type=int,default=32)
    parser.add_argument('--init-workers',type=int,default=1)
    parser.add_argument('--init-retry-failed',action='store_true')
    parser.add_argument('--init-rerun-all',action='store_true')
    parser.add_argument('--pilot-check-only',action='store_true')
    args=parser.parse_args()
    if (args.init_retry_failed or args.init_rerun_all) and args.init_split!='train':
        parser.error('retry options are TRAIN-only')
    set_num_threads(1);torch.set_num_threads(1)
    if args.stage.startswith('pilot-'):
        local_pilot(args)
        return
    initialization_experiment(args)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:raise SystemExit(130)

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
        if identity in seen or current.status is ScheduleStatus.NUMERIC_FAILURE:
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
        usable=[state for state in outcomes if state.status is not ScheduleStatus.NUMERIC_FAILURE]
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



def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('stage',choices=('init-only',))
    parser.add_argument('--dataset',choices=('original','scale1000'),default='scale1000')
    parser.add_argument('--layouts',nargs='+')
    parser.add_argument('--init-split',choices=('train','validation','all'),default='train')
    parser.add_argument('--init-limit',type=int)
    parser.add_argument('--init-time-limit',type=float,default=5.)
    parser.add_argument('--init-evaluations',type=int,default=32)
    parser.add_argument('--init-workers',type=int,default=1)
    parser.add_argument('--init-retry-failed',action='store_true')
    parser.add_argument('--init-rerun-all',action='store_true')
    args=parser.parse_args()
    if (args.init_retry_failed or args.init_rerun_all) and args.init_split!='train':
        parser.error('retry options are TRAIN-only')
    set_num_threads(1);torch.set_num_threads(1)
    initialization_experiment(args)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:raise SystemExit(130)

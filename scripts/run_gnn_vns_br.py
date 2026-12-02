"""GNN-VNS-BR training, three ranking controls and fixed-budget experiments."""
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
from statistics import mean, median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

import numpy as np
import torch
from numba import get_num_threads, set_num_threads

from mrta_reference.scope import FORMAL_SCOPE_V2, TCP_SCOPE_V1
from mrta_reference.fixed_taskset import generate_taskset
from mrta_reference.model import ParentWeld, ScheduleStatus, TCP_SCIENTIFIC_CONFIG_V1
from mrta_search.gnn_vns_br import (
    ACTION_FEATURES, EDGE_FEATURES, EDGE_RELATIONS, MODEL_VARIANTS, NODE_FEATURES, ROBOT_FEATURES,
    BRConfig, FeatureConfig, FixedWorkspace, LocalGraph,
    candidate_actions, local_graph, make_ranker, ranking_pairs, run_gnn_vns_br, train_ranker,
)
if 'deadlock-diagnose' in sys.argv:
    os.environ.setdefault('MRTA_SCIENCE_VERSION','native_priority')

from run_fixed_taskset_experiment import (
    CONFIG, FIELDS, LIMIT, REPORT, RESULTS, SEEDS, json_text, load_tasksets,
    read_rows as read_baselines, solution_record,
    TEACHER_RESULTS, feasible_teacher, teacher_coverage, scale3000_tasksets, hga_training_selection,
    restore_solution, SCIENCE_VERSION, EXPERIMENT_SCOPE,
)

WEIGHTS = ROOT / 'models/gnn_vns_br_atomic_16d.pt'
CSV = ROOT / 'results/native_priority/new_dataset_final/gnn_vns_br_atomic_16d.csv'
SCALE_WEIGHTS = ROOT / 'models/gnn_vns_br_atomic_16d_scale3000.pt'
SCALE_CSV = ROOT / 'results/native_priority/new_dataset_final/gnn_vns_br_atomic_16d_scale3000.csv'
SCALE_DATA = ROOT / 'data/weld_layout/scale1000'
DEPTH_CSV = ROOT / 'results/native_priority/gnn_depth_sensitivity_validation.csv'
DEPTH_FIELDS = ('gat_layers','split','layout_id','seed','status','cmax_s','native_cmax_s','runtime_s',
                'coordination_calls','rounds','termination_reason','selected_epoch','error')
DEADLOCK_CSV = ROOT / 'results/native_priority/gnn_deadlock_diagnosis.csv'
if CONFIG.tcp_constraints:
    WEIGHTS = ROOT/'models/tcp_event_v1/gnn_vns_br_atomic_16d.pt'
    SCALE_WEIGHTS = ROOT/'models/tcp_event_v1/gnn_vns_br_atomic_16d_scale3000.pt'
    CSV = ROOT/'results/tcp_event_v1/new_dataset_final/gnn_vns_br_atomic_16d.csv'
    SCALE_CSV = ROOT/'results/tcp_event_v1/new_dataset_final/gnn_vns_br_atomic_16d_scale3000.csv'
    DEPTH_CSV = ROOT/'results/tcp_event_v1/gnn_depth_sensitivity_validation.csv'
    DEADLOCK_CSV = ROOT/'results/tcp_event_v1/gnn_deadlock_diagnosis.csv'
DEADLOCK_FLAGS = ('same_rail_initial_order_conflict','same_rail_initial_tcp_conflict',
    'upper_both_priorities_failed','lower_both_priorities_failed','has_wait_conflict',
    'wait_conflict_same_rail_order','wait_conflict_tcp','decisive_wait_conflict',
    'cross_rail_initial_conflict','cross_rail_operation_conflict','cross_rail_wait_conflict')
DEADLOCK_EVENTS = ('upper_initial','upper_forward','upper_reverse','lower_initial','lower_forward',
                   'lower_reverse','cross_rail')
DEADLOCK_FIELDS = ('layout_id','gat_layers','split','seed','original_status','reproduced_status',
    'reproduction_result','upper_pair_status','lower_pair_status',
    *(f'{name}_failure' for name in DEADLOCK_EVENTS),'failure_stage','failure_reason',*DEADLOCK_FLAGS,
    'blocked_robot','blocker_robot','blocked_operation_kind','blocker_operation_kind',
    'blocked_weld_id','blocker_weld_id','conflict_start','conflict_end','wait_start','wait_end',
    'tcp_start','tcp_end','runtime_s','original_rounds','rounds','original_coordination_calls',
    'coordination_calls','search_counters_match','termination_reason','selected_epoch','error')
OUTPUT_FIELDS = ('trial', *FIELDS)
SCALE_FIELDS = ('dataset', 'variant', *OUTPUT_FIELDS)
SECTION = '\n## GNN-VNS-BR 边特征与搜索改进（TRAIN Smoke）\n'
SCALE_SECTION = '\n## GNN-VNS-BR scale1000训练、消融与正式实验\n'
INIT_CSV = ROOT / 'results/tcp_event_v1/gnn_initialization/initialization.csv'
INIT_SUMMARY = INIT_CSV.with_name('summary.md')
INIT_FIELDS = ('split', 'layout_id', 'seed', 'attempt', 'atomic_tasks', 'status', 'cmax_s',
               'runtime_s', 'native_evaluations', 'failure_reason', 'covered_atoms',
               'completed_posts', 'initial_conflict_evaluations', 'deadlock_evaluations',
               'numeric_failure_evaluations', 'structural_invalid_evaluations',
               'time_limit_s', 'evaluation_budget', 'repair_evaluations', 'repair_operation')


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


def selected_training_tasksets(dataset='original', layouts=None):
    """Validate an optional TRAIN-only selection before generating any labels."""
    if layouts is None:
        yield from training_tasksets(dataset)
        return
    requested = tuple(layouts)
    if not requested or len(requested) != len(set(requested)):
        raise ValueError('TRAIN layout selection must be nonempty and contain no duplicates')
    selected = {}
    for name, taskset in training_tasksets(dataset):
        if name in requested:
            if name in selected:
                raise ValueError(f'duplicate TRAIN layout: {name}')
            selected[name] = taskset
    missing = sorted(set(requested) - selected.keys())
    if missing:
        raise ValueError(f'unknown TRAIN layouts: {missing}')
    yield from ((name, selected[name]) for name in requested)


def read_training_teachers(layouts=None):
    """Read completed saved teachers; never substitute another Cmax field."""
    teachers = {}
    for method in ('wag_vns', 'hga'):
        rows = [*read_baselines(method, historical=True), *read_baselines(method),
                *read_baselines(method, directory=TEACHER_RESULTS)]
        for row in rows:
            if (not feasible_teacher(row,method)
                    or (layouts is not None and row.get('layout_id') not in layouts)):
                continue
            value = float(row['native_cmax_s'])
            key = row['layout_id'], method
            old = teachers.get(key)
            if old is None or value < float(old['native_cmax_s']):
                teachers[key] = row
    return teachers


def check_training_teachers(tasksets=None, original_ids=None):
    """Validate full TRAIN coverage before creating labels or training a model."""
    if tasksets is None:
        tasksets, original_ids = scale3000_tasksets()
    names = {name for name,_ in tasksets}
    if len(tasksets) != 3000 or len(names) != 3000 or original_ids is None or len(original_ids) != 40:
        raise ValueError('full training requires 3000 unique TRAIN layouts including the original 40')
    targets = dict(wag_vns=names,hga=hga_training_selection(tasksets,original_ids))
    by_name = dict(tasksets)
    summaries, invalid = {}, {}
    for method,selected in targets.items():
        completed, summary = teacher_coverage(method,selected)
        summary['original_completed'] = len(original_ids & completed.keys())
        summary['invalid_feasible_teachers'] = sorted(name for name,row in completed.items()
                if row['status']=='FEASIBLE' and not feasible_teacher(row,method))
        for name,row in completed.items():
            if row['status'] != 'FEASIBLE' or name in summary['invalid_feasible_teachers']:
                continue
            try:
                # Existing canonicalization checks atom coverage/assignment;
                # this is structural validation, with no scheduling call.
                restore_solution(by_name[name],row)
            except (ValueError,TypeError,KeyError,IndexError):
                summary['invalid_feasible_teachers'].append(name)
        summary['invalid_feasible_teachers'].sort()
        summaries[method] = summary
        print('BR_TEACHER_COVERAGE',json_text(summary),flush=True)
        if summary['missing'] or summary['duplicate_complete_keys'] or summary['invalid_feasible_teachers']:
            invalid[method] = {k:summary[k] for k in ('missing','duplicate_complete_keys','invalid_feasible_teachers')}
    if invalid:
        raise ValueError(f'incomplete or invalid TRAIN teacher coverage; no labels/training started: {json_text(invalid)}')
    return summaries


def read_results(dataset='original', *, path=None):
    path = path or (SCALE_CSV if dataset == 'scale1000' else CSV)
    if not path.exists():
        return []
    csv.field_size_limit(LIMIT)
    text = path.read_text(encoding='utf-8')
    if text and not text.endswith('\n'):
        text = text.rsplit('\n', 1)[0] + '\n'
    return list(csv.DictReader(io.StringIO(text)))


def append_result(row, dataset='original', *, path=None, fieldnames=None):
    path = path or (SCALE_CSV if dataset == 'scale1000' else CSV)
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


def _supervision_stats(dataset, layouts, settings):
    stats = dict(source_split='train', dataset=dataset, teacher_solutions=0, greedy_initializations=0,
                 generated_states=0, states=0, candidate_labels=0, feasible_labels=0,
                 deadlock_labels=0, structural_infeasible_labels=0, numeric_failure_labels=0,
                 pairs=0, duplicate_states_skipped=0, uninformative_states=0,
                 layouts=[], state_sources={'wag_vns':0, 'hga':0, 'greedy':0},
                 skipped_state_statuses={'INFEASIBLE':0, 'NUMERIC_FAILURE':0},
                 perturbed_states=0, candidate_parameters=asdict(settings))
    stats.update(requested_layouts=list(layouts) if layouts is not None else None,
                 teacher_solutions_by_method={'wag_vns': 0, 'hga': 0},
                 skipped_teachers={'wag_vns': 0, 'hga': 0},
                 teacher_state_statuses={status.value: 0 for status in ScheduleStatus},
                 native_evaluations=0, candidate_native_evaluations=0)
    return stats


def _build_supervision_serial(*, seed=20261126, states_per_source=2, settings=BRConfig(),
                              dataset='original', normalization=None, layouts=None, progress=print,
                              tasksets=None, teachers=None, allow_empty=False):
    """The existing label algorithm, run locally on supplied TRAIN layouts."""
    rng = random.Random(seed)
    normalization = normalization or fit_training_normalization(dataset)
    tasksets = selected_training_tasksets(dataset, layouts) if tasksets is None else tasksets
    if layouts is not None:
        tasksets = list(tasksets)
    teachers = read_training_teachers(layouts) if teachers is None else teachers
    examples = []
    stats = _supervision_stats(dataset, layouts, settings)
    started = time.perf_counter()
    for name, taskset in tasksets:
        workspace = FixedWorkspace(taskset, CONFIG, normalization=normalization)
        identities = set()
        sources = []
        for method in ('wag_vns', 'hga'):
            row = teachers.get((name, method))
            if row is not None:
                try:
                    restored = workspace.restore(json.loads(row['solution']))
                except (ValueError, TypeError, KeyError, IndexError):
                    stats['skipped_teachers'][method] += 1
                    continue
                stats['teacher_state_statuses'][restored.status.value] += 1
                if restored.status not in (ScheduleStatus.FEASIBLE, ScheduleStatus.DEADLOCK):
                    stats['skipped_teachers'][method] += 1
                    continue
                sources.append((method, restored))
                stats['teacher_solutions'] += 1
                stats['teacher_solutions_by_method'][method] += 1
        # Offline labels use the same bounded construction attempts. Do not
        # let worker startup/JIT contention change which attempts are made.
        greedy = workspace.initialize(rng, settings, math.inf)
        if greedy is not None:
            sources.append(('greedy', greedy))
            stats['greedy_initializations'] += 1
        for source, initial in sources:
            current = initial
            for perturbation in range(states_per_source):
                if current.status not in (ScheduleStatus.FEASIBLE, ScheduleStatus.DEADLOCK):
                    stats['skipped_state_statuses'][current.status.value] += 1
                    break
                actions = candidate_actions(workspace, current, settings, rng)
                if perturbation and actions:
                    action = rng.choice(actions)
                    current = workspace.evaluate(action.routes, action.bits)
                    if current.status not in (ScheduleStatus.FEASIBLE, ScheduleStatus.DEADLOCK):
                        stats['skipped_state_statuses'][current.status.value] += 1
                        break
                    actions = candidate_actions(workspace, current, settings, rng)
                identity = tuple((tuple(r), tuple(d)) for r, d in zip(current.routes, current.bits))
                if identity in identities:
                    stats['duplicate_states_skipped'] += 1
                    continue
                identities.add(identity)
                stats['generated_states'] += 1
                if not actions:
                    continue
                before = workspace.evaluations
                evaluated = [workspace.evaluate(a.routes, a.bits) for a in actions]
                stats['candidate_native_evaluations'] += workspace.evaluations - before
                pairs = ranking_pairs(evaluated, rng)
                stats['candidate_labels'] += len(evaluated)
                stats['feasible_labels'] += sum(s.feasible for s in evaluated)
                stats['deadlock_labels'] += sum(s.status is ScheduleStatus.DEADLOCK for s in evaluated)
                stats['structural_infeasible_labels'] += sum(s.status is ScheduleStatus.INFEASIBLE for s in evaluated)
                stats['numeric_failure_labels'] += sum(s.status is ScheduleStatus.NUMERIC_FAILURE for s in evaluated)
                if not len(pairs):
                    stats['uninformative_states'] += 1
                    continue
                examples.append((name, local_graph(workspace, current, actions), pairs))
                stats['states'] += 1
                stats['state_sources'][source] += 1
                stats['perturbed_states'] += int(perturbation > 0)
                stats['pairs'] += len(pairs)
        stats['layouts'].append(name)
        stats['native_evaluations'] += workspace.evaluations
        if progress is not None:
            progress('BR_LABELS', name, {k:stats[k] for k in ('states','candidate_labels','pairs')},
                     'elapsed_s', round(time.perf_counter() - started, 3))
    stats['label_generation_s'] = time.perf_counter() - started
    stats['layout_records'] = len(stats['layouts'])
    stats['unique_layouts'] = len(set(stats['layouts']))
    if not examples and not allow_empty:
        raise RuntimeError('no informative TRAIN labels were generated')
    return examples, stats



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


def _initialize_label_worker():
    set_num_threads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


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


def _label_layout_job(item):
    name,taskset,seed,states_per_source,settings,dataset,normalization,teachers = item
    examples,stats = _build_supervision_serial(seed=seed,states_per_source=states_per_source,
        settings=settings,dataset=dataset,normalization=normalization,tasksets=[(name,taskset)],
        teachers=teachers,progress=None,allow_empty=True)
    stats.update(worker_pid=os.getpid(),worker_numba_threads=get_num_threads(),
                 worker_torch_threads=torch.get_num_threads())
    return name,_pack_label_examples(examples),stats


def _merge_label_stats(total, detail):
    for key in ('teacher_solutions','greedy_initializations','generated_states','states','candidate_labels',
                'feasible_labels','deadlock_labels','structural_infeasible_labels','numeric_failure_labels',
                'pairs','duplicate_states_skipped','uninformative_states','perturbed_states',
                'native_evaluations','candidate_native_evaluations'):
        total[key] += detail[key]
    for key in ('state_sources','skipped_state_statuses','teacher_solutions_by_method',
                'skipped_teachers','teacher_state_statuses'):
        for name,value in detail[key].items():
            total[key][name] += value


def build_supervision(*, seed=20261126, states_per_source=2, settings=BRConfig(),
                      dataset='original', normalization=None, layouts=None, progress=print,
                      tasksets=None, label_workers=1):
    """Generate TRAIN labels per layout, then restore the input layout order."""
    if label_workers < 1 or (sys.platform == 'win32' and label_workers > 61):
        raise ValueError('label workers must be positive and at most 61 on Windows')
    normalization = normalization or fit_training_normalization(dataset)
    tasksets = list(selected_training_tasksets(dataset,layouts) if tasksets is None else tasksets)
    names = [name for name,_ in tasksets]
    if len(names) != len(set(names)):
        raise ValueError('duplicate TRAIN layout in supervision input')
    if layouts is not None and (len(layouts) != len(set(layouts)) or set(names) != set(layouts)):
        raise ValueError('supervision tasksets differ from selected TRAIN layouts')
    teachers = read_training_teachers(layouts)
    seeds = {name:seed+i for i,name in enumerate(sorted(names))}
    jobs = [(name,taskset,seeds[name],states_per_source,settings,dataset,normalization,
             {(name,method):teachers[name,method] for method in ('wag_vns','hga') if (name,method) in teachers})
            for name,taskset in tasksets]
    stats = _supervision_stats(dataset,layouts,settings)
    workers = min(label_workers,len(jobs)) if jobs else 0
    stats.update(label_workers_requested=label_workers,label_workers=workers,
                 label_seed_rule='training_seed + zero-based index in sorted selected TRAIN layout IDs',
                 label_training_seed=seed,offline_initialization_uses_attempt_budget=True)
    started = time.perf_counter()
    collected,worker_pids,worker_threads = {},set(),set()
    def announce(*args):
        if progress is not None:
            progress(*args)
    announce('BR_LABELS_START',dict(layouts=len(names),workers=workers,threads_per_worker=1))
    def collect(result):
        name,packed,detail = result
        if name not in seeds or name in collected:
            raise RuntimeError(f'unexpected/duplicate label result: {name}')
        collected[name] = _unpack_label_examples(packed)
        _merge_label_stats(stats,detail)
        worker_pids.add(detail['worker_pid'])
        worker_threads.add((detail['worker_numba_threads'],detail['worker_torch_threads']))
        announce('BR_LABELS',name,dict(completed_layouts=len(collected),total_layouts=len(names),
                 **{k:stats[k] for k in ('states','candidate_labels','pairs')}),
                 'elapsed_s',round(time.perf_counter()-started,3))
    if workers == 1:
        previous_numba = get_num_threads()
        set_num_threads(1)
        try:
            with _torch_threads(1):
                for job in jobs:
                    collect(_label_layout_job(job))
        finally:
            set_num_threads(previous_numba)
    elif workers:
        pool = ProcessPoolExecutor(max_workers=workers,initializer=_initialize_label_worker)
        active = {}
        remaining = iter(jobs)
        try:
            for _ in range(min(len(jobs),2*workers)):
                job = next(remaining)
                active[pool.submit(_label_layout_job,job)] = job[0]
            while active:
                done,_ = wait(active,timeout=10.,return_when=FIRST_COMPLETED)
                if not done:
                    announce('BR_LABELS_WAIT',dict(completed_layouts=len(collected),total_layouts=len(names),
                             elapsed_s=round(time.perf_counter()-started,3)))
                for future in done:
                    name = active.pop(future)
                    try:
                        collect(future.result())
                    except Exception as error:
                        raise RuntimeError(f'TRAIN label generation failed for {name}: {error}') from error
                    job = next(remaining,None)
                    if job is not None:
                        active[pool.submit(_label_layout_job,job)] = job[0]
        finally:
            for future in active:
                future.cancel()
            pool.shutdown(wait=True,cancel_futures=True)
    examples = [example for name in names for example in collected[name]]
    stats.update(layouts=names,layout_records=len(names),unique_layouts=len(set(names)),
                 label_generation_s=time.perf_counter()-started,label_worker_pids=sorted(worker_pids),
                 label_worker_threads=[dict(numba=n,torch=t) for n,t in sorted(worker_threads)])
    if not examples:
        raise RuntimeError('no informative TRAIN labels were generated')
    return examples,stats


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


def train(args):
    path = args.weights or (SCALE_WEIGHTS if args.dataset == 'scale1000' else WEIGHTS)
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('model outputs must stay inside DRL')
    if path.exists():
        try:
            load_model(args.dataset,args.variant,path=path)
        except Exception as error:
            raise ValueError(f'existing checkpoint is incomplete or invalid; file kept unchanged: {path}') from error
        print('BR_TRAIN_ALREADY_SAVED', str(path), flush=True)
        return
    label_workers = getattr(args,'label_workers',1)
    training_threads = getattr(args,'train_threads',1)
    if label_workers < 1 or training_threads < 1 or (sys.platform == 'win32' and label_workers > 61):
        raise ValueError('positive training threads and 1..61 Windows label workers are required')
    started = time.perf_counter()
    settings = BRConfig()
    tasksets, coverage = None, None
    if args.dataset == 'scale1000' and args.layouts is None:
        tasksets, originals = scale3000_tasksets()
        coverage = check_training_teachers(tasksets,originals)
    print('BR_TRAIN_CONFIG',json_text(dict(label_workers=label_workers,threads_per_label_worker=1,
          training_threads=training_threads,epochs=args.epochs,training_seed=args.training_seed)),flush=True)
    normalization = fit_training_normalization(args.dataset,tasksets=tasksets)
    examples, data = build_supervision(seed=args.training_seed, settings=settings,
                                      dataset=args.dataset, normalization=normalization, layouts=args.layouts,
                                      tasksets=tasksets,label_workers=label_workers)
    if args.layouts and {name for name, _, _ in examples} != set(args.layouts):
        raise ValueError('some selected TRAIN layouts produced no informative Pairwise examples')
    if tasksets is not None:
        missing = sorted({name for name,_ in tasksets}-{name for name,_,_ in examples})
        if missing:
            raise ValueError(f'TRAIN layouts without informative Pairwise examples: {missing}')
        data['teacher_coverage'] = coverage
    print('BR_LABEL_SUMMARY', json_text(data), flush=True)
    variants = (args.variant,)
    models, learning = {}, {}
    # Label workers have fully exited before the single model uses CPU threads.
    with _torch_threads(training_threads):
        print('BR_TRAINING_START',json_text(dict(examples=len(examples),threads=torch.get_num_threads(),
              epochs=args.epochs)),flush=True)
        for variant in variants:
            tick = time.perf_counter()
            model, record = train_ranker(examples, seed=args.training_seed, epochs=args.epochs, variant=variant)
            record['training_s'] = time.perf_counter() - tick
            models[variant], learning[variant] = model.state_dict(), record
            print('BR_MODEL_TRAINED', variant, json_text(record), flush=True)
    training = dict(data=data, seed=args.training_seed, epochs=args.epochs,
                    total_offline_s=time.perf_counter() - started,
                    training_s=sum(record['training_s'] for record in learning.values()),
                    validation_used_for_labels=False, test_used_for_labels=False,
                    shared_supervision=True,label_workers=label_workers,training_threads=training_threads)
    checkpoint = dict(training=training,gat_layers=2,settings=asdict(settings),node_features=NODE_FEATURES,
                      robot_features=ROBOT_FEATURES, edge_relations=EDGE_RELATIONS,
                      normalization=asdict(normalization),
                      edge_features=EDGE_FEATURES, action_features=ACTION_FEATURES)
    if args.dataset == 'scale1000':
        checkpoint.update(models=models, learning=learning)
    else:
        checkpoint['model'] = models[args.variant]
        checkpoint['variant'] = args.variant
        training['learning'] = learning[args.variant]
    _save_training_checkpoint(path,checkpoint,models[args.variant],examples[0],variant=args.variant)
    print('BR_TRAINED', json_text({k: v for k, v in training.items() if k != 'learning'}), flush=True)


def depth_weights(depth):
    if depth not in (1,2,3,4):
        raise ValueError('GAT depth must be 1, 2, 3 or 4')
    return SCALE_WEIGHTS if depth == 2 else SCALE_WEIGHTS.with_name(f'{SCALE_WEIGHTS.stem}_gat{depth}.pt')


def _depth_recipe(checkpoint, reference):
    """Check the training settings that must stay equal in this experiment."""
    for key in ('normalization','settings'):
        if checkpoint[key] != reference[key]:
            raise ValueError(f'depth model differs from GAT-2: {key}')
    for key in ('seed','epochs'):
        if checkpoint['training'][key] != reference['training'][key]:
            raise ValueError(f'depth model differs from GAT-2: {key}')
    current = checkpoint['learning']['full_gnn']
    original = reference['learning']['full_gnn']
    for key in ('train_layouts','held_train_layouts','learning_rate'):
        if current[key] != original[key]:
            raise ValueError(f'depth model differs from GAT-2: {key}')


def _depth_model_summary(checkpoint):
    learning = checkpoint['learning']['full_gnn']
    selected = next(row for row in learning['history'] if row['epoch'] == learning['selected_epoch'])
    return dict(gat_layers=checkpoint.get('gat_layers',2),selected_epoch=learning['selected_epoch'],
                train_loss=selected['train_loss'],held_train_loss=selected['held_train_loss'],
                held_train_pair_accuracy=selected['held_train_pair_accuracy'],parameters=learning['parameters'],
                training_s=checkpoint['training']['training_s'])


def depth_train(args):
    if args.dataset != 'scale1000' or args.layouts is not None or args.weights is not None or args.variant != 'full_gnn':
        raise ValueError('depth-train uses all scale1000 TRAIN layouts and the fixed full_gnn checkpoint paths')
    depths = tuple(args.depths if args.depths is not None else (1,3,4))
    if not depths or len(depths) != len(set(depths)) or not set(depths) <= {1,3,4}:
        raise ValueError('depth-train only trains distinct depths from 1, 3, 4; GAT-2 is reused')
    if args.label_workers < 1 or args.train_threads < 1 or (sys.platform == 'win32' and args.label_workers > 61):
        raise ValueError('positive threads and 1..61 Windows label workers are required')
    _,reference = load_model('scale1000','full_gnn',path=depth_weights(2),gat_layers=2)
    if (args.epochs != 24 or args.training_seed != 20261126
            or reference['training']['epochs'] != args.epochs or reference['training']['seed'] != args.training_seed
            or reference['settings'] != asdict(BRConfig())):
        raise ValueError('depth training must retain the existing GAT-2 settings, 24 epochs and seed 20261126')
    print('BR_DEPTH_MODEL_REUSED',json_text(_depth_model_summary(reference)),flush=True)
    pending = []
    for depth in depths:
        path = depth_weights(depth)
        if path.exists():
            _,checkpoint = load_model('scale1000','full_gnn',path=path,gat_layers=depth)
            _depth_recipe(checkpoint,reference)
            print('BR_DEPTH_MODEL_REUSED',json_text(_depth_model_summary(checkpoint)),flush=True)
        else:
            pending.append(depth)
    if not pending:
        return
    started = time.perf_counter()
    tasksets,originals = scale3000_tasksets()
    coverage = check_training_teachers(tasksets,originals)
    normalization = FeatureConfig(**reference['normalization'])
    examples,data = build_supervision(seed=args.training_seed,dataset='scale1000',normalization=normalization,
                                      tasksets=tasksets,label_workers=args.label_workers,settings=BRConfig())
    if {name for name,_,_ in examples} != {name for name,_ in tasksets}:
        raise ValueError('some TRAIN layouts produced no informative Pairwise examples')
    # Use the same deterministic recipe and compare its saved, ordinary counts.
    for key in ('layouts','states','pairs','candidate_labels','state_sources','teacher_solutions_by_method',
                'candidate_parameters','label_seed_rule','label_training_seed'):
        if data.get(key) != reference['training']['data'].get(key):
            raise ValueError(f'shared supervision differs from the existing GAT-2 record: {key}')
    data['teacher_coverage'] = coverage
    print('BR_DEPTH_SHARED_LABELS',json_text(dict(depths=pending,states=data['states'],pairs=data['pairs'],
          label_workers=args.label_workers,training_threads=args.train_threads)),flush=True)
    preparation_s = time.perf_counter()-started
    with _torch_threads(args.train_threads):
        for depth in pending:
            tick = time.perf_counter()
            print('BR_DEPTH_TRAINING_START',depth,'threads',torch.get_num_threads(),flush=True)
            model,learning = train_ranker(examples,seed=args.training_seed,epochs=args.epochs,
                                          variant='full_gnn',gat_layers=depth)
            learning['training_s'] = time.perf_counter()-tick
            training = dict(data=data,seed=args.training_seed,epochs=args.epochs,training_s=learning['training_s'],
                            total_offline_s=preparation_s+learning['training_s'],shared_supervision=True,
                            shared_supervision_depths=list(depths),label_workers=args.label_workers,
                            training_threads=args.train_threads,validation_used_for_labels=False,test_used_for_labels=False)
            checkpoint = dict(gat_layers=depth,training=training,settings=asdict(BRConfig()),
                node_features=NODE_FEATURES,robot_features=ROBOT_FEATURES,edge_relations=EDGE_RELATIONS,
                edge_features=EDGE_FEATURES,action_features=ACTION_FEATURES,normalization=asdict(normalization),
                models={'full_gnn':model.state_dict()},learning={'full_gnn':learning})
            _depth_recipe(checkpoint,reference)
            _save_training_checkpoint(depth_weights(depth),checkpoint,model.state_dict(),examples[0],gat_layers=depth)
            print('BR_DEPTH_MODEL_TRAINED',json_text(_depth_model_summary(checkpoint)),flush=True)
    print('BR_DEPTH_TRAINING_DONE',json_text(dict(trained_depths=pending,
          elapsed_s=time.perf_counter()-started)),flush=True)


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
    learning = (checkpoint.get('learning', {}).get(variant, {}) if dataset == 'scale1000'
                else training.get('learning', {}))
    if training.get('epochs', 0) < 1 or learning.get('selected_epoch', 0) < 1:
        raise ValueError('checkpoint has no completed training record')
    depth = checkpoint.get('gat_layers',2)
    if gat_layers is not None and depth != gat_layers:
        raise ValueError(f'checkpoint depth {depth} differs from requested GAT-{gat_layers}')
    model = make_ranker(variant,normalization=FeatureConfig(**checkpoint['normalization']),gat_layers=depth,
                        with_feasibility=checkpoint.get('with_feasibility',False))
    model.load_state_dict(checkpoint['models'][variant] if dataset == 'scale1000' else checkpoint['model'])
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
    learning = checkpoint['learning'][variant] if dataset == 'scale1000' else checkpoint['training']['learning']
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








def depth_validation_tasksets():
    """This experiment reads exactly the independent 500-layout file."""
    tasksets = list(iter_tasksets('validation','scale1000'))
    if len(tasksets) != 500 or len({name for name,_ in tasksets}) != 500:
        raise ValueError('depth-validation requires 500 distinct scale1000 VALIDATION layouts')
    return tasksets


def _load_depth_validation_models(paths=None):
    paths = paths or {depth:depth_weights(depth) for depth in (1,2,3,4)}
    models = {depth:load_model('scale1000','full_gnn',path=paths[depth],gat_layers=depth)
              for depth in (1,2,3,4)}
    reference = models[2][1]
    if reference['settings'] != asdict(BRConfig()):
        raise ValueError('depth-validation requires the current BRConfig')
    for _,checkpoint in models.values():
        _depth_recipe(checkpoint,reference)
    return models


_DEPTH_VALIDATION_MODELS = {}


def _initialize_depth_validation_worker(paths):
    global _DEPTH_VALIDATION_MODELS
    _initialize_label_worker()
    _DEPTH_VALIDATION_MODELS = _load_depth_validation_models(paths)


def _depth_error_result(item, error, *, runtime_s=0., selected_epoch=0):
    depth,name,_,seed = item
    return dict(gat_layers=depth,split='validation',layout_id=name,seed=seed,status='ERROR',
                cmax_s=None,native_cmax_s=None,runtime_s=runtime_s,coordination_calls=0,rounds=0,
                termination_reason='ERROR',selected_epoch=selected_epoch,error=repr(error)[:2000])


def _depth_validation_case(item, model, checkpoint):
    depth,name,taskset,seed = item
    started = time.perf_counter()
    selected = checkpoint['learning']['full_gnn']['selected_epoch']
    try:
        row = run_one('validation',name,taskset,seed,trial='gat_depth_validation',
                      model=model,checkpoint=checkpoint,dataset='scale1000',source='scale1000',variant='full_gnn')
        # Never fall back to a historical or substitute Cmax field.
        value = row['native_cmax_s'] if row['status'] == 'FEASIBLE' else None
        if row['status'] == 'FEASIBLE' and (value is None or not math.isfinite(float(value)) or float(value) <= 0.):
            raise ValueError('FEASIBLE native result has no finite positive native_cmax_s')
        return dict(gat_layers=depth,split='validation',layout_id=name,seed=seed,status=row['status'],
                    cmax_s=value,native_cmax_s=value,runtime_s=row['runtime_s'],
                    coordination_calls=row['coordination_calls'],rounds=row['iterations'],
                    termination_reason=row['termination_reason'],selected_epoch=selected,error='')
    except Exception as error:
        return _depth_error_result(item,error,runtime_s=time.perf_counter()-started,selected_epoch=selected)


def _depth_validation_job(item):
    return _depth_validation_case(item,*_DEPTH_VALIDATION_MODELS[item[0]])


def _depth_result_key(row):
    return int(row['gat_layers']),row['layout_id'],int(row['seed'])


def _complete_depth_result(row):
    try:
        depth,name,_ = _depth_result_key(row)
        if depth not in (1,2,3,4) or not name or row['split'] != 'validation':
            return False
        if row['status'] not in {status.value for status in ScheduleStatus}:
            return False
        if not row['termination_reason'] or row['termination_reason'] == 'ERROR' or int(row['selected_epoch']) < 1:
            return False
        if (not math.isfinite(float(row['runtime_s'])) or float(row['runtime_s']) < 0
                or int(row['coordination_calls']) < 1 or int(row['rounds']) < 0):
            return False
        if row['status'] == 'FEASIBLE':
            value = float(row['native_cmax_s'])
            return math.isfinite(value) and value > 0 and float(row['cmax_s']) == value
        return row['native_cmax_s'] in (None,'') and row['cmax_s'] in (None,'')
    except (ValueError,TypeError,KeyError):
        return False


def _completed_depth_results(rows, names, seed):
    completed = {}
    for row in rows:
        if not _complete_depth_result(row):
            continue
        key = _depth_result_key(row)
        if key[1] not in names or key[2] != seed:
            continue
        if key in completed:
            raise ValueError(f'duplicate completed depth/layout/seed: {key}')
        completed[key] = row
    return completed


def _bootstrap_median_interval(values, *, samples=10000, seed=20261126):
    if len(values) == 0:
        return None
    values = np.asarray(values,dtype=float)
    rng = np.random.default_rng(seed)
    estimates = []
    for start in range(0,samples,256):
        indices = rng.integers(0,len(values),size=(min(256,samples-start),len(values)))
        estimates.extend(np.median(values[indices],axis=1).tolist())
    return np.percentile(estimates,[2.5,97.5]).tolist()


def summarize_depth_validation(completed, names, seed):
    summaries = []
    base = {name:row for (depth,name,s),row in completed.items()
            if depth == 2 and s == seed and row['status'] == 'FEASIBLE'}
    for depth in (1,2,3,4):
        rows = [row for (d,name,s),row in completed.items() if d == depth and s == seed and name in names]
        feasible = {row['layout_id']:row for row in rows if row['status'] == 'FEASIBLE'}
        costs = [float(row['native_cmax_s']) for row in feasible.values()]
        times = [float(row['runtime_s']) for row in rows]
        differences,changes = [],[]
        for name in sorted(base.keys() & feasible.keys()):
            reference = float(base[name]['native_cmax_s'])
            difference = float(feasible[name]['native_cmax_s'])-reference
            differences.append(difference)
            changes.append(100.*difference/reference)
        summary = dict(gat_layers=depth,target_layouts=len(names),completed_layouts=len(rows),
            complete=len(rows)==len(names),feasible=len(feasible),feasible_rate=len(feasible)/len(rows) if rows else None,
            cmax_mean_s=mean(costs) if costs else None,cmax_median_s=median(costs) if costs else None,
            runtime_mean_s=mean(times) if times else None,runtime_median_s=median(times) if times else None,
            common_feasible_with_gat2=len(changes),wins=sum(x < -1.e-6 for x in differences),
            ties=sum(abs(x) <= 1.e-6 for x in differences),losses=sum(x > 1.e-6 for x in differences),
            median_relative_cmax_change_pct=median(changes) if changes else None,
            median_relative_cmax_change_bootstrap95_pct=_bootstrap_median_interval(changes),
            bootstrap_samples=10000,bootstrap_seed=20261126,tie_tolerance_s=1.e-6)
        summaries.append(summary)
        print('BR_DEPTH_VALIDATION_SUMMARY',json_text(summary),flush=True)
    return summaries


def depth_validation(args):
    if (args.dataset != 'scale1000' or args.layouts is not None or args.weights is not None
            or args.variant != 'full_gnn' or args.seed != 20261110
            or (args.depths is not None and (len(args.depths) != 4 or set(args.depths) != {1,2,3,4}))):
        raise ValueError('depth-validation uses all four depths, 500 scale1000 VALIDATION layouts and seed 20261110')
    if args.label_workers < 1 or (sys.platform == 'win32' and args.label_workers > 61):
        raise ValueError('depth-validation workers must be positive and at most 61 on Windows')
    tasksets = depth_validation_tasksets()
    names = {name for name,_ in tasksets}
    models = _load_depth_validation_models()
    rows = read_results(path=DEPTH_CSV)
    completed = _completed_depth_results(rows,names,args.seed)
    pending = [(depth,name,taskset,args.seed) for name,taskset in tasksets for depth in (1,2,3,4)
               if (depth,name,args.seed) not in completed]
    workers = min(args.label_workers,len(pending)) if pending else 0
    print('BR_DEPTH_VALIDATION_START',json_text(dict(target_cases=4*len(names),completed=len(completed),
          pending=len(pending),workers=workers,threads_per_worker=1,seed=args.seed)),flush=True)
    def save(item,row):
        if _depth_result_key(row) != (item[0],item[1],item[3]):
            raise RuntimeError('depth worker returned a different depth/layout/seed')
        append_result(row,path=DEPTH_CSV,fieldnames=DEPTH_FIELDS)
        if _complete_depth_result(row):
            completed[_depth_result_key(row)] = row
        print('BR_DEPTH_VALIDATION_PROGRESS',json_text(dict(gat_layers=item[0],layout_id=item[1],
              status=row['status'],completed=len(completed),target_cases=4*len(names))),flush=True)
    if workers == 1:
        previous_numba = get_num_threads()
        set_num_threads(1)
        try:
            with _torch_threads(1):
                for item in pending:
                    save(item,_depth_validation_case(item,*models[item[0]]))
        finally:
            set_num_threads(previous_numba)
    elif workers:
        paths = {depth:str(depth_weights(depth)) for depth in (1,2,3,4)}
        pool = ProcessPoolExecutor(max_workers=workers,initializer=_initialize_depth_validation_worker,initargs=(paths,))
        active,remaining = {},iter(pending)
        try:
            for _ in range(min(len(pending),2*workers)):
                item = next(remaining)
                active[pool.submit(_depth_validation_job,item)] = item
            while active:
                done,_ = wait(active,timeout=10.,return_when=FIRST_COMPLETED)
                if not done:
                    print('BR_DEPTH_VALIDATION_WAIT',json_text(dict(completed=len(completed),
                          target_cases=4*len(names),in_flight=len(active))),flush=True)
                for future in done:
                    item = active.pop(future)
                    try:
                        row = future.result()
                    except Exception as error:
                        row = _depth_error_result(item,error,
                            selected_epoch=models[item[0]][1]['learning']['full_gnn']['selected_epoch'])
                    save(item,row)
                    item = next(remaining,None)
                    if item is not None:
                        active[pool.submit(_depth_validation_job,item)] = item
        finally:
            for future in active:
                future.cancel()
            pool.shutdown(wait=True,cancel_futures=True)
    summaries = summarize_depth_validation(completed,names,args.seed)
    if len(completed) != 4*len(names):
        raise RuntimeError('depth-validation incomplete; completed CSV rows are kept; rerun to retry missing/error cases')
    print('BR_DEPTH_VALIDATION_DONE',json_text(dict(cases=len(completed),path=str(DEPTH_CSV))),flush=True)
    return summaries


def deadlock_diagnosis_targets(depths=(1,2,3,4)):
    expected = {1:138,2:136,3:139,4:134}
    original = {}
    for row in read_results(path=DEPTH_CSV):
        try:
            selected = (int(row['gat_layers']) in depths and row['split']=='validation'
                        and int(row['seed'])==20261110 and row['status']=='DEADLOCK')
        except (KeyError,ValueError,TypeError):
            selected = False
        if not selected:
            continue
        key = _depth_result_key(row)
        if key in original:
            raise ValueError(f'duplicate original depth/layout/seed DEADLOCK: {key}')
        if not _complete_depth_result(row):
            raise ValueError(f'incomplete original DEADLOCK record: {key}')
        original[key] = row
    actual = {depth:sum(key[0]==depth for key in original) for depth in depths}
    if actual != {depth:expected[depth] for depth in depths}:
        raise ValueError(f'expected per-depth DEADLOCK counts {expected}, got {actual}')
    tasksets = depth_validation_tasksets()
    if not {key[1] for key in original} <= {name for name,_ in tasksets}:
        raise ValueError('original DEADLOCK layout is missing from the 500-layout VALIDATION file')
    return original,[(depth,name,ts) for name,ts in tasksets for depth in depths
                     if (depth,name,20261110) in original]


def _deadlock_error_result(item, error):
    depth,name,_,original,seed = item
    row = dict.fromkeys(DEADLOCK_FIELDS,'')
    row.update(layout_id=name,gat_layers=depth,split='validation',seed=seed,original_status=original['status'],
        reproduced_status='ERROR',reproduction_result='ERROR',error=repr(error)[:2000])
    return row


def _deadlock_diagnosis_case(item, model, checkpoint):
    depth,name,taskset,original,seed = item
    try:
        result = run_one('validation',name,taskset,seed,trial='gat_depth_deadlock_diagnosis',
            dataset='scale1000',source='scale1000',variant='full_gnn',model=model,checkpoint=checkpoint,diagnose=True)
        detail = json.loads(result['diagnostic'])
        native = detail['native_failure']
        reproduced = result['status']=='DEADLOCK'
        if reproduced and (not native.get('available') or native.get('failure_stage') in (None,'NONE')):
            raise RuntimeError('reproduced DEADLOCK has no trace from its actual cached native evaluation')
        row = dict.fromkeys(DEADLOCK_FIELDS,'')
        row.update(layout_id=name,gat_layers=depth,split='validation',seed=seed,original_status=original['status'],
            reproduced_status=result['status'],reproduction_result='REPRODUCED' if reproduced else 'REPRODUCTION_MISMATCH',
            runtime_s=result['runtime_s'],original_rounds=original['rounds'],rounds=result['iterations'],
            original_coordination_calls=original['coordination_calls'],coordination_calls=result['coordination_calls'],
            search_counters_match=(int(original['rounds'])==result['iterations']
                and int(original['coordination_calls'])==result['coordination_calls']),
            termination_reason=result['termination_reason'],selected_epoch=checkpoint['learning']['full_gnn']['selected_epoch'])
        pairs = native.get('pair_status',('',''))
        row.update(upper_pair_status=pairs[0],lower_pair_status=pairs[1],
                   failure_stage=native.get('failure_stage','') if reproduced else 'REPRODUCTION_MISMATCH',
                   failure_reason=native.get('failure_reason','') if reproduced else 'REPRODUCTION_MISMATCH')
        for key in DEADLOCK_FLAGS:
            row[key] = bool(native.get(key,False)) if reproduced else False
        events = native.get('events',{})
        for key in DEADLOCK_EVENTS:
            row[f'{key}_failure'] = json_text(events.get(key,{}))
        root = native.get('final_failure',{})
        for key in ('blocked_robot','blocker_robot','blocked_operation_kind','blocker_operation_kind',
                    'blocked_weld_id','blocker_weld_id','conflict_start','conflict_end','wait_start','wait_end',
                    'tcp_start','tcp_end'):
            row[key] = root.get(key)
        return row
    except Exception as error:
        return _deadlock_error_result(item,error)


_DEADLOCK_MODELS = {}


def _initialize_deadlock_worker(paths):
    global _DEADLOCK_MODELS
    _initialize_label_worker()
    _DEADLOCK_MODELS = _load_depth_validation_models(paths)


def _deadlock_diagnosis_job(item):
    return _deadlock_diagnosis_case(item,*_DEADLOCK_MODELS[item[0]])


def _flag(row, key):
    return str(row.get(key,'')).lower() in ('true','1')


def _completed_deadlock_diagnoses(rows, keys):
    completed = {}
    for row in rows:
        try:
            key = _depth_result_key(row)
            if (key not in keys or row['split']!='validation'
                    or int(row['seed'])!=20261110 or row['original_status']!='DEADLOCK'):
                continue
            status,outcome = row['reproduced_status'],row['reproduction_result']
            if outcome=='REPRODUCED':
                if status!='DEADLOCK' or row['failure_stage'] in ('','NONE','REPRODUCTION_MISMATCH'):
                    continue
                if int(row['upper_pair_status']) not in (-1,0,1) or int(row['lower_pair_status']) not in (-1,0,1):
                    continue
            elif outcome=='REPRODUCTION_MISMATCH':
                if status not in ('FEASIBLE','INFEASIBLE','NUMERIC_FAILURE'):
                    continue
            else:
                continue
            if int(row['coordination_calls']) < 1 or not math.isfinite(float(row['runtime_s'])):
                continue
            for event_name in DEADLOCK_EVENTS:
                event = json.loads(row[f'{event_name}_failure'])
                if not isinstance(event,dict):
                    raise ValueError('diagnostic event must be an object')
                if outcome=='REPRODUCED' and event.get('status') not in ('FAILED','SUCCESS','NOT_ATTEMPTED'):
                    raise ValueError('missing native branch outcome')
        except (ValueError,TypeError,KeyError):
            continue
        if key in completed:
            raise ValueError(f'duplicate completed deadlock diagnosis: {key}')
        completed[key] = row
    return completed


def summarize_deadlock_diagnoses(completed, original):
    from collections import Counter
    rows = list(completed.values())
    original_count = len(original)
    original_counts = dict(Counter(key[0] for key in original))
    reproduced = [r for r in rows if r['reproduction_result']=='REPRODUCED']
    counts = {key:sum(_flag(row,key) for row in reproduced) for key in DEADLOCK_FLAGS}
    stages = dict(Counter(row['failure_stage'] for row in reproduced))
    by_depth = {}
    for depth in sorted(original_counts):
        selected = [r for r in rows if int(r['gat_layers'])==depth]
        failed = [r for r in selected if r['reproduction_result']=='REPRODUCED']
        by_depth[depth] = dict(gat_layers=depth,original_deadlock_cases=original_counts[depth],completed=len(selected),
            reproduced_deadlocks=len(failed),reproduced_feasible=sum(r['reproduced_status']=='FEASIBLE' for r in selected),
            reproduction_mismatches=sum(r['reproduction_result']=='REPRODUCTION_MISMATCH' for r in selected),
            **{key:sum(_flag(r,key) for r in failed) for key in DEADLOCK_FLAGS},
            failure_stages=dict(Counter(r['failure_stage'] for r in failed)))
        print('BR_DEADLOCK_DIAGNOSIS_DEPTH_SUMMARY',json_text(by_depth[depth]),flush=True)
    original_sets = [{key[1] for key in original if key[0]==d} for d in sorted(original_counts)]
    common = set.intersection(*original_sets) if original_sets else set()
    common_reproduced,same_stage,same_wait = 0,0,0
    for name in sorted(common):
        group = [completed.get((d,name,20261110)) for d in sorted(original_counts)]
        if not all(r is not None and r['reproduction_result']=='REPRODUCED' for r in group):
            continue
        common_reproduced += 1
        same_stage += len({r['failure_stage'] for r in group})==1
        same_wait += len({_flag(r,'decisive_wait_conflict') for r in group})==1
    summary = dict(original_deadlock_cases=original_count,original_by_depth=original_counts,
        original_distinct_layouts=len({key[1] for key in original}),completed=len(rows),reproduced_deadlocks=len(reproduced),
        reproduced_feasible=sum(r['reproduced_status']=='FEASIBLE' for r in rows),
        reproduction_mismatches=sum(r['reproduction_result']=='REPRODUCTION_MISMATCH' for r in rows),
        missing_or_error=original_count-len(rows),**counts,
        both_priority_orders_failed=sum(_flag(r,'upper_both_priorities_failed') or _flag(r,'lower_both_priorities_failed') for r in reproduced),
        search_counter_mismatches=sum(not _flag(r,'search_counters_match') for r in rows),failure_stages=stages,
        by_depth=by_depth,common_original_deadlock_layouts=len(common),common_reproduced_deadlock_layouts=common_reproduced,
        common_failure_stage_agreement=same_stage,common_decisive_wait_agreement=same_wait,
        layouts_with_any_wait_conflict=len({r['layout_id'] for r in reproduced if _flag(r,'has_wait_conflict')}))
    print('BR_DEADLOCK_DIAGNOSIS_SUMMARY',json_text(summary),flush=True)
    primary = [key for key,value in stages.items() if value==max(stages.values())] if stages else []
    for label,value in (
        ('原始DEADLOCK深度/排样组合',original_count),('成功重现',len(reproduced)),
        ('重现为FEASIBLE',summary['reproduced_feasible']),
        ('同轨初始顺序冲突',counts['same_rail_initial_order_conflict']),
        ('同轨初始TCP干涉',counts['same_rail_initial_tcp_conflict']),
        ('同轨两种优先级均失败',summary['both_priority_orders_failed']),
        ('WAIT与同轨不越位冲突',counts['wait_conflict_same_rail_order']),
        ('WAIT与TCP干涉冲突',counts['wait_conflict_tcp']),
        ('跨轨初始TCP干涉',counts['cross_rail_initial_conflict']),
        ('跨轨操作时间线干涉',counts['cross_rail_operation_conflict'])):
        print(f'{label}: {value}',flush=True)
    print('BR_DEADLOCK_DIAGNOSIS_CONCLUSION',json_text(dict(
        wait_related=counts['has_wait_conflict'],wait_same_rail_order=counts['wait_conflict_same_rail_order'],
        wait_tcp=counts['wait_conflict_tcp'],decisive_wait_related=counts['decisive_wait_conflict'],
        cross_rail_operation_failures=counts['cross_rail_operation_conflict'],most_frequent_failure_stages=primary,
        interpretation='计数描述原生固定优先级策略实际拒绝方案的环节。跨轨检查发生在两条轨道独立排好时间线之后，不插入跨轨WAIT或重新派工。失败集中在哪个阶段，能指出当前策略的主要失败环节；仅凭这些记录不能证明排样物理无解，也不能证明必有另一可行调度。被其他优先级替代的WAIT失败与决定性WAIT失败分别统计。')),
        flush=True)
    return summary


def deadlock_diagnose(args):
    if (args.dataset!='scale1000' or args.seed!=20261110 or args.layouts is not None
            or args.weights is not None or args.variant!='full_gnn'):
        raise ValueError('deadlock-diagnose only replays recorded depth/VALIDATION failures with seed 20261110')
    if args.depth is not None and args.depths is not None:
        raise ValueError('specify --depth or --depths, not both')
    depths = tuple(args.depths if args.depths is not None else (args.depth,) if args.depth is not None else (1,2,3,4))
    if not depths or len(depths)!=len(set(depths)) or not set(depths)<={1,2,3,4}:
        raise ValueError('diagnosis depths must be distinct values from 1, 2, 3, 4')
    if args.label_workers<1 or (sys.platform=='win32' and args.label_workers>61):
        raise ValueError('deadlock diagnosis workers must be positive and at most 61 on Windows')
    original,tasksets = deadlock_diagnosis_targets(depths)
    models = _load_depth_validation_models()
    completed = _completed_deadlock_diagnoses(read_results(path=DEADLOCK_CSV),original.keys())
    pending = [(depth,name,ts,original[depth,name,args.seed],args.seed) for depth,name,ts in tasksets
               if (depth,name,args.seed) not in completed]
    workers = min(args.label_workers,len(pending)) if pending else 0
    print('BR_DEADLOCK_DIAGNOSIS_START',json_text(dict(depths=list(depths),original_deadlocks=len(original),completed=len(completed),
          pending=len(pending),workers=workers,threads_per_worker=1)),flush=True)
    def save(item,row):
        if _depth_result_key(row)!=(item[0],item[1],item[4]):
            raise RuntimeError('deadlock worker returned a different depth/layout/seed')
        append_result(row,path=DEADLOCK_CSV,fieldnames=DEADLOCK_FIELDS)
        completed.update(_completed_deadlock_diagnoses([row],original.keys()))
        print('BR_DEADLOCK_DIAGNOSIS_PROGRESS',json_text(dict(gat_layers=item[0],layout_id=item[1],
              result=row['reproduction_result'],completed=len(completed),target=len(original))),flush=True)
    if workers==1:
        with _torch_threads(1):
            for item in pending:
                save(item,_deadlock_diagnosis_case(item,*models[item[0]]))
    elif workers:
        pool = ProcessPoolExecutor(max_workers=workers,initializer=_initialize_deadlock_worker,
                                   initargs=({d:str(depth_weights(d)) for d in (1,2,3,4)},))
        active,remaining = {},iter(pending)
        try:
            for _ in range(min(len(pending),2*workers)):
                item = next(remaining)
                active[pool.submit(_deadlock_diagnosis_job,item)] = item
            while active:
                done,_ = wait(active,timeout=10.,return_when=FIRST_COMPLETED)
                if not done:
                    print('BR_DEADLOCK_DIAGNOSIS_WAIT',json_text(dict(completed=len(completed),
                          target=len(original),in_flight=len(active))),flush=True)
                for future in done:
                    item = active.pop(future)
                    try:
                        row = future.result()
                    except Exception as error:
                        row = _deadlock_error_result(item,error)
                    save(item,row)
                    item = next(remaining,None)
                    if item is not None:
                        active[pool.submit(_deadlock_diagnosis_job,item)] = item
        finally:
            for future in active:
                future.cancel()
            pool.shutdown(wait=True,cancel_futures=True)
    summary = summarize_deadlock_diagnoses(completed,original)
    if len(completed)!=len(original):
        raise RuntimeError('deadlock diagnosis incomplete; completed rows are kept; rerun to retry errors/missing cases')
    print('BR_DEADLOCK_DIAGNOSIS_DONE',str(DEADLOCK_CSV),flush=True)
    return summary


def summarize_group(rows, *, source, split, variant):
    group = [r for r in rows if r['dataset'] == source and r['split'] == split
             and r['variant'] == variant and r['trial'] == 'main']
    costs = [float(r['cmax_s']) for r in group if r['status'] == 'FEASIBLE' and r['cmax_s']]
    times = [float(r['runtime_s']) for r in group]
    details = [json.loads(r['diagnostic']) for r in group]
    improvements = []
    for row, detail in zip(group, details):
        initial = detail.get('initial_native_cmax_s')
        if initial and row['native_cmax_s']:
            improvements.append(1. - float(row['native_cmax_s']) / initial)
    return dict(dataset=source, split=split, variant=variant, runs=len(group), feasible=len(costs),
                failures={status:sum(r['status'] == status for r in group)
                          for status in sorted({r['status'] for r in group}) if status != 'FEASIBLE'},
                cmax_mean_s=mean(costs) if costs else None,
                cmax_median_s=median(costs) if costs else None,
                runtime_mean_s=mean(times) if times else None,
                runtime_median_s=median(times) if times else None,
                initial_improvement_pairs=len(improvements),
                initial_native_improvement_mean=mean(improvements) if improvements else None,
                initial_native_improvement_median=median(improvements) if improvements else None,
                native_feasible=sum(d['native_feasible'] for d in details),
                initial_native_feasible=sum(d.get('initial_native_cmax_s') is not None for d in details),
                rounds_median=median([int(r['iterations']) for r in group]) if group else None,
                accepted_median=median([d['accepted'] for d in details]) if group else None,
                generated_by_move=[sum(d.get('generated_by_move', [0]*6)[m] for d in details) for m in range(6)],
                evaluated_by_move=[sum(d.get('evaluated_by_move', [0]*6)[m] for d in details) for m in range(6)],
                feasible_by_move=[sum(d.get('feasible_by_move', [0]*6)[m] for d in details) for m in range(6)])


def paired_comparison(rows, split='validation'):
    group = [r for r in rows if r['dataset'] == 'original' and r['split'] == split
             and r['variant'] == 'full_gnn' and r['trial'] == 'main']
    result = {}
    for method in ('wag_vns', 'hga'):
        baseline = {(r['layout_id'], int(r['seed'])):r for r in read_baselines(method)
                    if r['split'] == split and r['termination_reason'] == 'ITERATION_LIMIT'}
        differences = []
        for row in group:
            other = baseline.get((row['layout_id'], int(row['seed'])))
            if (other is not None and row['status'] == other['status'] == 'FEASIBLE'
                    and row['cmax_s'] and other['cmax_s']):
                differences.append(float(row['cmax_s']) / float(other['cmax_s']) - 1.)
        durations = [float(r['runtime_s']) for r in baseline.values()]
        result[method] = dict(pairs=len(differences),
                              median_relative_cmax=median(differences) if differences else None,
                              mean_relative_cmax=mean(differences) if differences else None,
                              baseline_runs=len(baseline),
                              baseline_feasible=sum(r['status'] == 'FEASIBLE' for r in baseline.values()),
                              baseline_runtime_median_s=median(durations) if durations else None)
    return result


def validation_admission(rows):
    summary = summarize_group(rows, source='original', split='validation', variant='full_gnn')
    paired = paired_comparison(rows)
    expected = {(name, seed) for name, _ in iter_tasksets('validation') for seed in SEEDS}
    actual = {(r['layout_id'], int(r['seed'])) for r in rows if r['dataset'] == 'original'
              and r['split'] == 'validation' and r['variant'] == 'full_gnn' and r['trial'] == 'main'}
    wag, hga = paired['wag_vns'], paired['hga']
    runtime = summary['runtime_median_s']
    checks = dict(complete_30=len(expected) == 30 and actual == expected and summary['runs'] == 30,
                  coordination_feasible_28=summary['feasible'] >= 28,
                  paired_wag_improves=wag['median_relative_cmax'] is not None and wag['median_relative_cmax'] < 0.,
                  paired_hga_at_most_2pct=hga['median_relative_cmax'] is not None and hga['median_relative_cmax'] <= .02,
                  runtime_vs_wag=runtime is not None and wag['baseline_runtime_median_s'] is not None
                                  and runtime <= 1.5 * wag['baseline_runtime_median_s'],
                  runtime_vs_hga=runtime is not None and hga['baseline_runtime_median_s'] is not None
                                  and runtime < hga['baseline_runtime_median_s'])
    return dict(ready_for_test=all(checks.values()), checks=checks, summary=summary, paired=paired)


def run_experiment(split, *, variant='full_gnn', weights=None):
    rows = read_results('scale1000')
    if split == 'test':
        admission = validation_admission(rows)
        if not admission['ready_for_test']:
            print('BR_TEST_NOT_RUN', json_text(admission), flush=True)
            update_scale_report(result_rows=rows)
            return
    elif split != 'validation':
        raise ValueError('formal experiments use validation or test')
    models = {}
    checkpoint = None
    variants = (variant,) if split == 'validation' else ('full_gnn',)
    for variant in variants:
        models[variant], checkpoint = load_model('scale1000', variant, checkpoint=checkpoint, path=weights)
    keys = [(r['dataset'], r['split'], r['layout_id'], int(r['seed']), r['variant'], r['trial']) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('duplicate saved model/layout/seed result keys')
    completed = {key for key, row in zip(keys, rows)
                 if int(row['coordination_calls']) > 0 and row['solution']
                 and row['status'] in {status.value for status in ScheduleStatus}}
    saved = 0
    for source in ('original', 'scale1000'):
        source_variants = variants if source == 'original' else ('full_gnn',)
        seeds = SEEDS if source == 'original' else SEEDS[:1]
        for name, taskset in iter_tasksets(split, source):
            for seed in seeds:
                for variant in source_variants:
                    key = source, split, name, seed, variant, 'main'
                    if key in completed:
                        print('BR_REUSED', *key, flush=True)
                        continue
                    print('BR_START', *key, flush=True)
                    row = run_one(split, name, taskset, seed, dataset='scale1000', source=source,
                                   variant=variant, model=models[variant], checkpoint=checkpoint)
                    append_result(row, 'scale1000')
                    rows.append(row); completed.add(key); saved += 1
                    if saved % 10 == 0:
                        update_scale_report(checkpoint=checkpoint, result_rows=rows)
    update_scale_report(checkpoint=checkpoint, result_rows=rows)
    print('BR_EXPERIMENT_DONE', split, 'new_rows', saved, flush=True)
    if split == 'validation':
        print('BR_VALIDATION_ADMISSION', json_text(validation_admission(rows)), flush=True)


def update_scale_report(*, checkpoint=None, result_rows=None):
    """Print native-policy summaries; historical and migration reports are read-only."""
    rows = read_results('scale1000') if result_rows is None else result_rows
    summaries = [summarize_group(rows, source=source, split=split, variant=variant)
                 for source in ('original', 'scale1000') for split in ('validation', 'test')
                 for variant in MODEL_VARIANTS]
    summary=dict(evaluation_policy=EXPERIMENT_SCOPE.reference_scheduler_policy_id,
                 summaries=[item for item in summaries if item['runs']],
                 admission=validation_admission(rows))
    print('BR_NATIVE_SUMMARY',json_text(summary),flush=True)
    return summary


def update_readme():
    """Current-policy summaries stay in the native report; history is unchanged."""
    return update_scale_report()


def update_report(*, checkpoint=None, result_rows=None):
    """Print native smoke summaries without writing historical files."""
    rows = read_results() if result_rows is None else result_rows
    summary=[dict(layout_id=r['layout_id'],seed=r['seed'],status=r['status'],
                  cmax_s=r.get('cmax_s'),runtime_s=r['runtime_s']) for r in rows]
    print('BR_NATIVE_SMOKE_SUMMARY',json_text(summary),flush=True)
    return summary


def prepare(args):
    """One TRAIN layout: interface checks only, with no labels or weight writes."""
    normalization = fit_training_normalization(args.dataset)
    name, taskset = next(iter(training_tasksets(args.dataset)))
    workspace = FixedWorkspace(taskset, CONFIG, normalization=normalization)
    settings = BRConfig(candidates=4)
    rng = random.Random(args.training_seed)
    state = workspace.initialize(rng, settings, time.perf_counter() + settings.time_limit)
    if state is None:
        raise RuntimeError('no initial TRAIN state')
    actions = candidate_actions(workspace, state, settings, rng)
    graph = local_graph(workspace, state, actions)
    if not actions:
        raise RuntimeError('the selected TRAIN state has no legal actions')
    evaluations = workspace.evaluations
    model = make_ranker(normalization=normalization)
    scores = model(graph)
    scores.square().mean().backward()
    finite = bool(torch.isfinite(scores).all() and all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
    if not finite or len(graph.nodes) != len(taskset.tasks) + 4:
        raise RuntimeError('invalid graph, outputs or gradients')
    if workspace.evaluations != evaluations:
        raise RuntimeError('graph construction/forward unexpectedly scheduled a candidate')
    print('BR_PREPARED', json_text(dict(layout_id=name, split='train',
        atomic_tasks=len(taskset.tasks), nodes=list(graph.nodes.shape),
        edge_relations=[EDGE_RELATIONS[i] for i in sorted(set(graph.relations.tolist()))],
        edges=list(graph.edge_attr.shape), actions=list(graph.action_features.shape),
        finite_outputs_and_gradients=finite, normalization=asdict(normalization),
        initialization=workspace.initialization, native_evaluations=evaluations,
        graph_scheduler_calls=0, labels_generated=0, optimizer_steps=0, files_written=0)), flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage', choices=('prepare','train','teacher-check','depth-train','depth-validation','deadlock-diagnose',
                                        'validation','test','summary','smoke','init-only'))
    parser.add_argument('--dataset', choices=('original', 'scale1000'), default='scale1000')
    parser.add_argument('--training-seed', type=int, default=20261126)
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--label-workers','--workers',dest='label_workers',type=int,default=56,
                        help='TRAIN label, validation or diagnosis processes, one thread each (Windows: 1..61)')
    parser.add_argument('--train-threads',type=int,default=56,help='CPU threads for the single GNN optimizer process')
    parser.add_argument('--depths',nargs='+',type=int,choices=(1,2,3,4),help='depth-train: 1 3 4; validation/diagnosis: all four')
    parser.add_argument('--depth',type=int,choices=(1,2,3,4),help='optional single diagnosis depth; default: all four')
    parser.add_argument('--variant', choices=MODEL_VARIANTS, default='full_gnn')
    parser.add_argument('--weights', type=Path, help='new atomic-model checkpoint; historical weights are incompatible')
    parser.add_argument('--layouts', nargs='+', help='distinct TRAIN layout IDs; omitted means all TRAIN for training')
    parser.add_argument('--seed', type=int, default=20261110)
    parser.add_argument('--trial', default='main')
    parser.add_argument('--init-split', choices=('train', 'validation', 'all'), default='train')
    parser.add_argument('--init-limit', type=int, help='optional first 1..50 selected TRAIN layouts for development')
    parser.add_argument('--init-time-limit', type=float, default=5.)
    parser.add_argument('--init-evaluations', type=int, default=32)
    parser.add_argument('--init-workers', type=int, default=1,
                        help='initialization-only processes, each with one CPU thread')
    parser.add_argument('--init-retry-failed', action='store_true',
                        help='append another attempt for failed TRAIN cases; previous rows remain intact')
    parser.add_argument('--init-rerun-all', action='store_true',
                        help='rerun all selected TRAIN layouts and append results, including earlier successes')
    args = parser.parse_args()
    set_num_threads(1); torch.set_num_threads(1)
    if args.stage == 'init-only':
        if (args.init_retry_failed or args.init_rerun_all) and args.init_split != 'train':
            parser.error('rerun/retry options are TRAIN-only; independent VALIDATION is run once')
        initialization_experiment(args)
    elif args.stage == 'prepare':
        prepare(args)
    elif args.stage == 'teacher-check':
        if args.dataset != 'scale1000' or args.layouts is not None:
            parser.error('teacher-check validates full scale1000 TRAIN without --layouts')
        check_training_teachers()
    elif args.stage == 'train':
        train(args)
    elif args.stage == 'depth-train':
        depth_train(args)
    elif args.stage == 'depth-validation':
        depth_validation(args)
    elif args.stage == 'deadlock-diagnose':
        deadlock_diagnose(args)
    elif args.stage in ('validation', 'test'):
        if args.dataset != 'scale1000':
            raise ValueError('formal stages use the new scale1000 checkpoint; old experiments are preserved')
        run_experiment(args.stage, variant=args.variant, weights=args.weights)
    elif args.stage == 'smoke':
        if args.dataset != 'original':
            raise ValueError('the previous TRAIN smoke uses --dataset original; this round uses validation')
        model, checkpoint = load_model(variant=args.variant, path=args.weights)
        tasksets = {name:ts for split,name,ts in load_tasksets() if split=='train'}
        layouts = args.layouts or ('train_01', 'train_12', 'train_30')
        if len(layouts) != len(set(layouts)) or any(name not in tasksets for name in layouts):
            raise ValueError('smoke layouts must be distinct existing TRAIN layouts')
        existing = read_results()
        for name in layouts:
            previous = next((r for r in existing if r['trial']==args.trial and r['split']=='train'
                             and r['layout_id']==name and int(r['seed'])==args.seed), None)
            if previous is not None:
                print('BR_SMOKE_REUSED',name,args.seed,previous['status'],previous['cmax_s'],flush=True)
                continue
            row = run_one('train',name,tasksets[name],args.seed,trial=args.trial,model=model,checkpoint=checkpoint)
            append_result(row)
            existing.append(row)
            update_report(checkpoint=checkpoint,result_rows=existing)
    else:
        if args.dataset == 'scale1000':
            update_scale_report()
            update_readme()
            print('BR_VALIDATION_ADMISSION', json_text(validation_admission(read_results('scale1000'))), flush=True)
        else:
            update_report()
            for row in read_results():
                print('BR_SMOKE_SUMMARY',json_text({k:v for k,v in row.items() if k not in ('solution','diagnostic')}),flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('BR_INTERRUPTED: in-memory progress was discarded; saved teachers/checkpoints/results are kept.',flush=True)
        raise SystemExit(130)

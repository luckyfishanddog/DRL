"""Run the original S3a WAG+VNS on VALIDATION, TRAIN or TEST."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
import csv
from dataclasses import asdict, replace
from functools import partial
import io
from itertools import combinations, islice
import json
import math
import os
import random
from statistics import mean, median, pstdev
import time

import run_hga_k2_0p5m_train as pipeline
from mrta_baselines.wag_vns import AdaptedWAGConfig, run_adapted_wag_vns


SAMPLE_COUNT = 50
SETTINGS = AdaptedWAGConfig()
OUTPUT = pipeline.ROOT / 'experiments/wag_vns_s3a_validation'
TEACHERS = pipeline.ROOT / 'results/tcp_event_v1/wag_0p5m_s3a_teachers'
TEACHER_SEEDS = (pipeline.SEED, *pipeline.experiment.PAIR_REPEAT_SEEDS)
FIELDS = (
    'layout_id', 'atomic_task_count', 'initial_feasible', 'initial_cmax_s',
    'final_feasible', 'final_cmax_s', 'iterations', 'initialization_s',
    'search_s', 'total_s', 'failure_reason',
)
RUN_PARAMETERS = dict(**asdict(SETTINGS), init_mode='original', time_limit='inf', certify=False)
RUN_FIELDS = (*FIELDS, 'geometry_seed', 'seed', 'parameters', 'evaluation_policy',
              'termination_reason', 'native_evaluations', 'initial_native_evaluations', 'runtime_environment')
TEACHER_FIELDS = (*RUN_FIELDS, 'teacher', 'solution')
WAG_MODEL = pipeline.ROOT / 'models/tcp_event_v1/gnn_init_vns_wag/assignment_gat2.pt'
TRAINING_HISTORY = pipeline.ROOT / 'experiments/gnn_init_vns_wag/training_history.csv'
GNN_OUTPUT = pipeline.ROOT / 'experiments/test_gnn_init_vns_wag'
GNN_METHODS = ('gnn_wag_vns', 'gnn_vns4', 'gnn_vns6')
GNN_ROUNDS, GNN_BUDGET = 50, 24
ROUND_CHECKPOINTS = (10, 25, 50)
GNN_FIELDS = (
    'split', 'layout_id', 'geometry_seed', 'atomic_task_count', 'model', 'seed', 'evaluation_policy',
    'initial_status', 'initial_cmax_s', 'final_status', 'final_cmax_s',
    *(f'cmax_{n}_s' for n in ROUND_CHECKPOINTS), 'iterations',
    'initial_native_evaluations', 'search_native_evaluations', 'native_evaluations',
    'initialization_s', 'search_s', 'total_s', 'runtime_environment', 'initial_state', 'solution',
)


def validation_sample():
    saved = pipeline.ASSIGNMENT_VALIDATION / 'gnn_vns.csv'
    if saved.exists():
        csv.field_size_limit(pipeline.LIMIT)
        with saved.open(encoding='utf-8', newline='') as stream:
            names = [row['layout_id'] for row in islice(csv.DictReader(stream), SAMPLE_COUNT)]
        if len(set(names)) == SAMPLE_COUNT:
            items = pipeline.load_inputs(pipeline.VALIDATION, expected_count=500, wanted=set(names))
            by_name = {item['name']: item for item in items}
            if len(by_name) == SAMPLE_COUNT:
                return [by_name[name] for name in names], str(saved.relative_to(pipeline.ROOT))
    items = pipeline.load_inputs(pipeline.VALIDATION, expected_count=500)
    return pipeline._assignment_validation_order(items)[:SAMPLE_COUNT], '_assignment_validation_order'


def solve_layout(item, *, seed=pipeline.SEED, save_solution=False, environment=None, quiet=False):
    with ExitStack() as stack:
        if quiet:
            sink = stack.enter_context(open(os.devnull, 'w', encoding='utf-8'))
            stack.enter_context(redirect_stdout(sink))
        else:
            print('WAG_START', item['name'], item['atoms'], flush=True)
        result = run_adapted_wag_vns(
            item['taskset'].parents, pipeline.CONFIG, SETTINGS, seed=seed,
            time_limit=math.inf, scope=pipeline.SCOPE, checkpoints=(), certify=False,
            candidate_evaluator=pipeline.base.priority_schedule, fixed_taskset=item['taskset'],
            init_mode='original', initialization_only=False,
        )
    initial = result.initial_candidate
    final = result.schedule
    reason = ''
    if initial is None:
        counts = result.tcp_diagnostics['initialization']
        reason = next((key for key in ('dispatch_deadlock', 'initial_tcp_conflict', 'numeric_failure')
                       if counts[key]), result.termination_reason.lower())
        if not counts['native_evaluations'] and result.accounting['construction_rejected']:
            reason = next((message for message in result.diagnostics if message.startswith('WAG initialization:')),
                          'construction_rejected')
    row = dict(
        layout_id=item['name'], atomic_task_count=item['atoms'], initial_feasible=int(initial is not None),
        initial_cmax_s=None if initial is None else initial.metrics.cmax,
        final_feasible=int(final is not None and final.feasible), final_cmax_s=None if final is None else final.cmax,
        iterations=result.iterations, initialization_s=result.initialization_time,
        search_s=result.search_time if result.iterations else 0.0, total_s=result.actual_runtime,
        failure_reason=reason,
    )
    if environment is not None:
        row.update(geometry_seed=item['geometry_seed'], seed=seed,
                   parameters=pipeline.experiment.json_text(RUN_PARAMETERS),
                   evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id,
                   termination_reason=result.termination_reason, native_evaluations=result.reference_calls,
                   initial_native_evaluations=result.initial_reference_calls, runtime_environment=environment)
    if save_solution:
        payload = (pipeline.experiment.solution_record(result.solution, result.directions, pipeline.CONFIG)
                   if row['final_feasible'] and result.iterations == SETTINGS.imax else None)
        row.update(teacher='WAG+VNS', solution=pipeline.experiment.json_text(payload) if payload else '')
        if row['final_feasible'] and not usable_teacher(row, item):
            row.update(solution='', failure_reason='invalid_atomic_assignment')
    return row


def runtime_environment(workers):
    machine = pipeline.base.resource_info(workers)
    return pipeline.experiment.json_text({key: machine[key] for key in
                                         ('hostname', 'cpu_model', 'threads_per_worker')})


def complete_run(row, item):
    try:
        if (row['layout_id'] != item['name'] or int(row['atomic_task_count']) != item['atoms']
                or int(row['geometry_seed']) != item['geometry_seed']
                or int(row['seed']) not in TEACHER_SEEDS or json.loads(row['parameters']) != RUN_PARAMETERS
                or row['evaluation_policy'] != pipeline.SCOPE.reference_scheduler_policy_id):
            return False
        if int(row['final_feasible']) == 1:
            return (int(row['iterations']) == SETTINGS.imax and row['termination_reason'] == 'ITERATION_LIMIT'
                    and math.isfinite(float(row['final_cmax_s'])) and float(row['final_cmax_s']) > 0)
        return (int(row['final_feasible']) == 0 and int(row['iterations']) == 0 and not row['final_cmax_s']
                and row['termination_reason'] in ('INITIALIZATION_FAILED', 'NUMERIC_FAILURE')
                and bool(row['failure_reason']))
    except (KeyError, TypeError, ValueError):
        return False


def usable_teacher(row, item):
    if not complete_run(row, item) or int(row['final_feasible']) != 1 or row.get('teacher') != 'WAG+VNS':
        return False
    try:
        payload = json.loads(row['solution'])
        tasks = {task.task_id: task for task in item['taskset'].tasks}
        assignments = payload['assignments']
        if (assignments.keys() != tasks.keys()
                or any(robot not in tasks[atom].eligible_robots for atom, robot in assignments.items())):
            return False
        solution, bits = pipeline.experiment.restore_solution(item['taskset'], row)
        atoms = pipeline.experiment.expand_routes(solution.routes)
        return (sum(map(len, atoms)) == len(tasks) and len(bits) == 4
                and all(len(route.block_ids) == len(direction) and all(bit in (0, 1) for bit in direction)
                        for route, direction in zip(solution.routes, bits)))
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return False


def teacher_records(items):
    by_name = {item['name']: item for item in items}
    attempts, teachers = set(), {}
    for row in pipeline.experiment.read_rows('teachers', directory=TEACHERS):
        name = row['layout_id']
        item = by_name.get(name)
        if item is None or not complete_run(row, item) or row.get('teacher') != 'WAG+VNS':
            continue
        seed = int(row['seed'])
        if seed not in TEACHER_SEEDS:
            continue
        if usable_teacher(row, item):
            if name not in teachers or seed < int(teachers[name]['seed']):
                teachers[name] = row
        elif int(row['final_feasible']) and row['failure_reason'] != 'invalid_atomic_assignment':
            continue
        attempts.add((name, seed))
    return attempts, teachers


def teachers_stage(workers):
    items = pipeline.load_inputs()
    by_name = {item['name']: item for item in items}
    attempts, teachers = teacher_records(items)
    environment = runtime_environment(workers)

    def save(row):
        name = row['layout_id']
        pipeline.experiment.append_row('teachers', row, directory=TEACHERS,
                                       fieldnames=TEACHER_FIELDS, allow_shards=True)
        if not complete_run(row, by_name[name]):
            raise RuntimeError(f'{name}: WAG teacher run ended before a terminal result')
        attempts.add((name, int(row['seed'])))
        if row['solution']:
            teachers[name] = row

    for seed in TEACHER_SEEDS:
        pending = [item for item in items if item['name'] not in teachers and (item['name'], seed) not in attempts]
        job = partial(solve_layout, seed=seed, save_solution=True, environment=environment, quiet=True)
        pipeline._run_assignment_jobs(pending, set(), workers, pipeline.base.worker_init, job, save)
    print('WAG_TEACHERS', len(teachers), '/', len(by_name), 'attempts', len(attempts), flush=True)
    return items, teachers


def validation_records(items):
    by_name = {item['name']: item for item in items}
    legacy = pipeline.experiment.read_rows('results', directory=OUTPUT)
    rows = {row['layout_id']: row for row in legacy
            if row['layout_id'] in by_name and int(row['final_feasible']) == 1
            and int(row['iterations']) == SETTINGS.imax and row['final_cmax_s']
            and int(row['atomic_task_count']) == by_name[row['layout_id']]['atoms']}
    for row in pipeline.experiment.read_rows('results_remaining', directory=OUTPUT):
        name = row['layout_id']
        if name not in rows and name in by_name and complete_run(row, by_name[name]) and int(row['seed']) == pipeline.SEED:
            rows[name] = row
    return rows


def full_validation_stage(workers):
    items = pipeline.load_inputs(pipeline.VALIDATION, expected_count=500)
    rows = validation_records(items)
    pending = [item for item in items if item['name'] not in rows]
    job = partial(solve_layout, environment=runtime_environment(workers), quiet=True)

    def save(row):
        pipeline.experiment.append_row('results_remaining', row, directory=OUTPUT,
                                       fieldnames=RUN_FIELDS, allow_shards=True)
        rows[row['layout_id']] = row

    print('WAG_VALIDATION', len(rows), '/', len(items), 'pending', len(pending), flush=True)
    pipeline._run_assignment_jobs(pending, set(), workers, pipeline.base.worker_init, job, save)
    report = summarize(list(rows.values()), 'all 500 VALIDATION layouts', pipeline.VALIDATION)
    pipeline.experiment.write_text(OUTPUT / 'summary_full.json',
                                   json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    return rows


def train_assignment_stage(workers, train_threads, *, items=None, teachers=None):
    from run_gnn_vns_br import fit_training_normalization

    started = time.perf_counter()
    if items is None:
        items = pipeline.load_inputs()
        attempts, teachers = teacher_records(items)
        pending = [item['name'] for item in items if item['name'] not in teachers
                   and any((item['name'], seed) not in attempts for seed in TEACHER_SEEDS)]
        if pending:
            raise ValueError(f'{len(pending)} TRAIN layouts still have WAG teacher attempts pending')
    ordered = [item for item in items if item['name'] in teachers]
    if len(ordered) < 2:
        raise ValueError(f'{len(ordered)} usable WAG teachers, at least two are needed for the TRAIN holdout')
    random.Random(pipeline.TRAINING_SEED).shuffle(ordered)
    held_count = max(1, len(ordered) // 10)
    held, training = ordered[:held_count], ordered[held_count:]
    normalization = fit_training_normalization(tasksets=((item['name'], item['taskset']) for item in training))
    settings = dict(
        teacher='WAG+VNS', epochs=24, seed=pipeline.TRAINING_SEED, learning_rate=3.e-4,
        spatial_weight=.02, batch_size=8, normalization=asdict(normalization),
        training_layouts=[item['name'] for item in training], held_train_layouts=[item['name'] for item in held],
    )
    checkpoint = pipeline._read_assignment_checkpoint(WAG_MODEL, 2, settings) if WAG_MODEL.exists() else None
    if checkpoint is None or len(checkpoint['history']) < settings['epochs']:
        data = pipeline._assignment_training_examples(ordered, settings, workers, train_threads, started,
                                                      teachers=teachers)
        checkpoint = pipeline._fit_assignment_model(data, settings, depth=2, path=WAG_MODEL, checkpoint=checkpoint)
    buffer = io.StringIO(newline='')
    fields = ('epoch', 'train_loss', 'held_loss', 'held_accuracy', 'train_s', 'epoch_s', 'selected')
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for row in checkpoint['history']:
        writer.writerow(dict(row, selected=int(row['epoch'] == checkpoint['selected_epoch'])))
    TRAINING_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(TRAINING_HISTORY, buffer.getvalue())
    print('WAG_GAT2', len(training), len(held), 'selected_epoch', checkpoint['selected_epoch'], flush=True)
    return checkpoint


def saved_initial_state(workspace, state):
    import numpy as np

    def numbers(array):
        finite = np.isfinite(array)
        return array.tolist() if finite.all() else np.where(finite, array, None).tolist()

    return pipeline.experiment.json_text(dict(
        solution=pipeline.experiment.solution_record(workspace.solution(state), state.bits, pipeline.CONFIG),
        native_code=state.native_code, completion=numbers(state.completion),
        operations=[numbers(operations) for operations in state.operations],
        costs=numbers(state.costs), loads=numbers(state.loads),
    ))


def restore_initial_state(workspace, row):
    import numpy as np
    from mrta_reference.model import ScheduleStatus
    from mrta_search.gnn_vns_br import State

    saved = json.loads(row['initial_state'])
    payload = saved['solution']
    routes = [np.array([workspace.index[job] for job in route], np.int64) for route in payload['routes']]
    bits = [np.array(route, np.int64) for route in payload['directions']]
    workspace.validate(routes, bits)
    status = ScheduleStatus(row['initial_status'])
    value = float(row['initial_cmax_s']) if row['initial_cmax_s'] else (
        math.nan if status is ScheduleStatus.NUMERIC_FAILURE else math.inf)
    return State(routes, bits, value, np.array(saved['completion'], dtype=float), np.array(saved['costs'], dtype=float),
                 np.array(saved['loads'], dtype=float), [np.array(ops, dtype=float).reshape(-1, 9) for ops in saved['operations']],
                 status, native_code=saved['native_code'])


def gnn_search_job(job):
    from mrta_search.gnn_vns_br import FixedWorkspace
    from mrta_search.traditional_vns import VNS4, VNS6, initialize_assignment, run_vns

    item, methods, saved, environment = job
    model = pipeline._ASSIGNMENT_MODEL
    started = time.perf_counter()
    workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=model.normalization)
    if saved is None:
        initialized = initialize_assignment(workspace, pipeline.SEED, model)
        shared = initialized.state
        initialization_s = time.perf_counter() - started
        initial_calls = initialized.evaluations
        payload = saved_initial_state(workspace, shared)
    else:
        shared = restore_initial_state(workspace, saved)
        initialization_s = float(saved['initialization_s'])
        initial_calls = int(saved['initial_native_evaluations'])
        payload = saved['initial_state']

    rows = []
    for method in methods:
        state = deepcopy(shared)
        started = time.perf_counter()
        if method == 'gnn_wag_vns':
            trace = {}

            def checkpoint(iteration, cmax):
                if iteration in ROUND_CHECKPOINTS:
                    trace[iteration] = cmax

            with open(os.devnull, 'w', encoding='utf-8') as sink, redirect_stdout(sink):
                result = run_adapted_wag_vns(
                    item['taskset'].parents, pipeline.CONFIG, replace(SETTINGS, imax=GNN_ROUNDS),
                    seed=pipeline.SEED, time_limit=math.inf, scope=pipeline.SCOPE, checkpoints=(),
                    certify=False, candidate_evaluator=pipeline.base.priority_schedule, fixed_taskset=item['taskset'],
                    native_start=(workspace.solution(state), workspace.schedule_result(state)),
                    round_observer=checkpoint,
                )
            status, cmax = result.schedule.status.value, result.schedule.cmax
            solution, bits = result.solution, result.directions
            rounds, calls = result.iterations, result.reference_calls
            convergence = tuple(trace[n] for n in ROUND_CHECKPOINTS)
        else:
            operators = VNS4 if method == 'gnn_vns4' else VNS6
            result = run_vns(workspace, state, operators, pipeline.SEED,
                             rounds=GNN_ROUNDS, budget=GNN_BUDGET, checkpoints=ROUND_CHECKPOINTS)
            status, cmax = result.state.status.value, result.state.value if result.state.feasible else None
            solution, bits = workspace.solution(result.state), result.state.bits
            rounds, calls, convergence = GNN_ROUNDS, result.evaluations, result.convergence
        search_s = time.perf_counter() - started
        row = dict(
            split='validation', layout_id=item['name'], geometry_seed=item['geometry_seed'],
            atomic_task_count=item['atoms'], model=WAG_MODEL.relative_to(pipeline.ROOT).as_posix(),
            seed=pipeline.SEED, evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id,
            initial_status=shared.status.value, initial_cmax_s=shared.value if shared.feasible else None,
            final_status=status, final_cmax_s=cmax, iterations=rounds,
            initial_native_evaluations=initial_calls, search_native_evaluations=calls,
            native_evaluations=initial_calls + calls, initialization_s=initialization_s,
            search_s=search_s, total_s=initialization_s + search_s, runtime_environment=environment,
            initial_state=payload if method == 'gnn_wag_vns' else '',
            solution=pipeline.experiment.json_text(pipeline.experiment.solution_record(solution, bits, pipeline.CONFIG)),
            **{f'cmax_{n}_s': value for n, value in zip(ROUND_CHECKPOINTS, convergence)},
        )
        rows.append((method, row))
    return rows


def gnn_validation_records(items):
    by_name = {item['name']: item for item in items}
    complete = {}
    for method in GNN_METHODS:
        rows = pipeline.experiment.read_rows(method, directory=GNN_OUTPUT)
        complete[method] = {
            row['layout_id']: row for row in rows
            if row['layout_id'] in by_name and row['split'] == 'validation'
            and int(row['geometry_seed']) == by_name[row['layout_id']]['geometry_seed']
            and int(row['atomic_task_count']) == by_name[row['layout_id']]['atoms']
            and row['model'] == WAG_MODEL.relative_to(pipeline.ROOT).as_posix()
            and int(row['seed']) == pipeline.SEED and int(row['iterations']) == GNN_ROUNDS
            and row['evaluation_policy'] == pipeline.SCOPE.reference_scheduler_policy_id
            and row['solution'] and (method != 'gnn_wag_vns' or row['initial_state'])
        }
    return complete


def gnn_validation_stage(workers):
    checkpoint = pipeline._read_assignment_checkpoint(WAG_MODEL, 2)
    if checkpoint['settings'].get('teacher') != 'WAG+VNS' or len(checkpoint['history']) != 24:
        raise ValueError('GNN validation requires the completed 24-epoch WAG-teacher checkpoint')
    items = pipeline.load_inputs(pipeline.VALIDATION, expected_count=500)
    complete = gnn_validation_records(items)
    environment = runtime_environment(workers)
    pending = []
    for item in items:
        name = item['name']
        missing = tuple(method for method in GNN_METHODS if name not in complete[method])
        if missing:
            pending.append((item, missing, complete['gnn_wag_vns'].get(name), environment))

    def save(rows):
        # The WAG row retains the shared native initialization for partial-layout resumes.
        for method, row in rows:
            pipeline.experiment.append_row(method, row, directory=GNN_OUTPUT, fieldnames=GNN_FIELDS, allow_shards=True)

    pipeline._run_assignment_jobs(pending, set(), workers, pipeline._assignment_worker_init, gnn_search_job,
                                  save, initargs=(WAG_MODEL,))


def history_rows(stem, directory):
    csv.field_size_limit(pipeline.LIMIT)
    for path in pipeline.experiment.result_paths(stem, directory):
        with path.open(encoding='utf-8', newline='') as file:
            yield from csv.DictReader(file)


def metrics(row):
    def number(*fields):
        for name in fields:
            if row.get(name) not in ('', None):
                return float(row[name])
        return None

    initial_feasible = row.get('initial_status') == 'FEASIBLE' or number('initial_feasible', 'initialization_feasible') == 1
    final_feasible = (row.get('final_status', row.get('status')) == 'FEASIBLE'
                      or number('final_feasible') == 1)
    provenance = json.loads(row.get('runtime_environment') or '{}')
    return dict(
        initial_feasible=initial_feasible, final_feasible=final_feasible,
        initial_cmax=number('initial_cmax_s') if initial_feasible else None,
        final_cmax=number('final_cmax_s', 'native_cmax_s') if final_feasible else None,
        init_s=number('initialization_s', 'initialization_runtime_s', 'restoration_s'),
        search_s=number('search_s', 'search_runtime_s', 'vns_s'),
        total_s=number('total_s', 'runtime_s'), calls=number('native_evaluations'),
        cpu=provenance.get('cpu_model', '').strip(),
        **{f'round_{n}': number(f'cmax_{n}_s') for n in ROUND_CHECKPOINTS},
    )


def split_metrics(items):
    valid_ids = {item['name'] for item in items}

    def group(rows):
        return {row['layout_id']: metrics(row) for row in rows}

    validation = {'WAG+VNS': group(validation_records(items).values())}
    gnn_labels = dict(zip(GNN_METHODS, ('GNN+VNS（WAG）', 'GNN+VNS-4', 'GNN+VNS-6')))
    for method, rows in gnn_validation_records(items).items():
        validation[gnn_labels[method]] = group(rows.values())
    history = pipeline.ASSIGNMENT_VALIDATION
    validation['HGA-K2'] = group(row for row in history_rows('hga_k2', history) if row['layout_id'] in valid_ids)
    validation['Hybrid-VNS-4'] = group(
        row for row in history_rows('hybrid_vns_4', history) if row['layout_id'] in valid_ids)
    for depth in (1, 3, 4):
        validation[f'HGA 教师 GAT-{depth}+VNS-6'] = {}
    for row in history_rows('results', pipeline.ASSIGNMENT_DEPTH_RESULTS):
        if row['split'] == 'validation' and row['layout_id'] in valid_ids and row['gat_layers'] in ('1', '3', '4'):
            validation[f"HGA 教师 GAT-{row['gat_layers']}+VNS-6"][row['layout_id']] = metrics(row)
    validation['HGA 教师 GAT-2+VNS-6'] = {}
    validation['HGA 教师 GNN+VNS-4'] = {}
    for row in history_rows('gnn_vns', history):
        if row['layout_id'] in valid_ids:
            validation['HGA 教师 GAT-2+VNS-6'][row['layout_id']] = metrics(json.loads(row['C']))
            validation['HGA 教师 GNN+VNS-4'][row['layout_id']] = metrics(json.loads(row['B']))
    test = {
        'WAG+VNS': group(history_rows('wag_vns_s3a', pipeline.TEST_BASELINES)),
        'HGA-K2': group(history_rows('hga_k2', pipeline.TEST_BASELINES)),
        **{f'HGA 教师 GAT-{depth}+VNS-6': group(history_rows(f'gat{depth}_vns6', pipeline.ASSIGNMENT_TEST_RESULTS))
           for depth in (2, 3)},
    }
    return validation, test, tuple(gnn_labels.values())


def metric_table(groups, cohort_size):
    lines = [
        '| 方法 | 已保存 | 初始可行 | 最终可行 | 最终 Cmax 均值 | 中位数 | 总体标准差 | 初始化均值 | 搜索均值 | 在线总耗时均值 | 原生调用均值 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, group in groups.items():
        rows = list(group.values())
        final = values(rows, 'final_cmax')
        counts = [sum(row[key] for row in rows) for key in ('initial_feasible', 'final_feasible')]
        lines.append(
            f'| {name} | {len(rows)}/{cohort_size} | {counts[0]}/{cohort_size} | {counts[1]}/{cohort_size} | '
            f'{stat(final)} | {stat(final, median)} | {stat(final, pstdev)} | '
            f"{' | '.join(stat(values(rows, field)) for field in ('init_s', 'search_s', 'total_s', 'calls'))} |"
        )
    return lines


def values(rows, key):
    return [row[key] for row in rows if row[key] is not None]


def stat(data, reducer=mean):
    return f'{reducer(data):.2f}' if data else '—'


def pair_table(groups, comparisons):
    lines = [
        '| 方法 | 对照 | 共同排样 | 各自可行数 | 共同可行 | 胜／平／负 | 平均 Cmax 改善（%） | 共同排样在线均值（秒） |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name, reference in comparisons:
        a, b = groups[name], groups[reference]
        same = sorted(a.keys() & b.keys())
        pairs = [(a[key]['final_cmax'], b[key]['final_cmax']) for key in same
                 if a[key]['final_cmax'] is not None and b[key]['final_cmax'] is not None]
        diffs = [there - here for here, there in pairs]
        win = sum(d > 1.e-8 for d in diffs)
        tie = sum(abs(d) <= 1.e-8 for d in diffs)
        times = [(a[key]['total_s'], b[key]['total_s']) for key in same
                 if a[key]['total_s'] is not None and b[key]['total_s'] is not None]
        rate = stat([100 * (there - here) / there for here, there in pairs])
        lines.append(f"| {name} | {reference} | {len(same)} | "
                     f"{sum(a[k]['final_feasible'] for k in same)}／{sum(b[k]['final_feasible'] for k in same)} | "
                     f"{len(pairs)} | {win}／{tie}／{len(pairs)-win-tie} | {rate} | "
                     f"{stat([x for x, _ in times])}／{stat([y for _, y in times])} |")
    return lines


def timing_sources(groups):
    lines = []
    for name, group in groups.items():
        cpu = Counter(row['cpu'] or '未标注 CPU 的历史记录' for row in group.values())
        if cpu:
            details = '，'.join(f'{key}（{count} 例）' for key, count in sorted(cpu.items()))
            lines.append(f'- {name} 的计时来自 {details}。')
    return lines


def study_summary(*, teachers=None, checkpoint=None):
    items = pipeline.load_inputs(pipeline.VALIDATION, expected_count=500)
    if teachers is None:
        _, teachers = teacher_records(pipeline.load_inputs())
    if checkpoint is None and WAG_MODEL.exists():
        checkpoint = pipeline._read_assignment_checkpoint(WAG_MODEL, 2)
    validation, test, gnn = split_metrics(items)
    lines = [
        '# 0.5 m WAG 教师与 GNN-VNS',
        '',
        f'获得 {len(teachers)}/3000 份完成 500 轮的可行 WAG 教师。'
        '首轮种子为 20261129，失败例依次使用 20261130 和 20261131。',
    ]
    if any(len(validation[name]) < len(items) for name in ('WAG+VNS', *gnn)):
        lines.append('当前为中期汇总，正式 VALIDATION 批次仍有排样待完成。')
    if checkpoint is not None:
        settings = checkpoint['settings']
        lines.append(f"AssignmentGAT-2 已训练 {len(checkpoint['history'])}/24 轮，"
                     f"TRAIN 梯度训练和内部留出分别为 {len(settings['training_layouts'])} 和 "
                     f"{len(settings['held_train_layouts'])} 组。当前最低留出损失对应第 {checkpoint['selected_epoch']} 轮。")
    lines.extend([
        '', '## VALIDATION', '',
        '可行数以 500 组为分母，已保存列列出实际进度。Cmax 统计使用可行结果，耗时统计使用已保存结果。'
        '降幅为同一排样上相对对照组的 Cmax 降低百分比，双方都可行时纳入。平局容差为 1e-8 秒。'
        'Cmax 和耗时均以秒计。', '',
        *metric_table(validation, len(items)), '',
        'WAG 各跑 500 轮。三个新 GNN 方法共用每例的初始路线和调度，各跑 50 轮。'
        '传统 VNS-4 和 VNS-6 每轮至多调用 24 次原生调度。'
        '共用原生初值保存在 `gnn_wag_vns.csv` 的 `initial_state` 列。'
        '历史 HGA 教师 GNN 使用 1000 轮。配对同时包含教师和搜索预算的差异。', '',
        *pair_table(validation, [
            *(('WAG+VNS', name) for name in validation if name not in ('WAG+VNS', *gnn)),
            *((method, name) for method in gnn for name in validation if name not in gnn),
            *combinations(gnn, 2),
        ]), '',
        '### 三组新方法的收敛', '',
        '各单元格为可行结果的平均 Cmax 和可行数。初始到终值的配对改善仅使用两个阶段均可行的排样。', '',
        '| 方法 | 初始 | 10 轮 | 25 轮 | 50 轮 | 初始到终值共同可行 | 平均改善（%） |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ])
    for name in gnn:
        rows = list(validation[name].values())
        cells = [f'{stat(data)}／{len(data)}' for key in ('initial_cmax', *(f'round_{n}' for n in ROUND_CHECKPOINTS))
                 for data in [values(rows, key)]]
        changes = [100 * (row['initial_cmax'] - row['final_cmax']) / row['initial_cmax'] for row in rows
                   if row['initial_cmax'] is not None and row['final_cmax'] is not None]
        lines.append(f"| {name} | {' | '.join(cells)} | {len(changes)} | {stat(changes)} |")
    lines.extend([
        '', '### VALIDATION 耗时来源', '',
        'WAG 从原 50 例和本次续跑逐例读取，原 50 例未逐例标注 CPU。'
        '历史 HGA、GNN 和 Hybrid-VNS-4 使用各自 CSV 的原始计时。'
        'Hybrid-VNS-4 的初始化列是其可行性恢复阶段。'
        '本阶段计时保留各进程首次 JIT 的实际开销。跨硬件耗时仅供参考。', '',
        *timing_sources(validation), '',
        '## TEST 历史对照', '',
        '此节单独统计历史 500 组 TEST 结果。本次新 GNN 方法的正式运行使用 VALIDATION。', '',
        *metric_table(test, 500), '',
        *pair_table(test, [('WAG+VNS', reference) for reference in test if reference != 'WAG+VNS']), '',
        *timing_sources(test), '',
    ])
    GNN_OUTPUT.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(GNN_OUTPUT / 'summary.md', '\n'.join(lines))


def summarize(rows, cohort, dataset=pipeline.VALIDATION):
    failures = Counter(row['failure_reason'] for row in rows if row['failure_reason'])
    feasible = [row for row in rows if int(row['final_feasible'])]
    total = len(rows)
    initialized = sum(int(row['initial_feasible']) for row in rows)
    deadlocks = failures['dispatch_deadlock']
    return dict(
        dataset=str(dataset.relative_to(pipeline.ROOT)), cohort=cohort,
        scheduler=pipeline.SCOPE.reference_scheduler_policy_id, scope=pipeline.SCOPE.scope_id,
        scientific_configuration=pipeline.CONFIG.configuration_id, seed=pipeline.SEED,
        wag_settings=asdict(SETTINGS), init_mode='original', initialization_only=False, certify=False,
        sample_count=total, initial_feasible_count=initialized, initial_feasible_rate=initialized / total,
        final_feasible_count=len(feasible), final_feasible_rate=len(feasible) / total,
        search_started_count=sum(int(row['iterations']) > 0 for row in rows),
        full_search_count=sum(int(row['iterations']) == SETTINGS.imax for row in rows),
        dispatch_deadlock_count=deadlocks, dispatch_deadlock_rate=deadlocks / total,
        other_initialization_failure_count=total - initialized - deadlocks,
        failure_counts=dict(failures),
        deadlock_definition='Initialization failed and S3a returned dispatch code 2 for at least one candidate.',
        mean_final_cmax_s=mean(float(row['final_cmax_s']) for row in feasible) if feasible else None,
        mean_feasible_total_s=mean(float(row['total_s']) for row in feasible) if feasible else None,
        timing='Solver wall time per layout, including Numba compilation on each worker’s first layout.',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('validation', 'train', 'test'), default='validation')
    parser.add_argument('--full-validation', action='store_true', help='reuse and extend the saved validation sample')
    parser.add_argument('--study', choices=('all', 'fit', 'search', 'summary'),
                        help='run or resume the WAG teacher AssignmentGAT study')
    parser.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 4))
    parser.add_argument('--train-threads', type=int, default=min(os.cpu_count() or 1, 4))
    args = parser.parse_args()
    if not 1 <= args.workers <= 56:
        parser.error('--workers must be in 1..56')
    if not 1 <= args.train_threads <= 56:
        parser.error('--train-threads must be in 1..56')
    if args.study is not None:
        if args.split != 'validation' or args.full_validation:
            parser.error('--study selects its own TRAIN and VALIDATION stages')
        if args.study == 'all':
            full_validation_stage(args.workers)
            items, teachers = teachers_stage(args.workers)
            checkpoint = train_assignment_stage(args.workers, args.train_threads, items=items, teachers=teachers)
            gnn_validation_stage(args.workers)
            study_summary(teachers=teachers, checkpoint=checkpoint)
        elif args.study == 'fit':
            train_assignment_stage(args.workers, args.train_threads)
        elif args.study == 'search':
            gnn_validation_stage(args.workers)
        else:
            study_summary()
        return
    if args.full_validation and args.split != 'validation':
        parser.error('--full-validation applies to the validation split')
    if args.full_validation:
        full_validation_stage(args.workers)
        return
    if args.split == 'train':
        teachers_stage(args.workers)
        return

    if args.split == 'test':
        dataset, output, stem = pipeline.TEST, pipeline.TEST_BASELINES, 'wag_vns_s3a'
        items = pipeline.load_inputs(dataset, expected_count=500)
        cohort = 'all 500 TEST layouts'
        fields = (*FIELDS, 'runtime_environment')
        summary_name = f'{stem}_summary.json'
    else:
        dataset, output, stem = pipeline.VALIDATION, OUTPUT, 'results'
        items, cohort = validation_sample()
        fields, summary_name = FIELDS, 'summary.json'
    names = {item['name'] for item in items}
    experiment = pipeline.experiment
    rows = {row['layout_id']: row for row in experiment.read_rows(stem, directory=output)
            if row['layout_id'] in names}
    pending = [item for item in items if item['name'] not in rows]
    provenance = None
    if pending and args.split == 'test':
        environment = pipeline.base.resource_info(args.workers)
        provenance = experiment.json_text({key: environment[key] for key in
                                           ('hostname', 'cpu_model', 'threads_per_worker')})

    def save(row):
        if provenance is not None:
            row['runtime_environment'] = provenance
        experiment.append_row(stem, row, directory=output, fieldnames=fields)
        rows[row['layout_id']] = row
        print('WAG_SAVED', len(rows), '/', len(items), row['layout_id'],
              row['iterations'], row['final_cmax_s'], row['failure_reason'], flush=True)

    print('WAG_S3A', args.split, 'layouts', len(items), 'pending', len(pending), flush=True)
    pipeline._run_assignment_jobs(pending, set(), args.workers, None, solve_layout, save)
    report = json.dumps(summarize(list(rows.values()), cohort, dataset), indent=2,
                        ensure_ascii=False, allow_nan=False)
    experiment.write_text(output / summary_name, report + '\n')
    print(report, flush=True)


if __name__ == '__main__':
    main()

"""Validate Cmax-Rank GNN-guided dynamic HGA insertion on the saved 0.5 m layouts."""
from __future__ import annotations

import argparse
import json
import math
from statistics import mean

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison
import run_k5_cmax_rank_gnn as cmax_rank

import numpy as np
from mrta_reference.model import ScheduleStatus
from mrta_search.gnn_vns_br import FixedWorkspace, State
from mrta_search.traditional_vns import (
    INITIAL_CANDIDATES, INITIAL_EVALUATIONS, VNS6, VNS_EVALUATIONS, VNS_ROUNDS,
    initialize_hga_joint_assignment, run_vns,
)


OUTPUT = pipeline.ROOT / 'experiments/gnn_init_vns_k5_hga_joint'
EXPERIMENT = pipeline.experiment
INITIAL_CMAX_TARGET_S = 5506.40
BASE_FIELDS = (*comparison.KEYS, 'seed', 'evaluation_policy')
INIT_FIELDS = (*BASE_FIELDS, 'initial_status', 'initial_cmax_s', 'initialization_s',
               'complete_candidates', 'unique_candidates', 'initialization_evaluations',
               'repair_evaluations', 'initial_state', 'runtime_environment', 'error')
VNS_FIELDS = (*BASE_FIELDS, 'initial_status', 'initial_cmax_s', 'initialization_s',
              'final_status', 'final_cmax_s', 'search_s', 'total_s', 'iterations',
              'vns_evaluations', 'runtime_environment', 'error')


def layout_row(item):
    return dict(**comparison.layout_key(item), seed=pipeline.SEED,
                evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id)


def pack_initial(workspace, state):
    def numbers(array):
        return np.where(np.isfinite(array), array, None).tolist()

    return EXPERIMENT.json_text(dict(
        routes=[[workspace.numeric.ids[n] for n in route] for route in state.routes],
        directions=[bits.tolist() for bits in state.bits],
        value=state.value if math.isfinite(state.value) else None,
        native_code=state.native_code, completion=numbers(state.completion),
        operations=[numbers(ops) for ops in state.operations],
    ))


def unpack_initial(workspace, row):
    saved = json.loads(row['initial_state'])
    routes = [np.array([workspace.index[key] for key in route], np.int64) for route in saved['routes']]
    bits = [np.array(values, np.int64) for values in saved['directions']]
    operations = [np.asarray(ops, dtype=np.float64).reshape(-1, 9) for ops in saved['operations']]
    status = ScheduleStatus(row['initial_status'])
    value = saved['value']
    if value is None:
        value = math.nan if status is ScheduleStatus.NUMERIC_FAILURE else math.inf
    costs, loads = workspace.costs(routes, bits)
    return State(routes, bits, value, np.asarray(saved['completion'], dtype=np.float64), costs,
                 loads, operations, status, native_code=saved['native_code'])


def initialization_job(item):
    row = layout_row(item)
    try:
        model = pipeline._ASSIGNMENT_MODEL
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=model.normalization)
        initial = initialize_hga_joint_assignment(workspace, pipeline.SEED, model)
        state = initial.state
        row.update(initial_status=state.status.value, initial_cmax_s=state.value if state.feasible else None,
                   initialization_s=initial.seconds, complete_candidates=INITIAL_CANDIDATES,
                   unique_candidates=initial.candidates, initialization_evaluations=initial.evaluations,
                   repair_evaluations=initial.repair_evaluations, initial_state=pack_initial(workspace, state))
    except Exception as error:
        row['error'] = repr(error)
    return row


def vns_job(item):
    row = layout_row(item)
    try:
        saved = item['initial']
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG)
        initial = unpack_initial(workspace, saved)
        result = run_vns(workspace, initial, VNS6, pipeline.SEED)
        final = result.state
        row.update(initial_status=initial.status.value, initial_cmax_s=saved['initial_cmax_s'],
                   initialization_s=saved['initialization_s'], final_status=final.status.value,
                   final_cmax_s=final.value if final.feasible else None, search_s=result.seconds,
                   total_s=saved['initialization_s'] + result.seconds, iterations=VNS_ROUNDS,
                   vns_evaluations=result.evaluations)
    except Exception as error:
        row['error'] = repr(error)
    return row


def read_results(items, phase):
    by_id = {item['name']: item for item in items}
    rows = {}
    for row in EXPERIMENT.read_rows(phase, directory=OUTPUT):
        name = row['layout_id']
        if name not in by_id or any(row[key] != str(value) for key, value in layout_row(by_id[name]).items()):
            raise ValueError(f'{phase}: saved row differs from the current VALIDATION layout or settings: {name}')
        if row['error']:
            continue
        phases = ('initial',) if phase == 'initialization' else ('initial', 'final')
        for part in phases:
            status = ScheduleStatus(row[f'{part}_status'])
            row[f'{part}_feasible'] = status is ScheduleStatus.FEASIBLE
            if row[f'{part}_feasible']:
                row[f'{part}_cmax_s'] = comparison.number(row[f'{part}_cmax_s'], positive=True)
            else:
                row[f'{part}_cmax_s'] = None
        if phase == 'initialization':
            complete, unique, calls, repair = (int(row[key]) for key in (
                'complete_candidates', 'unique_candidates', 'initialization_evaluations', 'repair_evaluations'))
            if not (row['initial_state'] and 1 <= unique <= complete == INITIAL_CANDIDATES
                    and 0 <= repair <= 16 and calls == unique + repair <= INITIAL_EVALUATIONS):
                continue
            row['initialization_evaluations'] = calls
            row['repair_evaluations'] = repair
            row['unique_candidates'] = unique
        elif (int(row['iterations']) != VNS_ROUNDS
              or not 0 <= int(row['vns_evaluations']) <= VNS_EVALUATIONS * VNS_ROUNDS):
            continue
        for key in ('initialization_s',) if phase == 'initialization' else comparison.TIMES:
            row[key] = comparison.number(row[key])
        rows[name] = row
    return rows


def execute(items, saved, workers, phase):
    pending = [item for item in items if item['name'] not in saved]
    if not pending:
        return saved
    environment = pipeline.base.resource_info(workers)
    environment['workers'] = min(pipeline.base.worker_count(environment), len(pending))
    env_text = EXPERIMENT.json_text(environment)
    if phase == 'initialization':
        fields, job = INIT_FIELDS, initialization_job
        initializer, initargs = pipeline._assignment_worker_init, (cmax_rank.MODEL,)
    else:
        fields, job, initializer = VNS_FIELDS, vns_job, None
        initargs = ()
    completed = set(saved)

    def save(row):
        row['runtime_environment'] = env_text
        EXPERIMENT.append_row(phase, row, directory=OUTPUT, fieldnames=fields, allow_shards=True)
        if not row.get('error'):
            completed.add(row['layout_id'])
        print(phase, f'{len(completed)}/{len(items)}', row['layout_id'], row.get('error', ''), flush=True)

    pipeline._run_assignment_jobs(pending, set(), environment['workers'], initializer, job, save,
                                  initargs=initargs)
    return read_results(items, phase)


def feasible_values(rows, phase):
    return [row[f'{phase}_cmax_s'] for row in rows if row[f'{phase}_feasible']]


def vns_decision(initial, baseline):
    if initial.keys() != baseline.keys():
        return False, '初始化尚未覆盖全部 500 组。'
    values = feasible_values(initial.values(), 'initial')
    pairs = comparison.paired_stats(initial, baseline, initial, 'initial')
    enough_feasible = len(values) >= sum(row['initial_feasible'] for row in baseline.values())
    lower_cmax = bool(values) and mean(values) < INITIAL_CMAX_TARGET_S
    more_wins = pairs['wins'] > pairs['losses']
    conditions = [('平均 Cmax 低于 5506.40 s', lower_cmax), ('配对胜数大于负数', more_wins),
                  ('可行数不低于 Cmax-Rank', enough_feasible)]
    return all(passed for _, passed in conditions), '；'.join(
        f'{label}（{"达到" if passed else "未达到"}）' for label, passed in conditions) + '。'


def write_summary(initial, final, history):
    run, reason = vns_decision(initial, history['Cmax-Rank GNN'])
    decision = '进入 VNS-6' if run else '暂停于初始化阶段'
    lines = ['# Cmax-Rank GNN + HGA 动态联合插入', '',
             f'初始化 {len(initial)}/500 组，VNS-6 {len(final)}/500 组。**{decision}。**{reason}', '',
             'Cmax 统计限于可行解，胜平负和平均差值限于双方均可行的同一排样。', '']
    fmt = comparison.fmt
    for phase, rows in (('initial', initial), ('final', final)):
        if not rows:
            continue
        lines.extend(['## 初始化' if phase == 'initial' else '## VNS-6 最终结果', '',
                      '| 方法 | 可行数 | Cmax 均值 / 中位数 (s) | 对应阶段平均耗时 (s) |',
                      '|---|---:|---:|---:|'])
        time_key = 'initialization_s' if phase == 'initial' else 'total_s'
        for method, source in {'动态联合插入': rows, **history}.items():
            matched = [source[name] for name in rows]
            values = feasible_values(matched, phase)
            times = [row[time_key] for row in matched]
            lines.append(f'| {method} | {len(values)}/{len(matched)} ({len(values)/len(matched):.2%}) | '
                         f'{comparison.mean_median(values)} | {fmt(mean(times))} |')
        lines.extend(['', '| 动态联合插入对照方法 | 双方可行 | 胜 / 平 / 负 | 新方法减对照平均 Cmax (s) |',
                      '|---|---:|---:|---:|'])
        for method, source in history.items():
            stats = comparison.paired_stats(rows, source, rows, phase)
            lines.append(f"| {method} | {stats['both']} | {stats['wins']} / {stats['ties']} / {stats['losses']} | "
                         f"{fmt(stats['mean_gap'])} |")
        lines.append('')
    if initial:
        calls = [row['initialization_evaluations'] for row in initial.values()]
        repairs = [row['repair_evaluations'] for row in initial.values()]
        unique = [row['unique_candidates'] for row in initial.values()]
        lines.extend([f'每组平均构造 {INITIAL_CANDIDATES} 个完整候选，其中 {mean(unique):.2f} 个不同路线。'
                      f'平均原生 TCP 评价 {mean(calls):.2f} 次，范围 {min(calls)}–{max(calls)} 次，'
                      f'其中修复平均 {mean(repairs):.2f} 次。', ''])
    lines.extend(['## 运行环境', '', '运行时间包含各工作进程首次调用的 JIT 开销。'])
    for method, rows in {'动态联合插入初始化': initial, '动态联合插入 VNS-6': final, **history}.items():
        for (host, cpu, workers, threads), count in comparison.timing_profiles(rows.values()).items():
            lines.append(f'- {method} · {host or "未知主机"} · {cpu or "未知 CPU"} · '
                         f'{workers} 个进程 × {threads} 线程 · {count} 组')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    EXPERIMENT.write_text(OUTPUT / 'summary.md', '\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all', 'status', 'summary'), default='all')
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    items = pipeline.load_inputs(pipeline.VALIDATION, expected_count=comparison.LAYOUT_COUNT)
    history = {'Cmax-Rank GNN': cmax_rank.read_validation(items), 'HGA-Revised-K5': comparison.read_hga(items)}
    for method, rows in history.items():
        if len(rows) != len(items):
            raise SystemExit(f'{method}: {len(rows)}/{len(items)} matching historical rows. Copy the existing CSV.')
    initial = read_results(items, 'initialization')
    final = read_results(items, 'validation')
    print(f'Initial {len(initial)}/{len(items)}, VNS-6 {len(final)}/{len(items)}', flush=True)
    if args.stage != 'summary':
        checkpoint = pipeline._read_assignment_checkpoint(cmax_rank.MODEL, 2)
        if checkpoint['settings'].get('objective') != 'cmax_rank' or len(checkpoint['history']) != cmax_rank.EPOCHS:
            raise SystemExit('The complete 24-epoch Cmax-Rank checkpoint is required.')
    if args.stage == 'status':
        return 0
    if args.stage == 'all':
        initial = execute(items, initial, args.workers, 'initialization')
    proceed, reason = vns_decision(initial, history['Cmax-Rank GNN'])
    print(reason, flush=True)
    if args.stage == 'all' and proceed:
        final = execute([dict(item, initial=initial[item['name']]) for item in items], final,
                        args.workers, 'validation')
    write_summary(initial, final, history)
    return int(args.stage == 'all' and
               (len(initial) != len(items) or (proceed and len(final) != len(items))))


if __name__ == '__main__':
    raise SystemExit(main())

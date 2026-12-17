"""Run independent TEST with fresh Repair, Joint, HGA-Revised-K5 and WAG-VNS.

    python -B -u scripts/run_k5_vns_test.py --workers 24 --save
    python -B -u scripts/run_k5_vns_test.py --summary-only

One CSV per experiment, one row per (layout_id, variant). Each method has its
own worker pool. There is no reference-file input, shared initial solution,
budget-dependent restart or tuning on TEST. Repeat --save to resume.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import math
from statistics import mean
import sys
import time

sys.dont_write_bytecode = True
import run_k5_vns_budget as budget
from run_k5_vns_budget import EPS, STEPS, fb, g, pipeline
from mrta_baselines.wag_vns import AdaptedWAGConfig, run_adapted_wag_vns

ROLES = {'repair': 'main', 'joint': 'candidate', 'hga': 'control', 'wag': 'control'}
METHODS = {'repair': 'GNN-VNS-6-K5-Repair', 'joint': 'GNN-VNS-6-K5-Joint',
           'hga': 'HGA-Revised-K5', 'wag': 'WAG-VNS-S3a'}
HGA = pipeline.base.SETTINGS
WAG = AdaptedWAGConfig()
POINTS = {'repair': STEPS, 'joint': STEPS,
          'hga': (*STEPS, *range(60000, HGA.max_iterations + 1, 10000)),
          'wag': (1, 5, 10, *range(25, WAG.imax + 1, 25))}
UNITS = {'repair': 'valid_candidate', 'joint': 'valid_candidate',
         'hga': 'valid_offspring', 'wag': 'vns_iteration'}
CSV_PATH = budget.CSV_PATH.with_name('test_repair_joint_hga_wag.csv')
RENAME = {'vns_s': 'search_s', 'vns_calls': 'search_tcp_calls',
          **{name: 'search_' + name[4:] for name in g.K5_OUTCOMES}}
FIELDS = ('split', 'role', 'round_unit', 'gnn_checkpoint', 'termination_reason',
          'worker_setup_s', 'solver_wall_s', 'settings',
          *(RENAME.get(k, k) for k in budget.FIELDS))
JSON_FIELDS = (*g.JSON_FIELDS, 'operator_stats', 'settings')


def start_worker(arm):
    global _first, _setup_s
    started = time.perf_counter()
    pipeline.base.worker_init()
    if arm in ('repair', 'joint'):
        budget.start_worker()
    elif arm == 'hga':
        # Only the reporting times of this dedicated HGA process change.
        pipeline.hga.REVISED_ITERATION_CHECKPOINTS = POINTS['hga']
    _setup_s = time.perf_counter() - started
    _first = True


def gnn_row(item, arm):
    started = time.perf_counter()
    try:
        row = budget.fresh_worker((item, arm))
    except ValueError as error:
        if str(error) != 'infeasible GNN initialization ' + item['name']:
            raise
        # Keep failed starts visible in the denominator without changing the solver.
        row = dict(initial_status='INFEASIBLE', final_status='NOT_STARTED',
                   screened_candidates=0, vns_calls=0, vns_s=0.,
                   total_s=time.perf_counter() - started, convergence=[])
    row['termination_reason'] = 'ITERATION_LIMIT' if row['convergence'] else 'INITIALIZATION_FAILED'
    row['gnn_checkpoint'] = g.WEIGHTS.relative_to(pipeline.ROOT).as_posix()
    row['settings'] = dict(initializer='full', neighborhood=arm, k=5)
    for point in row['convergence']:
        point['search_s'] = point.pop('vns_s')
        point['search_tcp_calls'] = point.pop('vns_calls')
    return {RENAME.get(k, k): v for k, v in row.items()}


def wag_search(taskset, options):
    # Both hooks are provided by WAG. Read the actual cumulative call count
    # because one WAG iteration may evaluate many assignments.
    evaluator = None
    calls0 = 0
    history = {}

    def initialized(current):
        nonlocal evaluator, calls0
        evaluator = current
        calls0 = current.accounting.reference_calls

    def observe(step, value):
        if step in POINTS['wag']:
            history[step] = (value, evaluator.elapsed, evaluator.accounting.reference_calls - calls0)

    result = run_adapted_wag_vns(
        taskset.parents, pipeline.CONFIG, WAG, **options, checkpoints=(),
        candidate_evaluator=pipeline.base.priority_schedule, init_mode='original',
        initialization_observer=initialized, round_observer=observe)
    return result, history


def hga_search(taskset, options):
    result = pipeline.hga.run_adapted_hga(
        taskset.parents, pipeline.CONFIG, HGA, **options, checkpoints=(200.,),
        init_mode='revised', revised_schedule_batch_size=5)
    diag = result.tcp_diagnostics
    history = {n: (value, elapsed, diag['iteration_search_calls'][n])
               for n, (value, elapsed) in diag['iteration_checkpoints'].items()}
    if (result.method_id != pipeline.hga.REVISED_K5_METHOD_ID
            or result.accounting['vnd_native_candidate_evaluations']
            or any(calls * 5 != n for n, (_, _, calls) in history.items())):
        raise RuntimeError('HGA-K5 method or TCP counts differ')
    return result, history


def control_row(item, arm):
    options = dict(fixed_taskset=item['taskset'], seed=pipeline.SEED,
                   time_limit=math.inf, scope=pipeline.SCOPE, certify=False)
    with redirect_stdout(io.StringIO()):
        solver = hga_search if arm == 'hga' else wag_search
        result, history = solver(item['taskset'], options)
    init, end = result.initial_candidate, result.schedule
    init_s, total = result.initialization_time, result.actual_runtime
    init_value = init.metrics.cmax if init is not None else None
    final_value = end.cmax if end is not None and end.feasible else None
    calls = result.reference_calls - result.initial_reference_calls
    trace = [dict(rounds=0, cmax_s=init_value, search_s=0., total_s=init_s, search_tcp_calls=0)]
    if result.iterations:
        if (result.termination_reason != 'ITERATION_LIMIT' or result.iterations != POINTS[arm][-1]
                or tuple(history) != POINTS[arm] or history[result.iterations][2] != calls
                or (final_value is not None and abs(history[result.iterations][0] - final_value) > EPS)):
            raise RuntimeError(f'Unexpected {arm} completion on {item["name"]}')
        for n, (value, elapsed, count) in history.items():
            if n == result.iterations:
                elapsed = total
            trace.append(dict(rounds=n, cmax_s=value, total_s=elapsed,
                              search_s=elapsed - init_s, search_tcp_calls=count))
    settings = (dict(**asdict(HGA), init_mode='revised', revised_schedule_batch_size=5)
                if arm == 'hga' else dict(**asdict(WAG), init_mode='original'))
    row = dict(initial_status='FEASIBLE' if init is not None else 'INFEASIBLE',
               final_status='FEASIBLE' if final_value is not None else result.status.value,
               initial_cmax_s=init_value, final_cmax_s=final_value,
               initialization_s=init_s, search_s=result.search_time, total_s=total,
               init_calls=result.initial_reference_calls, search_tcp_calls=calls,
               convergence=trace, termination_reason=result.termination_reason, settings=settings)
    if arm == 'hga':
        row.update(candidates_per_tcp=5, tcp_evaluation_limit=HGA.max_iterations // 5,
                   screened_candidates=result.iterations, discarded_candidates=0)
    if final_value is not None:
        row.update(final_routes=[list(r.block_ids) for r in result.solution.routes],
                   final_directions=[list(bits) for bits in result.directions])
    diag = result.tcp_diagnostics.get('search', {})
    for name in pipeline.TCP_OUTCOMES:
        if name in diag:
            row['search_' + name] = diag[name]
    return row


def solve(job):
    global _first
    item, arm = job
    started = time.perf_counter()
    row = (gnn_row if arm in ('repair', 'joint') else control_row)(item, arm)
    row.update(solver_wall_s=time.perf_counter()-started, worker_setup_s=_setup_s if _first else 0.,
               first_in_worker=int(_first), split='TEST', role=ROLES[arm], variant=arm,
               layout_id=item['name'], geometry_seed=item['geometry_seed'], atomic_task_count=item['atoms'],
               seed=pipeline.SEED, evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id,
               search_method=METHODS[arm], rounds=POINTS[arm][-1], round_unit=UNITS[arm])
    _first = False
    return row


def read_results(items):
    by_id = {x['name']: x for x in items}
    done = {arm: {} for arm in ROLES}
    for row in pipeline.read_csv(CSV_PATH):
        arm, key = row['variant'], row['layout_id']
        item = by_id.get(key)
        if (item is None or row['split'] != 'TEST' or arm not in done or key in done[arm]
                or row['search_method'] != METHODS[arm] or row['role'] != ROLES[arm]
                or int(row['geometry_seed']) != item['geometry_seed']
                or int(row['atomic_task_count']) != item['atoms']
                or int(row['seed']) != pipeline.SEED or int(row['rounds']) != POINTS[arm][-1]
                or row['evaluation_policy'] != pipeline.SCOPE.reference_scheduler_policy_id):
            raise ValueError(f'Inconsistent TEST result for {arm} {key}')
        row['convergence'] = json.loads(row['convergence'])
        row['runtime_environment'] = json.loads(row['runtime_environment'])
        if row['final_status'] == 'FEASIBLE':
            trace = row['convergence']
            if (tuple(t['rounds'] for t in trace) != (0, *POINTS[arm])
                    or not math.isfinite(float(row['final_cmax_s']))
                    or abs(trace[-1]['cmax_s'] - float(row['final_cmax_s'])) > EPS
                    or int(row['search_tcp_calls']) != trace[-1]['search_tcp_calls']
                    or (arm != 'wag' and 5 * int(row['search_tcp_calls']) +
                        int(row['discarded_candidates']) != POINTS[arm][-1])):
                raise ValueError(f'Incomplete TEST trace for {arm} {key}')
        elif not row['termination_reason']:
            raise ValueError(f'Missing TEST outcome for {arm} {key}')
        done[arm][key] = row
    return done


def run_arm(items, arm, workers, done):
    pending = [(item, arm) for item in items if item['name'] not in done]
    print(f'TEST {ROLES[arm]} {arm} resumed={len(done)} pending={len(pending)}', flush=True)
    if not pending:
        return
    env = pipeline.base.resource_info(workers)
    count = min(len(pending), pipeline.base.worker_count(env))
    env.update(workers=count, arm=arm, round_unit=UNITS[arm],
               timing='Per-layout total includes first JIT. Worker startup and model load are separate.')
    if arm in ('repair', 'joint'):
        env.update(nearest_backend='numba' if g.HAVE_SCIPY_BLAS else 'numpy',
                   operator_columns=budget.base.STAT_NAMES,
                   phase_order=['shake', 'descent', 'recovery'], phase_columns=budget.base.STAT_NAMES[:6],
                   modified_columns=['generated', 'selected', 'feasible', 'deadlock', 'gain_s', 'records'],
                   diagnostics_order=['timed_M2', 'targeted_M1', 'targeted_M2'],
                   shake_columns=['started', 'improved', 'gain_s'])
    started = time.perf_counter()

    def collect(row):
        row['runtime_environment'] = env
        record = row.copy()
        for field in JSON_FIELDS:
            if field in row:
                record[field] = pipeline.experiment.json_text(row[field])
        pipeline.experiment.append_row(CSV_PATH.stem, record, directory=CSV_PATH.parent, fieldnames=FIELDS)
        done[row['layout_id']] = row
        if row['final_status'] != 'FEASIBLE':
            print('No feasible result', arm, row['layout_id'], row['termination_reason'], flush=True)
        n = len(done)
        if n == 1 or n % 10 == 0 or n == len(items):
            print(f'{arm} {n}/{len(items)} elapsed={time.perf_counter()-started:.1f}s', flush=True)

    pipeline._run_assignment_jobs(pending, set(), count, start_worker, solve, collect, initargs=(arm,))
    print(f'{arm} pool wall time {time.perf_counter()-started:.1f}s', flush=True)


def same_machine(a, b):
    fields = ('hostname', 'cpu_model', 'workers', 'threads_per_worker')
    return all(a.get(k) is not None and a[k] == b.get(k) for k in fields)


def values(rows):
    return {key: float(row['final_cmax_s']) for key, row in rows.items()}


def wdl(scores, other):
    d = [v - other[k] for k, v in scores.items() if k in other]
    if not d:
        return '-'
    wins = sum(x < -EPS for x in d)
    ties = sum(abs(x) <= EPS for x in d)
    return f'{wins}/{ties}/{len(d)-wins-ties}'


def wall_with_setup(row):
    # Each process charges its initialization (including GNN weight loading)
    # to its first job only. Solver wall time already includes any JIT.
    return float(row['solver_wall_s']) + float(row['worker_setup_s'])


def compare(arm, rows, reference, other):
    stats = g.paired(values(rows), values(other))
    if not stats['common']:
        return
    stats['win_pct'] = 100 * stats['wins'] / stats['common']
    timed = [k for k, r in rows.items() if k in other and
             same_machine(r['runtime_environment'], other[k]['runtime_environment'])]
    stats['matched_timing_n'] = len(timed)
    if timed:
        stats['speedup'] = (sum(float(other[k]['total_s']) for k in timed) /
                            sum(float(rows[k]['total_s']) for k in timed))
        stats['speedup_with_setup'] = (sum(wall_with_setup(other[k]) for k in timed) /
                                       sum(wall_with_setup(rows[k]) for k in timed))
    print(f'{arm} vs {reference}', json.dumps(stats, allow_nan=False))


def report(done):
    feasible = {arm: {k: r for k, r in rows.items() if r['final_status'] == 'FEASIBLE'}
                for arm, rows in done.items()}
    hga, wag = values(feasible['hga']), values(feasible['wag'])
    # Compare equal numbers of generated candidates only for K5. Each WAG
    # iteration can contain a different number of real scheduler evaluations.
    same = {step: {k: r['convergence'][i] for k, r in feasible['hga'].items()}
            for i, step in enumerate((0, *POINTS['hga'])) if step in STEPS}
    print('Cmax and time in seconds. W/T/L is paired on feasible layouts. Speedup uses matched workers.')
    for arm, rows in feasible.items():
        print(f'TEST {arm} ({ROLES[arm]}) completed={len(done[arm])} feasible={len(rows)} '
              f'units={UNITS[arm]}')
        if not rows:
            continue
        warm = [k for k, r in rows.items() if not int(r['first_in_worker'])]
        print('rounds  Cmax_s  total_s  search_s  search_TCP  vs_HGA_final  vs_WAG_final  vs_HGA_same_rounds  same_speedup')
        for i, step in enumerate((0, *POINTS[arm])):
            points = {k: r['convergence'][i] for k, r in rows.items()}
            scores = {k: t['cmax_s'] for k, t in points.items() if t['cmax_s'] is not None}
            match = same.get(step, {}) if arm in ('repair', 'joint') else {}
            timed = [k for k in points if k in match and
                     same_machine(rows[k]['runtime_environment'], feasible['hga'][k]['runtime_environment'])]
            ratio = '-'
            if timed:
                factor = sum(match[k]['total_s'] for k in timed) / sum(points[k]['total_s'] for k in timed)
                ratio = f'{factor:.2f}x(n={len(timed)})'
            objective = f'{mean(scores.values()):.3f}' if scores else '-'
            print(f"{step:6} {objective:>9} {mean(t['total_s'] for t in points.values()):8.3f} "
                  f"{mean(t['search_s'] for t in points.values()):8.3f} "
                  f"{mean(t['search_tcp_calls'] for t in points.values()):8.1f}",
                  wdl(scores, hga) if arm != 'hga' else '-', wdl(scores, wag) if arm != 'wag' else '-',
                  wdl(scores, {k: t['cmax_s'] for k, t in match.items() if t['cmax_s'] is not None}), ratio)
        if warm:
            print(f"warm n={len(warm)} total_s={mean(float(rows[k]['total_s']) for k in warm):.3f}")
        print(f"mean_wall_with_worker_setup_s={mean(map(wall_with_setup, rows.values())):.3f}")
        if arm in ('repair', 'joint'):
            for ref in ('hga', 'wag'):
                compare(arm, rows, ref, feasible[ref])
    compare('joint', feasible['joint'], 'repair', feasible['repair'])
    compare('hga', feasible['hga'], 'wag', feasible['wag'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=24)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--save', action='store_true', help='run all four arms, resuming this TEST CSV only')
    mode.add_argument('--summary-only', action='store_true', help='summarize this CSV without running a solver')
    args = parser.parse_args()
    items = pipeline.load_inputs(pipeline.TEST, 500)
    items = fb.sample(items, 0, len(items))
    print('TEST', pipeline.TEST, 'layouts', len(items), 'CSV', CSV_PATH, flush=True)
    done = read_results(items)
    if args.save:
        for arm in ROLES:
            run_arm(items, arm, args.workers, done[arm])
    report(done)


if __name__ == '__main__':
    main()

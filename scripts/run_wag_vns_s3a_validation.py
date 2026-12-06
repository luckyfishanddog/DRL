"""Run the original WAG+VNS on the shared S3a validation or TEST cohort."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from itertools import islice
import json
import math
import os
from statistics import mean

import run_hga_k2_0p5m_train as pipeline
from mrta_baselines.wag_vns import AdaptedWAGConfig, run_adapted_wag_vns


SAMPLE_COUNT = 50
SETTINGS = AdaptedWAGConfig()
OUTPUT = pipeline.ROOT / 'experiments/wag_vns_s3a_validation'
FIELDS = (
    'layout_id', 'atomic_task_count', 'initial_feasible', 'initial_cmax_s',
    'final_feasible', 'final_cmax_s', 'iterations', 'initialization_s',
    'search_s', 'total_s', 'failure_reason',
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


def solve_layout(item):
    print('WAG_START', item['name'], item['atoms'], flush=True)
    result = run_adapted_wag_vns(
        item['taskset'].parents, pipeline.CONFIG, SETTINGS, seed=pipeline.SEED,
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
    return dict(
        layout_id=item['name'], atomic_task_count=item['atoms'], initial_feasible=int(initial is not None),
        initial_cmax_s=None if initial is None else initial.metrics.cmax,
        final_feasible=int(final is not None and final.feasible), final_cmax_s=None if final is None else final.cmax,
        iterations=result.iterations, initialization_s=result.initialization_time,
        search_s=result.search_time if result.iterations else 0.0, total_s=result.actual_runtime,
        failure_reason=reason,
    )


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
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 4))
    args = parser.parse_args()
    if not 1 <= args.workers <= 56:
        parser.error('--workers must be in 1..56')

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

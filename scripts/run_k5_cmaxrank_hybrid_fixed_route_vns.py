"""Hybrid GNN initialization, with separate VNS-6, VNS-6-K5 and historical HGA controls."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
import math
from statistics import mean, median
import time

import run_k5_cmaxrank_fixed_ownership_route_vns as previous

import numpy as np

from mrta_baselines.hga import _repair_oriented_first
from mrta_baselines import hga
from mrta_baselines.common import CommonBaselineEvaluator
from mrta_baselines.wag_vns import _home
from mrta_search.cmaxrank_fixed_route import construct_fixed_routes, optimize_fixed_ownership
from mrta_search.gnn_vns_br import FixedWorkspace
from mrta_search.traditional_vns import evaluate_assignment_candidates, _state_score

pipeline, comparison, gnn = previous.pipeline, previous.comparison, previous.gnn
OUTPUT = pipeline.ROOT / 'experiments/gnn_init_vns_k5_hybrid_fixed_route_vns'
METHOD = 'Cmax-Rank GNN + Hybrid Fixed-Ownership TCP Routes'
STRATEGIES = ('A', 'B', 'C', 'D')
RECIPES = {f'M{i + 1}': tuple(STRATEGIES[(robot + i) % 4] for robot in range(4)) for i in range(4)}
INITIAL_FIELDS = (*previous.INITIAL_FIELDS, 'strategy_tcp_evaluations', 'mixed_tcp_evaluations',
                  'local_tcp_evaluations', 'strategy_s', 'mixed_s', 'local_s')
FINAL_FIELDS = previous.FINAL_FIELDS
HGA_RESULTS = 'hga_k5_2000_validation'
HGA_METHOD = METHOD + ' + HGA-K5 Search (2000 offspring)'
HGA_SETTINGS = replace(comparison.K5_SETTINGS, max_iterations=2000)
HGA_BATCH = 5
HGA_FIELDS = (*previous.COMMON, 'search_method', 'parameters', 'iterations', 'offspring_per_tcp',
    'seed_population_size', 'termination_reason', 'initial_status', 'initial_feasible', 'initial_cmax_s',
    'initialization_s', 'initial_tcp_evaluations', 'restore_s', 'restore_tcp_evaluations',
    'hga_setup_s', 'hga_setup_tcp_evaluations', 'final_status', 'final_feasible', 'final_cmax_s',
    'improvement_s', 'search_s', 'search_native_evaluations', 'total_s', 'total_tcp_evaluations',
    'vnd_unique_calls', 'vnd_cache_hits', 'vnd_candidate_operations', 'population_survival_events',
    'routes', 'directions', 'search_tcp', 'runtime_environment', 'error')
VNS_K5_RESULTS = 'vns6_k5_5000_validation'
VNS_K5_METHOD = METHOD + ' + VNS-6-K5 (5000 rounds)'
VNS_K5_ROUNDS, VNS_K5_BATCH = 5000, 5
VNS_K5_TCP_LIMIT = VNS_K5_ROUNDS // VNS_K5_BATCH
VNS_K5_CHECKPOINTS = ()
VNS_K5_PROXY = 'max_processing_plus_oriented_inter_job_travel'
VNS_K5_FIELDS = (*(f for f in FINAL_FIELDS if f != 'per_round_budget' and not f.startswith('cmax_')),
    'search_method', 'candidates_per_tcp', 'tcp_evaluation_limit', 'proxy',
    'screened_candidates', 'discarded_candidates', 'initial_tcp_evaluations')


def base_row(item):
    return {**previous.base_row(item), 'method': METHOD}


def validate_plan(workspace, owners, routes, bits):
    workspace.validate(routes, bits)
    previous.assert_ownership(workspace, owners, routes)


def route_record(workspace, state):
    """Read geometry and actual native WAIT/MOVE rows; never schedule again."""
    record = previous.state_record(state)
    distance, processing, approach = [], [], []
    for robot, (route, bits) in enumerate(zip(state.routes, state.bits)):
        point, empty, home_distance = None, 0., 0.
        for node, bit in zip(route, bits):
            entry = workspace.numeric.points[node, bit]
            if point is None:
                home_distance = float(np.linalg.norm(entry - _home(robot, workspace.config)))
            else:
                empty += float(np.linalg.norm(entry - point))
            point = workspace.numeric.points[node, 1 - bit]
        distance.append(empty)
        approach.append(home_distance)
        processing.append(float(workspace.numeric.processing[route].sum()))
    record.update(empty_distance=distance, home_distance=approach, processing_s=processing,
                  native_empty_distance=None, wait_s=None, move_s=None, completion_s=None)
    if state.feasible:
        # Native arrays: duration,x0,y0,x1,y1,start,end,node,kind; WAIT=4, MOVE=0.
        record['wait_s'] = [float((ops[ops[:, 8] == 4, 6] - ops[ops[:, 8] == 4, 5]).sum())
                            for ops in state.operations]
        record['move_s'] = [float((ops[ops[:, 8] == 0, 6] - ops[ops[:, 8] == 0, 5]).sum())
                            for ops in state.operations]
        record['native_empty_distance'] = [float(np.linalg.norm(ops[ops[:, 8] == 0, 3:5]
                                                - ops[ops[:, 8] == 0, 1:3], axis=1).sum())
                                          for ops in state.operations]
        record['completion_s'] = state.completion.tolist()
    return record


def evaluate(workspace, owners, routes, bits):
    validate_plan(workspace, owners, routes, bits)
    state = workspace.evaluate(routes, bits)
    if state.native_code is None:
        raise ValueError('route did not receive a native TCP outcome')
    return state


def best_label(states):
    return max(states, key=lambda label: _state_score(states[label]))


def prepare_hybrid_starts(workspace, item, model):
    """Run the original A/B/C/D and M1–M4 stages, with no local proposals."""
    started, before = time.perf_counter(), workspace.evaluations
    raw = evaluate_assignment_candidates(workspace, pipeline.SEED, model)
    generation_s, generation_calls = time.perf_counter() - started, workspace.evaluations - before
    families, details = [], []
    for index, (source, owners, state) in enumerate(raw):
        validate_plan(workspace, owners, state.routes, state.bits)
        families.append(dict(A=state))
        details.append(dict(index=index, source=source, owners=owners.tolist(),
                            singles={'A': route_record(workspace, state)}))
    if not raw:
        raise ValueError('no GNN ownership candidates')
    original_best = max((state for _, _, state in raw), key=_state_score)
    layout_seed = pipeline.SEED + int(item['geometry_seed'])
    stage_started, stage_calls = time.perf_counter(), workspace.evaluations
    for index, (_, owners, _) in enumerate(raw):
        seed = layout_seed + 1009 * index
        details[index]['construction_seed'] = seed
        for label in ('B', 'C', 'D'):
            routes, bits = construct_fixed_routes(workspace, owners, label, seed=seed)
            state = evaluate(workspace, owners, routes, bits)
            families[index][label] = state
            details[index]['singles'][label] = route_record(workspace, state)
        pick = best_label(families[index])
        details[index]['single_pick'] = pick
        details[index]['single_best_labels'] = [label for label, state in families[index].items()
                                                if _state_score(state) == _state_score(families[index][pick])]
    strategy_s, strategy_calls = time.perf_counter() - stage_started, workspace.evaluations - stage_calls
    selected = sorted(range(len(raw)), key=lambda i: _state_score(families[i][details[i]['single_pick']]),
                      reverse=True)[:4]
    best_index = selected[0]
    chosen_stage = details[best_index]['single_pick']
    best = families[best_index][chosen_stage]
    stage_started, stage_calls = time.perf_counter(), workspace.evaluations
    for rank, index in enumerate(selected):
        owners, states = raw[index][1], families[index]
        details[index].update(selection_rank=rank, mixtures={})
        for label, recipe in RECIPES.items():
            routes = [states[strategy].routes[robot].copy() for robot, strategy in enumerate(recipe)]
            bits = [states[strategy].bits[robot].copy() for robot, strategy in enumerate(recipe)]
            w = workspace.numeric
            routes, bits = _repair_oriented_first(routes, bits, w.points, w.travel, w.parameters, len(w.processing))
            state = evaluate(workspace, owners, routes, bits)
            states[label] = state
            details[index]['mixtures'][label] = route_record(workspace, state)
        pick = best_label(states)
        single = states[details[index]['single_pick']]
        details[index].update(start_pick=pick,
            mixed_strict_better=bool(_state_score(states[pick]) > _state_score(single)),
            mixed_gained_feasible=bool(states[pick].feasible and not single.feasible))
        if _state_score(states[pick]) > _state_score(best):
            best, best_index, chosen_stage = states[pick], index, pick
    mixed_s, mixed_calls = time.perf_counter() - stage_started, workspace.evaluations - stage_calls
    starts = [(index, raw[index][1], families[index][details[index]['start_pick']],
               layout_seed + 1009 * rank + 1000003) for rank, index in enumerate(selected)]
    metrics = dict(gnn_candidates=len(raw), optimized_candidates=len(selected),
        candidate_generation_s=generation_s, candidate_tcp_evaluations=generation_calls,
        strategy_tcp_evaluations=strategy_calls, mixed_tcp_evaluations=mixed_calls,
        strategy_s=strategy_s, mixed_s=mixed_s, before_status=original_best.status.value,
        before_feasible=int(original_best.feasible),
        before_cmax_s=original_best.value if original_best.feasible else None,
        chosen_candidate_index=best_index, chosen_stage=chosen_stage)
    return best, starts, details, metrics


def initialize(workspace, item):
    started, before = time.perf_counter(), workspace.evaluations
    best, starts, details, initial = prepare_hybrid_starts(workspace, item, gnn._ASSIGNMENT)
    best_index, chosen_stage = initial['chosen_candidate_index'], initial['chosen_stage']
    stage_started, stage_calls = time.perf_counter(), workspace.evaluations
    improved = gained = cmax_improved = 0
    for index, owners, start, seed in starts:
        calls = workspace.evaluations
        # Evaluated start consumes no budget unit. At most FOUR proposals are
        # evaluated here; all existing proposal/surrogate/neighborhood rules stay.
        result = optimize_fixed_ownership(workspace, owners, seed=seed, tcp_budget=4, initial_state=start)
        after = evaluate(workspace, owners, result['teacher']['routes'], result['teacher']['bits'])
        actual = workspace.evaluations - calls
        better = _state_score(after) > _state_score(start)
        improved += int(better)
        gained += int(after.feasible and not start.feasible)
        cmax_improved += int(after.feasible and start.feasible and after.value < start.value - 1e-8)
        details[index]['local'] = dict(seed=seed, nominal_calls=result['tcp_evaluations'],
            actual_calls=actual, improved=bool(better), after=route_record(workspace, after))
        if actual > 4 or result['tcp_evaluations'] > 4:
            raise RuntimeError('local route budget exceeded')
        if _state_score(after) > _state_score(best):
            best, best_index, chosen_stage = after, index, 'local'
    local_s, local_calls = time.perf_counter() - stage_started, workspace.evaluations - stage_calls
    total = workspace.evaluations - before
    generation_calls = initial['candidate_tcp_evaluations']
    strategy_calls, mixed_calls = initial['strategy_tcp_evaluations'], initial['mixed_tcp_evaluations']
    if (generation_calls > 16 or strategy_calls > 48 or mixed_calls > 16 or local_calls > 16 or total > 96):
        raise RuntimeError('hybrid stage TCP budget exceeded')
    validate_plan(workspace, np.asarray(details[best_index]['owners']), best.routes, best.bits)
    return best, dict(initial,
        route_optimization_s=initial['strategy_s'] + initial['mixed_s'] + local_s,
        initialization_s=time.perf_counter() - started,
        route_tcp_evaluations=strategy_calls + mixed_calls + local_calls, total_tcp_evaluations=total,
        local_tcp_evaluations=local_calls, local_s=local_s,
        status=best.status.value, initial_feasible=int(best.feasible),
        initial_cmax_s=best.value if best.feasible else None, improved_candidates=improved,
        gained_feasible_candidates=gained, cmax_improved_candidates=cmax_improved,
        chosen_candidate_index=best_index, chosen_stage=chosen_stage,
        candidate_details=pipeline.experiment.json_text(details),
        tcp_outcomes=pipeline.experiment.json_text(dict(Counter(s.status.value for s in workspace._evaluated.values()))),
        **previous.saved_genes(workspace, best))


def initial_job(item):
    row = base_row(item)
    try:
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=gnn._ASSIGNMENT.normalization)
        _, metrics = initialize(workspace, item)
        row.update(metrics, error='')
    except Exception as error:
        row['error'] = repr(error)
    return row


def final_job(job):
    # Reuse restoration and unchanged VNS-6; this helper writes no files.
    return {**previous.final_job(job), 'method': METHOD}


def vns_k5_job(job):
    """Restore the same saved initialization and screen only VNS-6 proposals."""
    row = previous.final_job(job, rounds=VNS_K5_ROUNDS, budget=None,
        tcp_batch_size=VNS_K5_BATCH, checkpoints=VNS_K5_CHECKPOINTS)
    row.pop('per_round_budget', None)
    return {**row, 'method': VNS_K5_METHOD, 'search_method': 'VNS-6-K5',
            'tcp_evaluation_limit': VNS_K5_TCP_LIMIT, 'proxy': VNS_K5_PROXY}


def hga_job(job):
    """Search from the identical saved GNN solution, without rebuilding a population."""
    item, saved = job
    row = {**base_row(item), 'method': HGA_METHOD,
           'search_method': hga.REVISED_K5_METHOD_ID, 'parameters': pipeline.experiment.json_text(asdict(HGA_SETTINGS))}
    try:
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG)
        started, before = time.perf_counter(), workspace.evaluations
        initial = workspace.restore(dict(routes=json.loads(saved['routes']), directions=json.loads(saved['directions'])))
        if (initial.status.value != saved['status'] or int(initial.feasible) != int(saved['initial_feasible'])
                or not initial.feasible or not math.isclose(initial.value, float(saved['initial_cmax_s']),
                                                            rel_tol=1e-10, abs_tol=1e-6)):
            raise ValueError('HGA common seed differs from saved hybrid initialization')
        packager = CommonBaselineEvaluator(item['taskset'].parents, pipeline.CONFIG, pipeline.SCOPE,
            time_limit=math.inf, checkpoints=(), certify=False, candidate_evaluator=hga.priority_schedule)
        seed = packager.evaluate(workspace.solution(initial), source='GNN_HYBRID_INITIAL',
                                 native_schedule=workspace.schedule_result(initial))
        if packager.accounting.reference_calls:
            raise RuntimeError('packing the saved native seed unexpectedly invoked TCP')
        restore_s, restore_calls = time.perf_counter() - started, workspace.evaluations - before
        started = time.perf_counter()
        solved = hga.run_adapted_hga(item['taskset'].parents, pipeline.CONFIG, HGA_SETTINGS,
            seed=pipeline.SEED, time_limit=math.inf, scope=pipeline.SCOPE, checkpoints=(),
            certify=False, fixed_taskset=item['taskset'], init_mode='revised',
            revised_schedule_batch_size=HGA_BATCH, common_seed=seed)
        search_wall_s = time.perf_counter() - started
        diagnostics = solved.tcp_diagnostics
        setup_calls = int(diagnostics['initialization']['native_evaluations'])
        search_calls = int(diagnostics['search']['native_evaluations'])
        if (solved.method_id != hga.REVISED_K5_METHOD_ID or solved.iterations != 2000
                or solved.termination_reason != 'ITERATION_LIMIT' or search_calls != 400
                or setup_calls != 0 or solved.initial_reference_calls != 0
                or solved.reference_calls != search_calls or solved.certifier_calls
                or diagnostics.get('supplied_seed_population') != 1
                or solved.accounting['vnd_native_candidate_evaluations'] != 0):
            raise RuntimeError('HGA-K5 did not complete exactly 2000 offspring / 400 search TCP calls')
        if (solved.initial_candidate.solution.routes != seed.solution.routes
                or solved.initial_candidate.directions != seed.directions
                or not math.isclose(solved.initial_candidate.metrics.cmax, initial.value, abs_tol=1e-6)):
            raise RuntimeError('HGA altered the supplied solution before search')
        if solved.solution.patterns != item['taskset'].patterns:
            raise ValueError('HGA changed the fixed task partition')
        routes = [np.array([workspace.index[n] for n in lane.block_ids], np.int64) for lane in solved.solution.routes]
        bits = [np.array(lane, np.int64) for lane in solved.directions]
        workspace.validate(routes, bits)  # structural validation only, no final TCP rerun
        schedule = solved.schedule
        setup_s = max(0., search_wall_s - solved.search_time)
        row.update(iterations=solved.iterations, offspring_per_tcp=HGA_BATCH, seed_population_size=1,
            termination_reason=solved.termination_reason, initial_status=initial.status.value,
            initial_feasible=int(initial.feasible), initial_cmax_s=initial.value,
            initialization_s=float(saved['initialization_s']), initial_tcp_evaluations=int(saved['total_tcp_evaluations']),
            restore_s=restore_s, restore_tcp_evaluations=restore_calls,
            hga_setup_s=setup_s, hga_setup_tcp_evaluations=setup_calls,
            final_status=schedule.status.value, final_feasible=int(schedule.feasible), final_cmax_s=schedule.cmax,
            improvement_s=initial.value - schedule.cmax, search_s=solved.search_time,
            search_native_evaluations=search_calls,
            total_s=float(saved['initialization_s']) + restore_s + setup_s + solved.search_time,
            total_tcp_evaluations=int(saved['total_tcp_evaluations']) + restore_calls + setup_calls + search_calls,
            vnd_unique_calls=solved.accounting['vnd_unique_calls'], vnd_cache_hits=solved.accounting['vnd_cache_hits'],
            vnd_candidate_operations=solved.accounting['vnd_candidate_operations'],
            population_survival_events=solved.accounting['population_survival_events'],
            routes=pipeline.experiment.json_text([list(lane.block_ids) for lane in solved.solution.routes]),
            directions=pipeline.experiment.json_text(solved.directions),
            search_tcp=pipeline.experiment.json_text(diagnostics['search']), error='')
    except Exception as error:
        row['error'] = repr(error)
    return row


def read_completed(name, items):
    by_id, done = {i['name']: i for i in items}, {}
    for r in pipeline.experiment.read_rows(name, directory=OUTPUT):
        item = by_id.get(r['layout_id'])
        if item is None or not comparison.matching_layout(r, item):
            raise ValueError(f"saved layout differs: {r['layout_id']}")
        expected_method = {HGA_RESULTS: HGA_METHOD, VNS_K5_RESULTS: VNS_K5_METHOD}.get(name, METHOD)
        if (r['method'] != expected_method or r['gat_layers'] != '3' or r['seed'] != str(pipeline.SEED)
                or r['evaluation_policy'] != pipeline.SCOPE.reference_scheduler_policy_id):
            raise ValueError('saved hybrid experiment configuration differs')
        if r.get('error'):
            continue
        if name == 'final_validation' and (r['iterations'] != '1000' or r['per_round_budget'] != '24'):
            raise ValueError('saved VNS budget differs')
        if name == HGA_RESULTS and (r['iterations'] != '2000' or r['offspring_per_tcp'] != '5'
                or r['search_native_evaluations'] != '400' or r['seed_population_size'] != '1'
                or r['hga_setup_tcp_evaluations'] != '0' or r['termination_reason'] != 'ITERATION_LIMIT'
                or json.loads(r['parameters']) != asdict(HGA_SETTINGS)):
            raise ValueError('saved HGA-K5 budget or configuration differs')
        if name == VNS_K5_RESULTS:
            calls, screened, discarded = (int(r[k]) for k in
                ('vns_evaluations', 'screened_candidates', 'discarded_candidates'))
            outcomes = json.loads(r['search_tcp'])
            if (r['iterations'] != str(VNS_K5_ROUNDS) or r['tcp_evaluation_limit'] != str(VNS_K5_TCP_LIMIT)
                    or r['candidates_per_tcp'] != str(VNS_K5_BATCH) or r['search_method'] != 'VNS-6-K5'
                    or r['proxy'] != VNS_K5_PROXY or not 0 <= calls <= VNS_K5_TCP_LIMIT
                    or screened != VNS_K5_ROUNDS or discarded != screened - VNS_K5_BATCH*calls
                    or sum(int(v) for v in outcomes.values()) != calls
                    or int(r['total_tcp_evaluations']) != int(r['initial_tcp_evaluations'])
                        + int(r['restore_tcp_evaluations']) + calls):
                raise ValueError('saved VNS-6-K5 budget or accounting differs')
        if item['name'] in done:
            raise ValueError('duplicate successful layout')
        done[item['name']] = r
    return done


def references(items):
    original, hga, _ = previous.references(items)
    old = previous.normalized(previous.read_completed('final_validation', items), final=True)
    if len(old) != 500:
        raise ValueError('the completed 500-layout fixed-owner experiment is required')
    return {'原三层Cmax-Rank': original, '旧固定归属方法': old, 'HGA-Revised-K5': hga}


def gate(items):
    new = previous.normalized(read_completed('initial_validation', items))
    old = references(items)['旧固定归属方法']
    if len(new) != 500:
        return False, dict(completed=len(new), reason='initialization incomplete')
    p = comparison.paired_stats(new, old, sorted(new), 'initial')
    nf, of = sum(r['initial_feasible'] for r in new.values()), sum(r['initial_feasible'] for r in old.values())
    checks = dict(feasible_not_lower=nf >= of, net_wins_at_least_25=p['wins']-p['losses'] >= 25,
                  negative_paired_cmax=p['mean_gap'] is not None and p['mean_gap'] < 0)
    return all(checks.values()), dict(completed=500, new_feasible=nf, old_feasible=of, **p, **checks)


def execute(stage, workers):
    items = pipeline.validation_inputs()
    references(items)
    if stage in ('vns', 'vns-k5'):
        passed, metrics = gate(items)
        if not passed:
            print('HYBRID_VNS_STOPPED', json.dumps(metrics), flush=True)
            summarize(items)
            return False
    name = {'initial': 'initial_validation', 'vns': 'final_validation',
            'hga-k5': HGA_RESULTS, 'vns-k5': VNS_K5_RESULTS}[stage]
    done = read_completed(name, items)
    pending = [i for i in items if i['name'] not in done]
    initial = read_completed('initial_validation', items) if stage != 'initial' else None
    if stage in ('hga-k5', 'vns-k5') and len(initial) != 500:
        raise RuntimeError('search controls require all 500 saved hybrid initializations')
    jobs = [(i, initial[i['name']]) for i in pending] if stage != 'initial' else pending
    info = pipeline.base.resource_info(workers)
    info['workers'] = min(pipeline.base.worker_count(info), len(jobs))
    environment = pipeline.experiment.json_text(info)
    def save(row):
        row['runtime_environment'] = environment
        pipeline.experiment.append_row(name, row, directory=OUTPUT,
            fieldnames={'initial': INITIAL_FIELDS, 'vns': FINAL_FIELDS,
                        'hga-k5': HGA_FIELDS, 'vns-k5': VNS_K5_FIELDS}[stage])
        if not row.get('error'):
            done[row['layout_id']] = row
        print('HYBRID_PROGRESS', stage, len(done), '/500', row['layout_id'], row.get('error', ''), flush=True)
    pipeline._run_assignment_jobs(jobs, set(), workers,
        previous.worker_init if stage == 'initial' else previous.vns_worker_init,
        {'initial': initial_job, 'vns': final_job, 'hga-k5': hga_job, 'vns-k5': vns_k5_job}[stage], save)
    summarize(items)
    if len(done) != 500:
        raise RuntimeError(f'{stage} incomplete; rerun only unfinished/error layouts')
    if stage == 'hga-k5':
        print('HYBRID_HGA_K5_COMPLETE', len(done), 'layouts; 2000 offspring / 400 search TCP each', flush=True)
        return True
    if stage == 'vns-k5':
        print('HYBRID_VNS_K5_COMPLETE', len(done),
              'layouts; 5000 valid proposals / <=1000 search TCP calls / K=5 screening', flush=True)
        return True
    passed, metrics = gate(items)
    print('HYBRID_GATE', passed, json.dumps(metrics), flush=True)
    return passed


def average(values):
    return comparison.fmt(mean(values)) if values else '—'


def paired(lines, new, refs, phase):
    lines += ['', '| 对照 | 共同可行 | 新/对照独有可行 | 胜/平/负 | 平均配对差（新减对照） | 胜率 |',
              '|---|---:|---:|---:|---:|---:|']
    for label, reference in refs.items():
        p = comparison.paired_stats(new, reference, sorted(new), phase)
        lines.append(f"| {label} | {p['both']} | {p['gnn_only']}/{p['hga_only']} | "
            f"{p['wins']}/{p['ties']}/{p['losses']} | {comparison.fmt(p['mean_gap'])} | "
            f"{p['wins']/p['both'] if p['both'] else 0:.2%} |")


def start_record(detail):
    label = detail['start_pick']
    return detail['singles'].get(label) or detail['mixtures'][label]


def critical(record):
    robot = int(np.argmax(record['completion_s']))
    return [record['processing_s'][robot], record['move_s'][robot], record['wait_s'][robot]]


def hga_summary(lines, raw_hga, raw_initial, vns, refs):
    lines += ['', '## 同一混合初始化 + HGA-K5（2000有效子代）对照', '',
        f'完成{len(raw_hga)}/500组。原VNS结果单独保留，不重跑初始化或历史对照。',
        '直接装载已保存的GNN完整解及原生结果作为1个种群种子，不另造随机初始种群、不做初始VND。'
        '随后按既有HGA交叉、修复、单次M1-M6路线扫描、二元锦标赛和多样性生存选择扩充种群；mu=20、lambda=10、alpha=20。',
        '每5个成功完成局部改进的子代，按既有代理值选1个做原生TCP评价；2000有效子代对应400次搜索评价。'
        '这与VNS的1000轮/每轮最多24次不是等评价预算。',
        '初始化阶段仍固定归属；HGA搜索阶段和原VNS一样允许合法跨机器人移动，固定任务边界、合并规则和资格约束不变。']
    if len(raw_hga) != 500:
        lines += ['尚未完成500组，不对本搜索对照下最终质量作结论。']
        return
    new = {}
    for name, saved in raw_hga.items():
        if (name not in raw_initial or not math.isclose(float(saved['initial_cmax_s']),
                float(raw_initial[name]['initial_cmax_s']), abs_tol=1e-6)):
            raise ValueError('HGA result and saved hybrid initial Cmax differ')
        row = dict(saved)
        for phase in ('initial','final'):
            row[f'{phase}_feasible'] = int(saved[f'{phase}_feasible'])
            row[f'{phase}_cmax_s'] = (comparison.number(saved[f'{phase}_cmax_s'], positive=True)
                                     if row[f'{phase}_feasible'] else None)
        for field in ('initialization_s','search_s','total_s'):
            row[field] = comparison.number(saved[field])
        new[name] = row
    comparisons = dict(refs)
    if len(vns) == 500:
        comparisons = {'同一混合初始化 + VNS-6': vns, **comparisons}
    else:
        lines += [f'同一混合初始化的VNS-6当前只有{len(vns)}/500组，完整搜索器配对等待VNS结果齐全；不重跑已完成组。']
    lines += ['', '| 方法 | 最终可行数 | Cmax均值/中位数 | 搜索均时 | 总均时 |', '|---|---:|---:|---:|---:|']
    for label, rows in {'混合GNN初始化 + HGA-K5-2000':new, **comparisons}.items():
        values = [r['final_cmax_s'] for r in rows.values() if r['final_feasible']]
        lines.append(f'| {label} | {len(values)}/{len(rows)} | {average(values)}/'
            f'{comparison.fmt(median(values) if values else None)} | '
            f"{average([r['search_s'] for r in rows.values()])} | {average([r['total_s'] for r in rows.values()])} |")
    paired(lines, new, comparisons, 'final')
    lines += ['HGA对照初始化/恢复/种群装载/搜索/总均时：' + '/'.join(
        average([float(r[k]) for r in raw_hga.values()]) for k in
        ('initialization_s','restore_s','hga_setup_s','search_s','total_s')) + '。',
        '每组初始化到HGA终局平均Cmax改善：'+average([r['initial_cmax_s']-r['final_cmax_s']
            for r in new.values() if r['initial_feasible'] and r['final_feasible']])+'。',
        '初始化/恢复/种群装载/搜索/总实际TCP调用：' + '/'.join(str(sum(int(r[k]) for r in raw_hga.values()))
            for k in ('initial_tcp_evaluations','restore_tcp_evaluations','hga_setup_tcp_evaluations',
                      'search_native_evaluations','total_tcp_evaluations')) + '。']
    if len(vns) == 500:
        p = comparison.paired_stats(new, vns, sorted(new), 'final')
        lines += [f"相对同初始化VNS，胜减负{p['wins']-p['losses']}，平均差{comparison.fmt(p['mean_gap'])}。",
            '本次HGA-K5配置取得更好的配对最终质量，同时应报告双方不同的实际预算与耗时。'
            if p['wins']>p['losses'] and p['mean_gap'] is not None and p['mean_gap']<0 else
            '本次HGA-K5配置未整体超过同初始化VNS；2000有效子代不能解释为比1000轮VNS拥有更多TCP搜索预算。']


def vns_k5_summary(lines, raw_k5, raw_initial, vns, refs):
    lines += ['', '## 同一混合初始化 + VNS-6-K5（5000轮）对照', '',
        f'完成{len(raw_k5)}/500组。5000轮按5000个有效候选计数；保留原VNS-6六种算子、扰动、邻域切换、改进后重置和原生TCP接受规则；不使用HGA种群搜索。',
        '直接恢复已有混合GNN完整初始化，不重新生成分配或路线。每个原评价位置，从同一状态、同一邻域生成最多5个有效且本轮不重复的候选，'
        '按最大机器人加工时间加任务间空走时间择一，平局取先生成者，只对选中者调用原生TCP。代理值不包含等待，也不作为真实Cmax。',
        '每次邻域访问只评价一批；TCP改善则重置到第一个邻域，否则进入下一个，六个邻域均无改善后回到扰动。'
        '原有8次尝试耗尽后不足5个的批次直接丢弃，不调用TCP，候选仍计入5000的总预算并记录。未选中候选不用于接受或最优更新。',
        '取消每轮24次TCP预算。完整5候选批次每批1次TCP，5000个有效候选最多1000次搜索TCP；'
        '不足批次会使实际调用少于1000。初始化96次及恢复1次另计，完整流程每组最多1097次TCP。']
    if len(raw_k5) != 500:
        lines += ['500组尚未完成，不据局部结果判断本对照优劣；重复vns-k5命令只续跑未完成或出错的排样。']
        return
    new = previous.normalized(raw_k5, final=True)
    for name, row in new.items():
        if (name not in raw_initial or not math.isclose(row['initial_cmax_s'],
                float(raw_initial[name]['initial_cmax_s']), rel_tol=1e-10, abs_tol=1e-6)):
            raise ValueError('VNS-6-K5 did not use the saved hybrid initialization')
    comparisons = dict(refs)
    if len(vns) == 500:
        comparisons = {'同一混合初始化 + VNS-6（1000轮）': vns, **comparisons}
    lines += ['', '| 方法 | 最终可行数 | Cmax均值/中位数 | 搜索均时 | 总均时 |', '|---|---:|---:|---:|---:|']
    for label, rows in {'混合GNN初始化 + VNS-6-K5（5000轮）': new, **comparisons}.items():
        values = [r['final_cmax_s'] for r in rows.values() if r['final_feasible']]
        lines.append(f'| {label} | {len(values)}/{len(rows)} | {average(values)}/'
            f'{comparison.fmt(median(values) if values else None)} | '
            f"{average([r['search_s'] for r in rows.values()])} | {average([r['total_s'] for r in rows.values()])} |")
    paired(lines, new, comparisons, 'final')
    lines += ['初始化到终局平均Cmax改善：' + average([r['initial_cmax_s']-r['final_cmax_s']
        for r in new.values() if r['initial_feasible'] and r['final_feasible']]) + '。',
        '初始化/恢复/搜索/总均时：' + '/'.join(average([float(r[k]) for r in raw_k5.values()])
            for k in ('initialization_s','restore_s','vns_s','total_s')) + '。',
        '初始化/恢复/搜索/总实际TCP调用：' + '/'.join(str(sum(int(r[k]) for r in raw_k5.values()))
            for k in ('initial_tcp_evaluations','restore_tcp_evaluations','vns_evaluations','total_tcp_evaluations')) + '。',
        '筛选候选总数/不足批次丢弃候选数：' + '/'.join(str(sum(int(r[k]) for r in raw_k5.values()))
            for k in ('screened_candidates','discarded_candidates')) + '。',
        '搜索原生TCP状态总数：' + json.dumps(dict(Counter({key: sum(int(json.loads(r['search_tcp'])[key])
            for r in raw_k5.values()) for key in pipeline.TCP_OUTCOMES})), ensure_ascii=False) + '。']
    if len(vns) == 500:
        p = comparison.paired_stats(new, vns, sorted(new), 'final')
        lines += ['相对同初始化原VNS，' + ('本次在平均Cmax和配对净胜两项均改善。'
            if p['wins'] > p['losses'] and p['mean_gap'] is not None and p['mean_gap'] < 0
            else '本次没有同时取得平均Cmax和配对净胜改善。') +
            '两者迭代轮数及候选筛选方式不同，必须结合实际TCP调用和同机耗时解释，不能宣称等预算优势。']


def summarize(items=None):
    items = pipeline.validation_inputs() if items is None else items
    refs = references(items)
    raw = read_completed('initial_validation', items)
    initial = previous.normalized(raw)
    raw_final = read_completed('final_validation', items)
    raw_hga = read_completed(HGA_RESULTS, items)
    raw_vns_k5 = read_completed(VNS_K5_RESULTS, items)
    final = previous.normalized(raw_final, final=True)
    passed, metrics = gate(items)
    lines = ['# 多策略混合固定归属原生TCP路线优化', '',
        f'初始化完成{len(initial)}/500，VNS-6完成{len(final)}/500。时间单位：秒。',
        'A=原长焊缝优先，B=WAG最近邻（保留方向），C=WAG最远插入+原方向DP，D=固定归属随机最小增量插入。',
        '四种策略都经过同一原始首焊缝修复。M1..M4按ABCD/BCDA/CDAB/DABC分配给R0..R3，不穷举组合。',
        '16个分配候选不变；按四种单策略的原生TCP最优状态选前4个归属；在8路线方案中选起点，局部搜索最多4次/归属。',
        '旧方法与新方法均为每组名义96次上限；实际调用受缓存与停止条件影响，必须另外比较实际预算。', '',
        '## 初始化质量', '', '| 方法 | 可行数 | Cmax均值 | 中位数 | 初始化均时 |', '|---|---:|---:|---:|---:|']
    for label, rows in {**refs, '本次混合方法': initial}.items():
        v = [r['initial_cmax_s'] for r in rows.values() if r['initial_feasible']]
        lines.append(f"| {label} | {len(v)}/{len(rows)} | {average(v)} | "
            f"{comparison.fmt(median(v) if v else None)} | {average([r['initialization_s'] for r in rows.values()])} |")
    paired(lines, initial, refs, 'initial')
    if raw:
        groups = [(r, json.loads(r['candidate_details'])) for r in raw.values()]
        details = [d for _, group in groups for d in group]
        selected = [d for d in details if 'local' in d]
        phases = {label: [] for label in ('原始A的16候选','四单策略64候选','加入循环混合','再加入局部搜索')}
        mix_layouts = local_layouts = 0
        for _, group in groups:
            choose = lambda records: max(records, key=lambda record: record['score'])
            a = choose([d['singles']['A'] for d in group])
            single = choose([r for d in group for r in d['singles'].values()])
            mix = choose([single] + [r for d in group for r in d.get('mixtures',{}).values()])
            local = choose([mix] + [d['local']['after'] for d in group if 'local' in d])
            for label, record in zip(phases, (a, single, mix, local)):
                phases[label].append(record)
            mix_layouts += mix['score'] > single['score']
            local_layouts += local['score'] > mix['score']
        lines += ['', '## 各阶段布局最优结果', '',
            '| 候选池阶段 | 布局可行数 | Cmax均值 | 中位数 |', '|---|---:|---:|---:|']
        for label, records in phases.items():
            values = [r['cmax_s'] for r in records if r['feasible']]
            lines.append(f'| {label} | {len(values)}/{len(records)} | {average(values)} | '
                         f'{comparison.fmt(median(values) if values else None)} |')
        lines += [f'循环混合使{mix_layouts}个布局的最优状态进一步改善；局部搜索再改善{local_layouts}个布局。']
        lines += ['', '## 单策略贡献', '',
            '候选数含同路线不同策略标签；不会把这些标签当成独立TCP调用。规划几何距离为任务间空走，不含home接近段。',
            '“最优含并列/独占”在相同归属的A/B/C/D之间比较；实际选用按A/B/C/D顺序稳定处理平局。', '',
            '| 策略 | 可行/候选数 | 实际选用/最优含并列/独占 | 平均总空走距离 | 与A共同可行Cmax差 | 与A共同可行总WAIT差 |',
            '|---|---:|---:|---:|---:|---:|']
        for label in STRATEGIES:
            states = [d['singles'][label] for d in details]
            both = [(d['singles'][label], d['singles']['A']) for d in details
                    if d['singles'][label]['feasible'] and d['singles']['A']['feasible']]
            lines.append(f"| {label} | {sum(s['feasible'] for s in states)}/{len(states)} | "
                f"{sum(d['single_pick']==label for d in details)}/"
                f"{sum(label in d['single_best_labels'] for d in details)}/"
                f"{sum(d['single_best_labels']==[label] for d in details)} | "
                f"{average([sum(s['empty_distance']) for s in states])} | "
                f"{average([a['cmax_s']-b['cmax_s'] for a,b in both])} | "
                f"{average([sum(a['wait_s'])-sum(b['wait_s']) for a,b in both])} |")
        lines += ['', '各机器人纯几何最短空走策略次数（含并列，不代表独立TCP优劣）：', '',
                  '| 机器人 | A | B | C | D |', '|---|---:|---:|---:|---:|']
        for robot in range(4):
            counts = Counter()
            for d in details:
                minimum = min(r['empty_distance'][robot] for r in d['singles'].values())
                counts.update(label for label,r in d['singles'].items() if r['empty_distance'][robot] <= minimum+1e-8)
            lines.append(f"| R{robot} | " + ' | '.join(str(counts[s]) for s in STRATEGIES) + ' |')
        starts = Counter(d['start_pick'] for d in selected)
        strict = [d for d in selected if d['mixed_strict_better']]
        both = [(start_record(d), d['singles'][d['single_pick']]) for d in strict
                if start_record(d)['feasible'] and d['singles'][d['single_pick']]['feasible']]
        lines += ['', '## 循环混合与局部搜索贡献', '',
            '8方案的起点选中次数：'+json.dumps(dict(starts), ensure_ascii=False)+'。',
            f"{len(selected)}个入选归属中，混合严格优于其最佳单策略{len(strict)}个，"
            f"其中不可行转可行{sum(d['mixed_gained_feasible'] for d in strict)}个。",
            f"混合严格胜出且双方可行{len(both)}对：平均Cmax差{average([a['cmax_s']-b['cmax_s'] for a,b in both])}，"
            f"规划总空走距离差{average([sum(a['empty_distance'])-sum(b['empty_distance']) for a,b in both])}，"
            f"原生实际MOVE距离差{average([sum(a['native_empty_distance'])-sum(b['native_empty_distance']) for a,b in both])}，"
            f"原生总WAIT差{average([sum(a['wait_s'])-sum(b['wait_s']) for a,b in both])}。",
            f"其中原生实际MOVE距离未降低且关键机器人WAIT下降的路线对数："
            f"{sum(sum(a['native_empty_distance'])>=sum(b['native_empty_distance'])-1e-8 and critical(a)[2]<critical(b)[2]-1e-8 for a,b in both)}。"]
        if both:
            delta = [np.array(critical(a))-critical(b) for a,b in both]
            lines += ['各方案自身关键机器人上的平均变化（允许关键机器人身份变化）：加工/移动/WAIT = '
                      + '/'.join(average([float(d[i]) for d in delta]) for i in range(3))
                      + '；三项之和对应Cmax差，不把总WAIT简单等同于Cmax。']
        winners = [(group[int(r['chosen_candidate_index'])], r['chosen_stage']) for r, group in groups]
        lines += ['不同机器人在当前最佳布局解中的策略来源次数（local回溯至其局部搜索起点）：', '',
                  '| 机器人 | A | B | C | D |', '|---|---:|---:|---:|---:|']
        for robot in range(4):
            labels = [d['start_pick'] if label == 'local' else label for d, label in winners]
            count = Counter(RECIPES[label][robot] if label in RECIPES else label for label in labels)
            lines.append(f'| R{robot} | ' + ' | '.join(str(count[s]) for s in STRATEGIES) + ' |')
        lines += ['上述来源受其他机器人组合和统一修复影响，不能独立归因为该机器人策略的TCP因果贡献；局部搜索还会改变起点路线。',
            f"局部搜索改善起点状态{sum(d['local']['improved'] for d in selected)}/{len(selected)}个。",
            '最终布局选中阶段：'+json.dumps(dict(Counter(r['chosen_stage'] for r in raw.values())), ensure_ascii=False)+'。', '',
            '## 实际TCP预算与耗时', '',
            '| 阶段 | 每组名义上限 | 实际调用总数 | 平均每组 |', '|---|---:|---:|---:|']
        for label,key,cap in [('原始A','candidate_tcp_evaluations',16),('其余BCD','strategy_tcp_evaluations',48),
                              ('循环混合','mixed_tcp_evaluations',16),('局部搜索','local_tcp_evaluations',16),
                              ('总计','total_tcp_evaluations',96)]:
            total = sum(int(r[key]) for r in raw.values())
            lines.append(f'| {label} | {cap} | {total} | {total/len(raw):.4f} |')
        old_raw = previous.read_completed('initial_validation', items)
        old_calls = sum(int(r['total_tcp_evaluations']) for r in old_raw.values())
        lines += [f"旧固定归属方法实际初始化调用合计{old_calls}，平均{old_calls/len(old_raw):.4f}次/组。",
            f"本次已完成排样实际调用{sum(int(r['total_tcp_evaluations']) for r in raw.values())}次；"
            '同名义96次上限不代表相同实际调用量，不能将实际调用增加带来的影响归零。',
            'A/补充构造/混合/局部搜索平均耗时：' + '/'.join(average([float(r[k]) for r in raw.values()]) for k in
                ('candidate_generation_s','strategy_s','mixed_s','local_s'))+'。',
            'WAIT直接取完整可行调度中的原生WAIT行；不可行调度的WAIT为缺失，不能当成完整路线等待时间。']
        lines += ['原生S3a从首焊缝入口部署，并可调整实际执行次序；因此另存构造home距离、规划任务间距离、实际MOVE距离，三者不能混用。']
    lines += ['', '## 初始化门槛', '', '```json', json.dumps(dict(passed=passed, **metrics), ensure_ascii=False), '```']
    if len(final) == 500:
        lines += ['', '## 完整VNS-6结果', '',
            '| 方法 | 最终可行 | Cmax均值/中位数 | 初始/恢复/搜索/总均时 |', '|---|---:|---:|---:|']
        for label, rows in {**refs, '本次混合方法': final}.items():
            values = [r['final_cmax_s'] for r in rows.values() if r['final_feasible']]
            restoration = average([float(r['restore_s']) for r in rows.values()]) if label == '本次混合方法' else '—'
            lines.append(f"| {label} | {len(values)}/{len(rows)} | {average(values)}/"
                f"{comparison.fmt(median(values) if values else None)} | "
                f"{average([r['initialization_s'] for r in rows.values()])}/{restoration}/"
                f"{average([r['search_s'] for r in rows.values()])}/{average([r['total_s'] for r in rows.values()])} |")
        paired(lines, final, refs, 'final')
        lines += ['VNS平均Cmax改善：'+average([r['initial_cmax_s']-r['final_cmax_s'] for r in final.values()
                      if r['initial_feasible'] and r['final_feasible']])+'。',
            f"搜索/恢复/完整流程实际TCP调用：{sum(int(r['vns_evaluations']) for r in raw_final.values())}/"
            f"{sum(int(r['restore_tcp_evaluations']) for r in raw_final.values())}/"
            f"{sum(int(r['total_tcp_evaluations']) for r in raw_final.values())}。"]
    lines += ['', '## 研究结论', '']
    if len(initial) != 500:
        lines += ['500组初始化未完成，不据局部样本作成败结论；继续initial命令可恢复未完成排样。']
    elif not passed:
        lines += ['初始化未同时满足相对旧固定归属方法的三项门槛，停止VNS-6。当前预算重分配方案不替换旧方法。']
    elif len(final) != 500:
        lines += ['初始化优于旧固定归属方法，允许进入相同1000轮/每轮24次的VNS-6；完整最终结论等待500组终局。']
    else:
        p = comparison.paired_stats(final, refs['旧固定归属方法'], sorted(final), 'final')
        lines += [f"相对旧固定归属方法最终胜/平/负{p['wins']}/{p['ties']}/{p['losses']}，均差{comparison.fmt(p['mean_gap'])}。",
            '最终净胜为正且均差降低，支持保留本次混合方法。' if p['wins'] > p['losses'] and p['mean_gap'] is not None and p['mean_gap'] < 0 else
            '初始化优势未转化为整体终局收益，保留旧固定归属方法作为当前主线。']
    if raw:
        unique = {label: sum(d['single_best_labels']==[label] for d in details) for label in STRATEGIES}
        lines += ['单策略独占最优次数：'+json.dumps(unique, ensure_ascii=False)+'。A作为原构造必须保留。',
            '有独占最优记录的策略具有实际互补证据；没有独占最优不能单凭此统计淘汰，因为仍可能参与有效混合。',
            '当前只改变构造池与预算分配，未穷尽固定归属路线质量，不能把相对HGA的全部剩余差距归因于机器人分配。']
        feasible_counts = {label: sum(d['singles'][label]['feasible'] for d in details) for label in STRATEGIES}
        geometry = {label: mean(sum(d['singles'][label]['empty_distance']) for d in details) for label in STRATEGIES}
        lines += [f"独占最优最多的策略为{max(unique, key=unique.get)}，可行候选最多为"
                  f"{max(feasible_counts, key=feasible_counts.get)}，平均规划空走最少为{min(geometry, key=geometry.get)}。"]
        if all(unique[label] > 0 for label in STRATEGIES):
            lines += ['当前四项均有独占最优记录，保留完整A/B/C/D候选池；本次不淘汰任何一项。'
                      '低平均表现的策略不能直接等同于无互补价值，策略来源统计也不能替代独立因果归因。']
    hga_summary(lines, raw_hga, raw, final, refs)
    vns_k5_summary(lines, raw_vns_k5, raw, final, refs)
    lines += ['', '初始化和最终可行率分母保留全部排样；Cmax均值仅描述可行集合，主要结论使用逐排样配对。',
        '计时不包含workspace创建，包含进程首次编译；初始化/搜索若跨机器，不作严格同机端到端速度结论。', '']
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(OUTPUT/'summary.md', '\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('initial','vns','vns-k5','hga-k5','summary','all','status'), default='all')
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error('workers must be 1..24')
    source = gnn.assignment_checkpoint()
    print('HYBRID_MODEL', json.dumps(dict(path=str(gnn.ASSIGNMENT_MODEL), gat_layers=3, hidden=64, heads=4,
        objective=source['settings']['objective'], residual_norm=True, dropout=source['settings']['dropout'],
        normalization=source['settings']['normalization'])), flush=True)
    if args.stage == 'status':
        items = pipeline.validation_inputs()
        print('HYBRID_STATUS', 'initial',len(read_completed('initial_validation',items)),
              'vns',len(read_completed('final_validation',items)),
              'hga-k5',len(read_completed(HGA_RESULTS,items)),
              'vns-k5',len(read_completed(VNS_K5_RESULTS,items)),flush=True)
    elif args.stage in ('initial','all'):
        if execute('initial', args.workers) and args.stage == 'all':
            execute('vns', args.workers)
    elif args.stage in ('vns','vns-k5','hga-k5'):
        if args.stage == 'vns-k5':
            print('HYBRID_VNS_K5_SETTINGS', json.dumps(dict(rounds=VNS_K5_ROUNDS, operators=list(previous.VNS6),
                candidates_per_tcp=VNS_K5_BATCH, search_tcp_limit=VNS_K5_TCP_LIMIT,
                per_round_tcp_budget=None, proxy=VNS_K5_PROXY)), flush=True)
        execute(args.stage, args.workers)
    else:
        summarize()


if __name__ == '__main__':
    main()

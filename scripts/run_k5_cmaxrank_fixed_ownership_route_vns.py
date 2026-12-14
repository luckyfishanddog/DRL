"""Apply the existing fixed-owner TCP route search to four actual GAT-3 candidates."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from statistics import mean, median
import time

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison
import run_k5_cmax_rank_gnn as ranking
import run_k5_shared_state_route as gnn

import numpy as np
import torch

from mrta_search.cmaxrank_fixed_route import optimize_fixed_ownership, ownership_of
from mrta_search.gnn_vns_br import FixedWorkspace
from mrta_search.traditional_vns import (
    VNS6, _state_score, evaluate_assignment_candidates, run_vns,
)


OUTPUT = pipeline.ROOT / 'experiments/gnn_init_vns_k5_fixed_ownership_route_vns'
METHOD = 'Cmax-Rank GNN + Fixed-Ownership TCP Route Optimization'
REFERENCE_NAME = 'cmax_rank_resln_gat3_seed20261126'
COMMON = (*comparison.KEYS, 'method', 'gat_layers', 'seed', 'evaluation_policy')
INITIAL_FIELDS = (*COMMON, 'gnn_candidates', 'optimized_candidates',
    'candidate_generation_s', 'route_optimization_s', 'initialization_s',
    'candidate_tcp_evaluations', 'route_tcp_evaluations', 'total_tcp_evaluations',
    'before_status', 'before_feasible', 'before_cmax_s', 'status', 'initial_feasible', 'initial_cmax_s',
    'improved_candidates', 'gained_feasible_candidates', 'cmax_improved_candidates',
    'chosen_candidate_index', 'chosen_stage', 'routes', 'directions', 'candidate_details',
    'tcp_outcomes', 'runtime_environment', 'error')
FINAL_FIELDS = (*COMMON, 'initial_status', 'initial_feasible', 'initial_cmax_s', 'initialization_s',
    'restore_s', 'restore_tcp_evaluations', 'final_status', 'final_feasible', 'final_cmax_s',
    'iterations', 'per_round_budget', 'vns_evaluations', 'vns_s', 'total_s',
    'total_tcp_evaluations', 'cmax_200_s', 'cmax_500_s', 'cmax_1000_s',
    'routes', 'directions', 'search_tcp', 'runtime_environment', 'error')


def base_row(item):
    return dict(**comparison.layout_key(item), method=METHOD, gat_layers=3, seed=pipeline.SEED,
                evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id)


def worker_init():
    gnn.prepare_worker()


def assert_ownership(workspace, owners, routes):
    """Compare in numeric atom order, rather than confusing it with graph order."""
    graph_positions = np.array([workspace.atom_index[int(node)] for node in workspace.numeric.atomic_nodes])
    expected = np.asarray(owners, np.int64)[graph_positions]
    if not np.array_equal(ownership_of(workspace, routes), expected):
        raise ValueError('fixed-ownership route optimization changed a GNN atom owner')


def state_record(state):
    return dict(status=state.status.value, feasible=bool(state.feasible), native_code=state.native_code,
                cmax_s=state.value if state.feasible else None, score=list(_state_score(state)),
                routes=[row.tolist() for row in state.routes], directions=[row.tolist() for row in state.bits])


def saved_genes(workspace, state):
    return dict(routes=pipeline.experiment.json_text([[workspace.numeric.ids[int(n)] for n in row]
                                                     for row in state.routes]),
                directions=pipeline.experiment.json_text([row.tolist() for row in state.bits]))


def initialize(workspace, item):
    """One workspace/cache, original candidates plus the unchanged route optimizer."""
    started, before = time.perf_counter(), workspace.evaluations
    candidates = evaluate_assignment_candidates(workspace, pipeline.SEED, gnn._ASSIGNMENT)
    generation_s = time.perf_counter() - started
    generation_calls = workspace.evaluations - before
    if not candidates:
        raise ValueError('GAT-3 produced no candidate ownership')
    best_before = max((state for _, _, state in candidates), key=_state_score)
    chosen_indices = sorted(range(len(candidates)), key=lambda i: _state_score(candidates[i][2]),
                            reverse=True)[:4]
    details = []
    for index, (source, owners, state) in enumerate(candidates):
        assert_ownership(workspace, owners, state.routes)
        details.append(dict(index=index, source=source, owners=owners.tolist(), before=state_record(state)))
    best = best_before
    chosen_index = next(i for i, (_, _, state) in enumerate(candidates) if state is best)
    chosen_stage = 'original'
    improved = gained = cmax_improved = 0
    optimization_start, optimization_calls = time.perf_counter(), workspace.evaluations
    for candidate_rank, index in enumerate(chosen_indices):
        _, owners, original = candidates[index]
        seed = pipeline.SEED + int(item['geometry_seed']) + 1009 * candidate_rank
        candidate_start, calls_before = time.perf_counter(), workspace.evaluations
        # Preserve proposals=160, top=8, rounds=3, tcp_budget=20 exactly.
        result = optimize_fixed_ownership(workspace, owners, seed=seed)
        for label in ('baseline', 'teacher'):
            assert_ownership(workspace, owners, result[label]['routes'])
        optimized = workspace.evaluate(result['teacher']['routes'], result['teacher']['bits'])
        actual_calls = workspace.evaluations - calls_before
        better = _state_score(optimized) > _state_score(original)
        gained_feasible = optimized.feasible and not original.feasible
        improved_cmax = (optimized.feasible and original.feasible and optimized.value < original.value - 1e-8)
        improved += int(better)
        gained += int(gained_feasible)
        cmax_improved += int(improved_cmax)
        details[index].update(optimization_rank=candidate_rank, optimization_seed=seed,
            after=state_record(optimized), improved=bool(better),
            gained_feasible=bool(gained_feasible), cmax_improved=bool(improved_cmax),
            local_tcp_budget_used=int(result['tcp_evaluations']), actual_tcp_evaluations=actual_calls,
            optimization_s=time.perf_counter() - candidate_start)
        if _state_score(optimized) > _state_score(best):
            best, chosen_index, chosen_stage = optimized, index, 'optimized'
    optimization_s = time.perf_counter() - optimization_start
    route_calls = workspace.evaluations - optimization_calls
    assert_ownership(workspace, candidates[chosen_index][1], best.routes)
    outcomes = Counter(state.status.value for state in workspace._evaluated.values())
    metrics = dict(gnn_candidates=len(candidates), optimized_candidates=len(chosen_indices),
        candidate_generation_s=generation_s, route_optimization_s=optimization_s,
        initialization_s=time.perf_counter() - started,
        candidate_tcp_evaluations=generation_calls, route_tcp_evaluations=route_calls,
        total_tcp_evaluations=workspace.evaluations - before,
        before_status=best_before.status.value, before_feasible=int(best_before.feasible),
        before_cmax_s=best_before.value if best_before.feasible else None,
        status=best.status.value, initial_feasible=int(best.feasible),
        initial_cmax_s=best.value if best.feasible else None, improved_candidates=improved,
        gained_feasible_candidates=gained, cmax_improved_candidates=cmax_improved,
        chosen_candidate_index=chosen_index, chosen_stage=chosen_stage,
        candidate_details=pipeline.experiment.json_text(details),
        tcp_outcomes=pipeline.experiment.json_text(dict(outcomes)), **saved_genes(workspace, best))
    return best, metrics


def initial_job(item):
    row = base_row(item)
    try:
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=gnn._ASSIGNMENT.normalization)
        _, metrics = initialize(workspace, item)
        row.update(metrics, error='')
    except Exception as error:
        row['error'] = repr(error)
    return row


def read_completed(name, items):
    by_id = {item['name']: item for item in items}
    completed = {}
    for row in pipeline.experiment.read_rows(name, directory=OUTPUT):
        item = by_id.get(row['layout_id'])
        if item is None or not comparison.matching_layout(row, item):
            raise ValueError(f"saved {name} layout differs: {row['layout_id']}")
        if (row['method'] != METHOD or row['gat_layers'] != '3' or row['seed'] != str(pipeline.SEED)
                or row['evaluation_policy'] != pipeline.SCOPE.reference_scheduler_policy_id):
            raise ValueError(f'saved {name} configuration differs')
        if row.get('error'):
            continue
        if name == 'final_validation' and (row['iterations'] != '1000' or row['per_round_budget'] != '24'):
            raise ValueError('saved VNS budget differs')
        if item['name'] in completed:
            raise ValueError(f"duplicate successful {name} row: {item['name']}")
        completed[item['name']] = row
    return completed


def normalized(rows, *, final=False):
    result = {}
    for name, saved in rows.items():
        row = dict(saved)
        for phase in (('initial', 'final') if final else ('initial',)):
            row[f'{phase}_feasible'] = int(saved[f'{phase}_feasible'])
            row[f'{phase}_cmax_s'] = (comparison.number(saved[f'{phase}_cmax_s'], positive=True)
                                     if row[f'{phase}_feasible'] else None)
        row['initialization_s'] = comparison.number(saved['initialization_s'])
        if final:
            row['search_s'] = comparison.number(saved['vns_s'])
            row['total_s'] = comparison.number(saved['total_s'])
        result[name] = row
    return result


def references(items):
    original = ranking.read_validation(items, directory=gnn.DEPTH_RESULTS, name=REFERENCE_NAME, gat_layers=3)
    hga = comparison.read_hga(items)
    if len(original) != 500 or len(hga) != 500:
        raise ValueError('500 aligned existing GAT-3 and HGA results are required')
    report_path = gnn.DEPTH_RESULTS.parent / 'comparison.csv'
    with report_path.open(encoding='utf-8-sig', newline='') as stream:
        reports = [row for row in csv.DictReader(stream) if row['model'] == REFERENCE_NAME]
    if len(reports) != 1 or int(reports[0]['layouts']) != 500:
        raise ValueError('existing GAT-3 comparison report is incomplete')
    return original, hga, reports[0]


def initialization_gate(items, original=None):
    rows = normalized(read_completed('initial_validation', items))
    if original is None:
        original, _, _ = references(items)
    if len(rows) != 500:
        return False, dict(completed=len(rows), reason='initialization incomplete')
    pair = comparison.paired_stats(rows, original, list(rows), 'initial')
    new_feasible = sum(r['initial_feasible'] for r in rows.values())
    old_feasible = sum(r['initial_feasible'] for r in original.values())
    conditions = dict(feasible_not_lower=new_feasible >= old_feasible,
        net_wins_at_least_25=pair['wins'] - pair['losses'] >= 25,
        negative_paired_cmax=pair['mean_gap'] is not None and pair['mean_gap'] < 0)
    return all(conditions.values()), dict(completed=500, new_feasible=new_feasible,
        reference_feasible=old_feasible, **pair, **conditions)


def run_initial(workers):
    items = pipeline.validation_inputs()
    references(items)
    done = read_completed('initial_validation', items)
    pending = [item for item in items if item['name'] not in done]
    info = pipeline.base.resource_info(workers)
    info['workers'] = min(pipeline.base.worker_count(info), len(pending))
    environment = pipeline.experiment.json_text(info)
    def save(row):
        row['runtime_environment'] = environment
        pipeline.experiment.append_row('initial_validation', row, directory=OUTPUT, fieldnames=INITIAL_FIELDS)
        if not row.get('error'):
            done[row['layout_id']] = row
        print('FIXED_ROUTE_INITIAL', len(done), '/500', row['layout_id'], row.get('error', ''), flush=True)
    pipeline._run_assignment_jobs(pending, set(), workers,
                                  worker_init, initial_job, save)
    summarize(items)
    if len(done) != 500:
        raise RuntimeError('initialization has unfinished/error layouts; rerun to continue only those layouts')
    passed, gate = initialization_gate(items)
    print('FIXED_ROUTE_GATE', passed, json.dumps(gate), flush=True)
    return passed


def vns_worker_init():
    # No GNN loading, candidate generation or route optimization in this stage.
    gnn.configure_threads()


def final_job(job, *, rounds=1000, budget=24, tcp_batch_size=1, checkpoints=(200, 500, 1000)):
    item, saved = job
    row = base_row(item)
    try:
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG)
        payload = dict(routes=json.loads(saved['routes']), directions=json.loads(saved['directions']))
        started, before = time.perf_counter(), workspace.evaluations
        initial = workspace.restore(payload)
        restore_s = time.perf_counter() - started
        restore_calls = workspace.evaluations - before
        if (initial.status.value != saved['status'] or int(initial.feasible) != int(saved['initial_feasible'])
                or (initial.feasible and not math.isclose(initial.value, float(saved['initial_cmax_s']),
                                                        rel_tol=1e-10, abs_tol=1e-6))):
            raise ValueError('restored native TCP state differs from saved initialization')
        result = run_vns(workspace, initial, VNS6, pipeline.SEED, rounds=rounds, budget=budget,
                         checkpoints=checkpoints, tcp_batch_size=tcp_batch_size)
        if result.iterations != rounds:
            raise RuntimeError(f'VNS exhausted legal proposals after {result.iterations}/{rounds} iterations')
        state = result.state
        row.update(initial_status=initial.status.value, initial_feasible=int(initial.feasible),
            initial_cmax_s=initial.value if initial.feasible else None,
            initialization_s=float(saved['initialization_s']), restore_s=restore_s,
            restore_tcp_evaluations=restore_calls, final_status=state.status.value,
            final_feasible=int(state.feasible), final_cmax_s=state.value if state.feasible else None,
            iterations=result.iterations, per_round_budget=budget, vns_evaluations=result.evaluations, vns_s=result.seconds,
            total_s=float(saved['initialization_s']) + restore_s + result.seconds,
            total_tcp_evaluations=int(saved['total_tcp_evaluations']) + restore_calls + result.evaluations,
            **{f'cmax_{n}_s': value for n, value in zip(checkpoints, result.convergence)},
            search_tcp=pipeline.experiment.json_text(dict(zip(pipeline.TCP_OUTCOMES, result.tcp_outcomes))),
            **saved_genes(workspace, state), error='')
        if tcp_batch_size > 1:
            row.update(candidates_per_tcp=tcp_batch_size, screened_candidates=result.screened_candidates,
                discarded_candidates=result.discarded_candidates,
                initial_tcp_evaluations=int(saved['total_tcp_evaluations']))
    except Exception as error:
        row['error'] = repr(error)
    return row


def run_final(workers):
    items = pipeline.validation_inputs()
    passed, gate = initialization_gate(items)
    if not passed:
        print('FIXED_ROUTE_VNS_STOPPED', json.dumps(gate), flush=True)
        summarize(items)
        return
    initial = read_completed('initial_validation', items)
    done = read_completed('final_validation', items)
    jobs = [(item, initial[item['name']]) for item in items if item['name'] not in done]
    info = pipeline.base.resource_info(workers)
    info['workers'] = min(pipeline.base.worker_count(info), len(jobs))
    environment = pipeline.experiment.json_text(info)
    def save(row):
        row['runtime_environment'] = environment
        pipeline.experiment.append_row('final_validation', row, directory=OUTPUT, fieldnames=FINAL_FIELDS)
        if not row.get('error'):
            done[row['layout_id']] = row
        print('FIXED_ROUTE_VNS', len(done), '/500', row['layout_id'], row.get('error', ''), flush=True)
    pipeline._run_assignment_jobs(jobs, set(), workers, vns_worker_init, final_job, save)
    summarize(items)
    if len(done) != 500:
        raise RuntimeError('VNS has unfinished/error layouts; rerun to continue only those layouts')


def paired_table(lines, new, original, hga, phase):
    lines += ['', '| 对照 | 共同可行 | 新独有可行 | 对照独有可行 | 胜/平/负 | 配对均差（新减对照，秒） | 共同可行胜率 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    results = {}
    names = sorted(new)
    for label, reference in (('三层 Cmax-Rank', original), ('HGA-Revised-K5', hga)):
        p = comparison.paired_stats(new, reference, names, phase)
        results[label] = p
        lines.append(f"| {label} | {p['both']} | {p['gnn_only']} | {p['hga_only']} | "
                     f"{p['wins']}/{p['ties']}/{p['losses']} | {comparison.fmt(p['mean_gap'])} | "
                     f"{p['wins']/p['both'] if p['both'] else 0:.2%} |")
    return results


def summarize(items=None):
    items = pipeline.validation_inputs() if items is None else items
    original, hga, historical_report = references(items)
    raw = read_completed('initial_validation', items)
    initial = normalized(raw)
    final = normalized(read_completed('final_validation', items), final=True)
    passed, gate = initialization_gate(items, original)
    lines = ['# 三层 Cmax-Rank 固定归属原生 TCP 路线优化', '',
        f'初始化完成 {len(initial)}/500 组，VNS-6 完成 {len(final)}/500 组。单位：秒。',
        '固定三层模型、16候选生成机制不变；按 _state_score 选择最多4个归属，复用原固定归属优化器默认参数。',
        '历史三层主对照包含原有失败后初始化修复；新方法的额外路线优化预算另行披露，不能称为等TCP预算方法。',
        'Cmax均值和中位数仅针对各自可行集合；可行率分母保留全部排样，比较结论以相同排样配对结果为准。', '',
        '## 初始化质量', '',
        '| 方法 | 初始可行数 | 初始 Cmax 均值 | 初始 Cmax 中位数 | 初始化均时 |',
        '|---|---:|---:|---:|---:|']
    for label, rows in (('原始三层 Cmax-Rank', original), (METHOD, initial), ('HGA-Revised-K5', hga)):
        values = [r['initial_cmax_s'] for r in rows.values() if r['initial_feasible']]
        times = [r['initialization_s'] for r in rows.values()]
        lines.append(f'| {label} | {len(values)}/{len(rows)} | {comparison.fmt(mean(values) if values else None)} | '
                     f'{comparison.fmt(median(values) if values else None)} | '
                     f'{comparison.fmt(mean(times) if times else None)} |')
    initial_pairs = paired_table(lines, initial, original, hga, 'initial')
    lines += ['', '## 固定归属路线优化的实际贡献', '']
    if raw:
        selected = [d for r in raw.values() for d in json.loads(r['candidate_details']) if 'after' in d]
        gaps = [d['after']['cmax_s'] - d['before']['cmax_s'] for d in selected
                if d['before']['feasible'] and d['after']['feasible']]
        layout_gaps = [float(r['initial_cmax_s']) - float(r['before_cmax_s']) for r in raw.values()
                       if int(r['before_feasible']) and int(r['initial_feasible'])]
        improved_layouts = sum(int(r['initial_feasible']) > int(r['before_feasible']) or
            (int(r['initial_feasible']) and int(r['before_feasible']) and
             float(r['initial_cmax_s']) < float(r['before_cmax_s']) - 1e-8) for r in raw.values())
        lines += [f"实际优化归属 {len(selected)} 个，其中状态评分改善 {sum(d['improved'] for d in selected)} 个，"
                  f"不可行转可行 {sum(d['gained_feasible'] for d in selected)} 个，原已可行而Cmax降低 "
                  f"{sum(d['cmax_improved'] for d in selected)} 个。",
            f"选中归属优化前/后可行数 {sum(d['before']['feasible'] for d in selected)}/"
            f"{sum(d['after']['feasible'] for d in selected)}；双方可行平均Cmax差 "
            f"{comparison.fmt(mean(gaps) if gaps else None)}。",
            f"相对本次原始16候选最优解，布局初始化改善 {improved_layouts}/{len(raw)} 组；"
            f"优化前/后可行数 {sum(int(r['before_feasible']) for r in raw.values())}/"
            f"{sum(int(r['initial_feasible']) for r in raw.values())}，共同可行平均Cmax差 "
            f"{comparison.fmt(mean(layout_gaps) if layout_gaps else None)}。",
            f"原候选实际TCP调用 {sum(int(r['candidate_tcp_evaluations']) for r in raw.values())}，"
            f"路线优化新增实际TCP调用 {sum(int(r['route_tcp_evaluations']) for r in raw.values())}，"
            f"总实际调用 {sum(int(r['total_tcp_evaluations']) for r in raw.values())}。",
            f"优化器局部预算计数合计 {sum(d['local_tcp_budget_used'] for d in selected)}，包含缓存命中，"
            '不得与新增实际TCP调用相加。',
            f"候选生成/路线优化平均耗时 {mean(float(r['candidate_generation_s']) for r in raw.values()):.4f}/"
            f"{mean(float(r['route_optimization_s']) for r in raw.values()):.4f}。初始化耗时不含workspace创建。"]
        lines += [f"新方法初始化耗时中位数 {median(float(r['initialization_s']) for r in raw.values()):.4f}秒；"
                  f"历史三层对照中位数 {median(r['initialization_s'] for r in original.values()):.4f}秒。"
                  '不同机器、并发数和首次编译占比会影响平均耗时，不能据均时表宣称新方法更快。']
        counts = Counter()
        for r in raw.values():
            counts.update(json.loads(r['tcp_outcomes']))
        lines += ['全部初始化原生TCP状态：' + json.dumps(dict(counts), ensure_ascii=False) + '。']
    lines += ['', '## VNS-6 门槛', '', '```json', json.dumps(dict(passed=passed, **gate), ensure_ascii=False), '```']
    final_pairs = {}
    if len(final) == 500:
        lines += ['', '## 最终质量', '',
            '| 方法 | 最终可行数 | 最终Cmax均值 | 最终Cmax中位数 | 初始化均时 | VNS/搜索均时 | 总均时 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for label, rows in ((METHOD, final), ('原始三层 Cmax-Rank + VNS-6', original), ('HGA-Revised-K5', hga)):
            values = [r['final_cmax_s'] for r in rows.values() if r['final_feasible']]
            lines.append(f'| {label} | {len(values)}/{len(rows)} | {comparison.fmt(mean(values) if values else None)} | '
                f'{comparison.fmt(median(values) if values else None)} | '
                f"{mean(r['initialization_s'] for r in rows.values()):.4f} | "
                f"{mean(r['search_s'] for r in rows.values()):.4f} | {mean(r['total_s'] for r in rows.values()):.4f} |")
        final_pairs = paired_table(lines, final, original, hga, 'final')
        lines += [f"恢复已保存初始路线平均耗时 {mean(float(r['restore_s']) for r in final.values()):.4f}，"
                  f"实际TCP调用合计 {sum(int(r['restore_tcp_evaluations']) for r in final.values())}；"
                  '用于恢复原生调度状态，已单列计数并计入总耗时，不重跑候选或路线优化。']
        gains = [r['initial_cmax_s'] - r['final_cmax_s'] for r in final.values()
                 if r['initial_feasible'] and r['final_feasible']]
        lines += [f"VNS-6在初末共同可行排样上的平均Cmax改善 {comparison.fmt(mean(gains) if gains else None)}秒；"
                  f"搜索实际TCP调用 {sum(int(r['vns_evaluations']) for r in final.values())}，"
                  f"包含初始化和恢复的总实际调用 {sum(int(r['total_tcp_evaluations']) for r in final.values())}。"]
    elif final:
        lines += ['', f'VNS-6已完成{len(final)}/500组，未满500，不进行最终胜率或均值比较。']
    lines += ['', '## 最终结论', '']
    if len(initial) != 500:
        lines += ['初始化尚未完成500组，不能判断核心效果或进入VNS-6。继续同一initial命令，只运行未完成排样。']
    else:
        p = initial_pairs['三层 Cmax-Rank']
        gain = sum(int(r['initial_feasible']) for r in initial.values()) - sum(r['initial_feasible'] for r in original.values())
        lines += [f"相对历史三层主对照，可行数变化 {gain:+d}，配对胜减负 {p['wins']-p['losses']}，"
                  f"共同可行平均Cmax差 {comparison.fmt(p['mean_gap'])}。",
                  '初始化三项门槛全部通过，可以进入原预算VNS-6。' if passed else
                  '初始化未同时通过三项门槛，停止VNS-6；保留历史三层方法。下一步只分析candidate_details中未获改善的归属，判断问题在候选选择还是固定归属路线优化，当前结果不支持追加训练或改变门槛。']
        h = initial_pairs['HGA-Revised-K5']
        lines += [f"相对HGA初始化，配对胜/平/负 {h['wins']}/{h['ties']}/{h['losses']}，平均差 {comparison.fmt(h['mean_gap'])}。"]
        if not passed:
            lines += ['现有GNN分配能力作为已训练组件继续保留；本次组合不足以作为论文最终改进方法。']
        elif len(final) != 500:
            lines += ['固定分配下初始化改善，支持保留GNN分配继续验证；是否作为论文最终GNN+VNS-6方法，等待500组最终质量和耗时。']
        else:
            p = final_pairs['三层 Cmax-Rank']
            successful = (sum(r['final_feasible'] for r in final.values()) >= sum(r['final_feasible'] for r in original.values())
                          and p['wins'] > p['losses'] and p['mean_gap'] is not None and p['mean_gap'] < 0)
            lines += ['初始化及最终配对质量均改善，GNN分配值得保留；可将本组合作为论文候选方法，同时披露新增路线优化预算与耗时。' if successful else
                      '初始化收益未稳定转化为最终质量优势；保留GNN历史方法，本组合不建议作为论文最终改进方法。']
            h = final_pairs['HGA-Revised-K5']
            beats_hga = (sum(r['final_feasible'] for r in final.values()) >= sum(r['final_feasible'] for r in hga.values())
                         and h['wins'] > h['losses'] and h['mean_gap'] is not None and h['mean_gap'] < 0)
            lines += [f"相对HGA最终结果，配对胜/平/负 {h['wins']}/{h['ties']}/{h['losses']}，"
                      f"平均差 {comparison.fmt(h['mean_gap'])}秒；"
                      + ('本次最终配对质量超过HGA。' if beats_hga else '本次最终结果未整体超过HGA。')]
    lines += ['', f"历史报告读取自 {gnn.DEPTH_RESULTS.parent / 'comparison.csv'}，主对照报告初始可行数 "
              f"{historical_report['initial_feasible']}/500。未重跑GNN/HGA/WAG历史对照。",
              '各方法计时含进程首例JIT；跨机器计时需要结合各行runtime_environment解释。', '']
    environments = {}
    for r in raw.values():
        env = json.loads(r['runtime_environment'])
        key = env['hostname']
        environments[key] = dict(hostname=key, cpu_model=env['cpu_model'], logical_cpus=env['logical_cpus'],
            requested_workers=env['requested_workers'],
            resource_workers=env.get('workers', pipeline.base.worker_count(env)), threads_per_worker=1)
    if environments:
        lines += ['初始化运行环境（旧行未记录workers时按同一资源分配函数及已存资源快照还原）：', '',
                  '```json', json.dumps(list(environments.values()), ensure_ascii=False), '```', '']
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(OUTPUT / 'summary.md', '\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('initial', 'vns', 'summary', 'all', 'status'), default='initial')
    parser.add_argument('--workers', type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error('workers must be in 1..24')
    source = gnn.assignment_checkpoint()
    print('FIXED_ROUTE_MODEL', json.dumps(dict(path=str(gnn.ASSIGNMENT_MODEL), gat_layers=3,
        objective=source['settings']['objective'], hidden=64, heads=4, residual_norm=True,
        dropout=source['settings']['dropout'], normalization=source['settings']['normalization'])), flush=True)
    if args.stage == 'status':
        items = pipeline.validation_inputs()
        print('FIXED_ROUTE_STATUS', 'initial', len(read_completed('initial_validation', items)),
              'final', len(read_completed('final_validation', items)), flush=True)
        return
    if args.stage in ('initial', 'all'):
        passed = run_initial(args.workers)
        if args.stage == 'all' and passed:
            run_final(args.workers)
    elif args.stage == 'vns':
        run_final(args.workers)
    else:
        summarize()


if __name__ == '__main__':
    main()

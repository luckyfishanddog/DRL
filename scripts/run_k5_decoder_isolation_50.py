"""Isolate GNN dynamic assignments from fixed/dynamic route decoding on 50 TEST layouts."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import sys
import time
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['MRTA_SCIENCE_VERSION'] = 'tcp_event_v1'
for _name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_name] = '1'

import numpy as np
import torch

import run_hga_k2_0p5m_train as pipeline
import run_k5_cmax_rank_gnn as cmax_rank
from mrta_search.gnn_vns_br import FixedWorkspace, initial_assignment_graph
from mrta_search.traditional_vns import (
    INITIAL_CANDIDATES, _route_from_joint_insertion, _route_from_ownership, route_identity,
)

OUTPUT = ROOT / 'experiments/gnn_init_vns_k5_decoder_isolation_50'
HGA_RESULTS = ROOT / 'experiments/test_baselines/hga_revised_k5_500.csv'
MODEL = ROOT / 'models/tcp_event_v1/gnn_init_vns_k5_cmaxrank/assignment_gat2.pt'
SEED = pipeline.SEED
EPS = 1.e-8
METHODS = ('A', 'B', 'C')
SELECTED_FIELDS = ('layout_id', 'geometry_seed', 'atomic_task_count', 'stratum', 'selection_index')
RESULT_FIELDS = (
    'layout_id', 'method', 'candidate_id', 'order_source', 'atom_assignment', 'routes', 'directions',
    'native_status', 'native_code', 'Cmax_s', 'generation_s', 'route_s', 'tcp_s', 'initialization_s',
)
LAYOUT_FIELDS = (
    'layout_id', 'method', 'candidate_count', 'feasible_candidate_count', 'feasible_rate',
    'best_feasible_Cmax_s', 'median_feasible_Cmax_s', 'generation_s', 'route_s', 'tcp_s', 'initialization_s',
)
METHOD_NAMES = {
    'A': 'GNN动态归属+固定路线解码',
    'B': 'HGA最终归属+固定路线解码',
    'C': 'GNN动态归属+原动态路线解码',
}


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def write_csv(name, fields, rows):
    path = OUTPUT / name
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n', extrasaction='raise')
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_hga_assignments(items):
    by_id = {item['name']: item for item in items}
    usable, rejected = {}, []
    csv.field_size_limit(pipeline.LIMIT)
    with HGA_RESULTS.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            name = row['layout_id']
            item = by_id.get(name)
            if item is None:
                rejected.append((name, 'not_in_TEST'))
                continue
            try:
                payload = json.loads(row['solution'])
                assigned = payload['assignments']
                expected_ids = {task.task_id for task in item['taskset'].tasks}
                valid = (
                    name not in usable
                    and str(row['final_feasible']).lower() in ('1', 'true')
                    and float(row['final_cmax_s']) > 0
                    and math.isfinite(float(row['final_cmax_s']))
                    and int(row['geometry_seed']) == item['geometry_seed']
                    and int(row['atomic_task_count']) == item['atoms']
                    and set(assigned) == expected_ids
                    and len(assigned) == item['atoms']
                )
                if valid:
                    usable[name] = assigned
                else:
                    rejected.append((name, 'incomplete_or_mismatched_HGA_assignment'))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                rejected.append((name, f'{type(error).__name__}: invalid solution.assignments'))
    return usable, rejected


def select_layouts():
    items = pipeline.load_inputs(pipeline.TEST, expected_count=500)
    usable, rejected = read_hga_assignments(items)
    ordered = sorted((item for item in items if item['name'] in usable),
                     key=lambda item: (item['atoms'], item['name']))
    selected = []
    for stratum in range(10):
        group = ordered[stratum * len(ordered) // 10:(stratum + 1) * len(ordered) // 10]
        # Five fixed within-stratum quantile positions; no random protocol.
        for selection_index, quantile in enumerate((0, 2, 4, 6, 8), 1):
            if not group:
                continue
            position = min(len(group) - 1, (2 * quantile + 1) * len(group) // 20)
            item = group[position]
            selected.append(dict(
                item, hga_assignments=usable[item['name']], stratum=stratum + 1,
                selection_index=selection_index,
            ))
    print('DECODER_SELECTION', json_text(dict(
        test_layouts=len(items), usable_hga_assignments=len(usable), selected=len(selected),
        rejected_hga_rows=len(rejected), rejected_examples=rejected[:10],
    )), flush=True)
    return selected


def validate_owners(workspace, owners):
    owners = np.asarray(owners, dtype=np.int64)
    atoms = np.asarray(workspace.atom_nodes)
    if (owners.shape != atoms.shape or np.any((owners < 0) | (owners >= 4))
            or not workspace.numeric.eligible[atoms, owners].all()):
        raise ValueError('owners must cover each atom once with an eligible robot')
    return owners


def owners_from_routes(workspace, routes):
    """Expand merged numeric jobs into owners in workspace.atom_nodes order."""
    w = workspace.numeric
    coverage = np.zeros(len(workspace.atom_nodes), dtype=np.int64)
    owners = np.full(len(workspace.atom_nodes), -1, dtype=np.int64)
    for robot, route in enumerate(routes):
        for job in route:
            start, stop = int(w.fixed_starts[job]), int(w.fixed_stops[job])
            for node in w.atomic_nodes[start:stop]:
                index = workspace.atom_index[int(node)]
                if owners[index] >= 0:
                    raise ValueError('an atom is assigned more than once')
                owners[index] = robot
                coverage[index] += 1
    if np.any(coverage != 1):
        raise ValueError('merged routes do not cover every atom exactly once')
    return validate_owners(workspace, owners)


def owners_from_hga(workspace, assignments):
    """Use task IDs only to place saved HGA owners in atom_nodes order."""
    tasks = workspace.taskset.tasks
    by_atom = [assignments[tasks[workspace.atom_index[int(node)]].task_id]
               for node in workspace.atom_nodes]
    return validate_owners(workspace, by_atom)


def dynamic_candidates(workspace, model):
    """Existing GNN probability penalties and insertion, stopping before TCP/final repair."""
    started = time.perf_counter()
    atoms = np.asarray(workspace.atom_nodes, dtype=np.int64)
    w = workspace.numeric
    with torch.inference_mode():
        logits = model(initial_assignment_graph(workspace))
        mask = torch.as_tensor(w.eligible[atoms], device=logits.device)
        if not bool(mask.any(dim=1).all()) or not bool(logits[mask].isfinite().all()):
            raise ValueError('Each atom needs finite logits for its eligible robots')
        probabilities = logits.to(torch.float64).masked_fill(~mask, -torch.inf).softmax(dim=1).cpu().numpy()
    processing = w.processing[atoms]
    penalties = -.05 * np.median(processing) * np.log(probabilities + workspace.config.numeric_epsilon)
    ordered = np.argsort(-processing, kind='stable')
    unique = {}
    for index in range(INITIAL_CANDIDATES):
        route_started = time.perf_counter()
        if index:
            shuffled = list(range(len(atoms)))
            __import__('random').Random(SEED + index).shuffle(shuffled)
            ordered = np.asarray(shuffled, dtype=np.int64)
        routes, bits = _route_from_joint_insertion(
            atoms, ordered, penalties, w.eligible, w.travel, w.processing, w.points,
            w.parameters, w.fixed_starts, w.fixed_stops, w.fixed_lookup,
        )
        elapsed = time.perf_counter() - route_started
        source = 'processing_desc' if index == 0 else f'seed_plus_{index}'
        unique.setdefault(route_identity(routes, bits), (routes, bits, source, elapsed))
    candidates = list(unique.values())
    generation_s = time.perf_counter() - started
    if not 1 <= len(candidates) <= INITIAL_CANDIDATES:
        raise ValueError('joint insertion did not produce 1..16 unique candidates')
    return candidates, generation_s


def evaluate(workspace, routes, bits):
    started = time.perf_counter()
    state = workspace.evaluate(routes, bits)
    return state, time.perf_counter() - started


def fixed_state(workspace, owners):
    atoms = np.asarray(workspace.atom_nodes)
    w = workspace.numeric
    started = time.perf_counter()
    routes, bits = _route_from_ownership(
        atoms, owners, w.eligible, w.travel, w.processing, w.points,
        w.parameters, w.fixed_starts, w.fixed_stops, w.fixed_lookup,
    )
    route_s = time.perf_counter() - started
    state, tcp_s = evaluate(workspace, routes, bits)
    if state.native_code is None:
        raise ValueError('fixed route decoding failed native validation')
    return state, route_s, tcp_s


def result_row(name, method, candidate_id, source, owners, state, generation_s, route_s, tcp_s):
    feasible = state.feasible and state.native_code == 0 and math.isfinite(state.value)
    return dict(
        layout_id=name, method=method, candidate_id=candidate_id, order_source=source,
        atom_assignment=json_text(list(map(int, owners))),
        routes=json_text([list(map(int, row)) for row in state.routes]),
        directions=json_text([list(map(int, row)) for row in state.bits]),
        native_status=state.status.value, native_code=state.native_code,
        Cmax_s=float(state.value) if feasible else None,
        generation_s=generation_s, route_s=route_s, tcp_s=tcp_s,
        initialization_s=generation_s + route_s + tcp_s,
    )


def worker_init():
    pipeline.base.worker_init()
    pipeline._assignment_worker_init(MODEL)


def solve_layout(item):
    started = time.perf_counter()
    name = item['name']
    model = pipeline._ASSIGNMENT_MODEL
    normalization = model.normalization
    workspace_a = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=normalization)
    workspace_c = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=normalization)
    workspace_b = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=normalization)
    candidates, generation_s = dynamic_candidates(workspace_c, model)
    generation_share = generation_s / len(candidates)
    rows = []
    for sequence, (routes, bits, source, dynamic_route_s) in enumerate(candidates):
        candidate_id = f'D{sequence:02d}'
        owners = owners_from_routes(workspace_c, routes)
        state_c, tcp_c = evaluate(workspace_c, routes, bits)
        owners_c = owners_from_routes(workspace_c, state_c.routes)
        if not np.array_equal(owners, owners_c):
            raise ValueError('C changed the dynamic candidate assignment')
        rows.append(result_row(name, 'C', candidate_id, source, owners, state_c,
                               generation_share, dynamic_route_s, tcp_c))

        # A receives precisely C's owners; only route/direction decoding changes.
        state_a, route_a, tcp_a = fixed_state(workspace_a, owners)
        owners_a = owners_from_routes(workspace_a, state_a.routes)
        if not np.array_equal(owners_a, owners_c):
            raise ValueError(f'{name}/{candidate_id}: A and C owners differ')
        rows.append(result_row(name, 'A', candidate_id, source, owners_a, state_a,
                               generation_share, route_a, tcp_a))

    owners_b = owners_from_hga(workspace_b, item['hga_assignments'])
    state_b, route_b, tcp_b = fixed_state(workspace_b, owners_b)
    rows.append(result_row(name, 'B', 'HGA_FINAL', 'saved_hga_final_assignment', owners_b, state_b,
                           0., route_b, tcp_b))
    counts = {
        'A': workspace_a.evaluations, 'B': workspace_b.evaluations, 'C': workspace_c.evaluations,
    }
    if counts['C'] != len(candidates) or counts['B'] != 1 or counts['A'] > len(candidates):
        raise ValueError(f'{name}: unexpected native evaluation counts {counts}')
    print('DECODER_LAYOUT_DONE', name, 'unique', len(candidates), 'native_evaluations',
          counts, 'worker_s', round(time.perf_counter() - started, 3), flush=True)
    return rows


def layout_statistics(rows):
    output = []
    names = sorted({row['layout_id'] for row in rows})
    for name in names:
        for method in METHODS:
            group = [row for row in rows if row['layout_id'] == name and row['method'] == method]
            values = [row['Cmax_s'] for row in group if row['Cmax_s'] not in ('', None)]
            output.append(dict(
                layout_id=name, method=method, candidate_count=len(group),
                feasible_candidate_count=len(values), feasible_rate=len(values) / len(group),
                best_feasible_Cmax_s=min(values) if values else None,
                median_feasible_Cmax_s=median(values) if values else None,
                generation_s=sum(row['generation_s'] for row in group),
                route_s=sum(row['route_s'] for row in group),
                tcp_s=sum(row['tcp_s'] for row in group),
                initialization_s=sum(row['initialization_s'] for row in group),
            ))
    return output


def paired(rows, left, right, *, layout_best=False):
    def key(row):
        return row['layout_id'] if layout_best else (row['layout_id'], row['candidate_id'])
    left_rows = [row for row in rows if row['method'] == left]
    right_rows = {key(row): row for row in rows if row['method'] == right}
    stats = dict(both=0, left_only=0, right_only=0, neither=0, wins=0, ties=0, losses=0)
    if layout_best:
        best = {}
        for row in left_rows:
            previous = best.get(row['layout_id'])
            if row['Cmax_s'] not in ('', None) and (previous is None or previous['Cmax_s'] is None
                                                   or row['Cmax_s'] < previous['Cmax_s']):
                best[row['layout_id']] = row
            elif previous is None:
                best[row['layout_id']] = row
        left_rows = list(best.values())
    for row in left_rows:
        other = right_rows[key(row)]
        a, b = row['Cmax_s'], other['Cmax_s']
        if a in ('', None) and b in ('', None):
            stats['neither'] += 1
        elif a in ('', None):
            stats['right_only'] += 1
        elif b in ('', None):
            stats['left_only'] += 1
        else:
            stats['both'] += 1
            stats['wins' if a < b - EPS else 'losses' if a > b + EPS else 'ties'] += 1
    return stats


def fmt(value):
    return '—' if value in ('', None) else f'{value:.4f}'


def write_summary(rows, wall_s):
    layout_count = len({row['layout_id'] for row in rows})
    stats = {name: paired(rows, *pair) for name, pair in (('A/C', ('A', 'C')),)}
    stats['A/B'] = paired(rows, 'A', 'B', layout_best=True)
    labels = {'both': '双方可行', 'left_only': '仅前者可行', 'right_only': '仅后者可行',
              'neither': '双方不可行', 'wins': '前者胜', 'ties': '平局', 'losses': '前者负'}
    lines = [
        '# GNN 动态联合插入的解码器隔离实验（50组 TEST）', '',
        f'实际完成 {layout_count} 组。A/C 使用同一 candidate_id 和完全相同的原子 owners；'
        'A/B 共用固定路线解码器。仅评价原始初始候选，没有执行死锁后处理或其他搜索。', '',
        '## 第一部分：可行性', '',
        '| 方法 | 定义 | 候选数 | 可行候选数 | 可行率 | 至少一个可行候选的排样数 |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for method in METHODS:
        group = [row for row in rows if row['method'] == method]
        feasible = [row for row in group if row['Cmax_s'] not in ('', None)]
        layouts = {row['layout_id'] for row in feasible}
        lines.append(f'| {method} | {METHOD_NAMES[method]} | {len(group)} | {len(feasible)} | '
                     f'{len(feasible)/len(group):.2%} | {len(layouts)}/{layout_count} |')
    ac = stats['A/C']
    lines.extend(['', f'A/C 逐候选配对：仅 A 可行 {ac["left_only"]}，仅 C 可行 {ac["right_only"]}，'
                  f'双方可行 {ac["both"]}，双方不可行 {ac["neither"]}。', '',
                  '## 第二部分：Cmax（仅可行解）', '',
                  '| 方法 | Cmax 均值（秒） | Cmax 中位数（秒） |', '|---|---:|---:|'])
    for method in METHODS:
        values = [row['Cmax_s'] for row in rows if row['method'] == method and row['Cmax_s'] not in ('', None)]
        lines.append(f'| {method} | {fmt(mean(values) if values else None)} | '
                     f'{fmt(median(values) if values else None)} |')
    ab = stats['A/B']
    lines.extend(['', f'A/C 双方可行时的 Cmax 胜／平／负：{ac["wins"]}／{ac["ties"]}／{ac["losses"]}。',
                  f'A/B 排样级最佳 Cmax 胜／平／负：{ab["wins"]}／{ab["ties"]}／{ab["losses"]}。', '',
                  '## 第三部分：配对分析', '',
                  '**A/B 比较中，A 每个排样最多有 16 个候选，B 每排样只有 1 个 HGA_FINAL 候选。**', '',
                  '| 对照 | 比较口径 | 双方可行 | 仅前者可行 | 仅后者可行 | 双方不可行 | 胜 | 平 | 负 |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
    lines.append(f"| A/C | 同一 candidate_id；A优于C记为A胜 | {ac['both']} | {ac['left_only']} | "
                 f"{ac['right_only']} | {ac['neither']} | {ac['wins']} | {ac['ties']} | {ac['losses']} |")
    lines.append(f"| A/B | A取排样最佳可行Cmax对照唯一B；A优于B记为A胜 | {ab['both']} | {ab['left_only']} | "
                 f"{ab['right_only']} | {ab['neither']} | {ab['wins']} | {ab['ties']} | {ab['losses']} |")
    lines.extend(['', '## 第四部分：运行时间', '',
                  '候选生成时间为该排样动态候选总生成耗时按唯一候选均摊；A/C 各自包含这一分摊值。'
                  'route_s 是路线/方向构造，tcp_s 是实际 `FixedWorkspace.evaluate()` 调用。'
                  '下表为当前方法的全部候选之和，不使用额外 TCP 调用补统计。', '',
                  '| 方法 | 候选生成（秒） | 路线构造（秒） | TCP评价（秒） | 初始化和（秒） |',
                  '|---|---:|---:|---:|---:|'])
    for method in METHODS:
        group = [row for row in rows if row['method'] == method]
        lines.append(f"| {method} | {sum(row['generation_s'] for row in group):.4f} | "
                     f"{sum(row['route_s'] for row in group):.4f} | {sum(row['tcp_s'] for row in group):.4f} | "
                     f"{sum(row['initialization_s'] for row in group):.4f} |")
    lines.extend(['', f'主进程实验墙钟（含数据读取、选择、调度和写文件）：{wall_s:.4f} 秒。', ''])
    path = OUTPUT / 'summary.md'
    path.write_text('\n'.join(lines), encoding='utf-8')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if not 1 <= args.workers <= 56:
        parser.error('--workers must be in 1..56')
    started = time.perf_counter()
    selected = select_layouts()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selection_rows = [dict(
        layout_id=item['name'], geometry_seed=item['geometry_seed'], atomic_task_count=item['atoms'],
        stratum=item['stratum'], selection_index=item['selection_index'],
    ) for item in selected]
    write_csv('selected_layouts.csv', SELECTED_FIELDS, selection_rows)
    if len(selected) != 50:
        raise ValueError(f'Only {len(selected)}/50 TEST layouts have complete matching HGA assignments; HGA was not rerun')

    if args.workers == 1:
        worker_init()
        batches = [solve_layout(item) for item in selected]
    else:
        batches = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=worker_init) as pool:
            futures = {pool.submit(solve_layout, item): item['name'] for item in selected}
            for future in as_completed(futures):
                batches.append(future.result())
    rows = [row for batch in batches for row in batch]
    rows.sort(key=lambda row: (row['layout_id'], row['method'], row['candidate_id']))
    write_csv('candidate_results.csv', RESULT_FIELDS, rows)
    write_csv('layout_summary.csv', LAYOUT_FIELDS, layout_statistics(rows))
    stats = write_summary(rows, time.perf_counter() - started)
    for path in OUTPUT.iterdir():
        if path.is_file() and path.stat().st_size >= 100_000_000:
            raise ValueError(f'{path}: result exceeds 100MB')
    print('DECODER_EXPERIMENT_COMPLETE', json_text(dict(
        layouts=len(selected), rows=len(rows), output=str(OUTPUT), wall_s=time.perf_counter() - started,
        A_vs_C=stats['A/C'], A_vs_B=stats['A/B'],
    )), flush=True)


if __name__ == '__main__':
    main()

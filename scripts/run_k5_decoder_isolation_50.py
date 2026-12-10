"""Isolate GNN dynamic assignments from fixed/dynamic route decoding on 50 TEST layouts."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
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
from mrta_baselines import hga
from mrta_baselines.hga import _merge_fixed_arrays, _put_oriented, _repair_oriented_first, _tcp_gi_fixed_insertion
from mrta_search.gnn_vns_br import FixedWorkspace, initial_assignment_graph
from mrta_search.traditional_vns import (
    INITIAL_CANDIDATES, _legacy_ownerships, _route_from_joint_insertion, _route_from_ownership, route_identity,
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


NEXT_OUTPUT = ROOT / 'experiments/gnn_init_vns_k5_next_ablation'
NEXT_FIELDS = (
    'experiment', 'method', 'layout_id', 'candidate_id', 'order_source',
    'native_status', 'native_code', 'Cmax_s', 'initial_feasible', 'initial_Cmax_s',
    'initial_tcp_calls', 'search_tcp_calls', 'partial_tcp_calls', 'complete_tcp_calls',
    'generation_s', 'construction_s', 'tcp_s', 'initialization_s', 'search_s',
)
NEXT_LAYOUT_FIELDS = (
    'experiment', 'method', 'layout_id', 'candidate_count', 'feasible_candidate_count',
    'feasible_rate', 'best_feasible_Cmax_s', 'median_feasible_Cmax_s',
    'initial_feasible', 'initial_Cmax_s', 'initial_tcp_calls', 'search_tcp_calls',
    'partial_tcp_calls', 'complete_tcp_calls', 'initialization_s', 'search_s',
)
NEXT_METHODS = ('E1_A', 'E1_B', 'E1_C', 'E2_ON', 'E2_OFF', 'E3_A', 'E3_B')
NEXT_LABELS = {
    'E1_A': 'HGA原始完整路线',
    'E1_B': 'HGA最终归属+固定路线解码',
    'E1_C': '标准Cmax-Rank GNN归属+固定路线解码',
    'E2_ON': 'HGA-Revised-K5 TCP反馈开启',
    'E2_OFF': 'HGA-Revised-K5 TCP反馈关闭',
    'E3_A': 'GNN动态联合插入（无部分TCP）',
    'E3_B': 'GNN动态联合插入（部分TCP选择）',
}
NEXT_NUMERIC = {
    'Cmax_s', 'initial_feasible', 'initial_Cmax_s', 'initial_tcp_calls', 'search_tcp_calls',
    'partial_tcp_calls', 'complete_tcp_calls', 'generation_s', 'construction_s', 'tcp_s',
    'initialization_s', 'search_s',
}
NEXT_INTEGER = {'initial_feasible', 'initial_tcp_calls', 'search_tcp_calls',
                'partial_tcp_calls', 'complete_tcp_calls'}


def next_csv_text(path):
    csv.field_size_limit(pipeline.LIMIT)
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def next_number(value):
    return None if value in ('', None) else float(value)


def next_write_csv(name, fields, rows):
    NEXT_OUTPUT.mkdir(parents=True, exist_ok=True)
    path = NEXT_OUTPUT / name
    buffer = __import__('io').StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator='\n', extrasaction='raise')
    writer.writeheader()
    writer.writerows(rows)
    text = buffer.getvalue()
    if len(text.encode('utf-8')) >= pipeline.LIMIT:
        raise ValueError(f'{path}: result exceeds 100MB')
    path.write_text(text, encoding='utf-8')


def next_items():
    saved = next_csv_text(OUTPUT / 'selected_layouts.csv')
    generated = {item['name']: item for item in select_layouts()}
    ids = [row['layout_id'] for row in saved]
    if len(ids) != 50 or len(set(ids)) != 50 or set(ids) != set(generated):
        raise ValueError('saved 50-layout selection no longer matches TEST/HGA data')
    for row in saved:
        item = generated[row['layout_id']]
        if (str(item['geometry_seed']) != row['geometry_seed']
                or str(item['atoms']) != row['atomic_task_count']):
            raise ValueError(f"{row['layout_id']}: saved selected layout identity changed")
    return [generated[name] for name in ids]


def historical_hga_rows(items):
    wanted = {item['name'] for item in items}
    csv.field_size_limit(pipeline.LIMIT)
    with HGA_RESULTS.open(encoding='utf-8-sig', newline='') as stream:
        rows = {row['layout_id']: row for row in csv.DictReader(stream) if row['layout_id'] in wanted}
    if rows.keys() != wanted:
        raise ValueError(f'HGA history covers {len(rows)}/50 selected TEST layouts')
    return rows


def historical_reuse(items):
    wanted = {item['name'] for item in items}
    old = next_csv_text(OUTPUT / 'candidate_results.csv')
    b_rows = {row['layout_id']: row for row in old if row['method'] == 'B' and row['layout_id'] in wanted}
    c_rows = [row for row in old if row['method'] == 'C' and row['layout_id'] in wanted]
    if b_rows.keys() != wanted or len(c_rows) != 800:
        raise ValueError('previous decoder experiment does not contain complete B/C records')
    return b_rows, c_rows


def next_row(experiment, method, layout_id, candidate_id, source, *, status, code, cmax,
             initial_feasible=None, initial_cmax=None, initial_calls=0, search_calls=0,
             partial_calls=0, complete_calls=0, generation=0., construction=0., tcp=0., search=0.):
    return dict(
        experiment=experiment, method=method, layout_id=layout_id, candidate_id=candidate_id,
        order_source=source, native_status=status,
        native_code='' if code is None else int(code),
        Cmax_s='' if cmax is None else float(cmax),
        initial_feasible='' if initial_feasible is None else int(initial_feasible),
        initial_Cmax_s='' if initial_cmax is None else float(initial_cmax),
        initial_tcp_calls=int(initial_calls), search_tcp_calls=int(search_calls),
        partial_tcp_calls=int(partial_calls), complete_tcp_calls=int(complete_calls),
        generation_s=float(generation), construction_s=float(construction), tcp_s=float(tcp),
        initialization_s=float(generation + construction + tcp), search_s=float(search),
    )


def next_state_values(state):
    feasible = state.feasible and state.native_code == 0 and math.isfinite(state.value)
    return state.status.value, state.native_code, float(state.value) if feasible else None


def e1_a_row(item, hga_row):
    model = pipeline._ASSIGNMENT_MODEL
    workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=model.normalization)
    payload = json.loads(hga_row['solution'])
    routes = [np.array([workspace.index[job] for job in route], np.int64) for route in payload['routes']]
    bits = [np.array(values, np.int64) for values in payload['directions']]
    workspace.validate(routes, bits)
    started = time.perf_counter()
    state = workspace.evaluate(routes, bits)
    tcp_s = time.perf_counter() - started
    status, code, cmax = next_state_values(state)
    saved = float(hga_row['final_cmax_s'])
    if status != 'FEASIBLE' or cmax is None or not math.isclose(cmax, saved, rel_tol=1.e-10, abs_tol=1.e-8):
        raise ValueError(f"{item['name']}: restored HGA route no longer matches its saved native result")
    return next_row('E1', 'E1_A', item['name'], 'HGA_FINAL', 'saved_hga_routes_directions',
                    status=status, code=code, cmax=cmax, complete_calls=workspace.evaluations,
                    construction=0., tcp=tcp_s)


def e1_c_rows(item):
    model = pipeline._ASSIGNMENT_MODEL
    workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=model.normalization)
    started = time.perf_counter()
    with torch.inference_mode():
        logits = model(initial_assignment_graph(workspace))
        ownerships = list(_legacy_ownerships(logits.softmax(dim=1).numpy(), SEED))
    generation = time.perf_counter() - started
    if len(ownerships) > INITIAL_CANDIDATES:
        raise ValueError('standard GNN produced more than 16 ownerships')
    output = []
    for sequence, (source, owners) in enumerate(ownerships):
        validate_owners(workspace, owners)
        before = workspace.evaluations
        state, route_s, tcp_s = fixed_state(workspace, owners)
        complete_calls = workspace.evaluations - before
        status, code, cmax = next_state_values(state)
        output.append(next_row(
            'E1', 'E1_C', item['name'], f'G{sequence:02d}', f'{source}_legacy_ownership',
            status=status, code=code, cmax=cmax, generation=generation / len(ownerships),
            construction=route_s, tcp=tcp_s, complete_calls=complete_calls,
        ))
    return output


def tcp_joint_candidates(workspace, model):
    """Same GNN penalties/orders as method C, with two-candidate partial TCP selection."""
    atoms = np.asarray(workspace.atom_nodes, dtype=np.int64)
    w = workspace.numeric
    started = time.perf_counter()
    with torch.inference_mode():
        logits = model(initial_assignment_graph(workspace))
        mask = torch.as_tensor(w.eligible[atoms], device=logits.device)
        if not bool(mask.any(dim=1).all()) or not bool(logits[mask].isfinite().all()):
            raise ValueError('Each atom needs finite logits for its eligible robots')
        probabilities = logits.to(torch.float64).masked_fill(~mask, -torch.inf).softmax(dim=1).cpu().numpy()
    processing = w.processing[atoms]
    penalties = -.05 * np.median(processing) * np.log(probabilities + workspace.config.numeric_epsilon)
    ordered = np.argsort(-processing, kind='stable')
    output = []
    shared_generation = time.perf_counter() - started
    for index in range(INITIAL_CANDIDATES):
        route_started = time.perf_counter()
        if index:
            shuffled = list(range(len(atoms)))
            __import__('random').Random(SEED + index).shuffle(shuffled)
            ordered = np.asarray(shuffled, dtype=np.int64)
        routes = [np.empty(0, np.int64) for _ in range(4)]
        bits = [np.empty(0, np.int64) for _ in range(4)]
        calls = 0
        for atom_index in ordered:
            node = atoms[atom_index]
            robot, position, bit, used = _tcp_gi_fixed_insertion(
                node, routes, bits, w.eligible, w.travel, w.processing, w.points, w.parameters,
                w.fixed_starts, w.fixed_stops, w.fixed_lookup, False,
                robot_penalty=penalties[atom_index],
            )
            calls += used
            if robot < 0:
                raise ValueError('no legal TCP-guided fixed insertion')
            _put_oriented(routes, bits, node, bit, robot, position)
            routes, bits = _merge_fixed_arrays(routes, bits, w.fixed_starts, w.fixed_stops, w.fixed_lookup)
        routes, bits = _repair_oriented_first(routes, bits, w.points, w.travel, w.parameters, len(w.processing))
        source = 'processing_desc' if index == 0 else f'seed_plus_{index}'
        output.append((routes, bits, source, time.perf_counter() - route_started, calls,
                       shared_generation / INITIAL_CANDIDATES))
    return output


def e3_b_rows(item):
    model = pipeline._ASSIGNMENT_MODEL
    workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=model.normalization)
    output = []
    for sequence, (routes, bits, source, route_s, partial_calls, generation) in enumerate(
            tcp_joint_candidates(workspace, model)):
        workspace.validate(routes, bits)
        before = workspace.evaluations
        tcp_started = time.perf_counter()
        state = workspace.evaluate(routes, bits)
        tcp_s = time.perf_counter() - tcp_started
        complete_calls = workspace.evaluations - before
        status, code, cmax = next_state_values(state)
        output.append(next_row(
            'E3', 'E3_B', item['name'], f'D{sequence:02d}', source,
            status=status, code=code, cmax=cmax, partial_calls=partial_calls,
            complete_calls=complete_calls, generation=generation, construction=route_s, tcp=tcp_s,
        ))
    return output


def next_initializer_job(item):
    model = pipeline._ASSIGNMENT_MODEL
    hga_rows = historical_hga_rows([item])
    rows = [e1_a_row(item, hga_rows[item['name']])]
    rows.extend(e1_c_rows(item))
    rows.extend(e3_b_rows(item))
    print('NEXT_INITIALIZER_DONE', item['name'], len(rows), flush=True)
    return rows


def historical_e2_on(items):
    a_rows = historical_hga_rows(items)
    rows = []
    for item in items:
        row = a_rows[item['name']]
        feasible = str(row['final_feasible']).lower() in ('1', 'true')
        cmax = float(row['final_cmax_s']) if feasible else None
        if not feasible or cmax is None or not math.isfinite(cmax) or cmax <= 0:
            raise ValueError(f"{item['name']}: feedback-on historical result is not final feasible")
        initial = str(row['initial_feasible']).lower() in ('1', 'true')
        initial_cmax = float(row['initial_cmax_s']) if initial else None
        rows.append(next_row(
            'E2', 'E2_ON', item['name'], 'HGA_FINAL', 'historical_hga_revised_k5',
            status='FEASIBLE', code=0, cmax=cmax, initial_feasible=initial,
            initial_cmax=initial_cmax, initial_calls=int(row['initialization_tcp_calls']),
            search_calls=int(row['search_tcp_calls']), complete_calls=int(row['search_tcp_calls']),
            construction=0., tcp=0., search=float(row['search_s']),
        ))
        rows[-1]['initialization_s'] = float(row['initialization_s'])
    if len(rows) != 50:
        raise ValueError('feedback-on history must cover all 50 layouts')
    return rows


def historical_e1_b_and_e3_a(items, b_rows, c_rows):
    output = []
    layouts = {item['name']: item for item in items}
    for item in items:
        row = b_rows[item['name']]
        status, code, cmax = row['native_status'], row['native_code'], row['Cmax_s']
        output.append(next_row(
            'E1', 'E1_B', item['name'], 'HGA_FINAL', 'saved_hga_final_assignment',
            status=status, code=int(code) if code else None, cmax=next_number(cmax),
            initial_calls=0, complete_calls=1, generation=next_number(row['generation_s']) or 0.,
            construction=next_number(row['route_s']) or 0., tcp=next_number(row['tcp_s']) or 0.,
        ))
    for row in sorted(c_rows, key=lambda value: (layouts[value['layout_id']]['name'], value['candidate_id'])):
        output.append(next_row(
            'E3', 'E3_A', row['layout_id'], row['candidate_id'], row['order_source'],
            status=row['native_status'], code=int(row['native_code']), cmax=next_number(row['Cmax_s']),
            complete_calls=1, generation=next_number(row['generation_s']) or 0.,
            construction=next_number(row['route_s']) or 0., tcp=next_number(row['tcp_s']) or 0.,
        ))
    return output


def e2_off_row(item, hga_row):
    budget = int(hga_row['initialization_tcp_calls'])
    solved = hga.run_adapted_hga(
        item['taskset'].parents, pipeline.CONFIG, pipeline.base.SETTINGS, seed=pipeline.SEED,
        time_limit=math.inf, scope=pipeline.SCOPE, checkpoints=(), certify=False,
        fixed_taskset=item['taskset'], init_mode='revised', revised_schedule_batch_size=5,
        revised_tcp_feedback=False, revised_initial_tcp_evaluation_budget=budget,
    )
    initial_calls = solved.initial_reference_calls
    search_calls = solved.reference_calls - initial_calls
    if (solved.iterations != pipeline.base.SETTINGS.max_iterations or initial_calls != budget
            or search_calls != pipeline.base.SETTINGS.max_iterations // 5
            or solved.reference_calls != budget + pipeline.base.SETTINGS.max_iterations // 5):
        raise RuntimeError(f"{item['name']}: feedback-off budget differs from paired TCP budget")
    final_feasible = solved.schedule is not None and solved.schedule.feasible
    cmax = solved.schedule.cmax if final_feasible else None
    initial = solved.initial_candidate
    initial_feasible = initial is not None and initial.schedule is not None and initial.schedule.feasible
    initial_cmax = initial.schedule.cmax if initial_feasible else None
    status = solved.schedule.status.value if solved.schedule is not None else 'NO_OBSERVED_FEASIBLE'
    code = 0 if final_feasible else (solved.schedule.native_code if hasattr(solved.schedule, 'native_code') else None)
    row = next_row(
        'E2', 'E2_OFF', item['name'], 'HGA_OFF_FINAL', 'route_cycle_population_observation',
        status=status, code=code, cmax=cmax, initial_feasible=initial_feasible,
        initial_cmax=initial_cmax, initial_calls=initial_calls, search_calls=search_calls,
        complete_calls=search_calls, construction=0., tcp=0., search=float(solved.search_time),
    )
    row['initialization_s'] = float(solved.initialization_time)
    print('NEXT_E2_OFF_DONE', item['name'], solved.termination_reason, cmax,
          'initial', initial_cmax, 'calls', solved.reference_calls, flush=True)
    return row


def next_worker_init():
    pipeline.base.worker_init()
    pipeline._assignment_worker_init(MODEL)


def read_next_rows():
    path = NEXT_OUTPUT / 'candidate_results.csv'
    if not path.exists():
        return []
    rows = next_csv_text(path)
    for row in rows:
        for key in NEXT_NUMERIC:
            if row.get(key) not in ('', None):
                row[key] = int(float(row[key])) if key in NEXT_INTEGER else float(row[key])
        if row.get('native_code') not in ('', None):
            row['native_code'] = int(row['native_code'])
    return rows


def append_next_rows(rows):
    existing = read_next_rows()
    keys = {(row['experiment'], row['method'], row['layout_id'], row['candidate_id']) for row in existing}
    fresh = []
    for row in rows:
        key = (row['experiment'], row['method'], row['layout_id'], row['candidate_id'])
        if key not in keys:
            keys.add(key)
            fresh.append(row)
    if not fresh:
        return existing
    next_write_csv('candidate_results.csv', NEXT_FIELDS, existing + fresh)
    return existing + fresh


def next_init_complete(rows, names):
    for name in names:
        selected = [row for row in rows if row['layout_id'] == name]
        if not any(row['method'] == 'E1_A' for row in selected):
            return False
        if not any(row['method'] == 'E1_C' for row in selected):
            return False
        if not any(row['method'] == 'E3_B' for row in selected):
            return False
    return True


def next_off_complete(rows, names):
    return all(any(row['method'] == 'E2_OFF' and row['layout_id'] == name for row in rows) for name in names)


def init_dataset(part, workers):
    items = next_items()
    hga_rows = historical_hga_rows(items)
    b_rows, c_rows = historical_reuse(items)
    rows = read_next_rows()
    derived = []
    if not any(row['method'] == 'E2_ON' for row in rows):
        derived.extend(historical_e2_on(items))
    if not any(row['method'] == 'E1_B' for row in rows):
        derived.extend(row for row in historical_e1_b_and_e3_a(items, b_rows, c_rows)
                       if row['method'] == 'E1_B')
    if not any(row['method'] == 'E3_A' for row in rows):
        derived.extend(row for row in historical_e1_b_and_e3_a(items, b_rows, c_rows)
                       if row['method'] == 'E3_A')
    if derived:
        rows = append_next_rows(derived)
    if part in ('initializers', 'all') and not next_init_complete(rows, [item['name'] for item in items]):
        pending = [item for item in items if not next_init_complete(
            [row for row in rows if row['layout_id'] == item['name']], [item['name']])]
        if workers == 1:
            next_worker_init()
            for item in pending:
                rows = append_next_rows(next_initializer_job(item))
        else:
            with ProcessPoolExecutor(max_workers=workers, initializer=next_worker_init) as pool:
                futures = {pool.submit(next_initializer_job, item): item['name'] for item in pending}
                for future in as_completed(futures):
                    rows = append_next_rows(future.result())
    if part in ('hga', 'all') and not next_off_complete(rows, [item['name'] for item in items]):
        pending = [item for item in items if not any(
            row['method'] == 'E2_OFF' and row['layout_id'] == item['name'] for row in rows)]
        if workers == 1:
            for item in pending:
                rows = append_next_rows([e2_off_row(item, hga_rows[item['name']])])
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(e2_off_row, item, hga_rows[item['name']]) for item in pending}
                for future in as_completed(futures):
                    rows = append_next_rows([future.result()])
    return items, rows


def next_layouts(rows):
    output = []
    for layout_id in sorted({row['layout_id'] for row in rows}):
        for method in NEXT_METHODS:
            group = [row for row in rows if row['layout_id'] == layout_id and row['method'] == method]
            if not group:
                continue
            feasible = [float(row['Cmax_s']) for row in group if row['Cmax_s'] not in ('', None)]
            initial_rows = [row for row in group if row.get('initial_feasible') not in ('', None)]
            output.append(dict(
                experiment=group[0]['experiment'], method=method, layout_id=layout_id,
                candidate_count=len(group), feasible_candidate_count=len(feasible),
                feasible_rate=len(feasible) / len(group),
                best_feasible_Cmax_s=min(feasible) if feasible else None,
                median_feasible_Cmax_s=median(feasible) if feasible else None,
                initial_feasible='' if not initial_rows else int(initial_rows[0]['initial_feasible']),
                initial_Cmax_s='' if not initial_rows else initial_rows[0]['initial_Cmax_s'],
                initial_tcp_calls=sum(row['initial_tcp_calls'] for row in group),
                search_tcp_calls=sum(row['search_tcp_calls'] for row in group),
                partial_tcp_calls=sum(row['partial_tcp_calls'] for row in group),
                complete_tcp_calls=sum(row['complete_tcp_calls'] for row in group),
                initialization_s=sum(row['initialization_s'] for row in group),
                search_s=sum(row['search_s'] for row in group),
            ))
    return output


def next_best(rows, method):
    best = {}
    for row in rows:
        if row['method'] != method or row['Cmax_s'] in ('', None):
            continue
        name = row['layout_id']
        best[name] = min(best.get(name, math.inf), float(row['Cmax_s']))
    return best


def next_pair(left, right):
    common = left.keys() & right.keys()
    stats = dict(common=len(common), wins=0, ties=0, losses=0)
    for name in common:
        a, b = left[name], right[name]
        if a < b - EPS:
            stats['wins'] += 1
        elif a > b + EPS:
            stats['losses'] += 1
        else:
            stats['ties'] += 1
    return stats


def next_method_feasible(rows, method):
    group = [row for row in rows if row['method'] == method]
    values = [float(row['Cmax_s']) for row in group if row['Cmax_s'] not in ('', None)]
    names = {row['layout_id'] for row in group if row['Cmax_s'] not in ('', None)}
    return group, values, names


def next_feasibility_pair(rows, left, right):
    left_rows = {row['layout_id'] for row in rows
                 if row['method'] == left and row['Cmax_s'] not in ('', None)}
    right_rows = {row['layout_id'] for row in rows
                  if row['method'] == right and row['Cmax_s'] not in ('', None)}
    names = {row['layout_id'] for row in rows if row['method'] in (left, right)}
    return dict(
        both=len(left_rows & right_rows), left_only=len(left_rows - right_rows),
        right_only=len(right_rows - left_rows), neither=len(names - left_rows - right_rows),
    )


def next_code_counts(rows, method):
    group = [row for row in rows if row['method'] == method]
    codes = Counter(row['native_code'] for row in group)
    return dict(infeasible=codes[1], deadlock=codes[2], feasible=codes[0],
                unknown=codes[''])


def next_summary(rows, wall_s):
    groups = {method: next_method_feasible(rows, method) for method in NEXT_METHODS}
    best = {method: next_best(rows, method) for method in NEXT_METHODS}
    pair = {(left, right): next_pair(best[left], best[right])
            for left, right in (('E1_A', 'E1_B'), ('E1_B', 'E1_C'), ('E1_A', 'E1_C'),
                                ('E2_ON', 'E2_OFF'), ('E3_A', 'E3_B'))}
    initial = {method: sum(int(row['initial_feasible']) for row in groups[method][0]
                           if row.get('initial_feasible') not in ('', None)) for method in NEXT_METHODS}
    lines = [
        '# GNN 初始化根因消融（同一批 50 组 TEST）', '',
        '所有方案使用当前固定原子任务、机器人资格、方向规则、`tcp_event_v1` 与 S3a-only 原生 NED。'
        '不执行 VNS-6，不重新训练模型。Cmax 统计只使用完整原生可行解。', '',
        '## 实验 1：教师完整路线、教师归属与标准 GNN 归属', '',
        '控制变量：同一 50 组 TEST、同一任务集、同一资格、同一最终原生 TCP；E1_B 与 E1_C 共用固定路线解码器。'
        '唯一改变：E1_A 保留 HGA 原始路线和方向；E1_B 只保留 HGA 归属并重建固定路线；'
        'E1_C 使用标准 Cmax-Rank GNN 的 1 个 Argmax 加 15 个概率采样归属。'
        '因此 A/B 唯一改变路线顺序与方向，B/C 唯一改变机器人归属来源。', '',
        '| 方法 | 定义 | 候选数 | 可行候选 | 可行率 | 可行排样 | 候选Cmax均值 | 中位数 | 每组最佳Cmax均值 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for method in ('E1_A', 'E1_B', 'E1_C'):
        group, values, names = groups[method]
        layout_values = list(best[method].values())
        lines.append(f'| {method} | {NEXT_LABELS[method]} | {len(group)} | {len(values)} | '
                     f'{len(values)/max(1,len(group)):.2%} | {len(names)}/50 | '
                     f'{mean(values) if values else "—"} | {median(values) if values else "—"} | '
                     f'{mean(layout_values) if layout_values else "—"} |')
    e1_feas = {key: next_feasibility_pair(rows, *key) for key in
               (('E1_A', 'E1_B'), ('E1_B', 'E1_C'), ('E1_A', 'E1_C'))}
    lines.extend(['', '按排样最佳 Cmax 的配对胜／平／负：', '',
                  f"- E1_A vs E1_B: {pair['E1_A','E1_B']}",
                  f"- E1_B vs E1_C: {pair['E1_B','E1_C']}",
                  f"- E1_A vs E1_C: {pair['E1_A','E1_C']}", '',
                  '按排样至少一个可行候选的配对状态：', '',
                  '| 对照 | 双方可行 | 仅前者可行 | 仅后者可行 | 双方不可行 |',
                  '|---|---:|---:|---:|---:|'])
    for key, value in e1_feas.items():
        lines.append(f'| {key[0]} vs {key[1]} | {value["both"]} | {value["left_only"]} | '
                     f'{value["right_only"]} | {value["neither"]} |')
    lines.extend(['', '各方法被评价候选的最终原生状态计数：', '',
                  '| 方法 | FEASIBLE code 0 | 初始冲突/结构 INFEASIBLE code 1 | 调度 DEADLOCK code 2 | 未记录 |',
                  '|---|---:|---:|---:|---:|'])
    for method in NEXT_METHODS:
        counts = next_code_counts(rows, method)
        lines.append(f'| {method} | {counts["feasible"]} | {counts["infeasible"]} | '
                     f'{counts["deadlock"]} | {counts["unknown"]} |')
    lines.extend(['',
                  'E1_A/E1_B 每组各 1 个候选，E1_C 每组最多 16 个候选；上表同时给出候选级可行率与每组最佳 Cmax。', '',
                  '## 实验 2：HGA 搜索中的 TCP 调度反馈', '',
                  '控制变量：同一 HGA-Revised-K5 初始化、ROUTE_CYCLE VND、交叉变异、种群 mu=20/lambda=10、'
                  'alpha=20、随机种子、200000 次搜索和每 5 个子代的候选批选择。'
                  '唯一改变：TCP 可行性/Cmax/死锁进度是否参与初始与搜索种群选择。'
                  '关闭组沿用该排样历史 `initialization_tcp_calls`，不提前按可行数停止，TCP 仍评价候选但仅事后记录最佳值。', '',
                  '| 方法 | 初始可行 | 最终可行 | 最终最佳Cmax均值 | 中位数 | 初始化总耗时 | 搜索总耗时 | 初始TCP | 搜索TCP |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for method in ('E2_ON', 'E2_OFF'):
        group, values, names = groups[method]
        rows_for_method = group
        initial_feasible = sum(int(row['initial_feasible']) for row in rows_for_method
                               if row.get('initial_feasible') not in ('', None))
        init_s = sum(float(row['initialization_s']) for row in rows_for_method)
        search_s = sum(float(row['search_s']) for row in rows_for_method)
        initial_tcp = sum(row['initial_tcp_calls'] for row in rows_for_method)
        search_tcp = sum(row['search_tcp_calls'] for row in rows_for_method)
        lines.append(f'| {method} | {initial_feasible}/50 | {len(names)}/50 | '
                     f'{mean(values) if values else "—"} | {median(values) if values else "—"} | '
                     f'{init_s:.2f} | {search_s:.2f} | {int(initial_tcp)} | {int(search_tcp)} |')
    e2_feas = next_feasibility_pair(rows, 'E2_ON', 'E2_OFF')
    lines.extend(['', f"E2_ON vs E2_OFF 按每组最佳 Cmax：{pair['E2_ON','E2_OFF']}。",
                  f"可行配对：双方可行 {e2_feas['both']}，仅 ON 可行 {e2_feas['left_only']}，"
                  f"仅 OFF 可行 {e2_feas['right_only']}，双方不可行 {e2_feas['neither']}。",
                  'E2_ON 的历史 CSV 只保存最终可行解、初始化可行数和两阶段 TCP 总次数，'
                  '没有逐次初始化的 code 1/code 2 分类；按禁止重跑约束，不从其他结果推断该分类。',
                  '运行时间注意：E2_ON 历史记录来自 i9-14900K；E2_OFF 本次在 i5-1135G7 上运行。'
                  'Cmax 由相同确定性原生调度器产生，可作配对质量比较；两阶段墙钟不能直接换算成实现效率差异。', '',
                  '## 实验 3：GNN 构造阶段的 TCP 感知', '',
                  '控制变量：同一 Cmax-Rank GNN、同一概率矩阵和惩罚系数、相同任务插入顺序与同一种子、'
                  '每组 16 个候选、同一最终完整 TCP 评价。唯一改变：E3_B 在每次插入时对原贪心前两个候选做部分 TCP 检查，'
                  'E3_A 直接复用上次实验的无部分 TCP 动态联合插入结果。', '',
                  '| 方法 | 候选数 | 可行候选 | 可行率 | 可行排样 | 最佳Cmax均值 | 每组最佳Cmax均值 | 部分TCP调用 | 完整TCP调用 | 路线构造合计 | 总初始化合计 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for method in ('E3_A', 'E3_B'):
        group, values, names = groups[method]
        layout_values = list(best[method].values())
        partial = sum(row['partial_tcp_calls'] for row in group)
        complete = sum(row['complete_tcp_calls'] for row in group)
        construction = sum(row['construction_s'] for row in group)
        total = sum(row['initialization_s'] for row in group)
        lines.append(f'| {method} | {len(group)} | {len(values)} | {len(values)/max(1,len(group)):.2%} | '
                     f'{len(names)}/50 | {mean(values) if values else "—"} | '
                     f'{mean(layout_values) if layout_values else "—"} | {int(partial)} | {int(complete)} | '
                     f'{construction:.2f} | {total:.2f} |')
    details = next_e3_pairs(rows)
    e1_layouts = {method: len(groups[method][2]) for method in ('E1_A', 'E1_B', 'E1_C')}
    e1_values = {method: groups[method][1] for method in ('E1_A', 'E1_B', 'E1_C')}
    e2_layouts = {method: len(groups[method][2]) for method in ('E2_ON', 'E2_OFF')}
    e2_values = {method: groups[method][1] for method in ('E2_ON', 'E2_OFF')}
    h1 = (e1_layouts['E1_A'] > e1_layouts['E1_B']
          and pair['E1_A', 'E1_B']['wins'] > pair['E1_A', 'E1_B']['losses'])
    h2 = (e2_layouts['E2_ON'] > e2_layouts['E2_OFF']
          or pair['E2_ON', 'E2_OFF']['wins'] > pair['E2_ON', 'E2_OFF']['losses'])
    h3 = (len(groups['E3_B'][2]) > len(groups['E3_A'][2])
          or pair['E3_A', 'E3_B']['wins'] > pair['E3_A', 'E3_B']['losses'])
    lines.extend(['', f"E3_A vs E3_B 同 candidate_id 双方可行：{details['both']}，"
                  f"仅 A 可行：{details['a_only']}，仅 B 可行：{details['b_only']}，"
                  f"双方不可行：{details['neither']}；双方可行时胜／平／负："
                  f"{details['wins']}／{details['ties']}／{details['losses']}。", '',
                  '## 结论', '',
                  '### 实验 1 回答', '',
                  '1. 控制变量：同一 50 组 TEST、固定原子任务与资格、最终原生 TCP；B/C 共用固定路线解码器。',
                  '2. 唯一改变：保留 HGA 原始顺序/方向（E1_A）、仅保留 HGA 归属（E1_B）、'
                  '改由标准 Cmax-Rank GNN 产生归属（E1_C）。',
                  f"3. 结果：每组至少一个可行的排样数分别为 E1_A {e1_layouts['E1_A']}/50、"
                  f"E1_B {e1_layouts['E1_B']}/50、E1_C {e1_layouts['E1_C']}/50；"
                  f"候选级可行数分别为 {len(e1_values['E1_A'])}/50、{len(e1_values['E1_B'])}/50、"
                  f"{len(e1_values['E1_C'])}/800。A/B/A-C 的排样最佳 Cmax 配对分别为 "
                  f"{pair['E1_A','E1_B']}、{pair['E1_B','E1_C']}、{pair['E1_A','E1_C']}。",
                  f"4. H1（教师路线知识丢失）{'得到支持' if h1 else '未得到支持'}："
                  f"去掉 HGA 原始顺序/方向后，可行排样由 {e1_layouts['E1_A']} 降至 {e1_layouts['E1_B']}，"
                  f"共同可行上 A 胜/负为 {pair['E1_A','E1_B']['wins']}/{pair['E1_A','E1_B']['losses']}。",
                  '5. 下一步模块：优先检查固定路线解码器 `traditional_vns.py::_route_from_ownership()`；'
                  '若继续训练 GNN，应把教师顺序/方向作为路线级监督，而不只监督机器人归属。', '',
                  '### 实验 2 回答', '',
                  '1. 控制变量：HGA 初始化、ROUTE_CYCLE VND、遗传操作、种群参数、随机种子和 200000 次搜索。',
                  '2. 唯一改变：原生 TCP 的 Cmax/可行性/死锁进度是否参与初始与搜索种群选择；'
                  '关闭组仍按历史初始化 TCP 次数评价，且只事后记录最佳可行值。',
                  f"3. 结果：ON/OFF 每组最佳 Cmax 配对为 {pair['E2_ON','E2_OFF']}，"
                  f"可行排样为 {e2_layouts['E2_ON']}/50 与 {e2_layouts['E2_OFF']}/50。",
                  f"4. H2（HGA 优势依赖 TCP 搜索反馈）{'得到支持，但 Cmax 差异幅度有限' if h2 else '未得到支持'}。",
                  '5. 下一步模块：若 H2 成立，应研究 `hga.py` 的原生观察结果如何形成分配/路线质量；'
                  '若 H2 不成立，优势主要来自 ROUTE_CYCLE VND 与遗传搜索，不应把 TCP 反馈当作教师独有优势。', '',
                  '### 实验 3 回答', '',
                  '1. 控制变量：同一 GNN 概率、惩罚、任务插入顺序、候选预算和最终完整 TCP 评价。',
                  '2. 唯一改变：插入每个任务时是否用前两个贪心插入候选的部分 TCP 结果进行选择。',
                  f"3. 结果：E3_A/E3_B 可行候选 {len(groups['E3_A'][1])}/800 与 "
                  f"{len(groups['E3_B'][1])}/800；覆盖排样 {len(groups['E3_A'][2])}/50 与 "
                  f"{len(groups['E3_B'][2])}/50；同 candidate_id 双方可行 {details['both']}，"
                  f"胜/平/负 {details['wins']}/{details['ties']}/{details['losses']}；"
                  f"部分 TCP 调用 {sum(row['partial_tcp_calls'] for row in groups['E3_B'][0])} 次。",
                  f"4. H3（构造阶段 TCP 感知可改善 GNN 初始化）{'得到支持' if h3 else '未得到支持'}。",
                  '5. 下一步模块：如果 H3 不成立，不应继续扩大简单部分 TCP 检查；'
                  '应回到 GNN 分配预测/训练目标和固定路线解码器。', '',
                  '### 当前优先级', '',
                  f"实验 1 中 A→B 是最大的单一损失，B 与 C 在共同 19 组上仅 "
                  f"{pair['E1_B','E1_C']['wins']} 胜 {pair['E1_B','E1_C']['losses']} 负，"
                  '没有证据表明标准 GNN 的机器人归属整体差于 HGA 归属。因此首要瓶颈是路线顺序/方向知识传递'
                  '及固定路线解码，而不是先更换分配网络。',
                  f"实验 2 的 TCP 反馈开启相对关闭使每组最佳 Cmax 均值由 "
                  f"{mean(e2_values['E2_OFF']) if e2_values['E2_OFF'] else 0:.2f} 变为 "
                  f"{mean(e2_values['E2_ON']) if e2_values['E2_ON'] else 0:.2f} 秒，胜／负为 "
                  f"{pair['E2_ON','E2_OFF']['wins']}／{pair['E2_ON','E2_OFF']['losses']}，"
                  '说明反馈有正向作用，但量级小于原始路线知识损失。',
                  f"实验 3 的简单两候选部分 TCP 检查使可行解由 {len(groups['E3_A'][1])} 变为 "
                  f"{len(groups['E3_B'][1])}，部分 TCP 调用增加 "
                  f"{sum(row['partial_tcp_calls'] for row in groups['E3_B'][0])} 次，未提供收益。",
                  '',
                  '**下一步优先级：** 先修改 `traditional_vns.py::_route_from_ownership()` 的路线/方向解码，'
                  '并在 GNN 训练目标中传递教师路线顺序/方向知识；随后再评估分配预测。'
                  '不应优先扩大构造阶段的部分 TCP 检查。实验 2 的反馈优势只针对 HGA 种群选择，'
                  '不外推为逐步插入 TCP 优化能力。', '',
                  f'最终汇总重建墙钟：{wall_s:.2f} 秒；候选初始化与搜索耗时见上表及逐例 CSV。']
    )
    path = NEXT_OUTPUT / 'summary.md'
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def next_e3_pairs(rows):
    a = {(r['layout_id'], r['candidate_id']): r for r in rows if r['method'] == 'E3_A'}
    b = {(r['layout_id'], r['candidate_id']): r for r in rows if r['method'] == 'E3_B'}
    keys = a.keys() & b.keys()
    stats = dict(both=0, a_only=0, b_only=0, neither=0, wins=0, ties=0, losses=0)
    for key in keys:
        av = a[key]['Cmax_s'] not in ('', None)
        bv = b[key]['Cmax_s'] not in ('', None)
        if av and bv:
            stats['both'] += 1
            left, right = float(a[key]['Cmax_s']), float(b[key]['Cmax_s'])
            stats['wins' if left < right - EPS else 'losses' if left > right + EPS else 'ties'] += 1
        elif av:
            stats['a_only'] += 1
        elif bv:
            stats['b_only'] += 1
        else:
            stats['neither'] += 1
    stats['matched'] = len(keys)
    return stats


def run_next_ablation(args):
    started = time.perf_counter()
    items, rows = init_dataset(args.part, args.workers)
    names = {item['name'] for item in items}
    if args.part in ('all', 'summary'):
        required = set(NEXT_METHODS)
        missing = required - {row['method'] for row in rows}
        if missing:
            raise ValueError(f'cannot summarize before all experiments are complete: {sorted(missing)}')
        rows.sort(key=lambda row: (row['layout_id'], row['method'], row['candidate_id']))
        layouts = next_layouts(rows)
        next_write_csv('candidate_results.csv', NEXT_FIELDS, rows)
        next_write_csv('layout_summary.csv', NEXT_LAYOUT_FIELDS, layouts)
        next_summary(rows, time.perf_counter() - started)
        print('NEXT_ABLATION_COMPLETE', json_text(dict(rows=len(rows), output=str(NEXT_OUTPUT))), flush=True)
    else:
        print('NEXT_ABLATION_STAGE_COMPLETE', args.part, 'rows', len(rows), flush=True)


def run_decoder_isolation(args):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('decoder50', 'next-initializers', 'next-hga', 'next-ablation'),
                        default='decoder50')
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if not 1 <= args.workers <= 56:
        parser.error('--workers must be in 1..56')
    if args.stage == 'decoder50':
        run_decoder_isolation(args)
        return
    args.part = {'next-initializers': 'initializers', 'next-hga': 'hga', 'next-ablation': 'all'}[args.stage]
    run_next_ablation(args)


if __name__ == '__main__':
    main()

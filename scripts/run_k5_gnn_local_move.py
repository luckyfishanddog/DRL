"""Learn fixed-owner local move values from true TCP outcomes."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict
import json
import math
import sqlite3
from statistics import mean
import time
import zlib

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison
import run_k5_cmaxrank_hybrid_fixed_route_vns as hybrid
import run_k5_cmaxrank_fixed_ownership_route_vns as previous
import run_k5_tcp_cmax_graph_route as route_experiment
import run_wag_vns_s3a_validation as wag

import numpy as np
import torch
from torch.nn import functional as F

from mrta_search.gnn_vns_br import FeatureConfig, FixedWorkspace
from mrta_search.local_move_gnn import (
    FEASIBLE, LABEL_BUDGET, SEARCH_BUDGET, TIMES, LocalMoveGNN, Move, Start,
    candidates, evaluate_move, label_selection, move_batch, predict_moves, surrogate_order,
)


NAME = 'gnn_init_vns_k5_local_move_gnn'
OUTPUT = pipeline.ROOT / 'experiments' / NAME
DATABASE = OUTPUT / 'action_labels.sqlite'
MODEL = pipeline.ROOT / 'models/tcp_event_v1' / NAME / 'local_move_gnn.pt'
METHOD = 'Cmax-Rank + Hybrid + LocalMoveGNN'
PILOT_TRAIN, PILOT_HELD = 200, 50
EPOCHS, BATCH = 8, 16
LEARNING_RATE, GRAD_CLIP = 3.e-4, 5.
FEASIBILITY_TOLERANCE = .05  # Pilot tolerance for the feasible fraction among selected candidates.
EPS = 1.e-8
INITIAL_FIELDS = (*previous.COMMON, 'status', 'initial_feasible', 'initial_cmax_s', 'before_local_cmax_s',
                  'initialization_s', 'saved_front_s', 'local_s', 'local_candidates', 'selected_actions',
                  'local_tcp_evaluations', 'saved_front_tcp', 'total_tcp_evaluations', 'best_ownership',
                  'routes', 'directions', 'timeline', 'prediction_metrics', 'runtime_environment')


def workspace(item, normalization):
    return FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=normalization)


def label_worker():
    global _ASSIGNMENT
    route_experiment.configure_threads()
    _ASSIGNMENT = route_experiment.frozen_assignment()


def label_job(item):
    started = time.perf_counter()
    w = workspace(item, _ASSIGNMENT.normalization)
    base, starts, _, _ = hybrid.prepare_hybrid_starts(w, item, _ASSIGNMENT)
    front = w.evaluations
    records = []
    for index, _, state, seed in starts:
        start = Start.evaluated(state)
        moves = candidates(w, start, seed)
        labels = []
        for i in label_selection(moves, seed):
            move = moves[i]
            after, delta = evaluate_move(w, start, move)
            labels.append([move.record(), after.status.value, delta])
        records.append(dict(index=index, seed=seed, start=start.record(), labels=labels, pool=len(moves)))
    if front > 80 or w.evaluations - front > len(starts) * LABEL_BUDGET:
        raise RuntimeError('native training label budget exceeded')
    return dict(layout_id=item['name'], geometry_seed=item['geometry_seed'], base=base.value if base.feasible else None,
                starts=records, front_tcp=front, label_tcp=w.evaluations - front,
                seconds=time.perf_counter() - started)


def open_database():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE)
    pages, = connection.execute('PRAGMA page_size').fetchone()
    connection.execute(f'PRAGMA max_page_count = {(pipeline.LIMIT - 1) // pages}')
    for table in ('labels', 'pilot'):
        connection.execute(f'CREATE TABLE IF NOT EXISTS {table} '
                           '(layout_id TEXT PRIMARY KEY, geometry_seed INTEGER NOT NULL, data BLOB NOT NULL)')
    return connection


def cached_rows(db, table, items):
    if db is None:
        return {}
    seeds = {item['name']: item['geometry_seed'] for item in items}
    rows = {}
    for name, seed, blob in db.execute(f'SELECT layout_id, geometry_seed, data FROM {table}'):
        if name in seeds:
            if seeds[name] != seed:
                raise ValueError(f'{name}: experiment data come from a different geometry seed')
            rows[name] = json.loads(zlib.decompress(blob))
    return rows


def save_record(db, table, row):
    if db is not None:
        data = zlib.compress(pipeline.experiment.json_text(row).encode('utf-8'))
        with db:
            db.execute(f'INSERT INTO {table} VALUES (?, ?, ?)', (row['layout_id'], row['geometry_seed'], data))


def collect_labels(db, items, workers):
    rows = cached_rows(db, 'labels', items)
    pending = [item for item in items if item['name'] not in rows]

    def save(row):
        save_record(db, 'labels', row)
        rows[row['layout_id']] = row
        if len(rows) % 10 == 0 or len(rows) == len(items) or len(items) < 10:
            print('LOCAL_LABELS', len(rows), '/', len(items), row['layout_id'], 'native', row['front_tcp'],
                  '+', row['label_tcp'], 'seconds', round(row['seconds'], 2), flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, label_worker, label_job, save)
    return rows


def prepare_job(job):
    item, saved, normalization = job
    w = workspace(item, normalization)
    examples = []
    for family in saved['starts']:
        if family['labels']:
            moves, statuses, gains = zip(*family['labels'])
            examples.append((move_batch(w, Start.from_record(family['start']), [Move.from_record(m) for m in moves]),
                             np.array([status == FEASIBLE for status in statuses], dtype=np.float32),
                             np.array([d if d is not None else 0. for d in gains], dtype=np.float32)))
    return item['name'], examples


def data_split(rows, training, held, normalization, workers):
    prepared = {}

    def collect(result):
        name, examples = result
        prepared[name] = examples
        if len(prepared) % 100 == 0:
            print('LOCAL_GRAPH_FEATURES', len(prepared), '/', len(rows), flush=True)

    jobs = [(item, rows[item['name']], normalization) for item in training + held]
    pipeline._run_assignment_jobs(jobs, set(), workers, route_experiment.configure_threads, prepare_job, collect)
    return tuple([example for item in split for example in prepared[item['name']]] for split in (training, held))


def model_loss(model, example, scale):
    batch, labels, gains = example
    feasible = torch.from_numpy(labels)
    logit, prediction = model(batch)
    bce = F.binary_cross_entropy_with_logits(logit, feasible)
    mask = feasible.bool()
    regression = F.smooth_l1_loss(prediction[mask], torch.from_numpy(gains)[mask] / scale) if mask.any() else bce.new_zeros(())
    return bce + regression


def fit_model(rows, training, held, normalization, workers, *, epochs=EPOCHS):
    route_experiment.configure_threads()
    train, selection = data_split(rows, training, held, normalization, workers)
    if not train or not selection:
        raise ValueError('no labelled moves in TRAIN or held')
    gains = np.concatenate([y[feasible.astype(bool)] for _, feasible, y in train])
    if not len(gains):
        raise ValueError('TRAIN contains no feasible local move to fit TCP gain')
    scale = max(1., float(np.sqrt(np.mean(np.square(gains.astype(np.float64))))))
    torch.manual_seed(pipeline.TRAINING_SEED)
    model = LocalMoveGNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best, best_loss, history = None, math.inf, []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        order = np.random.default_rng(pipeline.TRAINING_SEED + epoch).permutation(len(train))
        loss_sum = 0.
        for i in range(0, len(order), BATCH):
            optimizer.zero_grad(set_to_none=True)
            block = order[i:i + BATCH]
            for index in block:
                loss = model_loss(model, train[index], scale)
                loss_sum += float(loss.detach())
                (loss / len(block)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            held_loss = mean(float(model_loss(model, example, scale)) for example in selection)
        if held_loss < best_loss:
            best_loss = held_loss
            best = {name: parameter.detach().clone() for name, parameter in model.state_dict().items()}
        history.append(dict(epoch=epoch, train=loss_sum / len(train), held=held_loss,
                            seconds=time.perf_counter() - started))
        print('LOCAL_EPOCH', json.dumps(history[-1]), flush=True)
    return dict(state_dict=best, scale=scale, history=history, normalization=asdict(normalization),
                selected_epoch=min(history, key=lambda e: e['held'])['epoch'],
                training_layouts=len(training), held_layouts=len(held))


def score_worker(weights, normalization, scale):
    route_experiment.configure_threads()
    global _MODEL, _NORM, _GAIN_SCALE
    _NORM, _GAIN_SCALE = FeatureConfig(**normalization), scale
    _MODEL = LocalMoveGNN().eval()
    _MODEL.load_state_dict({name: torch.from_numpy(value) for name, value in weights.items()})


def scorer_args(fit):
    return ({name: value.detach().numpy() for name, value in fit['state_dict'].items()},
            fit['normalization'], fit['scale'])


def model_order(probability, prediction):
    return np.argsort(-probability * prediction, kind='stable')[:SEARCH_BUDGET]


def prediction_metrics(probability, prediction, deltas, surrogate):
    indices = sorted(deltas)
    feasible = np.array([deltas[i] is not None for i in indices])
    stats = Counter(observed=len(indices), feasible_labels=int(feasible.sum()), brier_sum=float(
        np.square(probability[indices] - feasible).sum()))
    valid = np.asarray(indices, dtype=np.int64)[feasible]
    if len(valid):
        actual = np.array([deltas[i] for i in valid])
        error = prediction[valid] - actual
        stats.update(abs_sum=float(np.abs(error).sum()), bias_sum=float(error.sum()),
                     positive_labels=int((actual > EPS).sum()))
        a, b = np.triu_indices(len(valid), 1)
        gap = actual[a] - actual[b]
        mask = np.abs(gap) > EPS
        stats.update(pairs=int(mask.sum()), gnn_correct=float(
            (np.sign(prediction[valid[a]] - prediction[valid[b]])[mask] * np.sign(gap[mask]) * .5 + .5).sum()),
            surrogate_correct=float((np.sign(surrogate[valid[b]] - surrogate[valid[a]])[mask]
                                     * np.sign(gap[mask]) * .5 + .5).sum()))
    return stats


def pilot_job(job):
    started = time.perf_counter()
    item, saved = job
    w = workspace(item, _NORM)
    totals = Counter()
    layout_cmax = {name: math.inf for name in ('surrogate', 'gnn', 'observed_oracle')}
    for family in saved['starts']:
        start = Start.from_record(family['start'])
        if not start.feasible:
            continue
        moves = candidates(w, start, family['seed'])
        for name in layout_cmax:
            layout_cmax[name] = min(layout_cmax[name], start.cmax)
        if not moves:
            continue
        probability, prediction = predict_moves(w, start, moves, _MODEL, _GAIN_SCALE)
        chosen = dict(surrogate=surrogate_order(moves)[:SEARCH_BUDGET], gnn=model_order(probability, prediction))
        known = {Move.from_record(move).identity(): delta for move, _, delta in family['labels']}
        deltas = {i: known[move.identity()] for i, move in enumerate(moves) if move.identity() in known}
        before = w.evaluations
        totals['pool'] += len(moves)
        totals['starts'] += 1
        for name, indices in chosen.items():
            for i in indices:
                if i not in deltas:
                    _, deltas[i] = evaluate_move(w, start, moves[i])
            actual = [deltas[i] for i in indices if deltas[i] is not None]
            gain = max([0., *actual])
            totals.update({f'{name}_selected': len(indices), f'{name}_feasible': len(actual),
                           f'{name}_gain': gain, f'{name}_success': int(gain > EPS)})
            layout_cmax[name] = min(layout_cmax[name], start.cmax - gain)
        oracle = max([0., *(d for d in deltas.values() if d is not None)])
        layout_cmax['observed_oracle'] = min(layout_cmax['observed_oracle'], start.cmax - oracle)
        totals['oracle_gain'] += oracle
        totals['oracle_success'] += int(oracle > EPS)
        totals.update(prediction_metrics(probability, prediction, deltas, np.array([m.surrogate for m in moves])))
        if w.evaluations - before > 2 * SEARCH_BUDGET:
            raise RuntimeError('each pilot arm has a four-move native budget')
    return dict(layout_id=item['name'], geometry_seed=item['geometry_seed'], native_new=w.evaluations,
                cmax={name: x if math.isfinite(x) else None for name, x in layout_cmax.items()},
                before_cmax=saved['base'], metrics=dict(totals), seconds=time.perf_counter() - started)


def run_pilot_comparison(db, items, labels, fit, workers):
    rows = cached_rows(db, 'pilot', items)
    pending = [(item, labels[item['name']]) for item in items if item['name'] not in rows]

    def save(row):
        save_record(db, 'pilot', row)
        rows[row['layout_id']] = row
        print('LOCAL_PILOT_PAIR', len(rows), '/', len(items), row['layout_id'], row['cmax'], flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, score_worker, pilot_job, save, initargs=scorer_args(fit))
    return rows


def pilot_result(rows):
    paired, totals = [], Counter()
    for row in rows.values():
        totals.update(row['metrics'])
        totals['new_tcp'] += row['native_new']
        totals['pair_seconds'] += row.get('seconds', 0.)
        if row['cmax']['gnn'] is not None and row['cmax']['surrogate'] is not None:
            paired.append(row['cmax']['surrogate'] - row['cmax']['gnn'])
            totals['layout_oracle_gain'] += row['before_cmax'] - row['cmax']['observed_oracle']
            totals['layout_gnn_gain'] += row['before_cmax'] - row['cmax']['gnn']
            totals['layout_surrogate_gain'] += row['before_cmax'] - row['cmax']['surrogate']
    pair_mean = mean(paired) if paired else None
    drop = (totals['surrogate_feasible'] / totals['surrogate_selected'] - totals['gnn_feasible'] / totals['gnn_selected']
            if totals['surrogate_selected'] and totals['gnn_selected'] else None)
    passed = len(rows) == PILOT_HELD and pair_mean is not None and pair_mean > EPS and drop is not None and drop <= FEASIBILITY_TOLERANCE
    return dict(passed=passed, layouts=len(rows), paired=len(paired), mean_gain=pair_mean, feasibility_drop=drop,
                wins=sum(g > EPS for g in paired), ties=sum(abs(g) <= EPS for g in paired),
                losses=sum(g < -EPS for g in paired), totals=dict(totals))


def _historical_start_family(row):
    details = json.loads(row['candidate_details'])
    selected = sorted((family for family in details if 'selection_rank' in family), key=lambda d: d['selection_rank'])
    if len(details) != 16 or len(selected) != 4:
        raise ValueError('the saved hybrid run is missing the original 16 allocations or four local starts')
    starts = [(d['index'], d['owners'], route_experiment._hybrid_plan(d, d['start_pick']), d['local']['seed'])
              for d in selected]
    saved_front_tcp = sum(int(row[field]) for field in ('candidate_tcp_evaluations', 'strategy_tcp_evaluations',
                                                        'mixed_tcp_evaluations'))
    best = route_experiment._hybrid_plan(details[int(row['chosen_candidate_index'])], row['chosen_stage'])
    return dict(starts=starts, front_tcp=saved_front_tcp, historical=best,
                front_s=float(row['initialization_s']) - float(row['local_s']))


def validation_inputs(items):
    by_name = {item['name']: item for item in items}
    saved, baseline = {}, {}
    for name, row in route_experiment._historical_rows(hybrid.OUTPUT / 'initial_validation.csv', by_name):
        if (name in saved or int(row['seed']) != pipeline.SEED
                or row['evaluation_policy'] != pipeline.SCOPE.reference_scheduler_policy_id):
            raise ValueError(f'{name}: unexpected hybrid reference row')
        saved[name] = _historical_start_family(row)
        baseline[name] = route_experiment._quality(row, 'initial', timing='initialization_s')
    methods = {'混合固定归属': baseline, 'HGA-Revised-K5': comparison.read_hga(items),
               'WAG': {name: route_experiment._quality(row, 'initial', timing='initialization_s')
                       for name, row in wag.validation_records(items).items()}}
    if any(rows.keys() != by_name.keys() for rows in methods.values()):
        raise ValueError('expected all 500 matching saved hybrid, HGA and WAG rows')
    return saved, methods


def validation_job(job):
    item, saved = job
    w = workspace(item, _NORM)
    started = time.perf_counter()
    starts = []
    for index, owners, record, seed in saved['starts']:
        start = Start.archived(record, w.config)
        hybrid.validate_plan(w, owners, start.routes, start.bits)
        starts.append((index, start, seed))
    chosen, best, _ = max(starts, key=lambda entry: entry[1].score)
    before_cmax = best.cmax
    stats = Counter()
    pool_count, selected_count = 0, 0
    for index, start, seed in starts:
        moves = candidates(w, start, seed)
        pool_count += len(moves)
        if not moves:
            continue
        probability, prediction = predict_moves(w, start, moves, _MODEL, _GAIN_SCALE)
        selected = model_order(probability, prediction)
        deltas, local_best = {}, start
        before = w.evaluations
        for i in selected:
            after, delta = evaluate_move(w, start, moves[i])
            deltas[i] = delta
            if delta is not None and delta > EPS and after.value < local_best.cmax - EPS:
                local_best = Start.evaluated(after)
        if local_best.feasible and (not best.feasible or local_best.cmax < best.cmax - EPS):
            best, chosen = local_best, index
        if w.evaluations - before > SEARCH_BUDGET:
            raise RuntimeError('formal local TCP budget exceeded for a fixed allocation')
        stats.update(prediction_metrics(probability, prediction, deltas, np.array([m.surrogate for m in moves])))
        selected_count += len(selected)
    local_s = time.perf_counter() - started
    if w.evaluations > 16 or saved['front_tcp'] + w.evaluations > 96:
        raise RuntimeError('formal local TCP budget exceeded for a layout')
    timeline = None if best.timeline is None else dict(zip(TIMES, best.timeline.T.tolist()))
    return {**comparison.layout_key(item), 'method': METHOD, 'gat_layers': 3, 'seed': pipeline.SEED,
            'evaluation_policy': pipeline.SCOPE.reference_scheduler_policy_id,
            'status': best.status, 'initial_feasible': int(best.feasible), 'initial_cmax_s': best.cmax,
            'before_local_cmax_s': before_cmax, 'initialization_s': saved['front_s'] + local_s,
            'saved_front_s': saved['front_s'], 'local_s': local_s, 'local_candidates': pool_count,
            'selected_actions': selected_count, 'local_tcp_evaluations': w.evaluations,
            'saved_front_tcp': saved['front_tcp'], 'total_tcp_evaluations': saved['front_tcp'] + w.evaluations,
            'best_ownership': chosen, 'routes': pipeline.experiment.json_text([[w.numeric.ids[int(n)] for n in row]
                                                                             for row in best.routes]),
            'directions': pipeline.experiment.json_text([row.tolist() for row in best.bits]),
            'timeline': pipeline.experiment.json_text(timeline),
            'prediction_metrics': pipeline.experiment.json_text(dict(stats))}


def saved_csv(items, filename):
    by_name = {item['name']: item for item in items}
    rows = {}
    for name, row in route_experiment._historical_rows(OUTPUT / (filename + '.csv'), by_name):
        if (name in rows or row['method'] != METHOD or int(row['seed']) != pipeline.SEED
                or row['evaluation_policy'] != pipeline.SCOPE.reference_scheduler_policy_id):
            raise ValueError(f'{name}: unexpected row in {filename}')
        rows[name] = row
    return rows


def execute_validation(items, saved, fit, workers):
    name = 'initial_validation'
    rows = saved_csv(items, name)
    pending = [(item, saved[item['name']]) for item in items if item['name'] not in rows]
    environment = pipeline.base.resource_info(workers)
    environment['workers'] = min(pipeline.base.worker_count(environment), len(pending))

    def save(row):
        row['runtime_environment'] = pipeline.experiment.json_text(environment)
        pipeline.experiment.append_row(name, row, directory=OUTPUT, fieldnames=INITIAL_FIELDS)
        rows[row['layout_id']] = row
        print('LOCAL_VALIDATION', len(rows), '/500', row['layout_id'], row['initial_cmax_s'],
              'local TCP', row['local_tcp_evaluations'], flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, score_worker, validation_job, save, initargs=scorer_args(fit))
    return rows


def vns_gate(initial, hybrid_rows):
    rows = {name: route_experiment._quality(row, 'initial', timing='initialization_s') for name, row in initial.items()}
    paired = route_experiment.pairs(rows, hybrid_rows, 'initial')
    return (len(initial) == 500 and initial.keys() == hybrid_rows.keys()
            and sum(r['initial_feasible'] for r in rows.values()) >= sum(r['initial_feasible'] for r in hybrid_rows.values())
            and paired['all_wins'] > paired['all_losses'] and paired['mean_gap'] is not None and paired['mean_gap'] < 0
            and all(0 <= int(row['local_tcp_evaluations']) <= 16 and int(row['total_tcp_evaluations']) <= 96
                    for row in initial.values()))


def vns_job(job):
    return {**previous.final_job(job), 'method': METHOD}


def execute_vns(items, initial, workers):
    name = 'vns6_validation'
    rows = saved_csv(items, name)
    pending = [(item, initial[item['name']]) for item in items if item['name'] not in rows]
    environment = pipeline.base.resource_info(workers)
    environment['workers'] = min(pipeline.base.worker_count(environment), len(pending))

    def save(row):
        if row['error']:
            raise RuntimeError(f"{row['layout_id']}: {row['error']}")
        row['runtime_environment'] = pipeline.experiment.json_text(environment)
        pipeline.experiment.append_row(name, row, directory=OUTPUT, fieldnames=previous.FINAL_FIELDS)
        rows[row['layout_id']] = row
        print('LOCAL_VNS6', len(rows), '/500', row['layout_id'], row['final_cmax_s'], flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, route_experiment.configure_threads, vns_job, save)
    return rows


def final_references(items):
    by_name = {item['name']: item for item in items}
    rows = {name: route_experiment._quality(row, 'final', timing='total_s')
            for name, row in route_experiment._historical_rows(hybrid.OUTPUT / 'final_validation.csv', by_name)}
    hga = comparison.read_hga(items)
    if rows.keys() != by_name.keys() or hga.keys() != by_name.keys():
        raise ValueError('expected all 500 saved final hybrid and HGA rows')
    return {'混合固定归属 + VNS-6': rows, 'HGA-Revised-K5': hga}


def _pair_robot_times(initial, archived):
    absolute, changes, critical = [], [], []
    for name, row in initial.items():
        new = json.loads(row['timeline'])
        old = Start.archived(archived[name]['historical'], pipeline.CONFIG).timeline
        if new is not None and old is not None:
            after = np.asarray([new[k] for k in TIMES]).T
            absolute.append(after)
            changes.append(after - old)
            critical.append((after - old)[np.argmax(old[:, -1])])
    if not changes:
        return ['正式记录中尚无可配对的原生四机时间线。']
    lines = [f'共同可行 {len(changes)} 组，单位秒。每格是新方法的均值及配对差（新减旧）。', '',
             '| 机器人 | MOVE | 准备 | 焊接 | 后处理 | WAIT | 完工 |', '|---|---:|---:|---:|---:|---:|---:|']
    for r, (value, diff) in enumerate(zip(np.mean(absolute, axis=0), np.mean(changes, axis=0))):
        lines.append(f'| R{r} | ' + ' | '.join(f'{a:.2f} / {b:+.2f}' for a, b in zip(value, diff)) + ' |')
    delta = np.mean(critical, axis=0)
    lines += ['', f'以旧方案关键机器人配对，MOVE {delta[0]:+.2f}、准备 {delta[1]:+.2f}、焊接 {delta[2]:+.2f}、'
              f'后处理 {delta[3]:+.2f}、WAIT {delta[4]:+.2f}，完工时间 {delta[5]:+.2f} 秒。']
    return lines


def _fmt(value):
    return '—' if value is None else f'{value:.2f}'


def _average(value, count):
    return value / count if count else None


def _rate(value, count):
    return f'{100 * value / count:.2f}%' if count else '—'


def label_summary(rows):
    return dict(layouts=len(rows), front_tcp=sum(row['front_tcp'] for row in rows.values()),
                action_tcp=sum(row['label_tcp'] for row in rows.values()),
                labels=sum(len(group['labels']) for row in rows.values() for group in row['starts']),
                feasible_labels=sum(status == FEASIBLE for row in rows.values() for group in row['starts']
                                    for _, status, _ in group['labels']))


def _fit_lines(model, labels):
    return [f"训练 {model['training_layouts']} 组，留出 {model['held_layouts']} 组。"
            f"混合起点调用 TCP {labels['front_tcp']:,} 次，局部标签实际调用 {labels['action_tcp']:,} 次。"
            f"共 {labels['labels']:,} 条带状态的标签，其中 {labels['feasible_labels']:,} 条具有真实 ΔCmax。",
            f"固定训练 {len(model['history'])} 轮，以留出分类和回归损失选中第 {model['selected_epoch']} 轮。"
            f"改善量使用 TRAIN 可行标签的均方根 {model['scale']:.2f} 秒归一化。"]


def _prediction_lines(stats):
    count = stats.get('feasible_labels', 0)
    order = stats.get('pairs', 0)
    return [f"可行候选的 ΔCmax 预测 MAE {_fmt(_average(stats.get('abs_sum', 0.), count))} 秒，"
            f"平均预测偏差（预测减实际）{_fmt(_average(stats.get('bias_sum', 0.), count))} 秒。"
            f"同起点真实改善量不同的 {order:,} 对中，GNN 排序一致率 "
            f"{_rate(stats.get('gnn_correct', 0.), order)}，原代理 {_rate(stats.get('surrogate_correct', 0.), order)}。"
            f"可行性 Brier 分数 {_fmt(_average(stats.get('brier_sum', 0.), stats.get('observed', 0)))}。"]


def report(checkpoint, *, initial=None, archived=None, references=None, final=None, final_refs=None):
    model, pilot = checkpoint['pilot_fit'], checkpoint['pilot']
    stats = Counter(pilot['totals'])
    lines = ['# GNN 引导的固定归属 TCP 局部路线改进', '',
             '四个局部起点沿用三层 Cmax-Rank 的 16 个归属候选、A/B/C/D 和 M1–M4。每个起点使用现有 160 次邻域提案'
             '与方向翻转。GNN 同时读取有向端点图、原路线前后继和原生四机时间线。两个输出头分别学习原生可行性与可行路线的真实 ΔCmax。',
             '入选动作按原始基因调用 TCP。每个起点只接受可行且严格降低 Cmax 的动作，排名依据为预测可行概率乘以预测改善量。'
             '每组的局部验证预算为四个起点各 4 次。', '', '## 先导 200/50', '']
    lines.extend(_fit_lines(model, checkpoint['pilot_labels']))
    lines += ['', '| 排序 | 起点平均实际改善（秒） | 起点改善成功率 | 入选动作可行率 | 排样平均实际改善（秒） |',
              '|---|---:|---:|---:|---:|']
    for key, label in (('surrogate', '原代理'), ('gnn', 'LocalMoveGNN')):
        lines.append(f"| {label} | {_fmt(_average(stats[f'{key}_gain'], stats['starts']))} | "
                     f"{_rate(stats[f'{key}_success'], stats['starts'])} | "
                     f"{_rate(stats[f'{key}_feasible'], stats[f'{key}_selected'])} | "
                     f"{_fmt(_average(stats[f'layout_{key}_gain'], pilot['paired']))} |")
    lines += ['', f"同池 Top-4 比较共配对 {pilot['paired']}/{pilot['layouts']} 组，GNN 胜/平/负 "
              f"{pilot['wins']}/{pilot['ties']}/{pilot['losses']}，相对原代理的平均实际改善优势 "
              f"{_fmt(pilot['mean_gain'])} 秒。复用原生标签后额外调用 TCP {stats['new_tcp']:,} 次。"
              f"{stats['starts']} 个可评价起点共提供 {stats['pool']:,} 个原始候选。"]
    lines += [f"八轮优化与留出损失计算合计 {sum(row['seconds'] for row in model['history']):.2f} 秒。"
              f"Top-4 配对每组平均实测 {_fmt(_average(stats['pair_seconds'], pilot['layouts']))} 秒，"
              '首例包含即时编译。']
    lines.extend(_prediction_lines(stats))
    lines += [f"已评价候选并集在 {stats['oracle_success']}/{stats['starts']} 个起点包含改善动作，按该并集选优的排样平均改善为 "
              f"{_fmt(_average(stats['layout_oracle_gain'], pilot['paired']))} 秒。",
              '', f"先导扩大训练条件为 50 组中实际配对平均改善优势为正，且入选动作可行率降幅至多 "
              f"{FEASIBILITY_TOLERANCE * 100:.0f} 个百分点。判定为 **{'通过' if pilot['passed'] else '未通过'}**。"]
    if not pilot['passed']:
        if stats['oracle_success'] > max(stats['gnn_success'], stats['surrogate_success']):
            lines.append(f"失败发生在候选筛选。实测并集在 {stats['oracle_success']} 个起点有改善动作，"
                         f"GNN 的 Top-4 只在 {stats['gnn_success']} 个起点找到改善，原代理找到 {stats['surrogate_success']} 个。"
                         '整体可行候选排序一致率不足以说明高收益动作能进入 Top-4。固定预算内的结果支持定位到高收益动作筛选，'
                         '现有证据无法进一步区分图状态粒度、动作编码与回归目标对排序误差的贡献。')
        else:
            lines.append('已评价候选中的改善机会有限，先导覆盖的邻域收益不足以支持扩大训练。')
        lines.append('实验在先导阶段结束。')
    if 'formal' in checkpoint:
        lines += ['', '## 正式训练', '']
        lines.extend(_fit_lines(checkpoint['formal'], checkpoint['formal_labels']))
    if initial:
        lines += ['', '## 正式初始化', '']
        lines.extend(route_experiment._quality_table(initial, references, 'initial', 'initialization_s'))
        totals = Counter()
        for row in initial.values():
            totals.update(json.loads(row['prediction_metrics']))
        tcp = [int(row['local_tcp_evaluations']) for row in initial.values()]
        lines += ['', f"新局部阶段实际调用 TCP 共 {sum(tcp):,} 次，均值 {mean(tcp):.2f}，范围 {min(tcp)}–{max(tcp)} 次。"
                  f"局部阶段实测均时 {mean(float(r['local_s']) for r in initial.values()):.2f} 秒。"
                  '表中的新初始化用时等于保存的混合前段用时加本次局部实测用时。'
                  '四个起点的真实 MOVE、WAIT 和完工时间直接读取历史记录。固定任务的准备、后处理和焊接分量按原生恒定工序时长还原。']
        lines.extend(_prediction_lines(totals))
        lines += ['', '### 四机时间分解', '']
        lines.extend(_pair_robot_times(initial, archived))
        passed = vns_gate(initial, references['混合固定归属'])
        lines += ['', f"VNS-6 初始化门槛 **{'通过' if passed else '未通过'}**。"]
        if not passed:
            lines.append('正式初始化阶段结束。')
    if final:
        lines += ['', '## 原有 VNS-6', '']
        lines.extend(route_experiment._quality_table(final, final_refs, 'final', 'total_s'))
        lines += ['', f"每组保持 1,000 轮、每轮最多 24 个候选。搜索实际调用 TCP "
                  f"{sum(int(row['vns_evaluations']) for row in final.values()):,} 次。"]
    return '\n'.join(lines) + '\n'


def write_report(checkpoint, **kwargs):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(OUTPUT / 'summary.md', report(checkpoint, **kwargs))


def subset(items, count):
    ranked = sorted(items, key=lambda item: (item['atoms'], item['name']))
    return pipeline.experiment._midpoint_sample(ranked, count)


def pilot_stage(checkpoint, workers):
    if 'pilot' in checkpoint:
        return checkpoint
    training, held, normalization = route_experiment.training_split()
    training, held = subset(training, PILOT_TRAIN), subset(held, PILOT_HELD)
    with closing(open_database()) as db:
        labels = collect_labels(db, training + held, workers)
        if 'pilot_fit' not in checkpoint:
            checkpoint['pilot_labels'] = label_summary(labels)
            checkpoint['pilot_fit'] = fit_model(labels, training, held, normalization, workers)
            pipeline._save_assignment_checkpoint(MODEL, checkpoint)
        comparisons = run_pilot_comparison(db, held, labels, checkpoint['pilot_fit'], workers)
    checkpoint['pilot'] = pilot_result(comparisons)
    pipeline._save_assignment_checkpoint(MODEL, checkpoint)
    return checkpoint


def train_stage(checkpoint, workers):
    if 'formal' in checkpoint:
        return
    training, held, normalization = route_experiment.training_split()
    with closing(open_database()) as db:
        labels = collect_labels(db, training + held, workers)
        checkpoint['formal_labels'] = label_summary(labels)
    checkpoint['formal'] = fit_model(labels, training, held, normalization, workers)
    pipeline._save_assignment_checkpoint(MODEL, checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('pilot', 'train', 'validate', 'vns', 'summary', 'all'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error('--workers must be in 1..24')
    checkpoint = torch.load(MODEL, map_location='cpu', weights_only=True) if MODEL.exists() else {}
    if args.stage == 'pilot':
        checkpoint = pilot_stage(checkpoint, args.workers)
        if 'formal' not in checkpoint:
            write_report(checkpoint)
        print('LOCAL_PILOT_GATE', json.dumps(checkpoint['pilot']), flush=True)
        return
    if 'pilot' not in checkpoint:
        parser.error('run --stage pilot first')
    if not checkpoint['pilot']['passed']:
        write_report(checkpoint)
        print('LOCAL_PILOT_GATE false. Experiment stopped on held-TRAIN.', flush=True)
        return
    if args.stage in ('all', 'train'):
        train_stage(checkpoint, args.workers)
        if args.stage == 'train':
            if not (OUTPUT / 'initial_validation.csv').exists():
                write_report(checkpoint)
            return
    if 'formal' not in checkpoint and args.stage != 'summary':
        parser.error('finish --stage train or --stage all first')
    if 'formal' not in checkpoint:
        write_report(checkpoint)
        return

    items = pipeline.validation_inputs()
    archived, references = validation_inputs(items)
    initial = (execute_validation(items, archived, checkpoint['formal'], args.workers)
               if args.stage in ('validate', 'all') else saved_csv(items, 'initial_validation'))
    passed = vns_gate(initial, references['混合固定归属'])
    print('LOCAL_VNS6_GATE', passed, 'paired layouts', len(initial), flush=True)
    final = saved_csv(items, 'vns6_validation') if passed else {}
    final_refs = final_references(items) if final else None
    write_report(checkpoint, archived=archived, initial=initial, references=references, final=final, final_refs=final_refs)
    if passed and args.stage in ('all', 'vns'):
        final_refs = final_references(items)
        final = execute_vns(items, initial, args.workers)
        write_report(checkpoint, archived=archived, initial=initial, references=references, final=final, final_refs=final_refs)


if __name__ == '__main__':
    main()

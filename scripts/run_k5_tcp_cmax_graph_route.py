"""Train the directed insertion GNN, pair with saved VALIDATION runs, then gate VNS-6."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict
import io
from itertools import combinations
import json
from statistics import mean, median
import time

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison
import run_k5_cmax_rank_gnn as rank
import run_k5_cmaxrank_fixed_ownership_route_vns as previous
import run_wag_vns_s3a_validation as wag

import numpy as np
import torch
from numba import set_num_threads
from torch.nn import functional as F

from mrta_search.gnn_vns_br import FeatureConfig, FixedWorkspace
from mrta_search.tcp_cmax_route_gnn import (
    BEAM_WIDTH, EMPTY_PLAN, INITIAL_TCP_BUDGET, DirectedRouteGAT, DirectedWeldGraph,
    beam_candidates, best_candidate, fixed_ownerships, insert, native_rank, sample_rollout, shaped_rewards,
    terminal_rewards,
)
from mrta_search.traditional_vns import INITIAL_CANDIDATES


ROOT = pipeline.ROOT
NAME = 'gnn_init_vns_k5_tcp_cmax_graph_route'
MODEL = ROOT / 'models/tcp_event_v1' / NAME / 'route_gnn.pt'
OUTPUT = ROOT / 'experiments' / NAME
ASSIGNMENT = ROOT / 'models/selected_cmax_rank.pt'
HYBRID = ROOT / 'experiments/gnn_init_vns_k5_hybrid_fixed_route_vns'
METHOD = 'TCP-Cmax Directed Weld-Graph GNN'
EPOCHS, TRAIN_TCP_BUDGET, BATCH = 10, 60_000, 48
LEARNING_RATE, GRAD_CLIP, REPLAY_PREFIXES = 3.e-4, 5., 6
INITIAL_FILE, FINAL_FILE = 'initial_validation', 'vns6_validation'
INIT_FIELDS = (*previous.COMMON, 'status', 'initial_feasible', 'initial_cmax_s', 'initialization_s',
               'ownership_candidates', 'complete_candidates', 'total_tcp_evaluations', 'tcp_outcomes',
               'chosen_ownership', 'routes', 'directions', 'timeline', 'diagnostics', 'runtime_environment')
OP_KINDS = ('move_s', 'setup_s', 'weld_s', 'post_s', 'wait_s')


def configure_threads():
    set_num_threads(1)
    torch.set_num_threads(1)


def frozen_assignment():
    return pipeline._load_assignment_model(3, path=ASSIGNMENT).requires_grad_(False)


def training_split():
    settings = pipeline._read_assignment_checkpoint(ASSIGNMENT, 3)['settings']
    if (settings['objective'] != 'cmax_rank' or not settings['residual_norm']
            or settings['dropout'] != .1):
        raise ValueError('expected the selected three-layer Cmax-Rank assignment model')
    train_ids, held_ids = settings['training_layouts'], settings['held_train_layouts']
    rows = {item['name']: item for item in pipeline.load_inputs()}
    if (len(train_ids) != 2700 or len(held_ids) != 300 or set(train_ids) & set(held_ids)
            or set(train_ids + held_ids) != rows.keys()):
        raise ValueError('TRAIN does not match the existing Cmax-Rank 2700/300 split')
    return [rows[name] for name in train_ids], [rows[name] for name in held_ids], FeatureConfig(**settings['normalization'])


def init_worker(weights=None):
    global _ASSIGNMENT, _ROUTE
    configure_threads()
    _ASSIGNMENT = frozen_assignment()
    _ROUTE = DirectedRouteGAT().eval()
    if weights is not None:
        _ROUTE.load_state_dict(weights)


def workspace(item):
    return FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=_ASSIGNMENT.normalization)


def _prediction_loss(completion, feasible_logit, state, time_ref):
    feasible, _ = terminal_rewards(state, time_ref)
    feasibility = F.binary_cross_entropy_with_logits(feasible_logit, feasible_logit.new_tensor(feasible))
    value = (F.smooth_l1_loss(completion, completion.new_tensor(state.completion / time_ref), beta=.1)
             if feasible else completion.new_zeros(()))
    return value, feasibility


def _replay(model, graph, prepared, episode, rng, *, cmax_policy):
    """Uniform prefix replay within each depth stratum estimates the full trajectory mean."""
    count = len(episode.actions)
    replay = {int(rng.choice(steps)): len(steps) / count
              for steps in np.array_split(np.arange(count), min(count, REPLAY_PREFIXES))}
    _, reward = terminal_rewards(episode.state, graph.time_ref)
    rewards = shaped_rewards(episode.potentials, reward)
    returns = np.cumsum(rewards[::-1])[::-1]
    plan = EMPTY_PLAN
    logp = value = feasible_loss = policy = 0.
    for t, action in enumerate(episode.actions):
        estimate = episode.estimates[t - 1] if t else None
        if t in replay:
            prefix = graph.prefix(plan, estimate)
            logits, completion, feasibility = model(graph, prefix, prepared)
            index = np.flatnonzero((prefix.actions == action).all(1)).item()
            chosen = logits.log_softmax(0)[index]
            v_loss, f_loss = _prediction_loss(completion, feasibility, episode.state, graph.time_ref)
            weight = replay[t]
            logp = logp + weight * chosen
            value = value + weight * v_loss
            feasible_loss = feasible_loss + weight * f_loss
            if cmax_policy:
                policy = policy - weight * float(returns[t]) * chosen
        plan = insert(plan, action)
    terminal = graph.prefix(episode.terminal, episode.estimates[-1], score_actions=False)
    _, completion, feasibility = model(graph, terminal, prepared)
    v_loss, f_loss = _prediction_loss(completion, feasibility, episode.state, graph.time_ref)
    return logp, .5 * (value + v_loss), .5 * (feasible_loss + f_loss), policy


def train_layout(item, use_probability, epoch):
    w = workspace(item)
    seed = pipeline.TRAINING_SEED + int(item['geometry_seed']) + epoch * 1009
    owns = fixed_ownerships(w, _ASSIGNMENT, seed)
    use_probability = bool(use_probability and len(owns) > 1)
    graph = DirectedWeldGraph(w, owns[int(use_probability)][1])
    generator = torch.Generator().manual_seed(seed)
    _ROUTE.eval()
    with torch.inference_mode():
        snapshot = _ROUTE.prepare(graph)
        episodes = [sample_rollout(graph, _ROUTE, snapshot, generator) for _ in range(2)]

    scores = [native_rank(ep.state) for ep in episodes]
    order = int(scores[0] > scores[1]) - int(scores[1] > scores[0])
    both_feasible = all(ep.state.feasible for ep in episodes)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    _ROUTE.train()
    encoded = _ROUTE.prepare(graph)
    first, second = [_replay(_ROUTE, graph, encoded, ep, rng, cmax_policy=both_feasible) for ep in episodes]
    gap = first[0] - second[0]
    # Use the full frozen trajectory likelihood gap for ranking. Replay
    # estimates its gradient without storing activations for every prefix.
    full_gap = episodes[0].log_probability - episodes[1].log_probability
    pair = F.softplus(-order * (full_gap + (gap - gap.detach()))) if order else gap.new_zeros(())
    value, feasibility, policy = ((a + b) / 2 for a, b in zip(first[1:], second[1:]))
    loss = value + feasibility + pair + policy
    loss.backward()
    feasible_states = [ep.state for ep in episodes if ep.state.feasible]
    return Counter(layouts=1, probability_ownerships=int(use_probability), rollouts=len(episodes), tcp=w.evaluations,
                   feasible=len(feasible_states), cmax_sum=sum(s.value for s in feasible_states),
                   pairs=int(bool(order)), pair_correct=int(order * full_gap > 0),
                   both_feasible=int(both_feasible), value_loss=float(value.detach()),
                   feasible_loss=float(feasibility.detach()), policy_loss=float(torch.as_tensor(policy).detach()),
                   rank_loss=float(pair.detach()))


def train_group(job):
    weights, examples = job
    _ROUTE.load_state_dict(torch.load(io.BytesIO(weights), map_location='cpu', weights_only=True))
    _ROUTE.zero_grad(set_to_none=True)
    stats = Counter()
    for item, use_probability, epoch in examples:
        stats.update(train_layout(item, use_probability, epoch))
    gradients = [p.grad.detach().numpy().copy() if p.grad is not None else None for p in _ROUTE.parameters()]
    return stats, gradients


def held_group(job):
    weights, items = job
    _ROUTE.load_state_dict(torch.load(io.BytesIO(weights), map_location='cpu', weights_only=True))
    _ROUTE.eval()
    stats = Counter()
    for item in items:
        w = workspace(item)
        _, owners = fixed_ownerships(w, _ASSIGNMENT, pipeline.SEED)[0]
        g = DirectedWeldGraph(w, owners)
        candidates = beam_candidates(g, _ROUTE, 2, remaining_budget=2)
        best = best_candidate(candidates)
        states = [entry for entry in candidates if entry.state.feasible]
        stats.update(layouts=1, candidates=len(candidates), tcp=w.evaluations,
                     feasible=int(best.state.feasible), cmax_sum=best.state.value if best.state.feasible else 0.,
                     feasible_candidates=len(states), completion_abs_sum=sum(
                         float(np.abs(entry.predicted_completion - entry.state.completion).mean()) for entry in states),
                     brier_sum=sum((entry.feasibility - entry.state.feasible) ** 2 for entry in candidates))
    return stats


def state_bytes(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getvalue()


def mapped_groups(pool, workers, function, snapshot, items):
    batch = (len(items) + workers - 1) // workers
    jobs = [(snapshot, items[i:i + batch]) for i in range(0, len(items), batch)]
    return map(function, jobs) if pool is None else pool.map(function, jobs)


def train(training, held, normalization, workers, *, epochs=EPOCHS, path=MODEL):
    if not 1 <= epochs <= EPOCHS or not training or not held or 2 * epochs * (len(training) + len(held)) > TRAIN_TCP_BUDGET:
        raise ValueError('training and held selection must fit 10 epochs and 60,000 native TCP calls')
    configure_threads()
    torch.manual_seed(pipeline.TRAINING_SEED)
    route = DirectedRouteGAT()
    optimizer = torch.optim.Adam(route.parameters(), lr=LEARNING_RATE)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True) if path is not None and path.exists() else {}
    history = list(checkpoint.get('history', []))
    progress = checkpoint.get('progress', {})
    best_epoch, best_key = checkpoint.get('selected_epoch', 0), tuple(checkpoint.get('selected_key', ()))
    best = checkpoint.get('state_dict')
    if checkpoint:
        route.load_state_dict(checkpoint['last_state'])
        optimizer.load_state_dict(checkpoint['optimizer'])
    if len(history) == epochs:
        return checkpoint

    def save(in_progress):
        record = dict(normalization=asdict(normalization), history=history, progress=in_progress,
                      selected_epoch=best_epoch, selected_key=best_key, state_dict=best,
                      last_state=route.state_dict(), optimizer=optimizer.state_dict())
        if path is not None:
            pipeline._save_assignment_checkpoint(path, record)
        return record

    workers = min(pipeline.base.worker_count(pipeline.base.resource_info(workers)), len(training))
    print('ROUTE_TRAIN', len(training), 'held', len(held), 'workers', workers, 'epochs', epochs, flush=True)
    if workers == 1:
        init_worker()
    with (ProcessPoolExecutor(max_workers=workers, initializer=init_worker) if workers > 1 else nullcontext()) as pool:
        for epoch in range(len(history) + 1, epochs + 1):
            started = time.perf_counter()
            order = np.random.default_rng(pipeline.TRAINING_SEED + epoch).permutation(len(training)).tolist()
            stats = Counter(progress.get('stats', {}))
            offset = progress.get('next_layout', 0)
            if offset:
                print('ROUTE_RESUME', epoch, offset, '/', len(training), flush=True)
            for i in range(offset, len(order), BATCH):
                selected = order[i:i + BATCH]
                examples = [(training[j], (epoch + j) % 2, epoch) for j in selected]
                optimizer.zero_grad(set_to_none=True)
                for part, gradients in mapped_groups(pool, workers, train_group, state_bytes(route), examples):
                    stats.update(part)
                    for parameter, gradient in zip(route.parameters(), gradients):
                        if gradient is not None:
                            tensor = torch.from_numpy(gradient).div_(len(examples))
                            if parameter.grad is None:
                                parameter.grad = tensor
                            else:
                                parameter.grad.add_(tensor)
                torch.nn.utils.clip_grad_norm_(route.parameters(), GRAD_CLIP, error_if_nonfinite=True)
                optimizer.step()
                saved_count = i + len(examples)
                if path is not None:
                    save(dict(next_layout=saved_count, stats=dict(stats)))
                print('ROUTE_TRAIN_BATCH', epoch, saved_count, '/', len(training), 'tcp', stats['tcp'],
                      'feasible_rollouts', stats['feasible'], flush=True)
            held_stats = Counter()
            for part in mapped_groups(pool, workers, held_group, state_bytes(route), held):
                held_stats.update(part)
            cmax = held_stats['cmax_sum'] / held_stats['feasible'] if held_stats['feasible'] else None
            key = (held_stats['feasible'], -cmax if cmax is not None else -float('inf'))
            if not best_key or key > best_key:
                best_epoch, best_key = epoch, key
                best = {name: value.detach().clone() for name, value in route.state_dict().items()}
            row = dict(epoch=epoch, seconds=time.perf_counter() - started, train=dict(stats),
                       held=dict(held_stats), held_cmax=cmax)
            history.append(row)
            if sum(log['train']['tcp'] + log['held']['tcp'] for log in history) > TRAIN_TCP_BUDGET:
                raise RuntimeError('native TCP training budget exceeded')
            progress = {}
            checkpoint = save(progress)
            print('ROUTE_EPOCH', json.dumps(dict(row, selected_epoch=best_epoch)), flush=True)
    return checkpoint


def _timeline(state):
    if not state.feasible:
        return None
    durations = np.asarray([np.bincount(ops[:, 8].astype(np.int64), weights=ops[:, 6] - ops[:, 5], minlength=5)
                            for ops in state.operations])
    return dict(completion_s=state.completion.tolist(), **dict(zip(OP_KINDS, durations.T.tolist())))


def _record_candidates(diagnostics, candidates):
    for entry in candidates:
        state = entry.state
        timeline = _timeline(state)
        diagnostics['brier_sum'] += (entry.feasibility - state.feasible) ** 2
        diagnostics['repair_changes'] += int(entry.plan != entry.terminal)
        diagnostics['repair_order_changes'] += int(_route_order(entry.plan) != _route_order(entry.terminal))
        original_direction = {token // 2: token % 2 for row in entry.plan for token in row}
        diagnostics['repair_direction_changes'] += sum(token % 2 != original_direction[token // 2]
                                                       for row in entry.terminal for token in row)
        if timeline is not None:
            diagnostics['feasible_candidates'] += 1
            diagnostics['completion_abs_sum_s'] += float(np.abs(entry.predicted_completion - state.completion).mean())
            diagnostics['cmax_abs_sum_s'] += abs(float(entry.predicted_completion.max()) - state.value)
            diagnostics['bottleneck_correct'] += int(entry.predicted_completion.argmax() == state.bottleneck)
    for a, b in combinations(candidates, 2):
        if a.state.feasible and b.state.feasible and abs(a.state.value - b.state.value) > 1.e-8:
            diagnostics['cmax_pairs'] += 1
            diagnostics['cmax_rank_correct'] += int((a.predicted_completion.max() - b.predicted_completion.max())
                                                   * (a.state.value - b.state.value) > 0.)
        # Both routes have reached TCP. Timing differences for the same order
        # isolate direction effects within the actual candidate pool.
        if _route_order(a.terminal) == _route_order(b.terminal) and a.terminal != b.terminal:
            diagnostics['direction_pairs'] += 1
            diagnostics['direction_feasibility_changes'] += int(a.state.feasible != b.state.feasible)
            if a.state.feasible and b.state.feasible:
                diagnostics['direction_both_feasible'] += 1
                diagnostics['direction_cmax_delta_sum_s'] += abs(a.state.value - b.state.value)


def _route_order(plan):
    return tuple(tuple(token // 2 for token in row) for row in plan)


def initialize(w, assignment, model, expected=None, *, ownership_limit=INITIAL_CANDIDATES, width=BEAM_WIDTH):
    started, start_calls = time.perf_counter(), w.evaluations
    allocations = fixed_ownerships(w, assignment, pipeline.SEED)
    if expected is not None and [owners.tolist() for _, owners in allocations] != expected:
        raise ValueError('Cmax-Rank ownership candidates differ from the saved hybrid experiment')
    best, chosen, outcomes, diagnostics = None, None, Counter(), Counter()
    limit = len(allocations[:ownership_limit]) * width
    for index, (_, owners) in enumerate(allocations[:ownership_limit]):
        g = DirectedWeldGraph(w, owners)
        calls = w.evaluations - start_calls
        candidates = beam_candidates(g, model, width, remaining_budget=min(width, limit - calls))
        outcomes.update(entry.state.status.value for entry in candidates)
        _record_candidates(diagnostics, candidates)
        winner = best_candidate(candidates).state
        if best is None or native_rank(winner) > native_rank(best):
            best, chosen = winner, index
    elapsed = time.perf_counter() - started
    tcp = w.evaluations - start_calls
    if tcp > min(limit, INITIAL_TCP_BUDGET) or best is None:
        raise RuntimeError('initialization exceeded the native TCP budget or generated no plan')
    return dict(status=best.status.value, initial_feasible=int(best.feasible),
                initial_cmax_s=best.value if best.feasible else None, initialization_s=elapsed,
                ownership_candidates=len(allocations[:ownership_limit]), complete_candidates=sum(outcomes.values()),
                total_tcp_evaluations=tcp, tcp_outcomes=pipeline.experiment.json_text(dict(outcomes)),
                chosen_ownership=chosen, timeline=pipeline.experiment.json_text(_timeline(best)),
                diagnostics=pipeline.experiment.json_text(dict(diagnostics)), **previous.saved_genes(w, best))


def initialization_job(job):
    item, expected, ownership_limit, width = job
    return {**comparison.layout_key(item), 'method': METHOD, 'gat_layers': 3, 'seed': pipeline.SEED,
            'evaluation_policy': pipeline.SCOPE.reference_scheduler_policy_id,
            **initialize(workspace(item), _ASSIGNMENT, _ROUTE, expected, ownership_limit=ownership_limit, width=width)}


def _quality(source, phase, *, timing):
    saved = source.get(f'{phase}_cmax_s')
    feasible = source.get(f'{phase}_feasible', source.get(f'{phase}_status') == 'FEASIBLE')
    return {f'{phase}_cmax_s': comparison.number(saved, positive=True) if int(feasible) else None,
            f'{phase}_feasible': int(feasible), timing: comparison.number(source[timing])}


def _historical_rows(path, by_id):
    for row in pipeline.experiment.read_rows(path.stem, directory=path.parent):
        name = row['layout_id']
        if name in by_id and not row.get('error'):
            if not comparison.matching_layout(row, by_id[name]):
                raise ValueError(f'{path}: saved geometry does not match {name}')
            yield name, row


def _hybrid_plan(family, label):
    if label == 'local':
        return family['local']['after']
    return family['singles'][label] if label in family['singles'] else family['mixtures'][label]


def references(items, *, final=False):
    by_id = {item['name']: item for item in items}
    hga = comparison.read_hga(items)
    original = rank.read_validation(items, directory=previous.gnn.DEPTH_RESULTS,
                                    name=previous.REFERENCE_NAME, gat_layers=3)
    wag_rows = wag.validation_records(items)
    hybrid = {}
    path = HYBRID / (('final_validation' if final else 'initial_validation') + '.csv')
    for name, row in _historical_rows(path, by_id):
        if (row['evaluation_policy'] != pipeline.SCOPE.reference_scheduler_policy_id or int(row['seed']) != pipeline.SEED
                or name in hybrid):
            raise ValueError(f'{path}: invalid hybrid row for {name}')
        phase, timing = ('final', 'total_s') if final else ('initial', 'initialization_s')
        reference = _quality(row, phase, timing=timing)
        if not final:
            details = json.loads(row['candidate_details'])
            winner = int(row['chosen_candidate_index'])
            chosen = _hybrid_plan(details[winner], row['chosen_stage'])
            reference.update(tcp=int(row['total_tcp_evaluations']), owners=[d['owners'] for d in details],
                             winner=winner, chosen=chosen)
        hybrid[name] = reference
    phase, timing = ('final', 'total_s') if final else ('initial', 'initialization_s')
    methods = {'三层 Cmax-Rank': original, '混合固定归属': hybrid, 'HGA-Revised-K5': hga,
               'WAG': {name: _quality(row, phase, timing=timing) for name, row in wag_rows.items()}}
    for name, rows in methods.items():
        if rows.keys() != by_id.keys():
            raise ValueError(f'{name}: {len(rows)}/{len(items)} matching saved rows')
    return methods


def saved_rows(items, filename):
    path = OUTPUT / (filename + '.csv')
    by_id = {item['name']: item for item in items}
    rows = {}
    for name, row in _historical_rows(path, by_id):
        if (name in rows or row['method'] != METHOD or int(row['seed']) != pipeline.SEED
                or row['evaluation_policy'] != pipeline.SCOPE.reference_scheduler_policy_id):
            raise ValueError(f'{path}: duplicate or incompatible row for {name}')
        rows[name] = row
    return rows


def validation_stage(items, methods, checkpoint, workers):
    rows = saved_rows(items, INITIAL_FILE)
    pending = [(item, methods['混合固定归属'][item['name']]['owners'], INITIAL_CANDIDATES, BEAM_WIDTH)
               for item in items if item['name'] not in rows]
    environment = pipeline.base.resource_info(workers)
    environment['workers'] = min(pipeline.base.worker_count(environment), len(pending))

    def save(row):
        row['runtime_environment'] = pipeline.experiment.json_text(environment)
        pipeline.experiment.append_row(INITIAL_FILE, row, directory=OUTPUT, fieldnames=INIT_FIELDS)
        rows[row['layout_id']] = row
        print('ROUTE_INITIAL', len(rows), '/500', row['layout_id'], row['status'], row['initial_cmax_s'],
              'tcp', row['total_tcp_evaluations'], flush=True)

    # Transfer ordinary arrays to Windows spawn workers; each worker owns its tensors.
    weights = {name: value.detach().numpy() for name, value in checkpoint['state_dict'].items()}
    pipeline._run_assignment_jobs(pending, set(), workers, init_validation_worker, initialization_job, save,
                                  initargs=(weights,))
    return rows


def init_validation_worker(weights):
    init_worker({name: torch.from_numpy(value) for name, value in weights.items()})


def pairs(current, historical, phase):
    names = list(current)
    result = comparison.paired_stats(current, historical, names, phase)
    return dict(result, all_wins=result['wins'] + result['gnn_only'],
                all_ties=result['ties'] + len(names) - result['both'] - result['gnn_only'] - result['hga_only'],
                all_losses=result['losses'] + result['hga_only'])


def vns_gate(rows, hybrid):
    current = {name: _quality(row, 'initial', timing='initialization_s') for name, row in rows.items()}
    paired = pairs(current, hybrid, 'initial')
    conditions = dict(full_validation=len(rows) == 500 and rows.keys() == hybrid.keys(),
                      feasible_at_least_hybrid=sum(row['initial_feasible'] for row in current.values())
                      >= sum(row['initial_feasible'] for row in hybrid.values()),
                      net_wins_at_least_25=paired['all_wins'] - paired['all_losses'] >= 25,
                      negative_paired_delta=paired['mean_gap'] is not None and paired['mean_gap'] < 0,
                      tcp_budget=all(0 < int(row['total_tcp_evaluations']) <= INITIAL_TCP_BUDGET for row in rows.values()))
    return all(conditions.values()), conditions


def _vns_job(job):
    return {**previous.final_job(job), 'method': METHOD}


def vns_stage(items, initial, workers):
    rows = saved_rows(items, FINAL_FILE)
    pending = [(item, initial[item['name']]) for item in items if item['name'] not in rows]
    environment = pipeline.base.resource_info(workers)
    environment['workers'] = min(pipeline.base.worker_count(environment), len(pending))

    def save(row):
        if row['error']:
            raise RuntimeError(f"{row['layout_id']}: {row['error']}")
        row['runtime_environment'] = pipeline.experiment.json_text(environment)
        pipeline.experiment.append_row(FINAL_FILE, row, directory=OUTPUT, fieldnames=previous.FINAL_FIELDS)
        rows[row['layout_id']] = row
        print('ROUTE_VNS6', len(rows), '/500', row['layout_id'], row['final_cmax_s'], flush=True)

    pipeline._run_assignment_jobs(pending, set(), workers, configure_threads, _vns_job, save)
    return rows


def fmt(value):
    return '—' if value is None else f'{value:.2f}'


def avg(values):
    return mean(values) if len(values) else None


def ratio(total, count):
    return total / count if count else None


def _quality_table(rows, refs, phase, timing):
    current = {name: _quality(row, phase, timing=timing) for name, row in rows.items()}
    names = list(current)
    lines = ['| 方法 | 可行数 | Cmax 均值 / 中位数（秒） | 用时均值（秒） |',
             '|---|---:|---:|---:|']
    for method, records in ((METHOD, current), *refs.items()):
        cmax = [records[name][f'{phase}_cmax_s'] for name in names if records[name][f'{phase}_cmax_s'] is not None]
        times = [records[name][timing] for name in names]
        lines.append(f'| {method} | {len(cmax)}/{len(names)} | {fmt(avg(cmax))} / '
                     f'{fmt(median(cmax) if cmax else None)} | {fmt(avg(times))} |')
    lines += ['', '| 对照 | 逐组胜 / 平 / 负 | 共同可行胜 / 平 / 负 | 共同可行胜率 | 配对均差（秒） |',
              '|---|---:|---:|---:|---:|']
    for method, records in refs.items():
        p = pairs(current, records, phase)
        win_rate = ratio(p['wins'] * 100, p['both'])
        lines.append(f"| {method} | {p['all_wins']} / {p['all_ties']} / {p['all_losses']} | "
                     f"{p['wins']} / {p['ties']} / {p['losses']} | {fmt(win_rate)}% | {fmt(p['mean_gap'])} |")
    return lines


def _timelines(initial, hybrid):
    pairs = [(json.loads(row['timeline']), hybrid[name]['chosen'],
              int(row['chosen_ownership']) == hybrid[name]['winner']) for name, row in initial.items()
             if int(row['initial_feasible']) and hybrid[name]['initial_feasible']]
    if not pairs:
        return ['当前没有与混合方法共同可行的排样，原生四机时间线无法配对。']

    def durations(new, old):
        count = np.array([len(route) for route in old['routes']])
        return (np.stack([new[k] for k in ('completion_s', 'weld_s', 'setup_s', 'post_s', 'move_s', 'wait_s')]),
                np.stack([old['completion_s'], old['processing_s'] - count * (pipeline.CONFIG.t_pre + pipeline.CONFIG.t_post),
                          count * pipeline.CONFIG.t_pre, count * pipeline.CONFIG.t_post, old['move_s'], old['wait_s']]))

    deltas, new_times, critical, old_load, new_load, matched_critical = [], [], [], [], [], []
    for new, old, same_owner in pairs:
        a, b = durations(new, old)
        diff = a - b
        latest = int(np.argmax(b[0]))
        deltas.append(diff)
        new_times.append(a)
        critical.append(diff[:, latest])
        old_load.append(b[1:4, latest].sum())
        new_load.append(a[1:4, latest].sum())
        if same_owner:
            matched_critical.append(diff[0, latest])
    delta, native, critical = np.asarray(deltas), np.asarray(new_times), np.asarray(critical)
    move, wait = delta[:, 4].sum(1), delta[:, 5].sum(1)
    eps = 1.e-8
    move_down_wait_up = int(((move < -eps) & (wait > eps)).sum())
    less_wait_more_load = int(((critical[:, 5] < -eps) & (np.array(new_load) - old_load > eps)).sum())
    cols = ['完工', '焊接', '准备', '后处理', 'MOVE', 'WAIT']
    lines = [f'以下使用与混合方法共同可行的 {len(pairs)} 组原生时间线。每格为新方法均值及配对差（新减旧），单位秒。',
             '', '| 机器人 | ' + ' | '.join(cols) + ' |', '|---|' + '---:|' * len(cols)]
    for r in range(4):
        lines.append(f'| R{r} | ' + ' | '.join(f'{a:.2f} / {b:+.2f}' for a, b in
                                                    zip(native.mean(0)[:, r], delta.mean(0)[:, r])) + ' |')
    crit = critical.mean(0)
    lines += ['', f'按旧方案的关键机器人配对，完工变化 {crit[0]:+.2f} 秒，焊接与准备、后处理合计变化 '
              f'{crit[1:4].sum():+.2f} 秒，MOVE {crit[4]:+.2f} 秒，WAIT {crit[5]:+.2f} 秒。'
              f'其中两个方法选中同一归属的有 {len(matched_critical)} 组，关键机器人完工平均配对差 '
              f'{fmt(avg(matched_critical))} 秒。',
              f'全队 MOVE 减少而 WAIT 增加的有 {move_down_wait_up} 组。旧关键机器人 WAIT 减少而加工量增加的有 '
              f'{less_wait_more_load} 组。']
    if crit[0] > eps:
        factors = {'焊接、准备和后处理': crit[1:4].sum(), 'MOVE': crit[4], 'WAIT': crit[5]}
        largest = max(factors, key=factors.get)
        lines.append(f'旧关键机器人完工延长时，配对均值中最大的增加项为 {largest}（{factors[largest]:+.2f} 秒）。')
    return lines


def report(checkpoint, initial, initial_refs, *, final=None, final_refs=None, smoke=False):
    label = '本地试跑' if smoke else '正式验证'
    norm = checkpoint['normalization']
    lines = [f'# TCP-Cmax 有向焊缝空间图 GNN · {label}', '',
             '沿用 `models/selected_cmax_rank.pt` 的三层固定归属、原子连续合并和 NATIVE_TCP_S3A_ONLY_V1。'
             f"归一化使用已选权重的时间尺度 {norm['time_ref']:.6f} 秒、长度尺度 {norm['length_ref']:.0f} 米，"
             f"X 和 Y 范围分别为 {norm['x_bounds']}、{norm['y_bounds']} 米。",
             '每个焊缝节点包含归一化端点、方向、长度、加工、父焊缝和参数区间、实际 Y 分区与资格、'
             '固定归属及当前路线状态。有向消息包含四种端点连接的位移、空走时间、角度、父焊缝连续关系、'
             '共享带邻接及同轨顺序和对轨接近。三层 GAT 采用 64 维、四头、残差、LayerNorm 和 0.1 dropout，'
             '每层同时使用边特征计算注意力和消息内容。',
             '同一个动作头给所有合资格的任务、插入位置和方向评分。四个机器人节点共享剩余加工量和当前路线状态。'
             '束搜索按动作概率扩展，TCP 预算用于完整路线，并按原生可行性和 Cmax 选优。', '',
             '分配图原有同父关系、端点和方向空走时间。旧共享状态路线有真实 TCP 排序反馈，正式验证仍只有 492/500 组'
             '可行，平均初始 Cmax 5461.29 秒。旧逐机器人模仿相对原分配 GNN 的配对初始差为 −1.93 秒，'
             'VNS-6 后为 +14.44 秒。历史结果显示教师顺序准确率与自主解码收益存在差距，尚无法单独确定图表示的影响。 '
             '[共享状态结果](../gnn_init_vns_k5_shared_state_route_gat3/summary.md) '
             '[逐机器人模仿结果](../gnn_init_vns_k5_hga_per_robot_decoder/summary.md)', '', '## 训练', '',
             '原生可行奖励为 1，可行时 Cmax 奖励为 −Cmax/T_ref。每对训练路线共享归属，排序优先比较原生可行性，'
             '再比较可行 Cmax；两条均不可行时沿用原生状态顺序。Cmax 策略更新使用双可行对。'
             '训练排样在各轮交替使用 Argmax 与概率采样归属，每轮至多两条路线。',
             '同一 rollout 用固定价值网络计算势函数 Φ(s)=−max(四机预测完工时间)/T_ref，终点 Φ=0。'
             'γ=1，以原生终端奖励加 Φ(next)−Φ(now)，累计回报与终端奖励仅相差同一个初始势。'
             '可行路线以原生四机完工时间训练 Huber 价值头，所有路线监督可行性头。', '',
             '| 轮次 | 训练排样 / 可行路线 | 训练 TCP | 留出可行 | 留出 Cmax 均值 | 留出四机预测 MAE | 留出 TCP | 秒 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    train_calls, held_calls = 0, 0
    for row in checkpoint['history']:
        t, h = row['train'], row['held']
        train_calls += t['tcp']
        held_calls += h['tcp']
        mae = ratio(h.get('completion_abs_sum', 0.), h.get('feasible_candidates', 0))
        lines.append(f"| {row['epoch']} | {t['layouts']} / {t['feasible']}/{t['rollouts']} | {t['tcp']} | "
                     f"{h['feasible']}/{h['layouts']} | {fmt(row['held_cmax'])} | {fmt(mae)} | {h['tcp']} | "
                     f"{row['seconds']:.1f} |")
    lines += ['', f"留出集选中第 {checkpoint['selected_epoch']} 轮。训练与留出合计实际调用 TCP "
              f'{train_calls + held_calls} 次（{train_calls} + {held_calls}），正式上限 {TRAIN_TCP_BUDGET:,} 次。',
              '', '## 初始化', '']
    if smoke:
        lines.append('这是本地工程试跑。下表对照来自同一小样本，正式结论需要独立的完整 500 组结果。')
        lines += ['', '| 排样 | 原生状态 | Cmax（秒） | TCP 调用 | 初始化用时（秒） |',
                  '|---|---|---:|---:|---:|']
        lines.extend(f"| {name} | {row['status']} | {fmt(row['initial_cmax_s'])} | "
                     f"{row['total_tcp_evaluations']} | {fmt(row['initialization_s'])} |" for name, row in initial.items())
        lines.append('')
    lines.extend(_quality_table(initial, initial_refs, 'initial', 'initialization_s'))
    calls = [int(row['total_tcp_evaluations']) for row in initial.values()]
    historical_calls = [initial_refs['混合固定归属'][name]['tcp'] for name in initial]
    outcomes, diag = Counter(), Counter()
    for row in initial.values():
        outcomes.update(json.loads(row['tcp_outcomes']))
        diag.update(json.loads(row['diagnostics']))
    candidates = sum(outcomes.values())
    lines += ['', f'实际初始化 TCP 共 {sum(calls):,} 次，每组均值 {avg(calls):.2f}，范围 {min(calls)}–{max(calls)}。'
              f'保存的混合方法对应均值 {avg(historical_calls):.2f} 次。候选状态计数为可行 {outcomes["FEASIBLE"]}、'
              f'初始冲突 {outcomes["INFEASIBLE"]}、死锁 {outcomes["DEADLOCK"]}、数值失败 {outcomes["NUMERIC_FAILURE"]}。',
              f'候选终点的四机完工时间 MAE {fmt(ratio(diag["completion_abs_sum_s"], outcomes["FEASIBLE"]))} 秒，'
              f'Cmax MAE {fmt(ratio(diag["cmax_abs_sum_s"], outcomes["FEASIBLE"]))} 秒，关键机器人命中率 '
              f'{fmt(ratio(100 * diag["bottleneck_correct"], outcomes["FEASIBLE"]))}%，同归属可行路线的 Cmax 排序准确率 '
              f'{fmt(ratio(100 * diag["cmax_rank_correct"], diag["cmax_pairs"]))}%（{diag["cmax_pairs"]} 对）。'
              f'可行性 Brier 分数 {fmt(ratio(diag["brier_sum"], candidates))}。',
              f'首焊缝修复改变 {diag["repair_changes"]}/{candidates} 条候选，其中调整顺序 {diag["repair_order_changes"]} 条，'
              f'共改变 {diag["repair_direction_changes"]} 个焊接方向。相同归属、顺序相同且方向不同的候选共 '
              f'{diag["direction_pairs"]} 对，其中 {diag["direction_feasibility_changes"]} 对可行性不同，'
              f'{diag["direction_both_feasible"]} 个双可行对的 Cmax 绝对均差 '
              f'{fmt(ratio(diag["direction_cmax_delta_sum_s"], diag["direction_both_feasible"]))} 秒。', '',
              '## 四机时间线', '']
    lines.extend(_timelines(initial, initial_refs['混合固定归属']))
    passed, conditions = vns_gate(initial, initial_refs['混合固定归属'])
    labels = {'full_validation': '500 组完整配对', 'feasible_at_least_hybrid': '可行数不少于混合方法',
              'net_wins_at_least_25': '配对净胜至少 25', 'negative_paired_delta': '共同可行配对均差为负',
              'tcp_budget': '每组 TCP 调用上限 96'}
    lines += ['', '## VNS-6', '']
    if smoke:
        lines.append('VNS-6 待正式 500 组验证门槛判定。')
    else:
        lines.extend(f'- {label}为{"达标" if conditions[key] else "未达标"}。' for key, label in labels.items())
        if final:
            lines += ['', f'原有 VNS-6 已完成 {len(final)}/500 组，每组 1000 轮，每轮最多 24 次评价。', '']
            lines.extend(_quality_table(final, final_refs, 'final', 'total_s'))
            lines += ['', f"搜索实际调用 TCP {sum(int(r['vns_evaluations']) for r in final.values()):,} 次，"
                      f"从初始化 CSV 恢复的原生调用另计 {sum(int(r['restore_tcp_evaluations']) for r in final.values()):,} 次。"]
        elif passed:
            lines += ['', '初始化达标，等待原有 VNS-6 完成。']
        else:
            lines += ['', '初始化未通过门槛，VNS-6 停止。可从候选死锁或初始冲突、同序方向配对、关键机器人 WAIT '
                      '及价值误差判断直接差距。当前实验未对图特征做独立消融，因果归因仍有待验证。']
    lines += ['', '用时为各方法的原始实测记录，保留每个进程首次的即时编译开销。不同机器的记录用于描述用时。',
              'WAG 的 50 条早期记录按排样 ID 和原子任务数匹配，另外 450 条也按现有几何种子核对。', '']
    return '\n'.join(lines)


def write_report(contents):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(OUTPUT / 'summary.md', contents)


def smoke(args):
    training, held, normalization = training_split()
    choose = pipeline.experiment._midpoint_sample
    def subset(items, count):
        return choose(sorted(items, key=lambda item: (item['atoms'], item['name'])), count)

    checkpoint = train(subset(training, args.smoke_train), subset(held, args.smoke_held), normalization,
                       args.workers, epochs=1, path=None)
    items = pipeline.validation_inputs()
    refs = references(items)
    rows = {}
    jobs = [(item, refs['混合固定归属'][item['name']]['owners'], args.smoke_ownerships, args.smoke_beam)
            for item in subset(items, args.smoke_validation)]

    def collect(row):
        name = row['layout_id']
        rows[name] = row
        print('ROUTE_SMOKE_INITIAL', name, row['status'], row['initial_cmax_s'], 'tcp', row['total_tcp_evaluations'],
              'seconds', row['initialization_s'], flush=True)

    weights = {name: value.detach().numpy() for name, value in checkpoint['state_dict'].items()}
    pipeline._run_assignment_jobs(jobs, set(), args.workers, init_validation_worker, initialization_job, collect,
                                  initargs=(weights,))
    contents = report(checkpoint, rows, refs, smoke=True)
    print(contents, flush=True)
    if args.smoke_report and not MODEL.exists() and not (OUTPUT / f'{INITIAL_FILE}.csv').exists():
        write_report(contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('smoke', 'train', 'validate', 'vns', 'summary', 'all'), default='smoke')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--smoke-train', type=int, default=8)
    parser.add_argument('--smoke-held', type=int, default=4)
    parser.add_argument('--smoke-validation', type=int, default=2)
    parser.add_argument('--smoke-ownerships', type=int, default=INITIAL_CANDIDATES)
    parser.add_argument('--smoke-beam', type=int, default=BEAM_WIDTH)
    parser.add_argument('--smoke-report', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.workers <= 24:
        parser.error('--workers must be in 1..24')
    if args.stage == 'smoke':
        for key, limit in (('train', 64), ('held', 30), ('validation', 12),
                           ('ownerships', INITIAL_CANDIDATES), ('beam', BEAM_WIDTH)):
            if not 1 <= getattr(args, f'smoke_{key}') <= limit:
                parser.error(f'--smoke-{key} must be in 1..{limit}')
        smoke(args)
        return
    if args.stage in ('train', 'all'):
        training, held, normalization = training_split()
        checkpoint = train(training, held, normalization, args.workers)
        if args.stage == 'train':
            return
    else:
        checkpoint = torch.load(MODEL, map_location='cpu', weights_only=True)
    if len(checkpoint['history']) != EPOCHS:
        raise RuntimeError('finish the formal training before formal VALIDATION')

    items = pipeline.validation_inputs()
    refs = references(items)
    initial = (validation_stage(items, refs, checkpoint, args.workers) if args.stage in ('validate', 'all')
               else saved_rows(items, INITIAL_FILE))
    if not initial:
        raise RuntimeError('no formal initialization results, run --stage validate first')
    passed, conditions = vns_gate(initial, refs['混合固定归属'])
    print('ROUTE_VNS_GATE', passed, json.dumps(conditions), flush=True)
    final = saved_rows(items, FINAL_FILE) if passed else {}
    final_refs = references(items, final=True) if (final or (passed and args.stage in ('all', 'vns'))) else None
    write_report(report(checkpoint, initial, refs, final=final, final_refs=final_refs))
    if passed and args.stage in ('all', 'vns'):
        final = vns_stage(items, initial, args.workers)
        write_report(report(checkpoint, initial, refs, final=final, final_refs=final_refs))


if __name__ == '__main__':
    main()

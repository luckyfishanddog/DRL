"""Fixed Cmax-Rank ownership, synchronous route decoding and native TCP feedback."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
import io
import json
import math
from pathlib import Path
import random
from statistics import mean
import time

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison
import run_k5_cmax_rank_gnn as rank

import numpy as np
import torch
from torch.nn import functional as F

from mrta_baselines.hga import _repair_oriented_first
from mrta_baselines.wag_vns import _home
from mrta_search.gnn_vns_br import FixedWorkspace, initial_assignment_graph
from mrta_search.per_robot_route_decoder import SharedStateRouteDecoder, canonical_jobs, home_times, job_features
from mrta_search.traditional_vns import VNS6, _legacy_ownerships, _state_score, _torch_threads, Initialization


ROOT = pipeline.ROOT
OUTPUT = ROOT / 'experiments/gnn_init_vns_k5_shared_state_route'
MODEL = ROOT / 'models/tcp_event_v1/gnn_init_vns_k5_shared_state_route/route_decoder.pt'
TEACHERS = ROOT / 'experiments/gnn_init_vns_k5_cmaxrank_conditioned_route/teachers'
EPOCHS, REFRESH, BATCH = 24, 4, 8
METHOD = 'Cmax-Rank + Shared-State Route + TCP Feedback'
INIT_FIELDS = (*comparison.KEYS, 'status', 'native_code', 'initial_cmax_s', 'initialization_s',
               'candidates', 'tcp_evaluations', 'feasible_candidates', 'conflict_candidates',
               'deadlock_candidates', 'numeric_failure_candidates', 'routes', 'directions',
               'runtime_environment', 'error')
HISTORY_FIELDS = ('epoch', 'train_loss', 'held_loss', 'train_teacher_loss', 'train_rank_loss',
                  'held_token_accuracy', 'held_job_accuracy', 'held_rank_accuracy',
                  'feedback_candidates', 'feedback_tcp_calls', 'held_tcp_calls', 'held_feasible',
                  'held_wins', 'held_ties', 'held_losses', 'held_gained', 'held_lost',
                  'held_mean_cmax_s', 'epoch_s', 'selected')


def teacher_inputs():
    source = pipeline._read_assignment_checkpoint(rank.MODEL, 2)
    items = pipeline.load_inputs()
    by_name = {item['name']: item for item in items}
    train_ids = source['settings']['training_layouts']
    held_ids = source['settings']['held_train_layouts']
    if len(train_ids) != 2700 or len(held_ids) != 300 or set(train_ids) & set(held_ids):
        raise ValueError('the existing Cmax-Rank 2700/300 split is required')
    if set(train_ids + held_ids) != by_name.keys():
        raise ValueError('Cmax-Rank split differs from TRAIN')
    records, outcomes, allocations = defaultdict(list), Counter(), set()
    for row in pipeline.experiment.read_rows('teachers', directory=TEACHERS):
        if row.get('error'):
            raise ValueError(f"saved teacher error for {row['layout_id']}")
        item = by_name[row['layout_id']]
        if not comparison.matching_layout(row, item) or int(row['seed']) != pipeline.SEED:
            raise ValueError('fixed-ownership teacher geometry or seed differs')
        key = row['layout_id'], int(row['candidate_index'])
        if key in allocations:
            raise ValueError(f'duplicate teacher record {key}')
        allocations.add(key)
        records[key[0]].append(row)
        outcomes['records'] += 1
        outcomes['baseline_feasible'] += int(row['baseline_feasible'])
        outcomes['teacher_feasible'] += int(row['teacher_feasible'])
    if len(records) != 3000 or outcomes['records'] != 12000:
        raise ValueError('the existing 12000 fixed-ownership records are required')
    ordered = sorted((by_name[name] for name in held_ids), key=lambda x: (x['atoms'], x['name']))
    selected = []
    for i in range(10):
        layer = ordered[i * 30:(i + 1) * 30]
        selected.extend(pipeline.experiment._midpoint_sample(layer, 6))
    stats = dict(outcomes, distinct_allocations=len({(r['layout_id'], tuple(json.loads(r['owners'])))
                 for rows in records.values() for r in rows}))
    print('SHARED_TEACHERS', json.dumps(stats), 'held_selection', len(selected), flush=True)
    return source, by_name, records, [item['name'] for item in selected], stats


def configure_threads():
    pipeline.base.worker_init()
    torch.set_num_threads(1)


def prepare_worker():
    configure_threads()
    global _ASSIGNMENT
    _ASSIGNMENT = pipeline._load_assignment_model(2, path=rank.MODEL)
    _ASSIGNMENT.requires_grad_(False)


def layout_features(workspace, encoder):
    with torch.inference_mode():
        encoded = encoder.encode(initial_assignment_graph(workspace)).numpy().copy()
    w = workspace.numeric
    atoms = len(workspace.atom_nodes)
    return dict(prefix=np.concatenate((np.zeros((1, 64), np.float32), encoded[:atoms].cumsum(0))),
                points=w.points, processing=w.processing, eligible_count=w.eligible.sum(1) / 4.,
                parent=w.parent_index, starts=w.fixed_starts, stops=w.fixed_stops,
                u_start=np.array([t.u_start for t in workspace.taskset.tasks]),
                u_end=np.array([t.u_end for t in workspace.taskset.tasks]),
                home_travel=workspace.home_travel, robot=encoded[atoms:atoms + 4],
                home_xy=np.array([_home(r, workspace.config) for r in range(4)]))


def ownership_features(workspace, owners, layout):
    canonical = canonical_jobs(workspace, owners)
    jobs = np.sort(np.concatenate(canonical))
    owner = np.empty(len(jobs), np.int64)
    for robot, row in enumerate(canonical):
        owner[np.searchsorted(jobs, row)] = robot
    norm = workspace.normalization
    features = job_features(layout['prefix'], layout['points'], layout['processing'], layout['eligible_count'],
                            layout['u_start'], layout['u_end'], layout['starts'], layout['stops'], jobs,
                            norm.time_ref, norm.length_ref, (norm.x_bounds, norm.y_bounds))
    return dict(jobs=jobs, feature=features, owner=owner, points=layout['points'][jobs].astype(np.float32),
                parent=layout['parent'][jobs], u_start=layout['u_start'][layout['starts'][jobs]],
                u_end=layout['u_end'][layout['stops'][jobs] - 1], robot=layout['robot'],
                home_xy=layout['home_xy'], home_time=np.stack([
                    home_times(layout['home_travel'], layout['starts'], layout['stops'], jobs, r)
                    for r in range(4)]))


def route_record(workspace, example, routes, bits, feasible, cmax):
    workspace.validate(routes, bits)
    local = {int(job): i for i, job in enumerate(example['jobs'])}
    sequence = []
    for robot, route in enumerate(routes):
        wanted = set(np.flatnonzero(example['owner'] == robot))
        actual = [local[int(job)] for job in route]
        if len(actual) != len(wanted) or set(actual) != wanted:
            raise ValueError('route changes fixed robot ownership or canonical merging')
        sequence.append(actual)
    if feasible and (cmax is None or not math.isfinite(cmax) or cmax <= 0):
        raise ValueError('feasible route must have its saved finite Cmax')
    return dict(target=sequence, direction=[list(map(int, row)) for row in bits],
                feasible=bool(feasible), cmax=float(cmax) if feasible else None)


def prepare_layout(job):
    item, rows = job
    workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=_ASSIGNMENT.normalization)
    layout = layout_features(workspace, _ASSIGNMENT)
    examples = []
    for row in rows:
        owners = np.asarray(json.loads(row['owners']), np.int64)
        if len(owners) != item['atoms']:
            raise ValueError('teacher ownership must cover all fixed atoms')
        example = ownership_features(workspace, owners, layout)
        example.update(key=(item['name'], int(row['candidate_index'])))
        for label in ('baseline', 'teacher'):
            routes = [np.asarray([workspace.index[j] for j in lane], np.int64)
                      for lane in json.loads(row[f'{label}_routes'])]
            bits = [np.asarray(lane, np.int64) for lane in json.loads(row[f'{label}_directions'])]
            feasible = row[f'{label}_feasible'] == '1'
            cmax = float(row[f'{label}_cmax_s']) if feasible else None
            example[label] = route_record(workspace, example, routes, bits, feasible, cmax)
        examples.append(example)
    feasible_cmax = [e['teacher']['cmax'] for e in examples if e['teacher']['feasible']]
    for e in examples:
        e['weight'] = (math.exp(-(e['teacher']['cmax'] / min(feasible_cmax) - 1) / .1)
                       if e['teacher']['feasible'] else 0.)
    return examples


def parallel_layouts(jobs, workers, initializer, job_function, initargs=()):
    """Bound submissions using the existing resource allocation and process runner."""
    result = []
    started = time.perf_counter()
    def collect(value):
        result.append(value)
        if len(result) % 200 == 0 or len(result) == len(jobs):
            print('SHARED_LAYOUTS', job_function.__name__, len(result), '/', len(jobs),
                  'elapsed_s', round(time.perf_counter() - started, 1), flush=True)
    pipeline._run_assignment_jobs(jobs, set(), workers, initializer, job_function,
                                  collect, initargs=initargs)
    return result


def collate(records):
    # A route retains its four independent sequences throughout training.
    batch = len(records)
    width = max(len(e['jobs']) for e, _ in records)
    steps = max(max(map(len, p['target'])) for _, p in records)
    sizes = dict(feature=(width, 73), points=(width, 2, 2), parent=(width,), u_start=(width,),
                 u_end=(width,), owner=(width,), robot=(4, 64), home_xy=(4, 2), home_time=(4, width, 2))
    values = {k: np.zeros((batch, *shape), np.int64 if k in ('parent', 'owner') else np.float32)
              for k, shape in sizes.items()}
    values.update(job_mask=np.zeros((batch, width), bool), target=np.zeros((batch, 4, steps), np.int64),
                  direction=np.zeros((batch, 4, steps), np.int64))
    for i, (example, plan) in enumerate(records):
        n = len(example['jobs'])
        for key in sizes:
            if key == 'home_time':
                values[key][i, :, :n] = example[key]
            elif key in ('robot', 'home_xy'):
                values[key][i] = example[key]
            else:
                values[key][i, :n] = example[key]
        values['job_mask'][i, :n] = True
        for r in range(4):
            length = len(plan['target'][r])
            values['target'][i, r, :length] = plan['target'][r]
            values['direction'][i, r, :length] = plan['direction'][r]
    return {key: torch.from_numpy(value) for key, value in values.items()}


def ordered_pairs(plans):
    pairs = []
    for i, a in enumerate(plans):
        for j, b in enumerate(plans):
            if a['target'] == b['target'] and a['direction'] == b['direction']:
                continue
            if a['feasible'] and (not b['feasible'] or a['cmax'] < b['cmax'] - 1e-8):
                pairs.append((i, j))
    return pairs


def loss_batch(model, examples, feedback):
    feasible = [e for e in examples if e['teacher']['feasible']]
    if not feasible:
        raise ValueError('supervision batch requires a feasible teacher')
    output = model(collate([(e, e['teacher']) for e in feasible]))
    # Relative teacher quality downweights poorer ownerships of the same layout.
    weights = output['logp'].new_tensor([e['weight'] for e in feasible])
    supervision = -(output['logp'] * weights).sum() / weights.sum()
    route_records, pairs = [], []
    for e in feasible:
        plans = [e['baseline'], e['teacher'], *feedback.get(e['key'], [])]
        offset = len(route_records)
        pairs.extend((a + offset, b + offset) for a, b in ordered_pairs(plans))
        route_records.extend((e, plan) for plan in plans)
    ranking = supervision.new_zeros(())
    correct = 0
    if pairs:
        probabilities = model(collate(route_records))['logp']
        better, worse = torch.tensor(pairs, dtype=torch.long).T
        gap = probabilities[better] - probabilities[worse]
        ranking = F.softplus(.1 - gap).mean()
        correct = int(gap.detach().gt(0).sum())
    return supervision + .1 * ranking, dict(teacher_loss=float(supervision.detach()),
        rank_loss=float(ranking.detach()), correct=int(output['correct']), jobs=int(output['jobs_correct']),
        tokens=int(output['tokens']), rank_correct=correct, rank_pairs=len(pairs))


def epoch(model, examples, feedback, optimizer=None, seed=0):
    model.train(optimizer is not None)
    order = [e for e in examples if e['teacher']['feasible']]
    random.Random(seed).shuffle(order)
    totals, losses = Counter(), []
    started = time.perf_counter()
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(order), BATCH):
            loss, stats = loss_batch(model, order[start:start + BATCH], feedback)
            if not math.isfinite(float(loss.detach())):
                raise RuntimeError('nonfinite route loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            totals.update(stats)
            losses.append(float(loss.detach()))
            if len(losses) % 100 == 0 or start + BATCH >= len(order):
                print('SHARED_BATCH', 'train' if optimizer is not None else 'held',
                      min(start + BATCH, len(order)), '/', len(order),
                      'elapsed_s', round(time.perf_counter() - started, 1), flush=True)
    return dict(loss=mean(losses), teacher_loss=totals['teacher_loss'] / len(losses),
                rank_loss=totals['rank_loss'] / len(losses),
                token_accuracy=totals['correct'] / totals['tokens'],
                job_accuracy=totals['jobs'] / totals['tokens'],
                rank_accuracy=totals['rank_correct'] / totals['rank_pairs'] if totals['rank_pairs'] else None)


def repaired_plan(workspace, example, decoded, index=0):
    lengths = decoded['length'][index].tolist()
    routes = [example['jobs'][decoded['target'][index, r, :length].numpy()] for r, length in enumerate(lengths)]
    bits = [decoded['direction'][index, r, :length].numpy() for r, length in enumerate(lengths)]
    w = workspace.numeric
    routes, bits = _repair_oriented_first(routes, bits, w.points, w.travel, w.parameters, len(w.processing))
    # Structural validation also verifies that repaired routes keep each fixed owner.
    route_record(workspace, example, routes, bits, False, None)
    return routes, bits


def feedback_worker(settings, state):
    prepare_worker()
    global _DECODER
    _DECODER = SharedStateRouteDecoder(**settings)
    _DECODER.load_state_dict(state)
    _DECODER.eval()


def feedback_layout(job):
    item, rows, refresh_seed, sampling = job
    examples = prepare_layout((item, rows))
    workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=_ASSIGNMENT.normalization)
    generated, outcomes, held = {}, Counter(), []
    generator = torch.Generator().manual_seed(refresh_seed + item['geometry_seed'])
    for e in examples:
        if sampling and not e['teacher']['feasible']:
            continue
        plans = []
        for stochastic in ((False, True) if sampling else (False,)):
            with torch.inference_mode():
                decoded = _DECODER.rollout(collate([(e, e['teacher'])]), sample=stochastic, generator=generator)
            routes, bits = repaired_plan(workspace, e, decoded)
            before = workspace.evaluations
            state = workspace.evaluate(routes, bits)
            outcomes['tcp_calls'] += workspace.evaluations - before
            outcomes['generated'] += 1
            outcomes[state.status.value] += 1
            # This repaired sequence is later teacher-forced to recompute logP
            # with gradients. Its recorded TCP score belongs to these same genes.
            plan = route_record(workspace, e, routes, bits, state.feasible,
                                state.value if state.feasible else None)
            plans.append(plan)
        generated[e['key']] = plans
        held.append((plans[0], e['baseline']))
    if not held:
        # Preserve this held layout in the denominator if all its teachers fail.
        return generated, dict(outcomes), None
    best, baseline = min(held, key=lambda pair: (not pair[0]['feasible'], pair[0]['cmax'] or math.inf))
    return generated, dict(outcomes), (best, baseline)


def refresh_feedback(items, rows, settings, model, workers, step, sampling):
    jobs = [(item, rows[item['name']], pipeline.TRAINING_SEED + step, sampling) for item in items]
    results = parallel_layouts(jobs, workers, feedback_worker, feedback_layout,
                              (settings, {key: value.detach().cpu() for key, value in model.state_dict().items()}))
    plans, counts, chosen = {}, Counter(), []
    for generated, outcomes, selected in results:
        plans.update(generated)
        counts.update(outcomes)
        if selected is not None:
            chosen.append(selected)
    return plans, counts, chosen


def held_metrics(chosen):
    both = [(a['cmax'], b['cmax']) for a, b in chosen if a['feasible'] and b['feasible']]
    return dict(held_feasible=sum(a['feasible'] for a, _ in chosen),
                held_wins=sum(a < b - 1e-8 for a, b in both),
                held_ties=sum(abs(a - b) <= 1e-8 for a, b in both),
                held_losses=sum(a > b + 1e-8 for a, b in both),
                held_gained=sum(a['feasible'] and not b['feasible'] for a, b in chosen),
                held_lost=sum(b['feasible'] and not a['feasible'] for a, b in chosen),
                held_mean_cmax_s=mean(a['cmax'] for a, _ in chosen if a['feasible'])
                    if any(a['feasible'] for a, _ in chosen) else None)


def checkpoint_key(metrics):
    return (metrics['held_feasible'], metrics['held_wins'] - metrics['held_losses'] +
            metrics['held_gained'] - metrics['held_lost'], -(metrics['held_mean_cmax_s'] or math.inf))


def write_history(checkpoint):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=HISTORY_FIELDS, lineterminator='\n')
    writer.writeheader()
    for row in checkpoint['history']:
        writer.writerow(dict(row, selected=int(row['epoch'] == checkpoint['selected_epoch'])))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(OUTPUT / 'training_history.csv', stream.getvalue())


def train(workers, train_threads):
    source, items, rows, held_ids, stats = teacher_inputs()
    split = source['settings']
    norm = split['normalization']
    model_settings = dict(hidden=64, time_ref=norm['time_ref'], empty_speed=pipeline.CONFIG.empty_speed,
                          span=(20., 12.))
    settings = dict(model=model_settings, epochs=EPOCHS, feedback_every=REFRESH, feedback_candidates=2,
                    seed=pipeline.TRAINING_SEED, learning_rate=3e-4, rank_weight=.1, rank_margin=.1,
                    training_layouts=split['training_layouts'], held_train_layouts=split['held_train_layouts'],
                    selection_layouts=held_ids, **pipeline.dispatch_metadata())
    checkpoint = torch.load(MODEL, map_location='cpu', weights_only=True) if MODEL.exists() else None
    if checkpoint is not None and checkpoint['settings'] != settings:
        raise ValueError('saved shared-state training settings differ')
    if checkpoint is not None and len(checkpoint['history']) == EPOCHS:
        write_history(checkpoint)
        return
    ordered = split['training_layouts'] + split['held_train_layouts']
    data = parallel_layouts([(items[name], rows[name]) for name in ordered], workers, prepare_worker, prepare_layout)
    # Workers return in completion order. Join by layout ID so none of the
    # 300 held TRAIN layouts can enter gradient training.
    by_name = {group[0]['key'][0]: group for group in data}
    training = [e for name in split['training_layouts'] for e in by_name[name]]
    held = [e for name in split['held_train_layouts'] for e in by_name[name]]
    torch.manual_seed(pipeline.TRAINING_SEED)
    model = SharedStateRouteDecoder(**model_settings)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    history, feedback, best_key, best_state, selected = [], {}, None, None, 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint['last_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        history, feedback = checkpoint['history'], checkpoint['feedback']
        best_key, best_state, selected = checkpoint['best_key'], checkpoint['best_state'], checkpoint['selected_epoch']
    for step in range(len(history) + 1, EPOCHS + 1):
        start = time.perf_counter()
        calls, metrics = Counter(), {}
        # Epochs 1-4 pretrain from teachers. Each later block optimizes the
        # previous refresh's actual generated routes and their TCP outcomes.
        with _torch_threads(pipeline.base.resource_info(train_threads)['cpu_workers']):
            fitting = epoch(model, training, feedback, optimizer, pipeline.TRAINING_SEED + step)
            evaluation = epoch(model, held, {}, seed=pipeline.TRAINING_SEED)
        if step % REFRESH == 0:
            model.eval()
            if step < EPOCHS:
                feedback, calls, _ = refresh_feedback([items[n] for n in split['training_layouts']], rows,
                                                      model_settings, model, workers, step, True)
            _, held_calls, chosen = refresh_feedback([items[n] for n in held_ids], rows, model_settings,
                                                      model, workers, 0, False)
            metrics = held_metrics(chosen)
            metrics['held_tcp_calls'] = held_calls['tcp_calls']
            key = (*checkpoint_key(metrics), -evaluation['loss'])
            if best_key is None or key > tuple(best_key):
                best_key, selected = key, step
                best_state = copy.deepcopy(model.state_dict())
        row = dict(epoch=step, train_loss=fitting['loss'], held_loss=evaluation['loss'],
                   train_teacher_loss=fitting['teacher_loss'], train_rank_loss=fitting['rank_loss'],
                   held_token_accuracy=evaluation['token_accuracy'], held_job_accuracy=evaluation['job_accuracy'],
                   held_rank_accuracy=evaluation['rank_accuracy'], feedback_candidates=calls['generated'],
                   feedback_tcp_calls=calls['tcp_calls'], epoch_s=time.perf_counter() - start, **metrics)
        history.append(row)
        checkpoint = dict(settings=settings, history=history, selected_epoch=selected, best_key=best_key,
                          best_state=best_state, last_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
                          feedback=feedback, teacher_stats=stats)
        pipeline._save_assignment_checkpoint(MODEL, checkpoint)
        write_history(checkpoint)
        print('SHARED_EPOCH', json.dumps(row), flush=True)


def load_model():
    checkpoint = torch.load(MODEL, map_location='cpu', weights_only=True)
    if len(checkpoint['history']) != EPOCHS or checkpoint['best_state'] is None:
        raise ValueError('initialization validation requires the completed 24-epoch training')
    model = SharedStateRouteDecoder(**checkpoint['settings']['model'])
    model.load_state_dict(checkpoint['best_state'])
    return model.eval(), checkpoint


def validation_worker():
    prepare_worker()
    global _DECODER
    _DECODER, _ = load_model()


def initial_state(workspace):
    start, before = time.perf_counter(), workspace.evaluations
    graph = initial_assignment_graph(workspace)
    layout = layout_features(workspace, _ASSIGNMENT)
    with torch.inference_mode():
        probabilities = _ASSIGNMENT(graph).softmax(1).numpy()
    evaluated = []
    # Exactly the existing ownership generator and seed, one greedy route per
    # candidate. Post-dispatch repairs that could reassign atoms are excluded.
    for _, owners in _legacy_ownerships(probabilities, pipeline.SEED):
        example = ownership_features(workspace, owners, layout)
        empty = dict(target=[[] for _ in range(4)], direction=[[] for _ in range(4)])
        with torch.inference_mode():
            decoded = _DECODER.rollout(collate([(example, empty)]))
        routes, bits = repaired_plan(workspace, example, decoded)
        state = workspace.evaluate(routes, bits)
        evaluated.append(state)
    best = max(evaluated, key=_state_score)
    return Initialization(best, len(evaluated), workspace.evaluations - before, 0, time.perf_counter() - start)


def initialization_job(item):
    row = comparison.layout_key(item)
    try:
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=_ASSIGNMENT.normalization)
        initial = initial_state(workspace)
        state = initial.state
        counts = Counter(saved.native_code for saved in workspace._evaluated.values())
        row.update(status=state.status.value, native_code=state.native_code,
                   initial_cmax_s=state.value if state.feasible else None, initialization_s=initial.seconds,
                   candidates=initial.candidates, tcp_evaluations=initial.evaluations,
                   feasible_candidates=counts[0], conflict_candidates=counts[1], deadlock_candidates=counts[2],
                   numeric_failure_candidates=counts[4], routes=json.dumps([[workspace.numeric.ids[j] for j in lane]
                       for lane in state.routes]), directions=json.dumps([lane.tolist() for lane in state.bits]), error='')
    except Exception as error:
        row['error'] = repr(error)
    return row


def read_initial(items):
    by_id = {item['name']: item for item in items}
    return {r['layout_id']: r for r in pipeline.experiment.read_rows('initial_validation', directory=OUTPUT)
            if not r.get('error') and r['layout_id'] in by_id and comparison.matching_layout(r, by_id[r['layout_id']])}


def validate_initial(workers):
    items = pipeline.validation_inputs()
    saved = read_initial(items)
    environment = pipeline.experiment.json_text(pipeline.base.resource_info(workers))
    def save(row):
        row['runtime_environment'] = environment
        pipeline.experiment.append_row('initial_validation', row, directory=OUTPUT, fieldnames=INIT_FIELDS)
        if not row.get('error'):
            saved[row['layout_id']] = row
        print('SHARED_INITIAL', len(saved), row['layout_id'], row.get('error', ''), flush=True)
    pipeline._run_assignment_jobs([i for i in items if i['name'] not in saved], set(), workers,
                                  validation_worker, initialization_job, save)
    if len(saved) != 500:
        raise RuntimeError('initialization validation has unfinished layouts')


def initial_groups(items):
    new = {}
    for name, row in read_initial(items).items():
        viable = row['status'] == 'FEASIBLE'
        new[name] = {**row, 'initial_feasible': int(viable), 'initial_cmax_s':
                     float(row['initial_cmax_s']) if viable else None}
    return {'new': new, 'rank': rank.read_validation(items), 'original': comparison.read_gnn(items),
            'hga': comparison.read_hga(items)}


def initialization_improved(items):
    groups = initial_groups(items)
    new, reference = groups['new'], groups['rank']
    if len(new) != 500 or len(reference) != 500:
        return False
    values = [r['initial_cmax_s'] for r in new.values() if r['initial_feasible']]
    baseline = [r['initial_cmax_s'] for r in reference.values() if r['initial_feasible']]
    paired = comparison.paired_stats(new, reference, list(new), 'initial')
    return bool(values and len(values) >= len(baseline) and paired['wins'] - paired['losses'] >= 25
                and mean(values) < mean(baseline))


def vns_job(item):
    row = dict(split='validation', **comparison.layout_key(item), gat_layers=2, seed=pipeline.SEED,
               evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id)
    try:
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=_ASSIGNMENT.normalization)
        initial = initial_state(workspace)
        metrics, _ = pipeline._assignment_vns_result(workspace, initial, VNS6,
                                                    'GNN-Init + VNS-6 + TCP', collect_tcp=True)
        row.update(metrics, error='')
        row.pop('solution', None)
    except Exception as error:
        row['error'] = repr(error)
    return row


def validate_vns(workers):
    items = pipeline.validation_inputs()
    if not initialization_improved(items):
        print('SHARED_INITIAL_NOT_IMPROVED: VNS-6 skipped', flush=True)
        return
    done = rank.read_validation(items, directory=OUTPUT)
    environment = pipeline.experiment.json_text(pipeline.base.resource_info(workers))
    def save(row):
        row['runtime_environment'] = environment
        pipeline.experiment.append_row('validation', row, directory=OUTPUT,
                                       fieldnames=rank.VALIDATION_FIELDS, allow_shards=True)
        print('SHARED_VNS', row['layout_id'], row.get('error', ''), flush=True)
    pipeline._run_assignment_jobs([i for i in items if i['name'] not in done], set(), workers,
                                  validation_worker, vns_job, save)
    if len(rank.read_validation(items, directory=OUTPUT)) != 500:
        raise RuntimeError('VNS-6 validation has unfinished layouts')


def summarize():
    items = pipeline.validation_inputs()
    groups = initial_groups(items)
    names = dict(new=METHOD, rank='Cmax-Rank GNN', original='原始 GNN', hga='HGA-Revised-K5')
    complete = len(groups['new']) == 500
    lines = ['# 固定归属四机器人共享状态路线解码', '', f"初始化完成 {len(groups['new'])}/500 组。",
             'Cmax 与耗时单位均为秒。训练使用既有 TRAIN 内部 2700/300 划分，检查点使用固定 60 组分层留出排样。', '',
             '| 方法 | 初始可行数 | 初始 Cmax 均值 / 中位数 | 初始化平均耗时 |', '|---|---:|---:|---:|']
    for name, rows in groups.items():
        values = [r['initial_cmax_s'] for r in rows.values() if r['initial_feasible']]
        times = [float(r['initialization_s']) for r in rows.values()]
        lines.append(f'| {names[name]} | {len(values)}/{len(rows)} | {comparison.mean_median(values)} | '
                     f'{comparison.fmt(mean(times) if times else None)} |')
    if complete:
        lines += ['', '| 初始化对照 | 共同可行 | 胜 / 平 / 负 | 平均差（新减对照） |', '|---|---:|---:|---:|']
        for name in ('rank', 'original', 'hga'):
            result = comparison.paired_stats(groups['new'], groups[name], list(groups['new']), 'initial')
            lines.append(f"| {names[name]} | {result['both']} | {result['wins']} / {result['ties']} / "
                         f"{result['losses']} | {comparison.fmt(result['mean_gap'])} |")
        counts = {key: sum(int(r[key]) for r in groups['new'].values()) for key in
                  ('tcp_evaluations', 'feasible_candidates', 'conflict_candidates', 'deadlock_candidates',
                   'numeric_failure_candidates')}
        lines += ['', '完整候选 TCP 统计', '', '```json', json.dumps(counts, ensure_ascii=False), '```']
    final = rank.read_validation(items, directory=OUTPUT)
    improved = initialization_improved(items) if complete else False
    if final:
        lines += ['', '| 方法 | 最终可行数 | 最终 Cmax 均值 / 中位数 | 搜索均时 | 总均时 |', '|---|---:|---:|---:|---:|']
        for name, rows in {'new': final, **{k: v for k, v in groups.items() if k != 'new'}}.items():
            values = [r['final_cmax_s'] for r in rows.values() if r['final_feasible']]
            lines.append(f'| {names[name]} | {len(values)}/{len(rows)} | {comparison.mean_median(values)} | '
                         f"{mean(r['search_s'] for r in rows.values()):.2f} | {mean(r['total_s'] for r in rows.values()):.2f} |")
        for name in ('rank', 'original', 'hga'):
            p = comparison.paired_stats(final, groups[name], list(final), 'final')
            lines.append(f"最终相对 {names[name]}，共同可行 {p['both']} 组，胜/平/负 {p['wins']}/{p['ties']}/{p['losses']}，"
                         f"胜率 {p['wins'] / p['both']:.2%}，平均差 {comparison.fmt(p['mean_gap'])}。")
        gains = [r['initial_cmax_s'] - r['final_cmax_s'] for r in final.values()
                 if r['initial_feasible'] and r['final_feasible']]
        lines.append(f'VNS-6 在初末均可行排样上的平均改善为 {comparison.fmt(mean(gains) if gains else None)}。')
    if MODEL.exists():
        ck = torch.load(MODEL, map_location='cpu', weights_only=True)
        lines += ['', f"训练完成 {len(ck['history'])}/24 轮，原生 TCP 检查选中第 {ck['selected_epoch']} 轮。"]
        if ck['selected_epoch']:
            record = ck['history'][ck['selected_epoch'] - 1]
            lines.append(f"选中轮留出动作准确率 {record['held_token_accuracy']:.2%}，焊缝顺序准确率 "
                         f"{record['held_job_accuracy']:.2%}，TCP 留出可行 {record['held_feasible']}/60。")
            conditional = record['held_token_accuracy'] / max(record['held_job_accuracy'], 1e-12)
            lines.append(f"教师前缀下，选中轮焊缝选择错误率为 {1 - record['held_job_accuracy']:.2%}，"
                         f"焊缝选对时方向准确率为 {conditional:.2%}。")
            first = next((r for r in ck['history'] if r.get('held_feasible') is not None), None)
            if first:
                lines.append(f"固定 60 组留出检查中，首个检查点可行数 {first['held_feasible']}，"
                             f"选中检查点可行数 {record['held_feasible']}。")
        refreshed = [r for r in ck['history'] if r['feedback_candidates']]
        lines.append(f"模型完整路线反馈累计调用 TCP {sum(r['feedback_tcp_calls'] for r in refreshed)} 次。"
                     '教师和基线的保存分数被直接复用。排序概率在修复后的完整路线重新计算，编码器使用冻结的 Cmax-Rank 特征。')
        if complete and not improved:
            lines.append('完整 VALIDATION 的初始化质量未达到要求。应结合上面的焊缝选择、方向准确率、'
                         '固定留出 TCP 可行数及独立验证可行率判断错误来源。'
                         '本实验同时引入共享状态和 TCP 反馈，单次结果无法独立归因二者的效果。'
                         '即使教师前缀模仿改善，自主生成的完整路线仍需以真实 TCP 结果判断泛化。')
    keep = False
    if complete and improved and len(final) == 500:
        p = comparison.paired_stats(final, groups['rank'], list(final), 'final')
        keep = (sum(r['final_feasible'] for r in final.values()) >=
                sum(r['final_feasible'] for r in groups['rank'].values()) and p['mean_gap'] is not None
                and p['mean_gap'] < 0 and p['wins'] > p['losses'])
    lines += ['', '初始化要求可行数不降低、配对胜减负至少 25 组且均值降低。',
              '初始化达到要求，进入原预算 VNS-6。' if improved else
              '初始化尚未达到要求，VNS-6 保持停止。',
              '保留判断等待完整验证结果。' if not complete or (improved and len(final) < 500) else
              '初始化与最终配对质量均有收益，建议保留新解码器。' if keep else
              '继续保留现有 Cmax-Rank 初始化。',
              '耗时取各方法原始实测记录，新方法每个进程首例包含即时编译开销。']
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(OUTPUT / 'summary.md', '\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('status', 'train', 'initial', 'vns', 'summary', 'all'), default='all')
    parser.add_argument('--workers', type=int, default=56)
    parser.add_argument('--train-threads', type=int, default=4)
    args = parser.parse_args()
    pipeline.base.cpu_limit(args.workers)
    pipeline.base.cpu_limit(args.train_threads)
    if args.stage == 'status':
        teacher_inputs()
        print('SHARED_STATUS', 'completed_initial', len(read_initial(pipeline.validation_inputs())), flush=True)
        return
    if args.stage in ('all', 'train'):
        train(args.workers, args.train_threads)
    if args.stage in ('all', 'initial'):
        validate_initial(args.workers)
    if args.stage in ('all', 'vns'):
        validate_vns(args.workers)
    summarize()


if __name__ == '__main__':
    main()

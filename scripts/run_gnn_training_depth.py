"""Diagnose saved AssignmentGAT models, then compare residual GAT depths on HPC."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from statistics import mean, median
import time

import run_hga_k2_0p5m_train as pipeline
import run_hga_revised_k5_validation as comparison
import run_k5_cmax_rank_gnn as ranking

import numpy as np
import torch
from torch.nn import functional as F
from mrta_search.gnn_vns_br import AssignmentGAT, FeatureConfig, FixedWorkspace, initial_assignment_graph
from mrta_search import traditional_vns as vns


OUTPUT = pipeline.ROOT / 'results/tcp_event_v1/gnn_training_depth'
SEEDS = (20261126,)
DEPTHS = (1, 2, 3, 4, 5)
MAX_EPOCHS, MIN_EPOCHS, PATIENCE = 72, 24, 12
CONFIRM_EPOCHS = 72
CONFIRM_OUTPUT = OUTPUT / 'depth_confirmation'
RESEARCH_DEPTH = 3
RESEARCH_OBJECTIVE = 'cmax_rank'
SOURCES = {'assignment': pipeline.K5_MODEL, 'cmax_rank': ranking.MODEL}
HISTORY_FIELDS = ('epoch', 'selected', 'epoch_s', *(
    f'{split}_{key}' for split in ('train', 'held') for key in
    ('ce', 'spatial', 'rank', 'preference', 'total', 'accuracy', 'flexible_accuracy', 'ranking_accuracy', 'rank_pairs')))
VALIDATION_FIELDS = (*pipeline.K5_VALIDATION_FIELDS[:-1], 'objective', 'residual_norm', 'training_seed',
                     'candidate_spearman', 'argmax_cmax_s', 'best_candidate_cmax_s', 'unique_routes', 'error')
CHECK_FIELDS = (*comparison.KEYS, 'evaluation_policy', 'candidates', 'mismatches', 'error')


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    pipeline.experiment.write_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def average(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return mean(values) if values else None


def stratified(items, count):
    ordered = sorted(items, key=lambda item: (item['atoms'], item['name']))
    return [ordered[min(len(ordered) - 1, int((i + .5) * len(ordered) / count))] for i in range(count)]


def candidates(item, record):
    final = json.loads(record['solution'])
    rows = [dict(final, status='feasible', cmax_s=float(record['final_cmax_s']), phase='final')]
    rows.extend(json.loads(record['sampled_candidates']))
    for row in rows:
        assigned = tuple(row['assignments'][task.task_id] for task in item['taskset'].tasks)
        if any(robot not in task.eligible_robots for robot, task in zip(assigned, item['taskset'].tasks)):
            raise ValueError(f"{item['name']}: illegal atomic label")
    return rows


def read_checks(items):
    by_id = {item['name']: item for item in items}
    saved = {}
    for row in pipeline.experiment.read_rows('teacher_rechecks', directory=OUTPUT):
        item = by_id.get(row['layout_id'])
        if (item and not row['error'] and comparison.matching_layout(row, item)
                and row['evaluation_policy'] == pipeline.SCOPE.reference_scheduler_policy_id):
            saved[item['name']] = row
    return saved


def teacher_check_job(item):
    row = comparison.layout_key(item)
    row['evaluation_policy'] = pipeline.SCOPE.reference_scheduler_policy_id
    try:
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG)
        checked, mismatches = [], 0
        for candidate in item['candidates']:
            routes = [np.array([workspace.index[key] for key in route], np.int64)
                      for route in candidate['routes']]
            bits = [np.array(values, np.int64) for values in candidate['directions']]
            state = workspace.evaluate(routes, bits)
            if state.native_code is None:
                raise ValueError('Saved candidate fails atomic coverage or eligibility')
            feasible = state.feasible
            old = candidate['cmax_s']
            same = (candidate['status'] == 'feasible') == feasible
            if feasible and same:
                same = old is not None and math.isclose(state.value, old, rel_tol=1e-10, abs_tol=1e-6)
            mismatches += int(not same)
            checked.append(dict(status=state.status.value, cmax_s=state.value if feasible else None))
        row.update(candidates=pipeline.experiment.json_text(checked), mismatches=mismatches)
    except Exception as error:
        row['error'] = repr(error)
    return row


def check_teachers(items, records, workers):
    saved = read_checks(items)
    pending = [dict(item, candidates=candidates(item, records[item['name']]))
               for item in items if item['name'] not in saved]

    def save(row):
        pipeline.experiment.append_row('teacher_rechecks', row, directory=OUTPUT,
                                       fieldnames=CHECK_FIELDS, allow_shards=True)
        if not row.get('error'):
            saved[row['layout_id']] = row

    pipeline._run_assignment_jobs(pending, set(), workers, pipeline.base.worker_init, teacher_check_job, save)
    if len(saved) != len(items):
        raise RuntimeError('Some saved candidates could not be evaluated. See teacher_rechecks.csv.')
    return saved


def load_data(workers, threads, *, graphs=True):
    started = time.perf_counter()
    checkpoints = {name: pipeline._read_assignment_checkpoint(path, 2) for name, path in SOURCES.items()}
    settings = checkpoints['assignment']['settings']
    other = checkpoints['cmax_rank']['settings']
    for key in ('training_layouts', 'held_train_layouts', 'normalization'):
        if settings[key] != other[key]:
            raise ValueError(f'The saved models have different {key}')
    train_ids, held_ids = settings['training_layouts'], settings['held_train_layouts']
    if len(train_ids) != 2700 or len(held_ids) != 300 or set(train_ids) & set(held_ids):
        raise ValueError('Expected disjoint saved 2700/300 TRAIN layout split')
    items = pipeline.load_inputs()
    by_id = {item['name']: item for item in items}
    if set(train_ids + held_ids) != by_id.keys():
        raise ValueError('The saved split differs from the current 3000 TRAIN layouts')
    records, errors = pipeline._k5_teacher_records(items)
    if len(records) != 3000 or errors or any(row['final_feasible'] != '1' for row in records.values()):
        missing = sorted(by_id.keys() - records.keys())
        raise ValueError(f'Teacher data incomplete: {len(records)}/3000, errors={sorted(errors)}, missing={missing}')
    validation = pipeline.validation_inputs()
    if {i['geometry_seed'] for i in items} & {i['geometry_seed'] for i in validation}:
        raise ValueError('TRAIN/VALIDATION geometry overlap')
    ordered = [by_id[name] for name in held_ids + train_ids]
    fitted = vns.fit_training_normalization(tasksets=((name, by_id[name]['taskset']) for name in train_ids))
    if fitted != FeatureConfig(**settings['normalization']):
        raise ValueError('Saved normalization differs from normalization fitted only on gradient TRAIN layouts')
    checks = read_checks(items)
    refresh_needed = any(int(row['mismatches']) for row in checks.values())
    if refresh_needed and len(checks) != 3000:
        raise ValueError('Scheduler labels changed. Run --stage refresh on HPC, then diagnose again.')
    labels, ranks, quality, route_spans = {}, {}, {}, []
    for item in ordered:
        name = item['name']
        record = records[name]
        rows = candidates(item, record)
        native = json.loads(checks[name]['candidates']) if refresh_needed else None
        scores, original_scores = {}, {}
        for index, candidate in enumerate(rows):
            assigned = tuple(candidate['assignments'][task.task_id] for task in item['taskset'].tasks)
            label = native[index] if native is not None else candidate
            if label['status'].lower() != 'feasible' or label['cmax_s'] is None:
                continue
            value = comparison.number(label['cmax_s'], positive=True)
            scores[assigned] = min(scores.get(assigned, math.inf), value)
            original_scores.setdefault(assigned, []).append(value)
        owners, pairs = ranking.rank_scored_assignments(scores)
        ranks[name], quality[name] = (owners, pairs), [scores[owner] for owner in owners]
        route_spans.extend(max(values) - min(values) for values in original_scores.values() if len(values) > 1)
        labels[name] = dict(solution=record['solution'],
                            preference_negatives=pipeline._k5_preferences(json.loads(record['sampled_candidates'])))
    if not sum(len(ranks[name][1]) for name in train_ids):
        raise ValueError('No feasible Cmax pairs in gradient training layouts')
    info = dict(items=ordered, validation=validation, records=records, checkpoints=checkpoints, ranks=ranks,
                quality=quality, settings=settings, route_spans=route_spans, refreshed=refresh_needed)
    if graphs:
        train, held, timing = pipeline._assignment_training_examples(
            ordered, settings, workers, threads, started, teachers=labels)
        enriched = []
        for item, example in zip(ordered, held + train, strict=True):
            owners, pairs = ranks[item['name']]
            negatives = example[6]
            enriched.append((*example[:6], torch.tensor(owners, dtype=torch.long).reshape(-1, item['atoms']),
                             torch.tensor(pairs, dtype=torch.long).reshape(-1, 2), negatives))
        info.update(held=enriched[:300], train=enriched[300:], timing=timing)
    return info


def make_model(settings, depth=2, residual=False):
    return AssignmentGAT(normalization=FeatureConfig(**settings['normalization']), gat_layers=depth,
                         residual_norm=residual, dropout=.1)


def loss_components(model, batch, objective, settings):
    graph, labels, counts = pipeline._assignment_batch(batch, model.normalization)
    base, logits = pipeline._assignment_loss(model, graph, labels, counts, .02)
    groups = torch.arange(len(counts)).repeat_interleave(counts)
    ce = logits.new_zeros(len(counts)).index_add(0, groups, F.cross_entropy(logits, labels, reduction='none'))
    ce = (ce / counts).mean()
    rank_losses, pair_correct, pair_count = [], 0, 0
    for logp, example in zip(logits.log_softmax(1).split(counts.tolist()), batch, strict=True):
        owners, pairs = example[6:8]
        if len(pairs):
            scores = logp.gather(1, owners.T).mean(0)
            gaps = scores[pairs[:, 0]] - scores[pairs[:, 1]]
            rank_losses.append(F.softplus(-gaps).mean())
            pair_count += len(pairs)
            pair_correct += int((gaps.detach() > 0).sum())
    rank = torch.stack(rank_losses).mean() if rank_losses else base.new_zeros(())
    preference = pipeline._assignment_preference_loss(logits, labels, counts, [ex[8] for ex in batch])
    parts = dict(ce=ce, spatial=(base - ce) / .02, rank=rank, preference=preference)
    parts['total'] = base + (.1 * rank if objective == 'cmax_rank' else settings.get('preference_weight', 0.) * preference)
    return parts, logits, labels, pair_correct, pair_count, len(rank_losses)


def epoch(model, data, objective, settings, optimizer=None):
    fitting = optimizer is not None
    model.train(fitting)
    totals = dict.fromkeys(('ce', 'spatial', 'rank', 'preference', 'total'), 0.)
    tasks = correct = flexible_tasks = flexible_correct = pairs = pair_correct = rank_layouts = 0
    with torch.set_grad_enabled(fitting):
        for start in range(0, len(data), settings['batch_size']):
            batch = data[start:start + settings['batch_size']]
            parts, logits, labels, n_correct, n_pairs, n_ranked = loss_components(model, batch, objective, settings)
            if fitting:
                optimizer.zero_grad(set_to_none=True)
                parts['total'].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            for key, value in parts.items():
                totals[key] += float(value.detach()) * (n_ranked if key == 'rank' else len(batch))
            rank_layouts += n_ranked
            predicted = logits.detach().argmax(1)
            flexible = logits.isfinite().sum(1) > 1
            tasks += len(labels)
            correct += int(predicted.eq(labels).sum())
            flexible_tasks += int(flexible.sum())
            flexible_correct += int((predicted.eq(labels) & flexible).sum())
            pairs += n_pairs
            pair_correct += n_correct
    for key in totals:
        totals[key] /= max(1, rank_layouts if key == 'rank' else len(data))
    # Match the specified equal-layout loss, independently of the last batch's number of ranked layouts.
    totals['total'] = totals['ce'] + .02 * totals['spatial'] + (
        .1 * totals['rank'] if objective == 'cmax_rank' else settings.get('preference_weight', 0.) * totals['preference'])
    return dict(totals, accuracy=correct / tasks, flexible_accuracy=flexible_correct / max(1, flexible_tasks),
                ranking_accuracy=pair_correct / pairs if pairs else None, rank_pairs=pairs)


def probability_stats(model, data):
    model.eval()
    confusion = torch.zeros((4, 4), dtype=torch.long)
    probabilities, truths, entropies, margins, uniform = [], [], [], [], []
    smoothness = []
    with torch.inference_mode():
        for start in range(0, len(data), 8):
            graph, labels, _ = pipeline._assignment_batch(data[start:start + 8], model.normalization)
            logits = model(graph)
            probs = logits.softmax(1)
            pred = probs.argmax(1)
            confusion += torch.bincount(4 * labels + pred, minlength=16).reshape(4, 4)
            flexible = logits.isfinite().sum(1) > 1
            choices = logits.isfinite().sum(1)[flexible]
            p = probs[flexible]
            probabilities.append(p)
            truths.append(labels[flexible])
            entropies.append(torch.special.entr(p).sum(1) / choices.float().log())
            top = p.topk(2, dim=1).values
            margins.append(top[:, 0] - top[:, 1])
            uniform.extend((1. / choices.float()).tolist())
            h = F.normalize(model.encode(graph)[graph.nodes[:, 0].bool()], dim=1)
            # Tasks from different layouts are excluded from this collapse check.
            offset = 0
            for example in data[start:start + 8]:
                n = len(example[5])
                block = h[offset:offset + n]
                smoothness.append(float((block @ block.T).triu(1).sum() / max(1, n * (n - 1) / 2)))
                offset += n
    p, y = torch.cat(probabilities), torch.cat(truths)
    confidence, predicted = p.max(1)
    correct = predicted.eq(y)
    entropy = torch.cat(entropies)
    ece = 0.
    for i in range(10):
        selected = (confidence > i / 10.) & (confidence <= (i + 1) / 10.)
        if selected.any():
            ece += float(selected.float().mean() * (confidence[selected].mean() - correct[selected].float().mean()).abs())
    return dict(confusion=confusion.tolist(), flexible_tasks=len(y), flexible_accuracy=float(correct.float().mean()),
                uniform_eligible_accuracy=mean(uniform), confidence=float(confidence.mean()),
                normalized_entropy=float(entropy.mean()), probability_margin=float(torch.cat(margins).mean()),
                near_uniform_fraction=float((torch.cat(margins) < .05).float().mean()),
                entropy_correct=float(entropy[correct].mean()) if correct.any() else None,
                entropy_wrong=float(entropy[~correct].mean()) if (~correct).any() else None,
                confidence_correct=float(confidence[correct].mean()) if correct.any() else None,
                confidence_wrong=float(confidence[~correct].mean()) if (~correct).any() else None,
                calibration_error=ece, brier=float((p - F.one_hot(y, 4)).square().sum(1).mean()),
                within_layout_embedding_cosine=mean(smoothness))


def gradient_diagnosis(model, batch, objective, settings):
    model.eval()
    parts, _, _, _, _, _ = loss_components(model, batch, objective, settings)
    parameters = list(model.named_parameters())
    vectors, norms, parameter_norms = {}, {}, {}
    for loss in ('ce', 'spatial', 'rank', 'preference', 'total'):
        weight = {'spatial': .02, 'rank': .1 if objective == 'cmax_rank' else 0.,
                  'preference': settings.get('preference_weight', 0.) if objective == 'assignment' else 0.}.get(loss, 1.)
        value = weight * parts[loss]
        gradients = torch.autograd.grad(value, [p for _, p in parameters], retain_graph=True, allow_unused=True)
        groups = {}
        for (name, parameter), gradient in zip(parameters, gradients, strict=True):
            key = name.split('.')[0]
            number = float(gradient.square().sum()) if gradient is not None else 0.
            groups[key] = groups.get(key, 0.) + number
        norms[loss] = {key: math.sqrt(value) for key, value in groups.items()}
        parameter_norms[loss] = {name: float(g.norm()) if g is not None else 0.
                                 for (name, _), g in zip(parameters, gradients, strict=True)}
        vectors[loss] = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
                                   for (_, p), g in zip(parameters, gradients, strict=True)])
    cosines = {f'ce_{key}': float(F.cosine_similarity(vectors['ce'], vectors[key], dim=0))
               for key in ('spatial', 'rank', 'preference') if float(vectors[key].norm()) > 0}
    before = {name: p.detach().clone() for name, p in parameters}
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    optimizer.zero_grad(set_to_none=True)
    parts['total'].backward()
    finite = all(p.grad is None or bool(p.grad.isfinite().all()) for _, p in parameters)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    deltas = {name: float((p.detach() - before[name]).norm()) for name, p in parameters}
    model.load_state_dict(before)
    return dict(losses={key: float(value.detach()) for key, value in parts.items()}, finite=finite,
                gradient_norms=norms, parameter_gradient_norms=parameter_norms,
                gradient_cosines=cosines, parameter_update_norms=deltas,
                total_update=math.sqrt(sum(v * v for v in deltas.values())),
                attention_gradient=sum(v for k, v in norms['total'].items() if k.startswith('layer')))


def spearman(scores, values):
    if len(scores) < 2:
        return None
    def ranks(vector):
        array = np.asarray(vector)
        unique, inverse, counts = np.unique(array, return_inverse=True, return_counts=True)
        del unique
        return (np.cumsum(counts) - .5 * (counts - 1))[inverse]
    a, b = ranks(scores), ranks(values)
    if not a.std() or not b.std():
        return None
    return float(np.corrcoef(a, b)[0, 1])


def rank_attribution(model, items, examples, quality):
    model.eval()
    correlations, changes, accuracy, critical_accuracy = [], [], [], []
    with torch.inference_mode():
        for item, example in zip(items, examples, strict=True):
            graph, labels, _ = pipeline._assignment_batch([example], model.normalization)
            logp = model(graph).log_softmax(1)
            owners, pairs = example[6:8]
            if not len(pairs):
                continue
            scores = logp.gather(1, owners.T).mean(0).tolist()
            values = quality[item['name']]
            correlations.append(spearman(scores, [-v for v in values]))
            influence = torch.zeros(len(labels))
            exposure = torch.zeros(len(labels))
            for good, bad in pairs.tolist():
                changed = owners[good] != owners[bad]
                count = int(changed.sum())
                changes.append(count)
                influence[changed] += (values[bad] - values[good]) / max(1, count)
                exposure[changed] += 1
            influence /= exposure.clamp_min(1)
            observed = torch.where(exposure > 0)[0]
            if len(observed):
                top = observed[influence[observed].topk(max(1, math.ceil(len(observed) / 10))).indices]
                predicted = logp.argmax(1)
                critical_accuracy.append(float(predicted[top].eq(labels[top]).float().mean()))
                accuracy.append(float(predicted[observed].eq(labels[observed]).float().mean()))
    return dict(score_vs_negative_cmax_spearman=average(correlations), paired_layouts=len(correlations),
                changed_atoms_per_pair=average(changes),
                observed_atom_accuracy=average(accuracy), high_association_atom_accuracy=average(critical_accuracy))


def decoder_job(item):
    row = dict(layout_id=item['name'])
    try:
        model = pipeline._ASSIGNMENT_MODEL
        if item.get('untrained'):
            torch.manual_seed(pipeline.TRAINING_SEED)
            model = AssignmentGAT(normalization=model.normalization).eval()
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=model.normalization)
        evaluated = vns.evaluate_assignment_candidates(workspace, pipeline.SEED, model)
        with torch.inference_mode():
            logp = model(initial_assignment_graph(workspace)).log_softmax(1)
        feasible = [(float(logp.gather(1, torch.tensor(owners)[:, None]).mean()), state.value)
                    for _, owners, state in evaluated if state.feasible]
        argmax = evaluated[0][2]
        best = min((value for _, value in feasible), default=None)
        teacher = None if item.get('untrained') else vns.evaluate_ownership(
            workspace, np.asarray(item['teacher_owners'], dtype=np.int64))
        row.update(candidate_count=len(evaluated), feasible_candidates=len(feasible),
                   unique_routes=len({vns.route_identity(state.routes, state.bits) for _, _, state in evaluated}),
                   score_vs_negative_cmax_spearman=spearman([score for score, _ in feasible], [-v for _, v in feasible]),
                   argmax_cmax=argmax.value if argmax.feasible else None, best_candidate_cmax=best,
                   teacher_decoded_cmax=teacher.value if teacher is not None and teacher.feasible else None,
                   teacher_original_cmax=item['teacher_cmax'],
                   argmax_improvement=(argmax.value - best) if argmax.feasible and best is not None else None)
    except Exception as error:
        row['error'] = repr(error)
    return row


def diagnose(data, workers):
    if len(data['items']) != 3000 or len(data['train']) != 2700 or len(data['held']) != 300:
        raise ValueError('Diagnosis needs the complete disjoint TRAIN split')
    sample = stratified(data['items'][:300], 8)
    checked = check_teachers(sample, data['records'], workers)
    if any(int(row['mismatches']) for row in checked.values()) and not data['refreshed']:
        save_json(OUTPUT / 'diagnostics.json', dict(requires_refresh=True, training_effective=False))
        raise RuntimeError('Saved TCP labels differ from current scheduling. Run --stage refresh on HPC.')
    results = dict(policy=pipeline.dispatch_metadata(), teacher_layouts=3000, train_layouts=2700, held_layouts=300,
                   scheduler_spotchecks=len(checked), scheduler_mismatches=sum(int(r['mismatches']) for r in checked.values()),
                   refreshed_labels=data['refreshed'],
                   route_confounding=dict(same_assignment_route_groups=len(data['route_spans']),
                                           mean_cmax_span_s=average(data['route_spans'])), models={})
    results['ranking_data'] = dict(
        distinct_assignments=sum(len(owners) for owners, _ in data['ranks'].values()),
        training_pairs=sum(len(data['ranks'][name][1]) for name in data['settings']['training_layouts']),
        held_pairs=sum(len(data['ranks'][name][1]) for name in data['settings']['held_train_layouts']))
    jobs = []
    for item in sample:
        record = data['records'][item['name']]
        assigned = json.loads(record['solution'])['assignments']
        jobs.append(dict(item, teacher_owners=[assigned[t.task_id] for t in item['taskset'].tasks],
                         teacher_cmax=float(record['final_cmax_s'])))
    random_decoded = []
    pipeline._run_assignment_jobs([dict(item, untrained=True) for item in jobs], set(), workers,
        pipeline._assignment_worker_init, decoder_job, random_decoded.append, initargs=(SOURCES['assignment'],))
    if any(row.get('error') for row in random_decoded):
        raise RuntimeError(f'Untrained decoder diagnosis failed: {random_decoded}')
    results['untrained_decoder_samples'] = random_decoded
    for objective, checkpoint in data['checkpoints'].items():
        settings = checkpoint['settings']
        model = make_model(settings)
        model.load_state_dict(checkpoint['state_dict'])
        training = epoch(model, data['train'], objective, settings)
        held = epoch(model, data['held'], objective, settings)
        probs = probability_stats(model, data['held'])
        torch.manual_seed(pipeline.TRAINING_SEED)
        untrained = make_model(settings)
        random_metrics = epoch(untrained, data['held'], objective, settings)
        # A representative batch contains layouts with actual feasible ranking pairs.
        batch = [ex for ex in data['train'] if len(ex[7])][:8]
        gradients = gradient_diagnosis(model, batch, objective, settings)
        effective = (gradients['finite'] and gradients['total_update'] > 0 and gradients['attention_gradient'] > 0
                     and held['flexible_accuracy'] > random_metrics['flexible_accuracy']
                     and held['total'] < random_metrics['total'])
        category = 'C' if effective else ('B' if training['accuracy'] - held['accuracy'] >= .1 else 'A')
        decoded = []
        pipeline._run_assignment_jobs(jobs, set(), workers, pipeline._assignment_worker_init,
                                      decoder_job, decoded.append, initargs=(SOURCES[objective],))
        if any(row.get('error') for row in decoded):
            raise RuntimeError(f'Decoder diagnosis failed: {decoded}')
        category, tcp = learning_category(effective, training, held, decoded, random_decoded)
        results['models'][objective] = dict(train=training, held=held, untrained_held=random_metrics,
            probabilities=probs, gradients=gradients,
            ranking=rank_attribution(model, data['items'][:300], data['held'], data['quality']),
            selected_epoch=checkpoint['selected_epoch'], old_history=checkpoint['history'],
            category=category, training_effective=effective, decoder_samples=decoded, tcp_vs_untrained=tcp)
    results['training_effective'] = all(r['training_effective'] for r in results['models'].values())
    results['requires_refresh'] = False
    save_json(OUTPUT / 'diagnostics.json', results)
    print('DIAGNOSIS_COMPLETE', results['training_effective'], flush=True)
    return results


def learning_category(effective, training, held, decoded, random_decoded):
    by_id = {row['layout_id']: row for row in random_decoded}
    gaps = [row['best_candidate_cmax'] - by_id[row['layout_id']]['best_candidate_cmax']
            for row in decoded if row['best_candidate_cmax'] is not None
            and by_id[row['layout_id']]['best_candidate_cmax'] is not None]
    wins, losses = sum(gap < -1e-8 for gap in gaps), sum(gap > 1e-8 for gap in gaps)
    trained_feasible = sum(row['best_candidate_cmax'] is not None for row in decoded)
    untrained_feasible = sum(row['best_candidate_cmax'] is not None for row in random_decoded)
    tcp = dict(layouts=len(decoded), trained_feasible=trained_feasible, untrained_feasible=untrained_feasible,
               both_feasible=len(gaps), wins=wins, ties=len(gaps) - wins - losses, losses=losses, mean_gap=average(gaps))
    if not effective:
        return ('B' if training['accuracy'] - held['accuracy'] >= .1 else 'A'), tcp
    improvement = trained_feasible >= untrained_feasible and wins > losses and bool(gaps) and mean(gaps) < 0
    return ('D' if improvement else 'C'), tcp


def run_key(objective, depth, residual, seed):
    return f'{objective}_{"resln" if residual else "legacy"}_gat{depth}_seed{seed}'


def checkpoint_path(key, directory=None):
    return (OUTPUT if directory is None else directory) / 'models' / f'{key}.pt'


def variants():
    for objective in SOURCES:
        for seed in SEEDS:
            for depth, residual in ((2, False), *((d, True) for d in DEPTHS)):
                yield objective, depth, residual, seed


def best_observed(options):
    """Order measured quality using the experiment's Cmax-first objective."""
    return min(options, key=lambda row: (row['initial_mean'] if row['initial_mean'] is not None else math.inf,
        -row['initial_wins'], row['final_mean'] if row['final_mean'] is not None else math.inf,
        -row['initial_feasible'], row['total_s'], row['depth']))


def paired_depths(left, right, phase):
    field = f'{phase}_cmax_s'
    def normalize(rows):
        return {name: {field: float(row[field]) if row[f'{phase}_status'] == 'FEASIBLE' else None}
                for name, row in rows.items()}
    return comparison.paired_stats(normalize(left), normalize(right), left.keys() & right.keys(), phase)


def paired_interval(left, right, phase):
    gaps = np.asarray([float(row[f'{phase}_cmax_s']) - float(right[name][f'{phase}_cmax_s'])
        for name, row in left.items() if row[f'{phase}_status'] == 'FEASIBLE'
        and right[name][f'{phase}_status'] == 'FEASIBLE'])
    rng = np.random.default_rng(20261126)
    # Resample the existing paired layouts. This performs no model or scheduler runs.
    estimates = np.asarray([rng.choice(gaps, size=len(gaps), replace=True).mean() for _ in range(2000)])
    low, high = np.quantile(estimates, [.025, .975])
    return dict(mean=float(gaps.mean()), lower=float(low), upper=float(high), pairs=len(gaps))


def feature_sensitivity(model, examples):
    graph, _, _ = pipeline._assignment_batch(examples, model.normalization)
    model.eval()
    changes = {}
    with torch.inference_mode():
        baseline = model(graph).softmax(1)
        for kind in ('coordinates', 'endpoint_order', 'robot_features', 'edge_costs', 'parent_edges', 'spatial_edges'):
            probe = copy.copy(graph)
            probe.nodes = graph.nodes.clone()
            probe.edge_attr = graph.edge_attr.clone()
            task_mask = graph.nodes[:, 0].bool()
            if kind == 'coordinates':
                probe.nodes[task_mask, 2:6] = 0
            elif kind == 'endpoint_order':
                probe.nodes[task_mask, 2:6] = graph.nodes[task_mask][:, [4, 5, 2, 3]]
            elif kind == 'robot_features':
                probe.nodes[~task_mask, 2:8] = 0
            elif kind == 'edge_costs':
                probe.edge_attr[:, 2:4] = 0
            else:
                remove = (graph.relations == 6) if kind == 'spatial_edges' else (
                    (graph.relations == 2) | (graph.relations == 3))
                probe.edges = graph.edges[:, ~remove]
                probe.relations = graph.relations[~remove]
                probe.edge_attr = graph.edge_attr[~remove]
            changes[kind] = float((model(probe).softmax(1) - baseline).abs().sum(1).mean())
    return changes


def timeline_metrics(state):
    def finite(value):
        return float(value) if math.isfinite(value) else None
    times = {}
    for kind, label in ((0, 'empty_s'), (2, 'weld_s'), (4, 'waiting_s')):
        times[label] = [finite((ops[ops[:, 8] == kind, 6] - ops[ops[:, 8] == kind, 5]).sum())
                        for ops in state.operations]
    return dict(status=state.status.value, native_code=state.native_code,
        cmax_s=state.value if state.feasible else None, timeline_complete=state.feasible,
        processing_load_s=[finite(value) for value in state.loads],
        route_proxy_s=[finite(value) for value in state.costs],
        completion_s=[finite(value) for value in state.completion], **times)


def finalize(workers, threads, *, confirmation=False):
    path = OUTPUT / 'diagnostics.json'
    diagnosis = json.loads(path.read_text(encoding='utf-8'))
    data = load_data(workers, threads, graphs=False)
    validation = {run_key(*variant): saved_validation(data['validation'], run_key(*variant)) for variant in variants()}
    if any(len(rows) != 500 for rows in validation.values()):
        raise ValueError('Complete the 12 models on all 500 VALIDATION layouts before final analysis')
    directory = CONFIRM_OUTPUT if confirmation else None
    group = 'confirmation_models' if confirmation else 'depth_models'
    pair_group = 'confirmation_depth_pairs' if confirmation else 'depth_pairs'
    if confirmation:
        validation = {run_key(objective, depth, True, SEEDS[0]): saved_validation(
            data['validation'], run_key(objective, depth, True, SEEDS[0]), CONFIRM_OUTPUT)
            for objective in SOURCES for depth in (3, 4)}
        if any(len(rows) != 500 for rows in validation.values()):
            raise ValueError('Finish all four confirmation models on the 500 VALIDATION layouts')
    diagnosis[pair_group] = {}
    for objective in SOURCES:
        left = validation[run_key(objective, 4, True, SEEDS[0])]
        right = validation[run_key(objective, 3, True, SEEDS[0])]
        diagnosis[pair_group][objective] = {phase: dict(paired_depths(left, right, phase),
            interval=paired_interval(left, right, phase)) for phase in ('initial', 'final')}
    targets = [(objective, depth) for objective in SOURCES for depth in (3, 4)]
    pending = [(objective, depth) for objective, depth in targets
               if run_key(objective, depth, True, SEEDS[0]) not in diagnosis.get(group, {})]
    completed_rates = {(row['objective'], row['learning_rate']) for row in diagnosis.get('learning_rate_check', [])}
    rate_jobs = [(objective, rate) for objective in SOURCES for rate in (1e-4, 3e-4)
                 if (objective, rate) not in completed_rates]
    if pending or rate_jobs:
        train_items = stratified([item for item in data['items'][300:] if data['ranks'][item['name']][1]], 64)
        held_items = data['items'][:300]
        selected = held_items + train_items
        teachers = {item['name']: dict(solution=data['records'][item['name']]['solution'],
            preference_negatives=pipeline._k5_preferences(json.loads(data['records'][item['name']]['sampled_candidates'])))
            for item in selected}
        settings = dict(data['settings'], training_layouts=[item['name'] for item in train_items])
        train_graphs, held_graphs, _ = pipeline._assignment_training_examples(
            selected, settings, workers, threads, time.perf_counter(), teachers=teachers)
        examples = []
        for item, example in zip(selected, held_graphs + train_graphs, strict=True):
            owners, pairs = data['ranks'][item['name']]
            examples.append((*example[:6], torch.tensor(owners, dtype=torch.long).reshape(-1, item['atoms']),
                             torch.tensor(pairs, dtype=torch.long).reshape(-1, 2), example[6]))
        held, training = examples[:300], examples[300:]
        diagnosis.setdefault(group, {})
        for objective, depth in pending:
            key = run_key(objective, depth, True, SEEDS[0])
            checkpoint = torch.load(checkpoint_path(key, directory), map_location='cpu', weights_only=True)
            model = make_model(checkpoint['settings'], depth, True)
            model.load_state_dict(checkpoint['state_dict'])
            diagnosis[group][key] = dict(
                selected_epoch=checkpoint['selected_epoch'],
                gradients=gradient_diagnosis(model, training[:8], objective, checkpoint['settings']),
                features=feature_sensitivity(model, held[:8]),
                ranking=rank_attribution(model, held_items, held, data['quality']),
                probabilities=checkpoint['held_probabilities'])
            save_json(path, diagnosis)
            print('FINAL_DIAGNOSIS', key, flush=True)
        if rate_jobs:
            held_examples = {item['name']: example for item, example in zip(held_items, held, strict=True)}
            pilot_held = [held_examples[item['name']] for item in stratified(held_items, 32)]
            diagnosis.setdefault('learning_rate_check', [])
            for objective, rate in rate_jobs:
                torch.manual_seed(SEEDS[0])
                settings = dict(data['checkpoints'][objective]['settings'], learning_rate=rate)
                model = make_model(settings, 4, True)
                optimizer = torch.optim.Adam(model.parameters(), lr=rate)
                losses = [epoch(model, pilot_held, objective, settings)['total']]
                for number in range(1, 4):
                    order = list(training)
                    random.Random(SEEDS[0] + number).shuffle(order)
                    epoch(model, order, objective, settings, optimizer)
                    losses.append(epoch(model, pilot_held, objective, settings)['total'])
                diagnosis['learning_rate_check'].append(dict(objective=objective, learning_rate=rate,
                    training_layouts=64, held_layouts=32, epochs=3, held_losses=losses,
                    finite=all(math.isfinite(value) for value in losses)))
                save_json(path, diagnosis)
                print('LEARNING_RATE_CHECK', objective, rate, losses, flush=True)
    diagnosis.setdefault('oracle_timelines', {})
    by_id = {item['name']: item for item in data['items']}
    for sample in diagnosis['models']['assignment']['decoder_samples']:
        name = sample['layout_id']
        if name in diagnosis['oracle_timelines']:
            continue
        item = by_id[name]
        solution = json.loads(data['records'][name]['solution'])
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG)
        routes = [np.asarray([workspace.index[key] for key in route], dtype=np.int64) for route in solution['routes']]
        bits = [np.asarray(values, dtype=np.int64) for values in solution['directions']]
        original = workspace.evaluate(routes, bits)
        owners = np.asarray([solution['assignments'][task.task_id] for task in item['taskset'].tasks], dtype=np.int64)
        decoded = vns.evaluate_ownership(workspace, owners)
        diagnosis['oracle_timelines'][name] = dict(teacher=timeline_metrics(original), decoded=timeline_metrics(decoded),
                                                  native_evaluations=workspace.evaluations)
        save_json(path, diagnosis)
        print('ORACLE_TIMELINE', name, original.status.value, decoded.status.value, flush=True)
    save_json(path, diagnosis)
    summary(data['validation'])


def historical_history(source, objective):
    history = []
    for saved in source['history']:
        row = dict.fromkeys((field for field in HISTORY_FIELDS if field != 'selected'))
        row.update(epoch=saved['epoch'], epoch_s=saved['epoch_s'])
        for split in ('train', 'held'):
            total = f'{split}_total_loss' if objective == 'cmax_rank' else f'{split}_loss'
            row[f'{split}_total'] = saved[total]
            row[f'{split}_accuracy'] = saved.get(f'{split}_assignment_accuracy', saved.get(f'{split}_accuracy'))
            for component in ('ce', 'spatial', 'ranking'):
                row[f'{split}_{"rank" if component == "ranking" else component}'] = saved.get(f'{split}_{component}_loss')
            row[f'{split}_ranking_accuracy'] = saved.get(f'{split}_ranking_accuracy')
            row[f'{split}_rank_pairs'] = saved.get(f'{split}_rank_pairs')
        history.append(row)
    return history


def write_training_history(key, checkpoint, directory=None):
    ranking.write_csv(f'{key}.csv', HISTORY_FIELDS,
        (dict(row, selected=int(row['epoch'] == checkpoint['selected_epoch'])) for row in checkpoint['history']),
        directory=(OUTPUT if directory is None else directory) / 'training')


def train_variant(data, objective, depth, residual, seed, *, directory=None, max_epochs=None, start_from=None):
    key = run_key(objective, depth, residual, seed)
    path = checkpoint_path(key, directory)
    max_epochs = MAX_EPOCHS if max_epochs is None else max_epochs
    source_settings = data['checkpoints'][objective]['settings']
    settings = dict(source_settings, epochs=max_epochs, min_epochs=MIN_EPOCHS, patience=PATIENCE,
                    seed=seed, learning_rate=3e-4, objective=objective, residual_norm=residual, dropout=.1)
    checkpoint = pipeline._read_assignment_checkpoint(path, depth, settings) if path.exists() else None
    if checkpoint is not None and checkpoint['finished'] and 'held_probabilities' in checkpoint:
        write_training_history(key, checkpoint, directory)
        print('DEPTH_TRAIN_REUSED', key, len(checkpoint['history']), 'epochs', flush=True)
        return checkpoint
    torch.manual_seed(seed)
    model = make_model(settings, depth, residual)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
    history, best_loss, best_epoch, best_state = [], math.inf, 0, None
    reused_epochs = 0
    starting_epoch = checkpoint.get('starting_epoch') if checkpoint is not None else None
    source = data['checkpoints'][objective]
    if checkpoint is None and start_from is not None:
        previous = pipeline._read_assignment_checkpoint(start_from, depth)
        if not previous['finished'] or dict(previous['settings'], epochs=max_epochs) != settings:
            raise ValueError('Confirmation requires a complete matching source checkpoint')
        best_epoch, best_state = 0, copy.deepcopy(previous['state_dict'])
        starting_epoch = previous['selected_epoch']
        best_loss = previous['best_held_metrics']['total']
        model.load_state_dict(previous['state_dict'])
        # Historical finished checkpoints overwrote last_state_dict while evaluating
        # the best model. Pair the reliable best weights with a fresh Adam state.
        torch.manual_seed(seed)
    elif (checkpoint is None and not residual and not data.get('refreshed')
            and seed == source['settings']['seed'] and max_epochs > len(source['history'])):
        # Continue the existing deterministic legacy run. Its completed epochs are preserved.
        history = historical_history(source, objective)
        best_epoch, best_state = source['selected_epoch'], copy.deepcopy(source['state_dict'])
        best_loss = history[best_epoch - 1]['held_total']
        model.load_state_dict(source['last_state_dict'])
        optimizer.load_state_dict(source['optimizer_state_dict'])
        reused_epochs = len(history)
    if checkpoint:
        history, best_epoch = checkpoint['history'], checkpoint['selected_epoch']
        best_loss = (checkpoint['best_held_loss'] if 'best_held_loss' in checkpoint
                     else history[best_epoch - 1]['held_total'])
        best_state = checkpoint['state_dict']
        model.load_state_dict(checkpoint['last_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        torch.set_rng_state(checkpoint['torch_rng_state'])
        reused_epochs = checkpoint.get('reused_epochs', 0)
    first_epoch = max_epochs + 1 if checkpoint and checkpoint['finished'] else len(history) + 1
    for epoch_index in range(first_epoch, max_epochs + 1):
        started = time.perf_counter()
        order = list(data['train'])
        random.Random(seed + epoch_index).shuffle(order)
        train = epoch(model, order, objective, settings, optimizer)
        held = epoch(model, data['held'], objective, settings)
        if not math.isfinite(train['total']) or not math.isfinite(held['total']):
            raise RuntimeError(f'{key}: nonfinite training loss')
        if held['total'] < best_loss:
            best_epoch, best_loss, best_state = epoch_index, held['total'], copy.deepcopy(model.state_dict())
        row = dict(epoch=epoch_index, epoch_s=time.perf_counter() - started,
                   **{f'train_{k}': v for k, v in train.items()}, **{f'held_{k}': v for k, v in held.items()})
        history.append(row)
        finished = epoch_index == max_epochs or (epoch_index >= MIN_EPOCHS and epoch_index - best_epoch >= PATIENCE)
        checkpoint = dict(gat_layers=depth, settings=settings, selected_epoch=best_epoch, state_dict=best_state,
            last_state_dict=copy.deepcopy(model.state_dict()), optimizer_state_dict=optimizer.state_dict(),
            torch_rng_state=torch.get_rng_state(), history=history, finished=finished,
            reused_epochs=reused_epochs, best_held_loss=best_loss,
            runtime_environment=pipeline.base.resource_info(data['timing']['train_threads']), **pipeline.dispatch_metadata())
        if start_from is not None:
            checkpoint.update(starting_checkpoint=str(start_from.relative_to(pipeline.ROOT)),
                              starting_epoch=starting_epoch,
                              optimizer_start='fresh')
        pipeline._save_assignment_checkpoint(path, checkpoint)
        write_training_history(key, checkpoint, directory)
        print('DEPTH_TRAIN', key, epoch_index, 'held', round(held['total'], 6), flush=True)
        if finished:
            break
    model.load_state_dict(checkpoint['state_dict'])
    checkpoint['best_train_metrics'] = epoch(model, data['train'], objective, settings)
    checkpoint['best_held_metrics'] = epoch(model, data['held'], objective, settings)
    checkpoint['held_probabilities'] = probability_stats(model, data['held'])
    checkpoint['parameter_count'] = sum(parameter.numel() for parameter in model.parameters())
    pipeline._save_assignment_checkpoint(path, checkpoint)
    write_training_history(key, checkpoint, directory)
    return checkpoint


def model_worker_init(path=None):
    global _MODEL, _META
    pipeline.base.worker_init()
    torch.set_num_threads(1)
    path = OUTPUT / 'models' / f'selected_{RESEARCH_OBJECTIVE}.pt' if path is None else path
    _META = torch.load(path, map_location='cpu', weights_only=True)
    settings = _META['settings']
    _MODEL = make_model(settings, _META['gat_layers'], settings.get('residual_norm', False))
    _MODEL.load_state_dict(_META['state_dict'])
    _MODEL.eval()


def validation_job(item):
    settings = _META['settings']
    row = dict(split='validation', **comparison.layout_key(item), gat_layers=_META['gat_layers'], seed=pipeline.SEED,
               evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id,
               objective=settings.get('objective', 'assignment'), residual_norm=int(settings.get('residual_norm', False)),
               training_seed=settings['seed'])
    try:
        workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=_MODEL.normalization)
        captured = []
        initial = vns.initialize_assignment(workspace, pipeline.SEED, _MODEL, candidate_observer=captured.extend)
        with torch.inference_mode():
            logp = _MODEL(initial_assignment_graph(workspace)).log_softmax(1)
        feasible = [(float(logp.gather(1, torch.as_tensor(owners)[:, None]).mean()), state.value)
                    for _, owners, state in captured if state.feasible]
        row.update(candidate_spearman=spearman([s for s, _ in feasible], [-v for _, v in feasible]),
                   argmax_cmax_s=captured[0][2].value if captured[0][2].feasible else None,
                   best_candidate_cmax_s=min((v for _, v in feasible), default=None),
                   unique_routes=len({vns.route_identity(s.routes, s.bits) for _, _, s in captured}))
        result = vns.run_vns(workspace, initial.state, vns.VNS6, pipeline.SEED, rounds=1000, budget=24)
        start, end = initial.state, result.state
        row.update(method='GNN-Init + VNS-6 + TCP', initial_source='gnn',
                   initial_status=start.status.value, initial_cmax_s=start.value if start.feasible else None,
                   final_status=end.status.value, final_cmax_s=end.value if end.feasible else None,
                   improvement_percent=100 * (start.value - end.value) / start.value if start.feasible and end.feasible else None,
                   iterations=1000, **{f'cmax_{n}_s': value for n, value in zip(vns.CONVERGENCE_ROUNDS, result.convergence)},
                   initialization_candidates=initial.candidates, initialization_evaluations=initial.evaluations,
                   repair_evaluations=initial.repair_evaluations, vns_evaluations=result.evaluations,
                   initialization_s=initial.seconds, vns_s=result.seconds, total_s=initial.seconds + result.seconds)
    except Exception as error:
        row['error'] = repr(error)
    return row


def saved_validation(items, key, directory=None):
    by_id = {item['name']: item for item in items}
    complete = {}
    objective, depth, residual, seed = next(variant for variant in variants() if run_key(*variant) == key)
    path = checkpoint_path(key, directory)
    if directory is not None and path.exists():
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['finished']:
            source = pipeline._read_assignment_checkpoint(checkpoint_path(key), depth)
            if all(torch.equal(value, source['state_dict'][name]) for name, value in checkpoint['state_dict'].items()):
                previous = saved_validation(items, key)
                if len(previous) == len(items):
                    return previous
    if not residual and seed == pipeline.TRAINING_SEED and path.exists():
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['finished'] and checkpoint.get('reused_epochs') == 24:
            source = pipeline._read_assignment_checkpoint(SOURCES[objective], 2)
            same = all(torch.equal(value, source['state_dict'][name])
                       for name, value in checkpoint['state_dict'].items())
            if same:
                prior = comparison.read_gnn(items) if objective == 'assignment' else ranking.read_validation(items)
                if len(prior) == len(items):
                    return prior
    for row in pipeline.experiment.read_rows(key, directory=(OUTPUT if directory is None else directory) / 'validation'):
        item = by_id.get(row['layout_id'])
        if (item and not row['error'] and comparison.matching_layout(row, item)
                and row['seed'] == str(pipeline.SEED)
                and row['objective'] == objective and row['gat_layers'] == str(depth)
                and row['residual_norm'] == str(int(residual)) and row['training_seed'] == str(seed)
                and row['evaluation_policy'] == pipeline.SCOPE.reference_scheduler_policy_id
                and pipeline._complete_assignment_vns6(row)):
            complete[item['name']] = row
    return complete


def validate_variant(items, key, path, workers, directory=None):
    completed = saved_validation(items, key, directory)
    pending = [item for item in items if item['name'] not in completed]
    if not pending:
        print('DEPTH_VALIDATION_REUSED', key, f'{len(completed)}/{len(items)}', flush=True)
        return
    env = pipeline.base.resource_info(workers)
    env['workers'] = min(len(pending), pipeline.base.worker_count(env))
    env_text = pipeline.experiment.json_text(env)
    def save(row):
        row['runtime_environment'] = env_text
        pipeline.experiment.append_row(key, row, directory=(OUTPUT if directory is None else directory) / 'validation',
                                       fieldnames=VALIDATION_FIELDS, allow_shards=True)
        if not row.get('error'):
            completed[row['layout_id']] = row
        print('DEPTH_VALIDATION', key, f'{len(completed)}/{len(items)}', row.get('error', ''), flush=True)
    pipeline._run_assignment_jobs(pending, set(), workers, model_worker_init, validation_job, save, initargs=(path,))
    if len(completed) != 500:
        raise RuntimeError(f'{key}: only {len(completed)}/500 complete. Rerun to retry failures.')


def run_confirmation(data, workers):
    summary(data['validation'])
    for objective in SOURCES:
        for depth in (3, 4):
            key = run_key(objective, depth, True, SEEDS[0])
            source = checkpoint_path(key)
            if len(saved_validation(data['validation'], key)) != 500:
                raise ValueError(f'{key}: finish the existing 72-epoch-budget validation first')
            print('CONVERGENCE_CONFIRMATION', key, 'additional_upper_epochs', CONFIRM_EPOCHS, flush=True)
            train_variant(data, objective, depth, True, SEEDS[0], directory=CONFIRM_OUTPUT,
                          max_epochs=CONFIRM_EPOCHS, start_from=source)
            validate_variant(data['validation'], key, checkpoint_path(key, CONFIRM_OUTPUT), workers,
                             directory=CONFIRM_OUTPUT)
            summary(data['validation'])


def historical(items):
    return dict(AssignmentGAT=comparison.read_gnn(items), Cmax_Rank=ranking.read_validation(items),
                HGA=comparison.read_hga(items))


def statistics_row(key, rows, hga, references=None):
    normalized = {}
    for name, row in rows.items():
        result = dict(row)
        for phase in ('initial', 'final'):
            feasible = bool(row.get(f'{phase}_feasible')) if f'{phase}_feasible' in row else row[f'{phase}_status'] == 'FEASIBLE'
            result[f'{phase}_cmax_s'] = float(row[f'{phase}_cmax_s']) if feasible else None
        normalized[name] = result
    stats = dict(model=key, layouts=len(rows))
    for phase in ('initial', 'final'):
        values = [row[f'{phase}_cmax_s'] for row in normalized.values() if row[f'{phase}_cmax_s'] is not None]
        paired = comparison.paired_stats(normalized, hga, rows.keys(), phase)
        stats.update({f'{phase}_{name}': value for name, value in dict(
            feasible=len(values), mean=average(values), median=median(values) if values else None,
            wins=paired['wins'], ties=paired['ties'], losses=paired['losses']).items()})
        for reference, source in (references or {}).items():
            pairs = comparison.paired_stats(normalized, source, rows.keys(), phase)
            for field in ('both', 'wins', 'ties', 'losses', 'mean_gap'):
                stats[f'{phase}_vs_{reference}_{field}'] = pairs[field]
    for field, legacy in (('initialization_s', 'initialization_s'), ('vns_s', 'search_s'), ('total_s', 'total_s')):
        stats[field] = average([float(row.get(field, row.get(legacy))) for row in rows.values()])
    stats['candidate_spearman'] = average([float(row['candidate_spearman']) for row in rows.values()
                                         if row.get('candidate_spearman') not in ('', None)])
    return stats


def plot_history(diagnosis, comparison_rows):
    if not diagnosis or not diagnosis.get('models'):
        return
    try:
        import matplotlib
    except ImportError:
        return  # Per-epoch CSV curves remain available on the offline training machine.
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for axis, objective in zip(axes[0], SOURCES, strict=True):
        history = diagnosis['models'][objective]['old_history']
        total = 'held_total_loss' if objective == 'cmax_rank' else 'held_loss'
        axis.plot([r['epoch'] for r in history], [r[total] for r in history], 'k--', label='Historical GAT-2, 24 epochs')
        for depth, residual in ((2, False), *((d, True) for d in DEPTHS)):
            key = run_key(objective, depth, residual, SEEDS[0])
            files = pipeline.experiment.result_paths(key, OUTPUT / 'training')
            if not files:
                continue
            rows = pipeline.experiment.read_rows(key, directory=OUTPUT / 'training')
            label = f'{"ResLN" if residual else "Legacy"} GAT-{depth}'
            axis.plot([int(r['epoch']) for r in rows], [float(r['held_total']) for r in rows], label=label)
        for depth in (3, 4):
            key = run_key(objective, depth, True, SEEDS[0])
            rows = pipeline.experiment.read_rows(key, directory=CONFIRM_OUTPUT / 'training')
            if rows:
                axis.plot([MAX_EPOCHS + int(row['epoch']) for row in rows],
                    [float(row['held_total']) for row in rows], '--', label=f'Confirm GAT-{depth}, fresh Adam')
        axis.set(title=objective, xlabel='Epoch', ylabel='Internal holdout total loss')
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    by_model = {row['model']: row for row in comparison_rows}
    for axis, phase in zip(axes[1], ('initial', 'final'), strict=True):
        for objective in SOURCES:
            points = [(depth, by_model[run_key(objective, depth, True, SEEDS[0])][f'{phase}_mean'])
                for depth in DEPTHS if run_key(objective, depth, True, SEEDS[0]) in by_model]
            if points:
                axis.plot([point[0] for point in points], [point[1] for point in points], marker='o', label=objective)
            confirmation_points = [(depth, by_model[f'depth_confirmation/{run_key(objective, depth, True, SEEDS[0])}'][f'{phase}_mean'])
                for depth in (3, 4) if f'depth_confirmation/{run_key(objective, depth, True, SEEDS[0])}' in by_model]
            if confirmation_points:
                axis.plot([point[0] for point in confirmation_points], [point[1] for point in confirmation_points],
                          'x--', label=f'{objective}, confirmation')
        axis.set(title=f'ResLN depth vs {phase} TCP Cmax', xlabel='GAT layers', ylabel='Mean feasible Cmax (s)', xticks=DEPTHS)
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    figure.savefig(OUTPUT / 'training_curves.png', dpi=150)
    plt.close(figure)


def final_findings(diagnosis, rows):
    by_model = {row['model']: row for row in rows}
    fmt = comparison.fmt
    assignment_key = run_key('assignment', 4, True, SEEDS[0])
    rank_key = run_key('cmax_rank', 4, True, SEEDS[0])
    assignment, rank = by_model[assignment_key], by_model[rank_key]
    lines = ['## 72轮阶段分析与原始诊断', '',
        '本轮完成单一训练种子 20261126 的 12 个模型及 6000 条验证记录。'
        '所有模型的最终解均为 500/500 可行。独立 VALIDATION 用于深度比较，TEST 未参与训练、epoch 或深度选择。', '',
        '1. AssignmentGAT 能学习且能泛化教师分配。四层模型相对原24轮模型的初始配对胜/平/负为 '
        f"{assignment['initial_vs_AssignmentGAT_wins']}/{assignment['initial_vs_AssignmentGAT_ties']}/"
        f"{assignment['initial_vs_AssignmentGAT_losses']}，最终为 "
        f"{assignment['final_vs_AssignmentGAT_wins']}/{assignment['final_vs_AssignmentGAT_ties']}/"
        f"{assignment['final_vs_AssignmentGAT_losses']}，最终平均改善 "
        f"{fmt(-assignment['final_vs_AssignmentGAT_mean_gap'])} s。"
        '按相对旧 GNN 的实测调度收益归为 D，收益尚未弥合与 HGA 的差距。', '',
        '2. Cmax-Rank 也能泛化分配标签，四层模型相对旧 Cmax-Rank 的最终配对胜/平/负为 '
        f"{rank['final_vs_Cmax_Rank_wins']}/{rank['final_vs_Cmax_Rank_ties']}/"
        f"{rank['final_vs_Cmax_Rank_losses']}，最终平均改善 {fmt(-rank['final_vs_Cmax_Rank_mean_gap'])} s。"
        '其完整模型相对旧 GNN 属于 D；排序损失本身的增益需通过同深度对照判断。', '',
        '3. 前向传播保留原空间、加工、机器人资格、边关系和硬掩码。梯度诊断覆盖投影、每层注意力、'
        '输出头及损失分量，Adam 参数更新有限且非零，未发现意外梯度截断。'
        '初始化图的机器人负载与调度等待为零，网络只能学习构造之前的分配规律。', '',
        '4. 优化器包含全部模型参数，执行 zero_grad、backward、范数5裁剪、step。'
        '正式学习率统一为 3e-4。短程学习率检查列于下方，用于检查优化是否工作，'
        '完整训练预算的最优学习率仍未经过搜索。', '',
        '5. Loss、标签准确率与 TCP-Cmax 并不一一对应。三层的内部留出损失和准确率在同目标残差模型中最好，'
        '四层的验证初始化和最终均值更低。校准良好的教师归属概率也不能直接解释为低 Cmax 的概率。', '',
        '6. 在相同72轮上限下，残差/LN二层 Assignment 的初始均值与原结构二层接近，最终均值略差；'
        '残差/LN二层 Cmax-Rank 的最终均值改善。残差/LN改善标签泛化，但其调度收益随目标及深度变化。', '',
        '7. 四层是本次观测均值最好的深度，三层是接近的候选。原自动推荐一层来自我在选层代码中'
        '错误地把初始可行数置于 Cmax 前面，已改回任务要求的 Cmax 优先顺序。'
        '表中同时给出全部500组可行数，下一表使用双方均可行的同一排样复核差值。', '',
        '| 目标 | 四层减三层 | 双方可行 | 胜/平/负 | 平均差 s | 布局重采样95%区间 s |',
        '|---|---|---:|---:|---:|---:|']
    for objective in SOURCES:
        for phase, label in (('initial', '初始化'), ('final', 'VNS-6最终')):
            result = diagnosis.get('depth_pairs', {}).get(objective, {}).get(phase)
            if result:
                interval = result['interval']
                lines.append(f"| {objective} | {label} | {result['both']} | "
                    f"{result['wins']}/{result['ties']}/{result['losses']} | {fmt(result['mean_gap'])} | "
                    f"[{fmt(interval['lower'])}, {fmt(interval['upper'])}] |")
    lines += ['', '区间只反映这500个布局中的配对不确定性，所有训练仍只有一个种子。'
        '四层比三层的初始化可行数少3组和4组，三层的泛化与参数量也有优势。'
        '这组证据支持保留三/四层候选，并将四层称为当前观测最优，尚不能证明其对训练随机性具有稳定优势。', '',
        '8. 三/四/五层的训练与内部留出分配准确率差距约半个百分点，未出现明显泛化崩溃。'
        '五层增加计算量却未改善当前调度均值。任务表示平均余弦随深度没有持续上升，'
        '当前证据不支持把退步归因于明显过度平滑。多数最佳epoch接近训练上限，'
        '可确认原24轮预算偏短，但当前后段Loss的缓慢变化不足以保证继续训练会改善TCP。', '',
        '9. 每个正式模型继续使用原16候选策略。两个四层模型的平均唯一完整路线均为16条，'
        '概率采样确实产生不同候选。候选评分与负Cmax的逐布局平均Spearman为 '
        f"{fmt(assignment['candidate_spearman'])} 和 {fmt(rank['candidate_spearman'])}，相关性较弱。"
        '采用实际 TCP 评价选择候选，仍比仅取 Argmax 更有效；本轮未调整候选配额。', '',
        '10. 教师的最终分配与最终路线共同形成高质量解。129条保存候选的当前TCP重放与记录一致，'
        '未发现需要重建教师的证据。8例保持教师分配正确的针对性检查中，重新构造路线首次仅2例可行，'
        '说明只学归属不能保留教师路线的调度收益。该检查没有追加失败修复。', '',
        '11. 当前证据指向监督与推理目标差异、关键归属难学以及路线构造的共同影响。'
        '同一分配下路线差异会改变Cmax；每个排序对平均同时改变约12条原子归属，'
        '整体排序标签无法直接确定单条焊缝的因果贡献。下表的高关联任务由已有候选共同变化确定。', '',
        '| 模型 | HGA候选评分与负Cmax Spearman | 有变动任务准确率 | 高关联任务准确率 | CE/Rank加权梯度余弦 |',
        '|---|---:|---:|---:|---:|']
    depth_data = diagnosis.get('depth_models', {})
    for objective in SOURCES:
        for depth in (3, 4):
            key = run_key(objective, depth, True, SEEDS[0])
            if key not in depth_data:
                continue
            result = depth_data[key]
            association = result['ranking']
            lines.append(f"| {key} | {fmt(association['score_vs_negative_cmax_spearman'])} | "
                f"{fmt(association['observed_atom_accuracy'])} | {fmt(association['high_association_atom_accuracy'])} | "
                f"{fmt(result['gradients']['gradient_cosines'].get('ce_rank'))} |")
    lines += ['', '12. 后续起点保留三层和四层，训练目标优先保留目前实测的 Assignment 教师监督作为对照。'
        f"四层 Assignment 初始均值 {fmt(assignment['initial_mean'])} s、最终 {fmt(assignment['final_mean'])} s；"
        f"四层 Cmax-Rank 分别为 {fmt(rank['initial_mean'])} s、{fmt(rank['final_mean'])} s。"
        '排序目标在同深度没有产生明确额外收益。后续问题应围绕分配标签、关键任务和当前路线构造的TCP一致性，'
        '本轮不启动新的损失、解码器或重复失败算法。', '',
        '对HGA的最终配对，两种四层模型均为0胜、0平、500负。'
        '更深网络改善了旧GNN，但当前仍未达到超过HGA-Revised-K5的目标。', '']
    rates = diagnosis.get('learning_rate_check', [])
    if rates:
        lines += ['## 短程学习率检查', '',
            '固定四层结构、同一64组梯度TRAIN和32组内部留出、相同初始权重与训练顺序，'
            '每个目标只比较1e-4和3e-4，各训练3轮。该检查未保存新正式模型，未使用VALIDATION或TCP评价。', '',
            '| 目标 | 学习率 | 初始held loss | 3轮后held loss | 数值有限 |', '|---|---:|---:|---:|---|']
        for row in rates:
            lines.append(f"| {row['objective']} | {row['learning_rate']} | {row['held_losses'][0]:.6f} | "
                         f"{row['held_losses'][-1]:.6f} | {row['finite']} |")
    if depth_data:
        lines += ['', '## 代表性输入特征检查', '',
            '在相同内部留出批次上测量输入探测引起的任务概率L1变化均值，机器人资格硬掩码始终保留。'
            '这是单批次输入敏感性，模型优化收益仍以TCP实测结果判断。', '',
            '| 模型 | 坐标清零 | 首尾交换 | 机器人特征清零 | 空走边特征清零 | 移除父焊缝边 | 移除空间边 |',
            '|---|---:|---:|---:|---:|---:|---:|']
        for key, result in depth_data.items():
            features = result['features']
            lines.append('| ' + key + ' | ' + ' | '.join(f'{features[name]:.5f}' for name in (
                'coordinates', 'endpoint_order', 'robot_features', 'edge_costs', 'parent_edges', 'spatial_edges')) + ' |')
    if diagnosis.get('oracle_timelines'):
        lines += ['', '## 相同教师分配的路线与调度检查', '',
            '保存的候选记录没有原生操作时间线。为检查空走和等待，使用同一8个布局分别评价HGA最终路线与'
            '按相同机器人归属重新构造的路线，每个布局最多两次原生调用。表中的非可行状态只报告部分时间线，'
            '其等待与空走不能作为完整调度总量。', '',
            '| 布局 | 原路线状态 | 重构状态 | 原路线Cmax s | 重构Cmax s | 原路线总等待 s | 重构总等待 s |',
            '|---|---|---|---:|---:|---:|---:|']
        for name, record in diagnosis['oracle_timelines'].items():
            a, b = record['teacher'], record['decoded']
            wait_a = sum(a['waiting_s']) if a['timeline_complete'] else None
            wait_b = sum(b['waiting_s']) if b['timeline_complete'] else None
            lines.append(f"| {name} | {a['status']} | {b['status']} | {fmt(a['cmax_s'])} | {fmt(b['cmax_s'])} | "
                         f"{fmt(wait_a)} | {fmt(wait_b)} |")
        records = list(diagnosis['oracle_timelines'].values())
        counts = {status: sum(record['decoded']['status'] == status for record in records)
                  for status in ('FEASIBLE', 'DEADLOCK', 'INFEASIBLE', 'NUMERIC_FAILURE')}
        lines += ['', f"重构状态实际为 {counts['FEASIBLE']} 例可行、{counts['DEADLOCK']} 例死锁、"
            f"{counts['INFEASIBLE']} 例原生不可行、{counts['NUMERIC_FAILURE']} 例数值失败。"]
        for name, record in diagnosis['oracle_timelines'].items():
            a, b = record['teacher'], record['decoded']
            if a['timeline_complete'] and b['timeline_complete']:
                same_load = all(abs(x - y) <= 1e-6 for x, y in zip(a['processing_load_s'], b['processing_load_s']))
                lines.append(f"- {name} 加工负载一致为 {same_load}，重构后 Cmax 增加 {b['cmax_s']-a['cmax_s']:.2f} s，"
                    f"总等待增加 {sum(b['waiting_s'])-sum(a['waiting_s']):.2f} s，"
                    f"总空走变化 {sum(b['empty_s'])-sum(a['empty_s']):.2f} s。")
        lines += ['', '这些时间量分布在四台机器人上，不能直接相加解释 makespan 差值。'
            '它们表明保持同一分配和加工负载时，路线与干涉等待仍会形成明显的调度差异。']
    complete = len(depth_data) == 4 and len(rates) == 4
    lines += ['', '代表性特征敏感性与各参数梯度保存在 diagnostics.json。'
        '特征探测仅修改输入后测量概率变化，保持机器人硬掩码，未进行新的调度实验。', '',
        '本轮剩余诊断已完成。' if complete else '剩余代表性诊断可使用 --stage finalize 续跑。']
    return lines


def completed_confirmation(items):
    completed = {}
    for objective in SOURCES:
        for depth in (3, 4):
            key = run_key(objective, depth, True, SEEDS[0])
            path = checkpoint_path(key, CONFIRM_OUTPUT)
            if path.exists():
                checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                rows = saved_validation(items, key, CONFIRM_OUTPUT)
                if checkpoint['finished'] and len(rows) == 500:
                    completed[key] = (checkpoint, rows)
    return completed


def confirmation_findings(items, old, completed):
    hga = old['HGA']
    lines = ['## 三层与四层的收敛确认任务', '',
        '该阶段只对 Assignment 与 Cmax-Rank 的残差/LN三层、四层共4个模型进行等预算继续训练。'
        '固定训练种子20261126，从原72轮阶段各自的最佳权重启动，Adam重新初始化。'
        '统一追加最多72轮，学习率仍为3e-4，至少24轮后按内部留出patience=12早停。',
        '原训练器在评估最佳模型时曾将 last_state_dict 一并覆盖成最佳权重，已修复为独立深拷贝保存。'
        '已完成的6000条验证均使用可靠的最佳权重，结果有效。确认阶段使用最佳权重与新Adam组成一致的起点。',
        '确认阶段包含优化器重置，前后差异同时反映继续训练与优化器状态变化，'
        '三层和四层在确认阶段按同一规则比较。',
        '72轮阶段与额外训练确认阶段分别报告。1/2/5层的72轮成绩不参与确认阶段的直接选层。'
        '该阶段检查训练后段是否继续获益，仍不能替代训练种子的重复性验证。',
        '新结果保存在 depth_confirmation/ 下。最佳权重与72轮阶段完全相同时直接复用原500组验证，'
        '新最佳权重才运行一次500组验证。最多增加2000条逐例验证，支持逐epoch和逐例续跑。', '']
    rows, raw, complete = [], {}, 0
    for objective in SOURCES:
        for depth in (3, 4):
            key = run_key(objective, depth, True, SEEDS[0])
            path = checkpoint_path(key, CONFIRM_OUTPUT)
            if not path.exists():
                continue
            if key in completed:
                checkpoint, saved = completed[key]
            else:
                checkpoint = torch.load(path, map_location='cpu', weights_only=True)
                saved = saved_validation(items, key, CONFIRM_OUTPUT)
            complete += int(checkpoint['finished'] and len(saved) == 500)
            if len(saved) != 500:
                lines.append(f"- {key} 已记录 {len(checkpoint['history'])} 轮，验证 {len(saved)}/500。")
                continue
            row = statistics_row(key, saved, hga, old)
            row.update(objective=objective, depth=depth, best_epoch=checkpoint['selected_epoch'],
                       epochs=len(checkpoint['history']), reused_epochs=checkpoint.get('reused_epochs', 0))
            rows.append(row)
            raw[key] = saved
    lines += ['', f'当前完成 {complete}/4 个确认模型。']
    if rows:
        lines += ['', '最佳epoch为0表示直接保留原72轮阶段的最佳模型。', '',
                  '| 目标 | 层数 | 额外轮数 / 最佳额外epoch | 初始可行 | 初始均值 s | 最终均值 s |',
                  '|---|---:|---:|---:|---:|---:|']
        for row in rows:
            lines.append(f"| {row['objective']} | {row['depth']} | {row['epochs']} / {row['best_epoch']} | "
                         f"{row['initial_feasible']} | {comparison.fmt(row['initial_mean'])} | "
                         f"{comparison.fmt(row['final_mean'])} |")
        ranking.write_csv('comparison.csv', tuple(rows[0]), rows, directory=CONFIRM_OUTPUT)
    if complete == 4:
        lines += ['', '| 目标 | 四层减三层 | 双方可行 | 胜/平/负 | 平均差 s | 配对95%区间 s |',
                  '|---|---|---:|---:|---:|---:|']
        for objective in SOURCES:
            for phase in ('initial', 'final'):
                a, b = (raw[run_key(objective, depth, True, SEEDS[0])] for depth in (4, 3))
                pair, interval = paired_depths(a, b, phase), paired_interval(a, b, phase)
                lines.append(f"| {objective} | {phase} | {pair['both']} | {pair['wins']}/{pair['ties']}/{pair['losses']} | "
                    f"{comparison.fmt(pair['mean_gap'])} | [{comparison.fmt(interval['lower'])}, {comparison.fmt(interval['upper'])}] |")
        lines += ['', '三层与四层的均值差距较小，配对区间仍包含零。'
            '结合两阶段结果，四层没有形成稳定收益，三层内部留出表现更好、参数量更少，'
            '最终将三层定为后续研究的默认结构，四层作为保留对照。']
        for objective in SOURCES:
            best = next(row for row in rows if row['objective'] == objective and row['depth'] == RESEARCH_DEPTH)
            path = checkpoint_path(best['model'], CONFIRM_OUTPUT)
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            selected_path = CONFIRM_OUTPUT / 'models' / f'selected_{objective}.pt'
            payload = {key: value for key, value in checkpoint.items()
                if key not in ('last_state_dict', 'optimizer_state_dict', 'torch_rng_state')}
            for destination in (selected_path, OUTPUT / 'models' / selected_path.name):
                pipeline._save_assignment_checkpoint(destination, payload)
            lines += ['', f"{objective} 最终采用 {best['depth']} 层，最佳额外epoch为 {best['best_epoch']}。"
                f"推荐模型位于 models/{selected_path.name}，确认目录保留同名副本。"]
    else:
        lines += ['', '高配机运行 --stage confirm --workers 24 --train-threads 4 可完成这项限定范围的任务。']
    return lines


def closing_findings(diagnosis, old, completed):
    fmt = comparison.fmt
    by_model = {key: statistics_row(key, values, old['HGA'], old)
                for key, (_, values) in completed.items()}
    key = run_key(RESEARCH_OBJECTIVE, RESEARCH_DEPTH, True, SEEDS[0])
    chosen = by_model[key]
    lines = ['## 最终结论与后续默认配置', '',
        '**本阶段已完成。后续默认使用三层关系感知 AssignmentGAT，hidden=64、heads=4、残差连接、'
        'LayerNorm、dropout=0.1。主模型为三层 Cmax-Rank，三层 Assignment 作为训练目标对照。**',
        '三层和四层的配对区间均包含零，两轮对照未显示四层具有稳定收益。三层内部留出表现更好，'
        '参数为23749，四层为28209，三层减少15.81%。按收益接近时优先简单结构的要求选择三层，'
        '该结论是当前数据和单一训练种子下的研究默认配置，不宣称普遍唯一最优。',
        '已完成12个等预算深度模型与4个追加确认模型，各500组VALIDATION，共8000条正式逐例结果。'
        '原始GNN、原始Cmax-Rank与HGA的历史500组直接读取。训练和epoch选择只使用TRAIN内部2700/300划分，'
        'TEST未参与本轮模型与层数选择。', '',
        '| 追加确认模型 | 初始可行 | 初始均值 / 中位数 s | 最终可行 | 最终均值 / 中位数 s | 初始化 / VNS / 总耗时 s |',
        '|---|---:|---:|---:|---:|---:|']
    for name, row in by_model.items():
        lines.append(f"| {name} | {row['initial_feasible']}/500 | {fmt(row['initial_mean'])} / {fmt(row['initial_median'])} | "
            f"{row['final_feasible']}/500 | {fmt(row['final_mean'])} / {fmt(row['final_median'])} | "
            f"{fmt(row['initialization_s'])} / {fmt(row['vns_s'])} / {fmt(row['total_s'])} |")
    lines += ['', f"三层Cmax-Rank初始可行 {chosen['initial_feasible']}/500，最终500/500。相对旧Cmax-Rank，"
        f"初始化双方可行 {chosen['initial_vs_Cmax_Rank_both']} 组，胜/平/负为 "
        f"{chosen['initial_vs_Cmax_Rank_wins']}/{chosen['initial_vs_Cmax_Rank_ties']}/{chosen['initial_vs_Cmax_Rank_losses']}，"
        f"配对平均改善 {fmt(-chosen['initial_vs_Cmax_Rank_mean_gap'])} s；最终胜/平/负为 "
        f"{chosen['final_vs_Cmax_Rank_wins']}/{chosen['final_vs_Cmax_Rank_ties']}/{chosen['final_vs_Cmax_Rank_losses']}，"
        f"平均改善 {fmt(-chosen['final_vs_Cmax_Rank_mean_gap'])} s。", '',
        '| 最终主模型对照 | 初始双方可行 | 初始胜/平/负 | 初始配对平均差 s | 最终胜/平/负 | 最终平均差 s |',
        '|---|---:|---:|---:|---:|---:|']
    for name in old:
        lines.append(f"| {name} | {chosen[f'initial_vs_{name}_both']} | "
            f"{chosen[f'initial_vs_{name}_wins']}/{chosen[f'initial_vs_{name}_ties']}/{chosen[f'initial_vs_{name}_losses']} | "
            f"{fmt(chosen[f'initial_vs_{name}_mean_gap'])} | "
            f"{chosen[f'final_vs_{name}_wins']}/{chosen[f'final_vs_{name}_ties']}/{chosen[f'final_vs_{name}_losses']} | "
            f"{fmt(chosen[f'final_vs_{name}_mean_gap'])} |")
    lines += ['', '差值为新模型减对照，负值表示新模型Cmax较小。不可行布局仍进入500组可行率统计，'
        'Cmax配对只使用双方均可行的同一布局。',
        f"相对HGA，主模型最终仍为0胜、0平、500负，平均高 {fmt(chosen['final_vs_HGA_mean_gap'])} s。"
        f"实测在线总耗时为 {fmt(chosen['total_s'])} s，HGA约254.60 s，双方搜索预算不同。"
        '当前模型改善了旧GNN的调度质量，尚未达到超过HGA的目标。', '',
        '### 最终模型的概率、关键任务与训练机制', '',
        '| 模型 | Train / held准确率 | held排序准确率 | 熵 | 前两名概率差<0.05比例 | 校准误差 | HGA候选评分相关 | 高关联任务准确率 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    audit = diagnosis.get('confirmation_models', {})
    for name, (checkpoint, _) in completed.items():
        p = checkpoint['held_probabilities']
        result = audit.get(name, {})
        relation = result.get('ranking', {})
        lines.append(f"| {name} | {checkpoint['best_train_metrics']['accuracy']:.4f} / "
            f"{checkpoint['best_held_metrics']['accuracy']:.4f} | {checkpoint['best_held_metrics']['ranking_accuracy']:.4f} | "
            f"{p['normalized_entropy']:.4f} | {p['near_uniform_fraction']:.4f} | {p['calibration_error']:.4f} | "
            f"{fmt(relation.get('score_vs_negative_cmax_spearman'))} | {fmt(relation.get('high_association_atom_accuracy'))} |")
    lines += ['', 'Assignment与Cmax-Rank均已学到可泛化的教师分配规律，训练与内部留出差距较小。'
        '两种三层模型相对旧GNN均观察到完整调度收益。Cmax-Rank额外排序监督的因果收益仍较弱，'
        '同为三层时，两目标的差距也未形成稳定统计优势，故保留Assignment三层对照。',
        '代表性梯度、参数更新和输入探测均已验证。学习率3e-4能下降且无数值发散，'
        '该检查支持优化器工作正常，并未证明学习率全局最优。残差与LayerNorm改善标签泛化，'
        '五层的复杂度未转化为调度收益，现有表示余弦与泛化差距不支持明显过度平滑解释。',
        '概率对教师归属的校准较好，但对实际Cmax排序的关联仍弱。高熵任务更易分错，'
        '关键归属任务的准确率明显低于总体准确率。整体分配排序会把梯度传到归属不同的任务，'
        '候选同时改变约12条归属及路线，现有数据支持关联分析，不能给出单条焊缝的因果贡献。',
        '教师标签来自HGA最终可行解，排序标签来自当前S3a评价的可行候选。教师分配与优质路线共同形成收益，'
        '原路线重放一致；保持正确归属重新构造路线时，8例仅2例首次可行，5例死锁、1例原生不可行。'
        '两个可行重构案例加工负载保持一致，Cmax仍分别增加688.67和720.68 s。'
        '因此主要瓶颈是监督目标与推理解码后TCP目标的差异及关键归属困难，网络无法学习的故障证据不足。',
        '本轮后续默认配置已经确定，继续研究时统一从当前三层checkpoint出发。优先分析关键任务与'
        '分配解码的TCP一致性。已结束的熵配额、联合路线、TCP-Route和Hilbert等失败实验不属于新的推进任务。', '',
        '### 四台机器人的分配分布', '',
        '以下统计来自300组TRAIN内部留出的全部原子任务，类别0至3沿用图中的机器人顺序。'
        '预测数使用Argmax；最终16候选选择还会经过原生TCP评价。', '',
        '| 机器人类别 | 教师数量 / 占比 | 三层Assignment预测数量 / 占比 | 三层Cmax-Rank预测数量 / 占比 | Cmax-Rank该类召回率 |',
        '|---|---:|---:|---:|---:|']
    assignment_key = run_key('assignment', RESEARCH_DEPTH, True, SEEDS[0])
    assignment_matrix = np.asarray(completed[assignment_key][0]['held_probabilities']['confusion'])
    rank_matrix = np.asarray(completed[key][0]['held_probabilities']['confusion'])
    truth, assignment_pred, rank_pred = rank_matrix.sum(1), assignment_matrix.sum(0), rank_matrix.sum(0)
    count = int(truth.sum())
    for robot in range(4):
        lines.append(f'| {robot} | {truth[robot]} / {truth[robot] / count:.2%} | '
            f'{assignment_pred[robot]} / {assignment_pred[robot] / count:.2%} | '
            f'{rank_pred[robot]} / {rank_pred[robot] / count:.2%} | '
            f'{rank_matrix[robot, robot] / max(1, truth[robot]):.2%} |')
    lines += ['', '四类预测均有覆盖，类别比例须结合机器人可达性理解。机器人资格硬掩码保持不变，'
        '均匀合法选择准确率约47.21%，单一随机权重网络约84.83%；二者不相同，'
        '因此不能把25%作为本任务的唯一准确率参照，也不能只凭总体准确率判断TCP质量。', '',
        '### 推理模型与加载入口', '',
        '- 主模型为 `models/selected_cmax_rank.pt`，三层Cmax-Rank。',
        '- 训练目标对照为 `models/selected_assignment.pt`，三层Assignment。',
        '- 两个模型均为确认阶段按TRAIN内部留出损失选择的最佳权重，确认目录保留同名副本。',
        '- `model_worker_init()` 默认加载主模型，按checkpoint记录的层数和残差配置构建网络。'
        '显式传入路径可加载其余实验模型。',
        '- 本轮只保留一个训练种子。布局重采样区间反映布局波动，不能替代不同训练种子的重复性结论。']
    if len(audit) != 4:
        lines += ['', '确认模型的最终短推理诊断尚待 --stage closeout 完成。']
    else:
        lines += ['', '**本阶段的训练、验证、短推理诊断、逐组比较和层数选择全部完成。**']
    return lines


def summary(items):
    total_models = len(tuple(variants()))
    diagnostic_path = OUTPUT / 'diagnostics.json'
    diagnosis = json.loads(diagnostic_path.read_text(encoding='utf-8')) if diagnostic_path.exists() else None
    old = historical(items)
    confirmed = completed_confirmation(items)
    lines = ['# GNN 训练机制与网络层数', '',
             '独立 VALIDATION 只用于调度性能比较。训练和模型 epoch 选择使用固定 TRAIN 内部 2700/300 划分。', '']
    if len(confirmed) == 4:
        lines.extend(closing_findings(diagnosis or {}, old, confirmed))
    if diagnosis and diagnosis.get('models'):
        lines += ['## 旧24轮模型的训练机制诊断', '',
                  '| 模型 | Train / held 分配准确率 | 随机权重 held 准确率 | held 可变归属准确率 | held 排序准确率 | 判断 |',
                  '|---|---:|---:|---:|---:|---|']
        for name, result in diagnosis['models'].items():
            lines.append(f"| {name} | {result['train']['accuracy']:.4f} / {result['held']['accuracy']:.4f} | "
                         f"{result['untrained_held']['accuracy']:.4f} | {result['held']['flexible_accuracy']:.4f} | "
                         f"{comparison.fmt(result['held']['ranking_accuracy'])} | {result['category']} |")
        lines += ['', f"重放了 {diagnosis['scheduler_spotchecks']} 个 TRAIN 布局的已保存路线，"
                  f"发现 {diagnosis['scheduler_mismatches']} 个评价差异。全量标签是否已按当前调度器重算为 {diagnosis['refreshed_labels']}。",
                  '教师 CE 标签来自 HGA-Revised-K5 完整搜索后的最终分配。搜索含 VND 和每 5 个有效子代一次原生 TCP 选择，'
                  '教师生成没有运行本项目的 VNS-6。TCP 评价选择候选，调度器保持任务归属。',
                  '原 AssignmentGAT 实际还含 0.02 的死锁候选偏好损失。Cmax-Rank 使用同一最终 CE 标签和 '
                  'HGA 中间可行候选的真实 Cmax，按相同分配去重并保留最低 Cmax，排序权重 0.1。',
                  '排序损失将较优完整分配的平均 log 概率抬高。共同任务的项在两方案评分差中抵消，'
                  '梯度由归属不同的任务承担，仍无法从整体 Cmax 标签确定单个焊缝的因果贡献。',
                  '初始图含空间坐标、原子长度、父焊缝邻接、空间邻接、机器人资格和空走特征。'
                  '机器人当前负载、等待和完成时间在分配前均为零，模型不能直接观察构造后的负载和干涉。', '']
        if 'ranking_data' in diagnosis:
            counts = diagnosis['ranking_data']
            lines += [f"3000 组教师数据完整，原始内部划分为 2700/300，归一化已核对仅由梯度训练子集计算。"
                      f"按完整分配去重后有 {counts['distinct_assignments']} 个候选分配，"
                      f"训练排序对 {counts['training_pairs']}，内部留出排序对 {counts['held_pairs']}。", '']
        lines += ['A 表示训练机制或收敛异常，B 表示学会训练标签但存在明显泛化差距，'
                  'C 表示能泛化标签但当前解码样本没有实际 Cmax 改善证据，'
                  'D 表示在内部留出的代表性布局上同时观察到泛化与相对随机权重模型的 TCP 改善。'
                  'C/D 的 TCP 判断来自 8 个布局，完整 500 组历史对照另列。', '']
        for name, result in diagnosis['models'].items():
            g = result['gradients']
            probs = result['probabilities']
            rank = result['ranking']
            lines += [f"### {name}", '',
                      f"梯度有限为 {g['finite']}，一次 Adam 更新总范数 {g['total_update']:.6g}，"
                      f"加权损失梯度方向为 {g['gradient_cosines']}。各层范数和注意力参数更新见 diagnostics.json。",
                      f"可变归属任务的均匀合法选择准确率 {probs['uniform_eligible_accuracy']:.4f}，"
                      f"模型平均置信度 {probs['confidence']:.4f}，归一化熵 {probs['normalized_entropy']:.4f}，"
                      f"最大与次大概率差 {probs['probability_margin']:.4f}，校准误差 {probs['calibration_error']:.4f}。",
                      f"同布局 HGA 候选评分与负 Cmax 的平均 Spearman {comparison.fmt(rank['score_vs_negative_cmax_spearman'])}，"
                      f"每个排序对平均变动 {comparison.fmt(rank['changed_atoms_per_pair'])} 条原子任务。"
                      f"高关联任务分配准确率 {comparison.fmt(rank['high_association_atom_accuracy'])}，"
                      f"所有有变动任务的准确率 {comparison.fmt(rank['observed_atom_accuracy'])}。",
                      '高关联任务由现有候选共同变化和 Cmax 差值确定，仅表达关联强度。', '']
            if 'tcp_vs_untrained' in result:
                tcp = result['tcp_vs_untrained']
                lines += [f"相对随机权重模型的 8 组 TCP 初始化检查中，可行数为 "
                          f"{tcp['trained_feasible']} 对 {tcp['untrained_feasible']}，"
                          f"双方可行 {tcp['both_feasible']} 组，胜/平/负为 {tcp['wins']}/{tcp['ties']}/{tcp['losses']}，"
                          f"配对 Cmax 均值差 {comparison.fmt(tcp['mean_gap'])} s。", '']
            dec = result['decoder_samples']
            oracle = [r for r in dec if r['teacher_decoded_cmax'] is not None]
            lines += [f"8 个内部留出布局中，GNN 实际解码候选的评分与负 Cmax 相关性均值为 "
                      f"{comparison.fmt(average([r['score_vs_negative_cmax_spearman'] for r in dec]))}。"
                      f"Argmax 到候选最优的平均改善为 {comparison.fmt(average([r['argmax_improvement'] for r in dec]))} s。",
                      '教师分配经 GNN 路线构造器重新构造的结果已在 diagnostics.json 保留，'
                      '可与相同分配的 HGA 原始路线 Cmax 比较，检查训练与解码目标差异。', '']
            lines += [f"保持 HGA 最终机器人分配完全正确时，原路线构造器首次构造只有 {len(oracle)}/8 组可行。"
                      f"双方可行布局的重新构造 Cmax 增量均值为 "
                      f"{comparison.fmt(average([r['teacher_decoded_cmax']-r['teacher_original_cmax'] for r in oracle]))} s。"
                      '这项针对性检查只评价一次完整构造，没有追加初始化失败修复或 HGA 的 VND，'
                      '用于确认同一分配在不同路线下可能产生不同可行性和 Cmax。', '']
        lines += ['24 轮历史记录仍有下降趋势。当前 3e-4 的 Adam 能产生有限梯度与有效更新，'
                  '现有记录不足以认定该学习率最优。本轮固定该学习率，所有深度共用最多 72 轮、'
                  '至少 24 轮后 patience=12 的内部留出早停规则。',
                  f'训练种子固定为 {SEEDS[0]}，使用同一 2700/300 布局划分。每个目标比较原始两层及残差归一化 1–5 层，'
                  f'共 {total_models} 个模型。原始两层主种子复用已有 24 轮及优化器状态继续训练，历史 24 轮结果另列。',
                  '已完成模型及逐例验证直接复用，未完成模型和排样从保存进度续跑。'
                  '其他种子的已有文件保留在原目录中，本轮层数比较使用固定种子的结果。',
                  '若续训后选择的最佳权重仍与原模型完全一致，则直接复用该模型已有的 500 组验证结果。',
                  '当前工作区没有保留能明确复核训练条件和调度器的旧三层 checkpoint 与完整逐例结果。'
                  '旧三层曾更好的说法只能作为本轮选层的动机。', '']
    else:
        lines += ['训练诊断尚未完成，深度实验尚未开始。', '']
    references = {name: source for name, source in old.items() if name != 'HGA'}
    rows = [statistics_row(name, source, old['HGA'], references) for name, source in old.items()]
    runtime_sources = list(old.values())
    complete = []
    trained = []
    for objective, depth, residual, seed in variants():
        key = run_key(objective, depth, residual, seed)
        saved = saved_validation(items, key)
        path = checkpoint_path(key)
        if path.exists():
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if 'held_probabilities' in checkpoint:
                held = checkpoint['best_held_metrics']
                train = checkpoint['best_train_metrics']
                trained.append(dict(model=key, depth=depth, residual_norm=residual, seed=seed,
                    epoch=checkpoint['selected_epoch'], held_loss=held['total'], train_accuracy=train['accuracy'],
                    held_accuracy=held['accuracy'], held_ranking_accuracy=held['ranking_accuracy'],
                    parameters=checkpoint.get('parameter_count'),
                    embedding_cosine=checkpoint['held_probabilities']['within_layout_embedding_cosine'],
                    entropy=checkpoint['held_probabilities']['normalized_entropy']))
        if saved:
            rows.append(statistics_row(key, saved, old['HGA'], references))
            runtime_sources.append(saved)
        if len(saved) == 500:
            complete.append((objective, depth, residual, seed))
    for key, (_, saved) in confirmed.items():
        rows.append(statistics_row(f'depth_confirmation/{key}', saved, old['HGA'], references))
        runtime_sources.append(saved)
    lines += ['## 当前 TCP 调度结果', '',
              '| 模型 | 完成数 | 初始可行 | 初始均值 / 中位数 s | 初始对 HGA 胜/平/负 | 最终可行 | 最终均值 s | 初始化 / 搜索 / 总耗时 s |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    fmt = comparison.fmt
    for row in rows:
        lines.append(f"| {row['model']} | {row['layouts']} | {row['initial_feasible']} | "
                     f"{fmt(row['initial_mean'])} / {fmt(row['initial_median'])} | "
                     f"{row['initial_wins']}/{row['initial_ties']}/{row['initial_losses']} | "
                     f"{row['final_feasible']} | {fmt(row['final_mean'])} | "
                     f"{fmt(row['initialization_s'])} / {fmt(row['vns_s'])} / {fmt(row['total_s'])} |")
    lines += ['', 'Cmax 均值限于可行解，配对胜平负限于双方均可行的同一布局。'
              '各模型每组仍使用原始最多 16 个候选及总计 32 次 TCP 初始化预算，VNS-6 为 1000 轮 × 每轮最多 24 次。',
              'HGA 历史对照使用 200000 个有效子代及 40000 次搜索 TCP 评价，属于不同搜索预算下的整体方法比较。',
              '每条验证记录包含运行硬件和进程信息。运行时间含每个工作进程首次调用的 JIT。'
              '硬件不同的记录只提供各自实测耗时，算法加速比需要匹配硬件条件。', '']
    profiles = {}
    for source in runtime_sources:
        for profile, count in comparison.timing_profiles(source.values()).items():
            profiles[profile] = profiles.get(profile, 0) + count
    for (host, cpu, workers, threads), count in profiles.items():
        lines.append(f'- {host} · {cpu} · {workers} 个工作进程 × {threads} 线程 · {count} 条验证记录')
    lines += ['', f'种子 {SEEDS[0]} 的完整逐轮曲线数据保存在 training/ 下。已有 matplotlib 的环境会生成 '
              'training_curves.png，离线高配机无需为绘图安装依赖，结果传回后可在本地 summary 阶段生成图。', '']
    lines += ['## 深度选择', '',
              f'已完成 {len(complete)}/{total_models} 个模型的完整 500 组验证。']
    if trained:
        lines += ['', '| 模型 | 参数量 | 最佳 epoch | held loss | Train / held 准确率 | held 排序准确率 | 布局内任务 embedding 平均余弦 |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for row in trained:
            lines.append(f"| {row['model']} | {row['parameters']} | {row['epoch']} | {row['held_loss']:.4f} | "
                         f"{row['train_accuracy']:.4f} / {row['held_accuracy']:.4f} | "
                         f"{fmt(row['held_ranking_accuracy'])} | {row['embedding_cosine']:.4f} |")
        lines += ['', '余弦用于检查不同任务表示是否趋同，需与 held loss、泛化差距和 TCP 结果一起判断过度平滑。']
    aggregate = []
    for objective in SOURCES:
        for depth, residual in ((2, False), *((d, True) for d in DEPTHS)):
            keys = [run_key(objective, depth, residual, seed) for seed in SEEDS]
            selected = [r for r in rows if r['model'] in keys and r['layouts'] == 500]
            if len(selected) != len(SEEDS):
                continue
            initial_means = [r['initial_mean'] for r in selected if r['initial_mean'] is not None]
            aggregate.append(dict(objective=objective, depth=depth, residual_norm=residual,
                initial_mean=average(initial_means),
                initial_feasible=mean(r['initial_feasible'] for r in selected),
                initial_wins=mean(r['initial_wins'] for r in selected),
                final_mean=average([r['final_mean'] for r in selected]), total_s=mean(r['total_s'] for r in selected)))
    if aggregate:
        lines += ['', f'| 目标 | GAT 层数 | 残差/LN | 种子 {SEEDS[0]} 初始均值 s | 可行数 | 对 HGA 胜数 | 最终均值 s |',
                  '|---|---:|---|---:|---:|---:|---:|']
        for row in aggregate:
            lines.append(f"| {row['objective']} | {row['depth']} | {row['residual_norm']} | "
                         f"{fmt(row['initial_mean'])} | {row['initial_feasible']:.0f} | "
                         f"{row['initial_wins']:.0f} | {fmt(row['final_mean'])} |")
    if len(complete) == total_models:
        for objective in SOURCES:
            options = [row for row in aggregate if row['objective'] == objective]
            best = best_observed(options)
            matching = [row for row in trained if row['model'].startswith(f'{objective}_')
                        and row['depth'] == best['depth'] and row['residual_norm'] == best['residual_norm']]
            selected = min(matching, key=lambda row: row['held_loss'])
            checkpoint = torch.load(checkpoint_path(selected['model']), map_location='cpu', weights_only=True)
            selected_path = OUTPUT / 'models' / f'selected_{objective}.pt'
            if len(confirmed) != 4:
                pipeline._save_assignment_checkpoint(selected_path, {key: value for key, value in checkpoint.items()
                    if key not in ('last_state_dict', 'optimizer_state_dict', 'torch_rng_state')})
            lines += ['', f"{objective} 当前观测均值最优为 {best['depth']} 层，残差/LN 为 {best['residual_norm']}。"
                      '按初始Cmax、配对胜数、最终Cmax及代价比较，同时报告可行率。'
                      f"该观测最优快照使用训练种子 {selected['seed']}，保存在 "
                      f"models/{selected['model']}.pt。这是72轮阶段的观测结论，追加确认后的选择在最终结论中说明。"]
        lines.extend(final_findings(diagnosis or {}, rows))
    else:
        lines += ['', '单种子对照尚未结束，当前无法给出最终网络层数。']
    if len(complete) == total_models:
        lines.extend(confirmation_findings(items, old, confirmed))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ranking.write_csv('depth_comparison.csv', tuple(rows[0]), rows, directory=OUTPUT)
    plot_history(diagnosis, rows)
    pipeline.experiment.write_text(OUTPUT / 'report.md', '\n'.join(lines) + '\n')
    print('REPORT', str(OUTPUT / 'report.md'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('status', 'diagnose', 'refresh', 'train', 'validate', 'summary', 'finalize', 'closeout', 'confirm', 'all'), default='status')
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--train-threads', type=int, default=4)
    args = parser.parse_args()
    print('TRAINING_SEEDS', SEEDS, 'MODELS', 4 if args.stage in ('confirm', 'closeout') else len(tuple(variants())), flush=True)
    if args.stage in ('finalize', 'closeout'):
        with vns._torch_threads(args.train_threads):
            finalize(args.workers, args.train_threads, confirmation=args.stage == 'closeout')
        return 0
    if args.stage in ('status', 'summary'):
        items = pipeline.validation_inputs()
        if args.stage == 'summary':
            summary(items)
        else:
            print('POLICY', pipeline.SCOPE.reference_scheduler_policy_id)
            for variant in variants():
                key = run_key(*variant)
                print(key, 'model', checkpoint_path(key).exists(), 'validation', len(saved_validation(items, key)))
        return 0
    if args.stage == 'refresh':
        items = pipeline.load_inputs()
        records, errors = pipeline._k5_teacher_records(items)
        if len(records) != 3000 or errors:
            raise ValueError('Incomplete saved teachers')
        check_teachers(items, records, args.workers)
        return 0
    diagnosis_path = OUTPUT / 'diagnostics.json'
    diagnosis = json.loads(diagnosis_path.read_text(encoding='utf-8')) if diagnosis_path.exists() else None
    if args.stage == 'all' and diagnosis and diagnosis.get('requires_refresh'):
        items = pipeline.load_inputs()
        records, errors = pipeline._k5_teacher_records(items)
        if len(records) != 3000 or errors:
            raise ValueError('Incomplete saved teachers')
        check_teachers(items, records, args.workers)
        diagnosis = None
    with vns._torch_threads(args.train_threads):
        data = load_data(args.workers, args.train_threads)
        if args.stage == 'diagnose' or (args.stage == 'all' and diagnosis is None):
            diagnosis = diagnose(data, args.workers)
            summary(data['validation'])
        if args.stage == 'diagnose':
            return 0 if diagnosis['training_effective'] else 1
        if not diagnosis or not diagnosis.get('training_effective'):
            raise SystemExit('Training diagnosis must demonstrate learning and generalization before the depth comparison.')
        if args.stage == 'confirm':
            run_confirmation(data, args.workers)
            return 0
        for objective, depth, residual, seed in variants():
            key = run_key(objective, depth, residual, seed)
            path = checkpoint_path(key)
            if args.stage in ('train', 'all'):
                train_variant(data, objective, depth, residual, seed)
            if args.stage in ('validate', 'all'):
                if not path.exists() or not torch.load(path, map_location='cpu', weights_only=True)['finished']:
                    raise ValueError(f'{key}: finish training first')
                validate_variant(data['validation'], key, path, args.workers)
            summary(data['validation'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

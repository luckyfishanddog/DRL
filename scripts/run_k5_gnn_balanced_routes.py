"""GNN allocation with merged-load balancing and conflict-aware route selection.

Run from DRL with Python -B. Results go to the console by default. --save appends and resumes a single CSV.
    python -B scripts/run_k5_gnn_balanced_routes.py
    python -B scripts/run_k5_gnn_balanced_routes.py --stride 10 --variants full no-balance no-risk neither no-prior spatial
    python -B scripts/run_k5_gnn_balanced_routes.py --workers 24 --vns-rounds 1000 --save
    python -B scripts/run_k5_gnn_balanced_routes.py --workers 24 --vns-k5 --save

Each variant starts from a fresh workspace. Only reporting reads historical comparisons.
Rank 4**4 combinations per allocation on nominal operation timelines. The unchanged
native S3a dispatcher evaluates up to six distinct plans per allocation and determines
the winner. No HGA route, training label or validation score guides the construction.
--vns-k5 counts 200,000 valid VNS-6 proposals. Each complete same-neighborhood
batch of five sends the plan with the lowest maximum oriented route time to native TCP.
An incomplete batch consumes proposals but no TCP call. Only TCP decides acceptance.
One continuous run records the initial solution, proposal 1,000 and every 5,000
proposals thereafter in the CSV convergence column, with cumulative wall times.
On interruption, repeat the same --save command to resume completed layouts.
"""
from __future__ import annotations

import argparse
import csv
from itertools import product
import json
import math
from statistics import mean, median
import sys
import time

sys.dont_write_bytecode = True
import run_hga_k2_0p5m_train as pipeline

from numba import njit
import numpy as np
import torch

from mrta_baselines.hga import _repair_oriented_first
from mrta_baselines.wag_vns import _home
from mrta_reference.tcp_scheduler import _templates, initial_pair_conflict, tcp_conflict
from mrta_search.cmaxrank_fixed_route import _nearest_directed, construct_fixed_routes, numeric_owners
from mrta_search.gnn_vns_br import FixedWorkspace, initial_assignment_graph, route_identity
from mrta_search.per_robot_route_decoder import canonical_jobs
from mrta_search.traditional_vns import (
    VNS6, VNS_EVALUATIONS, VNS_ROUNDS, _legacy_ownerships, _state_score, run_vns,
)

WEIGHTS = pipeline.ROOT / 'models/selected_cmax_rank.pt'
VARIANTS = ('full', 'no-balance', 'no-risk', 'neither', 'no-prior', 'spatial')
STRATEGIES = 'ABCD'
RECIPES = np.array(list(product(range(4), repeat=4)), dtype=np.int64)
PER_ALLOCATION = 6
K5_CANDIDATES = 200_000
K5_CHECKPOINTS = (1_000, *range(5_000, K5_CANDIDATES + 1, 5_000))
K5_BATCH = 5
K5_METHOD = 'VNS-6-K5'
K5_OUTCOMES = tuple('vns_' + name for name in pipeline.TCP_OUTCOMES)

try:
    import scipy.linalg.cython_blas  # Numba needs this to compile np.dot in strategy B.
except ImportError:
    HAVE_SCIPY_BLAS = False
else:
    HAVE_SCIPY_BLAS = True


def construct_family(workspace, owners, strategy, *, seed):
    if strategy != 'B' or HAVE_SCIPY_BLAS:
        return construct_fixed_routes(workspace, owners, strategy, seed=seed)

    # Run the same nearest-neighbor loop with NumPy's own dot implementation.
    # Keep the shared module and the JIT-compiled repair and scheduler unchanged.
    nearest = getattr(_nearest_directed, 'py_func', _nearest_directed)
    w = workspace.numeric
    jobs = canonical_jobs(workspace, numeric_owners(workspace, owners))
    routes, bits = [], []
    for robot in range(4):
        route, directions = nearest(jobs[robot], w.points, np.array(_home(robot, workspace.config)))
        routes.append(route)
        bits.append(directions)
    return _repair_oriented_first(routes, bits, w.points, w.travel, w.parameters, len(w.processing))


@njit
def balance_runs(seed, logp, weld, lookup, overhead, prior_s, change_s):
    """Best-improvement moves of any contiguous subrun of one owner.

    Minimize max(P) + mean(P) - prior_s * sum(log p) + change_s * Hamming(seed).
    P includes setup/post once per maximal merged run. Moving a subrun can
    split a source job or join two destination jobs, even away from route ends.
    Arrays here are in the numeric workspace's geometric atom order.
    """
    owners = seed.copy()
    n = len(seed)
    loads = np.zeros(4)
    for i in range(n):
        new_job = i == 0 or lookup[i - 1, i + 1] < 0 or owners[i - 1] != owners[i]
        loads[owners[i]] += weld[i] + overhead * new_job
    for _ in range(n):
        peak = max(loads)
        best_delta = -1.e-7
        start = stop = target = 0
        take = put = 0.
        for i in range(n):
            src = owners[i]
            left = owners[i - 1] if i and lookup[i - 1, i + 1] >= 0 else -1
            for dst in range(4):
                if dst == src:
                    continue
                work = penalty = 0.
                for j in range(i + 1, n + 1):
                    if lookup[i, j] < 0 or owners[j - 1] != src or not math.isfinite(logp[j - 1, dst]):
                        break
                    work += weld[j - 1]
                    penalty += prior_s * (logp[j - 1, src] - logp[j - 1, dst])
                    penalty += change_s * (int(seed[j - 1] == src) - int(seed[j - 1] == dst))
                    right = owners[j] if j < n and lookup[j - 1, j + 1] >= 0 else -1
                    debit = work + overhead * (1 - int(left == src) - int(right == src))
                    credit = work + overhead * (1 - int(left == dst) - int(right == dst))
                    new_peak = max(loads[src] - debit, loads[dst] + credit)
                    for robot in range(4):
                        if robot != src and robot != dst:
                            new_peak = max(new_peak, loads[robot])
                    delta = new_peak - peak + .25 * (credit - debit) + penalty
                    if delta < best_delta:
                        best_delta, start, stop, target = delta, i, j, dst
                        take, put = debit, credit
        if not stop:
            break
        loads[owners[start]] -= take
        loads[target] += put
        owners[start:stop] = target
    return owners, loads


@njit
def nominal_conflicts(first, second, r, s, params):
    """Intersect two no-WAIT timelines. Each overlapping operation pair counts once."""
    if not len(first) or not len(second):
        return 0, 0, 0
    head = initial_pair_conflict(first[0, 1:3], second[0, 1:3], r, s, params)
    count = welding = cursor = 0
    for a in first:
        while cursor < len(second) and second[cursor, 6] < a[5]:
            cursor += 1
        j = cursor
        while j < len(second) and second[j, 5] <= a[6]:
            b = second[j]
            if tcp_conflict(a, b, r, s, params[3], params[4], params[5]):
                count += 1
                if a[8] == 2 or b[8] == 2:
                    welding += 1
            j += 1
    return int(head), count, welding


@njit
def score_recipes(routes, bits, points, processing, params, recipes):
    """Only 6 robot pairs x 16 strategy pairs need continuous-time checks."""
    plans = [_templates(route, d, points, processing, params) for route, d in zip(routes, bits)]
    ends = np.zeros(len(plans))
    risks = np.zeros((len(plans), len(plans), 3))
    for i, first in enumerate(plans):
        if len(first):
            ends[i] = first[-1, 6]
        for j, second in enumerate(plans):
            if i % 4 < j % 4:
                risks[i, j] = nominal_conflicts(first, second, i % 4, j % 4, params)
    scores = np.zeros((len(recipes), 4))
    for k, recipe in enumerate(recipes):
        for r in range(4):
            i = recipe[r] * 4 + r
            scores[k, 3] = max(scores[k, 3], ends[i])
            for s in range(r + 1, 4):
                j = recipe[s] * 4 + s
                for z in range(3):
                    scores[k, z] += risks[i, j, z]
    return scores


def shortlist(workspace, families, use_risk):
    w = workspace.numeric
    routes = [row for rs, _ in families for row in rs]
    bits = [row for _, ds in families for row in ds]
    scores = score_recipes(routes, bits, w.points, w.processing, w.parameters, RECIPES)
    # Heuristic weights in seconds. Head conflicts and diversity are handled
    # identically in both arms of the temporal-risk ablation.
    head, conflicts, welding, peak = scores.T
    cost = peak + 1.e6 * head
    if use_risk:
        cost += 25. * (conflicts + welding)
    seen = set()
    while len(seen) < PER_ALLOCATION:
        k = int(np.argmin(cost))
        if not math.isfinite(cost[k]):
            return
        cost[k] = math.inf
        recipe = RECIPES[k]
        ids = 4 * recipe + np.arange(4)
        plan = [routes[i] for i in ids], [bits[i] for i in ids]
        key = route_identity(*plan)
        if key in seen:
            continue
        seen.add(key)
        yield plan, key, ''.join(STRATEGIES[i] for i in recipe), int(conflicts[k])
        shared = (RECIPES == recipe).sum(axis=1)
        cost += 50. * np.maximum(shared - 1, 0)


@torch.inference_mode()
def assignment_prior(workspace, model, spatial):
    if spatial:
        # Simple nonlearned control for this 20 x 12 m workspace. Scales are
        # 1 m along X and 0.5 m along Y. Only physical eligibility is shared.
        centers = workspace.centers[list(workspace.atom_nodes)]
        x, y = 10. - centers[:, 0], (centers[:, 1] - 6.) / .5
        scores = np.column_stack((x + y, y, x, np.zeros_like(x)))
        scores[~workspace.numeric.eligible[list(workspace.atom_nodes)]] = -np.inf
        logp = scores - np.log(np.exp(scores).sum(1, keepdims=True))
        return np.exp(logp), logp
    logits = model(initial_assignment_graph(workspace))
    return logits.softmax(1).numpy(), logits.log_softmax(1).numpy().astype(float)


def initialize(workspace, model, geometry_seed, variant='full', seed=pipeline.SEED):
    """Return one State and its diagnostics. No reference solutions enter the search."""
    w, config = workspace.numeric, workspace.config
    probabilities, logp = assignment_prior(workspace, model, variant == 'spatial')
    ids = np.array([workspace.atom_index[int(node)] for node in w.atomic_nodes])
    overhead = config.t_pre + config.t_post
    weld = w.processing[w.atomic_nodes] - overhead
    prior_weight = 0. if variant == 'no-prior' else 20.
    seen = set()
    calls = workspace.evaluations
    feasible = 0
    best = None
    selected = {}
    for index, (_, original) in enumerate(_legacy_ownerships(probabilities, seed)):
        owners = original.copy()
        if variant not in ('no-balance', 'neither'):
            owners[ids], _ = balance_runs(original[ids], logp[ids], weld, w.fixed_lookup,
                                          overhead, prior_weight, 20.)
        families = [construct_family(workspace, owners, strategy,
                                     seed=seed + int(geometry_seed) + 1009 * index)
                    for strategy in STRATEGIES]
        for plan, key, recipe, conflicts in shortlist(workspace, families, variant not in ('no-risk', 'neither')):
            if key in seen:
                continue
            seen.add(key)
            state = workspace.evaluate(*plan)
            if state.native_code is None:
                raise ValueError('invalid route before native evaluation')
            feasible += int(state.feasible)
            if best is None or _state_score(state) > _state_score(best):
                best = state
                selected = dict(allocation=index, recipe=recipe, nominal_conflicts=conflicts,
                                changed_atoms=int(np.count_nonzero(owners != original)))
    if best is None:
        raise ValueError('empty allocation pool')
    return best, dict(selected, init_calls=workspace.evaluations - calls, feasible_plans=feasible)


def decomposition(state):
    """Additive accounting over the executed schedule, allowing the critical robot to change."""
    if not state.feasible:
        return {}
    moves = np.array([ops[ops[:, 8] == 0, 0].sum() for ops in state.operations])
    peak = float(max(state.loads))
    before_wait = float(max(state.loads + moves))
    return dict(peak_processing_s=peak, move_increment_s=before_wait - peak,
                wait_increment_s=state.value - before_wait, jobs=sum(map(len, state.routes)))


def k5_curve(row, result, checkpoints):
    """The same clock and accounting as vns_s and total_s, including first JIT."""
    init_s = row['workspace_s'] + row['initialization_s']
    curve = [dict(rounds=0, cmax_s=row['initial_cmax_s'], vns_s=0., total_s=init_s, vns_calls=0)]
    for step, value, seconds, calls in zip(checkpoints, result.convergence, result.checkpoint_seconds,
                                            result.checkpoint_evaluations, strict=True):
        if seconds is not None:
            curve.append(dict(rounds=step, cmax_s=value, vns_s=seconds, total_s=init_s + seconds, vns_calls=calls))
    return curve


def solve(item, model, variant, rounds, seed, genes=False, *, vns_k5=False):
    started = time.perf_counter()
    workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG, normalization=model.normalization)
    prepared = time.perf_counter()
    initial, stats = initialize(workspace, model, item['geometry_seed'], variant, seed)
    row = dict(layout_id=item['name'], geometry_seed=item['geometry_seed'], atomic_task_count=item['atoms'],
               variant=variant, seed=seed, rounds=rounds, evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id,
               workspace_s=prepared - started,
               initialization_s=time.perf_counter() - prepared, initial_status=initial.status.value,
               initial_cmax_s=initial.value if initial.feasible else None, **stats, **decomposition(initial))
    if genes:
        row['routes'] = [[workspace.numeric.ids[node] for node in route] for route in initial.routes]
        row['directions'] = [bits.tolist() for bits in initial.bits]
    if rounds:
        if vns_k5:
            checkpoints = tuple(n for n in K5_CHECKPOINTS if n < rounds) + (rounds,)
            result = run_vns(workspace, initial, VNS6, seed, rounds=rounds, budget=None,
                             tcp_batch_size=K5_BATCH, checkpoints=checkpoints)
            row.update(search_method=K5_METHOD, candidates_per_tcp=K5_BATCH,
                       tcp_evaluation_limit=rounds // K5_BATCH,
                       screened_candidates=result.screened_candidates,
                       discarded_candidates=result.discarded_candidates)
            row.update(zip(K5_OUTCOMES, result.tcp_outcomes, strict=True))
        else:
            result = run_vns(workspace, initial, VNS6, seed, rounds=rounds, budget=VNS_EVALUATIONS)
        if genes:
            row['final_routes'] = [[workspace.numeric.ids[node] for node in route] for route in result.state.routes]
            row['final_directions'] = [bits.tolist() for bits in result.state.bits]
        row.update(final_status=result.state.status.value,
                   final_cmax_s=result.state.value if result.state.feasible else None,
                   convergence=k5_curve(row, result, checkpoints) if vns_k5 else result.convergence,
                   rounds=result.iterations,
                   vns_calls=result.evaluations, vns_s=result.seconds)
    row['total_s'] = row['workspace_s'] + row['initialization_s'] + row.get('vns_s', 0.)
    return row


def archived_scores(items, phase, *, compare_vns6=False):
    root = pipeline.ROOT / 'experiments'
    sources = {
        'hybrid': [root / 'gnn_init_vns_k5_hybrid_fixed_route_vns/final_validation.csv'],
        'HGA-Revised-K5': [root / 'hga_revised_k5_validation/results.csv'],
        'WAG': [root / 'wag_vns_s3a_validation' / name for name in ('results.csv', 'results_remaining.csv')],
    }
    if compare_vns6:
        sources['balanced-VNS-6'] = [CSV_PATH]
        sources['balanced-VNS-6-K5-20000'] = [K5_PREVIOUS_PATH]
    by_id = {item['name']: item for item in items}
    for name, paths in sources.items():
        scores = {}
        for path in paths:
            if not path.is_file():
                continue
            with path.open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    if path in (CSV_PATH, K5_PREVIOUS_PATH) and (
                            row['variant'] != 'full' or int(row['seed']) != pipeline.SEED
                            or int(row['rounds']) != (VNS_ROUNDS if path == CSV_PATH else 20_000)):
                        continue
                    key = row['layout_id']
                    if key not in by_id or row.get('error'):
                        continue
                    item = by_id[key]
                    if int(row['atomic_task_count']) != item['atoms']:
                        continue
                    if row.get('geometry_seed') and int(row['geometry_seed']) != item['geometry_seed']:
                        continue
                    if row.get(phase) and math.isfinite(float(row[phase])):
                        scores[key] = float(row[phase])
        yield name, scores


def paired(scores, other):
    gaps = np.array([value - other[key] for key, value in scores.items() if key in other])
    if not len(gaps):
        return dict(common=0)
    rng = np.random.default_rng(12)
    samples = rng.choice(gaps, (5000, len(gaps)), replace=True).mean(axis=1)
    return dict(common=len(gaps), mean_delta_s=float(gaps.mean()), median_delta_s=float(np.median(gaps)),
                wins=int((gaps < -1.e-7).sum()), ties=int((abs(gaps) <= 1.e-7).sum()),
                losses=int((gaps > 1.e-7).sum()), bootstrap95_s=np.percentile(samples, [2.5, 97.5]).tolist())


def report(items, results, phase, compare_history, *, compare_vns6=False):
    references = dict(archived_scores(items, phase, compare_vns6=compare_vns6)) if compare_history else {}
    for variant, rows in results.items():
        scores = {row['layout_id']: row[phase] for row in rows if row[phase] is not None}
        fields = (('init_calls', 'feasible_plans', 'workspace_s', 'initialization_s', 'changed_atoms',
                   'peak_processing_s', 'move_increment_s', 'wait_increment_s', 'jobs')
                  if phase == 'initial_cmax_s' else ('screened_candidates', 'discarded_candidates',
                                                    'vns_calls', *K5_OUTCOMES, 'vns_s', 'total_s'))
        measurements = {key: mean(row[key] for row in rows if key in row)
                        for key in fields if any(key in row for row in rows)}
        summary = dict(variant=variant, phase=phase, layouts=len(rows), feasible=len(scores),
                       mean_s=mean(scores.values()) if scores else None,
                       median_s=median(scores.values()) if scores else None, averages=measurements,
                       versus={name: paired(scores, other) for name, other in references.items()})
        print(json.dumps(summary, allow_nan=False), flush=True)
        references[variant] = scores


def report_convergence(results):
    """Compare each prefix with the previous checkpoint and with the final observed solution."""
    for variant, rows in results.items():
        curves = [{point['rounds']: point for point in row['convergence']} for row in rows]
        print(f'K5_CONVERGENCE variant={variant} layouts={len(rows)} times=seconds', flush=True)
        print(' rounds    n  mean_Cmax   median_Cmax  gain_prev  gap_final  improve_later_pct'
              '  mean_TCP   mean_VNS_s   median_VNS_s   mean_total_s', flush=True)
        previous = 0
        for step in (0, *K5_CHECKPOINTS):
            pairs = [(curve[previous], curve[step], curve[K5_CANDIDATES]) for curve in curves
                     if previous in curve and step in curve and K5_CANDIDATES in curve
                     and all(curve[k]['cmax_s'] is not None for k in (previous, step, K5_CANDIDATES))]
            if not pairs:
                previous = step
                continue
            current = [p for _, p, _ in pairs]
            scores = [p['cmax_s'] for p in current]
            gains = [before['cmax_s'] - p['cmax_s'] for before, p, _ in pairs]
            gaps = [p['cmax_s'] - final['cmax_s'] for _, p, final in pairs]
            times = [p['vns_s'] for p in current]
            print(f'{step:7d} {len(pairs):4d} {mean(scores):10.3f} {median(scores):13.3f}'
                  f' {mean(gains):10.3f} {mean(gaps):10.3f} {100*mean(g > 1.e-7 for g in gaps):18.2f}'
                  f' {mean(p["vns_calls"] for p in current):9.2f} {mean(times):12.3f}'
                  f' {median(times):14.3f} {mean(p["total_s"] for p in current):14.3f}', flush=True)
            previous = step


CSV_PATH = pipeline.ROOT / 'experiments/gnn_init_vns_k5_balanced_routes/validation.csv'
K5_PREVIOUS_PATH = CSV_PATH.with_name('vns6_k5_20000_validation.csv')
K5_PATH = CSV_PATH.with_name(f'vns6_k5_{K5_CANDIDATES}_validation.csv')
CSV_FIELDS = (
    'layout_id', 'geometry_seed', 'atomic_task_count', 'variant', 'seed', 'rounds', 'evaluation_policy',
    'initial_status', 'initial_cmax_s', 'final_status', 'final_cmax_s', 'init_calls', 'feasible_plans',
    'vns_calls', 'workspace_s', 'initialization_s', 'vns_s', 'total_s', 'allocation', 'recipe',
    'nominal_conflicts', 'changed_atoms', 'peak_processing_s', 'move_increment_s', 'wait_increment_s',
    'jobs', 'routes', 'directions', 'final_routes', 'final_directions', 'convergence', 'runtime_environment',
)
K5_FIELDS = (*CSV_FIELDS, 'search_method', 'candidates_per_tcp', 'tcp_evaluation_limit',
             'screened_candidates', 'discarded_candidates', *K5_OUTCOMES)
TEXT_FIELDS = {'layout_id', 'variant', 'evaluation_policy', 'initial_status', 'final_status', 'recipe', 'search_method'}
JSON_FIELDS = {'routes', 'directions', 'final_routes', 'final_directions', 'convergence', 'runtime_environment'}


def resume(items, variants, seed, rounds, *, vns_k5=False):
    """Load complete rows for the current experiment. The existing CSV writer handles partial tails."""
    items_by_id = {item['name']: item for item in items}
    done = {}
    for record in pipeline.read_csv(K5_PATH if vns_k5 else CSV_PATH):
        name, variant = record['layout_id'], record['variant']
        if name not in items_by_id or variant not in variants:
            continue
        if vns_k5 and (record.get('search_method') != K5_METHOD
                       or int(record['candidates_per_tcp']) != K5_BATCH
                       or int(record['screened_candidates']) != rounds):
            continue
        item = items_by_id[name]
        if (int(record['seed']) != seed or int(record['rounds']) != rounds
                or int(record['geometry_seed']) != item['geometry_seed']
                or int(record['atomic_task_count']) != item['atoms']
                or record['evaluation_policy'] != pipeline.SCOPE.reference_scheduler_policy_id):
            continue
        row = {}
        for field, value in record.items():
            if not value or field in JSON_FIELDS:
                continue
            row[field] = value if field in TEXT_FIELDS else float(value)
        row.setdefault('initial_cmax_s', None)
        if rounds:
            row.setdefault('final_cmax_s', None)
        if vns_k5:
            row['convergence'] = json.loads(record['convergence'])
        done[name, variant] = row
    return done


def append_result(row, environment):
    record = dict(row, runtime_environment=environment)
    for key in JSON_FIELDS.intersection(record):
        record[key] = pipeline.experiment.json_text(record[key])
    path, fields = (K5_PATH, K5_FIELDS) if row.get('search_method') == K5_METHOD else (CSV_PATH, CSV_FIELDS)
    pipeline.experiment.append_row(path.stem, record, directory=path.parent, fieldnames=fields)


def start_worker():
    global _model
    torch.set_num_threads(1)
    _model = pipeline._load_assignment_model(3, path=WEIGHTS)


def worker(job):
    item, variant, rounds, seed, genes, vns_k5 = job
    return solve(item, _model, variant, rounds, seed, genes, vns_k5=vns_k5)


def run_experiment(items, args):
    rounds = K5_CANDIDATES if args.vns_k5 else args.vns_rounds
    path = K5_PATH if args.vns_k5 else CSV_PATH
    completed = resume(items, args.variants, args.seed, rounds, vns_k5=args.vns_k5) if args.save else {}
    results = {name: [] for name in args.variants}
    pending = []
    for item in items:
        for variant in results:
            key = item['name'], variant
            if key in completed:
                results[variant].append(completed[key])
            else:
                pending.append((item, variant, rounds, args.seed, args.genes or args.save, args.vns_k5))

    environment = pipeline.base.resource_info(args.workers)
    environment['nearest_backend'] = 'numba' if HAVE_SCIPY_BLAS else 'numpy'
    environment['timing'] = 'Workspace, initialization and VNS include per-process first JIT, exclude model load'
    environment['workers'] = min(len(pending), pipeline.base.worker_count(environment))
    search = {}
    if args.vns_k5:
        search = dict(search_method=K5_METHOD, round_unit='valid_candidate', candidates_per_tcp=K5_BATCH,
                      checkpoints=(0, *K5_CHECKPOINTS),
                      tcp_evaluation_limit=rounds // K5_BATCH, proxy='max_processing_plus_oriented_inter_job_travel')
        environment.update(search)
    print(json.dumps(dict(split='validation', layouts=len(items), seed=args.seed, vns_rounds=rounds, **search,
                          nearest_backend=environment['nearest_backend'],
                          variants=list(results), evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id,
                          archived_seed=pipeline.SEED, timing_includes_first_jit=True, workers=environment['workers'],
                          resumed=len(completed), csv=str(path) if args.save else None)), flush=True)
    started = time.perf_counter()

    def collect(row):
        # Only the parent writes. The common writer flushes one row per completed job.
        if args.save:
            append_result(row, environment)
        if not args.genes:
            for key in JSON_FIELDS:
                if key != 'convergence' or not args.vns_k5:
                    row.pop(key, None)
        if args.details or args.genes:
            print(json.dumps(row, allow_nan=False), flush=True)
        results[row['variant']].append(row)
        count = sum(map(len, results.values()))
        if count % 10 == 0 or count == len(items) * len(results):
            print(f'{count}/{len(items) * len(results)}  elapsed={time.perf_counter() - started:.1f}s',
                  file=sys.stderr, flush=True)

    pipeline._run_assignment_jobs(pending, set(), args.workers, start_worker, worker, collect)
    for rows in results.values():
        rows.sort(key=lambda row: row['layout_id'])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=['full'],
                        help='no-prior keeps GNN samples but removes their log probabilities from balancing. '
                             'spatial replaces the GNN entirely. neither disables both balancing and temporal risk.')
    parser.add_argument('--stride', type=int, default=1, help='Every nth validation layout in ID order')
    parser.add_argument('--limit', type=int, help='Maximum layouts after striding')
    parser.add_argument('--seed', type=int, default=pipeline.SEED)
    search = parser.add_mutually_exclusive_group()
    search.add_argument('--vns-rounds', type=int, default=0, help='Legacy VNS-6 outer cycles, 0 for initialization only')
    search.add_argument('--vns-k5', action='store_true',
                        help=f'VNS-6-K5, {K5_CANDIDATES} valid proposals, at most {K5_CANDIDATES // K5_BATCH} search TCP calls')
    parser.add_argument('--workers', type=int, default=1, help='Maximum CPU processes, one thread per process')
    parser.add_argument('--save', action='store_true',
                        help=f'Append and resume {K5_PATH.name} for --vns-k5 or {CSV_PATH.name} otherwise')
    parser.add_argument('--details', action='store_true', help='Print each row as JSON')
    parser.add_argument('--genes', action='store_true', help='Print route and direction genes with each new row')
    args = parser.parse_args()
    if args.stride < 1 or (args.limit is not None and args.limit < 1) or args.vns_rounds < 0:
        parser.error('stride and limit must be positive and VNS rounds nonnegative')
    items = pipeline.validation_inputs()[::args.stride][:args.limit]
    results = run_experiment(items, args)
    report(items, results, 'initial_cmax_s', True, compare_vns6=args.vns_k5)
    if args.vns_k5 or args.vns_rounds:
        report(items, results, 'final_cmax_s', args.vns_k5 or args.vns_rounds == VNS_ROUNDS, compare_vns6=args.vns_k5)
    if args.vns_k5:
        report_convergence(results)


if __name__ == '__main__':
    main()

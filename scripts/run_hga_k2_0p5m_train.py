"""HGA-Revised-K5 teachers, AssignmentGAT training and 0.5 m validation."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
import csv
from dataclasses import asdict
import io
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
from statistics import mean
import sys
import tempfile
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
sys.dont_write_bytecode=True
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
os.environ["MRTA_SCIENCE_VERSION"]="tcp_event_v1"
for _name in ("NUMBA_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"

import run_hga_tcp_candidate_cap_2_validation_100 as base
import run_fixed_taskset_experiment as experiment
import mrta_baselines.hga as hga
import numpy as np
from numba import njit

CONFIG, SCOPE, SEED = base.CONFIG, base.SCOPE, base.SEED
TRAINING_SEED=20261126
TRAIN=ROOT/"data/weld_layout/scale1000_0p5m/train.jsonl"
ASSIGNMENT_VALIDATION=ROOT/"experiments/gnn_init_vns"
TEST_BASELINES=ROOT/"experiments/test_baselines"
HYBRID_RESULTS="hybrid_vns_4"
HYBRID_FIELDS=(
    "layout_id", "atomic_task_count", "seed", "initial_status", "initial_cmax_s", "final_status", "final_cmax_s",
    "iterations", "restoration_evaluations", "vns_evaluations", "restoration_s", "vns_s", "runtime_s",
    "cmax_200_s", "cmax_500_s", "cmax_1000_s", "operator_stats", "solution",
)
ASSIGNMENT_METHODS=("B", "C")
VALIDATION=TRAIN.with_name("validation.jsonl")
TEST=TRAIN.with_name("test.jsonl")
LIMIT=100000000
K5_TEACHERS = ROOT / "results/tcp_event_v1/hga_revised_k5_0p5m_teachers"
K5_MODEL = ROOT / "models/tcp_event_v1/gnn_init_vns_k5/assignment_gat2.pt"
K5_VALIDATION = ROOT / "experiments/gnn_init_vns_k5"
K5_SETTINGS = base.SETTINGS
TCP_OUTCOMES = ("feasible", "initial_tcp_conflict", "dispatch_deadlock", "numeric_failure")
K5_TEACHER_FIELDS = (
    "layout_id", "geometry_seed", "weld_count", "atomic_task_count", "teacher", "seed", "parameters",
    "evaluation_policy", "iterations", "termination_reason", "initial_feasible", "initial_cmax_s",
    "initial_feasible_population", "final_feasible", "final_cmax_s", "initialization_s", "search_s",
    "total_s", "initialization_tcp", "search_tcp", "solution", "sampled_candidates",
    "runtime_environment", "failure_reason", "error",
)
K5_VALIDATION_FIELDS = (
    "split", "layout_id", "geometry_seed", "atomic_task_count", "gat_layers", "seed", "evaluation_policy",
    "method", "initial_source", "initial_status", "initial_cmax_s", "final_status", "final_cmax_s",
    "improvement_percent", "iterations", "cmax_200_s", "cmax_500_s", "cmax_1000_s",
    "initialization_candidates", "initialization_evaluations", "repair_evaluations", "vns_evaluations",
    "initialization_s", "vns_s", "total_s", "solution", "runtime_environment", "initialization_tcp", "search_tcp", "error",
)


def load_inputs(path=TRAIN,expected_count=3000,*,wanted=None):
    rows=[json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if expected_count is None:
        expected_count = len(rows)
        if not expected_count:
            raise ValueError(f"{path.name}: no layouts")
    if len(rows)!=expected_count or len({row["layout_id"] for row in rows})!=expected_count:
        raise ValueError(f"{path.name}: expected {expected_count} distinct layouts")
    items=[]
    for raw in rows:
        if wanted is not None and raw['layout_id'] not in wanted:continue
        base.check_spacing(raw,.5)
        parents=tuple(base.ParentWeld(p["parent_id"],tuple(p["start"]),tuple(p["end"])) for p in raw["parents"])
        taskset=base.generate_taskset(parents,CONFIG)
        items.append(dict(name=raw["layout_id"],geometry_seed=raw["geometry_seed"],
            weld_count=raw.get("weld_path_count", len(parents)), atoms=len(taskset.tasks),taskset=taskset))
    return sorted(items,key=lambda item:item["name"])


def read_csv(path):
    import csv
    csv.field_size_limit(LIMIT)
    return list(csv.DictReader(io.StringIO(base.complete_lines(path))))


def dispatch_metadata():
    return dict(evaluation_policy=SCOPE.reference_scheduler_policy_id,scope_id=SCOPE.scope_id,
        scientific_configuration=CONFIG.configuration_id,scientific_parameters=CONFIG.scientific_mapping())


def _build_assignment_example(job):
    item, teacher, normalization = job
    import torch
    from mrta_search.gnn_vns_br import FixedWorkspace, initial_assignment_graph

    workspace = FixedWorkspace(item['taskset'], CONFIG, normalization=normalization)
    graph = initial_assignment_graph(workspace)
    assigned = json.loads(teacher['solution'])['assignments']
    labels = torch.tensor([assigned[atom] for atom in graph.task_ids], dtype=torch.long)
    eligible = torch.from_numpy(workspace.numeric.eligible[list(graph.atom_nodes)]).bool()
    if not len(labels) or ((labels < 0) | (labels >= 4)).any() or not eligible.gather(1, labels[:, None]).all():
        raise ValueError(f"{item['name']}: invalid teacher robot assignment")
    # NumPy serialization keeps worker results independent of shared Torch storages.
    example = tuple(tensor.numpy() for tensor in
                    (graph.nodes, graph.edges, graph.relations, graph.edge_attr, graph.feedback_valid, labels))
    if "preference_negatives" in teacher:
        negatives = torch.tensor([[assignment[atom] for atom in graph.task_ids]
                                  for assignment in teacher["preference_negatives"]],
                                 dtype=torch.long).reshape(-1, len(labels))
        if ((negatives < 0) | (negatives >= 4)).any() or not eligible.gather(1, negatives.T).all():
            raise ValueError(f"{item['name']}: invalid sampled robot assignment")
        example += (negatives.numpy(),)
    return example


def _assignment_batch(examples, normalization):
    import torch

    nodes, edges, relations, attributes, feedback, labels = zip(*(example[:6] for example in examples))
    shifted_edges = []
    offset = 0
    for features, edge in zip(nodes, edges):
        shifted_edges.append(edge + offset)
        offset += len(features)
    graph = SimpleNamespace(
        nodes=torch.cat(nodes), edges=torch.cat(shifted_edges, dim=1), relations=torch.cat(relations),
        edge_attr=torch.cat(attributes), feedback_valid=torch.cat(feedback), normalization=normalization,
    )
    counts = torch.tensor([len(layout) for layout in labels], dtype=torch.long)
    return graph, torch.cat(labels), counts


def _assignment_loss(model, graph, labels, counts, spatial_weight):
    import torch
    from torch.nn import functional as F
    from mrta_search.gnn_vns_br import EDGE_RELATIONS

    logits = model(graph)
    groups = torch.arange(len(counts)).repeat_interleave(counts)
    node_to_task = graph.nodes[:, 0].long().cumsum(0) - 1
    spatial = graph.relations == EDGE_RELATIONS.index('space_neighbor')
    source, target = node_to_task[graph.edges[:, spatial]]
    eligible = logits.ne(-torch.inf)
    same_owner = labels[source].eq(labels[target])
    common_robot = (eligible[source] & eligible[target]).any(dim=1)
    distance_m = graph.edge_attr[spatial].amin(dim=1) * graph.normalization.time_ref * CONFIG.empty_speed
    weights = (same_owner & common_robot) / (1 + distance_m)
    probabilities = logits.softmax(dim=1)
    differences = (probabilities[source] - probabilities[target]).square().sum(dim=1)
    spatial_groups = groups[source]
    zeros = logits.new_zeros(len(counts))
    cross_entropy = F.cross_entropy(logits, labels, reduction='none')
    classification = zeros.index_add(0, groups, cross_entropy) / counts
    consistency = (zeros.index_add(0, spatial_groups, weights * differences)
                   / zeros.index_add(0, spatial_groups, weights).clamp_min(torch.finfo(logits.dtype).tiny))
    return (classification + spatial_weight * consistency).mean(), logits


def _assignment_epoch(model, examples, settings, optimizer=None):
    import torch

    total_loss, correct, task_count = 0., 0, 0
    batch_size = settings['batch_size']
    model.train(optimizer is not None)
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            graph, labels, counts = _assignment_batch(batch, model.normalization)
            loss, logits = _assignment_loss(model, graph, labels, counts, settings['spatial_weight'])
            if settings.get("preference_weight"):
                loss += settings["preference_weight"] * _assignment_preference_loss(
                    logits, labels, counts, [example[6] for example in batch])
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                optimizer.step()
            else:
                correct += int(logits.argmax(dim=1).eq(labels).sum())
                task_count += len(labels)
            total_loss += float(loss.detach()) * len(counts)
    return total_loss / len(examples), correct / task_count if task_count else None


def _assignment_preference_loss(logits, labels, counts, alternatives):
    from torch.nn.functional import softplus

    sizes = counts.tolist()
    probabilities = logits.log_softmax(dim=1).split(sizes)
    assigned = labels.split(sizes)
    loss = logits.new_zeros(())
    for scores, best, negatives in zip(probabilities, assigned, alternatives):
        if len(negatives):
            best_score = scores.gather(1, best[:, None]).mean()
            alternative_scores = scores.gather(1, negatives.T).mean(dim=0)
            loss = loss + softplus(alternative_scores - best_score).mean()
    return loss / len(sizes)


def _save_assignment_checkpoint(path, checkpoint):
    import torch

    payload = io.BytesIO()
    torch.save(checkpoint, payload)
    if payload.tell() >= LIMIT:
        raise ValueError('assignment checkpoint would exceed 100MB')
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(payload.getbuffer())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_assignment_checkpoint(path, depth, settings=None):
    import torch

    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('gat_layers', 2) != depth or (settings is not None and checkpoint['settings'] != settings):
        raise ValueError(f'{path}: saved assignment model settings differ')
    return checkpoint


def _assignment_training_examples(items, settings, workers, train_threads, started, *, teachers):
    import torch
    from mrta_search.gnn_vns_br import FeatureConfig

    normalization = FeatureConfig(**settings['normalization'])
    missing = [i['name'] for i in items if i['name'] not in teachers]
    if missing:
        raise ValueError(f'{len(missing)} usable S3a teachers missing (first layouts: {missing[:5]})')
    workers = min(base.worker_count(base.resource_info(workers)), len(items))
    train_threads = base.resource_info(train_threads)['cpu_workers']
    read_s = time.perf_counter() - started
    graph_started = time.perf_counter()
    print('ASSIGNMENT_BUILD_GRAPHS', len(items), 'workers', workers, flush=True)
    jobs = ((item, teachers[item['name']], normalization) for item in items)
    if workers == 1:
        raw_examples = list(map(_build_assignment_example, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            raw_examples = list(pool.map(_build_assignment_example, jobs, chunksize=4))
    examples = [tuple(map(torch.from_numpy, row)) for row in raw_examples]
    del raw_examples
    held_count = len(settings['held_train_layouts'])
    held, training = examples[:held_count], examples[held_count:]
    timing = dict(read_s=read_s, graph_s=time.perf_counter() - graph_started, graph_workers=workers,
                  train_threads=train_threads)
    print('ASSIGNMENT_DATA', base.json_text(dict(layouts=len(examples), train=len(training), holdout=len(held),
          atoms=sum(len(row[5]) for row in examples), **timing)), flush=True)
    return training, held, timing


def _fit_assignment_model(data, settings, *, depth, path=None, checkpoint=None):
    import copy
    import torch
    from mrta_search.gnn_vns_br import AssignmentGAT, FeatureConfig
    from run_gnn_vns_br import _torch_threads

    training, held, timing = data
    seed = settings['seed']
    torch.manual_seed(seed)
    model = AssignmentGAT(normalization=FeatureConfig(**settings['normalization']), gat_layers=depth)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings['learning_rate'])
    history, best_epoch, best_loss, best_state = [], 0, math.inf, None
    if checkpoint is not None:
        model.load_state_dict(checkpoint['last_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        history, best_epoch, best_state = checkpoint['history'], checkpoint['selected_epoch'], checkpoint['state_dict']
        best_loss = history[best_epoch - 1]['held_loss']
        print('ASSIGNMENT_RESUME', depth, len(history), flush=True)
    with _torch_threads(timing['train_threads']):
        for epoch in range(len(history) + 1, settings['epochs'] + 1):
            order = list(training)
            random.Random(seed + epoch).shuffle(order)
            epoch_started = time.perf_counter()
            train_loss, _ = _assignment_epoch(model, order, settings, optimizer=optimizer)
            train_s = time.perf_counter() - epoch_started
            held_loss, held_accuracy = _assignment_epoch(model, held, settings)
            if not math.isfinite(held_loss) or not math.isfinite(train_loss):
                raise RuntimeError(f'nonfinite assignment loss in epoch {epoch}')
            if held_loss < best_loss:
                best_epoch, best_loss, best_state = epoch, held_loss, copy.deepcopy(model.state_dict())
            record = dict(epoch=epoch, train_loss=train_loss, held_loss=held_loss, held_accuracy=held_accuracy,
                          train_s=train_s, epoch_s=time.perf_counter() - epoch_started)
            history.append(record)
            checkpoint = dict(
                gat_layers=depth, settings=settings, history=history, selected_epoch=best_epoch, state_dict=best_state,
                last_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                timing=timing, **dispatch_metadata(),
            )
            if path is not None:
                _save_assignment_checkpoint(path, checkpoint)
            print('ASSIGNMENT_EPOCH', base.json_text(dict(gat_layers=depth, **record)), flush=True)
    return checkpoint


def validation_inputs():
    items=load_inputs(VALIDATION,expected_count=500)
    train_rows=[json.loads(line) for line in TRAIN.open(encoding="utf-8") if line.strip()]
    if {item["name"] for item in items}&{row["layout_id"] for row in train_rows}:
        raise ValueError("independent VALIDATION overlaps TRAIN layout IDs")
    if {item["geometry_seed"] for item in items}&{row["geometry_seed"] for row in train_rows}:
        raise ValueError("independent VALIDATION repeats a TRAIN geometry seed")
    return items


def _assignment_validation_order(items):
    ordered = sorted(items, key=lambda item: (item['atoms'], item['name']))
    strata = [experiment._midpoint_sample(ordered[i:i + 50], 5) for i in range(0, 500, 50)]
    pilot = [item for layer in zip(*strata) for item in layer]
    used = {item['name'] for item in pilot}
    return pilot + [item for item in ordered if item['name'] not in used]


def _load_assignment_model(depth, *, path=None):
    from mrta_search.gnn_vns_br import AssignmentGAT, FeatureConfig

    checkpoint = _read_assignment_checkpoint(K5_MODEL if path is None else path, depth)
    model = AssignmentGAT(normalization=FeatureConfig(**checkpoint['settings']['normalization']), gat_layers=depth)
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval()


def _assignment_worker_init(path=None):
    import torch
    from numba import set_num_threads

    global _ASSIGNMENT_MODEL
    set_num_threads(1)
    torch.set_num_threads(1)
    _ASSIGNMENT_MODEL = _load_assignment_model(2, path=path)


def _assignment_start(item, model):
    from mrta_search.gnn_vns_br import FixedWorkspace
    from mrta_search.traditional_vns import initialize_assignment

    workspace = FixedWorkspace(item['taskset'], CONFIG, normalization=model.normalization)
    initial = initialize_assignment(workspace, SEED, model)
    saved = dict(routes=[[workspace.numeric.ids[n] for n in route] for route in initial.state.routes],
                 directions=[bits.tolist() for bits in initial.state.bits])
    return workspace, initial, saved


def _assignment_vns_result(workspace, initial, operators, method, *, collect_tcp=False):
    from mrta_search.traditional_vns import run_vns, CONVERGENCE_ROUNDS, VNS_ROUNDS

    result = run_vns(workspace, initial.state, operators, SEED)
    start_cmax = initial.state.value if initial.state.feasible else None
    end_cmax = result.state.value if result.state.feasible else None
    improvement = 100 * (start_cmax - end_cmax) / start_cmax if start_cmax and end_cmax is not None else None
    metrics = dict(
        method=method, initial_source='gnn', initial_status=initial.state.status.value,
        initial_cmax_s=start_cmax, final_status=result.state.status.value, final_cmax_s=end_cmax,
        improvement_percent=improvement, iterations=VNS_ROUNDS,
        **{f'cmax_{n}_s': value for n, value in zip(CONVERGENCE_ROUNDS, result.convergence)},
        initialization_candidates=initial.candidates, initialization_evaluations=initial.evaluations,
        repair_evaluations=initial.repair_evaluations, vns_evaluations=result.evaluations,
        initialization_s=initial.seconds, vns_s=result.seconds, total_s=initial.seconds + result.seconds,
    )
    if collect_tcp:
        counts = Counter(
            state.native_code for state in workspace._evaluated.values()
            if state.status.value != "NUMERIC_FAILURE"
        )
        initialization = {name: counts[code] for code, name in enumerate(TCP_OUTCOMES[:3])}
        initialization["numeric_failure"] = initial.evaluations - sum(initialization.values())
        metrics.update(
            initialization_tcp=experiment.json_text(dict(initialization, native_evaluations=initial.evaluations)),
            search_tcp=experiment.json_text(dict(zip(TCP_OUTCOMES, result.tcp_outcomes),
                                                  native_evaluations=result.evaluations)),
        )
    schedule = workspace.schedule_result(result.state)
    solution = experiment.solution_record(workspace.solution(result.state), result.state.bits, CONFIG)
    solution['timeline'] = [
        [op.robot_id, op.kind.value, op.start_time, op.end_time, op.start, op.end, op.block_id]
        for op in schedule.operations
    ]
    return metrics, solution


def _run_assignment_jobs(pending, pilot, workers, initializer, job, save, *, threaded=False, initargs=()):
    if not pending:
        return
    environment = base.resource_info(workers)
    workers = min(environment['cpu_workers'] if threaded else base.worker_count(environment), len(pending))
    print('ASSIGNMENT_PENDING', getattr(job, '__name__', type(job).__name__),
          len(pending), 'layouts', workers, 'workers', flush=True)
    if workers == 1:
        if initializer is not None:
            initializer(*initargs)
        for item in pending:
            save(job(item))
        return
    batches = (pending,)
    if pilot:
        batches = ([item for item in pending if item['name'] in pilot],
                   [item for item in pending if item['name'] not in pilot])
    executor = ThreadPoolExecutor if threaded else ProcessPoolExecutor
    with executor(max_workers=workers, initializer=initializer, initargs=initargs) as pool:
        for batch in batches:
            remaining = iter(batch[workers:])
            active = {pool.submit(job, item) for item in batch[:workers]}
            while active:
                ready, active = wait(active, return_when=FIRST_COMPLETED)
                for future in ready:
                    save(future.result())
                    item = next(remaining, None)
                    if item is not None:
                        active.add(pool.submit(job, item))


def _complete_assignment_vns6(row):
    from mrta_search.traditional_vns import INITIAL_EVALUATIONS, VNS_EVALUATIONS, VNS_ROUNDS

    return (row['method'] == 'GNN-Init + VNS-6 + TCP' and row['initial_source'] == 'gnn'
            and int(row['iterations']) == VNS_ROUNDS
            and 0 <= int(row['initialization_evaluations']) <= INITIAL_EVALUATIONS
            and 0 <= int(row['vns_evaluations']) <= VNS_EVALUATIONS * VNS_ROUNDS
            and (row['final_cmax_s'] not in (None, '')) == (row['final_status'] == 'FEASIBLE'))


def _matches_assignment_vns6_result(row, item, depth, split):
    return (row['split'] == split and int(row['gat_layers']) == depth and int(row['seed']) == SEED
            and int(row['geometry_seed']) == item['geometry_seed']
            and int(row['atomic_task_count']) == item['atoms']
            and row['evaluation_policy'] == SCOPE.reference_scheduler_policy_id
            and bool(row['solution']) and _complete_assignment_vns6(row))


def _hybrid_sources(items):
    saved = {}
    for row in experiment.read_rows('gnn_vns', directory=ASSIGNMENT_VALIDATION):
        history = {key: json.loads(row[key]) for key in ASSIGNMENT_METHODS}
        saved[row['layout_id']] = dict(
            initial=json.loads(row['solutions'])['gnn'], seed=int(row['seed']), history=history,
        )
    if saved.keys() != {item['name'] for item in items}:
        raise ValueError('Hybrid validation requires the saved GNN start for every VALIDATION layout')
    return saved


def _hybrid_validation_job(item):
    from mrta_search.gnn_vns_br import FixedWorkspace
    from mrta_search.hybrid_vns import CONVERGENCE_ROUNDS, VNS_ROUNDS, run_hybrid_vns

    tick = time.perf_counter()
    workspace = FixedWorkspace(item['taskset'], CONFIG)
    initial = workspace.restore(item['initial'])
    restoration_s = time.perf_counter() - tick
    previous = item['history']['B']
    if initial.status.value != previous['initial_status'] or (
        initial.feasible and not math.isclose(initial.value, previous['initial_cmax_s'], rel_tol=1.e-10)
    ):
        raise ValueError(f"{item['name']}: restored start differs from the recorded S3a result")
    result = run_hybrid_vns(workspace, initial, item['seed'])
    final = result.state
    schedule = workspace.schedule_result(final)
    solution = experiment.solution_record(workspace.solution(final), final.bits, CONFIG)
    solution['timeline'] = [
        [op.robot_id, op.kind.value, op.start_time, op.end_time, op.start, op.end, op.block_id]
        for op in schedule.operations
    ]
    return dict(
        layout_id=item['name'], atomic_task_count=item['atoms'], seed=item['seed'], iterations=VNS_ROUNDS,
        initial_status=initial.status.value, initial_cmax_s=initial.value if initial.feasible else '',
        final_status=final.status.value, final_cmax_s=final.value if final.feasible else '',
        restoration_evaluations=workspace.evaluations, vns_evaluations=result.evaluations,
        restoration_s=restoration_s, vns_s=result.seconds, runtime_s=restoration_s + result.seconds,
        **{f'cmax_{n}_s': value if value is not None else '' for n, value in zip(CONVERGENCE_ROUNDS, result.convergence)},
        operator_stats=experiment.json_text(result.operator_stats), solution=experiment.json_text(solution),
    )


def _hybrid_validation_summary(complete, sources):
    from mrta_search.hybrid_vns import CONVERGENCE_ROUNDS, OPERATOR_NAMES, PHASE_NAMES

    if not complete:
        return
    names = sorted(complete)
    methods = ('GNN+VNS-4', 'GNN+VNS-6', 'Hybrid-VNS-4')
    records = {method: {} for method in methods}

    def blank_number(value):
        return float(value) if value not in ('', None) else None

    def display_mean(values):
        finite = [value for value in values if value is not None]
        return f'{mean(finite):.2f}' if finite else '—'

    for name in names:
        history, hybrid = sources[name]['history'], complete[name]
        for method, key in zip(methods[:2], ASSIGNMENT_METHODS):
            records[method][name] = history[key]
        records['Hybrid-VNS-4'][name] = dict(
            final_cmax_s=blank_number(hybrid['final_cmax_s']),
            vns_s=float(hybrid['vns_s']), total_s=float(hybrid['runtime_s']),
            **{f'cmax_{n}_s': blank_number(hybrid[f'cmax_{n}_s']) for n in CONVERGENCE_ROUNDS},
        )
    deadlocked = {name for name in names if complete[name]['initial_status'] == 'DEADLOCK'}
    cmax = {method: {name: row['final_cmax_s'] for name, row in rows.items()}
            for method, rows in records.items()}
    tolerance = 1.e-8
    wins, shared = Counter(), Counter()
    for name in names:
        best = min((cmax[method][name] for method in methods if cmax[method][name] is not None), default=math.inf)
        first = [method for method in methods if cmax[method][name] is not None
                 and abs(cmax[method][name] - best) <= tolerance]
        (wins if len(first) == 1 else shared).update(first)

    lines = [
        '# Hybrid-VNS-4 配对验证',
        '',
        f'已完成 {len(names)}/500 组。{len(methods)} 种方法的统计使用这批相同的排样。',
        'Hybrid 每例复用已保存的 GNN 路线和方向，恢复一次 S3a 初始状态，再运行 1,000 轮。'
        '每轮至多 24 次完整 TCP 评价。',
        '可行方案优于失败方案。双方可行时，比较 Cmax，差值不超过 1e-8 秒计为并列。',
        '',
        '| 方法 | 最终可行 | 最终平均 Cmax（秒） | 独占最优 | 并列最优 | 平均搜索（秒） | 平均总计（秒） |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for method in methods:
        count = sum(value is not None for value in cmax[method].values())
        rows = records[method].values()
        lines.append(f'| {method} | {count}/{len(names)} | {display_mean(cmax[method].values())} | '
                     f'{wins[method]} | {shared[method]} | {display_mean(r["vns_s"] for r in rows)} | '
                     f'{display_mean(r["total_s"] for r in rows)} |')
    lines.extend([
        '',
        '历史方法使用原实验保存的运行时间。Hybrid 总计包含工作区构建、初始状态恢复和搜索，'
        '计入首次编译等待。先行样本与续跑样本的耗时按各自运行环境记录并汇总。',
        '',
        '| 方法 1 | 方法 2 | 方法 1 胜 | 方法 2 胜 | 并列可行 | 均失败 | 共同可行 | Cmax 平均差（1 − 2，秒） |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ])
    for left, right in combinations(methods, 2):
        left_wins = right_wins = ties = both_failed = 0
        differences = []
        for name in names:
            a, b = cmax[left][name], cmax[right][name]
            if a is None and b is None:
                both_failed += 1
            elif a is None:
                right_wins += 1
            elif b is None:
                left_wins += 1
            else:
                differences.append(a - b)
                if abs(a - b) <= tolerance:
                    ties += 1
                elif a < b:
                    left_wins += 1
                else:
                    right_wins += 1
        lines.append(f'| {left} | {right} | {left_wins} | {right_wins} | {ties} | {both_failed} | '
                     f'{len(differences)} | {display_mean(differences)} |')
    lines.extend([
        '',
        f'各单元格依次为平均 Cmax（秒）、可行数、恢复的初始死锁数。初始死锁共 {len(deadlocked)} 组。',
        '',
        f"| 轮次 | {' | '.join(methods)} |",
        '|---|---:|---:|---:|',
    ])
    for n in CONVERGENCE_ROUNDS:
        columns = []
        for method in methods:
            field = f'cmax_{n}_s'
            rows = records[method]
            viable = {name for name, row in rows.items() if row[field] is not None}
            columns.append(f'{display_mean(rows[name][field] for name in names)} / '
                           f'{len(viable)} / {len(viable & deadlocked)}')
        lines.append(f"| {n} | {' | '.join(columns)} |")

    stats = [json.loads(complete[name]['operator_stats']) for name in names]
    lines.extend([
        '',
        '扰动改善按扰动前后的直接得分比较。局部下降按实际接受的单步计数。Cmax 改善量只累加可行阶段的'
        '可行到可行单步，包括最终未被全局接受的下降链。首次恢复归给直接产生第一个可行候选的算子。',
        '',
        '| 阶段 | 算子 | TCP 评价 | 改善接受 | 累计局部 Cmax 改善（秒） | 首次死锁恢复 |',
        '|---|---|---:|---:|---:|---:|',
    ])
    for phase, label in zip(PHASE_NAMES, ('扰动', '局部下降')):
        for operator in OPERATOR_NAMES:
            rows = [row[phase][operator] for row in stats]
            evaluations = sum(r['tcp_evaluations'] for r in rows)
            accepts = sum(r['accepted_improvements'] for r in rows)
            gain = sum(r['cmax_gain_s'] for r in rows)
            recoveries = sum(r['first_deadlock_recoveries'] for r in rows)
            lines.append(f'| {label} | {operator} | {evaluations} | {accepts} | {gain:.2f} | {recoveries} |')
    experiment.write_text(ASSIGNMENT_VALIDATION / f'{HYBRID_RESULTS}_summary.md', '\n'.join(lines) + '\n')


def hybrid_validation_stage(cases, workers):
    started = time.perf_counter()
    items = _assignment_validation_order(validation_inputs())
    sources = _hybrid_sources(items)
    # Select the smallest layout in each initial status for the functional runs.
    by_size = sorted(items, key=lambda item: (item['atoms'], item['name']))
    smoke = [next(i for i in by_size if sources[i['name']]['history']['B']['initial_status'] == status)
             for status in ('FEASIBLE', 'DEADLOCK')]
    pilot = {item['name'] for item in smoke}
    ordered = smoke + [item for item in items if item['name'] not in pilot]
    complete = {
        row['layout_id']: {key: value for key, value in row.items() if key != 'solution'}
        for row in experiment.read_rows(HYBRID_RESULTS, directory=ASSIGNMENT_VALIDATION)
    }
    pending = [item | sources[item['name']] for item in ordered[:cases] if item['name'] not in complete]

    def save(row):
        experiment.append_row(HYBRID_RESULTS, row, directory=ASSIGNMENT_VALIDATION,
                              fieldnames=HYBRID_FIELDS, allow_shards=True)
        complete[row['layout_id']] = {key: value for key, value in row.items() if key != 'solution'}
        print('HYBRID_SAVED', len(complete), row['layout_id'], row['initial_status'], row['final_status'],
              row['final_cmax_s'], row['vns_evaluations'], round(row['vns_s'], 2), flush=True)

    try:
        _run_assignment_jobs(pending, pilot, workers, None, _hybrid_validation_job, save, threaded=True)
    finally:
        _hybrid_validation_summary(complete, sources)
    print('HYBRID_COMPLETE', len(complete), 'wall_s', round(time.perf_counter() - started, 2), flush=True)



@njit
def _candidate_owners(route0, route1, route2, route3, starts, stops, atom_count):
    owners = np.empty(atom_count, np.uint8)
    for robot, route in enumerate((route0, route1, route2, route3)):
        for job in route:
            owners[starts[job]:stops[job]] = robot
    return owners


class _K5Samples:
    """Keep bounded samples of observed S3a returns and track known feasible ownership."""

    def __init__(self, seed, max_iterations):
        self.rng = random.Random(seed)
        self.max_iterations = max_iterations
        self.feasible_owners = set()
        self.buckets = {}
        self.atom_ids = None

    def __call__(self, phase, iterations, code, value, routes, directions, workspace):
        if code not in (0, 1, 2) or (code == 0 and not math.isfinite(value)):
            return
        if self.atom_ids is None:
            self.atom_ids = tuple(workspace.ids[node] for node in workspace.atomic_nodes)
        if code == 0:
            owners = self._owners(routes, workspace)
            self.feasible_owners.add(owners)
            if phase == "initialization":
                return
        stage = min(2, (iterations - 1) * 3 // self.max_iterations) if phase == "search" else -1
        bucket = self.buckets.setdefault((stage, code), [])
        limit = (3, 2, 3)[stage] if code == 0 else 1
        priority = self.rng.random()
        if len(bucket) == limit and priority >= bucket[-1][0]:
            return
        if code != 0:
            owners = self._owners(routes, workspace)
        record = dict(phase=phase, iterations=iterations, status=TCP_OUTCOMES[code],
                      cmax_s=value if code == 0 else None, label=int(code == 0),
                      routes=[[workspace.ids[node] for node in route] for route in routes],
                      directions=[bits.tolist() for bits in directions])
        bucket.append((priority, owners, record))
        bucket.sort(key=lambda candidate: candidate[0])
        del bucket[limit:]

    def _owners(self, routes, workspace):
        return _candidate_owners(*routes, workspace.fixed_starts, workspace.fixed_stops,
                                 len(self.atom_ids)).tobytes()

    def records(self, solution):
        best = (solution["routes"], solution["directions"]) if solution else None
        seen = set()
        records = []
        for key in sorted(self.buckets):
            for _, owners, record in self.buckets[key]:
                route = (record["routes"], record["directions"])
                identity = tuple(tuple(tuple(line) for line in field) for field in route)
                if route == best or identity in seen:
                    continue
                seen.add(identity)
                records.append(dict(record, assignments=dict(zip(self.atom_ids, owners)),
                                    ownership_seen_feasible=owners in self.feasible_owners))
        return records


def _k5_teacher_job(item):
    row = dict(layout_id=item["name"], geometry_seed=item["geometry_seed"], weld_count=item["weld_count"],
               atomic_task_count=item["atoms"], teacher=hga.REVISED_K5_METHOD_ID, seed=SEED,
               parameters=experiment.json_text(asdict(K5_SETTINGS)),
               evaluation_policy=SCOPE.reference_scheduler_policy_id)
    samples = _K5Samples(SEED + item["geometry_seed"], K5_SETTINGS.max_iterations)
    try:
        taskset = item["taskset"]
        solved = hga.run_adapted_hga(taskset.parents, CONFIG, K5_SETTINGS, seed=SEED, time_limit=math.inf,
                                     scope=SCOPE, checkpoints=(), certify=False, fixed_taskset=taskset,
                                     init_mode="revised", revised_schedule_batch_size=5, revised_observer=samples)
        diag = solved.tcp_diagnostics
        initial, search = diag["initialization"], diag["search"]
        if (solved.method_id != hga.REVISED_K5_METHOD_ID or solved.certifier_calls
                or solved.termination_reason != "ITERATION_LIMIT"
                or solved.iterations != K5_SETTINGS.max_iterations
                or initial["native_evaluations"] != solved.initial_reference_calls
                or search["native_evaluations"] != K5_SETTINGS.max_iterations // 5
                or solved.reference_calls != initial["native_evaluations"] + search["native_evaluations"]
                or any(counts["native_evaluations"] != sum(counts[name] for name in TCP_OUTCOMES)
                       for counts in (initial, search))):
            raise RuntimeError("K5 returned an incomplete budget or inconsistent S3a counts")
        solution = experiment.solution_record(solved.solution, solved.directions, CONFIG)
        final = solved.schedule
        if final is not None and (solution is None or len(solution["assignments"]) != item["atoms"]):
            raise ValueError("K5 solution does not cover the fixed atomic tasks")
        row.update(iterations=solved.iterations, termination_reason=solved.termination_reason,
                   initial_feasible=int(solved.initial_candidate is not None),
                   initial_cmax_s=solved.initial_candidate.schedule.cmax if solved.initial_candidate else None,
                   initial_feasible_population=diag["initial_feasible_population"],
                   final_feasible=int(final is not None), final_cmax_s=final.cmax if final is not None else None,
                   initialization_s=solved.initialization_time, search_s=solved.search_time,
                   total_s=solved.actual_runtime, initialization_tcp=experiment.json_text(initial),
                   search_tcp=experiment.json_text(search),
                   solution=experiment.json_text(solution) if solution is not None else '',
                   sampled_candidates=experiment.json_text(samples.records(solution)),
                   failure_reason='' if final is not None else (diag["terminal_failure"] or {}).get(
                       "reason", "numeric_failure" if initial["numeric_failure"] or search["numeric_failure"]
                       else solved.status.value))
    except Exception as error:
        row["error"] = repr(error)
    return row


def _k5_teacher_records(items):
    by_id = {item["name"]: item for item in items}
    complete = {}
    errors = set()
    for row in experiment.read_rows("teachers", directory=K5_TEACHERS):
        name = row["layout_id"]
        item = by_id.get(name)
        if item is None:
            continue
        if row.get("error"):
            errors.add(name)
        elif (row["teacher"] == hga.REVISED_K5_METHOD_ID and row["seed"] == str(SEED)
              and row["geometry_seed"] == str(item["geometry_seed"]) and row["weld_count"] == str(item["weld_count"])
              and row["atomic_task_count"] == str(item["atoms"])
              and row["evaluation_policy"] == SCOPE.reference_scheduler_policy_id
              and json.loads(row["parameters"]) == asdict(K5_SETTINGS)
              and row["iterations"] == str(K5_SETTINGS.max_iterations)
              and row["termination_reason"] == "ITERATION_LIMIT"
              and json.loads(row["search_tcp"])["native_evaluations"] == K5_SETTINGS.max_iterations // 5
              and (row["final_feasible"] == "0" or bool(row["solution"]))):
            complete[name] = row
    return complete, errors - complete.keys()


def _k5_teacher_summary(rows, expected, errors=()):
    def average(field):
        values = [float(row[field]) for row in rows.values() if row[field] not in ("", None)]
        return mean(values) if values else None

    summary = dict(expected=expected, complete=len(rows), unresolved_errors=len(errors),
                   initial_feasible=sum(int(row["initial_feasible"]) for row in rows.values()),
                   final_feasible=sum(int(row["final_feasible"]) for row in rows.values()),
                   **{f"mean_{field}": average(field) for field in ("initial_cmax_s", "final_cmax_s", "total_s")})
    labels = Counter()
    pair_layouts = 0
    for row in rows.values():
        candidates = json.loads(row["sampled_candidates"])
        labels.update(candidate["status"] for candidate in candidates)
        preferences = _k5_preferences(candidates) if int(row["final_feasible"]) else []
        if preferences:
            pair_layouts += 1
            labels["preference_pairs"] += len(preferences)
    summary["sampled_labels"] = {name: labels[name] for name in (*TCP_OUTCOMES[:3], "preference_pairs")}
    summary["preference_layouts"] = pair_layouts
    summary["final_feasible_labels"] = summary["final_feasible"]
    summary.update(_tcp_phase_totals(rows.values()))
    return summary


def _tcp_phase_totals(rows):
    phases = {}
    for phase in ("initialization", "search"):
        counts = [json.loads(row[f"{phase}_tcp"]) for row in rows]
        total = {field: sum(row[field] for row in counts) for field in ("native_evaluations", *TCP_OUTCOMES)}
        calls = total["native_evaluations"]
        phases[phase] = dict(total, layouts_with_deadlock=sum(row["dispatch_deadlock"] > 0 for row in counts),
                             deadlock_rate=total["dispatch_deadlock"] / calls if calls else None,
                             infeasible_rate=(total["dispatch_deadlock"] + total["initial_tcp_conflict"]) / calls
                             if calls else None)
    return phases


def _k5_preferences(candidates):
    # Initial conflicts are saved separately. Route-level deadlocks only provide relative evidence.
    preferences = {}
    for row in candidates:
        if row["phase"] == "search" and row["status"] == "dispatch_deadlock" and not row["ownership_seen_feasible"]:
            assigned = row["assignments"]
            preferences.setdefault(tuple(assigned.items()), assigned)
    return list(preferences.values())


def _k5_teachers_stage(items, workers):
    complete, errors = _k5_teacher_records(items)
    pending = [item for item in items if item["name"] not in complete]
    environment = base.resource_info(workers)
    actual_workers = min(base.worker_count(environment), len(pending))
    environment["workers"] = actual_workers
    env_text = experiment.json_text(environment)
    print("K5_TEACHERS_START", len(complete), len(pending), env_text, flush=True)
    started = time.perf_counter()
    timings = []

    def save(row):
        row["runtime_environment"] = env_text
        experiment.append_row("teachers", row, directory=K5_TEACHERS, fieldnames=K5_TEACHER_FIELDS, allow_shards=True)
        name = row["layout_id"]
        if row.get("error"):
            errors.add(name)
        else:
            errors.discard(name)
            complete[name] = row
            timings.append(row["total_s"])
        remaining = len(items) - len(complete)
        eta_s = mean(timings) * remaining / actual_workers if timings else None
        print("K5_TEACHER_SAVED", f"{len(complete)}/{len(items)}", name, "remaining", remaining,
              "wall_s", round(time.perf_counter() - started), "eta_s", round(eta_s) if eta_s is not None else None,
              "Cmax", row.get("final_cmax_s"), row.get("error", ""), flush=True)

    _run_assignment_jobs(pending, set(), workers, base.worker_init, _k5_teacher_job, save)
    print("K5_TEACHER_SUMMARY", experiment.json_text(_k5_teacher_summary(complete, len(items), errors)), flush=True)
    return len(complete) == len(items)


def _k5_training_stage(items, workers, train_threads):
    from run_gnn_vns_br import fit_training_normalization

    started = time.perf_counter()
    complete, errors = _k5_teacher_records(items)
    print("K5_TRAIN_LABELS", experiment.json_text(_k5_teacher_summary(complete, len(items), errors)), flush=True)
    if len(complete) != len(items):
        raise ValueError(f"{len(items) - len(complete)} TRAIN layouts must finish before training")
    ordered = [item for item in items if int(complete[item["name"]]["final_feasible"])]
    if len(ordered) < 2:
        raise ValueError("at least two feasible K5 teachers are required for the TRAIN holdout")
    random.Random(TRAINING_SEED).shuffle(ordered)
    held_count = max(1, len(ordered) // 10)
    held, training = ordered[:held_count], ordered[held_count:]
    normalization = fit_training_normalization(tasksets=((item["name"], item["taskset"]) for item in training))
    teachers = {}
    for item in ordered:
        name = item["name"]
        row = complete[name]
        teachers[name] = dict(solution=row["solution"],
                              preference_negatives=_k5_preferences(json.loads(row["sampled_candidates"])))
    batch_size = 8
    preference_layouts = sum(bool(teachers[item["name"]]["preference_negatives"]) for item in training)
    preference_weight = .02 if preference_layouts >= batch_size else 0.
    settings = dict(
        teacher=hga.REVISED_K5_METHOD_ID, epochs=24, seed=TRAINING_SEED, learning_rate=3.e-4, spatial_weight=.02,
        batch_size=batch_size, preference_weight=preference_weight, preference_training_layouts=preference_layouts,
        normalization=asdict(normalization), training_layouts=[item["name"] for item in training],
        held_train_layouts=[item["name"] for item in held],
    )
    del complete
    checkpoint = _read_assignment_checkpoint(K5_MODEL, 2, settings) if K5_MODEL.exists() else None
    if checkpoint is None or len(checkpoint["history"]) < settings["epochs"]:
        data = _assignment_training_examples(ordered, settings, workers, train_threads, started, teachers=teachers)
        checkpoint = _fit_assignment_model(data, settings, depth=2, path=K5_MODEL, checkpoint=checkpoint)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=("epoch", "train_loss", "held_loss", "held_accuracy",
                                                 "train_s", "epoch_s", "selected"), lineterminator="\n")
    writer.writeheader()
    for record in checkpoint["history"]:
        writer.writerow(dict(record, selected=int(record["epoch"] == checkpoint["selected_epoch"])))
    K5_VALIDATION.mkdir(parents=True, exist_ok=True)
    experiment.write_text(K5_VALIDATION / "training_history.csv", buffer.getvalue())
    print("K5_TRAIN_COMPLETE", len(training), len(held), "preference_weight", preference_weight,
          experiment.json_text(checkpoint["history"][checkpoint["selected_epoch"] - 1]), str(K5_MODEL), flush=True)


def _k5_validation_job(item):
    from mrta_search.traditional_vns import VNS6

    row = dict(split="validation", layout_id=item["name"], geometry_seed=item["geometry_seed"],
               atomic_task_count=item["atoms"], gat_layers=2, seed=SEED,
               evaluation_policy=SCOPE.reference_scheduler_policy_id)
    try:
        workspace, initial, _ = _assignment_start(item, _ASSIGNMENT_MODEL)
        metrics, solution = _assignment_vns_result(workspace, initial, VNS6, "GNN-Init + VNS-6 + TCP",
                                                   collect_tcp=True)
        row.update(metrics, solution=experiment.json_text(solution))
    except Exception as error:
        row["error"] = repr(error)
    return row


def _k5_validation_records(items):
    by_id = {item["name"]: item for item in items}
    complete = {}
    for row in experiment.read_rows("validation", directory=K5_VALIDATION):
        item = by_id.get(row["layout_id"])
        if (item is not None and not row["error"] and row["initialization_tcp"] and row["search_tcp"]
                and _matches_assignment_vns6_result(row, item, 2, "validation")):
            complete[item["name"]] = {field: value for field, value in row.items() if field != "solution"}
    return complete


def _k5_validation_summary(items, completed):
    from run_wag_vns_s3a_validation import validation_records

    def cmax_and_times(rows, initial_flag, final_flag, search_field):
        initial = [float(row["initial_cmax_s"]) for row in rows if initial_flag(row)]
        final = [float(row["final_cmax_s"]) for row in rows if final_flag(row)]
        timing = {}
        for row in rows:
            environment = json.loads(row.get("runtime_environment") or "{}")
            host = environment.get("cpu_model", "").strip() or "unrecorded"
            timing.setdefault(host, []).append(float(row["total_s"]))
        return dict(completed=len(rows), initial_feasible=len(initial), final_feasible=len(final),
                    mean_initial_cmax_s=mean(initial) if initial else None,
                    mean_final_cmax_s=mean(final) if final else None,
                    mean_initialization_s=mean(float(row["initialization_s"]) for row in rows) if rows else None,
                    mean_search_s=mean(float(row[search_field]) for row in rows) if rows else None,
                    mean_total_s=mean(float(row["total_s"]) for row in rows) if rows else None,
                    timing_by_cpu={host: dict(layouts=len(times), mean_total_s=mean(times))
                                   for host, times in sorted(timing.items())})

    wag = validation_records(items)
    available = completed.keys() & wag.keys()
    pairs = [(float(completed[name]["final_cmax_s"]), float(wag[name]["final_cmax_s"])) for name in available
             if completed[name]["final_status"] == "FEASIBLE" and int(wag[name]["final_feasible"])]
    ties = sum(math.isclose(a, b, rel_tol=0., abs_tol=1.e-8) for a, b in pairs)
    wins = sum(a < b - 1.e-8 for a, b in pairs)
    return dict(
        expected=len(items),
        gnn=cmax_and_times(list(completed.values()), lambda r: r["initial_status"] == "FEASIBLE",
                           lambda r: r["final_status"] == "FEASIBLE", "vns_s"),
        wag=cmax_and_times(list(wag.values()), lambda r: int(r["initial_feasible"]),
                           lambda r: int(r["final_feasible"]), "search_s"),
        versus_wag=dict(matched=len(available), both_feasible=len(pairs), wins=wins, ties=ties,
                        losses=len(pairs) - wins - ties,
                        mean_cmax_reduction_pct=mean(100 * (b - a) / b for a, b in pairs) if pairs else None),
        **_tcp_phase_totals(completed.values()),
    )


def _k5_validation_stage(workers):
    checkpoint = _read_assignment_checkpoint(K5_MODEL, 2)
    if checkpoint["settings"].get("teacher") != hga.REVISED_K5_METHOD_ID or len(checkpoint["history"]) != 24:
        raise ValueError("validation requires the completed K5-teacher GAT-2 model")
    items = validation_inputs()
    complete = _k5_validation_records(items)
    pending = [item for item in items if item["name"] not in complete]
    environment = base.resource_info(workers)
    environment["workers"] = min(base.worker_count(environment), len(pending))
    env_text = experiment.json_text(environment)

    def save(row):
        row["runtime_environment"] = env_text
        experiment.append_row("validation", row, directory=K5_VALIDATION,
                              fieldnames=K5_VALIDATION_FIELDS, allow_shards=True)
        if not row.get("error"):
            complete[row["layout_id"]] = {field: value for field, value in row.items() if field != "solution"}
        print("K5_VALIDATION_SAVED", f"{len(complete)}/{len(items)}", row["layout_id"],
              row.get("final_cmax_s"), row.get("error", ""), flush=True)

    _run_assignment_jobs(pending, set(), workers, _assignment_worker_init, _k5_validation_job, save,
                         initargs=(K5_MODEL,))
    print("K5_VALIDATION_SUMMARY", experiment.json_text(_k5_validation_summary(items, complete)), flush=True)
    return len(complete) == len(items)


def _k5_stage(args):
    if args.stage in ("k5-teachers", "k5-train", "k5-all", "k5-summary"):
        items = load_inputs()
    if args.stage in ("k5-teachers", "k5-all") and not _k5_teachers_stage(items, args.workers):
        return 1
    if args.stage in ("k5-train", "k5-all"):
        _k5_training_stage(items, args.workers, args.train_threads)
    if args.stage in ("k5-validate", "k5-all"):
        return 0 if _k5_validation_stage(args.workers) else 1
    if args.stage == "k5-summary":
        complete, errors = _k5_teacher_records(items)
        print("K5_TEACHER_SUMMARY", experiment.json_text(_k5_teacher_summary(complete, len(items), errors)))
        if K5_MODEL.exists():
            checkpoint = _read_assignment_checkpoint(K5_MODEL, 2)
            print("K5_MODEL_SUMMARY", experiment.json_text(dict(
                selected_epoch=checkpoint["selected_epoch"], history=checkpoint["history"],
                preference_weight=checkpoint["settings"]["preference_weight"],
                training_layouts=len(checkpoint["settings"]["training_layouts"]),
                held_train_layouts=len(checkpoint["settings"]["held_train_layouts"]))))
        validation = validation_inputs()
        print("K5_VALIDATION_SUMMARY", experiment.json_text(
            _k5_validation_summary(validation, _k5_validation_records(validation))))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=(
        "k5-teachers", "k5-train", "k5-validate", "k5-all", "k5-summary", "hybrid-validate",
    ))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--train-threads", type=int, default=4)
    parser.add_argument("--hybrid-cases", type=int, default=500)
    args = parser.parse_args()
    base.cpu_limit(args.workers)
    base.cpu_limit(args.train_threads)
    if args.stage == "hybrid-validate":
        if not 1 <= args.hybrid_cases <= 500:
            parser.error("Hybrid validation cases must be in 1..500")
        hybrid_validation_stage(args.hybrid_cases, args.workers)
        return 0
    return _k5_stage(args)


if __name__=="__main__":
    raise SystemExit(main())


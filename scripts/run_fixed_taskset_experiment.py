"""Fixed Euclidean atom experiment; original budgets, data and NATIVE evaluator."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
import csv
from dataclasses import asdict
import io
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

from mrta_reference.fixed_taskset import FixedTaskset, generate_taskset, expand_routes, job_span
from mrta_reference.model import ParentWeld, ScientificConfig, TCP_SCIENTIFIC_CONFIG_V1
from mrta_reference.scope import FORMAL_SCOPE_V2, TCP_SCOPE_V1
from mrta_reference.solution import canonicalize, block_map
from mrta_baselines.wag_vns import AdaptedWAGConfig, run_adapted_wag_vns, priority_schedule
from mrta_baselines.hga import AdaptedHGAConfig, run_adapted_hga

def scientific_profile(version):
    if version == 'native_priority':
        return ScientificConfig(), FORMAL_SCOPE_V2
    if version == 'tcp_event_v1':
        return TCP_SCIENTIFIC_CONFIG_V1, TCP_SCOPE_V1
    raise ValueError('MRTA_SCIENCE_VERSION must be native_priority or tcp_event_v1')


SCIENCE_VERSION = os.environ.get('MRTA_SCIENCE_VERSION','tcp_event_v1')
CONFIG, EXPERIMENT_SCOPE = scientific_profile(SCIENCE_VERSION)
SEEDS = (20261110,20261111,20261112)
HISTORICAL_RESULTS = ROOT/'results/fixed_euclidean_split'
RESULTS = ROOT/f'results/{SCIENCE_VERSION}/fixed_euclidean_split'
TEACHER_RESULTS = ROOT/f'results/{SCIENCE_VERSION}/scale3000_teachers'
PAIR_RESULTS = ROOT/'results/tcp_event_v1/scale1000_baselines'
PAIR_REPORT = ROOT/'docs/TCP_EVENT_V1_SCALE1000_BASELINES.md'
PAIR_SEED = 20261129
PAIR_REPEAT_SEEDS = (20261130,20261131)
TRAIN_DATA = ROOT/'data/weld_layout'
BASE_SEED = 20261110
REPORT = ROOT/'docs/UNIFIED_NATIVE_CMAX_REPORT.md'
LIMIT = 100_000_000
FIELDS = ('split','layout_id','seed','method','status','cmax_s','native_cmax_s','runtime_s',
          'iterations','termination_reason','coordination_calls','parameters','diagnostic','solution')
WAG_INPUT_ADAPTER = 'FIXED_ATOM_WAG_MERGED_ROUTE_NATIVE_FAST'
HGA_INPUT_ADAPTER = 'FIXED_HGA_ROUTE_CYCLE_VND_NATIVE_SELECT'


def json_text(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',',':'))


def write_text(path, text):
    if len(text.encode('utf-8')) >= LIMIT:
        raise ValueError(f'file would exceed the user 100MB limit: {path}')
    path.write_text(text, encoding='utf-8')


def result_paths(method, directory):
    """The primary CSV and ordinary size-limited continuation files."""
    path = Path(directory)/f'{method}.csv'
    return ([path] if path.exists() else []) + sorted(path.parent.glob(f'{method}_[0-9][0-9][0-9].csv'))


def read_rows(method, *, include_earlier_adapters=False, historical=False, directory=None):
    directory = directory if directory is not None else (HISTORICAL_RESULTS if historical else RESULTS)
    csv.field_size_limit(LIMIT)
    rows = []
    for path in result_paths(method, directory):
        saved = path.read_bytes()
        # JSON strings contain escaped newlines. Ignore a partially written
        # last physical row; append_row removes it before continuing.
        if saved and not saved.endswith(b'\n'):
            saved = saved[:saved.rfind(b'\n')+1]
        text = saved.decode('utf-8')
        rows.extend(csv.DictReader(io.StringIO(text)))
    if method in ('wag_vns','hga') and not include_earlier_adapters:
        adapter = WAG_INPUT_ADAPTER if method == 'wag_vns' else HGA_INPUT_ADAPTER
        selected = []
        for row in rows:
            try:
                if json.loads(row.get('diagnostic') or '{}').get('input_adapter') == adapter:
                    selected.append(row)
            except (ValueError, TypeError, AttributeError):
                continue
        rows = selected
    return rows


def append_row(method, row, *, directory=None, fieldnames=None, allow_shards=False):
    fieldnames=FIELDS if fieldnames is None else fieldnames
    directory = RESULTS if directory is None else Path(directory)
    paths = result_paths(method, directory)
    path = paths[-1] if paths else directory/f'{method}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open('r+b') as stream:
            stream.seek(0, os.SEEK_END)
            end = stream.tell()
            if end:
                stream.seek(end-1)
                if stream.read(1) != b'\n':
                    # Only the interrupted final line is discarded.
                    offset = end
                    while offset:
                        start = max(0, offset-65536)
                        stream.seek(start)
                        chunk = stream.read(offset-start)
                        newline = chunk.rfind(b'\n')
                        if newline >= 0:
                            stream.truncate(start+newline+1)
                            break
                        offset = start
                    else:
                        stream.truncate(0)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    if not path.exists() or not path.stat().st_size:
        writer.writeheader()
    writer.writerow(row)
    text = buffer.getvalue()
    if (path.stat().st_size if path.exists() else 0)+len(text.encode('utf-8')) >= LIMIT:
        if directory not in (TEACHER_RESULTS,PAIR_RESULTS) and not allow_shards:
            raise ValueError(f'result file would exceed 100MB: {path}')
        number = int(path.stem.rsplit('_',1)[1])+1 if path.stem != method else 2
        if number > 999:
            raise ValueError('too many result continuation files')
        path = directory/f'{method}_{number:03d}.csv'
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=fieldnames)
        writer.writeheader(); writer.writerow(row)
        text = buffer.getvalue()
        if len(text.encode('utf-8')) >= LIMIT:
            raise ValueError(f'a single result row would exceed 100MB: {path}')
    with path.open('a', encoding='utf-8', newline='') as stream:
        stream.write(text); stream.flush()


def _train_file(path):
    layouts = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            name = row['layout_id']
            if name in layouts:
                raise ValueError(f'duplicate TRAIN layout: {name} in {path}')
            if row.get('split', 'train') != 'train':
                raise ValueError(f'non-TRAIN layout in TRAIN input: {name}')
            parents = tuple(ParentWeld(p['parent_id'],tuple(p['start']),tuple(p['end'])) for p in row['parents'])
            layouts[name] = generate_taskset(parents, CONFIG)
    return layouts


def scale3000_tasksets():
    """Read the two existing TRAIN files, using the unchanged fixed splitter."""
    original = _train_file(TRAIN_DATA/'train.jsonl')
    expanded = _train_file(TRAIN_DATA/'scale1000/train.jsonl')
    if len(original) != 40 or len(expanded) != 3000:
        raise ValueError(f'expected 40 original and 3000 expanded TRAIN layouts, got {len(original)}/{len(expanded)}')
    for name, taskset in original.items():
        if name not in expanded or expanded[name] != taskset:
            raise ValueError(f'scale TRAIN differs from or omits original layout: {name}')
    return list(expanded.items()), set(original)


def hga_training_selection(tasksets, original_ids):
    """Keep the previous 1000 layouts and add 100 from each size stratum."""
    by_name = dict(tasksets)
    if len(tasksets) != len(by_name) or len(by_name) != 3000 or len(original_ids) != 40 or not original_ids <= by_name.keys():
        raise ValueError('HGA selection requires 3000 distinct TRAIN layouts including the 40 originals')
    ranked = sorted(tasksets, key=lambda item: (len(item[1].tasks), item[0]))
    chosen = set(original_ids)
    for layer in range(10):
        group = [name for name,_ in ranked[layer*len(ranked)//10:(layer+1)*len(ranked)//10]
                 if name not in original_ids]
        if len(group) < 196:
            raise ValueError(f'HGA stratum {layer+1} has fewer than 196 non-original layouts')
        # Preserve the previous 96 midpoint samples, including completed runs.
        previous = {group[(2*i+1)*len(group)//192] for i in range(96)}
        remaining = [name for name in group if name not in previous]
        chosen.update(previous)
        chosen.update(remaining[(2*i+1)*len(remaining)//200] for i in range(100))
    if len(chosen) != 2000:
        raise ValueError(f'expected 2000 distinct HGA layouts, got {len(chosen)}')
    return chosen


def complete_budget(row, method):
    if CONFIG.tcp_constraints:
        try:
            identity=json.loads(row.get('diagnostic') or '{}')
            if (identity.get('evaluation_policy') != EXPERIMENT_SCOPE.reference_scheduler_policy_id
                    or identity.get('scientific_parameters') != CONFIG.scientific_mapping()):
                return False
        except (ValueError,TypeError,AttributeError):
            return False
    try:
        return (row.get('split') == 'train'
                and row.get('method', method) == method
                and row.get('status') in ('FEASIBLE','DEADLOCK','INFEASIBLE','NUMERIC_FAILURE',
                                         'NO_FEASIBLE_AFTER_FULL_BUDGET','TIME_LIMIT_NO_FEASIBLE')
                and row.get('termination_reason') == 'ITERATION_LIMIT'
                and int(row.get('iterations') or -1) == (500 if method == 'wag_vns' else 200000))
    except (ValueError, TypeError):
        return False


def feasible_teacher(row, method):
    """Saved native objective and complete four-robot genes; no evaluation."""
    if not complete_budget(row, method) or row.get('status') != 'FEASIBLE':
        return False
    try:
        value = float(row.get('native_cmax_s') or 'nan')
        payload = json.loads(row.get('solution') or '{}')
        routes, directions = payload['routes'], payload['directions']
        flat = [job for route in routes for job in route]
        return (math.isfinite(value) and value > 0 and len(routes) == len(directions) == 4
                and bool(flat) and len(flat) == len(set(flat))
                and all(isinstance(job,str) and job for job in flat)
                and all(isinstance(route,list) and isinstance(bits,list) and len(route) == len(bits)
                        and all(type(bit) is int and bit in (0,1) for bit in bits)
                        for route,bits in zip(routes,directions)))
    except (ValueError, TypeError, KeyError, AttributeError):
        return False


def best_completed_rows(method, rows, targets):
    selected = {}
    for row in rows:
        name = row.get('layout_id')
        if name not in targets or not complete_budget(row, method):
            continue
        previous = selected.get(name)
        # A feasible saved native teacher wins across seeds and sources.
        def score_of(item):
            if feasible_teacher(item, method):
                return (0,float(item['native_cmax_s']))
            return (2 if item['status']=='FEASIBLE' else 1,0.)
        score = score_of(row)
        previous_score = score_of(previous) if previous is not None else (3,0.)
        if previous is None or score < previous_score:
            selected[name] = row
    return selected


def teacher_coverage(method, targets):
    """Coverage by layout, independently of seed; DEADLOCK is complete."""
    # Recent native runs are also history: do not repeat the completed probe.
    history = [*read_rows(method, historical=True), *read_rows(method)]
    fresh = read_rows(method, directory=TEACHER_RESULTS)
    historical = best_completed_rows(method, history, targets)
    completed = best_completed_rows(method, [*history,*fresh], targets)
    counts = {status:sum(row['status'] == status for row in completed.values())
              for status in ('FEASIBLE','DEADLOCK','INFEASIBLE','NUMERIC_FAILURE')}
    failed = {row.get('layout_id') for row in [*history,*fresh]
              if row.get('layout_id') in targets and not complete_budget(row,method)} - completed.keys()
    summary = dict(method=method,target_layouts=len(targets),historical_reused=len(historical),
                   new_completed=len(completed.keys()-historical.keys()),complete_budget=len(completed),
                   **counts,valid_feasible_teachers=sum(feasible_teacher(r,method) for r in completed.values()),
                   error_or_incomplete=len(failed),missing=sorted(targets-completed.keys()))
    keys = [(r['layout_id'],r.get('seed')) for r in fresh
            if r.get('layout_id') in targets and complete_budget(r,method)]
    from collections import Counter
    summary['duplicate_complete_keys'] = [list(k) for k,n in Counter(keys).items() if n>1]
    return completed, summary


def scale3000_teachers(methods=('wag_vns','hga'), *, workers=56, check_only=False):
    if workers < 1:
        raise ValueError('workers must be positive')
    tasksets, originals = scale3000_tasksets()
    by_name = dict(tasksets)
    seeds = {name:BASE_SEED+i for i,name in enumerate(sorted(by_name))}
    targets = dict(wag_vns=set(by_name), hga=hga_training_selection(tasksets,originals))
    summaries = []
    for method in methods:  # Sequential batches, each with single-thread workers.
        completed, before = teacher_coverage(method, targets[method])
        before['original_completed'] = len(originals & completed.keys())
        before['new_runs_this_invocation'] = 0
        pending = [(method,'train',name,by_name[name],seeds[name]) for name in sorted(targets[method]-completed.keys())]
        print('TEACHER_BATCH',json_text(dict(**before,pending=len(pending),workers=workers)),flush=True)
        if check_only:
            summaries.append(before)
            continue
        errors = []
        def save(row):
            append_row(method,row,directory=TEACHER_RESULTS)
            if not complete_budget(row,method):
                errors.append(row['layout_id'])
        if workers == 1:
            for item in pending:
                save(baseline_job(item,purpose='scale3000_teachers'))
        elif pending:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(baseline_job,item,purpose='scale3000_teachers'):item for item in pending}
                for future in as_completed(futures):
                    item = futures[future]
                    try:
                        row = future.result()
                    except Exception as error:
                        row = dict(method=method,split='train',layout_id=item[2],seed=item[4],status='ERROR',
                            termination_reason='ERROR',diagnostic=json_text(dict(error=repr(error),
                            input_adapter=WAG_INPUT_ADAPTER if method=='wag_vns' else HGA_INPUT_ADAPTER)))
                    save(row)
        completed, after = teacher_coverage(method, targets[method])
        after['original_completed'] = len(originals & completed.keys())
        after['new_runs_this_invocation'] = len(pending)
        print('TEACHER_BATCH_DONE',json_text(after),flush=True)
        summaries.append(after)
        if errors or after['missing']:
            raise RuntimeError(f'{method}: incomplete teacher coverage; rerun to retry {sorted(set(errors)|set(after["missing"]))}')
    return summaries


def prepare():
    path = (RESULTS if CONFIG.tcp_constraints else HISTORICAL_RESULTS)/'tasksets.json'
    if path.exists():
        print('FIXED_TASKSETS_EXIST', len(load_tasksets()), flush=True)
        return
    records, summaries = [], []
    # No alternative layout generation, no TRAIN-expanded or old task catalog.
    for split in ('train','validation','test'):
        data = ROOT/'data/weld_layout'/f'{split}.jsonl'
        for raw in map(json.loads, data.read_text(encoding='utf-8').splitlines()):
            parents = tuple(ParentWeld(p['parent_id'],tuple(p['start']),tuple(p['end'])) for p in raw['parents'])
            ts = generate_taskset(parents, CONFIG)  # A failure is fatal; no row is dropped.
            records.append(dict(split=split, layout_id=raw['layout_id'], **ts.record()))
            summaries.append(dict(split=split, layout_id=raw['layout_id'], **ts.statistics))
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_text(path, json_text(records))
    with (RESULTS/'taskset_summary.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=tuple(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    for split in ('train','validation','test'):
        rows = [s for s in summaries if s['split'] == split]
        totals = {k:sum(s[k] for s in rows) for k in rows[0] if k not in ('split','layout_id','shortest_task_m')}
        print('FIXED_TASKSET_SUMMARY',split,len(rows),json_text(totals),
              'shortest',min(s['shortest_task_m'] for s in rows),flush=True)
    update_report()


def load_tasksets():
    if CONFIG.tcp_constraints:
        # Rebuild the new task domain from unchanged parent geometry. Never
        # reuse the historical [5.5,6.5] atom snapshot for the [5,7] science.
        rows=[]
        for split in ('train','validation','test'):
            with (ROOT/'data/weld_layout'/f'{split}.jsonl').open(encoding='utf-8') as stream:
                for line in stream:
                    raw=json.loads(line)
                    parents=tuple(ParentWeld(p['parent_id'],tuple(p['start']),tuple(p['end'])) for p in raw['parents'])
                    rows.append((split,raw['layout_id'],generate_taskset(parents,CONFIG)))
        return rows
    return [(row['split'],row['layout_id'],FixedTaskset.from_record(row))
            for row in json.loads((HISTORICAL_RESULTS/'tasksets.json').read_text(encoding='utf-8'))]


def schedule_record(schedule):
    """Serialize an already returned timeline; never dispatch or certify."""
    if schedule is None:return None
    return dict(status=schedule.status.value,cmax=schedule.cmax if schedule.feasible else None,
        robot_completion=list(schedule.robot_completion),waiting_s=schedule.waiting_time,
        actual_routes=[[op.block_id for op in schedule.operations if op.robot_id==r and op.kind.value=='POST']
                       for r in range(4)],
        operations=[dict(robot=op.robot_id,kind=op.kind.value,block=op.block_id,
            start=op.start,end=op.end,start_time=op.start_time,end_time=op.end_time)
            for op in schedule.operations])


def solution_record(solution, directions, config=CONFIG):
    if solution is None or directions is None:
        return None
    blocks = block_map(solution,config)
    atoms = expand_routes(solution.routes)
    jobs = []
    for route in solution.routes:
        for identifier, bit in zip(route.block_ids,directions[route.robot_id]):
            b = blocks[identifier]
            jobs.append(dict(job_id=identifier,robot=route.robot_id,source_parent_id=b.parent_id,
                             u_start=b.u_start,u_end=b.u_end,start=b.start,end=b.end,length=b.length,direction=int(bit)))
    return dict(assignments={atom:r for r in range(4) for atom in atoms[r]},
                merged_jobs=jobs,routes=[list(route.block_ids) for route in solution.routes],
                directions=[list(map(int,bits)) for bits in directions])


def restore_solution(taskset, row):
    payload = json.loads(row['solution']) if isinstance(row['solution'],str) else row['solution']
    solution = canonicalize(taskset.parents,taskset.patterns,dict(enumerate(payload['routes'])),CONFIG,scope=EXPERIMENT_SCOPE)
    if {a:r for r,route in enumerate(expand_routes(solution.routes)) for a in route} != payload['assignments']:
        raise ValueError('saved assignment differs from merged route coverage')
    return solution,tuple(tuple(bits) for bits in payload['directions'])


def normalize_budget_status(row, method):
    """Read legacy labels correctly, without rewriting the original CSV."""
    row = dict(row)
    try:
        if (method=='hga' and int(row.get('iterations') or -1)==200000
                and row.get('termination_reason')=='ITERATION_LIMIT'
                and row.get('status') in ('TIME_LIMIT_NO_FEASIBLE','NO_FEASIBLE_AFTER_FULL_BUDGET')):
            row['status'] = 'NO_FEASIBLE_AFTER_FULL_BUDGET'
    except (ValueError,TypeError):
        pass
    return row


def peak_working_set_mb():
    """Observed process peak; no extra dependency or sampling process."""
    try:
        if sys.platform=='win32':
            import ctypes
            class Counters(ctypes.Structure):
                _fields_ = [('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(name,ctypes.c_size_t) for name in
                    ('peak','current','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
            counters = Counters();counters.cb = ctypes.sizeof(counters)
            ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle),ctypes.byref(counters),counters.cb):
                return None
            return counters.peak/2**20
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value/(2**20 if sys.platform=='darwin' else 1024.)
    except (OSError,AttributeError,ImportError):
        return None


def available_memory_mb():
    if sys.platform!='win32':
        return None
    try:
        import ctypes
        class Status(ctypes.Structure):
            _fields_ = [('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(name,ctypes.c_ulonglong) for name in
                ('total','available','total_page','available_page','total_virtual','available_virtual','extended')]
        status=Status();status.length=ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available/2**20
    except (OSError,AttributeError):
        pass
    return None


def baseline_job(item, *, purpose='fixed_taskset_experiment'):
    from numba import set_num_threads
    set_num_threads(1)
    method,split,name,ts,seed = item
    print('FIXED_BASELINE_START',method,split,name,len(ts.tasks),seed,flush=True)
    started = time.perf_counter()
    settings = AdaptedWAGConfig() if method == 'wag_vns' else AdaptedHGAConfig(vnd_objective='ROUTE_CYCLE')
    run = run_adapted_wag_vns if method == 'wag_vns' else run_adapted_hga
    kwargs = dict(seed=seed,time_limit=math.inf,scope=EXPERIMENT_SCOPE,checkpoints=(),
                  certify=False,candidate_evaluator=priority_schedule,fixed_taskset=ts)
    row = dict(split=split,layout_id=name,seed=seed,method=method,parameters=json_text(asdict(settings)))
    try:
        result = run(ts.parents,CONFIG,settings,**kwargs)
        row.update(native_cmax_s=result.schedule.cmax if result.schedule and result.schedule.feasible else None,
                   iterations=result.iterations,termination_reason=result.termination_reason,
                   coordination_calls=result.reference_calls)
        schedule = result.schedule
        expected = settings.imax if method == 'wag_vns' else settings.max_iterations
        if method=='wag_vns' and result.iterations==0 and result.termination_reason=='INITIALIZATION_FAILED':
            row['status'] = 'INITIALIZATION_FAILED'
        elif result.termination_reason=='TIME_LIMIT' and (schedule is None or not schedule.feasible):
            row['status'] = 'TIME_LIMIT_NO_FEASIBLE'
        elif result.iterations != expected:
            row['status'] = 'INCOMPLETE'
        elif method=='hga' and result.termination_reason=='ITERATION_LIMIT' and (schedule is None or not schedule.feasible):
            row['status'] = 'NO_FEASIBLE_AFTER_FULL_BUDGET'
        elif result.solution is None or schedule is None:
            row['status'] = result.status.value
        else:
            row.update(status=schedule.status.value,cmax_s=schedule.cmax if schedule.feasible else None,
                       solution=json_text(solution_record(result.solution,result.directions)))
        row['diagnostic'] = json_text(dict(search_accounting=result.accounting,
                search_diagnostics=result.diagnostics,search_runtime_s=result.actual_runtime,
                initialization_s=result.initialization_time,search_and_precompute_s=result.search_time,
                initial_reference_calls=result.initial_reference_calls,
                final_scheduler_extra_calls=0, final_schedule_reused=schedule is not None,
                robot_completion=() if schedule is None else schedule.robot_completion,
                waiting_s=None if schedule is None else schedule.waiting_time,
                evaluation_policy=EXPERIMENT_SCOPE.reference_scheduler_policy_id,
                scientific_configuration=CONFIG.configuration_id,scope_id=EXPERIMENT_SCOPE.scope_id,
                scientific_parameters=CONFIG.scientific_mapping(),
                formal_diagnostics=() if schedule is None else schedule.diagnostics,
                tcp_diagnostics=getattr(result,'tcp_diagnostics',None)))
    except Exception as error:
        import traceback
        row.update(status='ERROR',termination_reason='ERROR',diagnostic=json_text(dict(error=repr(error),traceback=traceback.format_exc())))
    if method in ('wag_vns','hga'):
        detail = json.loads(row['diagnostic'])
        detail['input_adapter'] = WAG_INPUT_ADAPTER if method == 'wag_vns' else HGA_INPUT_ADAPTER
        detail['purpose'] = purpose
        detail['single_thread'] = True
        detail['cold_jit_included'] = True
        if purpose=='scale1000_baselines':
            detail.update(worker_peak_rss_mb=peak_working_set_mb(),atomic_tasks=len(ts.tasks),parent_welds=len(ts.parents))
        if purpose == 'single_full_budget_timing':
            detail['runtime_context'] = os.environ.get('FIXED_EXPERIMENT_RUNTIME_CONTEXT','')
        row['diagnostic'] = json_text(detail)
    row['runtime_s'] = time.perf_counter()-started
    print('FIXED_BASELINE_RESULT',json_text({k:v for k,v in row.items() if k not in ('solution','diagnostic')}),flush=True)
    return row


def _midpoint_sample(values, count):
    return [values[(2*i+1)*len(values)//(2*count)] for i in range(count)]


def paired_train_selection(tasksets):
    ranked = sorted(tasksets,key=lambda item:(len(item[1].tasks),item[0]))
    if len(ranked)!=3000 or len({name for name,_ in ranked})!=3000:
        raise ValueError('paired experiment requires the existing 3000 distinct TRAIN layouts')
    chosen,strata = [],{}
    for layer in range(10):
        group = [name for name,_ in ranked[layer*300:(layer+1)*300]]
        positions = {name:i for i,name in enumerate(group)}
        selected = _midpoint_sample(group,100)
        if 'train_15' in positions and 'train_15' not in selected:
            replace_name = min(selected,key=lambda name:(abs(positions[name]-positions['train_15']),positions[name]))
            selected.remove(replace_name);selected.append('train_15')
        selected.sort(key=positions.get)
        chosen.extend(selected)
        strata.update({name:layer+1 for name in selected})
    if len(set(chosen))!=1000 or 'train_15' not in strata:
        raise ValueError('paired selection must contain train_15 and 1000 unique layouts')
    return chosen,strata


def paired_pilot_selection(names, strata):
    selected=[]
    for layer in range(1,11):
        group=[name for name in names if strata[name]==layer]
        sample=_midpoint_sample(group,2)
        if 'train_15' in group and 'train_15' not in sample:
            index=group.index('train_15')
            sample.remove(min(sample,key=lambda name:abs(group.index(name)-index)))
            sample.append('train_15')
        selected.extend(sample)
    return selected


def _pair_recipe_matches(row, method):
    try:
        detail=json.loads(row['diagnostic'])
        settings=AdaptedWAGConfig() if method=='wag_vns' else AdaptedHGAConfig(vnd_objective='ROUTE_CYCLE')
        return (row['split']=='train' and row['method']==method
            and detail['evaluation_policy']==TCP_SCOPE_V1.reference_scheduler_policy_id
            and detail['scientific_parameters']==TCP_SCIENTIFIC_CONFIG_V1.scientific_mapping()
            and json.loads(row['parameters'])==asdict(settings))
    except (ValueError,TypeError,KeyError):
        return False


def paired_run_complete(row, method):
    if not _pair_recipe_matches(row,method):
        return False
    if row.get('status')=='FEASIBLE':
        try:
            if not math.isfinite(float(row.get('native_cmax_s') or 'nan')) or float(row['native_cmax_s'])<=0:
                return False
        except (TypeError,ValueError):
            return False
    return complete_budget(row,method) or (method=='wag_vns' and row.get('status')=='INITIALIZATION_FAILED'
        and row.get('termination_reason')=='INITIALIZATION_FAILED' and str(row.get('iterations'))=='0')


def paired_completed_rows(method, names):
    completed={}
    for source in read_rows(method,directory=PAIR_RESULTS):
        row=normalize_budget_status(source,method)
        if row.get('layout_id') not in names or not paired_run_complete(row,method):
            continue
        key=row['layout_id'],int(row['seed'])
        if key in completed:
            raise ValueError(f'duplicate completed paired experiment key: {method}/{key}')
        completed[key]=row
    return completed


def _tag_pair_row(row, tasksets, strata, *, historical=False):
    row=dict(row);detail=json.loads(row.get('diagnostic') or '{}');name=row['layout_id']
    detail.update(atomic_tasks=len(tasksets[name].tasks),parent_welds=len(tasksets[name].parents),task_decile=strata[name],
                  experiment_round='first' if int(row['seed'])==PAIR_SEED else 'seed_repeat')
    if historical:
        detail.update(historical_reused=True,tcp_diagnostics=None,
            missing_tcp_detail_reason='The completed historical run predates phase/reason counters; it is not rerun.')
    row['diagnostic']=json_text(detail)
    return row


def seed_paired_history(methods, tasksets, strata):
    """Import completed same-profile timing rows, leaving originals untouched."""
    for method in methods:
        completed=paired_completed_rows(method,tasksets)
        for source in read_rows(method,directory=ROOT/'results/tcp_event_v1/fixed_euclidean_split'):
            row=normalize_budget_status(source,method)
            key=row.get('layout_id'),int(row.get('seed') or -1)
            if key[0] not in tasksets or key[1]!=PAIR_SEED or key in completed or not paired_run_complete(row,method):
                continue
            row=_tag_pair_row(row,tasksets,strata,historical=True)
            append_row(method,row,directory=PAIR_RESULTS);completed[key]=row
            print('PAIRED_HISTORY_REUSED',method,*key,row['status'],flush=True)


def _paired_error(item, error):
    method,split,name,_,seed=item
    return dict(method=method,split=split,layout_id=name,seed=seed,status='ERROR',termination_reason='ERROR',
                diagnostic=json_text(dict(error=repr(error),input_adapter=WAG_INPUT_ADAPTER if method=='wag_vns' else HGA_INPUT_ADAPTER)))


def run_paired_batch(method, keys, completed, tasksets, strata, workers):
    pending=[(method,'train',name,tasksets[name],seed) for name,seed in keys if (name,seed) not in completed]
    pending.sort(key=lambda item:(-len(item[3].tasks),item[2],item[4]))
    print('PAIRED_BATCH_START',json_text(dict(method=method,pending=len(pending),workers=min(workers,len(pending)))),flush=True)
    def save(item,row):
        if (row.get('method'),row.get('layout_id'),int(row.get('seed',-1)))!=(method,item[2],item[4]):
            raise RuntimeError('baseline worker returned a different method/layout/seed')
        row=_tag_pair_row(row,tasksets,strata)
        append_row(method,row,directory=PAIR_RESULTS)
        if paired_run_complete(row,method):completed[row['layout_id'],int(row['seed'])]=row
        print('PAIRED_PROGRESS',method,row['layout_id'],row['seed'],row['status'],len(completed),flush=True)
    if workers==1:
        for item in pending:save(item,baseline_job(item,purpose='scale1000_baselines'))
    elif pending:
        pool=ProcessPoolExecutor(max_workers=min(workers,len(pending)));active={};remaining=iter(pending)
        try:
            for _ in range(min(len(pending),2*workers)):
                item=next(remaining);active[pool.submit(baseline_job,item,purpose='scale1000_baselines')]=item
            while active:
                done,_=wait(active,timeout=10.,return_when=FIRST_COMPLETED)
                if not done:print('PAIRED_WAIT',method,'in_flight',len(active),'completed',len(completed),flush=True)
                for future in done:
                    item=active.pop(future)
                    try:row=future.result()
                    except Exception as error:row=_paired_error(item,error)
                    save(item,row)
                    item=next(remaining,None)
                    if item is not None:active[pool.submit(baseline_job,item,purpose='scale1000_baselines')]=item
        finally:
            for future in active:future.cancel()
            pool.shutdown(wait=True,cancel_futures=True)
    missing=[key for key in keys if key not in completed]
    if missing:raise RuntimeError(f'{method}: incomplete paired runs; saved rows kept, retry {len(missing)} missing/error cases')


def measured_workers(method, pilot, completed, requested, remaining):
    observations=[]
    for name in pilot:
        row=completed.get((name,PAIR_SEED))
        if row:
            detail=json.loads(row['diagnostic']);peak=detail.get('worker_peak_rss_mb')
            if peak is not None and math.isfinite(float(peak)) and float(peak)>0:
                observations.append((float(peak),float(row['runtime_s'])))
    chosen=min(requested,os.cpu_count() or requested)
    available=available_memory_mb()
    peak=max((p for p,_ in observations),default=None)
    if peak is not None and available is not None:
        chosen=min(chosen,max(1,int(.8*available/(1.25*peak))))
    timing=mean(t for _,t in observations) if observations else None
    print('PAIRED_PILOT_RESOURCES',json_text(dict(method=method,pilot_layouts=len(pilot),
        measured_layouts=len(observations),max_worker_peak_mb=peak,available_memory_mb=available,
        requested_workers=requested,selected_workers=chosen,
        estimated_remaining_s=timing*remaining/chosen if timing is not None else None,
        estimate_note='Pilot runtimes include cold JIT; elapsed-time estimate is approximate.')),
        flush=True)
    return chosen


def hga_repeat_selection(first, names, strata):
    groups={layer:[name for name in names if strata[name]==layer and name in first and first[name]['status']!='FEASIBLE']
            for layer in range(1,11)}
    target=min(30,sum(len(group) for group in groups.values()))
    quotas={layer:min(3,len(group)) for layer,group in groups.items()}
    while sum(quotas.values())<target:
        for layer,group in groups.items():
            if quotas[layer]<len(group) and sum(quotas.values())<target:quotas[layer]+=1
    return [name for layer,group in groups.items() for name in _midpoint_sample(group,quotas[layer])]


def _initial_feasibility(method, row, detail):
    stats=detail.get('tcp_diagnostics')
    if stats and stats.get('available'):
        return stats['initialization_feasible']
    if method=='wag_vns':
        if row['status']=='INITIALIZATION_FAILED':return False
        if row['status']=='FEASIBLE':return True
    if row['status']=='NO_FEASIBLE_AFTER_FULL_BUDGET':return False
    return None


def _size_trend(groups, *, field='no_feasible'):
    """Binomial score test for an ordered decile trend; normal approximation."""
    n=sum(g['completed'] for g in groups);fail=sum(g[field] for g in groups)
    if n!=1000 or fail in (0,n):return None
    p=fail/n;average=sum(g['decile']*g['completed'] for g in groups)/n
    numerator=sum((g['decile']-average)*(g[field]-p*g['completed']) for g in groups)
    variance=p*(1.-p)*sum(g['completed']*(g['decile']-average)**2 for g in groups)
    z=numerator/math.sqrt(variance)
    return dict(outcome=field,z=z,p_two_sided=math.erfc(abs(z)/math.sqrt(2.)),
                note='Exploratory ordered-decile score test; normal approximation; no multiple-test adjustment.')


def paired_experiment_summary(tasksets, names, strata, *, write_report=True):
    completed={method:paired_completed_rows(method,set(names)) for method in ('wag_vns','hga')}
    first={method:{name:rows[name,PAIR_SEED] for name in names if (name,PAIR_SEED) in rows}
           for method,rows in completed.items()}
    summaries={}
    for method,rows in first.items():
        times=[float(r['runtime_s']) for r in rows.values()]
        costs=[float(r['native_cmax_s']) for r in rows.values() if r['status']=='FEASIBLE' and r.get('native_cmax_s')]
        phases={phase:dict(native_evaluations=0,initial_tcp_conflict=0,dispatch_deadlock=0,feasible=0,numeric_failure=0)
                for phase in ('initialization','search')}
        init_failed=init_unknown=available=0;deadlocked_names=set()
        failed_initial_counts=dict(initial_tcp_conflict=0,dispatch_deadlock=0,numeric_failure=0)
        for row in rows.values():
            detail=json.loads(row['diagnostic']);stats=detail.get('tcp_diagnostics')
            feasible=_initial_feasibility(method,row,detail)
            init_failed+=feasible is False;init_unknown+=feasible is None
            if stats and stats.get('available'):
                available+=1
                for phase in phases:
                    for key in phases[phase]:phases[phase][key]+=int(stats[phase].get(key,0))
                if feasible is False:
                    for key in failed_initial_counts:failed_initial_counts[key]+=int(stats['initialization'].get(key,0))
                observed=sum(stats[p].get('initial_tcp_conflict',0)+stats[p].get('dispatch_deadlock',0) for p in phases)
            else:
                observed=detail.get('search_accounting',{}).get('remaining_deadlock',0)
            if row['status']!='FEASIBLE' and observed>0:deadlocked_names.add(row['layout_id'])
        groups=[]
        for decile in range(1,11):
            group=[name for name in names if strata[name]==decile]
            done=[rows[name] for name in group if name in rows]
            groups.append(dict(decile=decile,target=100,completed=len(done),
                min_tasks=min(len(tasksets[n].tasks) for n in group),max_tasks=max(len(tasksets[n].tasks) for n in group),
                no_feasible=sum(r['status']!='FEASIBLE' for r in done),
                deadlocked=sum(r['layout_id'] in deadlocked_names for r in done),
                deadlock_rate=sum(r['layout_id'] in deadlocked_names for r in done)/len(done) if done else None,
                failure_rate=sum(r['status']!='FEASIBLE' for r in done)/len(done) if done else None))
        failed_names=([name for name,row in rows.items() if row['status']=='INITIALIZATION_FAILED'] if method=='wag_vns'
                      else hga_repeat_selection(rows,names,strata))
        repeat_rows=[completed[method][name,seed] for name in failed_names for seed in PAIR_REPEAT_SEEDS
                     if (name,seed) in completed[method]]
        repeat_complete=[name for name in failed_names if all((name,seed) in completed[method] for seed in PAIR_REPEAT_SEEDS)]
        rescued=sum(any(completed[method][name,seed]['status']=='FEASIBLE' for seed in PAIR_REPEAT_SEEDS) for name in repeat_complete)
        summaries[method]=dict(target_layouts=1000,completed=len(rows),full_budget_completed=sum(complete_budget(r,method) for r in rows.values()),
            feasible=len(costs),feasible_rate=len(costs)/len(rows) if rows else None,no_feasible=len(rows)-len(costs),
            deadlocked_layouts=len(deadlocked_names),initialization_failed=init_failed,initialization_unknown=init_unknown,
            runtime_mean_s=mean(times) if times else None,runtime_median_s=median(times) if times else None,
            cmax_mean_s=mean(costs) if costs else None,cmax_median_s=median(costs) if costs else None,
            phase_detail_available_layouts=available,phase_detail_missing_layouts=len(rows)-available,
            phase_counts=phases,failed_initialization_counts=failed_initial_counts,size_groups=groups,size_trend=_size_trend(groups,field='deadlocked'),
            repeat_target_layouts=len(failed_names),repeat_completed_layouts=len(repeat_complete),
            repeat_completed_runs=len(repeat_rows),repeat_feasible_runs=sum(r['status']=='FEASIBLE' for r in repeat_rows),
            repeat_feasible_rate=sum(r['status']=='FEASIBLE' for r in repeat_rows)/len(repeat_rows) if repeat_rows else None,
            repeat_rescued_layouts=rescued,repeat_success_rate=rescued/len(repeat_complete) if repeat_complete else None,
            three_initializations_failed=(len(repeat_complete)-rescued if method=='wag_vns' else None))
    common=sorted(name for name in names if all(name in first[m] and first[m][name]['status']=='FEASIBLE' for m in first))
    changes=[100.*(float(first['hga'][n]['native_cmax_s'])/float(first['wag_vns'][n]['native_cmax_s'])-1.) for n in common]
    summary=dict(first_seed=PAIR_SEED,repeat_seeds=PAIR_REPEAT_SEEDS,methods=summaries,
        paired_cmax=dict(common_feasible=len(common),hga_relative_to_wag_median_pct=median(changes) if changes else None))
    print('PAIRED_EXPERIMENT_SUMMARY',json_text(summary),flush=True)
    if write_report:
        def show(value):
            if value is None:return '未记录/未完成'
            return f'{value:.6f}' if isinstance(value,float) else str(value)
        a,b=summaries['wag_vns'],summaries['hga']
        lines=['# TCP_EVENT_V1：1000个配对TRAIN排样实验',
            '',f'固定首轮 seed={PAIR_SEED}；额外种子为 {PAIR_REPEAT_SEEDS[0]}、{PAIR_REPEAT_SEEDS[1]}。',
            '10个任务规模十分位组各100个，含 train_15；WAG 500轮、HGA 200000个有效子代，无时间上限。',
            '评价：TCP_SCIENTIFIC_CONFIG_V1 / NATIVE_TCP_OPERATION_EVENT_V1；无独立认证。',
            '', '## 首轮总体结果','', '|指标|WAG+VNS|HGA|','|---|---:|---:|']
        for label,key in (('目标排样数','target_layouts'),('已完成首轮','completed'),('完成规定迭代数','full_budget_completed'),
            ('可行数','feasible'),('可行率（已完成首轮）','feasible_rate'),('无可行解排样数','no_feasible'),
            ('有TCP死锁证据的终局失败数','deadlocked_layouts'),('初始化未获可行解','initialization_failed'),
            ('初始化状态未记录','initialization_unknown'),('平均耗时/秒','runtime_mean_s'),('中位耗时/秒','runtime_median_s'),
            ('可行Cmax均值/秒','cmax_mean_s'),('可行Cmax中位数/秒','cmax_median_s'),
            ('有完整原因细分的排样数','phase_detail_available_layouts'),('缺少原因细分的历史排样数','phase_detail_missing_layouts')):
            lines.append(f'|{label}|{show(a[key])}|{show(b[key])}|')
        lines += ['',f'共同可行的首轮配对排样：{len(common)}；HGA相对WAG的Cmax变化中位数（%）：{show(summary["paired_cmax"]["hga_relative_to_wag_median_pct"])}。',
            'Cmax仅统计可行解，额外种子的成功不替代首轮。train_15的已完成原始记录直接复用，历史运行没有阶段细分和代表性失败个体时标为未记录，不重跑、不补造。',
            '', '## 原生评价中的死锁原因','', '|方法/阶段|原生评价次数|初始TCP冲突|派工过程死锁|可行评价|数值异常|','|---|---:|---:|---:|---:|---:|']
        for method,stats in summaries.items():
            for phase,counts in stats['phase_counts'].items():
                lines.append('|'+method+'/'+phase+'|'+'|'.join(str(counts[k]) if stats['phase_detail_available_layouts'] else '未记录' for k in ('native_evaluations','initial_tcp_conflict','dispatch_deadlock','feasible','numeric_failure'))+'|')
        lines += ['', '原因计数仅汇总有完整阶段统计的新运行，历史缺失不补零、不推断。上述为实际原生评价次数，包含缓存命中后原本仍执行的评价；不是不同失败基因的去重数量。初始TCP冲突对应code=1（所有操作为空），派工死锁对应code=2（已产生部分操作）。每个新运行仅保存第一个代表性失败的阶段、各机器人已完成块数、下一任务及操作结束时间，位于原CSV的tcp_diagnostics.first_failure。',
            '', '## 规模分组与换种子','', '|方法/十分位组|原子任务范围|已完成|无可行解|失败率|有TCP死锁证据的终局失败|其比例|','|---|---|---:|---:|---:|---:|---:|']
        for method,stats in summaries.items():
            for g in stats['size_groups']:
                lines.append(f'|{method}/{g["decile"]}|{g["min_tasks"]}–{g["max_tasks"]}|{g["completed"]}|{g["no_feasible"]}|{show(g["failure_rate"])}|{g["deadlocked"]}|{show(g["deadlock_rate"])}|')
            lines += ['',f'{method}规模趋势检验（有TCP死锁证据的终局失败比例）：{json_text(stats["size_trend"])}。全成功、全失败或首轮未齐时不计算显著性；该检验为探索性正态近似，未作多重校正。',
                f'{method}额外种子：目标{stats["repeat_target_layouts"]}个排样，完成{stats["repeat_completed_runs"]}次，得到可行解{stats["repeat_feasible_runs"]}次，逐次可行率{show(stats["repeat_feasible_rate"])}；双种子完成的{stats["repeat_completed_layouts"]}个排样中，{stats["repeat_rescued_layouts"]}个至少成功一次，排样成功率{show(stats["repeat_success_rate"])}。']
        lines += ['',f'WAG三次初始化均失败：{show(a["three_initializations_failed"])}个（仅对额外两种子均完成者统计）。',
            '', '## 研究判断','']
        if a['completed']<1000 or b['completed']<1000:
            lines.append('首轮尚未齐全，以上为真实进度，尚不能对普遍性、规模效应或正式对照组作最终判断。')
        else:
            def dominant(counts):
                initial,dispatch=counts['initial_tcp_conflict'],counts['dispatch_deadlock']
                if initial+dispatch==0:return '尚无可分类的TCP失败评价'
                larger='初始TCP约束冲突' if initial>dispatch else '派工过程死锁' if dispatch>initial else '两类数量相等'
                return f'初始TCP约束冲突{initial}次、派工过程死锁{dispatch}次，{larger}；按评价次数比较，不等同独立排样数量'
            if any(s['repeat_completed_runs']<2*s['repeat_target_layouts'] for s in summaries.values()):
                lines.append('首轮已齐全，规定的额外种子尚未全部结束，随机性判断仍需等待重复结果。')
            hga_causes={key:sum(b['phase_counts'][phase][key] for phase in ('initialization','search'))
                        for key in ('initial_tcp_conflict','dispatch_deadlock')}
            lines += [f'1. WAG初始化失败为{a["initialization_failed"]}/1000（{a["initialization_failed"]/10.:.1f}%）；该数量与500轮后失败分开，初始化失败实际迭代为0。',
                f'2. WAG未获初始可行解的排样中，初始化原因计数为{json_text(a["failed_initialization_counts"])}；缺少细分的历史排样为{a["phase_detail_missing_layouts"]}个。原WAG最多25个局部边界偏移分配，不是穷举全部合法分配。',
                f'   原因比较：{dominant(a["failed_initialization_counts"])}。',
                f'3. HGA在完整预算内首轮获得可行解{b["feasible"]}个；初始化未获可行解{b["initialization_failed"]}个，首轮最终无解{b["no_feasible"]}个。',
                f'4. HGA原生失败评价：{dominant(hga_causes)}。阶段细分见上表，不能仅凭初始TCP冲突就推断方向编码错误或物理无解。',
                f'5. 规模效应以分层失败率和趋势结果为准：WAG={json_text(a["size_trend"])}；HGA={json_text(b["size_trend"])}。',
                f'6. 有TCP死锁证据的终局失败分别为WAG {a["deadlocked_layouts"]}/1000、HGA {b["deadlocked_layouts"]}/1000，反映共同TCP规则下的可行性限制。没有替代调度器对照，不能把失败全部因果归于调度器或断言其为唯一主要瓶颈；换种子用于评估随机性，不证明物理无解。',
                '7. 在文献搜索过程和本次共同TCP条件均保持不变的前提下，可作为当前模型下的适配对照完整报告可行率和失败。Cmax比较只限共同可行排样，不能把无解赋予虚构Cmax或等同原论文场景复现。']
        lines += ['', '原始结果：results/tcp_event_v1/scale1000_baselines/wag_vns.csv、hga.csv及必要的续片。',
            '仅本次TCP配置结果参与统计，旧native_priority、旧教师和历史其他评价结果不混入。']
        PAIR_REPORT.parent.mkdir(parents=True,exist_ok=True)
        write_text(PAIR_REPORT,'\n'.join(lines)+'\n')
    return summary


def scale1000_baselines(methods=('wag_vns','hga'), *, workers=56, phase='all', check_only=False):
    if SCIENCE_VERSION!='tcp_event_v1' or CONFIG!=TCP_SCIENTIFIC_CONFIG_V1 or EXPERIMENT_SCOPE!=TCP_SCOPE_V1:
        raise ValueError('scale1000-baselines requires tcp_event_v1; native_priority history is excluded')
    if not 1<=workers<=56:
        raise ValueError('paired experiment workers must be in 1..56')
    tasksets,_=scale3000_tasksets();names,strata=paired_train_selection(tasksets)
    by_name={name:ts for name,ts in tasksets if name in strata};pilot=paired_pilot_selection(names,strata)
    if check_only:
        print('PAIRED_SELECTION',json_text(dict(layouts=len(names),per_decile={i:sum(strata[n]==i for n in names) for i in range(1,11)},
            pilot=pilot,pilot_count=len(pilot),includes_train_15='train_15' in names,first_seed=PAIR_SEED,
            workers=workers,threads_per_worker=1)),flush=True)
        return
    if phase=='summary':return paired_experiment_summary(by_name,names,strata)
    seed_paired_history(methods,by_name,strata)
    selected_workers={}
    try:
        if phase in ('all','pilot','first'):
            for method in methods:
                completed=paired_completed_rows(method,set(names))
                run_paired_batch(method,[(n,PAIR_SEED) for n in pilot],completed,by_name,strata,
                                 min(workers,os.cpu_count() or workers))
                count=sum((n,PAIR_SEED) not in completed for n in names)
                chosen=measured_workers(method,pilot,completed,workers,count);selected_workers[method]=chosen
                paired_experiment_summary(by_name,names,strata)
                if phase!='pilot':
                    run_paired_batch(method,[(n,PAIR_SEED) for n in names],completed,by_name,strata,chosen)
                    paired_experiment_summary(by_name,names,strata)
        if phase in ('all','repeat'):
            for method in methods:
                completed=paired_completed_rows(method,set(names))
                first={n:completed[n,PAIR_SEED] for n in names if (n,PAIR_SEED) in completed}
                if len(first)!=1000:raise ValueError(f'{method}: finish all 1000 first-seed runs before seed repeats')
                selected=([n for n in names if first[n]['status']=='INITIALIZATION_FAILED'] if method=='wag_vns'
                          else hga_repeat_selection(first,names,strata))
                chosen=selected_workers.get(method) or measured_workers(method,pilot,completed,workers,2*len(selected))
                run_paired_batch(method,[(n,seed) for n in selected for seed in PAIR_REPEAT_SEEDS],completed,by_name,strata,chosen)
    finally:
        summary=paired_experiment_summary(by_name,names,strata)
    return summary


def global_init_selection(names,strata,per_group):
    """Fixed midpoint sampling inside the existing paired TRAIN strata."""
    selected=[]
    for layer in range(1,11):
        group=[name for name in names if strata[name]==layer]
        sample=_midpoint_sample(group,per_group)
        if 'train_15' in group and 'train_15' not in sample:
            position=group.index('train_15')
            sample.remove(min(sample,key=lambda name:(abs(group.index(name)-position),group.index(name))))
            sample.append('train_15')
        selected.extend(sorted(sample,key=group.index))
    return selected


def global_init_validation_summary(method,rows,names):
    selected={}
    for row in rows:
        if row.get('layout_id') in names and int(row.get('seed',-1))==PAIR_SEED:
            key=row['layout_id']
            if key not in selected or not paired_run_complete(selected[key],method):selected[key]=row
    complete=[row for row in selected.values() if paired_run_complete(row,method)]
    feasible=[row for row in complete if row['status']=='FEASIBLE']
    failed=[row for row in complete if row['status']!='FEASIBLE']
    terminal=[]
    initial_failed=0
    for row in complete:
        detail=json.loads(row['diagnostic']);stats=detail.get('tcp_diagnostics') or {}
        initial_failed+=int(stats.get('initialization_feasible') is False)
        if row['status']!='FEASIBLE':
            witness=stats.get('terminal_failure')
            terminal.append(dict(layout_id=row['layout_id'],status=row['status'],
                                 iterations=int(row['iterations']),terminal_failure=witness))
    return dict(method=method,target=len(names),recorded=len(selected),completed=len(complete),
        full_iterations=sum(int(row['iterations'])==(500 if method=='wag_vns' else 200000) for row in complete),
        feasible=len(feasible),feasible_rate=len(feasible)/len(complete) if complete else None,
        initialization_failed=initial_failed,
        deadlock=sum((item['terminal_failure'] or {}).get('reason')=='dispatch_deadlock' for item in terminal),
        infeasible=sum((item['terminal_failure'] or {}).get('reason')=='initial_tcp_conflict' for item in terminal),
        no_feasible=len(failed),incomplete=len(names)-len(complete),
        mean_feasible_cmax=mean(float(row['cmax_s']) for row in feasible) if feasible else None,
        median_runtime_s=median(float(row['runtime_s']) for row in complete) if complete else None,
        terminal_failures=terminal)


def global_init_validation(methods=('wag_vns','hga'),*,workers=4,check_only=False):
    """Only 50 WAG / 10 HGA runs; same recipes and per-row persistence."""
    if not CONFIG.tcp_constraints:raise ValueError('global initialization validation requires tcp_event_v1')
    if workers<1:raise ValueError('workers must be positive')
    tasksets,_=scale3000_tasksets();names,strata=paired_train_selection(tasksets)
    by_name=dict(tasksets)
    directory=ROOT/'results/tcp_event_v1/global_init_validation'
    summaries=[]
    for method in methods:
        count=5 if method=='wag_vns' else 1
        chosen=global_init_selection(names,strata,count)
        filename='wag_vns_50' if method=='wag_vns' else 'hga_10'
        rows=[]
        for path in result_paths(filename,directory):
            with path.open(encoding='utf-8',newline='') as stream:rows.extend(csv.DictReader(stream))
        completed={row['layout_id']:row for row in rows if row.get('layout_id') in chosen
                   and int(row.get('seed',-1))==PAIR_SEED and paired_run_complete(row,method)}
        pending=[(method,'train',name,by_name[name],PAIR_SEED) for name in chosen if name not in completed]
        pending.sort(key=lambda item:(-len(item[3].tasks),item[2]))
        actual=min(workers,4 if method=='wag_vns' else 3,max(1,len(pending)))
        print('GLOBAL_INIT_INPUT',json_text(dict(method=method,selected=chosen,strata={name:strata[name] for name in chosen},
            target=len(chosen),already_completed=len(completed),pending=len(pending),workers=actual,
            threads_per_worker=1,seed=PAIR_SEED)),flush=True)
        def save(item,row):
            detail=json.loads(row.get('diagnostic') or '{}');detail.update(size_stratum=strata[item[2]],
                atomic_tasks=len(item[3].tasks),parent_welds=len(item[3].parents))
            row['diagnostic']=json_text(detail)
            append_row(filename,row,directory=directory);rows.append(row)
            print('GLOBAL_INIT_PROGRESS',method,item[2],row['status'],row.get('iterations'),flush=True)
        if not check_only and pending:
            if actual==1:
                for item in pending:
                    try:row=baseline_job(item,purpose='global_init_validation')
                    except Exception as error:row=_paired_error(item,error)
                    save(item,row)
            else:
                with ProcessPoolExecutor(max_workers=actual) as pool:
                    remaining=iter(pending);active={}
                    for _ in range(min(len(pending),2*actual)):
                        item=next(remaining);active[pool.submit(baseline_job,item,purpose='global_init_validation')]=item
                    while active:
                        done,_=wait(active,timeout=10.,return_when=FIRST_COMPLETED)
                        if not done:print('GLOBAL_INIT_WAIT',method,'in_flight',len(active),flush=True)
                        for future in done:
                            item=active.pop(future)
                            try:row=future.result()
                            except Exception as error:row=_paired_error(item,error)
                            save(item,row)
                            item=next(remaining,None)
                            if item is not None:active[pool.submit(baseline_job,item,purpose='global_init_validation')]=item
        summary=global_init_validation_summary(method,rows,set(chosen));summaries.append(summary)
        print('GLOBAL_INIT_SUMMARY',json_text(summary),flush=True)
    return summaries


IAFGI_FIELDS=('method','layout_id','seed','init_mode','status','initial_cmax_s',
              'failure_reason','initialization_runtime_s')


def iafgi_initialization_job(item):
    from numba import set_num_threads
    set_num_threads(1)
    method,name,ts,seed=item
    if method!="wag_vns":raise ValueError("IAFGI initialization is WAG-only")
    print('IAFGI_INIT_START',method,name,len(ts.tasks),flush=True)
    started=time.perf_counter()
    row=dict(method=method,layout_id=name,seed=seed,init_mode='iafgi',initial_cmax_s='')
    try:
        settings=AdaptedWAGConfig()
        run=run_adapted_wag_vns
        result=run(ts.parents,TCP_SCIENTIFIC_CONFIG_V1,settings,seed=seed,time_limit=math.inf,
            scope=TCP_SCOPE_V1,checkpoints=(),certify=False,candidate_evaluator=priority_schedule,
            fixed_taskset=ts,init_mode='iafgi',initialization_only=True)
        if result.iterations!=0 or result.termination_reason!='INITIALIZATION_ONLY' or result.certifier_calls:
            raise RuntimeError('initialization-only path entered search or certification')
        feasible=result.schedule is not None and result.schedule.feasible
        witness=result.tcp_diagnostics.get('terminal_failure') or {}
        row.update(status='FEASIBLE' if feasible else result.status.value,
            initial_cmax_s=result.schedule.cmax if feasible else '',
            failure_reason='' if feasible else witness.get('reason','construction_failed'),
            initialization_runtime_s=result.actual_runtime)
        print('IAFGI_INIT_RESULT',method,name,'native_calls',result.reference_calls,
              'search_iterations',result.iterations,'vnd',result.accounting.get('vnd_unique_calls'),
              json_text(row),flush=True)
    except Exception as error:
        row.update(status='ERROR',failure_reason=repr(error),initialization_runtime_s=time.perf_counter()-started)
        print('IAFGI_INIT_ERROR',method,name,repr(error),flush=True)
    return row


def iafgi_ablation_summary(rows,baseline,selection):
    """Read original initialization outcomes, never substitute final-search Cmax."""
    groups=[]
    for method in ('wag_vns',):
        n=len(selection[method])
        original=[]
        for name in selection[method]:
            saved=baseline[method][name]
            detail=json.loads(saved['diagnostic'])
            stats=detail['tcp_diagnostics'];phase=stats['initialization']
            feasible=stats['initialization_feasible']
            # Initial TCP conflicts have zero operations. Any partial dispatch
            # outranks them under the existing terminal witness ordering.
            reason=('' if feasible else 'dispatch_deadlock' if phase['dispatch_deadlock'] else
                    'initial_tcp_conflict' if phase['initial_tcp_conflict'] else 'unknown')
            original.append(dict(method=method,layout_id=name,status='FEASIBLE' if feasible else
                'INITIALIZATION_FAILED',failure_reason=reason,initial_cmax_s=''))
        new=[row for row in rows if row['method']==method and row['layout_id'] in selection[method]
             and row['init_mode']=='iafgi' and str(row['seed'])==str(PAIR_SEED) and row['status']!='ERROR']
        for mode,items in (('original',original),('iafgi',new)):
            costs=[float(row['initial_cmax_s']) for row in items if row['status']=='FEASIBLE' and row['initial_cmax_s']!='']
            groups.append(dict(method=method,init_mode=mode,target=n,completed=len(items),
                feasible=sum(row['status']=='FEASIBLE' for row in items),
                dispatch_deadlock=sum(row['failure_reason']=='dispatch_deadlock' for row in items),
                initial_tcp_conflict=sum(row['failure_reason']=='initial_tcp_conflict' for row in items),
                cmax_n=len(costs),mean_cmax=mean(costs) if costs else None,
                median_cmax=median(costs) if costs else None))
    lines=['# WAG-IAFGI 初始化消融：50例','',
        '按用户最终确认，仅保留IAFGI-WAG 50次，HGA-IAFGI专属结果已清理。原始初始化组读取已有global_init_validation结果，不重跑原算法或后续GA/VNS。','',
        '统一PAIR_SEED=20261129，TCP_SCIENTIFIC_CONFIG_V1、TCP_SCOPE_V1及既有原生调度器。WAG沿用十层各5例，HGA沿用此前每层1例的10例子集；二者均含train_15。','',
        '## 四组结果','',
        '|算法|初始化模式|样本数|可行数/率|派工死锁数/率|初始TCP冲突数|有记录Cmax数|平均初始Cmax(s)|中位初始Cmax(s)|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        avg='未记录' if g['mean_cmax'] is None else f"{g['mean_cmax']:.6f}"
        med='未记录' if g['median_cmax'] is None else f"{g['median_cmax']:.6f}"
        lines.append(f"|{g['method']}|{g['init_mode']}|{g['target']}|{g['feasible']}/{g['target']} ({g['feasible']/g['target']:.1%})|"
            f"{g['dispatch_deadlock']}/{g['target']} ({g['dispatch_deadlock']/g['target']:.1%})|{g['initial_tcp_conflict']}|{g['cmax_n']}|{avg}|{med}|")
    lines += ['',
        '原始组依据旧CSV的tcp_diagnostics.initialization_feasible与initialization分阶段计数。不能使用全程terminal_failure代替初始终局：它可能来自后续搜索。现有科学配置SETUP>0，初始冲突没有操作；初始化中存在dispatch_deadlock时，其部分操作会在原终局排序中优先于零操作初始冲突，因此按初始化阶段计数可还原失败类型。',
        '原始WAG有12例可行初解，但旧CSV未保存其初始Cmax，故有效记录数为0，不是可行数为0。未将旧最终Cmax冒充初始Cmax；本轮不能计算原始/IAFGI配对初始Cmax差值，也不能断言初始Cmax改善或恶化。','',
        '## 实现范围','',
        '- original仍为默认；initialization_only默认False。原始构造、GA、VNS、M1-M6及路线目标均保留。仅显式iafgi启用下述逻辑。',
        '- WAG：保留原分轨、联合负载边界和最多25个合法偏移；只用资格/固定归属作为硬筛选，柔性归属及边界候选以负载加单位时间TCP运动软风险排序。保留Nearest Addition、Farthest Insertion、2-opt、Factorial及原路线组合。',
        '- WAG：仅在整个初始化集合没有可行解且终局为dispatch_deadlock时，根据terminal_failure.next_tasks与对应完整候选，最多尝试4个定向Move/Swap分配。固定X子任务、保留任务及资格均受保护；修复后仍走原路线构造和原生评价。',
        '- 只在显式初始化路径用CommonBaselineEvaluator复用同一完整候选的原生数组，缓存包含切分、实际TCP几何、处理时长、参数和方向。失败轨迹只从已有返回中取证；没有独立认证或结束后第二次调度。',
        '- 初始化单独运行在进入GA/VNS之前返回，iterations=0。原生计数输出到控制台；CSV只保留本次要求的8个字段。初始化耗时包含工作区构造、VND/路线改进及进程内首次Numba编译。','',
        '## 配对可行性变化与判断','']
    for method in ('wag_vns',):
        old,new=[g for g in groups if g['method']==method]
        original_flags={name:json.loads(baseline[method][name]['diagnostic'])['tcp_diagnostics']['initialization_feasible']
                        for name in selection[method]}
        matched=[row for row in rows if row['method']==method and row['init_mode']=='iafgi'
                 and row['layout_id'] in original_flags and row['status']!='ERROR']
        gained=[row['layout_id'] for row in matched if row['status']=='FEASIBLE' and not original_flags[row['layout_id']]]
        lost=[row['layout_id'] for row in matched if row['status']!='FEASIBLE' and original_flags[row['layout_id']]]
        change=(new['feasible']-old['feasible'])/old['target']*100
        dead_change=(new['dispatch_deadlock']-old['dispatch_deadlock'])/old['target']*100
        verdict=('可行率提高，值得作为单列增强初始化组继续研究，原始文献对照及默认行为保留。'
                 if change>0 else '没有可行率净改善，目前不建议纳入正式主对照。')
        lines += [f"- {method}：可行率变化{change:+.1f}个百分点；派工死锁率变化{dead_change:+.1f}个百分点。{verdict}",
                  f"  新增可行：{', '.join(gained) or '无'}。转为失败：{', '.join(lost) or '无'}。"]
    lines += ['',
        '初始Cmax质量结论受原始记录缺失限制。可行集合改变时，各组可行子集均值也不能充当配对改善值；仅据真实初始可行率和派工死锁率评价本轮可行性收益。没有修改物理模型、切分、科学参数或共享调度器，也没有扩展到其他实验。','']
    write_text(ROOT/'results/tcp_event_v1/iafgi_init_ablation_summary.md','\n'.join(lines))
    print('IAFGI_INIT_SUMMARY',json_text(groups),flush=True)
    return groups


def iafgi_init_ablation(*,workers=3,check_only=False):
    if not CONFIG.tcp_constraints:
        raise ValueError('IAFGI ablation requires tcp_event_v1')
    tasksets,_=scale3000_tasksets();names,strata=paired_train_selection(tasksets)
    by_name=dict(tasksets)
    selection={method:global_init_selection(names,strata,5 if method=='wag_vns' else 1)
               for method in ('wag_vns',)}
    baseline={}
    for method,filename in (('wag_vns','wag_vns_50'),):
        with (ROOT/f'results/tcp_event_v1/global_init_validation/{filename}.csv').open(encoding='utf-8',newline='') as stream:
            baseline[method]={row['layout_id']:row for row in csv.DictReader(stream)}
        if set(baseline[method])!=set(selection[method]):
            raise ValueError(f'{method}: existing subset differs from deterministic selection')
    path=ROOT/'results/tcp_event_v1/iafgi_init_ablation.csv'
    rows=[]
    if path.exists():
        with path.open(encoding='utf-8',newline='') as stream:
            rows=list(csv.DictReader(stream))
    done={(row['method'],row['layout_id']) for row in rows if row.get('init_mode')=='iafgi'
          and row.get('status') in ('FEASIBLE','INITIALIZATION_FAILED') and str(row.get('seed'))==str(PAIR_SEED)}
    for method in ('wag_vns',):
        pending=[(method,name,by_name[name],PAIR_SEED) for name in selection[method] if (method,name) not in done]
        print('IAFGI_INIT_INPUT',json_text(dict(method=method,target=len(selection[method]),pending=len(pending),
            workers=min(workers,3),seed=PAIR_SEED,only_new_mode='iafgi',initialization_only=True)),flush=True)
        if check_only:
            continue
        def save(row):
            append_row('iafgi_init_ablation',row,directory=path.parent,fieldnames=IAFGI_FIELDS);rows.append(row)
        if workers==1:
            for item in pending:
                save(iafgi_initialization_job(item))
        elif pending:
            with ProcessPoolExecutor(max_workers=min(workers,3)) as pool:
                futures={pool.submit(iafgi_initialization_job,item):item for item in pending}
                for future in as_completed(futures):
                    item=futures[future]
                    try:
                        row=future.result()
                    except Exception as error:
                        row=dict(method=method,layout_id=item[1],seed=PAIR_SEED,init_mode='iafgi',status='ERROR',
                            initial_cmax_s='',failure_reason=repr(error),initialization_runtime_s=0.)
                    save(row)
    if check_only:
        return
    latest={}
    for row in rows:
        if row['init_mode']=='iafgi' and str(row['seed'])==str(PAIR_SEED):
            latest[row['method'],row['layout_id']]=row
    groups=iafgi_ablation_summary(list(latest.values()),baseline,selection)
    if any(g['completed']!=g['target'] for g in groups):
        raise RuntimeError('IAFGI ERROR/incomplete cases remain; complete rows are preserved')
    return groups


def benchmark(methods, layout_id, seed):
    """Exactly one full run per method, serial, each in a fresh process."""
    if len(methods)>1:
        import subprocess
        for method in methods:
            subprocess.run([sys.executable,'-B','-u','-X','utf8',str(Path(__file__).resolve()),
                'benchmark','--method',method,'--layout',layout_id,'--seed',str(seed)],cwd=ROOT,check=True)
        return
    method = methods[0]
    tasksets = [(split,name,ts) for split,name,ts in load_tasksets() if name==layout_id]
    if len(tasksets)!=1 or tasksets[0][0]!='train':
        raise ValueError('the one-case timing run uses an existing TRAIN layout')
    previous = [r for r in read_rows(method) if r['layout_id']==layout_id and int(r['seed'])==seed
                and json.loads(r['diagnostic']).get('purpose')=='single_full_budget_timing'
                and r['termination_reason']=='ITERATION_LIMIT']
    if previous:
        print('FIXED_BENCHMARK_ALREADY_SAVED',method,json_text({k:previous[-1][k] for k in FIELDS if k not in ('solution','diagnostic')}),flush=True)
        return
    split,name,ts = tasksets[0]
    print('FIXED_BENCHMARK_INPUT',json_text(dict(layout_id=name,seed=seed,parents=len(ts.parents),
        atoms=len(ts.tasks),method=method,workers=1,threads=1,stop='500 VNS' if method=='wag_vns' else '200000 valid offspring')),
        flush=True)
    row = baseline_job((method,split,name,ts,seed),purpose='single_full_budget_timing')
    append_row(method,row); update_report()
    if row['termination_reason']!='ITERATION_LIMIT':
        raise RuntimeError(row['diagnostic'])


def baselines(methods=('wag_vns','hga'), splits=('train','validation','test'), workers=4):
    tasksets = load_tasksets()
    for method in methods:
        existing = read_rows(method)
        keys = [(r['split'],r['layout_id'],int(r['seed'])) for r in existing]
        if len(keys) != len(set(keys)):
            raise ValueError(f'duplicate result keys in {method}')
        required = 500 if method == 'wag_vns' else 200000
        done = {key for key,row in zip(keys,existing) if row['termination_reason'] == 'ITERATION_LIMIT'
                and int(row['iterations']) == required}
        failed = set(keys)-done
        if failed:
            raise RuntimeError(f'{method}: saved failed/incomplete runs require diagnosis before retry: {sorted(failed)}')
        pending = [(method,split,name,ts,seed) for split,name,ts in tasksets if split in splits
                   for seed in SEEDS if (split,name,seed) not in done]
        print('FIXED_BASELINE_PENDING',method,len(pending),'workers',workers,flush=True)
        if workers == 1:
            for item in pending:
                row = baseline_job(item); append_row(method,row); update_report()
                if row['termination_reason'] != 'ITERATION_LIMIT':
                    raise RuntimeError(f'baseline stopped before its required budget: {row["diagnostic"]}')
        elif pending:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(baseline_job,item):item for item in pending}
                for future in as_completed(futures):
                    row = future.result(); append_row(method,row); update_report()
                    if row['termination_reason'] != 'ITERATION_LIMIT':
                        for other in futures:
                            other.cancel()
                        raise RuntimeError(f'baseline stopped before its required budget: {row["diagnostic"]}')


def update_report():
    """Print current native-policy summaries; never rewrite an existing report."""
    summaries=[]
    for method in ('wag_vns','hga'):
        for split in ('train','validation','test'):
            rows=[r for r in read_rows(method) if r['split']==split]
            if not rows:continue
            costs=[float(r['cmax_s']) for r in rows if r['status']=='FEASIBLE' and r['cmax_s']]
            summaries.append(dict(method=method,split=split,runs=len(rows),feasible=len(costs),
                cmax_mean_s=mean(costs) if costs else None,
                cmax_median_s=median(costs) if costs else None,
                runtime_median_s=median(float(r['runtime_s']) for r in rows)))
    summary=dict(evaluation_policy=EXPERIMENT_SCOPE.reference_scheduler_policy_id,summaries=summaries)
    print('FIXED_NATIVE_SUMMARY',json_text(summary),flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('stage',choices=('prepare','baselines','benchmark','summary','scale3000-teachers','scale1000-baselines','global-init-validation','iafgi-init-ablation'))
    parser.add_argument('--workers',type=int,default=56)
    parser.add_argument('--method',choices=('wag_vns','hga','both'),default='both')
    parser.add_argument('--split',choices=('train','validation','test','all'))
    parser.add_argument('--layout',default='train_03')
    parser.add_argument('--seed',type=int,default=20261111)
    parser.add_argument('--check-only',action='store_true',help='TRAIN coverage/selection only; no baseline runs or writes')
    parser.add_argument('--phase',choices=('all','pilot','first','repeat','summary'),default='all',help='paired 1000-layout experiment phase')
    args = parser.parse_args()
    if args.stage=='iafgi-init-ablation':
        if args.workers<1:
            parser.error('workers must be positive')
        iafgi_init_ablation(workers=args.workers,check_only=args.check_only)
        return
    if args.stage=='global-init-validation':
        global_init_validation(('wag_vns','hga') if args.method=='both' else (args.method,),
                               workers=args.workers,check_only=args.check_only)
        return
    if args.stage=='scale1000-baselines':
        if args.split not in (None,'train'):parser.error('scale1000-baselines reads TRAIN only')
        scale1000_baselines(('wag_vns','hga') if args.method=='both' else (args.method,),
            workers=args.workers,phase=args.phase,check_only=args.check_only)
        return
    if args.stage=='scale3000-teachers':
        if args.split not in (None,'train'):
            parser.error('scale3000-teachers reads TRAIN only')
        scale3000_teachers(('wag_vns','hga') if args.method=='both' else (args.method,),
                           workers=args.workers,check_only=args.check_only)
        return
    if args.check_only:
        parser.error('--check-only is supported by scale3000-teachers and scale1000-baselines')
    if args.stage=='benchmark':
        benchmark(('wag_vns','hga') if args.method=='both' else (args.method,),args.layout,args.seed)
    if args.stage in ('prepare','all'): prepare()
    if args.stage in ('baselines','all'):
        baselines(('wag_vns','hga') if args.method == 'both' else (args.method,),
                  ('train','validation','test') if args.split in (None,'all') else (args.split,),args.workers)
    if args.stage in ('summary','all'):
        update_report()
        print(REPORT.read_text(encoding='utf-8').split('复现命令')[0],flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. Completed CSV rows are kept; rerun the same command to resume.',flush=True)
        raise SystemExit(130)

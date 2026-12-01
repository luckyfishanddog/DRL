"""200 existing layouts, HGA-K2 only; compare with completed legacy history."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from itertools import combinations
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import csv
import json
import math
import os
from pathlib import Path
import platform
import signal
from statistics import mean, median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts')]
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _name in ('NUMBA_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
              'OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import numpy as np
import numba
from mrta_baselines.hga import AdaptedHGAConfig, run_adapted_hga
from mrta_reference.fixed_taskset import generate_taskset
from mrta_reference.model import ParentWeld, TCP_SCIENTIFIC_CONFIG_V1 as CONFIG
from mrta_reference.scope import TCP_SCOPE_V1 as SCOPE
from mrta_baselines.wag_vns import priority_schedule
from run_fixed_taskset_experiment import append_row, available_memory_mb, json_text, peak_working_set_mb, write_text

SEED = 20261129
SETTINGS = AdaptedHGAConfig(vnd_objective="ROUTE_CYCLE")
PHASES = ("initialization","search")
OUTCOMES = ("initial_tcp_conflict","dispatch_deadlock","feasible","numeric_failure")
SOURCES = {.3:ROOT/"data/weld_layout/scale1000/train.jsonl",
           .5:ROOT/"results/tcp_event_v1/hga_iafgi_spacing_0p5_500_layouts.jsonl"}
K2_SETTINGS = replace(SETTINGS, vnd_tcp_candidate_cap=2)
EXCLUDED = {(.3,'scale_train_0930'),(.5,'hga_iafgi_0p5_0361')}
RESULTS = ROOT/'results/tcp_event_v1/hga_tcp_candidate_cap_2_validation_100'
CSV_PATH, SUMMARY_PATH = RESULTS/'results.csv', RESULTS/'summary.md'
COUNTS = ('native_evaluations','dispatch_deadlock','initial_tcp_conflict','feasible')
FIELDS = ('layout_id','geometry_seed','spacing_m','atomic_task_count','size_stratum',
    'method','seed','vnd_tcp_candidate_cap','parameters','scientific_configuration','evaluation_policy',
    'status','iterations','termination_reason','runtime_s','initialization_runtime_s','search_runtime_s',
    'reference_calls','vnd_native_candidate_evaluations',
    *(f'search.{key}' for key in COUNTS),
    'final_feasible','final_deadlock','terminal_failure_reason','native_cmax_s',
    'worker_peak_rss_mb','runtime_environment','error')


def complete_lines(path):
    if not path.exists():
        return ''
    data = path.read_bytes()
    if data and not data.endswith(b'\n'):
        data = data[:data.rfind(b'\n')+1]
    return data.decode('utf-8')


def repair_tail(path):
    if path.exists():
        with path.open('r+b') as stream:
            data = stream.read()
            if data and not data.endswith(b'\n'):
                stream.truncate(data.rfind(b'\n')+1)


def cpu_limit(requested):
    if not 1<=requested<=40:
        raise ValueError('workers must be in 1..40')
    return min(requested,os.cpu_count() or 1)


def memory_workers(requested, budget_mb, peak_mb=None):
    per_worker = 1024. if peak_mb is None else max(512.,1.25*peak_mb)
    count = cpu_limit(requested)
    return count if budget_mb is None else min(count,max(1,int(budget_mb/per_worker)))


def matching_parameters(parameters, settings=SETTINGS):
    saved = json.loads(parameters)
    # Historical HGA records predate the independent TCP candidate budget.
    saved.setdefault('vnd_tcp_candidate_cap',None)
    return saved == asdict(settings)


def legacy_complete_row(row, *, spacing=.5):
    try:
        if not (row['method']=='HGA-original' and row['init_mode']=='original'
                and int(row['seed'])==SEED and float(row['spacing_m'])==spacing
                and int(row['iterations'])==200000 and row['termination_reason']=='ITERATION_LIMIT'
                and row['status'] in ('FEASIBLE','NO_FEASIBLE_AFTER_FULL_BUDGET') and not row['error']
                and row['scientific_configuration']==CONFIG.configuration_id
                and row['evaluation_policy']==SCOPE.reference_scheduler_policy_id
                and matching_parameters(row['parameters'])):
            return False
        feasible = row['status']=='FEASIBLE'
        if feasible and not (math.isfinite(float(row['native_cmax_s'])) and float(row['native_cmax_s'])>0):
            return False
        if int(row['initial_feasible']) not in (0,1):
            return False
        if int(row['final_deadlock'])!=int(not feasible and row['terminal_failure_reason']=='dispatch_deadlock'):
            return False
        for phase in PHASES:
            values = [int(row[f'{phase}_'+('feasible_evaluations' if key=='feasible' else key)]) for key in OUTCOMES]
            if min(values)<0 or sum(values)!=int(row[f'{phase}_native_evaluations']):
                return False
        return True
    except (KeyError,TypeError,ValueError):
        return False


def check_spacing(raw,spacing):
    if raw['platform_size_xy_m']!=[20.,12.] or raw['spacing_m']!=spacing:
        raise ValueError(f'{raw["layout_id"]}: wrong platform/spacing')
    bounds=[part['bounds_xyxy_m'] for part in raw['parts']]
    for x,y,right,top in bounds:
        if not (math.isfinite(x+y+right+top) and -1e-8<=x<right<=20.+1e-8 and -1e-8<=y<top<=12.+1e-8):
            raise ValueError('invalid/outside-platform part rectangle')
    clearance=min((math.hypot(max(ax-br,bx-ar,0.),max(ay-bt,by-at,0.))
        for (ax,ay,ar,at),(bx,by,br,bt) in combinations(bounds,2)),default=math.inf)
    if clearance<spacing-1e-8 or abs(clearance-raw['minimum_clearance_m'])>1e-8:
        raise ValueError('actual rectangle clearance differs from the saved spacing')


def select_existing_layouts(*,excluded=(),preferred=None,sources=None,per_stratum=10):
    """Keep midpoint strata; optional replacements stay in the same stratum."""
    selected=[]
    sources=SOURCES if sources is None else sources
    if per_stratum<=0:raise ValueError("per_stratum must be positive")
    excluded=set(excluded)
    for spacing,path in sources.items():
        rows=[json.loads(line) for line in path.open(encoding='utf-8')]
        if len(rows)!=(3000 if spacing==.3 else 500) or len({row['layout_id'] for row in rows})!=len(rows):
            raise ValueError('existing source count/unique layout IDs differ from 3000/500')
        ranked=[]
        for raw in rows:
            parents=tuple(ParentWeld(p['parent_id'],tuple(p['start']),tuple(p['end'])) for p in raw['parents'])
            taskset=generate_taskset(parents,CONFIG)
            ranked.append((len(taskset.tasks),raw['layout_id'],raw,taskset))
        ranked.sort(key=lambda item:item[:2])
        for stratum in range(10):
            group=ranked[stratum*len(ranked)//10:(stratum+1)*len(ranked)//10]
            used=set()
            for k in range(per_stratum):
                start=(2*k+1)*len(group)//(2*per_stratum)
                available=[entry for entry in group[start:]+group[:start]
                    if entry[1] not in used and (spacing,entry[1]) not in excluded]
                if not available:raise ValueError('not enough unused layouts in this size stratum')
                chosen=available[0]
                if preferred is not None:
                    chosen=next((entry for entry in available if preferred(dict(spacing=spacing,
                        raw=entry[2],taskset=entry[3],stratum=stratum+1,atoms=entry[0]))),chosen)
                atoms,name,raw,ts=chosen
                used.add(name)
                check_spacing(raw,spacing)
                selected.append(dict(spacing=spacing,raw=raw,taskset=ts,stratum=stratum+1,atoms=atoms))
    expected=10*per_stratum*len(sources)
    if len(selected)!=expected or len({(x['spacing'],x['raw']['layout_id']) for x in selected})!=expected:
        raise ValueError('need distinct spacing/layout combinations')
    return selected


def identity(row):
    return float(row['spacing_m']), row['layout_id'], int(row['seed'])


def item_key(item):
    return item['spacing'], item['raw']['layout_id'], SEED


def legacy_row(row, spacing):
    """Reject current TCP-VND, IAFGI, partial runs, and incompatible recipes."""
    try:
        if (int(row['seed']) != SEED or int(row['iterations']) != 200000
            or row['termination_reason'] != 'ITERATION_LIMIT'
            or row['status'] not in ('FEASIBLE','NO_FEASIBLE_AFTER_FULL_BUDGET')
            or row.get('error') or not matching_parameters(row['parameters'])):
            return None
        detail = json.loads(row.get('diagnostic') or '{}')
        parameters = json.loads(row['parameters'])
        accounting = detail.get('search_accounting') or {}
        candidate_calls = row.get('vnd_native_candidate_evaluations',
                                  accounting.get('vnd_native_candidate_evaluations'))
        if candidate_calls not in (None,'') and int(candidate_calls) != 0:
            return None
        if spacing == .3:
            if (row['method'] != 'hga'
                or detail.get('scientific_parameters') != CONFIG.scientific_mapping()
                or detail.get('scientific_configuration') != CONFIG.configuration_id
                or detail.get('evaluation_policy') != SCOPE.reference_scheduler_policy_id
                or detail.get('scope_id') != SCOPE.scope_id
                or detail.get('input_adapter') != 'FIXED_HGA_ROUTE_CYCLE_VND_NATIVE_SELECT'):
                return None
            old_trace = any('no internal NATIVE' in text
                            for text in detail.get('search_diagnostics',()))
            if not old_trace or candidate_calls in (None,''):
                return None
            diag = detail.get('tcp_diagnostics') or {}
            search = diag.get('search')
            counts = {key: int(search[key]) for key in COUNTS} if search else None
            terminal = (diag.get('terminal_failure') or {}).get('reason','')
            atoms = int(detail['atomic_tasks'])
            initialization = detail.get('initialization_s','')
            search_time = detail.get('search_and_precompute_s','')
            geometry_seed = row.get('geometry_seed') or detail.get('geometry_seed')
        else:
            if row['method'] != 'HGA-original' or not legacy_complete_row(row):
                return None
            # An explicitly new unlimited recipe without candidate accounting
            # is not evidence for the historical once-per-offspring path.
            if 'vnd_tcp_candidate_cap' in parameters and candidate_calls in (None,''):
                return None
            counts = {key: int(row['search_'+('feasible_evaluations' if key=='feasible' else key)])
                      for key in COUNTS}
            terminal = row['terminal_failure_reason']
            atoms = int(row['atomic_task_count'])
            geometry_seed = row['geometry_seed']
            initialization = float(row['initialization_runtime_s'])
            search_time = float(row.get('search_runtime_s') or
                                float(row['runtime_s'])-initialization)
        if counts is not None and (counts['native_evaluations'] != 200000
            or min(counts.values()) < 0
            or sum(counts[key] for key in COUNTS[1:]) > counts['native_evaluations']):
            return None
        if row.get('spacing_m') and float(row['spacing_m']) != spacing:
            return None
        feasible = int(row['status']=='FEASIBLE')
        cmax = float(row.get('native_cmax_s') or row.get('cmax_s')) if feasible else ''
        runtime = float(row['runtime_s'])
        if not math.isfinite(runtime) or runtime <= 0:
            return None
        if feasible and (not math.isfinite(cmax) or cmax <= 0):
            return None
        result = dict(layout_id=row['layout_id'], spacing_m=spacing, seed=SEED,
            geometry_seed=int(geometry_seed) if geometry_seed not in (None,'') else None,
            atomic_task_count=atoms, final_feasible=feasible,
            final_deadlock=0 if feasible else int(terminal=='dispatch_deadlock') if terminal else None,
            terminal_failure_reason='' if feasible else terminal, native_cmax_s=cmax,
            runtime_s=runtime, initialization_runtime_s=initialization, search_runtime_s=search_time,
            geometry_seed_source='history' if geometry_seed not in (None,'') else 'original_input_layout_id')
        for key in COUNTS:
            result['search.'+key] = counts[key] if counts else None
        return result
    except (KeyError,TypeError,ValueError,AttributeError,OverflowError):
        return None


def history_rows():
    directory = ROOT/'results/tcp_event_v1/scale1000_baselines'
    paths = [(path,.3) for path in ([directory/'hga.csv']+
             sorted(directory.glob('hga_[0-9][0-9][0-9].csv')))]
    paths.append((ROOT/'results/tcp_event_v1/hga_original_spacing_0p5_500.csv',.5))
    history = {}
    for path,spacing in paths:
        for saved in csv.DictReader(complete_lines(path).splitlines()):
            row = legacy_row(saved,spacing)
            if row is not None:
                history.setdefault(identity(row),row)
    return history


def matching_history(item, history):
    row = history.get(item_key(item))
    if row is None or row['atomic_task_count'] != item['atoms']:
        return None
    seed = item['raw']['geometry_seed']
    if row['geometry_seed'] is not None and row['geometry_seed'] != seed:
        return None
    # Authorized source join: do not label an inferred seed as directly saved.
    if row['geometry_seed'] is None and item['spacing'] != .3:
        return None
    return dict(row,geometry_seed=seed)


def select_layouts(history):
    return select_existing_layouts(excluded=EXCLUDED,
        preferred=lambda item: matching_history(item,history) is not None)


def resource_info(requested):
    """Use the process allocation, not merely the machine-wide CPU count."""
    if not 1 <= requested <= 40:
        raise ValueError('workers must be in 1..40')
    cpu_count = os.cpu_count() or 1
    affinity, cpu_model = cpu_count, platform.processor()
    available_mb = available_memory_mb()
    total_mb = None
    if sys.platform == 'win32':
        import ctypes
        import winreg
        kernel = ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.GetProcessAffinityMask.argtypes = [
            ctypes.c_void_p,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
        process_mask,system_mask = ctypes.c_size_t(),ctypes.c_size_t()
        if kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(),
                ctypes.byref(process_mask),ctypes.byref(system_mask)):
            affinity = process_mask.value.bit_count() or cpu_count
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                    r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                cpu_model = winreg.QueryValueEx(key,'ProcessorNameString')[0]
        except OSError:
            pass
        class Memory(ctypes.Structure):
            _fields_ = [('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[
                (name,ctypes.c_ulonglong) for name in ('total','available','total_page',
                'available_page','total_virtual','available_virtual','extended')]
        memory = Memory(); memory.length = ctypes.sizeof(memory)
        if kernel.GlobalMemoryStatusEx(ctypes.byref(memory)):
            total_mb,available_mb = memory.total/2**20,memory.available/2**20
    else:
        if hasattr(os,'sched_getaffinity'):
            affinity = len(os.sched_getaffinity(0))
        if Path('/proc/meminfo').exists():
            memory = {line.split(':')[0]:int(line.split()[1])/1024.
                      for line in Path('/proc/meminfo').read_text().splitlines()
                      if line.startswith(('MemTotal:','MemAvailable:'))}
            total_mb,available_mb = memory.get('MemTotal'),memory.get('MemAvailable')
        if Path('/proc/cpuinfo').exists():
            cpu_model = next((line.split(':',1)[1].strip() for line in
                Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),cpu_model)
    scheduler = {key:os.environ[key] for key in ('SLURM_JOB_ID','SLURM_CPUS_PER_TASK',
        'SLURM_CPUS_ON_NODE','SLURM_MEM_PER_NODE','SLURM_MEM_PER_CPU','SLURM_NTASKS',
        'SLURM_JOB_NUM_NODES','PBS_JOBID','PBS_NP','LSB_JOBID','LSB_DJOB_NUMPROC')
        if key in os.environ}
    allocated = [cpu_count,affinity]
    for key in ('SLURM_CPUS_PER_TASK','SLURM_CPUS_ON_NODE','PBS_NP','LSB_DJOB_NUMPROC'):
        if scheduler.get(key,'').isdigit():
            allocated.append(int(scheduler[key]))
    allocated_cpus = max(1,min(allocated))
    budgets = [available_mb] if available_mb is not None else []
    if scheduler.get('SLURM_MEM_PER_NODE','').isdigit() and int(scheduler['SLURM_MEM_PER_NODE'])>0:
        budgets.append(float(scheduler['SLURM_MEM_PER_NODE']))
    elif scheduler.get('SLURM_MEM_PER_CPU','').isdigit() and int(scheduler['SLURM_MEM_PER_CPU'])>0:
        budgets.append(float(scheduler['SLURM_MEM_PER_CPU'])*allocated_cpus)
    memory_budget = .8*min(budgets) if budgets else None
    return dict(hostname=platform.node(),cpu_model=cpu_model,logical_cpus=cpu_count,
        affinity_cpus=affinity,allocated_cpus=allocated_cpus,total_memory_mb=total_mb,
        available_memory_mb=available_mb,memory_budget_mb=memory_budget,
        os=platform.platform(),python=sys.version.split()[0],python_executable=sys.executable,
        numpy=np.__version__,numba=numba.__version__,scheduler=scheduler,
        requested_workers=requested,cpu_workers=min(requested,allocated_cpus),threads_per_worker=1,
        timing='result.actual_runtime; first job in each reused worker includes cold JIT')


def worker_count(environment, peak=None):
    return memory_workers(environment['cpu_workers'],environment['memory_budget_mb'],peak)


def base_row(item):
    return dict(layout_id=item['raw']['layout_id'],geometry_seed=item['raw']['geometry_seed'],
        spacing_m=item['spacing'],atomic_task_count=item['atoms'],size_stratum=item['stratum'],
        method='HGA-K2',seed=SEED,vnd_tcp_candidate_cap=2,parameters=json_text(asdict(K2_SETTINGS)),
        scientific_configuration=CONFIG.configuration_id,evaluation_policy=SCOPE.reference_scheduler_policy_id,
        status='ERROR',iterations=0,termination_reason='ERROR',final_feasible='',final_deadlock='',
        terminal_failure_reason='',native_cmax_s='',error='')


def complete_row(row):
    try:
        if (row['method'] != 'HGA-K2' or int(row['seed']) != SEED
            or int(row['vnd_tcp_candidate_cap']) != 2
            or json.loads(row['parameters']) != asdict(K2_SETTINGS)
            or row['scientific_configuration'] != CONFIG.configuration_id
            or row['evaluation_policy'] != SCOPE.reference_scheduler_policy_id
            or int(row['iterations']) != 200000 or row['termination_reason'] != 'ITERATION_LIMIT'
            or row['status'] not in ('FEASIBLE','NO_FEASIBLE_AFTER_FULL_BUDGET') or row['error']):
            return False
        counts = [int(row['search.'+key]) for key in COUNTS]
        feasible = int(row['final_feasible'])
        if (min(counts) < 0 or sum(counts[1:]) > counts[0]
            or feasible != int(row['status']=='FEASIBLE')
            or int(row['final_deadlock']) != int(not feasible and
                row['terminal_failure_reason']=='dispatch_deadlock')
            or int(row['vnd_native_candidate_evaluations']) > int(row['reference_calls'])):
            return False
        times = [float(row[key]) for key in
                 ('runtime_s','initialization_runtime_s','search_runtime_s')]
        if not all(math.isfinite(value) and value >= 0 for value in times):
            return False
        if abs(times[0]-times[1]-times[2]) > 1.e-6*max(1.,times[0]):
            return False
        return not feasible or (math.isfinite(float(row['native_cmax_s'])) and float(row['native_cmax_s'])>0)
    except (KeyError,TypeError,ValueError,OverflowError):
        return False


def read_results(selected):
    expected = {item_key(item):item for item in selected}
    completed,latest = {},{}
    for row in csv.DictReader(complete_lines(CSV_PATH).splitlines()):
        key = identity(row); item = expected.get(key)
        if (item is None or int(row['geometry_seed']) != item['raw']['geometry_seed']
            or int(row['atomic_task_count']) != item['atoms']
            or int(row['size_stratum']) != item['stratum']
            or json.loads(row['parameters']) != asdict(K2_SETTINGS)):
            raise ValueError('saved result differs from the selected layout or K=2 recipe')
        latest[key] = row
        if complete_row(row):
            completed.setdefault(key,row)
    return completed,latest


def ensure_csv():
    RESULTS.mkdir(parents=True,exist_ok=True)
    repair_tail(CSV_PATH)
    if not CSV_PATH.exists() or not CSV_PATH.stat().st_size:
        with CSV_PATH.open('w',encoding='utf-8',newline='') as stream:
            csv.DictWriter(stream,fieldnames=FIELDS).writeheader()
            stream.flush()


def worker_init():
    numba.set_num_threads(1)
    signal.signal(signal.SIGINT,signal.SIG_IGN)


def run_job(item, environment):
    row = base_row(item); row['runtime_environment'] = json_text(environment)
    started = time.perf_counter()
    try:
        with open(os.devnull,'w') as sink, redirect_stdout(sink):
            result = run_adapted_hga(item['taskset'].parents,CONFIG,K2_SETTINGS,seed=SEED,
                time_limit=math.inf,scope=SCOPE,checkpoints=(),certify=False,
                candidate_evaluator=priority_schedule,fixed_taskset=item['taskset'],
                init_mode='original',initialization_only=False)
        diag = result.tcp_diagnostics; terminal = diag['terminal_failure'] or {}
        full = result.iterations==200000 and result.termination_reason=='ITERATION_LIMIT'
        feasible = result.schedule is not None and result.schedule.feasible
        row.update(status=('FEASIBLE' if feasible else 'NO_FEASIBLE_AFTER_FULL_BUDGET') if full else 'INCOMPLETE',
            iterations=result.iterations,termination_reason=result.termination_reason,
            runtime_s=result.actual_runtime,initialization_runtime_s=result.initialization_time,
            search_runtime_s=result.search_time,reference_calls=result.reference_calls,
            vnd_native_candidate_evaluations=result.accounting['vnd_native_candidate_evaluations'],
            final_feasible=int(feasible),
            final_deadlock=int(full and not feasible and terminal.get('reason')=='dispatch_deadlock'),
            terminal_failure_reason='' if feasible else terminal.get('reason','no_feasible_candidate'),
            native_cmax_s=result.schedule.cmax if feasible else '')
        for key in COUNTS:
            row['search.'+key] = diag['search'][key]
        if (result.certifier_calls or result.accounting['vnd_native_candidate_evaluations'] >
            2*result.accounting['vnd_unique_calls'] or result.reference_calls !=
            sum(diag[phase]['native_evaluations'] for phase in PHASES)):
            raise RuntimeError('unexpected extra evaluation or inconsistent native accounting')
        if full and not complete_row(row):
            raise RuntimeError('inconsistent full-budget result')
    except Exception as error:
        row.update(status='ERROR',error=repr(error),runtime_s=time.perf_counter()-started,
                   final_feasible='',final_deadlock='',native_cmax_s='')
    row['worker_peak_rss_mb'] = peak_working_set_mb()
    return row


def aggregate(rows):
    n = len(rows)
    phases = [row for row in rows if row.get('search.native_evaluations') not in (None,'')]
    counts = {key:sum(int(row['search.'+key]) for row in phases) for key in COUNTS}
    times = {}
    for key in ('runtime_s','initialization_runtime_s','search_runtime_s'):
        values = [float(row[key]) for row in rows if row.get(key) not in (None,'')]
        times[key] = (mean(values),median(values)) if values else (None,None)
    return dict(n=n,feasible=sum(int(row['final_feasible']) for row in rows),
        deadlock=sum(int(row['final_deadlock']) for row in rows if row.get('final_deadlock') not in (None,'')),
        unknown_terminal=sum(row.get('final_deadlock') in (None,'') for row in rows),
        phase_records=len(phases),counts=counts,times=times)


def pair_stats(pairs):
    faster = sum(float(new['runtime_s']) < float(old['runtime_s']) for old,new in pairs)
    gains = sum(not int(old['final_feasible']) and int(new['final_feasible']) for old,new in pairs)
    losses = sum(int(old['final_feasible']) and not int(new['final_feasible']) for old,new in pairs)
    ratios = [float(old['runtime_s'])/float(new['runtime_s']) for old,new in pairs]
    cmax = [(float(new['native_cmax_s'])/float(old['native_cmax_s'])-1)*100.
            for old,new in pairs if int(old['final_feasible']) and int(new['final_feasible'])]
    return dict(n=len(pairs),faster=faster,gains=gains,losses=losses,ratios=ratios,cmax=cmax)


def summarize(selected, history, completed, latest, environment):
    def fmt(value):
        return '未记录/无样本' if value is None else f'{value:.3f}'
    def fraction(a,n):
        return '无样本' if not n else f'{a}/{n} ({100.*a/n:.3f}%)'
    lines = ['# HGA-K2：100+100既有排样验证','',
        f'本次完整完成 {len(completed)}/200；仅运行K=2，不重跑旧版、IAFGI、K=1或无限候选反馈。',
        'ERROR和未完成行不计为算法失败。尚未完成200例时不作最终优劣结论。',
        '旧版是每个完整子代一次TCP的历史路径，当前None是无限TCP-VND，两者不同。',
        '历史未保存可核验的CPU/资源竞争环境；所有时间、改善比例及加速倍数仅作跨环境/计时口径参考。',
        '新时间取result.actual_runtime；每进程首例含冷JIT，随后复用编译。旧总时间含外层封装；阶段缺失不补零。','',
        '当前检查环境（各正式运行的实际环境另保存在CSV的runtime_environment中）：',
        '~~~json',json.dumps(environment,ensure_ascii=False,indent=2),'~~~','']
    comparisons = {}
    for title,spacing in (('表1：0.3 m',.3),('表2：0.5 m',.5),('表3：合并',None)):
        items = [item for item in selected if spacing is None or item['spacing']==spacing]
        old = [matched for item in items if (matched:=matching_history(item,history)) is not None]
        new = [completed[item_key(item)] for item in items if item_key(item) in completed]
        pairs = [(matched,completed[item_key(item)]) for item in items
            if item_key(item) in completed and (matched:=matching_history(item,history)) is not None]
        a,b,p = aggregate(old),aggregate(new),pair_stats(pairs)
        comparisons[spacing] = (aggregate([x[0] for x in pairs]),
                               aggregate([x[1] for x in pairs]),p)
        common = [(x,y) for x,y in pairs if int(x['final_feasible']) and int(y['final_feasible'])]
        lines += [f'## {title}','',
            '|指标|旧版：所选样本中的可用历史|K=2：已完整运行样本|','|---|---:|---:|',
            f'|完成数量|{a["n"]}/{len(items)}|{b["n"]}/{len(items)}|',
            f'|最终可行|{fraction(a["feasible"],a["n"])}|{fraction(b["feasible"],b["n"])}|']
        for stats in (a,b):
            stats['dead_text'] = (f'已证实{stats["deadlock"]}例，另{stats["unknown_terminal"]}例终局原因未记，率不可确定'
                if stats['unknown_terminal'] else fraction(stats['deadlock'],stats['n']))
        lines.append(f'|最终派工死锁|{a["dead_text"]}|{b["dead_text"]}|')
        lines.append(f'|有搜索细分的样本数|{a["phase_records"]}|{b["phase_records"]}|')
        for key,label in (('native_evaluations','搜索原生TCP评价'),('dispatch_deadlock','搜索派工死锁次数')):
            lines.append(f'|{label}|{a["counts"][key]}|{b["counts"][key]}|')
        for key,label in (('dispatch_deadlock','搜索派工死锁率'),
                          ('initial_tcp_conflict','搜索初始TCP冲突率'),('feasible','搜索可行评价比例')):
            lines.append(f'|{label}|{fraction(a["counts"][key],a["counts"]["native_evaluations"])}|'
                         f'{fraction(b["counts"][key],b["counts"]["native_evaluations"])}|')
        for key,label in (('runtime_s','总时间'),('initialization_runtime_s','初始化'),('search_runtime_s','搜索')):
            lines.append(f'|{label}均值/中位数(s)|'+
                ' / '.join(fmt(x) for x in a['times'][key])+'|'+
                ' / '.join(fmt(x) for x in b['times'][key])+'|')
        common_costs = [[float(pair[index]['native_cmax_s']) for pair in common] for index in (0,1)]
        lines.append(f'|共同可行Cmax均值/中位(s)，{len(common)}对|'+
            '|'.join(' / '.join(fmt(fn(values) if values else None) for fn in (mean,median))
                     for values in common_costs)+'|')
        lines += ['',f'相同排样已完成配对：{p["n"]}；K=2更快：{p["faster"]}；'
            f'旧失败→新可行：{p["gains"]}；旧可行→新失败：{p["losses"]}；共同可行：{len(p["cmax"])}。',
            '参考配对加速倍数（旧/K2）均值/中位数：'+
                ' / '.join(fmt(fn(p['ratios']) if p['ratios'] else None) for fn in (mean,median))+'。',
            '共同可行Cmax相对变化（K2/旧−1，负数更好）均值/中位数(%)：'+
                ' / '.join(fmt(fn(p['cmax']) if p['cmax'] else None) for fn in (mean,median))+'。']
        if pairs:
            lines += ['', '|配对时间比较|旧版均值/中位(s)|K2均值/中位(s)|总时间改善(旧−K2)/旧(%)|',
                '|---|---:|---:|---:|---:|']
            for key,label in (('runtime_s','总时间'),('initialization_runtime_s','初始化'),('search_runtime_s','搜索')):
                values = [(float(old[key]),float(new[key])) for old,new in pairs
                          if old.get(key) not in (None,'') and new.get(key) not in (None,'')]
                av,bv = [x[0] for x in values],[x[1] for x in values]
                change = (1.-sum(bv)/sum(av))*100. if av and sum(av)>0 else None
                lines.append(f'|{label}（{len(values)}对）|'+
                    ' / '.join(fmt(fn(av) if av else None) for fn in (mean,median))+'|'+
                    ' / '.join(fmt(fn(bv) if bv else None) for fn in (mean,median))+f'|{fmt(change)}|')
        joined = sum(row['geometry_seed_source']=='original_input_layout_id' for row in old)
        lines.append(f'旧版geometry_seed由原始唯一layout_id关联恢复：{joined}例；已获用户允许，历史未直接保存的字段不冒充历史实测。')
    lines += ['', '## 研究问题结论','']
    if len(completed) != 200:
        lines.append('正式K=2尚未完成200例；目前不能回答提速、最终质量、搜索死锁变化、间距一致性或正式采用问题。')
    else:
        a,b,p = comparisons[None]
        ratio = median(p['ratios']) if p['ratios'] else None
        cost_change = median(p['cmax']) if p['cmax'] else None
        rates = [stats['counts']['dispatch_deadlock']/stats['counts']['native_evaluations']
                 if stats['counts']['native_evaluations'] else None for stats in (a,b)]
        lines += [
            f'1. 总时间：{p["n"]}个相同排样的参考加速倍数中位数为{fmt(ratio)}；'
            '时间比较跨环境，无法据此证明严格同机提速。',
            f'2. 最终质量：配对可行数旧版{a["feasible"]}、K=2 {b["feasible"]}；'
            f'旧失败→新可行{p["gains"]}，旧可行→新失败{p["losses"]}；'
            f'共同可行Cmax相对变化中位数{fmt(cost_change)}%。',
            '3. 搜索派工死锁比例：'+
            ' → '.join(fmt(rate*100.)+'%' if rate is not None else '未记录' for rate in rates)+
            '。按实际TCP评价数加权，不比较原始死锁次数判定优劣。']
        directions = []
        for spacing in (.3,.5):
            old,new,_ = comparisons[spacing]
            directions.append(new['feasible']-old['feasible'])
        signs = [int(value>0)-int(value<0) for value in directions]
        lines.append('4. 两种间距的可行数变化方向'+('一致' if signs[0]==signs[1] else '不一致')+
            f'（0.3m {directions[0]:+d}例，0.5m {directions[1]:+d}例）；搜索比例分别见表1/表2。')
        supports_quality = bool(p['n'] and b['feasible']>=a['feasible']
                                and cost_change is not None and cost_change<=0)
        lines.append('5. '+('本批配对质量支持将K=2保留为正式有界预算变体；'
                           if supports_quality else '本批对保持可行率并改善共同可行Cmax的证据不足，不能据此全面采用；')+
            '默认None不变，不能宣称所有排样质量无损；跨环境时间仍只作参考。')
    errors = sum(key not in completed for key in latest)
    lines += ['',f'当前ERROR/不完整记录：{errors}；剩余未完成：{200-len(completed)}。',
        '最终派工死锁只在200000次后无可行解且terminal_failure.reason=dispatch_deadlock时计数；'
        '历史first_failure不能替代终局原因。搜索比率用实际原生评价次数作分母，不用死锁原始次数判断优劣。',
        '两个间距来自不同排样，不能解释为严格的净距因果实验。',
        '', '## 固定参数','',json_text(asdict(K2_SETTINGS)),
        f'seed={SEED}；original；TCP_SCIENTIFIC_CONFIG_V1/TCP_SCOPE_V1；time_limit=inf；'
        'checkpoints=()；certify=False；candidate_evaluator=priority_schedule；'
        'fixed_taskset=ts；initialization_only=False。',
        '', '## 选择清单（原10层中点；仅同层向后替换）','',
        '|间距|规模层|layout_id|geometry_seed|原子任务数|匹配旧版|',
        '|---|---:|---|---:|---:|---|']
    lines += [f'|{item["spacing"]}|{item["stratum"]}|{item["raw"]["layout_id"]}|'
        f'{item["raw"]["geometry_seed"]}|{item["atoms"]}|'
        f'{"是" if matching_history(item,history) is not None else "无完整匹配"}|' for item in selected]
    write_text(SUMMARY_PATH,'\n'.join(lines)+'\n')


def run(selected, history, environment):
    ensure_csv(); completed,latest = read_results(selected)
    pending = deque(item for item in selected if item_key(item) not in completed)
    if not pending:
        summarize(selected,history,completed,latest,environment)
        return True
    peak = max((float(row['worker_peak_rss_mb']) for row in completed.values()
                if row.get('worker_peak_rss_mb')),default=None)
    chosen = worker_count(environment,peak)
    print('HGA_K2_RUN',json_text(dict(completed=len(completed),pending=len(pending),
          workers=chosen,environment=environment)),flush=True)
    active = {}; interrupted = False
    pool_limit = chosen
    pool = ProcessPoolExecutor(max_workers=pool_limit,initializer=worker_init)
    try:
        while pending or active:
            try:
                while pending and len(active)<chosen:
                    item = pending.popleft()
                    context = dict(environment,workers_at_submission=chosen)
                    active[pool.submit(run_job,item,context)] = item
                if not active:
                    break
                ready,_ = wait(active,timeout=30.,return_when=FIRST_COMPLETED)
                if not ready:
                    print('HGA_K2_WAIT',len(active),'active',len(completed),'/200',flush=True)
                for future in ready:
                    item = active[future]
                    try:
                        row = future.result()
                    except Exception as error:
                        row = base_row(item); row['error'] = repr(error)
                    if identity(row) != item_key(item):
                        raise RuntimeError('worker returned another layout')
                    append_row('results',row,directory=RESULTS,fieldnames=FIELDS)
                    active.pop(future)
                    latest[item_key(item)] = row
                    if complete_row(row):
                        completed.setdefault(item_key(item),row)
                    if row.get('worker_peak_rss_mb'):
                        peak = max(peak or 0.,float(row['worker_peak_rss_mb']))
                        chosen = min(pool_limit,worker_count(environment,peak))
                    print('HGA_K2_PROGRESS',len(completed),'/200',item['spacing'],
                          row['layout_id'],row['status'],row.get('runtime_s'),flush=True)
                    summarize(selected,history,completed,latest,environment)
            except KeyboardInterrupt:
                interrupted = True
                pending.clear()
                for future in list(active):
                    if future.cancel():
                        active.pop(future)
                print('HGA_K2_STOP: no new jobs; saving running jobs before exit. Rerun to resume.',flush=True)
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        summarize(selected,history,completed,latest,environment)
    if interrupted:
        return False
    if len(completed) != len(selected):
        raise RuntimeError('ERROR/incomplete layouts remain; rerun the same command to resume')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('prepare','run','summary'),default='prepare')
    parser.add_argument('--workers',type=int,default=40,help='up to 40 allocated one-thread workers')
    args = parser.parse_args()
    environment = resource_info(args.workers)
    print('HGA_K2_ENVIRONMENT',json_text(environment),flush=True)
    history = history_rows(); selected = select_layouts(history)
    matched = Counter(item['spacing'] for item in selected if matching_history(item,history) is not None)
    print('HGA_K2_SELECTION',json_text(dict(selected=200,legacy_pairs=dict(matched),excluded=sorted(EXCLUDED))),flush=True)
    if args.stage == 'run':
        return 0 if run(selected,history,environment) else 130
    ensure_csv(); completed,latest = read_results(selected)
    summarize(selected,history,completed,latest,environment)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

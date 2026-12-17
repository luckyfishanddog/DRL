"""GNN + six-neighborhood K5 search at 1k, then every 5k through 50k.

    python -B scripts/run_k5_vns_budget.py --skip 220 --layouts 10 --arms full kick m1full m1kick risk repair joint --workers 4 --details
    python -B scripts/run_k5_vns_budget.py --skip 230 --layouts 20 --arms full kick risk repair joint --workers 4 --details
    python -B scripts/run_k5_vns_budget.py --layouts 500 --arms full kick risk repair joint --workers 24 --fresh --save

Full and Kick use their existing M2. M1Full and M1Kick use Both's M2.
Risk adds a temporal overlap penalty for M2 in feasible descent. Repair
edits jobs and obstructions identified by S3a during recovery. Joint uses
both changes on Full. All runs use the original initialization and seed.
Each curve is one continuous run, with no restart or extra dispatch at
a checkpoint. The score is the incumbent when the prefix ends, even inside
an incomplete group of five. Pilots use saved GNN starts and warm timings.
--fresh recomputes the initial solution. --save resumes (layout_id, variant)
in a single CSV. Without --save all processing stays in memory.
When archived HGA times exist the report gives the ratio of mean total
times on matching layouts. The 340-layout subset excludes the offsets
used in the operator pilots and belongs to the same validation dataset.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import sys
import time

sys.dont_write_bytecode = True
import run_k5_vns_refine as prev
from run_k5_vns_refine import fb, g, pipeline, base, v, PRIORITY, EPS
from mrta_reference.tcp_scheduler import tcp_unified_dispatch, initial_pair_conflict
import numpy as np
from numba import njit

STEPS = (1000, *range(5000, 50001, 5000))
RISK, REPAIR = 16, 32
FULL, KICK = prev.ARMS['full'], prev.ARMS['kick']
ARMS = {
    'full': FULL, 'kick': KICK,
    'm1full': FULL & ~prev.M2, 'm1kick': KICK & ~prev.M2,
    'risk': FULL | RISK, 'repair': FULL | REPAIR, 'joint': FULL | RISK | REPAIR,
}
CSV_PATH = prev.CSV_PATH.with_name('vns_k5_budget_50000_validation.csv')
FIELDS = prev.FIELDS
METHOD = 'GNN-VNS-K5-budget'


@njit
def _timed_rank(rs, ds, source, geo, waiting):
    """Charge overlapping motions on both kinds of rail pairs.

    Keep executed timelines for unmodified robots of a feasible source.
    For others use the directed nominal MOVE/SETUP/WELD/POST template.
    This is a soft K5 score only. Dispatch and acceptance remain S3a.
    """
    illegal, peak, total = fb._proxy(rs,ds,source,geo,waiting,True)
    if illegal:
        return illegal,peak,total
    proc,points,params = geo[5],geo[6],geo[7]
    plans = list(source[4])
    changed = np.zeros(4,np.bool_)
    for r in range(4):
        if (source[3]!=0 or not np.array_equal(rs[r],source[0][r])
                or not np.array_equal(ds[r],source[1][r])):
            changed[r] = True
            plans[r] = g._templates(rs[r],ds[r],points,proc,params)
    for r in range(4):
        for s in range(r+1,4):
            if changed[r] or changed[s]:
                _, hits, welds = g.nominal_conflicts(plans[r],plans[s],r,s,params)
                # Cap repeated contacts. A wait may settle several overlaps.
                peak += params[1]*min(4,hits) + params[2]*min(2,welds)
    return illegal,peak,total


@njit
def _target(source, failures, geo):
    """Choose a blocked job, the actual preceding exit, or its blocker."""
    routes,bits = source[0],source[1]
    if source[3]==1:
        points,params = geo[6],geo[7]
        for r in range(4):
            if not len(routes[r]):
                continue
            for s in range(r+1,4):
                if len(routes[s]) and initial_pair_conflict(
                        points[routes[r][0],bits[r][0]],points[routes[s][0],bits[s][0]],r,s,params):
                    return (r if np.random.randint(2) else s),0
    if source[3]!=2 or not len(failures):
        return -1,-1
    # Failure columns 0,1,8 identify the pending robot, job and original
    # position. Columns 4,5 give the other robot and the obstructing job.
    row = failures[np.random.randint(len(failures))]
    r = int(row[0])
    pick = np.random.randint(3)
    if pick==0:
        return r,int(row[8])
    if pick==1 and np.isfinite(row[4]) and np.isfinite(row[5]):
        r,job = int(row[4]),int(row[5])
    elif len(source[4][r]):
        job = int(source[4][r][-1,7])
    else:
        return r,int(row[8])
    for i in range(len(routes[r])):
        if routes[r][i]==job:
            return r,i
    return -1,-1


@njit
def _repair(source,op,geo,finish,failures):
    routes,bits = source[0],source[1]
    eligible,starts,stops,lookup,travel,proc,_,_ = geo
    r,i = _target(source,failures,geo)
    if r<0 or not (0<=i<len(routes[r])):
        return False,routes,bits
    rs,ds = list(routes),list(bits)
    n = len(routes[r])
    if op==1:
        # Keep ownership. Flip the offending direction, delay the job, or
        # reverse its approach, changing the stationary point before a wait.
        a,b = routes[r].copy(),bits[r].copy()
        move = np.random.randint(4)
        if n==1 or move==0:
            b[i] ^= 1
        else:
            j = np.random.randint(n-1)
            j += int(j>=i)
            if move==1:
                lo,hi = min(i,j),max(i,j)
                for p in range(lo,hi+1):
                    a[p] = routes[r][lo+hi-p]
                    b[p] = 1-bits[r][lo+hi-p]
            else:
                step = 1 if j>i else -1
                for p in range(i,j,step):
                    a[p],b[p] = routes[r][p+step],bits[r][p+step]
                a[j],b[j] = routes[r][i],bits[r][i]^np.random.randint(2)
        rs[r],ds[r] = a,b
        return True,rs,ds
    if n<2:
        return False,routes,bits
    # Transfer the exact conflicting job with a load-compensating return.
    u = routes[r][i]
    s = (r+1+np.random.randint(3))%4
    if not eligible[u,s]:
        s = r^1
    if not eligible[u,s] or not len(routes[s]):
        return False,routes,bits
    j,width,part,rest = base._partner(routes[s],r,finish[r]-proc[u],finish[s]+proc[u],
                                      eligible,starts,stops,lookup,proc,-1)
    a,da,x,dx = base._remove(routes[r],bits[r],i,1,-1,-1)
    b,db,z,dz = base._remove(routes[s],bits[s],j,width,part,rest)
    if width:
        a,da = fb._insert(a,da,z,dz,travel,True)
    rs[r],ds[r] = a,da
    rs[s],ds[s] = fb._insert(b,db,x,dx,travel,True)
    rs,ds = v._merge_fixed_arrays(rs,ds,starts,stops,lookup)
    for robot in (r,s):
        for node in rs[robot]:
            if not eligible[node,robot]:
                return False,routes,bits
    return True,rs,ds


@njit
def _novel(source,op,geo,seen,widths,slot,mode,finish,waiting,perturb,index,fix,failures):
    if fix:
        for _ in range(4):
            ok,rs,ds = _repair(source,op,geo,finish,failures)
            if ok and v._remember_candidate(rs,ds,seen,widths,slot):
                return True,rs,ds,True,True
    ok,rs,ds,modified = prev._novel(source,op,geo,seen,widths,slot,mode,finish,waiting,perturb,index)
    return ok,rs,ds,modified,False


@njit(nogil=True)
def _search(initial,geo,seed,mode,steps):
    np.random.seed(seed)
    rounds = steps[-1]
    best = (list(initial[0]),list(initial[1]),initial[2],initial[3],list(initial[4]),initial[5])
    local = best
    score = v._score(best[2],best[3],best[4],best[0])
    record = best[2]
    waiting = np.zeros(len(geo[5]))
    seen = np.empty((256,geo[3].shape[0]+4),np.int64)
    widths = np.zeros(256,np.int64)
    failures = np.empty((0,27))
    # First row counts feasible-source M2 batches with temporal screening.
    # Rows 1 and 2 track targeted recovery by M1 and M2 respectively.
    diagnostics = np.zeros((3,6))
    stats = np.zeros((6,8))
    # Per-op TCP outcomes split by perturbation, feasible descent, recovery.
    phase = np.zeros((3,6,6))
    # Per new proposal type: generated, dispatched, feasible, deadlock, gain, records.
    modified = np.zeros((3,6))
    shakes = np.zeros((6,3))
    origin, start_value = 0, record
    joined_shake = False
    join_cycles = np.zeros(3)
    curve = np.zeros((len(steps),3))
    n, calls, shake, cursor, pos, idle = 0,0,0,1,0,0
    neighbor = -1
    while n<rounds:
        perturb = neighbor<0
        if perturb:
            v._remember_candidate(best[0],best[1],seen,widths,0)
            cursor = 1
        source = best if perturb else local
        priority = source[3]==0 and not perturb
        op = PRIORITY[neighbor] if priority else 1+(shake if perturb else neighbor)
        if cursor+5>len(widths):
            larger = np.empty((2*len(widths),seen.shape[1]),np.int64)
            lengths = np.empty(2*len(widths),np.int64)
            larger[:cursor],lengths[:cursor] = seen[:cursor],widths[:cursor]
            seen,widths = larger,lengths
        finish = fb._feedback(source,geo[4],geo[5],waiting)
        rs,ds = source[0],source[1]
        rank = (2,np.inf,np.inf)
        count = 0
        selected = False
        targeted = False
        fix = bool(mode & REPAIR) and source[3] in (1,2) and op in (1,2) and not perturb
        screen = bool(mode & RISK) and op==2 and not perturb and source[3]==0
        for j in range(min(5,rounds-n)):
            ok,nr,nd,changed,aimed = _novel(
                source,op,geo,seen,widths,cursor,mode,finish,waiting,perturb,j,fix,failures)
            if not ok:
                break
            cursor += 1
            count += 1
            n += 1
            if changed:
                modified[op-1,0] += 1
            if screen or aimed:
                diagnostics[op if aimed else 0,0] += 1
            if screen or fix:
                test = _timed_rank(nr,nd,source,geo,waiting)
            else:
                test = prev._rank(nr,nd,source,geo,waiting,op,changed)
            if test<rank:
                rs,ds,rank,selected,targeted = nr,nd,test,changed,aimed
            if n==steps[pos] and count<5:
                curve[pos,0],curve[pos,1],curve[pos,2] = record,calls,v._wall_clock()
                pos += 1
        if count<5:
            stats[op-1,7] += count
            if perturb:
                shake = (shake+1)%6
                idle = idle+1 if count==0 else 0
                if idle==6:
                    break
                continue
            neighbor += 1
        else:
            # One native S3a call for the winning candidate. Keep its blocked
            # jobs for the next iteration only when this candidate is adopted.
            native,_ = tcp_unified_dispatch(rs,ds,geo[6],geo[5],geo[7])
            trial = (rs,ds,native[0],int(native[3]),native[1],native[2])
            calls += 1
            status = trial[3]
            stats[op-1,status if 0<=status<=2 else 3] += 1
            where = 0 if perturb else 1 if source[3]==0 else 2
            gain = record-trial[2] if status==0 and trial[2]<record else 0.
            if perturb:
                origin,start_value = op-1,record
                shakes[origin,0] += 1
                joined_shake = op==3 and selected
                join_cycles[0] += int(joined_shake)
            phase[where,op-1,status if 0<=status<=2 else 3] += 1
            phase[where,op-1,4] += gain
            phase[where,op-1,5] += int(gain>EPS)
            if screen or targeted:
                row = op if targeted else 0
                diagnostics[row,1] += 1
                diagnostics[row,2] += int(status==0)
                diagnostics[row,3] += int(status==2)
                diagnostics[row,4] += gain
                diagnostics[row,5] += int(gain>EPS)
            if selected:
                modified[op-1,1] += 1
                modified[op-1,2] += int(status==0)
                modified[op-1,3] += int(status==2)
                modified[op-1,4] += gain
                modified[op-1,5] += int(gain>EPS)
            if status==0 and trial[2]<record:
                stats[op-1,4] += record-trial[2]
                stats[op-1,5] += int(record-trial[2]>EPS)
                record = trial[2]
            if n==steps[pos]:
                curve[pos,0],curve[pos,1],curve[pos,2] = record,calls,v._wall_clock()
                pos += 1
            candidate_score = v._score(trial[2],trial[3],trial[4],trial[0])
            if perturb:
                local,score,neighbor,idle = trial,candidate_score,0,0
                failures = native[6]
            elif candidate_score>score:
                stats[op-1,6] += 1
                local,score,neighbor = trial,candidate_score,0
                failures = native[6]
            else:
                neighbor += 1
        if neighbor==(len(PRIORITY) if priority else 6) or n==rounds:
            shakes[origin,1] += int(start_value-record>EPS)
            shakes[origin,2] += start_value-record
            if joined_shake:
                join_cycles[1] += int(start_value-record>EPS)
                join_cycles[2] += start_value-record
            start_value = record
            if v._score(best[2],best[3],best[4],best[0])<score:
                best,shake = local,0
            else:
                shake = (shake+1)%6
            neighbor = -1
    return best,stats,curve,n,phase,modified,shakes,join_cycles,diagnostics


def run(workspace, initial, arm, steps):
    started = time.perf_counter()
    w = workspace.numeric
    workspace.validate(initial.routes,initial.bits)
    geo = (w.eligible,w.fixed_starts,w.fixed_stops,w.fixed_lookup,w.travel,w.processing,w.points,w.parameters)
    initial_tuple = (initial.routes,initial.bits,initial.value,initial.native_code,initial.operations,initial.completion)
    result = _search(initial_tuple,geo,pipeline.SEED,ARMS[arm],np.asarray(steps,dtype=np.int64))
    best,stats,curve,n,phase,modified,shakes,join_cycles,diagnostics = result
    seconds = time.perf_counter()-started
    calls = int(stats[:,:4].sum())
    if (n!=steps[-1] or 5*calls+int(stats[:,7].sum())!=n or int(curve[-1,1])!=calls
        or abs(initial.value-best[2]-stats[:,4].sum())>EPS or abs(curve[-1,0]-best[2])>EPS):
        raise ValueError('budget or gain mismatch')
    workspace.validate(best[0],best[1])
    curve[:,2] -= started
    curve[-1,2] = seconds
    return best,stats,curve,dict(phase=phase.tolist(),modified=modified.tolist(),
                                 shakes=shakes.tolist(),join_cycles=join_cycles.tolist(),
                                 diagnostics=diagnostics.tolist())


def pilot(item, raw, arms, steps, offset):
    ws,init = fb._start(item,raw[item['name'],'full'])
    out = {}
    for arm in arms[offset:]+arms[:offset]:
        best,stats,curve,extra = run(ws,init,arm,steps)
        verify = ws.evaluate(best[0],best[1])
        if not verify.feasible or abs(verify.value-best[2])>EPS:
            raise ValueError('TCP replay failed: '+item['name'])
        if arm in ('full','kick'):
            saved = raw[item['name'],arm]
            for j,cp in enumerate(json.loads(saved['convergence'])[1:]):
                if (cp['rounds']!=steps[j] or abs(cp['cmax_s']-curve[j,0])>EPS
                    or cp['vns_calls']!=int(curve[j,1])):
                    raise ValueError('20k control prefix differs: '+item['name'])
        out[arm] = dict(curve=curve.tolist(),stats=stats.tolist(),extra=extra,jobs=sum(map(len,best[0])),
                        load=float(max(verify.loads)))
    return dict(layout=item['name'],init=init.value,arms=out)


def pilots(items,arms,workers,details=False):
    old = {(r['layout_id'],r['variant']):r for r in pipeline.read_csv(prev.CSV_PATH)
           if r['variant'] in ('full','kick')}
    start = time.perf_counter()
    ws,initial = fb._start(items[0],old[items[0]['name'],'full'])
    run(ws,initial,arms[0],(100,))
    print('warm',round(time.perf_counter()-start,1),flush=True)
    records = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(pilot,x,old,arms,STEPS,i%len(arms)) for i,x in enumerate(items)]
        for f in as_completed(futures):
            r = f.result()
            records[r['layout']] = r
            if details:
                print(json.dumps(r,separators=(',',':')),flush=True)
            elif len(records)%5==0 or len(records)==len(items):
                print(f'{len(records)}/{len(items)} elapsed={time.perf_counter()-start:.1f}s',flush=True)
    print('pilot wall',round(time.perf_counter()-start,1),flush=True)
    return [records[x['name']] for x in items]

def start_worker():
    global _first
    g.start_worker()
    _first = True


def fresh_worker(job):
    global _first
    item,arm = job
    model = g._model
    started = time.perf_counter()
    ws = g.FixedWorkspace(item['taskset'],pipeline.CONFIG,normalization=model.normalization)
    prepared = time.perf_counter()
    init,meta = g.initialize(ws,model,item['geometry_seed'],'full',pipeline.SEED)
    ready = time.perf_counter()
    if not init.feasible:
        raise ValueError('infeasible GNN initialization '+item['name'])
    best,stats,curve,extra = run(ws,init,arm,STEPS)
    if best[3] != 0 or not math.isfinite(best[2]):
        raise ValueError('invalid final solution '+item['name'])
    ids = ws.numeric.ids
    setup_seconds = ready-started
    trace = [dict(rounds=0,cmax_s=init.value,vns_calls=0,vns_s=0.,total_s=setup_seconds)]
    for step,(value,calls,elapsed) in zip(STEPS,curve,strict=True):
        trace.append(dict(rounds=step,cmax_s=float(value),vns_calls=int(calls),
                          vns_s=float(elapsed),total_s=setup_seconds+float(elapsed)))
    row = dict(layout_id=item['name'],geometry_seed=item['geometry_seed'],atomic_task_count=item['atoms'],
               variant=arm,seed=pipeline.SEED,rounds=STEPS[-1],evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id,
               workspace_s=prepared-started,initialization_s=ready-prepared,initial_status=init.status.value,
               initial_cmax_s=init.value,final_status=v.ScheduleStatus.FEASIBLE.value,final_cmax_s=float(best[2]),
               routes=[[ids[q] for q in route] for route in init.routes],directions=[b.tolist() for b in init.bits],
               final_routes=[[ids[q] for q in route] for route in best[0]],final_directions=[b.tolist() for b in best[1]],
               convergence=trace,search_method=METHOD,candidates_per_tcp=5,tcp_evaluation_limit=STEPS[-1]//5,
               screened_candidates=STEPS[-1],discarded_candidates=int(stats[:,7].sum()),
               operator_stats=stats.tolist(),first_in_worker=int(_first),**meta,
               detail_stats=json.dumps(extra,separators=(',',':')),
               **g.decomposition(init),**base._final_fields(ws.numeric,init,best))
    _first = False
    row.update({k:trace[-1][k] for k in ('total_s','vns_s','vns_calls')})
    row.update(zip(g.K5_OUTCOMES,map(int,stats[:,:4].sum(axis=0)),strict=True))
    return row


def resume(items,arm):
    by_id = {x['name']:x for x in items}
    done = {}
    for raw in pipeline.read_csv(CSV_PATH):
        key = raw['layout_id']
        if (raw['search_method']!=METHOD or raw['variant'] not in ARMS or int(raw['seed'])!=pipeline.SEED
            or raw['evaluation_policy']!=pipeline.SCOPE.reference_scheduler_policy_id
            or int(raw['rounds'])!=STEPS[-1] or int(raw['candidates_per_tcp'])!=5):
            raise ValueError('incompatible previous budget experiment')
        if raw['variant']!=arm or key not in by_id:
            continue
        if (int(raw['geometry_seed'])!=by_id[key]['geometry_seed'] or int(raw['atomic_task_count'])!=by_id[key]['atoms']
            or not math.isfinite(float(raw['final_cmax_s'])) or key in done):
            raise ValueError('check saved row '+key)
        done[key]=raw
    return done


def references(items):
    refs = {k:v for k,v in g.archived_scores(items,'final_cmax_s')
            if k in ('HGA-Revised-K5','WAG')}
    if prev.CSV_PATH.is_file():
        for r in pipeline.read_csv(prev.CSV_PATH):
            if r['variant'] in ('full','kick'):
                refs.setdefault(r['variant']+'-20k',{})[r['layout_id']] = float(r['final_cmax_s'])
    return refs


def report_fresh(items,done,arm,previous):
    refs = references(items)
    refs.update(previous)
    hga_times = dict(g.archived_scores(items,'total_s')).get('HGA-Revised-K5',{})
    groups = {'all':list(done)}
    if len(done)==500:
        # Prior experiments used offsets 60..179 and SPECIAL.
        # This pilot uses positions 220..229 and 230..249.
        used = set(range(60,180)) | set(base.SPECIAL) | set(range(220,250))
        groups['outside_pilots'] = [x['name'] for i,x in enumerate(items) if i not in used]
    curves = {}
    for key,row in done.items():
        trace = row['convergence']
        curves[key] = json.loads(trace) if isinstance(trace,str) else trace
    hga = refs.get('HGA-Revised-K5',{})
    for group,keys in groups.items():
        warm = [k for k in keys if not int(done[k]['first_in_worker'])]
        start = 1+STEPS.index(20000)
        scores20 = {k:curves[k][start]['cmax_s'] for k in keys}
        common = [k for k in keys if k in hga]
        timed = [k for k in common if hga_times.get(k,0)>0]
        for i,step in enumerate((0,*STEPS)):
            if step<20000:
                continue
            scores = {k:curves[k][i]['cmax_s'] for k in keys}
            info = dict(arm=arm,subset=group,layouts=len(keys),rounds=step,
                        cmax_s=float(np.mean(list(scores.values()))),
                        tcp=float(np.mean([curves[k][i]['vns_calls'] for k in keys])),
                        total_s=float(np.mean([curves[k][i]['total_s'] for k in keys])),
                        warm_n=len(warm),warm_s=float(np.mean([curves[k][i]['total_s'] for k in warm])) if warm else None,
                        gain_from_20k_s=float(np.mean([scores20[k]-scores[k] for k in keys])),
                        improved_from_20k=sum(scores[k]<scores20[k]-EPS for k in keys),
                        hga_common=len(common),wins_HGA=sum(scores[k]<hga[k]-EPS for k in common),
                        ties_HGA=sum(abs(scores[k]-hga[k])<=EPS for k in common),
                        new_wins_HGA=sum(scores[k]<hga[k]-EPS<=scores20[k] for k in common),
                        hga_timed=len(timed))
            # Ratio of total times on the same layouts. Include the first
            # compilation of each worker, as in the archived HGA experiment.
            if timed:
                info['archived_HGA_time_ratio'] = (sum(hga_times[k] for k in timed) /
                                                   sum(curves[k][i]['total_s'] for k in timed))
            if step==STEPS[-1]:
                info['versus'] = prev.compare(scores,refs)
            print(json.dumps(info,allow_nan=False),flush=True)
    return {k:float(r['final_cmax_s']) for k,r in done.items()}


def fresh(items,arm,workers,save,previous):
    done = resume(items,arm) if save else {}
    pending = [(item,arm) for item in items if item['name'] not in done]
    env = pipeline.base.resource_info(workers)
    env.update(workers=min(len(pending),pipeline.base.worker_count(env)),
               timing='Includes workspace, full GNN and search with first JIT per worker. Excludes model load.',
               nearest_backend='numba' if g.HAVE_SCIPY_BLAS else 'numpy',operator_columns=base.STAT_NAMES,
               arm=arm,round_unit='valid_candidate',
               phase_order=['shake','descent','recovery'],phase_columns=base.STAT_NAMES[:6],
               modified_columns=['generated','selected','feasible','deadlock','gain_s','records'],
               shake_columns=['started','improved','gain_s'],
               diagnostics_order=['timed_M2','targeted_M1','targeted_M2'])
    print('fresh',arm,'layouts',len(items),'workers',env['workers'],'resumed',len(done),
          'CSV',str(CSV_PATH) if save else 'OFF',flush=True)
    start = time.perf_counter()

    def collect(row):
        if save:
            pipeline.experiment.append_row(CSV_PATH.stem,fb.saved_record(row,env),
                                           directory=CSV_PATH.parent,fieldnames=FIELDS)
        done[row['layout_id']] = row
        if len(done)%10==0 or len(done)==len(items) or len(done)==1:
            print(f"{arm} {len(done)}/{len(items)} elapsed={time.perf_counter()-start:.1f}s",flush=True)

    pipeline._run_assignment_jobs(pending,set(),workers,start_worker,fresh_worker,collect)
    previous[arm] = report_fresh(items,done,arm,previous)


def report_pilot(items,rows,arms):
    refs = references(items)
    for arm in arms:
        trials = [row['arms'][arm] for row in rows]
        stats = np.array([x['stats'] for x in trials]).sum(0)
        n = stats[:,:4].sum()
        curve = np.array([x['curve'] for x in trials])
        scores = {r['layout']:r['arms'][arm]['curve'][-1][0] for r in rows}
        print(json.dumps(dict(arm=arm,layouts=len(rows),mean_cmax_s=float(curve[:,-1,0].mean()),
            mean_calls=float(curve[:,-1,1].mean()),mean_search_s=float(curve[:,-1,2].mean()),
            feasible_pct=100*stats[:,0].sum()/n,deadlock_pct=100*stats[:,2].sum()/n,
            op_tcp=stats[:,:4].sum(1).astype(int).tolist(),op_gain_s=stats[:,4].tolist(),
            checkpoints=list(STEPS),mean_curve=curve.mean(0).tolist(),
            versus=prev.compare(scores,refs)),allow_nan=False),flush=True)
        refs[arm] = scores


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arms',nargs='+',choices=ARMS,default=['full','kick','joint'])
    ap.add_argument('--layouts',type=int,default=10)
    ap.add_argument('--skip',type=int,default=None,help='stratified offset, defaults to 220 for pilots or 0 for fresh runs')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--fresh',action='store_true',help='recompute GNN per arm, include first JIT in timings')
    ap.add_argument('--save',action='store_true',help='append and resume fresh runs in one CSV')
    ap.add_argument('--details',action='store_true',help='print pilot results per layout')
    args = ap.parse_args()
    if args.workers<1 or len(set(args.arms))!=len(args.arms):
        ap.error('use positive workers and distinct arms')
    if args.save and not args.fresh:
        ap.error('--save is for --fresh runs')
    data = pipeline.validation_inputs()
    skip = (0 if args.fresh else 220) if args.skip is None else args.skip
    if skip<0 or args.layouts<1 or skip+args.layouts>500:
        ap.error('require a valid subset of 500 layouts')
    items = fb.sample(data,skip,args.layouts)
    if args.fresh:
        previous = {}
        for arm in args.arms:
            fresh(items,arm,args.workers,args.save,previous)
    else:
        rows = pilots(items,args.arms,args.workers,args.details)
        report_pilot(items,rows,args.arms)


if __name__=='__main__':
    main()

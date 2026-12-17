"""Fixed-atom neighborhood experiments on the Focus K5 search. No file output by default.

  python -B scripts/run_k5_vns_blocks.py --skip 100 --layouts 10 --arms focus block order both merge --workers 4
  python -B scripts/run_k5_vns_blocks.py --special --arms focus block both merge --workers 4
  python -B scripts/run_k5_vns_blocks.py --skip 110 --layouts 30 --arms focus block order both merge --workers 4
  python -B scripts/run_k5_vns_blocks.py --layouts 500 --arms block both merge --workers 24 --fresh --save

block replaces M3 with transfers and unequal exchanges. order changes feasible
descent visits only. both combines those changes. merge also targets jobs
that can share one setup after reassignment. Each keeps the original
shake cycle, K5 batches, cycle-local deduplication and TCP acceptance.
Feasible local descent in order, both and merge tries M4,M5,M6,M1,M2,M3,
M4,M5,M6. For failed schedules it uses M1 through M6. Only reporting reads HGA results.
Warm pilot timings cover search only. Fresh runs include the original GNN
initializer and each worker's first JIT. Final diagnostics run after timing.
Repeat --save to resume the completed (layout_id, variant) pairs in one CSV.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import sys
import time

sys.dont_write_bytecode = True
import run_k5_vns_feedback as fb
from run_k5_vns_feedback import g, pipeline, v, STEPS, EPS
import numpy as np
from numba import njit

BLOCK = 1
ORDER = 2
MERGE = 4
ARMS = {'focus': 0, 'block': BLOCK, 'order': ORDER, 'both': BLOCK | ORDER, 'merge': BLOCK | ORDER | MERGE}
PRIORITY = (4, 5, 6, 1, 2, 3, 4, 5, 6)


@njit
def _part(node, size, left, starts, stops, lookup):
    """Transfer one end using existing cuts, retaining the complementary run."""
    lo, hi = starts[node], stops[node]
    if left:
        return lookup[lo, lo+size], lookup[lo+size, hi]
    return lookup[hi-size, hi], lookup[lo, hi-size]


@njit
def _draw(route, dst, eligible, starts, stops, lookup, proc):
    # Pick a compatible source block. A proper subrun keeps the setup/post
    # costs of the residual job. A whole block carries its original jobs.
    n = len(route)
    for _ in range(12):
        i = np.random.randint(n)
        node = route[i]
        span = stops[node] - starts[node]
        if span>1 and np.random.random()<.6:
            moved, rest = _part(node, np.random.randint(1,span), np.random.randint(2), starts,stops,lookup)
            if eligible[moved,dst]:
                return i, 1, moved, rest, proc[node]-proc[rest], proc[moved]
        width = np.random.randint(1,min(n-i,3)+1)
        if width>=n:
            continue
        valid = True
        amount = 0.
        for j in range(i,i+width):
            if not eligible[route[j],dst]:
                valid = False
                break
            amount += proc[route[j]]
        if valid:
            return i, width, -1, -1, amount, amount
    return -1, 0, -1, -1, 0., 0.


@njit
def _partner(route, dst, after_give, after_receive, eligible, starts, stops, lookup, proc, keep):
    # Estimate the paired load after the exchange, using the last TCP
    # completion (or oriented cost during recovery). Compare descriptors only.
    # The zero-width option is a one-way transfer. No TCP calls here.
    n = len(route)
    bi, bw, bm, br = 0, 0, -1, -1
    best = max(after_give,after_receive)
    shift = np.random.randint(n)
    for k in range(n):
        i = (shift+k)%n
        if i==keep:
            continue
        node = route[i]
        amount = 0.
        for j in range(i, min(i+3,n)):
            if j==keep or not eligible[route[j],dst]:
                break
            amount += proc[route[j]]
            value = max(after_give+amount, after_receive-amount)
            if value<best:
                best = value
                bi, bw, bm, br = i,j-i+1,-1,-1
        # Among available cuts, return a prefix or suffix of a long job.
        for size in range(1, stops[node]-starts[node]):
            for side in range(2):
                piece, rest = _part(node,size,side,starts,stops,lookup)
                if eligible[piece,dst]:
                    value = max(after_give+proc[piece],after_receive-proc[node]+proc[rest])
                    if value<best:
                        best = value
                        bi,bw,bm,br = i,1,piece,rest
    return bi,bw,bm,br


@njit
def _remove(row, signs, i, width, part, rest):
    if part>=0:
        leftover = row.copy()
        leftover[i] = rest
        return leftover, signs.copy(), np.array([part],np.int64), signs[i:i+1]
    return (np.concatenate((row[:i],row[i+width:])),
            np.concatenate((signs[:i],signs[i+width:])),
            row[i:i+width], signs[i:i+width])


@njit
def _exchange(source, geo, finish):
    eligible, starts, stops, lookup, travel, proc, _, _ = geo
    routes,bits = source[0],source[1]
    r = np.argmax(finish) if np.random.random()<.8 else np.random.randint(4)
    s = (r+1+np.random.randint(3))%4
    if not len(routes[r]) or not len(routes[s]):
        return False,routes,bits
    i,width,node,remain,debit,credit = _draw(routes[r],s,eligible,starts,stops,lookup,proc)
    if i<0:
        return False,routes,bits
    j,count,other,residue = _partner(routes[s],r,finish[r]-debit,finish[s]+credit,
                                    eligible,starts,stops,lookup,proc,-1)
    a,da,u,du = _remove(routes[r],bits[r],i,width,node,remain)
    b,db,z,dz = _remove(routes[s],bits[s],j,count,other,residue)
    rs,ds = list(routes),list(bits)
    # Marginal travel at both insertion gaps is cheaper than building a
    # full spanning tree here. Both orientations are considered.
    if count:
        rs[r],ds[r] = fb._insert(a,da,z,dz,travel,True)
    else:
        rs[r],ds[r] = a,da
    rs[s],ds[s] = fb._insert(b,db,u,du,travel,True)
    rs,ds = v._merge_fixed_arrays(rs,ds,starts,stops,lookup)
    for robot in (r,s):
        for job in rs[robot]:
            if not eligible[job,robot]:
                return False,routes,bits
    return True,rs,ds


@njit
def _join(source, geo, finish):
    # Merge two neighboring jobs on one parent. Give a different block
    # back to the donor, taking the saved setup and post time into account.
    eligible, starts, stops, lookup, travel, proc, _, _ = geo
    routes,bits = source[0],source[1]
    owner = np.empty(lookup.shape[0],np.int64)
    index = np.empty(lookup.shape[0],np.int64)
    for r in range(4):
        for i in range(len(routes[r])):
            job = routes[r][i]
            for k in range(starts[job],stops[job]):
                owner[k] = r
                index[k] = i
    # Uniform sampling of a legal boundary and direction. Check both
    # directions because robot eligibility can differ across a parent.
    choices = 0
    donor,receiver,drop,keep,merged = -1,-1,-1,-1,-1
    for k in range(1,len(owner)):
        if owner[k]==owner[k-1] or lookup[k-1,k+1]<0:
            continue
        left = routes[owner[k-1]][index[k-1]]
        right = routes[owner[k]][index[k]]
        union = lookup[starts[left],stops[right]]
        for t in range(2):
            a,b = k-t,k-1+t
            r,s = owner[a],owner[b]
            if union<0 or not eligible[union,s] or len(routes[r])<2:
                continue
            choices += 1
            if np.random.randint(choices)==0:
                donor,receiver,drop,keep,merged = r,s,index[a],index[b],union
    if not choices:
        return False,routes,bits
    r,s = donor,receiver
    before = routes[s][keep]
    j,count,other,residue = _partner(routes[s],r,finish[r]-proc[routes[r][drop]],
                                    finish[s]+proc[merged]-proc[before],
                                    eligible,starts,stops,lookup,proc,keep)
    union_route = routes[s].copy()
    union_route[keep] = merged
    a,da,_,_ = _remove(routes[r],bits[r],drop,1,-1,-1)
    b,db,z,dz = _remove(union_route,bits[s],j,count,other,residue)
    rs,ds = list(routes),list(bits)
    if count:
        rs[r],ds[r] = fb._insert(a,da,z,dz,travel,True)
    else:
        rs[r],ds[r] = a,da
    rs[s],ds[s] = b,db
    rs,ds = v._merge_fixed_arrays(rs,ds,starts,stops,lookup)
    for robot in (r,s):
        for job in rs[robot]:
            if not eligible[job,robot]:
                return False,routes,bits
    return True,rs,ds


@njit
def _novel(source,op,geo,seen,widths,slot,mode,finish,waiting):
    if op!=3 or not (mode & BLOCK):
        return fb._novel(source,op,geo,seen,widths,slot,14,finish,waiting)
    for trial in range(8):
        if (mode & MERGE) and trial<2 and np.random.random()<.5:
            valid,rs,ds = _join(source,geo,finish)
        else:
            valid,rs,ds = _exchange(source,geo,finish)
        if valid and v._remember_candidate(rs,ds,seen,widths,slot):
            return True,rs,ds
    return False,source[0],source[1]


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
    code = np.empty(1,np.int64)
    stats = np.zeros((6,8))
    curve = np.zeros((len(steps),3))
    n, calls, shake, cursor, pos, idle = 0,0,0,1,0,0
    neighbor = -1
    while n<rounds:
        perturb = neighbor<0
        if perturb:
            v._remember_candidate(best[0],best[1],seen,widths,0)
            cursor = 1
        source = best if perturb else local
        priority = (mode & ORDER)!=0 and source[3]==0 and not perturb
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
        for j in range(min(5,rounds-n)):
            ok, nr, nd = _novel(source,op,geo,seen,widths,cursor,mode,finish,waiting)
            if not ok:
                break
            cursor += 1
            count += 1
            n += 1
            test = fb._proxy(nr,nd,source,geo,waiting,op==4 or (op==3 and (mode & BLOCK)!=0))
            if test<rank:
                rs,ds,rank = nr,nd,test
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
            trial = v._dispatch(rs,ds,geo[6],geo[5],geo[7],code)
            calls += 1
            status = trial[3]
            stats[op-1,status if 0<=status<=2 else 3] += 1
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
            elif candidate_score>score:
                stats[op-1,6] += 1
                local,score,neighbor = trial,candidate_score,0
            else:
                neighbor += 1
        if neighbor==(len(PRIORITY) if priority else 6) or n==rounds:
            if v._score(best[2],best[3],best[4],best[0])<score:
                best,shake = local,0
            else:
                shake = (shake+1)%6
            neighbor = -1
    return best,stats,curve,n


def run(workspace, initial, arm, steps):
    started = time.perf_counter()
    w = workspace.numeric
    workspace.validate(initial.routes,initial.bits)
    geo = (w.eligible,w.fixed_starts,w.fixed_stops,w.fixed_lookup,w.travel,w.processing,w.points,w.parameters)
    initial_tuple = (initial.routes,initial.bits,initial.value,initial.native_code,initial.operations,initial.completion)
    best,stats,curve,n = _search(initial_tuple,geo,pipeline.SEED,ARMS[arm],np.asarray(steps,dtype=np.int64))
    seconds = time.perf_counter()-started
    calls = int(stats[:,:4].sum())
    if (n!=steps[-1] or 5*calls+int(stats[:,7].sum())!=n or int(curve[-1,1])!=calls
        or abs(initial.value-best[2]-stats[:,4].sum())>EPS or abs(curve[-1,0]-best[2])>EPS):
        raise ValueError('budget or gain mismatch')
    workspace.validate(best[0],best[1])
    curve[:,2] -= started
    curve[-1,2] = seconds
    return best, stats, curve


def archived_focus():
    return {r['layout_id']:r for r in pipeline.read_csv(fb.CSV_PATH) if r['variant']=='focus'}


def pilot(item, raw, arms, steps, offset):
    ws,init = fb._start(item,raw)
    out = {}
    for arm in arms[offset:]+arms[:offset]:
        best,stats,curve = run(ws,init,arm,steps)
        verify = ws.evaluate(best[0],best[1])
        if not verify.feasible or abs(verify.value-best[2])>EPS:
            raise ValueError('TCP replay failed: '+item['name'])
        if arm=='focus' and steps[-1]==20000:
            if (abs(float(raw['final_cmax_s'])-best[2])>EPS or int(raw['vns_calls'])!=int(curve[-1,1])
                or [b.tolist() for b in best[1]]!=json.loads(raw['final_directions'])
                or [[ws.numeric.ids[i] for i in row] for row in best[0]]!=json.loads(raw['final_routes'])):
                raise ValueError('Focus control differs: '+item['name'])
        out[arm] = dict(curve=curve.tolist(),stats=stats.tolist(),jobs=sum(map(len,best[0])),
                        load=float(max(verify.loads)))
    return dict(layout=item['name'],init=init.value,focus=float(raw['final_cmax_s']),arms=out)


def pilots(items,arms,workers,details=False):
    old = archived_focus()
    start = time.perf_counter()
    ws,initial = fb._start(items[0],old[items[0]['name']])
    run(ws,initial,arms[0],(100,))
    print('warm',round(time.perf_counter()-start,1),flush=True)
    records = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(pilot,x,old[x['name']],arms,STEPS,i%len(arms)) for i,x in enumerate(items)]
        for f in as_completed(futures):
            r = f.result()
            records[r['layout']] = r
            if details:
                print(json.dumps(r,separators=(',',':')),flush=True)
            elif len(records)%5==0 or len(records)==len(items):
                print(f'{len(records)}/{len(items)} elapsed={time.perf_counter()-start:.1f}s',flush=True)
    print('pilot wall',round(time.perf_counter()-start,1),flush=True)
    return [records[x['name']] for x in items]

CSV_PATH = g.CSV_PATH.with_name('vns_k5_blocks_20000_validation.csv')
FIELDS = (*fb.FIELDS, 'first_in_worker','initial_mst_lb_s','final_mst_lb_s',
          'final_peak_processing_s','final_move_increment_s','final_wait_increment_s','final_jobs')
METHOD = 'GNN-VNS-K5-blocks'
STAT_NAMES = fb.STAT_NAMES


def _mst_bound(w,routes):
    """Relax directions, waits and interference for each fixed set of jobs.

    The actual path connects all jobs. Its travel is at least the spanning
    tree weight with optimistic endpoint distances. Used for diagnosis only.
    """
    bound = 0.
    for jobs in routes:
        if not len(jobs):
            continue
        cost = float(w.processing[jobs].sum())
        edges = w.travel[jobs[:,None],jobs[None,:]].min(axis=(2,3))
        used = np.zeros(len(jobs),dtype=bool)
        dist = edges[0].copy()
        used[0] = True
        for _ in range(1,len(jobs)):
            dist[used] = np.inf
            j = int(dist.argmin())
            cost += float(dist[j])
            used[j] = True
            dist = np.minimum(dist,edges[j])
        bound = max(bound,cost)
    return bound


def _final_fields(w,initial,best):
    loads = np.array([w.processing[path].sum() for path in best[0]])
    travel = np.array([ops[ops[:,8]==0,0].sum() for ops in best[4]])
    processing,without_wait = float(loads.max()),float((loads+travel).max())
    return dict(initial_mst_lb_s=_mst_bound(w,initial.routes), final_mst_lb_s=_mst_bound(w,best[0]),
                final_peak_processing_s=processing, final_move_increment_s=without_wait-processing,
                final_wait_increment_s=float(best[2])-without_wait, final_jobs=sum(map(len,best[0])))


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
    best,stats,curve = run(ws,init,arm,STEPS)
    if best[3] != 0 or not math.isfinite(best[2]):
        raise ValueError('invalid final solution '+item['name'])
    ids = ws.numeric.ids
    base = ready-started
    trace = [dict(rounds=0,cmax_s=init.value,vns_calls=0,vns_s=0.,total_s=base)]
    for step,(value,calls,elapsed) in zip(STEPS,curve,strict=True):
        trace.append(dict(rounds=step,cmax_s=float(value),vns_calls=int(calls),
                          vns_s=float(elapsed),total_s=base+float(elapsed)))
    row = dict(layout_id=item['name'],geometry_seed=item['geometry_seed'],atomic_task_count=item['atoms'],
               variant=arm,seed=pipeline.SEED,rounds=STEPS[-1],evaluation_policy=pipeline.SCOPE.reference_scheduler_policy_id,
               workspace_s=prepared-started,initialization_s=ready-prepared,initial_status=init.status.value,
               initial_cmax_s=init.value,final_status=v.ScheduleStatus.FEASIBLE.value,final_cmax_s=float(best[2]),
               routes=[[ids[q] for q in route] for route in init.routes],directions=[b.tolist() for b in init.bits],
               final_routes=[[ids[q] for q in route] for route in best[0]],final_directions=[b.tolist() for b in best[1]],
               convergence=trace,search_method=METHOD,candidates_per_tcp=5,tcp_evaluation_limit=STEPS[-1]//5,
               screened_candidates=STEPS[-1],discarded_candidates=int(stats[:,7].sum()),
               operator_stats=stats.tolist(),first_in_worker=int(_first),**meta,
               **g.decomposition(init),**_final_fields(ws.numeric,init,best))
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
            raise ValueError('incompatible previous block experiment')
        if raw['variant']!=arm or key not in by_id:
            continue
        if (int(raw['geometry_seed'])!=by_id[key]['geometry_seed'] or int(raw['atomic_task_count'])!=by_id[key]['atoms']
            or not math.isfinite(float(raw['final_cmax_s'])) or key in done):
            raise ValueError('check saved row '+key)
        done[key]=raw
    return done


# Size-spaced diagnostic cases among the earlier Focus runs with a gap
# above 50 seconds and a processing + spanning-tree bound above HGA.
# These zero-based positions are for reporting and --special only.
SPECIAL = (181, 302, 413, 184, 195, 356, 477, 388, 359, 439)
EXPLORE = range(100,110)
CHECK = range(110,140)


def references(items):
    history = {k:float(r['final_cmax_s']) for k,r in archived_focus().items()}
    out = {'focus':history}
    for name,other in g.archived_scores(items,'final_cmax_s',compare_vns6=True):
        if name in ('HGA-Revised-K5','balanced-VNS-6-K5-20000'):
            out[name] = other
    return out


def compare(scores,refs):
    return {name:g.paired(scores,other) for name,other in refs.items() if other}


def report_fresh(items,done,arm,previous):
    refs = references(items)
    refs.update(previous)
    scores = {k:float(row['final_cmax_s']) for k,row in done.items()}
    groups = {'all':list(scores)}
    if len(done)==500:
        old_pilots = set(range(60,100))
        used = set(EXPLORE) | set(CHECK) | set(SPECIAL)
        groups['outside_pilots'] = [x['name'] for i,x in enumerate(items) if i not in old_pilots | used]
        groups['special'] = [items[i]['name'] for i in SPECIAL]
    for group,keys in groups.items():
        avg = {k:float(np.mean([float(done[key][k]) for key in keys]))
               for k in ('initial_cmax_s','final_cmax_s','vns_calls','vns_s','total_s')}
        subset = {k:scores[k] for k in keys}
        print(json.dumps(dict(arm=arm,subset=group,layouts=len(keys),means=avg,
                              versus=compare(subset,refs)),allow_nan=False),flush=True)
    return scores


def fresh(items,arm,workers,save,previous):
    done = resume(items,arm) if save else {}
    pending = [(item,arm) for item in items if item['name'] not in done]
    env = pipeline.base.resource_info(workers)
    env.update(workers=min(len(pending),pipeline.base.worker_count(env)),
               timing='Includes workspace, full GNN and search with first JIT per worker. Excludes model load.',
               nearest_backend='numba' if g.HAVE_SCIPY_BLAS else 'numpy',operator_columns=STAT_NAMES,
               arm=arm,round_unit='valid_candidate')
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
            versus=compare(scores,refs)),allow_nan=False),flush=True)
        refs[arm] = scores


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arms',nargs='+',choices=ARMS,default=['focus','block','order','both','merge'])
    ap.add_argument('--layouts',type=int,default=10)
    ap.add_argument('--skip',type=int,default=0,help='offset in Focus size-stratified order')
    ap.add_argument('--special',action='store_true',help='use the 10 selected allocation cases instead of skip/layouts')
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
    if args.special:
        ordered = fb.sample(data,0,500)
        items = [ordered[i] for i in SPECIAL]
    else:
        if args.skip<0 or args.layouts<1 or args.skip+args.layouts>500:
            ap.error('require a valid subset of 500 layouts')
        items = fb.sample(data,args.skip,args.layouts)
    if args.fresh:
        previous = {}
        for arm in args.arms:
            fresh(items,arm,args.workers,args.save,previous)
    else:
        rows = pilots(items,args.arms,args.workers,args.details)
        report_pilot(items,rows,args.arms)


if __name__=='__main__':
    main()

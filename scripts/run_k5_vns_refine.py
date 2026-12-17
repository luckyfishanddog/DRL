"""Controlled 20k-candidate trials based on Both, using the native S3a scheduler.

  python -B scripts/run_k5_vns_refine.py --skip 140 --layouts 10 --arms both m1 m2 pair select full --workers 4
  python -B scripts/run_k5_vns_refine.py --skip 150 --layouts 30 --arms both m1 m2 pair full kick --workers 4
  python -B scripts/run_k5_vns_refine.py --layouts 500 --arms m1 m2 pair full kick --workers 24 --fresh --save

Both is the previous control. Each flag changes only its named neighborhood.
M1 and M2 keep their original shaking proposals. In descent M1 can change
route endpoints or recover a blocked prefix. M2 exchanges one job for one
or two independently inserted jobs. Select allows a load-compensated
sibling merge in one slot of a feasible M3 batch. Full combines all three.
Kick restricts that optional merge to M3 perturbation batches on top of Pair.
All candidates use the original fixed atoms. S3a alone decides acceptance.
Only the reporting code uses previous scores. Without --fresh, pilot runs
replay the saved GNN start. Without --save no result files are written.
Repeat the same --fresh --save command to resume a partially completed CSV.
The 500-layout report also shows the 370 layouts outside all three pilot
series. These remain validation layouts, not a separate test set.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import sys
import time

sys.dont_write_bytecode = True
import run_k5_vns_blocks as base
from run_k5_vns_blocks import fb, g, pipeline, v, STEPS, EPS, PRIORITY
import numpy as np
from numba import njit

M1, M2, SELECT, SHAKE_ONLY = 1, 2, 4, 8
ARMS = {'both': 0, 'm1': M1, 'm2': M2, 'pair': M1 | M2, 'select': SELECT,
        'full': M1 | M2 | SELECT, 'kick': M1 | M2 | SELECT | SHAKE_ONLY}


@njit
def _blocked(source):
    """Pick a robot and the first job without a committed POST operation."""
    chosen, pos, count = -1, 0, 0
    for r in range(4):
        if len(source[0][r]) < 2:
            continue
        i = 0
        for row in source[4][r]:
            i += int(row[8] == 3.)
        if i < len(source[0][r]):
            count += 1
            if np.random.randint(count) == 0:
                chosen, pos = r, i
    return chosen, pos


@njit
def _relocate(source, geo, finish):
    # M4 in Both always retains the first job. A reversal from the free
    # end can remove a long incoming edge without a new connecting edge.
    routes, bits = source[0], source[1]
    travel = geo[4]
    if source[3] == 0:
        r = np.argmax(finish) if np.random.random() < .75 else np.random.randint(4)
        if len(routes[r]) < 2:
            return False, routes, bits
        i = np.random.randint(1,len(routes[r]))
    else:
        r, i = _blocked(source)
        if r < 0:
            return False, routes, bits
    path, signs = routes[r], bits[r]
    n = len(path)
    rs, ds = list(routes), list(bits)
    a, b = path.copy(), signs.copy()
    if source[3] == 0 and np.random.random() < .6:
        for k in range(i+1):
            a[k], b[k] = path[i-k], 1-signs[i-k]
    else:
        # Delay the first blocked job or move another start to the front.
        if source[3] == 0:
            if np.random.randint(2):
                i, j = 0, i
            else:
                j = 0
        else:
            if i > 0 and np.random.random() < .3:
                i -= 1
            j = np.random.randint(n-1)
            j += int(j >= i)
        step = 1 if j > i else -1
        for k in range(i,j,step):
            a[k], b[k] = path[k+step], signs[k+step]
        a[j], b[j] = path[i], signs[i] ^ np.random.randint(2)
    if np.random.random() < .5:
        fb._directions(a,b,travel)
    rs[r], ds[r] = a,b
    return True, rs, ds


@njit
def _compensate(source, geo, finish):
    # Balance a single job against nonconsecutive return jobs. Sampling
    # the first job preserves variation. Only descriptors are scored here.
    eligible, starts, stops, lookup, travel, proc, _, _ = geo
    routes, bits = source[0], source[1]
    if source[3] != 0 and np.random.random() < .7:
        r, i = _blocked(source)
        if r < 0:
            return False, routes, bits
    else:
        late = np.argmax(finish)
        r = late if np.random.random() < .55 else np.random.randint(4)
        if len(routes[r]) < 2:
            return False, routes, bits
        i = np.random.randint(len(routes[r]))
    node = routes[r][i]
    # Whole jobs are frequently eligible on only one rail.
    s = (r+1+np.random.randint(3))%4
    if not eligible[node,s]:
        s = r ^ 1
    if not eligible[node,s] or len(routes[s]) < 3:
        return False, routes, bits
    target = proc[node] - .5*(finish[r]-finish[s])
    path = routes[s]
    pos, extra, best = -1, -1, np.inf
    offset = np.random.randint(len(path))
    for x in range(len(path)):
        j = (offset+x)%len(path)
        u = path[j]
        if not eligible[u,r]:
            continue
        delta = abs(target-proc[u])
        if delta < best:
            pos, extra, best = j, -1, delta
        if proc[u] >= target:
            continue
        for k in range(j+2,len(path)):
            z = path[k]
            if eligible[z,r]:
                delta = abs(target-proc[u]-proc[z])
                if delta < best:
                    pos, extra, best = j, k, delta
    if pos < 0:
        return False, routes, bits
    a,da,u,du = base._remove(routes[r],bits[r],i,1,-1,-1)
    b,db = path,bits[s]
    if extra >= 0:
        b,db,z,dz = base._remove(b,db,extra,1,-1,-1)
        a,da = fb._insert(a,da,z,dz,travel,True)
    b,db,z,dz = base._remove(b,db,pos,1,-1,-1)
    rs, ds = list(routes), list(bits)
    rs[r],ds[r] = fb._insert(a,da,z,dz,travel,True)
    rs[s],ds[s] = fb._insert(b,db,u,du,travel,True)
    rs,ds = v._merge_fixed_arrays(rs,ds,starts,stops,lookup)
    for robot in (r,s):
        for job in rs[robot]:
            if not eligible[job,robot]:
                return False,routes,bits
    return True,rs,ds


@njit
def _conditional_join(source, geo, finish):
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
    j,count,other,residue = base._partner(routes[s],r,finish[r]-proc[routes[r][drop]],
                                    finish[s]+proc[merged]-proc[before],
                                    eligible,starts,stops,lookup,proc,keep)
    # Count preparation savings after the return, including a potential
    # new setup at a split. Reject a poor descriptor before generating a plan.
    saved = proc[routes[r][drop]] + proc[before] - proc[merged]
    give, receive = finish[r]-proc[routes[r][drop]], finish[s]+proc[merged]-proc[before]
    if other >= 0:
        saved -= proc[other]+proc[residue]-proc[routes[s][j]]
        give += proc[other]
        receive += proc[residue]-proc[routes[s][j]]
    else:
        for idx in range(j,j+count):
            give += proc[routes[s][idx]]
            receive -= proc[routes[s][idx]]
    if saved <= EPS or max(give,receive) > max(finish[r],finish[s])+EPS:
        return False,routes,bits
    union_route = routes[s].copy()
    union_route[keep] = merged
    a,da,_,_ = base._remove(routes[r],bits[r],drop,1,-1,-1)
    b,db,z,dz = base._remove(union_route,bits[s],j,count,other,residue)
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
def _rail_crossing(left, dl, right, dr, geo):
    """Cheap nominal same-rail test at piecewise-linear motion breakpoints.

    The route clocks include MOVE, SETUP, WELD and POST with no WAIT.
    This is only a ranking feature, never an infeasibility decision.
    """
    if not len(left) or not len(right):
        return False
    travel, proc, points, params = geo[4],geo[5],geo[6],geo[7]
    x = points[left[0],dl[0],0]
    y = points[right[0],dr[0],0]
    i, j, clock = 1, 1, 0.
    end_x, end_y = 0.,0.
    next_x, next_y = x,y
    while True:
        if x+params[3] > y+params[5]:
            return True
        if end_x <= clock:
            if i >= 4*len(left):
                return False
            k,kind = i//4,i%4
            u,d = left[k],dl[k]
            if kind == 0:
                end_x += travel[left[k-1],u,dl[k-1],d]
                next_x = points[u,d,0]
            elif kind == 2:
                end_x += proc[u]-params[1]-params[2]
                next_x = points[u,1-d,0]
            else:
                end_x += params[1] if kind == 1 else params[2]
            i += 1
        if end_y <= clock:
            if j >= 4*len(right):
                return False
            k,kind = j//4,j%4
            u,d = right[k],dr[k]
            if kind == 0:
                end_y += travel[right[k-1],u,dr[k-1],d]
                next_y = points[u,d,0]
            elif kind == 2:
                end_y += proc[u]-params[1]-params[2]
                next_y = points[u,1-d,0]
            else:
                end_y += params[1] if kind == 1 else params[2]
            j += 1
        end = min(end_x,end_y)
        x = next_x if end_x <= end else x+(next_x-x)*(end-clock)/(end_x-clock)
        y = next_y if end_y <= end else y+(next_y-y)*(end-clock)/(end_y-clock)
        clock = end


@njit
def _novel(source,op,geo,seen,widths,slot,mode,finish,waiting,perturb,index):
    guided = not perturb and ((op==1 and mode & M1) or (op==2 and mode & M2))
    allow_join = (op==3 and mode & SELECT and source[3]==0 and index==0
                  and (perturb or not (mode & SHAKE_ONLY)))
    if guided or allow_join:
        for _ in range(4):
            if op==1:
                ok,rs,ds = _relocate(source,geo,finish)
            elif op==2:
                ok,rs,ds = _compensate(source,geo,finish)
            else:
                ok,rs,ds = _conditional_join(source,geo,finish)
            if ok and v._remember_candidate(rs,ds,seen,widths,slot):
                return True,rs,ds,True
    ok,rs,ds = base._novel(source,op,geo,seen,widths,slot,base.BLOCK|base.ORDER,finish,waiting)
    return ok,rs,ds,False


@njit
def _rank(rs,ds,source,geo,waiting,op,modified):
    illegal,peak,total = fb._proxy(rs,ds,source,geo,waiting,op==4 or op==3 or modified)
    if modified and not illegal:
        # A spatial crossing may be recoverable by a wait, so give it a
        # finite cost scaled by one setup, without calling the dispatcher.
        for r in (0,2):
            if _rail_crossing(rs[r],ds[r],rs[r+1],ds[r+1],geo):
                peak += geo[7][1]
    return illegal,peak,total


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
        for j in range(min(5,rounds-n)):
            ok,nr,nd,changed = _novel(source,op,geo,seen,widths,cursor,mode,finish,waiting,perturb,j)
            if not ok:
                break
            cursor += 1
            count += 1
            n += 1
            if changed:
                modified[op-1,0] += 1
            test = _rank(nr,nd,source,geo,waiting,op,changed)
            if test<rank:
                rs,ds,rank,selected = nr,nd,test,changed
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
            elif candidate_score>score:
                stats[op-1,6] += 1
                local,score,neighbor = trial,candidate_score,0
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
    return best,stats,curve,n,phase,modified,shakes,join_cycles


def run(workspace, initial, arm, steps):
    started = time.perf_counter()
    w = workspace.numeric
    workspace.validate(initial.routes,initial.bits)
    geo = (w.eligible,w.fixed_starts,w.fixed_stops,w.fixed_lookup,w.travel,w.processing,w.points,w.parameters)
    initial_tuple = (initial.routes,initial.bits,initial.value,initial.native_code,initial.operations,initial.completion)
    result = _search(initial_tuple,geo,pipeline.SEED,ARMS[arm],np.asarray(steps,dtype=np.int64))
    best,stats,curve,n,phase,modified,shakes,join_cycles = result
    seconds = time.perf_counter()-started
    calls = int(stats[:,:4].sum())
    if (n!=steps[-1] or 5*calls+int(stats[:,7].sum())!=n or int(curve[-1,1])!=calls
        or abs(initial.value-best[2]-stats[:,4].sum())>EPS or abs(curve[-1,0]-best[2])>EPS):
        raise ValueError('budget or gain mismatch')
    workspace.validate(best[0],best[1])
    curve[:,2] -= started
    curve[-1,2] = seconds
    return best,stats,curve,dict(phase=phase.tolist(),modified=modified.tolist(),
                                 shakes=shakes.tolist(),join_cycles=join_cycles.tolist())


def archived_both():
    return {r['layout_id']:r for r in pipeline.read_csv(base.CSV_PATH) if r['variant']=='both'}


def pilot(item, raw, arms, steps, offset):
    ws,init = fb._start(item,raw)
    out = {}
    for arm in arms[offset:]+arms[:offset]:
        best,stats,curve,extra = run(ws,init,arm,steps)
        verify = ws.evaluate(best[0],best[1])
        if not verify.feasible or abs(verify.value-best[2])>EPS:
            raise ValueError('TCP replay failed: '+item['name'])
        if arm=='both' and steps[-1]==20000:
            if (abs(float(raw['final_cmax_s'])-best[2])>EPS or int(raw['vns_calls'])!=int(curve[-1,1])
                or [b.tolist() for b in best[1]]!=json.loads(raw['final_directions'])
                or [[ws.numeric.ids[i] for i in row] for row in best[0]]!=json.loads(raw['final_routes'])):
                raise ValueError('Both control differs: '+item['name'])
        out[arm] = dict(curve=curve.tolist(),stats=stats.tolist(),extra=extra,jobs=sum(map(len,best[0])),
                        load=float(max(verify.loads)))
    return dict(layout=item['name'],init=init.value,both=float(raw['final_cmax_s']),arms=out)


def pilots(items,arms,workers,details=False):
    old = archived_both()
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

CSV_PATH = base.CSV_PATH.with_name('vns_k5_refine_20000_validation.csv')
FIELDS = (*base.FIELDS, 'detail_stats')
METHOD = 'GNN-VNS-K5-refine'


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
            raise ValueError('incompatible previous refine experiment')
        if raw['variant']!=arm or key not in by_id:
            continue
        if (int(raw['geometry_seed'])!=by_id[key]['geometry_seed'] or int(raw['atomic_task_count'])!=by_id[key]['atoms']
            or not math.isfinite(float(raw['final_cmax_s'])) or key in done):
            raise ValueError('check saved row '+key)
        done[key]=raw
    return done


def references(items):
    history = {k:float(r['final_cmax_s']) for k,r in archived_both().items()}
    out = {'archive-both':history}
    for name,other in g.archived_scores(items,'final_cmax_s',compare_vns6=True):
        if name in ('HGA-Revised-K5','WAG'):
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
        # Stratified offsets 60..99 (Focus), 100..139 and SPECIAL (Blocks),
        # 140..149 (exploration) and 150..179 (paired follow-up).
        used = set(range(60,180)) | set(base.SPECIAL)
        groups['outside_pilots'] = [x['name'] for i,x in enumerate(items) if i not in used]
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
               nearest_backend='numba' if g.HAVE_SCIPY_BLAS else 'numpy',operator_columns=base.STAT_NAMES,
               arm=arm,round_unit='valid_candidate',
               phase_order=['shake','descent','recovery'],phase_columns=base.STAT_NAMES[:6],
               modified_columns=['generated','selected','feasible','deadlock','gain_s','records'],
               shake_columns=['started','improved','gain_s'])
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
    ap.add_argument('--arms',nargs='+',choices=ARMS,default=['both','pair','select','full'])
    ap.add_argument('--layouts',type=int,default=10)
    ap.add_argument('--skip',type=int,default=None,help='stratified offset, defaults to 140 for pilots or 0 for fresh runs')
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
    skip = (0 if args.fresh else 140) if args.skip is None else args.skip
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

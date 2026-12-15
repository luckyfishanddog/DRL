"""Independent K5 pilot. Default mode uses archived GNN starts, prints only.

  python -B scripts/run_k5_vns_feedback.py --skip 60 --layouts 10 --workers 4 --arms original screen moves joint
  python -B scripts/run_k5_vns_feedback.py --skip 60 --layouts 10 --workers 4 --arms m4 focus
  python -B scripts/run_k5_vns_feedback.py --skip 70 --layouts 30 --workers 4 --arms original moves focus
  python -B scripts/run_k5_vns_feedback.py --layouts 500 --workers 24 --arms moves focus --fresh --save

original reproduces VNS-6-K5. screen favors legal starts, adds prefix waits
and breaks peak ties by total cost. moves replaces M5 and M6 with guided
reinsertion and load-matched exchange. joint combines moves and screen.
m4 uses moves and limits screen to M4. focus adds targeted M4 reversals
with a 50% chance of reoptimizing the directions after each reversal.
All six arms retain the same perturbation, first-improvement and TCP scoring.
Pilot times are warm search-only times. Fresh times include initialization
and each process's first compilation, as in the original validation CSV.
The 500-layout report also prints the 460 layouts outside the two pilots
(zero-based stratified positions 60 through 99). Each fresh arm runs in
its own worker pool. One CSV is resumed by (layout_id, variant).

The fresh mode runs the original GNN initializer. Historical outcomes are never
used by the optimizer. All moves are on the same fixed atoms and one dispatch is
made per complete set of five different proposals. S3a alone determines Cmax.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.dont_write_bytecode = True
import run_k5_gnn_balanced_routes as g
from run_k5_gnn_balanced_routes import pipeline
from mrta_search import traditional_vns as v
from mrta_baselines.hga import _oriented_heads_legal
import numpy as np
from numba import njit

ARMS = {'original': 0, 'screen': 1, 'moves': 2, 'joint': 3, 'm4': 6, 'focus': 14}
STEPS = (1000, 5000, 10000, 15000, 20000)
EPS = 1.e-7


@njit
def _insert(route, bits, jobs, turns, travel, keep_first):
    # Cheapest connecting arcs for a small chain and its reversed traversal.
    n = len(route)
    cost = np.inf
    gap, flip = 0, False
    for j in range(1 if keep_first and n else 0, n+1):
        delta = 0.
        if 0 < j < n:
            delta -= travel[route[j-1],route[j],bits[j-1],bits[j]]
        for rev in range(2):
            a, b = (len(jobs)-1, 0) if rev else (0, len(jobs)-1)
            value = delta
            if j:
                value += travel[route[j-1],jobs[a],bits[j-1],turns[a]^rev]
            if j<n:
                value += travel[jobs[b],route[j],turns[b]^rev,bits[j]]
            if value < cost:
                cost, gap, flip = value, j, rev == 1
    use = jobs[::-1] if flip else jobs
    signs = 1-turns[::-1] if flip else turns
    return (np.concatenate((route[:gap], use, route[gap:])),
            np.concatenate((bits[:gap], signs, bits[gap:])))


@njit
def _splice(rs, ds, r, i, width, nodes, dirs, travel, keep_first):
    rest = np.concatenate((rs[r][:i], rs[r][i+width:]))
    remaining = np.concatenate((ds[r][:i], ds[r][i+width:]))
    rs[r], ds[r] = _insert(rest, remaining, nodes, dirs, travel, keep_first)


@njit
def _directions(route, bits, travel):
    """Two-state shortest path for an order with the first direction fixed."""
    back = np.empty((len(route),2),np.int64)
    costs = np.full(2,np.inf)
    costs[bits[0]] = 0.
    for i in range(1,len(route)):
        p,q = costs[0],costs[1]
        for b in range(2):
            x = p+travel[route[i-1],route[i],0,b]
            y = q+travel[route[i-1],route[i],1,b]
            back[i,b] = int(y<x)
            costs[b] = min(x,y)
    bits[-1] = int(costs[1]<costs[0])
    for i in range(len(route)-1,0,-1):
        bits[i-1] = back[i,bits[i]]


@njit
def _guided(source, op, geo, finish, waiting):
    eligible, starts, stops, lookup, travel, proc, points, params = geo
    routes, bits = source[0], source[1]
    r = np.argmax(finish) if np.random.random()<.75 else np.random.randint(4)
    n = len(routes[r])
    if n < 2:
        return False, routes, bits
    rs, ds = list(routes), list(bits)
    if op == 4:
        # Direct the reversal at the finishing robot or a long incoming arc.
        i = np.random.randint(1,n)
        j = np.random.randint(1,n)
        if np.random.random()<.6:
            maximum = -1.
            for _ in range(4):
                k = np.random.randint(1,n)
                node = routes[r][k]
                delta = travel[routes[r][k-1],node,bits[r][k-1],bits[r][k]]+waiting[node]
                if delta>maximum:
                    maximum,i = delta,k
            j = np.random.randint(i,n)
        left,right = min(i,j),max(i,j)
        rs[r],ds[r] = routes[r].copy(),bits[r].copy()
        for k in range(left,right+1):
            rs[r][k] = routes[r][right+left-k]
            ds[r][k] = 1-bits[r][right+left-k]
        if np.random.random()<.5:
            _directions(rs[r],ds[r],travel)
        return True,rs,ds
    if op == 5:
        # Reinsert a short chain near a wait, a long approach or a random job.
        i = np.random.randint(n)
        if np.random.random()<.65:
            worst = -1.
            for k in range(4):
                j = np.random.randint(1,n)
                node = routes[r][j]
                penalty = waiting[node] + travel[routes[r][j-1], node, bits[r][j-1], bits[r][j]]
                if penalty > worst:
                    i, worst = j, penalty
        width = min(1+np.random.randint(3), n-i)
        _splice(rs,ds,r,i,width,routes[r][i:i+width],bits[r][i:i+width],travel, np.random.random()<.7)
        return True, rs, ds
    # Exchange compatible jobs near the desired load transfer. Choose both
    # insertion gaps and orientations anew, avoiding either first position.
    s = (r+1+np.random.randint(3))%4
    if len(routes[s])<2:
        return False, routes, bits
    i, j, error = -1, -1, np.inf
    target = (finish[r]-finish[s])*.5
    for _ in range(12):
        a, b = np.random.randint(1,n), np.random.randint(1,len(routes[s]))
        u, z = routes[r][a], routes[s][b]
        if eligible[u,s] and eligible[z,r]:
            diff = abs(proc[u]-proc[z]-target)
            if diff < error:
                i, j, error = a,b,diff
    if i < 0:
        return False, routes, bits
    _splice(rs,ds,r,i,1,routes[s][j:j+1],bits[s][j:j+1],travel,True)
    _splice(rs,ds,s,j,1,routes[r][i:i+1],bits[r][i:i+1],travel,True)
    rs, ds = v._merge_fixed_arrays(rs,ds,starts,stops,lookup)
    for k in range(4):
        for job in rs[k]:
            if not eligible[job,k]:
                return False,routes,bits
    return True,rs,ds


@njit
def _feedback(source, travel, proc, waiting):
    waiting[:] = 0.
    finish = np.empty(4)
    for r in range(4):
        if source[3] == 0:
            finish[r] = source[5][r]
        else:
            finish[r] = v._oriented_route_cost(source[0][r],source[1][r],travel,proc)
        for row in source[4][r]:
            if row[8] == 4:
                waiting[int(row[7])] += row[0]
    return finish


@njit
def _proxy(rs,ds,source,geo,waiting,screen):
    travel,proc,points,params = geo[4],geo[5],geo[6],geo[7]
    illegal = 0
    peak = total = 0.
    if screen and not _oriented_heads_legal(rs,ds,points,params):
        illegal = 1
    for r in range(4):
        cost = v._oriented_route_cost(rs[r],ds[r],travel,proc)
        if screen:
            # Retain known waits only on the unchanged directed prefix.
            # Future interactions are uncertain. Use total cost to split ties.
            for i in range(min(len(rs[r]),len(source[0][r]))):
                node = rs[r][i]
                if node!=source[0][r][i] or ds[r][i]!=source[1][r][i]:
                    break
                cost += waiting[node]
            total += cost
        peak = max(peak,cost)
    return illegal, peak, total


@njit
def _novel(source,op,geo,seen,widths,slot,mode,finish,waiting):
    if not (mode & 2) or (op < 5 and not (op==4 and (mode & 8))):
        return v._novel_move(source[0],source[1],op,geo[0],geo[1],geo[2],geo[3],seen,widths,slot)
    for _ in range(8):
        valid, rs, ds = _guided(source,op,geo,finish,waiting)
        if valid and v._remember_candidate(rs,ds,seen,widths,slot):
            return True, rs, ds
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
        op = 1 + (shake if perturb else neighbor)
        source = best if perturb else local
        if cursor+5>len(widths):
            larger = np.empty((2*len(widths),seen.shape[1]),np.int64)
            lengths = np.empty(2*len(widths),np.int64)
            larger[:cursor],lengths[:cursor] = seen[:cursor],widths[:cursor]
            seen,widths = larger,lengths
        finish = _feedback(source,geo[4],geo[5],waiting) if mode else source[5]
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
            test = _proxy(nr,nd,source,geo,waiting,(mode & 1)!=0 or (op==4 and (mode & 4)!=0))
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
        if neighbor==6 or n==rounds:
            if v._score(best[2],best[3],best[4],best[0])<score:
                best,shake = local,0
            else:
                shake = (shake+1)%6
            neighbor = -1
    return best,stats,curve,n

def sample(items, skip, count):
    ordered = sorted(items,key=lambda x:(x['atoms'],x['name']))
    rng = np.random.default_rng(20261215)
    strata = [rng.permutation(np.arange(j,j+50)) for j in range(0,500,50)]
    return [ordered[strata[i%10][i//10]] for i in range(skip, skip+count)]


def _start(item, raw):
    workspace = g.FixedWorkspace(item['taskset'],pipeline.CONFIG)
    rs = [np.array([workspace.index[node] for node in row],dtype=np.int64) for row in json.loads(raw['routes'])]
    ds = [np.array(row,dtype=np.int64) for row in json.loads(raw['directions'])]
    state = workspace.evaluate(rs,ds)
    if (not state.feasible or abs(state.value-float(raw['initial_cmax_s']))>EPS
        or int(raw['geometry_seed'])!=item['geometry_seed'] or int(raw['seed'])!=pipeline.SEED
        or raw['evaluation_policy']!=pipeline.SCOPE.reference_scheduler_policy_id):
        raise ValueError('GNN start mismatch '+item['name'])
    return workspace,state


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


def pilot(item, raw, arms, steps, offset):
    ws,init = _start(item, raw)
    out = {}
    for arm in arms[offset:]+arms[:offset]:
        best,stats,curve = run(ws, init, arm, steps)
        verify = ws.evaluate(best[0],best[1])
        if not verify.feasible or abs(verify.value-best[2])>EPS:
            raise ValueError('independent TCP verification failed')
        if arm=='original' and steps[-1]==20000:
            if (abs(float(raw['final_cmax_s'])-best[2])>EPS or int(raw['vns_calls'])!=int(curve[-1,1])
                or [b.tolist() for b in best[1]]!=json.loads(raw['final_directions'])
                or [[ws.numeric.ids[i] for i in row] for row in best[0]]!=json.loads(raw['final_routes'])):
                raise ValueError('control differs from archive '+item['name'])
        out[arm] = dict(curve=curve.tolist(),stats=stats.tolist())
    return dict(layout=item['name'],init=init.value,old20=float(raw['final_cmax_s']),arms=out)


def pilots(items,arms,steps,workers,details=True):
    old = {r['layout_id']:r for r in pipeline.read_csv(g.K5_PREVIOUS_PATH)}
    start = time.perf_counter()
    # Unreported warmup. No extra dispatches count towards any measured run.
    ws,initial = _start(items[0],old[items[0]['name']])
    run(ws,initial,arms[0],(100,))
    print('warm',round(time.perf_counter()-start,1),flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(pilot,x,old[x['name']],arms,steps,i%len(arms)) for i,x in enumerate(items)]
        for f in as_completed(futures):
            r = f.result()
            rows.append(r)
            if details:
                print(json.dumps(r,separators=(',',':')),flush=True)
            elif len(rows)%10==0 or len(rows)==len(items):
                print(f'{len(rows)}/{len(items)} elapsed={time.perf_counter()-start:.1f}s',flush=True)
    print('pilot wall',round(time.perf_counter()-start,1),flush=True)
    return rows


CSV_PATH = g.CSV_PATH.with_name('vns_k5_feedback_20000_validation.csv')
FIELDS = (*g.K5_FIELDS, 'operator_stats')
METHOD = 'GNN-VNS-K5-feedback'
STAT_NAMES = ('feasible','initial_conflict','deadlock','numeric_failure','gain_s','records','accepted','discarded')


def fresh_worker(job):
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
               operator_stats=stats.tolist(),**meta,**g.decomposition(init))
    row.update({k:trace[-1][k] for k in ('total_s','vns_s','vns_calls')})
    row.update(zip(g.K5_OUTCOMES,map(int,stats[:,:4].sum(axis=0)),strict=True))
    return row


def saved_record(row,env):
    record = dict(row,runtime_environment=env)
    for k in (*g.JSON_FIELDS,'operator_stats'):
        record[k] = pipeline.experiment.json_text(record[k])
    return record


def resume(items,arm):
    by_id = {x['name']:x for x in items}
    done = {}
    for raw in pipeline.read_csv(CSV_PATH):
        key = raw['layout_id']
        if (raw['search_method']!=METHOD or raw['variant'] not in ARMS or int(raw['seed'])!=pipeline.SEED
            or raw['evaluation_policy']!=pipeline.SCOPE.reference_scheduler_policy_id
            or int(raw['rounds'])!=STEPS[-1] or int(raw['candidates_per_tcp'])!=5):
            raise ValueError('incompatible archived feedback experiment')
        if raw['variant']!=arm or key not in by_id:
            continue
        if (int(raw['geometry_seed'])!=by_id[key]['geometry_seed'] or int(raw['atomic_task_count'])!=by_id[key]['atoms']
            or not math.isfinite(float(raw['final_cmax_s'])) or key in done):
            raise ValueError('check saved row '+key)
        done[key]=raw
    return done


def report_fresh(items,done,subset='all',previous=None):
    scores = {k:float(row['final_cmax_s']) for k,row in done.items()}
    comparisons = {}
    for label,other in g.archived_scores(items,'final_cmax_s',compare_vns6=True):
        if other:
            comparisons[label] = g.paired(scores,other)
    if g.K5_PATH.exists():
        long = {r['layout_id']:float(r['final_cmax_s']) for r in pipeline.read_csv(g.K5_PATH)
                if r['variant']=='full' and int(r['rounds'])==200000 and int(r['seed'])==pipeline.SEED and r['final_cmax_s']}
        comparisons['balanced-VNS-6-K5-200000'] = g.paired(scores,long)
    averages = {k:float(np.mean([float(r[k]) for r in done.values()]))
                for k in ('initial_cmax_s','final_cmax_s','vns_calls','vns_s','total_s')}
    if previous:
        comparisons[previous[0]] = g.paired(scores,previous[1])
    print(json.dumps(dict(arm=next(iter(done.values()))['variant'],subset=subset,layouts=len(scores),
                          means=averages,versus=comparisons),
                     allow_nan=False),flush=True)


def fresh(items,arm,workers,save,previous=None):
    done = resume(items,arm) if save else {}
    pending = [(item,arm) for item in items if item['name'] not in done]
    env = pipeline.base.resource_info(workers)
    env.update(workers=min(len(pending),pipeline.base.worker_count(env)),
               timing='Includes workspace, original full GNN initializer and VNS with first JIT per worker. Excludes model load.',
               nearest_backend='numba' if g.HAVE_SCIPY_BLAS else 'numpy',operator_columns=STAT_NAMES,
               arm=arm,round_unit='valid_candidate')
    print('fresh',arm,'layouts',len(items),'workers',env['workers'],'resumed',len(done),
          'CSV',str(CSV_PATH) if save else 'OFF',flush=True)
    start = time.perf_counter()

    def collect(row):
        if save:
            pipeline.experiment.append_row(CSV_PATH.stem,saved_record(row,env),directory=CSV_PATH.parent,fieldnames=FIELDS)
        done[row['layout_id']] = row
        if len(done)%10==0 or len(done)==len(items) or len(done)==1:
            print(f"{len(done)}/{len(items)} elapsed={time.perf_counter()-start:.1f}s",flush=True)

    pipeline._run_assignment_jobs(pending,set(),workers,g.start_worker,fresh_worker,collect)
    report_fresh(items,done,previous=previous)
    if len(done)==500:
        remaining = items[:60]+items[100:]
        report_fresh(remaining,{x['name']:done[x['name']] for x in remaining},'outside_pilots',previous)
    return arm,{k:float(row['final_cmax_s']) for k,row in done.items()}


def report_pilot(rows,arms):
    old = {r['layout']:r['old20'] for r in rows}
    for arm in arms:
        trials = [r['arms'][arm] for r in rows]
        stats = np.asarray([a['stats'] for a in trials]).sum(axis=0)
        calls = stats[:,:4].sum()
        print(f"{arm} layouts={len(rows)} TCP feasibility={100*stats[:,0].sum()/calls:.2f}% "
              f"mean initial={np.mean([r['init'] for r in rows]):.3f} mean old20={np.mean(list(old.values())):.3f}")
        for index,step in enumerate(STEPS):
            scores = {r['layout']:r['arms'][arm]['curve'][index][0] for r in rows}
            times = np.asarray([a['curve'][index] for a in trials])
            print(json.dumps(dict(arm=arm,candidates=step,mean_cmax_s=float(times[:,0].mean()),
                mean_calls=float(times[:,1].mean()),mean_search_s=float(times[:,2].mean()),
                versus_original_20000=g.paired(scores,old))),flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arms',nargs='+',choices=ARMS,default=['original','focus'])
    ap.add_argument('--layouts',type=int,default=10)
    ap.add_argument('--skip',type=int,default=0,help='offset in reproducible size-stratified order')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--fresh',action='store_true',help='recompute GNN initialization per arm, include first JIT')
    ap.add_argument('--save',action='store_true',help='append and resume the single fresh validation CSV')
    ap.add_argument('--details',action='store_true',help='print per-layout pilot diagnostics')
    args = ap.parse_args()
    if args.skip<0 or args.layouts<1 or args.skip+args.layouts>500 or args.workers<1:
        ap.error('require a valid subset of the 500 layouts and positive workers')
    if len(set(args.arms))!=len(args.arms):
        ap.error('use distinct arms')
    if args.save and not args.fresh:
        ap.error('--save is only for --fresh validation')
    items = sample(pipeline.validation_inputs(),args.skip,args.layouts)
    if args.fresh:
        previous = None
        for arm in args.arms:
            previous = fresh(items,arm,args.workers,args.save,previous)
    else:
        rows = pilots(items,args.arms,STEPS,args.workers,args.details)
        report_pilot(rows,args.arms)


if __name__=='__main__':
    main()

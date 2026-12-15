"""Read-only VNS-6-K5 diagnostics from archived balanced GNN starts. Run from DRL.

  python -B scripts/diagnose_k5_vns_operators.py --layouts 50 --rounds 20000 --audit-rate .25 --workers 4
  python -B scripts/diagnose_k5_vns_operators.py --layouts 500 --probe-repeats 3 --workers 4
  python -B scripts/diagnose_k5_vns_operators.py --skip 50 --layouts 10 --rounds 200000 --audit-rate .10 --workers 3
  python -B scripts/diagnose_k5_vns_operators.py --layouts 10 --rounds 20000 --workers 1 --audit-rate 0 --time-batches

Replay uses the original shake and first-improvement descent, in the original
Numba RNG stream. The five genes are already in the search duplicate buffer.
Independent diagnostic dispatches cannot change the state or consume proposals.
Probes instead give every operator the same saved feasible states. No new files.

M1 relocates one job across robots. M2 and M3 exchange single jobs or pairs.
M4 reverses an oriented segment within one robot. M5 rejoins cross-robot
prefixes and tails with reversal. M6 swaps tails without reversing.
Acceptance counts only local comparisons under the original feasibility and
deadlock progress score. Direct gain is each new running record's reduction.
Cycle gain credits the entire net drop to the first shake, including recovery.
For stage summaries, a cycle is assigned to the stage where its shake began.
Only feasible schedules can win the Cmax audit. All ties within 1e-7 s win.
Uniform counts are expected counts under a random pick from the same five.
Proxy ties use exact equality, matching the first-minimum rule of K5. A
tie_miss means a different minimum-proxy candidate could beat the record.
On a strict_miss every candidate beating the record had a higher proxy.
One-step opportunities are conditional on the recorded state. They cannot be
added up to predict the final Cmax of a different search policy.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import sys
import time

sys.dont_write_bytecode = True
import run_hga_k2_0p5m_train as pipeline
import numpy as np
from numba import njit

from mrta_search import traditional_vns as v
from mrta_search.gnn_vns_br import FixedWorkspace

ROOT = pipeline.ROOT / 'experiments/gnn_init_vns_k5_balanced_routes'
EPS = 1.e-7
# One row per complete, actually dispatched five. SHAKER_GAIN credits the same
# drop to the initiating perturbation. It is not additive to direct DROP.
(END, OP, SHAKE, CODE, SRC, ACCEPT, DROP, SHAKER_GAIN, INCUMBENT, VALUE,
 LOCAL_VALUE, PICKED, TRUE) = range(13)
PROXY = TRUE + 5
WIDTH = PROXY + 5


@njit
def _audit_five(seen, widths, slot, selected, travel, points, processing, params, event):
    """Decode the exact five distinct candidates, reusing the selected result."""
    code = np.empty(1, np.int64)
    chosen, minimum, proxy_first = -1, math.inf, -1
    for j in range(5):
        packed = seen[slot+j, :widths[slot+j]]
        routes = [np.empty(0, np.int64) for _ in range(4)]
        bits = [np.empty(0, np.int64) for _ in range(4)]
        start, r, matches, peak = 0, 0, True, 0.
        for i in range(len(packed)):
            if packed[i] == -1:
                routes[r] = packed[start:i] // 2
                bits[r] = packed[start:i] % 2
                if not np.array_equal(routes[r], selected[0][r]) or not np.array_equal(bits[r], selected[1][r]):
                    matches = False
                peak = max(peak, v._oriented_route_cost(routes[r], bits[r], travel, processing))
                r += 1
                start = i + 1
        event[PROXY+j] = peak
        if peak < minimum:
            minimum, proxy_first = peak, j
        if matches:
            chosen = j
            result = selected
        else:
            result = v._dispatch(routes, bits, points, processing, params, code)
        event[TRUE+j] = result[2] if result[3] == 0 else math.inf
    if chosen < 0 or chosen != proxy_first:
        raise ValueError('recovered candidate does not match the K5 winner')
    event[PICKED] = chosen + 1


@njit(nogil=True)
def _replay(routes, bits, geo, seed, rounds, audit, repeats, time_batches):
    eligible, starts, stops, lookup, travel, processing, points, params = geo
    np.random.seed(seed)
    # With repeats > 0 each move is an independent probe from the same base.
    probes = repeats > 0
    events = np.zeros((6*repeats if probes else rounds//5, WIDTH))
    incomplete = np.zeros((6, 2), np.int64)
    seconds = np.zeros(6)
    seen = np.empty((256, lookup.shape[0] + 4), np.int64)
    widths = np.zeros(256, np.int64)
    code = np.empty(1, np.int64)
    native = points, processing, params, code
    outcomes = np.zeros(4, np.int64)
    empty_steps = np.empty(0, np.int64)
    empty_trace = np.empty(0)
    no_samples = np.empty((0, 2))
    best = v._dispatch(list(routes), list(bits), points, processing, params, code)
    if best[3] != 0:
        raise ValueError('expected a feasible archived start')
    local = best
    start_value = record = best[2]
    local_score = v._score(best[2], best[3], best[4], best[0])
    n, calls, shake, cursor, initiating, probe_id = 0, 0, 0, 1, 0, 0
    neighborhood, idle, cycle_start = -1, 0, 0
    while (probe_id < 6*repeats if probes else n < rounds):
        perturb = neighborhood < 0
        if perturb:
            if probes:
                shake = probe_id % 6
                np.random.seed((seed + 104729 * probe_id) % 4294967296)
                probe_id += 1
            cycle_start = n
            v._remember_candidate(best[0], best[1], seen, widths, 0)
            cursor = 1
        op = v.VNS6[shake if perturb else neighborhood]
        source = best if perturb else local
        available = 5 if probes else min(5, rounds-n)
        if cursor + available > len(widths):
            larger = np.empty((2 * len(widths), seen.shape[1]), np.int64)
            lengths = np.empty(2 * len(widths), np.int64)
            larger[:cursor] = seen[:cursor]
            lengths[:cursor] = widths[:cursor]
            seen, widths = larger, lengths
        move = eligible, starts, stops, lookup, seen, widths, travel, processing
        # Measure only the existing generation, five-way screen and dispatch,
        # including incomplete attempts. Exclude JIT, logging and shadow calls.
        started = v._wall_clock() if time_batches else 0.
        found, candidate, count, _ = v._evaluate_batch(
            source, op, move, native, cursor, available, 5, outcomes, n, calls,
            best, empty_steps, 0, empty_trace, no_samples)
        if time_batches:
            seconds[op-1] += v._wall_clock() - started
        slot = cursor
        cursor += count
        n += count
        if not found:
            incomplete[op-1, 0] += 1
            incomplete[op-1, 1] += count
            if perturb:
                if not probes:
                    shake = (shake + 1) % 6
                    idle = idle + 1 if cycle_start == n else 0
                    if idle == 6:
                        break
                continue
            neighborhood += 1
        else:
            event = events[calls]
            event[END], event[OP] = n, op
            event[SHAKE] = int(perturb and not probes)
            event[CODE], event[SRC] = candidate[3], source[3]
            event[INCUMBENT], event[LOCAL_VALUE] = record, source[2]
            event[VALUE] = candidate[2] if candidate[3] == 0 else math.inf
            if probes or audit[calls]:
                _audit_five(seen, widths, slot, candidate, travel, points, processing, params, event)
            if candidate[3] == 0 and candidate[2] < record:
                event[DROP] = record - candidate[2]
                if not probes:
                    record = candidate[2]
            calls += 1
            if probes:
                continue
            score = v._score(candidate[2], candidate[3], candidate[4], candidate[0])
            if perturb:
                initiating = calls-1
                local, local_score, neighborhood = candidate, score, 0
                idle = 0
            elif score > local_score:
                event[ACCEPT] = 1.
                local, local_score, neighborhood = candidate, score, 0
            else:
                neighborhood += 1
        if neighborhood == 6 or n == rounds:
            # The incumbent is feasible, so the production comparison is
            # equivalent to a strict feasible Cmax reduction here.
            if local_score > v._score(best[2], best[3], best[4], best[0]):
                events[initiating, SHAKER_GAIN] = best[2] - local[2]
                best, shake = local, 0
            else:
                shake = (shake+1) % 6
            neighborhood = -1
    return events[:calls].copy(), incomplete, start_value, best[0], best[1], best[2], seconds


def _job(item, snapshots, rounds, audit_rate, repeats, short_run, time_batches):
    workspace = FixedWorkspace(item['taskset'], pipeline.CONFIG)
    w = workspace.numeric
    geo = (w.eligible, w.fixed_starts, w.fixed_stops, w.fixed_lookup,
           w.travel, w.processing, w.points, w.parameters)
    outputs = {}
    for label, raw, prefix in snapshots:
        if (item['geometry_seed'] != int(raw['geometry_seed']) or item['atoms'] != int(raw['atomic_task_count'])
                or raw['evaluation_policy'] != pipeline.SCOPE.reference_scheduler_policy_id
                or raw['variant'] != 'full' or int(raw['candidates_per_tcp']) != 5):
            raise ValueError('archive inputs differ for '+item['name'])
        routes = [np.array([workspace.index[x] for x in row], dtype=np.int64)
                  for row in json.loads(raw[prefix+'routes'])]
        bits = [np.array(row, dtype=np.int64) for row in json.loads(raw[prefix+'directions'])]
        workspace.validate(routes, bits)
        seed = int(raw['seed'])
        # Sampling uses an independent Python-side stream, outside native VNS.
        rng = np.random.default_rng([item['geometry_seed'], seed, 47])
        mask = rng.random(0 if repeats else rounds//5) < audit_rate
        if repeats:
            seed = (item['geometry_seed'] + 7919) % (2**32)
        ev, incomplete, start, rs, ds, last, seconds = _replay(
            routes, bits, geo, seed, rounds, mask, repeats, time_batches)
        expected = float(raw['initial_cmax_s' if not prefix else 'final_cmax_s'])
        if abs(start - expected) > EPS:
            raise ValueError('initial schedule mismatch for '+item['name'])
        if not repeats:
            _verify(item['name'], raw, short_run, rounds, ev, incomplete, start, last, w.ids, rs, ds)
        outputs[label] = (ev, incomplete, seconds)
    return outputs


def _verify(name, raw, short_run, rounds, ev, incomplete, start, last, ids, routes, bits):
    if (5*len(ev) + incomplete[:,1].sum() != rounds or abs(start-last-ev[:, DROP].sum()) > EPS
            or abs(start-last-ev[:, SHAKER_GAIN].sum()) > EPS):
        raise ValueError('budget or improvement accounting mismatch for '+name)
    gains = np.r_[0., np.cumsum(ev[:, DROP])]
    for p in json.loads(raw['convergence']):
        if p['rounds'] > rounds:
            break
        n = np.searchsorted(ev[:, END], p['rounds'], side='right')
        if n != p['vns_calls'] or abs(start-gains[n]-p['cmax_s']) > EPS:
            raise ValueError(f"{name}: divergence at {p['rounds']}")
    if rounds == 20000:
        raw = short_run
    if rounds == int(raw['rounds']):
        observed = np.bincount(ev[:,CODE].astype(int), minlength=5)
        expected = [int(raw['vns_'+key]) for key in pipeline.TCP_OUTCOMES]
        if (observed[:3].tolist() + [int(observed[3:].sum())] != expected
                or abs(last-float(raw['final_cmax_s'])) > EPS
                or [[ids[k] for k in route] for route in routes] != json.loads(raw['final_routes'])
                or [d.tolist() for d in bits] != json.loads(raw['final_directions'])):
            raise ValueError('final TCP result or genes mismatch for '+name)


def archive(rounds):
    path = ROOT / f'vns6_k5_{rounds}_validation.csv'
    rows = pipeline.read_csv(path)
    index = {r['layout_id']: r for r in rows if r['variant']=='full' and int(r['rounds'])==rounds
             and int(r['seed'])==pipeline.SEED}
    if len(index) != len(rows) or len(index) != 500:
        raise ValueError(f'expected 500 unique full runs in {path}')
    return index


def sample(items, count):
    # Ten equal-size strata by atom count. Smaller samples are nested.
    ordered = sorted(items, key=lambda x: (x['atoms'], x['name']))
    rng = np.random.default_rng(20261215)
    bins = [rng.permutation(np.arange(j, j+50)) for j in range(0,500,50)]
    return [ordered[bins[i % 10][i // 10]] for i in range(count)]


def summarize(ev, incomplete=None, *, probe=False):
    """Return sufficient statistics per operator. Counts use complete batches only."""
    out = {}
    def add(rows, **columns):
        labels = rows[:,OP].astype(np.int64)
        for name, x in columns.items():
            out[name] = np.bincount(labels, weights=x, minlength=7)[1:].tolist()

    if incomplete is not None:
        out['incomplete'], out['unbatched'] = incomplete.T.tolist()
    code = ev[:, CODE]
    source_ok = ev[:, SRC] == 0
    shake = ev[:, SHAKE] == 1
    local = ~shake if not probe else np.zeros(len(ev), dtype=bool)
    accepted = ev[:, ACCEPT] > 0
    add(ev, n=np.ones(len(ev)), feasible=code==0, conflict=code==1, dead=code==2, numeric=code>2,
        shake=shake, local=local, accepted=accepted, progress=accepted & (code!=0),
        rescue=accepted & ~source_ok & (code==0), local_better=accepted & source_ok,
        src_feasible=source_ok, feasible_from_feasible=source_ok & (code==0),
        dead_from_feasible=source_ok & (code==2), conflict_from_feasible=source_ok & (code==1),
        local_feasible_source=local & source_ok, shake_feasible=shake & (code==0),
        record=ev[:,DROP]>EPS, gain=ev[:,DROP], shake_record=shake&(ev[:,DROP]>EPS),
        successful_cycle=ev[:,SHAKER_GAIN]>EPS, cycle_gain=ev[:,SHAKER_GAIN],
        recovered_cycle=(ev[:,SHAKER_GAIN]>EPS)&(code!=0))
    # All five dispatches, using the chosen dispatch once. Failed routes are
    # infinite for ranking. All-infeasible groups have no true Cmax winner.
    a = ev[ev[:, PICKED]>0]
    chosen, actual = a[:, VALUE], a[:, TRUE:TRUE+5]
    assert np.array_equal(actual[np.arange(len(a)), a[:,PICKED].astype(int)-1],chosen)
    feasible = np.isfinite(chosen)
    count = np.isfinite(actual).sum(1)
    best = actual.min(1)
    good = count>0
    multi = count>=2
    wins = feasible & (chosen<=best+EPS)
    rank_loss = (actual<chosen[:,None]-EPS).sum(1)
    regret = np.zeros(len(a))
    regret[feasible] = chosen[feasible]-best[feasible]
    parent = a[:,LOCAL_VALUE]
    parent_ok = a[:, SRC]==0
    threshold = a[:,INCUMBENT]
    proxy = a[:,PROXY:PROXY+5]
    min_set = proxy == proxy.min(axis=1, keepdims=True)
    improving = actual<threshold[:,None]-EPS
    options = improving.sum(1)
    improvements = (actual<parent[:,None]-EPS).sum(1)*parent_ok
    selected_improves = (chosen<threshold-EPS)
    missed = (options>0) & ~selected_improves
    tied_improvement = (min_set & improving).any(1)
    selected_local = parent_ok & (chosen<parent-EPS)
    # Uniform choice is its exact conditional expectation over these five.
    add(a, audit=np.ones(len(a)), any_ok=good, picked_ok=feasible, hit=wins, multiple=multi,
        hit_multi=multi & wins, picked_multi=multi & feasible,
        uniform_hits=((actual<=best[:,None]+EPS).sum(1)*good)/5.,
        uniform_ok=count/5., rank_loss=rank_loss*feasible, regret_s=regret, missed_ok=good & ~feasible,
        missed_dead=good & (a[:,CODE]==2), missed_conflict=good & (a[:,CODE]==1),
        feasible_sources=parent_ok, any_from_ok=parent_ok & good, selected_from_ok=parent_ok & feasible,
        any_local=improvements>0, selected_local=selected_local, uniform_local=improvements/5.,
        any_record=options>0, selected_record=selected_improves, uniform_record=options/5.,
        proxy_tie=min_set.sum(1)>1, proxy_flat=min_set.all(1),
        tie_miss=missed & tied_improvement, strict_miss=missed & ~tied_improvement,
        tie_miss_bad=missed & tied_improvement & ~feasible,
        winner_record=wins & (options>0), lost_record_bad=(options>0)&~feasible,
        local_bad_miss=(improvements>0)&~feasible,
        audit_best_gain=np.maximum(threshold-best,0.), audit_gain=np.maximum(threshold-chosen,0.),
        any_record_ok=parent_ok & (options>0), selected_record_ok=parent_ok & selected_improves,
        audit_shake=a[:,SHAKE], audit_shake_any=(a[:,SHAKE]>0)&(options>0),
        audit_shake_selected=(a[:,SHAKE]>0)&selected_improves)
    return out


def combine(records):
    return {key:np.asarray([r[key] for r in records]).sum(0).tolist() for key in records[0]}


def report(label, records, as_json):
    counts = combine(records)
    positive = np.count_nonzero([np.greater(r['gain'],EPS) for r in records],axis=0)
    counts['layouts_improved'] = positive.tolist()
    if as_json:
        print(json.dumps(dict(group=label, layouts=len(records), counts=counts),
                         allow_nan=False, separators=(',',':')),flush=True)
        return
    print(f'\n{label}  layouts={len(records)}')
    probe = label in ('initial', 'after20k', 'after200k', 'probes_pooled')
    middle = '  completed%  gain_per_trial_s' if probe else '  local_n  accept%  records  gain_s  share%  cycle_s'
    print('op   TCP_n    feas%   dead%    head%' + middle +
          '   audit_n   any_ok%  hit|ok%   any_record  picked_record')
    for op in [*range(6),None]:
        r = {k:(v[op] if op is not None else sum(v)) for k,v in counts.items()}
        def pct(key, den='n'):
            return 100.*r[key]/r[den] if r[den] else math.nan
        name = f'M{op+1}' if op is not None else 'All'
        if probe:
            attempts = r['n'] + r['incomplete']
            detail = f" {100*r['n']/attempts:11.2f} {r['gain']/attempts:17.5f}"
        else:
            share = 100*r['gain']/sum(counts['gain']) if sum(counts['gain']) else math.nan
            detail = (f" {r['local']:8.0f} {pct('accepted','local'):8.2f} {r['record']:8.0f}"
                      f" {r['gain']:7.2f} {share:7.2f} {r['cycle_gain']:8.2f}")
        print(f"{name:3} {r['n']:7.0f} {pct('feasible'):7.2f} {pct('dead'):7.2f} {pct('conflict'):8.2f}"
              f"{detail} {r['audit']:9.0f} {pct('any_ok','audit'):9.2f}"
              f" {pct('hit','any_ok'):8.2f} {r['any_record']:12.0f} {r['selected_record']:14.0f}")
        if op is None:
            if r['audit']:
                print(f"Feasible selection {pct('picked_ok','audit'):.3f}% vs uniform {pct('uniform_ok','audit'):.3f}%. "
                      f"True best among groups with >=2 feasible {pct('hit_multi','multiple'):.3f}%. "
                      f"Improving an already feasible source {r['selected_local']:.0f}/{r['any_local']:.0f}. "
                      f"Record misses, tied vs strictly misranked {r['tie_miss']:.0f}/{r['strict_miss']:.0f}.",
                      flush=True)
    if 'batch_seconds' in counts:
        times = np.asarray(counts['batch_seconds'])
        print('Generation, screening and main dispatch time share by operator M1..M6 (%)',
              np.round(100. * times / times.sum(), 2), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--layouts', type=int, default=50)
    ap.add_argument('--skip', type=int, default=0, help='Offset in deterministic interleaved strata')
    ap.add_argument('--rounds', type=int, default=20000)
    ap.add_argument('--workers', type=int, default=4, help='Shared compiled kernel, one thread per active layout')
    ap.add_argument('--audit-rate', type=float, default=.25, help='Fraction of complete batches audited in replay')
    ap.add_argument('--probe-repeats', type=int, default=0,
                    help='Probe each operator this many times at each saved state instead of replaying')
    ap.add_argument('--time-batches', action='store_true',
                    help='Time each primary batch (use --workers 1 to reduce scheduling noise)')
    ap.add_argument('--json', action='store_true', help='Print raw aggregate statistics by operator M1..M6')
    args = ap.parse_args()
    if not (args.workers>0 and 0<args.layouts<=500-args.skip and args.skip>=0 and 0<=args.audit_rate<=1
            and args.probe_repeats>=0 and args.rounds in (1000,*range(5000,200001,5000))):
        ap.error('check sample size, rate and archived proposal checkpoints')
    short = archive(20000)
    long = archive(200000)
    items = sample(pipeline.validation_inputs(),args.layouts+args.skip)[args.skip:]
    def analyze(item):
        key = item['name']
        starts = [('initial',long[key],''),('after20k',short[key],'final_'),('after200k',long[key],'final_')] \
                 if args.probe_repeats else [('replay',long[key],'')]
        outputs = _job(item,starts,args.rounds,args.audit_rate,args.probe_repeats,short[key],args.time_batches)
        records = {}
        for name,(ev,miss,seconds) in outputs.items():
            records[name] = summarize(ev,miss,probe=bool(args.probe_repeats))
            if args.time_batches:
                records[name]['batch_seconds'] = seconds.tolist()
        if not args.probe_repeats and args.rounds>20000:
            ev = outputs['replay'][0]
            for a,b in [(0,20000),(20000,100000),(100000,200000)]:
                if a >= args.rounds:
                    break
                part = ev[(ev[:,END]>a) & (ev[:,END]<=b)]
                records[f'proposals_{a}_{min(b,args.rounds)}'] = summarize(part)
        return records

    started = time.perf_counter()
    print('READ-ONLY', vars(args), file=sys.stderr, flush=True)
    results = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(analyze,item):item['name'] for item in items}
        for future in as_completed(futures):
            name = futures[future]
            results[name] = future.result()
            if len(results)==1 or len(results)%10==0 or len(results)==len(items):
                print(f'{len(results)}/{len(items)}  {name}  {time.perf_counter()-started:.1f}s',
                      file=sys.stderr, flush=True)
    ordered = [results[item['name']] for item in items]
    for label in ordered[0]:
        report(label, [r[label] for r in ordered], args.json)
    if args.probe_repeats:
        report('probes_pooled', [combine(list(r.values())) for r in ordered], args.json)


if __name__ == '__main__':
    main()

"""Shared continuous TCP scheduling with S2-first and original-input S3a fallback.

The dynamic dispatcher and its safety predicates serve every formal caller,
including compiled HGA VND. Historical experimental entries are kept separate.

Numeric row: duration,x0,y0,x1,y1,start,end,node,kind. Kinds are
MOVE=0, SETUP=1, WELD=2, POST=3, WAIT=4. All times are continuous.
"""
from __future__ import annotations

import math
import time
import numpy as np
from numba import njit, objmode

from .scope import TCP_EVENT_POLICY_ID


def numeric_parameters(config, *, max_nodes=128, max_s2_seconds=.1):
    """Full model identity travels with numeric calls; six values mean legacy."""
    if config.tcp_constraints:
        if not 1 <= max_nodes <= 128 or max_s2_seconds <= 0. or not math.isfinite(max_s2_seconds):
            raise ValueError('invalid unified dispatch budget')
        return np.array([config.empty_speed, config.t_pre, config.t_post,
                         config.same_rail_sd, config.opposing_rail_dd,
                         config.numeric_epsilon, 2.0, float(max_nodes), max_s2_seconds])
    return np.array([config.empty_speed, config.t_pre, config.t_post,
                     config.interference_dx, config.interference_dy, config.numeric_epsilon])


@njit
def tcp_conflict(a, b, ra, rb, sd, dd, eps):
    if ra == rb:
        return False
    lo, hi = max(a[5], b[5]), min(a[6], b[6])
    if hi < lo:
        return False
    ax = (a[3]-a[1])/a[0] if a[0] else 0.0
    bx = (b[3]-b[1])/b[0] if b[0] else 0.0
    dx = a[1]+ax*(lo-a[5])-b[1]-bx*(lo-b[5])
    vx, span = ax-bx, hi-lo
    if ra//2 == rb//2:
        sign = 1.0 if ra % 2 == 0 else -1.0
        return max(sign*dx, sign*(dx+vx*span))+sd > eps
    limit = dd+eps
    if abs(vx) <= 1.e-15:
        if abs(dx) > limit:
            return False
        xlo, xhi = 0.0, span
    else:
        t0, t1 = (-limit-dx)/vx, (limit-dx)/vx
        xlo, xhi = max(0.0, min(t0, t1)), min(span, max(t0, t1))
        if xlo > xhi:
            return False
    ay = (a[4]-a[2])/a[0] if a[0] else 0.0
    by = (b[4]-b[2])/b[0] if b[0] else 0.0
    dy = a[2]+ay*(lo-a[5])-b[2]-by*(lo-b[5])
    y0, y1 = dy+(ay-by)*xlo, dy+(ay-by)*xhi
    minimum = 0.0 if y0*y1 <= 0.0 else min(abs(y0), abs(y1))
    return minimum < dd-eps


@njit
def tcp_forbidden(a, b, ra, rb, sd, dd, eps):
    """Project exact clipped (candidate elapsed, fixed elapsed) polygon."""
    vertices = np.empty((12, 2))
    scratch = np.empty((12, 2))
    vertices[0], vertices[1] = (0., 0.), (a[0], 0.)
    vertices[2], vertices[3] = (a[0], b[0]), (0., b[0])
    count = 4
    faces = np.empty((4, 3))
    same = ra//2 == rb//2
    sign = 1.0 if ra % 2 == 0 else -1.0
    for axis in range(1 if same else 2):
        va = (a[axis+3]-a[axis+1])/a[0] if a[0] else 0.
        vb = (b[axis+3]-b[axis+1])/b[0] if b[0] else 0.
        delta = a[axis+1]-b[axis+1]
        if same:
            faces[0] = (-sign*va, sign*vb, sign*delta+sd-eps)
        else:
            limit = dd+(eps if axis == 0 else -eps)
            faces[2*axis] = (va, -vb, limit-delta)
            faces[2*axis+1] = (-va, vb, limit+delta)
    for face in range(1 if same else 4):
        x, y, z = faces[face]
        written = 0
        for i in range(count):
            j = (i+1) % count
            u, v = vertices[i, 0], vertices[i, 1]
            w, q = vertices[j, 0], vertices[j, 1]
            f, g = x*u+y*v-z, x*w+y*q-z
            if f <= 0.:
                scratch[written] = (u, v)
                written += 1
            if (f <= 0.) != (g <= 0.):
                ratio = f/(f-g)
                scratch[written] = (u+ratio*(w-u), v+ratio*(q-v))
                written += 1
        count = written
        if count == 0:
            return np.inf, -np.inf
        vertices, scratch = scratch, vertices
    u, v = 0., 0.
    low, high = np.inf, -np.inf
    for i in range(count):
        u += vertices[i, 0]/count
        v += vertices[i, 1]/count
        s = b[5]+vertices[i, 1]-vertices[i, 0]
        low, high = min(low, s), max(high, s)
    axis = 0 if same else 1
    va = (a[axis+3]-a[axis+1])/a[0] if a[0] else 0.
    vb = (b[axis+3]-b[axis+1])/b[0] if b[0] else 0.
    delta = a[axis+1]-b[axis+1]+va*u-vb*v
    if (same and sign*delta+sd <= eps) or (not same and abs(delta) >= dd-eps):
        return np.inf, -np.inf
    return low, high


@njit(inline='always')
def _first_relevant(rows, count, ready):
    lo, hi = 0, count
    while lo < hi:
        mid = (lo+hi)//2
        if rows[mid, 6] < ready:
            lo = mid+1
        else:
            hi = mid
    return lo


@njit
def tcp_earliest_start(template, robot, ready, output, counts, sd, dd, eps,
                       witness=None, not_before=-np.inf):
    candidate = template.copy()
    start = ready
    if not_before > start:
        start = not_before
    # A jump passes the complete forbidden interval of at least one fixed
    # operation. The finite timeline therefore needs no arbitrary retry cap.
    while True:
        candidate[5], candidate[6] = start, start+template[0]
        furthest = start
        blocked = False
        for other in range(4):
            if other == robot:
                continue
            j = _first_relevant(output[other], counts[other], start)
            while j < counts[other] and output[other, j, 5] <= candidate[6]:
                fixed = output[other, j]
                if tcp_conflict(candidate, fixed, robot, other, sd, dd, eps):
                    if witness is not None:
                        witness[0], witness[1] = candidate, fixed
                        witness[2, 0:3] = (float(other), float(j), 0.)
                    blocked = True
                    low, high = tcp_forbidden(template, fixed, robot, other, sd, dd, eps)
                    if high < start or not math.isfinite(high):
                        return np.inf
                    furthest = max(furthest, high)
                j += 1
        if not blocked:
            break
        advanced = max(np.nextafter(furthest, np.inf), furthest+eps*max(1., abs(furthest)))
        if not math.isfinite(advanced) or advanced <= start:
            return np.inf
        start = advanced
    if start > ready:
        waiting = template.copy()
        waiting[0], waiting[5], waiting[6] = start-ready, ready, start
        waiting[3], waiting[4] = waiting[1], waiting[2]
        for other in range(4):
            if other == robot:
                continue
            j = _first_relevant(output[other], counts[other], ready)
            while j < counts[other] and output[other, j, 5] <= start:
                if tcp_conflict(waiting, output[other, j], robot, other, sd, dd, eps):
                    if witness is not None:
                        witness[0], witness[1] = waiting, output[other, j]
                        witness[0, 8] = 4.
                        witness[2, 0:3] = (float(other), float(j), 1.)
                    return np.inf
                j += 1
    return start


@njit
def tcp_dispatch_templates(templates, parameters):
    sd, dd, eps = parameters[3], parameters[4], parameters[5]
    maximum, pending = 0, 0
    for row in templates:
        maximum = max(maximum, len(row))
        pending += len(row)
    output = np.empty((4, 2*maximum+1, 9))
    counts, next_index = np.zeros(4, np.int64), np.zeros(4, np.int64)
    completion = np.zeros(4)
    operations = [np.empty((0, 9)) for _ in range(4)]
    initial = np.zeros((4, 9))
    for r in range(4):
        if len(templates[r]):
            initial[r, 1:3] = templates[r][0, 1:3]
            initial[r, 3:5] = initial[r, 1:3]
    for r in range(4):
        for s in range(r+1, 4):
            if len(templates[r]) and len(templates[s]) and tcp_conflict(initial[r], initial[s], r, s, sd, dd, eps):
                return np.inf, operations, completion, 1
    suffix = np.zeros((4, maximum+1))
    for r in range(4):
        for k in range(len(templates[r])-1, -1, -1):
            suffix[r, k] = suffix[r, k+1]+(templates[r][k, 0] if templates[r][k, 8] in (1., 2., 3.) else 0.)
    starts, dirty = np.full(4, np.inf), np.ones(4, np.bool_)
    while pending:
        selected = -1
        best = (np.inf, 0., 0., 4)
        for r in range(4):
            k = next_index[r]
            if k == len(templates[r]):
                continue
            if dirty[r]:
                starts[r] = tcp_earliest_start(templates[r][k], r, completion[r], output, counts, sd, dd, eps)
                dirty[r] = False
            priority = (starts[r], -suffix[r, k], -completion[r], r)
            if math.isfinite(starts[r]) and priority < best:
                selected, best = r, priority
        if selected < 0:
            for r in range(4):
                operations[r] = output[r, :counts[r]].copy()
            return np.inf, operations, completion, 2
        r, begin = selected, starts[selected]
        k, first_added = next_index[r], counts[r]
        if begin > completion[r]:
            wait = templates[r][k].copy()
            wait[0], wait[5], wait[6], wait[8] = begin-completion[r], completion[r], begin, 4.
            wait[3], wait[4] = wait[1], wait[2]
            output[r, counts[r]] = wait
            counts[r] += 1
        row = templates[r][k].copy()
        row[5], row[6] = begin, begin+row[0]
        output[r, counts[r]] = row
        counts[r] += 1
        next_index[r] += 1
        completion[r] = row[6]
        dirty[r] = True
        pending -= 1
        # Exact candidate reuse: adding constraints cannot create an earlier
        # safe start. Recompute whenever a new operation intersects the cached
        # candidate OR its stationary pre-operation WAIT. Includes all robots.
        for s in range(4):
            if s == r or dirty[s] or not math.isfinite(starts[s]) or next_index[s] == len(templates[s]):
                continue
            candidate = templates[s][next_index[s]].copy()
            candidate[5], candidate[6] = starts[s], starts[s]+candidate[0]
            waiting = candidate.copy()
            waiting[0], waiting[5], waiting[6] = starts[s]-completion[s], completion[s], starts[s]
            waiting[3], waiting[4] = waiting[1], waiting[2]
            for j in range(first_added, counts[r]):
                if (tcp_conflict(candidate, output[r, j], s, r, sd, dd, eps)
                        or (starts[s] > completion[s] and tcp_conflict(waiting, output[r, j], s, r, sd, dd, eps))):
                    dirty[s] = True
                    break
    for r in range(4):
        operations[r] = output[r, :counts[r]].copy()
    return max(completion), operations, completion, 0


@njit
def tcp_dispatch_templates_backtrack(templates, parameters, max_nodes=64):
    """Diagnostic DFS over operation submission order, with greedy rollouts.

    A search node is one greedy rollout from the root or an alternative decision
    until completion/deadlock. Straight greedy operation commits are not extra
    search nodes. This keeps the 64-branch budget meaningful for routes with
    hundreds of operations. No delayed-start/posture/direction search is added.

    Codes: 0 feasible, 1 initial TCP conflict, 2 all submission-order branches
    exhausted, 3 BACKTRACK_LIMIT. Code 2 is not a physical infeasibility proof.
    Returns the same numeric timeline plus code and rollout-node count.
    """
    if max_nodes < 1 or max_nodes > 64:
        raise ValueError('diagnostic rollout-node budget must be in [1,64]')
    sd,dd,eps=parameters[3],parameters[4],parameters[5]
    maximum,total=0,0
    for row in templates:
        maximum=max(maximum,len(row))
        total+=len(row)
    output=np.empty((4,2*maximum+1,9))
    counts,next_index=np.zeros(4,np.int64),np.zeros(4,np.int64)
    completion=np.zeros(4)
    operations=[np.empty((0,9)) for _ in range(4)]
    initial=np.zeros((4,9))
    for r in range(4):
        if len(templates[r]):
            initial[r,1:3]=templates[r][0,1:3]
            initial[r,3:5]=initial[r,1:3]
    for r in range(4):
        for s in range(r+1,4):
            if len(templates[r]) and len(templates[s]) and tcp_conflict(initial[r],initial[s],r,s,sd,dd,eps):
                return np.inf,operations,completion,1,0
    suffix=np.zeros((4,maximum+1))
    for r in range(4):
        for k in range(len(templates[r])-1,-1,-1):
            suffix[r,k]=suffix[r,k+1]+(templates[r][k,0] if templates[r][k,8] in (1.,2.,3.) else 0.)
    # Stack stores only four-robot cursors and unused choices. The timeline is
    # restored by truncating counts; no copied tree of full schedules is kept.
    saved_counts=np.empty((max(1,total),4),np.int64)
    saved_index=np.empty((max(1,total),4),np.int64)
    saved_completion=np.empty((max(1,total),4))
    choices=np.empty((max(1,total),4),np.int64)
    choice_starts=np.empty((max(1,total),4))
    choice_count=np.zeros(max(1,total),np.int64)
    choice_next=np.zeros(max(1,total),np.int64)
    depth,nodes,committed=0,1,0
    while committed<total:
        robots=np.empty(4,np.int64)
        starts=np.empty(4)
        available=0
        for r in range(4):
            k=next_index[r]
            if k==len(templates[r]):
                continue
            start=tcp_earliest_start(templates[r][k],r,completion[r],output,counts,sd,dd,eps)
            if not math.isfinite(start):
                continue
            position=available
            priority=(start,-suffix[r,k],-completion[r],r)
            while position:
                s=robots[position-1]
                old=(starts[position-1],-suffix[s,next_index[s]],-completion[s],s)
                if old<=priority:
                    break
                robots[position],starts[position]=s,starts[position-1]
                position-=1
            robots[position],starts[position]=r,start
            available+=1
        if available:
            if available>1:
                saved_counts[depth]=counts
                saved_index[depth]=next_index
                saved_completion[depth]=completion
                choices[depth,:available]=robots[:available]
                choice_starts[depth,:available]=starts[:available]
                choice_count[depth],choice_next[depth]=available,1
                depth+=1
            selected,begin=robots[0],starts[0]
        else:
            while depth and choice_next[depth-1]>=choice_count[depth-1]:
                depth-=1
            if not depth or nodes>=max_nodes:
                for r in range(4):
                    operations[r]=output[r,:counts[r]].copy()
                return np.inf,operations,completion,2 if not depth else 3,nodes
            frame=depth-1
            counts=saved_counts[frame].copy()
            next_index=saved_index[frame].copy()
            completion=saved_completion[frame].copy()
            committed=int(next_index.sum())
            option=choice_next[frame]
            selected,begin=choices[frame,option],choice_starts[frame,option]
            choice_next[frame]+=1
            nodes+=1
        r=selected
        k=next_index[r]
        # Same operation/WAIT commit semantics as the untouched greedy entry.
        if begin>completion[r]:
            wait=templates[r][k].copy()
            wait[0],wait[5],wait[6],wait[8]=begin-completion[r],completion[r],begin,4.
            wait[3],wait[4]=wait[1],wait[2]
            output[r,counts[r]]=wait
            counts[r]+=1
        row=templates[r][k].copy()
        row[5],row[6]=begin,begin+row[0]
        output[r,counts[r]]=row
        counts[r]+=1
        next_index[r]+=1
        completion[r]=row[6]
        committed+=1
    for r in range(4):
        operations[r]=output[r,:counts[r]].copy()
    return max(completion),operations,completion,0,nodes


@njit
def _route_directions(route, travel, first):
    bits = np.zeros(len(route), np.int64)
    if not len(route):
        return 0., bits
    back = np.zeros((len(route), 2), np.int64)
    costs = np.array([0. if first == 0 else np.inf, 0. if first == 1 else np.inf])
    ranks = np.array([0, 1], np.int64)
    for k in range(1, len(route)):
        updated, previous = np.empty(2), np.empty(2, np.int64)
        for bit in range(2):
            a, b = costs[0]+travel[route[k-1], route[k], 0, bit], costs[1]+travel[route[k-1], route[k], 1, bit]
            previous[bit] = 0 if a < b or (a == b and ranks[0] <= ranks[1]) else 1
            updated[bit] = min(a, b)
        back[k] = previous
        ranks = np.array([0, 1], np.int64) if ranks[previous[0]] <= ranks[previous[1]] else np.array([1, 0], np.int64)
        costs = updated
    last = 0 if costs[0] < costs[1] or (costs[0] == costs[1] and ranks[0] < ranks[1]) else 1
    value = costs[last]
    bits[-1] = last
    for k in range(len(route)-1, 0, -1):
        bits[k-1] = back[k, bits[k]]
    return value, bits


@njit
def tcp_select_directions(routes, travel, points, parameters):
    alternatives = [np.empty(0, np.int64) for _ in range(8)]
    costs = np.zeros((4, 2))
    for r in range(4):
        for bit in range(2):
            costs[r, bit], alternatives[2*r+bit] = _route_directions(routes[r], travel, bit)
    best, chosen = np.inf, 0
    for mask in range(16):
        valid, cost = True, 0.
        for r in range(4):
            bit = (mask >> (3-r)) & 1
            cost += costs[r, bit]
            if not len(routes[r]):
                continue
            a = points[routes[r][0], bit]
            for s in range(r+1, 4):
                if not len(routes[s]):
                    continue
                b = points[routes[s][0], (mask >> (3-s)) & 1]
                if r//2 == s//2:
                    if a[0]+parameters[3] > b[0]+parameters[5]:
                        valid = False
                elif abs(a[0]-b[0]) <= parameters[4]+parameters[5] and abs(a[1]-b[1]) < parameters[4]-parameters[5]:
                    valid = False
        if valid and cost < best:
            best, chosen = cost, mask
    return [alternatives[2*r+((chosen >> (3-r)) & 1)].copy() for r in range(4)]


@njit
def _templates(route, bits, points, processing, parameters):
    rows = np.zeros((4*len(route), 9))
    count, cursor = 0, 0.
    for k in range(len(route)):
        node, bit = route[k], bits[k]
        a, b = points[node, bit], points[node, 1-bit]
        if k:
            old = points[route[k-1], 1-bits[k-1]]
            duration = math.sqrt((old[0]-a[0])**2+(old[1]-a[1])**2)/parameters[0]
            rows[count] = (duration, old[0], old[1], a[0], a[1], cursor, cursor+duration, float(node), 0.)
            count += 1
            cursor += duration
        for kind in range(1, 4):
            duration = parameters[1] if kind == 1 else parameters[2] if kind == 3 else processing[node]-parameters[1]-parameters[2]
            begin = b if kind == 3 else a
            end = a if kind == 1 else b
            rows[count] = (duration, begin[0], begin[1], end[0], end[1], cursor, cursor+duration, float(node), float(kind))
            cursor += duration
            count += 1
    return rows[:count]


@njit
def tcp_event_arrays(routes, travel, processing, points, parameters, fixed_directions=None,
                     native_code=None, dispatch_info=None):
    directions = (tcp_select_directions(routes, travel, points, parameters) if fixed_directions is None
                  else [bits.copy() for bits in fixed_directions])
    native, info = tcp_unified_dispatch(routes,directions,points,processing,parameters)
    value, operations, completion, code = native[0],native[1],native[2],native[3]
    if dispatch_info is not None:dispatch_info[:] = info
    if native_code is not None:
        # Optional output preserves the four-array interface and the exact
        # result of this single dispatch, including zero-operation deadlocks.
        native_code[0] = code
    return value, directions, operations, completion


@njit
def tcp_fixed_arrays(routes, directions, points, processing, parameters, native_code=None,
                     dispatch_info=None):
    native, info = tcp_unified_dispatch(routes,directions,points,processing,parameters)
    value, operations, completion, code = native[0],native[1],native[2],native[3]
    if native_code is not None:native_code[0] = code
    if dispatch_info is not None:dispatch_info[:] = info
    return value, operations, completion


@njit
def initial_pair_conflict(a, b, r, s, parameters):
    dx, dy, eps = parameters[3], parameters[4], parameters[5]
    if len(parameters) > 6:
        if r//2 == s//2:
            return a[0]+dx > b[0]+eps
        return abs(a[0]-b[0]) <= dy+eps and abs(a[1]-b[1]) < dy-eps
    return ((r//2 == s//2 and a[0]+dx > b[0]+eps)
            or (abs(a[0]-b[0]) <= dx+eps and abs(a[1]-b[1]) <= dy+eps))


@njit
def _reorder_job_trial(robot, position, routes, directions, points, processing, parameters,
                       current, ready, first_job, output, counts, precedence):
    """Plan one indivisible job, using the shared ESS and stationary WAIT check.

    Only the planning transaction is indivisible: different robots' physical
    operations may overlap. No operation duration or geometric path is changed.
    A precedence row is (pred robot/node/kind, successor robot/node/kind).
    """
    node, bit = routes[robot][position], directions[robot][position]
    entry, exit_point = points[node, bit], points[node, 1-bit]
    scratch = np.empty((8, 9))
    count, first_start = 0, np.inf
    failure = np.full(27, np.nan)
    failure[0:3] = (float(robot), float(node), 0.)
    failure[8] = float(position)
    cursor = ready
    move_time = math.sqrt((current[0]-entry[0])**2+(current[1]-entry[1])**2)/parameters[0]
    stationary_deployment = first_job and position == 0
    for kind in range(4):
        # Original first task starts at its original deployment point. An
        # alternative first task always needs a MOVE from that same point.
        if kind == 0 and stationary_deployment:
            continue
        row = np.zeros(9)
        row[7], row[8] = float(node), float(kind)
        if kind == 0:
            row[0], row[1:3], row[3:5] = move_time, current, entry
        elif kind == 1:
            row[0], row[1:3], row[3:5] = parameters[1], entry, entry
        elif kind == 2:
            row[0] = processing[node]-parameters[1]-parameters[2]
            row[1:3], row[3:5] = entry, exit_point
        else:
            row[0], row[1:3], row[3:5] = parameters[2], exit_point, exit_point
        failure[2] = float(kind)
        if row[0] < 0. or not np.isfinite(row[:5]).all():
            failure[3] = 3.
            return scratch, 0, np.inf, move_time, failure
        lower = cursor
        for edge in precedence:
            if edge[3] != robot or edge[4] != node or not (edge[5] == kind or
                    (stationary_deployment and kind == 1 and edge[5] == 0)):
                continue
            predecessor_end = -np.inf
            for j in range(counts[edge[0]]):
                previous = output[edge[0], j]
                if int(previous[7]) == edge[1] and int(previous[8]) == edge[2]:
                    predecessor_end = previous[6]
                    break
            if (not math.isfinite(predecessor_end) and edge[2] == 0 and
                    len(routes[edge[0]]) and routes[edge[0]][0] == edge[1]):
                # A deployment job has no physical MOVE. Its zero-length
                # MOVE event coincides with SETUP start, preserving a branch
                # endpoint even if a different rollout makes this job first.
                for j in range(counts[edge[0]]):
                    previous = output[edge[0], j]
                    if int(previous[7]) == edge[1] and int(previous[8]) == 1:
                        predecessor_end = previous[5]
                        break
            if not math.isfinite(predecessor_end):
                # An actual precedence constraint, not a geometric collision.
                failure[3:8] = (2., float(edge[0]), float(edge[1]), float(edge[2]), float(edge[2]))
                row[5], row[6] = cursor, cursor+row[0]
                failure[9:18] = row
                return scratch, 0, np.inf, move_time, failure
            lower = max(lower, predecessor_end)
        witness = np.full((3, 9), np.nan)
        begin = tcp_earliest_start(row, robot, cursor, output, counts,
            parameters[3], parameters[4], parameters[5], witness, lower)
        if not math.isfinite(begin):
            failure[3] = witness[2, 2]
            failure[4] = witness[2, 0]
            failure[9:18], failure[18:27] = witness[0], witness[1]
            if math.isfinite(witness[2, 0]):
                other, index = int(witness[2, 0]), int(witness[2, 1])
                failure[5], failure[6], failure[7] = witness[1, 7], witness[1, 8], witness[1, 8]
                if int(witness[1, 8]) == 4 and index+1 < counts[other]:
                    # Branch on the real operation immediately after this
                    # WAIT. Its complete stationary interval remains checked.
                    failure[7] = output[other, index+1, 8]
            return scratch, 0, np.inf, move_time, failure
        if count == 0:
            first_start = begin
        if begin > cursor:
            wait = row.copy()
            wait[0], wait[5], wait[6], wait[8] = begin-cursor, cursor, begin, 4.
            wait[3:5] = wait[1:3]
            scratch[count] = wait
            count += 1
        row[5], row[6] = begin, begin+row[0]
        scratch[count] = row
        count += 1
        cursor = row[6]
    return scratch, count, first_start, move_time, failure


@njit
def _arbitrate_candidate_chains(rows, counts, positions, routes, remaining_weld, parameters,
                                round_index, events, written):
    """Remove longer-work candidates only on actual spacetime conflict edges."""
    conflicts = np.zeros((4,4), np.bool_)
    first = np.zeros((4,4,2), np.int64)
    for r in range(4):
        for s in range(r+1,4):
            for i in range(counts[r]):
                for j in range(counts[s]):
                    if tcp_conflict(rows[r,i], rows[s,j], r, s,
                                    parameters[3], parameters[4], parameters[5]):
                        conflicts[r,s], conflicts[s,r] = True, True
                        first[r,s,0], first[r,s,1] = i,j
                        first[s,r,0], first[s,r,1] = j,i
                        break
                if conflicts[r,s]:
                    break
    order = np.empty(4, np.int64)
    size = 0
    for r in range(4):
        if counts[r] == 0:
            continue
        k = size
        while k and (remaining_weld[r],r) < (remaining_weld[order[k-1]],order[k-1]):
            order[k] = order[k-1]
            k -= 1
        order[k] = r
        size += 1
    retained = np.zeros(4, np.bool_)
    for k in range(size):
        r = order[k]
        blocker = -1
        for earlier in range(k):
            s = order[earlier]
            if retained[s] and conflicts[r,s]:
                blocker = s
                break
        if blocker < 0:
            retained[r] = True
        else:
            s = blocker
            if events is not None:
                events[written,:7] = (float(round_index),float(r),float(routes[r][positions[r]]),
                    float(s),float(routes[s][positions[s]]),remaining_weld[r],remaining_weld[s])
                events[written,7:16] = rows[r,first[r,s,0]]
                events[written,16:25] = rows[s,first[r,s,1]]
            written += 1
    return retained, written


@njit
def _reorder_proposal_safe(rows,count,added,added_count,robot,other,parameters):
    """A cached full chain must pass every newly appended operation, WAIT too."""
    for i in range(count):
        for j in range(added_count):
            if tcp_conflict(rows[i],added[j],robot,other,
                    parameters[3],parameters[4],parameters[5]):return False
    return True


@njit
def tcp_dispatch_reorder(routes, directions, points, processing, parameters, precedence,
                         arbitrate=False, arbitration_events=None, arbitration_count=None,
                         prune_candidates=True,reuse_proposals=True):
    """Native dynamic job selection with unchanged TCP motion/WAIT semantics.

    Codes: 0 complete, 1 initial TCP conflict, 2 all remaining candidate jobs
    blocked, 4 numeric failure. A job is committed only with its complete
    MOVE/SETUP/WELD/POST chain; failed trials cannot strand a half-started weld.
    Returned orders contain ORIGINAL route positions, never reassigned jobs.
    Optional candidate arbitration only filters actual conflicting chains;
    the default S1 priority and seven-value return remain unchanged.
    """
    maximum = 0
    total = 0
    for route in routes:
        maximum = max(maximum, len(route))
        total += len(route)
    output = np.empty((4, 8*maximum+1, 9))
    counts = np.zeros(4, np.int64)
    completion = np.zeros(4)
    finished = np.zeros((4, maximum), np.bool_)
    orders = np.full((4, maximum), -1, np.int64)
    order_count = np.zeros(4, np.int64)
    skips = np.empty((max(1, total), 28))
    skipped = 0
    blocked = np.empty((max(1, total), 27))
    blocked_count = 0
    proposal_rows = np.empty((4,8,9))
    proposal_counts = np.zeros(4,np.int64)
    proposal_positions = np.full(4,-1,np.int64)
    proposal_starts = np.full(4,np.inf)
    proposal_skips = np.empty((4,27))
    cached=np.zeros(4,np.bool_)
    cached_sizes=np.zeros(4,np.int64)
    cached_moves=np.zeros(4)
    preferred_positions=np.full(4,-1,np.int64)
    using_cache=np.zeros(4,np.bool_)
    can_reuse=reuse_proposals and len(precedence)==0
    remaining_load = np.zeros(4)
    remaining_weld = np.zeros(4)
    arbitration_written = 0
    if arbitration_count is not None:
        arbitration_count[0] = 0
    operations = [np.empty((0, 9)) for _ in range(4)]
    current = np.zeros((4, 2))
    initial = np.zeros((4, 9))
    if len(parameters) < 7 or parameters[0] <= 0. or not np.isfinite(parameters).all():
        return np.inf, operations, completion, 4, orders, skips[:0], blocked[:0]
    for r in range(4):
        if len(routes[r]):
            current[r] = points[routes[r][0], directions[r][0]]
            initial[r, 1:3], initial[r, 3:5] = current[r], current[r]
    if not np.isfinite(current).all():
        return np.inf, operations, completion, 4, orders, skips[:0], blocked[:0]
    for r in range(4):
        for s in range(r+1, 4):
            if len(routes[r]) and len(routes[s]) and tcp_conflict(initial[r], initial[s], r, s,
                    parameters[3], parameters[4], parameters[5]):
                return np.inf, operations, completion, 1, orders, skips[:0], blocked[:0]
    committed = 0
    while committed < total:
        selected = -1
        selected_position = -1
        selected_rows = np.empty((8, 9))
        selected_count = 0
        selected_skip = np.full(27, np.nan)
        best = (np.inf, 0., 0., 4)
        blocked_count = 0
        proposal_counts[:] = 0
        using_cache[:]=False
        remaining_weld[:] = 0.
        numeric_failure = False
        for r in range(4):
            preferred = -1
            remaining_processing = 0.
            for k in range(len(routes[r])):
                if not finished[r, k]:
                    if preferred < 0:
                        preferred = k
                    remaining_processing += processing[routes[r][k]]
                    if arbitrate:
                        # At a common welding speed, pure WELD time is
                        # proportional to length. Setup/Post are excluded.
                        remaining_weld[r] += processing[routes[r][k]]-parameters[1]-parameters[2]
            if preferred < 0:
                continue
            preferred_positions[r]=preferred
            if (prune_candidates and not arbitrate and math.isfinite(remaining_processing)
                    and (completion[r],-remaining_processing,-completion[r],r)>=best):
                # S1 already has a complete safe proposal from another robot.
                # This robot cannot beat it even with zero additional delay.
                # Arbitration needs all proposals, so S3a does not use this bound.
                continue
            preferred_failure = np.full(27, np.nan)
            local_position, local_count = -1, 0
            local_rows = np.empty((8, 9))
            local_best = (np.inf, np.inf, maximum+1)
            if can_reuse and cached[r]:
                local_position,local_count=proposal_positions[r],cached_sizes[r]
                local_rows,preferred_failure=proposal_rows[r].copy(),proposal_skips[r].copy()
                local_best=(proposal_starts[r],cached_moves[r],local_position)
                using_cache[r]=True
            # All remaining alternatives are checked if the preferred job is
            # blocked. No adjacent-job window restricts the candidate space.
            for k in range(preferred, len(routes[r])):
                if using_cache[r]:break
                if finished[r, k]:
                    continue
                if prune_candidates and local_position>=0:
                    entry=points[routes[r][k],directions[r][k]]
                    optimistic_move=math.sqrt((current[r,0]-entry[0])**2+
                        (current[r,1]-entry[1])**2)/parameters[0]
                    # No chain can start before this robot is ready. If even
                    # that lower bound loses the existing exact lexicographic
                    # priority, its full safety trial cannot change selection.
                    if (completion[r],optimistic_move,k)>=local_best:
                        continue
                trial, size, begin, move_time, failure = _reorder_job_trial(r, k,
                    routes, directions, points, processing, parameters, current[r], completion[r],
                    order_count[r] == 0, output, counts, precedence)
                if not size:
                    blocked[blocked_count] = failure
                    blocked_count += 1
                    if failure[3] == 3.:
                        numeric_failure = True
                    if k == preferred:
                        preferred_failure = failure
                    continue
                priority = (begin, move_time, k)
                if priority < local_best:
                    local_position, local_count, local_rows, local_best = k, size, trial.copy(), priority
                if k == preferred:
                    break
            if local_position < 0:
                continue
            if arbitrate or can_reuse:
                proposal_rows[r] = local_rows
                proposal_counts[r], proposal_positions[r] = local_count, local_position
                proposal_starts[r], proposal_skips[r] = local_best[0], preferred_failure
                remaining_load[r] = remaining_processing
                if can_reuse:
                    cached[r],cached_sizes[r],cached_moves[r]=True,local_count,local_best[1]
            priority = (local_best[0], -remaining_processing, -completion[r], r)
            if priority < best:
                selected, selected_position = r, local_position
                selected_rows, selected_count, selected_skip = local_rows.copy(), local_count, preferred_failure.copy()
                best = priority
        if arbitrate and selected >= 0:
            retained, arbitration_written = _arbitrate_candidate_chains(proposal_rows,proposal_counts,
                proposal_positions,routes,remaining_weld,parameters,committed,arbitration_events,arbitration_written)
            if arbitration_count is not None:
                arbitration_count[0] = arbitration_written
            selected = -1
            best = (np.inf,0.,0.,4)
            for r in range(4):
                if not retained[r]:
                    continue
                priority = (proposal_starts[r],-remaining_load[r],-completion[r],r)
                if priority < best:
                    selected, selected_position = r, proposal_positions[r]
                    selected_rows, selected_count = proposal_rows[r].copy(), proposal_counts[r]
                    selected_skip, best = proposal_skips[r].copy(), priority
        if selected < 0:
            for r in range(4):
                operations[r] = output[r, :counts[r]].copy()
            return np.inf, operations, completion, 4 if numeric_failure else 2, orders, skips[:skipped].copy(), blocked[:blocked_count].copy()
        r, position = selected, selected_position
        if using_cache[r] and position!=preferred_positions[r]:
            # Earlier failure remains valid when fixed operations are appended,
            # but refresh its first witness so diagnostic ordering is identical.
            _,_,_,_,selected_skip=_reorder_job_trial(r,preferred_positions[r],
                routes,directions,points,processing,parameters,current[r],completion[r],
                order_count[r]==0,output,counts,precedence)
        if can_reuse:
            for other in range(4):
                if not cached[other]:continue
                if other==r:
                    cached[other]=False
                    continue
                # This robot's TCP/ready/routes are unchanged. A previous best
                # chain remains the exact best if every new operation is safe
                # against it; all previous fixed operations are still present.
                cached[other]=_reorder_proposal_safe(proposal_rows[other],cached_sizes[other],
                    selected_rows,selected_count,other,r,parameters)
        output[r, counts[r]:counts[r]+selected_count] = selected_rows[:selected_count]
        counts[r] += selected_count
        completion[r] = selected_rows[selected_count-1, 6]
        current[r] = points[routes[r][position], 1-directions[r][position]]
        orders[r, order_count[r]] = position
        order_count[r] += 1
        finished[r, position] = True
        if math.isfinite(selected_skip[0]):
            skips[skipped, :27] = selected_skip
            skips[skipped, 27] = float(routes[r][position])
            skipped += 1
        committed += 1
    for r in range(4):
        operations[r] = output[r, :counts[r]].copy()
    return max(completion), operations, completion, 0, orders, skips[:skipped].copy(), blocked[:0]


@njit
def tcp_dispatch_candidate_arbitration(routes, directions, points, processing, parameters):
    """S3a: S1 with conflict-only arbitration; returns native result and events."""
    total = 0
    for route in routes:total += len(route)
    events = np.empty((max(1,3*total),25))
    written = np.zeros(1,np.int64)
    native = tcp_dispatch_reorder(routes,directions,points,processing,parameters,
        np.empty((0,6),np.int64),True,events,written)
    return native, events[:written[0]].copy()


def _critical_blockage(blockages, edges):
    """Count distinct blocked jobs per actual fixed operation, not row order."""
    groups = {}
    for row in blockages:
        if not np.isfinite(row[:8]).all() or int(row[3]) not in (0,1):
            continue
        edge = tuple(int(row[k]) for k in (0,1,2,4,5,7))
        if edge[2] not in range(4) or edge[5] not in range(4):
            continue
        key = (int(row[4]),int(row[5]),int(row[6]),int(row[7]),float(row[23]),float(row[24]))
        group = groups.setdefault(key,dict(affected=set(),choices=[]))
        group['affected'].add((int(row[0]),int(row[1])))
        if edge not in edges and edge[3:]+edge[:3] not in edges:
            group['choices'].append(row)
    ordered = sorted(groups,key=lambda key:(-len(groups[key]['affected']),key[4],key[5],*key[:4]))
    for key in ordered:
        group = groups[key]
        if not group['choices']:
            continue
        def order(row):
            return (float(row[14]),float(row[15]),int(row[0]),int(row[1]),int(row[2]),
                    int(row[8]),tuple(float(x) if np.isfinite(x) else np.inf for x in row))
        chosen = min(group['choices'],key=order)
        return chosen,dict(blocker_operation=list(key[:3]),branch_kind=key[3],
            blocker_interval=list(key[4:]),affected_count=len(group['affected']),
            affected_candidates=[list(job) for job in sorted(group['affected'])])
    return None,None


def _precedence_cycle(edges, processing, parameters):
    """Prune proven positive-duration cycles, using only within-job causality.

    No original inter-job route order is imposed. A cycle made solely from
    possibly zero-duration MOVE events is not a proven contradiction.
    """
    adjacency = {}
    jobs = {(edge[0],edge[1]) for edge in edges}|{(edge[3],edge[4]) for edge in edges}
    positive = set()
    for robot,node in jobs:
        for kind in range(4):
            event = (robot,node,kind)
            adjacency.setdefault(event,set())
            if kind < 3:adjacency[event].add((robot,node,kind+1))
            duration = parameters[1] if kind==1 else parameters[2] if kind==3 else (
                processing[node]-parameters[1]-parameters[2] if kind==2 else 0.)
            if duration > 0.:positive.add(event)
    for edge in edges:
        adjacency[tuple(edge[:3])].add(tuple(edge[3:]))
    for source in positive:
        pending = list(adjacency[source]);visited=set()
        while pending:
            target = pending.pop()
            if target == source:return True
            if target not in visited:
                visited.add(target);pending.extend(adjacency[target])
    return False


def tcp_reorder_conflict_search(routes, directions, points, processing, parameters, *,
                                max_nodes=128, initial_result=None, branch_selection='first'):
    """Bounded operation-precedence branches over the native dynamic rollout.

    This is search bookkeeping, not a second scheduler. Every node invokes
    tcp_dispatch_reorder, with end(A)<=start(B) constraints that actually affect
    ESS and the complete pre-operation WAIT. Branches use recorded collisions.
    'first' retains S2; 'impact' is the explicit S3b experimental option.
    """
    if not 1 <= max_nodes <= 128:
        raise ValueError('dynamic conflict-search budget must be in [1,128]')
    if branch_selection not in ('first','impact'):
        raise ValueError('unknown conflict-branch selection')
    empty = np.empty((0, 6), np.int64)
    root = initial_result if initial_result is not None else tcp_dispatch_reorder(
        routes, directions, points, processing, parameters, empty)
    labels = {0:'FEASIBLE', 1:'INITIAL_TCP_CONFLICT', 2:'ALL_CANDIDATES_BLOCKED', 4:'NUMERIC_FAILURE'}
    history = []
    queue = [((), root)]
    seen = {()}
    nodes = 0
    pruned_cycles = 0
    best, best_edges, best_progress = root, (), -1
    while queue and nodes < max_nodes:
        edges, available = queue.pop(0)
        result = available if available is not None else tcp_dispatch_reorder(routes, directions,
            points, processing, parameters, np.asarray(edges, dtype=np.int64).reshape(-1,6))
        nodes += 1
        value, operations, completion, code, orders, skips, blockages = result
        progress = int(np.count_nonzero(orders >= 0))
        record = dict(node=nodes,constraints=[list(edge) for edge in edges],
                      status=labels[code],completed_jobs=progress)
        history.append(record)
        if progress > best_progress:
            best, best_edges, best_progress = result, edges, progress
        if code == 0:
            return result, dict(status='FEASIBLE',nodes=nodes,budget=max_nodes,
                constraints=[list(edge) for edge in edges],history=history,
                **(dict(branch_selection='impact',pruned_cycles=pruned_cycles) if branch_selection=='impact' else {}))
        if code in (1,4):
            if nodes == 1:
                return result, dict(status=labels[code],nodes=nodes,budget=max_nodes,constraints=[],history=history,
                    **(dict(branch_selection='impact',pruned_cycles=pruned_cycles) if branch_selection=='impact' else {}))
            continue
        # Use one direct geometric blockage not already split at this node.
        # WAIT evidence retains its real row; its immediately following real
        # operation provides a meaningful, enforceable precedence endpoint.
        candidates = blockages
        if branch_selection == 'impact':
            chosen,selection = _critical_blockage(blockages,edges)
            candidates = [] if chosen is None else [chosen]
            if selection is not None:record['conflict_selection']=selection
        for blockage in candidates:
            if not np.isfinite(blockage[:8]).all() or int(blockage[3]) not in (0,1):
                continue
            edge = tuple(int(blockage[k]) for k in (0,1,2,4,5,7))
            if edge[2] not in range(4) or edge[5] not in range(4):
                continue
            reverse = edge[3:] + edge[:3]
            if edge in edges or reverse in edges:
                continue
            record['conflict'] = list(edge)
            for addition in (edge, reverse):
                child = tuple(sorted((*edges, addition)))
                if branch_selection=='impact' and _precedence_cycle(child,processing,parameters):
                    pruned_cycles += 1
                    record['pruned_cycles'] = record.get('pruned_cycles',0)+1
                    continue
                if child not in seen:
                    seen.add(child)
                    queue.append((child,None))
            break
    return best, dict(status='BUDGET_LIMIT' if queue else 'BRANCH_SPACE_EXHAUSTED',
        nodes=nodes,budget=max_nodes,constraints=[list(edge) for edge in best_edges],history=history,
        **(dict(branch_selection='impact',pruned_cycles=pruned_cycles) if branch_selection=='impact' else {}))


@njit
def _dispatch_clock():
    # One clock read is the only Python boundary. All task selection, safety
    # and branch rollouts remain native, including callers inside HGA VND.
    with objmode(value='float64'):
        value = time.perf_counter()
    return value


@njit
def _edge_less(a,b):
    for i in range(6):
        if a[i] < b[i]:return True
        if a[i] > b[i]:return False
    return False


@njit
def _tcp_s2_first_native(routes,directions,points,processing,parameters,max_nodes,max_seconds):
    """Native BFS equivalent of S2/first; no alternative branch heuristic."""
    started = _dispatch_clock()
    root = tcp_dispatch_reorder(routes,directions,points,processing,parameters,np.empty((0,6),np.int64))
    if root[3] != 2:
        return root,root[3],1,_dispatch_clock()-started
    if _dispatch_clock()-started>=max_seconds:
        # The complete root rollout may itself consume the time allowance.
        # Do not allocate/enqueue a search tree that cannot be visited.
        branchable=False
        for blockage in root[6]:
            if (np.isfinite(blockage[:8]).all() and int(blockage[3]) in (0,1)
                    and 0<=int(blockage[2])<4 and 0<=int(blockage[7])<4):
                branchable=True
                break
        reason=(3 if max_nodes==1 else 5) if branchable else 2
        return root,reason,1,_dispatch_clock()-started
    # Each evaluated node creates at most two children. Store only ordinary
    # sorted operation edges; no schedule tree or persistent identity format.
    capacity = 2*max_nodes+1
    edges = np.empty((capacity,max_nodes,6),np.int64)
    lengths = np.zeros(capacity,np.int64)
    head,tail,nodes = 0,1,0
    best = root
    best_progress = -1
    while head < tail:
        if nodes >= max_nodes:
            return best,3,nodes,_dispatch_clock()-started
        elapsed = _dispatch_clock()-started
        if nodes and elapsed >= max_seconds:
            return best,5,nodes,elapsed
        size = lengths[head]
        current = root if head==0 else tcp_dispatch_reorder(routes,directions,points,processing,
            parameters,edges[head,:size])
        nodes += 1
        progress = int(np.count_nonzero(current[4]>=0))
        if progress > best_progress:
            best,best_progress = current,progress
        if current[3] == 0:
            return current,0,nodes,_dispatch_clock()-started
        if current[3] in (1,4):
            head += 1
            continue
        for blockage in current[6]:
            if not np.isfinite(blockage[:8]).all() or int(blockage[3]) not in (0,1):
                continue
            edge = np.empty(6,np.int64)
            for j,k in enumerate((0,1,2,4,5,7)):edge[j]=int(blockage[k])
            if edge[2] < 0 or edge[2] > 3 or edge[5] < 0 or edge[5] > 3:
                continue
            reverse = np.concatenate((edge[3:],edge[:3]))
            exists = False
            for j in range(size):
                if np.all(edges[head,j]==edge) or np.all(edges[head,j]==reverse):
                    exists = True
                    break
            if exists:continue
            for side in range(2):
                addition = edge if side==0 else reverse
                child = np.empty((size+1,6),np.int64)
                for j in range(size):child[j]=edges[head,j]
                insertion = size
                while insertion and _edge_less(addition,child[insertion-1]):
                    child[insertion] = child[insertion-1]
                    insertion -= 1
                child[insertion] = addition
                duplicate = False
                for prior in range(tail):
                    if lengths[prior] != size+1:continue
                    same = True
                    for j in range(size+1):
                        if not np.all(edges[prior,j]==child[j]):
                            same=False
                            break
                    if same:
                        duplicate=True
                        break
                if not duplicate:
                    edges[tail,:size+1] = child
                    lengths[tail] = size+1
                    tail += 1
            break
        head += 1
    return best,2,nodes,_dispatch_clock()-started


@njit
def _tcp_s3a_first_dispatch(routes,directions,points,processing,parameters):
    """Experimental ordering for the same bounded S2 and unchanged S3a.

    Info uses the shared layout; field 3 means the second stage ran, and
    fields 8/9 always contain S2/S3a seconds. S2 reason -1 means not run.
    """
    max_nodes=int(parameters[7]) if len(parameters)>7 else 128
    max_seconds=parameters[8] if len(parameters)>8 else .1
    info=np.zeros(10)
    info[0],info[1],info[7]=3.,-1.,max_seconds
    started=_dispatch_clock()
    s3,events=tcp_dispatch_candidate_arbitration(routes,directions,points,processing,parameters)
    info[4],info[5],info[6],info[9]=float(s3[3]),float(s3[3]),float(np.count_nonzero(s3[4]>=0)),_dispatch_clock()-started
    if s3[3] in (0,1,4):
        if s3[3]==4:return (np.nan,s3[1],s3[2],4,s3[4],s3[5],s3[6]),info
        return s3,info
    # S2 restarts original inputs; no partial S3a state is a search root.
    s2,reason,nodes,elapsed=_tcp_s2_first_native(routes,directions,points,processing,
        parameters,max_nodes,max_seconds)
    info[1],info[2],info[3],info[8]=reason,float(nodes),1.,elapsed
    chosen=s3
    if s2[3] in (0,4) or np.count_nonzero(s2[4]>=0)>np.count_nonzero(s3[4]>=0):
        chosen=s2
        info[0]=2.
    info[5],info[6]=float(chosen[3]),float(np.count_nonzero(chosen[4]>=0))
    if chosen[3]==4:return (np.nan,chosen[1],chosen[2],4,chosen[4],chosen[5],chosen[6]),info
    return chosen,info


@njit
def tcp_unified_dispatch(routes,directions,points,processing,parameters):
    """The one formal policy: S2-first, original-input S3a deadlock fallback.

    The result retains native operations, completion, executed route positions,
    skips and the most advanced failure witness. Info fields: selected strategy
    (2/3), S2 reason (0/1/2 exhausted/3 nodes/4 numeric/5 time), S2 nodes,
    fallback used, S3a code, final code, completed jobs, time limit, S2 seconds,
    fallback seconds. A limit is never a physical infeasibility statement.
    """
    # Marker 3 is used only by the explicit ordering/cost probe. The formal
    # numeric_parameters default remains marker 2 until that probe is reviewed.
    if len(parameters)>6 and parameters[6]==3.:
        return _tcp_s3a_first_dispatch(routes,directions,points,processing,parameters)
    max_nodes = int(parameters[7]) if len(parameters)>7 else 128
    max_seconds = parameters[8] if len(parameters)>8 else .1
    info = np.zeros(10)
    info[0],info[4],info[7] = 2.,-1.,max_seconds
    s2,reason,nodes,elapsed = _tcp_s2_first_native(routes,directions,points,processing,
        parameters,max_nodes,max_seconds)
    info[1],info[2],info[5],info[8] = reason,float(nodes),float(s2[3]),elapsed
    if s2[3] in (0,1,4):
        info[6] = float(np.count_nonzero(s2[4]>=0))
        if s2[3]==4:
            return (np.nan,s2[1],s2[2],4,s2[4],s2[5],s2[6]),info
        return s2,info
    # Never use S3a as a search root or inherit the partial S2 state. Its TCP
    # positions and directions are reconstructed from the original inputs.
    started = _dispatch_clock()
    s3,events = tcp_dispatch_candidate_arbitration(routes,directions,points,processing,parameters)
    info[3],info[4],info[9] = 1.,float(s3[3]),_dispatch_clock()-started
    chosen = s2
    if s3[3] in (0,4) or np.count_nonzero(s3[4]>=0)>np.count_nonzero(s2[4]>=0):
        chosen=s3
        info[0]=3.
    info[5],info[6] = float(chosen[3]),float(np.count_nonzero(chosen[4]>=0))
    if chosen[3]==4:
        return (np.nan,chosen[1],chosen[2],4,chosen[4],chosen[5],chosen[6]),info
    return chosen,info


def event_schedule(solution, config, directions=None, *, scope=None):
    from dataclasses import replace
    from mrta_baselines.wag_vns import _tables_for, _schedule_from_arrays
    from .solution import block_map
    from .model import ScheduleStatus
    if not config.tcp_constraints:
        raise ValueError("TCP event scheduling requires TCP scientific configuration")
    ids, index, points, travel, processing = _tables_for(block_map(solution, config), config)
    routes = [np.array([index[b] for b in route.block_ids], np.int64) for route in solution.routes]
    if directions is not None and (len(directions) != 4 or any(len(directions[r]) != len(routes[r])
            or any(bit not in (0, 1) for bit in directions[r]) for r in range(4))):
        raise ValueError("explicit directions must contain one 0/1 value per routed block")
    parameters = numeric_parameters(config)
    vectors = (tcp_select_directions(routes, travel, points, parameters) if directions is None
               else [np.array(row, np.int64) for row in directions])
    native,info = tcp_unified_dispatch(routes,vectors,points,processing,parameters)
    value,operations,completion,code = native[:4]
    result = _schedule_from_arrays(value, vectors, operations, completion, ids, TCP_EVENT_POLICY_ID)
    if code:
        result = replace(result, status=ScheduleStatus.INFEASIBLE if code == 1 else
                         ScheduleStatus.NUMERIC_FAILURE if code==4 else ScheduleStatus.DEADLOCK,
                         diagnostics=(("initial TCP constraints violated" if code == 1 else
                                       f"unified dispatch failed: S2 reason={int(info[1])}, nodes={int(info[2])}, S3a code={int(info[4])}"),))
    if scope is not None:
        result = replace(result, scope_id=scope.scope_id, scope_hash=scope.scope_hash)
    return result

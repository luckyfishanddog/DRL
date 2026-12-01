"""Joint fixed-task MILP with continuous TCP safety constraint generation.

All assignment, owned-interval merging, route, direction and time decisions
belong to one Gurobi model. Violated safety pairs add their full disjunction,
then the same model is reoptimized with every decision still free. Intermediate
ObjBounds bound the MILP with its reported numerical time clearance; unsafe
relaxed incumbents are never returned.
There is no external assignment/route enumeration or production rescheduling.

Stationary occupancy [arrival, weld start] and [weld end, departure] includes
SETUP, POST and every WAIT, including initial deployment and closed endpoints.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np

from mrta_reference.fixed_taskset import FixedTaskset, job_id, job_span, canonical_fixed_routes
from mrta_reference.model import (
    CanonicalSolution, Operation, OperationKind, Route, ScheduleResult,
    ScheduleStatus, TCP_SCIENTIFIC_CONFIG_V1,
)
from mrta_reference.tcp_scheduler import (
    initial_pair_conflict, numeric_parameters, tcp_conflict, tcp_forbidden,
)

POLICY_ID = "GUROBI_GLOBAL_CONTINUOUS_TCP_MILP"


def _gurobi():
    try:
        import gurobipy as gp
    except ImportError as exc:
        raise RuntimeError("gurobipy is not installed; install the optional 'exact' extra") from exc
    return gp


@dataclass(frozen=True)
class DirectedJob:
    index: int
    parent_id: str
    lo: int
    hi: int
    robot: int
    direction: int
    block_id: str
    start: tuple[float, float]
    end: tuple[float, float]
    length: float


@dataclass
class MilpResult:
    status: str
    optimal: bool = False
    cmax: float | None = None
    best_bound: float | None = None
    mip_gap: float | None = None
    runtime: float = 0.0
    solution: CanonicalSolution | None = None
    schedule: ScheduleResult | None = None
    diagnostics: tuple[str, ...] = ()
    model_size: dict = field(default_factory=dict)
    refinement_rounds: int = 0
    build_runtime: float = 0.0
    temporal_clearance: float | None = None

    def record(self):
        payload = dict(status=self.status, optimal=self.optimal, cmax=self.cmax,
                       best_bound=self.best_bound, mip_gap=self.mip_gap,
                       runtime=self.runtime, build_runtime=self.build_runtime,
                       diagnostics=list(self.diagnostics), model_size=self.model_size,
                       refinement_rounds=self.refinement_rounds,
                       temporal_clearance=self.temporal_clearance,
                       optimality_scope="MILP_WITH_REPORTED_TEMPORAL_CLEARANCE",
                       coordination_policy=POLICY_ID)
        if self.solution is not None:
            payload['solution'] = self.solution.canonical_payload()
            payload['atomic_assignment'] = {
                job_id(p,k,k+1): route.robot_id
                for route in self.solution.routes for identifier in route.block_ids
                for p,lo,hi in [job_span(identifier)] for k in range(lo,hi)}
            payload['merged_jobs'] = [
                dict(block_id=identifier,robot=route.robot_id,parent_id=p,
                     atom_interval=[lo,hi],direction=self.schedule.directions[route.robot_id][k])
                for route in self.solution.routes for k,identifier in enumerate(route.block_ids)
                for p,lo,hi in [job_span(identifier)]]
        if self.schedule is not None:
            import json
            payload['schedule'] = json.loads(self.schedule.canonical_json())
            payload['schedule'].update(source=self.schedule.source,
                reference_policy_id=self.schedule.reference_policy_id)
        return payload


@dataclass
class BuiltMilp:
    model: Any
    taskset: FixedTaskset
    config: Any
    nodes: list[DirectedJob]
    selected: dict
    source: dict
    sink: dict
    arcs: dict
    times: dict
    move_starts: dict
    arrivals: dict
    departures: dict
    cmax: Any
    horizon: float
    clearance: float
    env: Any = None
    build_runtime: float = 0.0
    safety_keys: set = field(default_factory=set)

    def close(self):
        self.model.dispose()
        if self.env is not None:
            self.env.dispose()
            self.env = None


def build_milp(taskset: FixedTaskset, config=TCP_SCIENTIFIC_CONFIG_V1, *, output_flag=False):
    """Build the joint master; solve_built_milp completes safety separation.

    Exposed variables permit controlled tests. A bare model.optimize() result
    must not be interpreted as a safety-separated feasible schedule.
    """
    if not config.tcp_constraints:
        raise ValueError("Gurobi MILP requires the TCP scientific configuration")
    if not isinstance(taskset,FixedTaskset):
        raise TypeError("pass a FixedTaskset from generate_taskset(parents, config)")
    if not taskset.tasks or not taskset.parents:
        raise ValueError("a nonempty taskset is required; individual routes may be empty")
    started = time.perf_counter()
    grouped = defaultdict(list)
    for task in taskset.tasks:
        grouped[task.source_parent_id].append(task)
    nodes = []
    for parent in taskset.parents:
        tasks = sorted(grouped[parent.parent_id],key=lambda t:t.segment_index)
        for lo in range(len(tasks)):
            eligible = set(range(4))
            for hi in range(lo+1,len(tasks)+1):
                eligible.intersection_update(tasks[hi-1].eligible_robots)
                if not eligible:
                    break
                a,b = parent.point(tasks[lo].u_start),parent.point(tasks[hi-1].u_end)
                for robot in sorted(eligible):
                    for direction in (0,1):
                        nodes.append(DirectedJob(len(nodes),parent.parent_id,lo,hi,robot,
                            direction,job_id(parent.parent_id,lo,hi),
                            b if direction else a,a if direction else b,math.dist(a,b)))
    n = len(taskset.tasks)
    maximum = max(config.t_pre,config.t_post,
        max(p.length for p in taskset.parents)/config.weld_speed,
        math.hypot(config.workspace_x[1]-config.workspace_x[0],
                   config.workspace_y[1]-config.workspace_y[0])/config.empty_speed)
    # Fixed choices leave difference inequalities on <=6n event vertices.
    # A feasible system has an earliest solution on a longest simple path,
    # each edge constant <= maximum + clearance. No assumption that a serial
    # schedule is safe with other robots waiting at their initial locations.
    horizon = (6*n+2)*(maximum+1.)
    clearance = max(1.e-7,config.numeric_epsilon*max(1.,horizon))
    gp = _gurobi()
    env = gp.Env(empty=True)
    try:
        env.setParam('OutputFlag',int(output_flag))
        env.start()
        m = gp.Model('fixed_tasks_global_tcp_milp',env=env)
    except Exception:
        env.dispose()
        raise
    m.Params.FeasibilityTol = 1.e-9
    m.Params.IntFeasTol = 1.e-9
    m.Params.NumericFocus = 1
    ids = range(len(nodes))
    z = m.addVars(ids,vtype=gp.GRB.BINARY,name='job_direction')
    first = m.addVars(ids,vtype=gp.GRB.BINARY,name='source')
    last = m.addVars(ids,vtype=gp.GRB.BINARY,name='sink')
    setup = m.addVars(ids,ub=horizon,name='setup')
    weld = m.addVars(ids,ub=horizon,name='weld')
    post = m.addVars(ids,ub=horizon,name='post')
    arrival = m.addVars(ids,ub=horizon,name='arrival')
    departure = m.addVars(ids,ub=horizon,name='departure')
    cmax = m.addVar(ub=horizon,name='Cmax')
    by_robot = defaultdict(list)
    cover,starts,ends = defaultdict(list),defaultdict(list),defaultdict(list)
    for node in nodes:
        i = node.index
        by_robot[node.robot].append(i)
        for k in range(node.lo,node.hi):
            cover[node.parent_id,k].append(z[i])
        starts[node.parent_id,node.robot,node.lo].append(z[i])
        ends[node.parent_id,node.robot,node.hi].append(z[i])
        for variable in (setup[i],weld[i],post[i],arrival[i],departure[i]):
            m.addConstr(variable <= horizon*z[i])
        m.addConstr(setup[i] >= arrival[i])
        m.addConstr(weld[i] >= setup[i]+config.t_pre*z[i])
        m.addConstr(post[i] >= weld[i]+node.length/config.weld_speed*z[i])
        m.addConstr(departure[i] >= post[i]+config.t_post*z[i])
        m.addConstr(cmax >= post[i]+config.t_post*z[i])
        m.addGenConstrIndicator(first[i],True,arrival[i] == 0.)
        m.addGenConstrIndicator(last[i],True,departure[i] == post[i]+config.t_post)
    for key,variables in cover.items():
        m.addConstr(gp.quicksum(variables) == 1,name=f'cover_{key}')
    for parent in taskset.parents:
        for k in range(1,len(grouped[parent.parent_id])):
            for robot in range(4):
                m.addConstr(gp.quicksum(ends[parent.parent_id,robot,k])+
                    gp.quicksum(starts[parent.parent_id,robot,k]) <= 1,
                    name=f'maximal_owned_run_{parent.parent_id}_{robot}_{k}')
    arcs,moves = {},{}
    incoming,outgoing = defaultdict(list),defaultdict(list)
    for robot,robot_ids in by_robot.items():
        for i in robot_ids:
            a = nodes[i]
            for j in robot_ids:
                b = nodes[j]
                if a.parent_id==b.parent_id and max(a.lo,b.lo)<=min(a.hi,b.hi):
                    continue
                x = m.addVar(vtype=gp.GRB.BINARY,name=f'arc_{i}_{j}')
                start = m.addVar(ub=horizon,name=f'move_{i}_{j}')
                arcs[i,j],moves[i,j] = x,start
                incoming[j].append(x); outgoing[i].append(x)
                duration = math.dist(a.end,b.start)/config.empty_speed
                m.addConstr(start <= horizon*x)
                m.addGenConstrIndicator(x,True,start >= post[i]+config.t_post)
                m.addGenConstrIndicator(x,True,departure[i] == start)
                m.addGenConstrIndicator(x,True,arrival[j] == start+duration)
        used = m.addVar(vtype=gp.GRB.BINARY,name=f'deployed_{robot}')
        m.addConstr(gp.quicksum(first[i] for i in robot_ids) == used)
        m.addConstr(gp.quicksum(last[i] for i in robot_ids) == used)
        for i in robot_ids:
            m.addConstr(first[i]+gp.quicksum(incoming[i]) == z[i])
            m.addConstr(last[i]+gp.quicksum(outgoing[i]) == z[i])
    # Strictly positive WELD durations make a directed time cycle impossible.
    m.setObjective(cmax,gp.GRB.MINIMIZE)
    m.update()
    return BuiltMilp(m,taskset,config,nodes,z,first,last,arcs,
        {i:(setup[i],weld[i],post[i]) for i in ids},moves,arrival,departure,
        cmax,horizon,clearance,env,time.perf_counter()-started)


@dataclass
class _Segment:
    key: tuple
    robot: int
    active: Any
    start: Any
    duration: float
    a: tuple
    b: tuple

    def row(self):
        return _row(self.duration,self.a,self.b,float(self.start.X))


@dataclass
class _Occupancy:
    key: tuple
    robot: int
    active: Any
    begin: Any
    end: Any
    point: tuple

    def row(self):
        lo,hi = float(self.begin.getValue()),float(self.end.getValue())
        return np.array((max(0.,hi-lo),*self.point,*self.point,lo,hi,0.,4.))


def _row(duration,a,b,start=0.):
    return np.array((duration,*a,*b,start,start+duration,0.,0.))


def _conflict(a,b,ra,rb,config):
    return bool(tcp_conflict(a,b,ra,rb,config.same_rail_sd,
                            config.opposing_rail_dd,config.numeric_epsilon))


def _forbidden(a,b,ra,rb,config):
    low,high = tcp_forbidden(a,b,ra,rb,config.same_rail_sd,
                            config.opposing_rail_dd,config.numeric_epsilon)
    if not math.isfinite(low) or not math.isfinite(high):
        raise ArithmeticError('tcp_conflict detected a conflict but tcp_forbidden returned no interval')
    return float(low),float(high)


def _disjunction(built,key,za,zb,left,right):
    """Exactly one indicator branch iff both geometry choices are selected."""
    if key in built.safety_keys:
        raise ArithmeticError(f'incumbent violates an already added safety constraint: {key}')
    gp = _gurobi()
    m = built.model
    label = f'safety_{len(built.safety_keys)}'
    before = m.addVar(vtype=gp.GRB.BINARY,name=label+'_before')
    after = m.addVar(vtype=gp.GRB.BINARY,name=label+'_after')
    m.addConstr(before+after <= za)
    m.addConstr(before+after <= zb)
    m.addConstr(before+after >= za+zb-1)
    m.addGenConstrIndicator(before,True,left)
    m.addGenConstrIndicator(after,True,right)
    built.safety_keys.add(key)


def _separate(built):
    """Separate selected continuous geometries, including every waiting gap."""
    gp = _gurobi()
    config = built.config
    selected = [node for node in built.nodes if built.selected[node.index].X>.5]
    first = sorted((node for node in selected if built.source[node.index].X>.5),key=lambda n:n.robot)
    added = 0
    parameters = numeric_parameters(config)
    for k,a in enumerate(first):
        for b in first[k+1:]:
            if a.robot==b.robot:
                continue
            if initial_pair_conflict(np.array(a.start),np.array(b.start),a.robot,b.robot,parameters):
                key = ('initial',a.index,b.index)
                if key in built.safety_keys:
                    raise ArithmeticError('incumbent violates an initial deployment constraint')
                built.model.addConstr(built.source[a.index]+built.source[b.index] <= 1)
                built.safety_keys.add(key); added += 1
    moving,stationary = [],[]
    for node in selected:
        i,robot = node.index,node.robot
        _,weld,_ = built.times[i]
        duration = node.length/config.weld_speed
        moving.append(_Segment(('weld',i),robot,built.selected[i],weld,duration,node.start,node.end))
        stationary.extend((
            _Occupancy(('arrival',i),robot,built.selected[i],gp.LinExpr(built.arrivals[i]),gp.LinExpr(weld),node.start),
            _Occupancy(('departure',i),robot,built.selected[i],weld+duration,gp.LinExpr(built.departures[i]),node.end)))
    for (i,j),x in built.arcs.items():
        if x.X>.5:
            a,b = built.nodes[i],built.nodes[j]
            moving.append(_Segment(('move',i,j),a.robot,x,built.move_starts[i,j],
                math.dist(a.end,b.start)/config.empty_speed,a.end,b.start))
    rows = [op.row() for op in moving]
    for k,a in enumerate(moving):
        for l in range(k+1,len(moving)):
            b = moving[l]
            if a.robot==b.robot or not _conflict(rows[k],rows[l],a.robot,b.robot,config):
                continue
            ar,br = _row(a.duration,a.a,a.b),_row(b.duration,b.a,b.b)
            low,high = _forbidden(ar,br,a.robot,b.robot,config)
            # Guard the projection closure on both sides. Even a mathematically
            # safe strict-spatial endpoint can round inside the forbidden set
            # when elapsed times are subtracted or Gurobi uses FeasibilityTol.
            # The positive clearance and resulting optimality scope are
            # explicit in the result; no spatial threshold is changed.
            lower,upper = low-built.clearance,high+built.clearance
            delta = a.start-b.start
            _disjunction(built,('motion',a.key,b.key),a.active,b.active,delta<=lower,delta>=upper)
            added += 1
    stat_rows = [op.row() for op in stationary]
    for k,a in enumerate(stationary):
        for l,b in enumerate(moving):
            if a.robot==b.robot or not _conflict(stat_rows[k],rows[l],a.robot,b.robot,config):
                continue
            point,motion = _row(0.,a.point,a.point),_row(b.duration,b.a,b.b)
            low,high = _forbidden(point,motion,a.robot,b.robot,config)
            lower,upper = low-built.clearance,high+built.clearance
            _disjunction(built,('occupancy_motion',a.key,b.key),a.active,b.active,
                         a.end<=b.start+lower,a.begin>=b.start+upper)
            added += 1
        for l in range(k+1,len(stationary)):
            b = stationary[l]
            if a.robot==b.robot or not _conflict(stat_rows[k],stat_rows[l],a.robot,b.robot,config):
                continue
            _disjunction(built,('occupancy',a.key,b.key),a.active,b.active,
                         a.end+built.clearance<=b.begin,b.end+built.clearance<=a.begin)
            added += 1
    return added


def _extract(built):
    routes,vectors,operations,completion = [],[],[],[]
    for robot in range(4):
        first = [n.index for n in built.nodes if n.robot==robot and built.source[n.index].X>.5]
        ordered = []
        i = first[0] if first else None
        while i is not None:
            if i in ordered:
                raise ArithmeticError('a subtour survived the positive-duration constraints')
            ordered.append(i)
            successors = [j for (old,j),x in built.arcs.items() if old==i and x.X>.5]
            i = successors[0] if successors else None
        routes.append(Route(robot,tuple(built.nodes[i].block_id for i in ordered)))
        vectors.append(tuple(built.nodes[i].direction for i in ordered))
        cursor,point,sequence = 0.,(built.nodes[ordered[0]].start if ordered else None),0

        def emit(kind,begin,duration,a,b,block):
            nonlocal cursor,point,sequence
            begin = float(begin)
            if begin<cursor:
                if cursor-begin>1.e-7:
                    raise ArithmeticError('operation precedence residual exceeds tolerance')
                begin = cursor
            if begin>cursor:
                operations.append(Operation(f'R{robot}_{sequence}',robot,OperationKind.WAIT,
                    cursor,begin,point,point,sequence,block)); sequence += 1
            finish = begin+duration
            operations.append(Operation(f'R{robot}_{sequence}',robot,kind,begin,finish,a,b,sequence,block))
            cursor,point,sequence = finish,b,sequence+1

        for k,i in enumerate(ordered):
            node = built.nodes[i]
            if k:
                prev = built.nodes[ordered[k-1]]
                emit(OperationKind.MOVE,built.move_starts[prev.index,i].X,
                    math.dist(prev.end,node.start)/built.config.empty_speed,prev.end,node.start,node.block_id)
            setup,weld,post = built.times[i]
            emit(OperationKind.SETUP,setup.X,built.config.t_pre,node.start,node.start,node.block_id)
            emit(OperationKind.WELD,weld.X,node.length/built.config.weld_speed,node.start,node.end,node.block_id)
            emit(OperationKind.POST,post.X,built.config.t_post,node.end,node.end,node.block_id)
        completion.append(cursor)
    canonical_routes,_ = canonical_fixed_routes(built.taskset.parents,built.taskset.patterns,routes,built.config)
    if tuple(routes)!=canonical_routes:
        raise ArithmeticError('MILP jobs disagree with mandatory canonical owned-atom merging')
    solution = CanonicalSolution(built.taskset.parents,built.taskset.patterns,tuple(routes))
    schedule = ScheduleResult(ScheduleStatus.FEASIBLE,tuple(operations),max(completion),tuple(completion),
        directions=tuple(vectors),source=POLICY_ID,reference_policy_id=POLICY_ID)
    # Check exported rows after roundoff normalization with the shared physical
    # predicate. This is neither a second scheduler nor a separate certifier.
    for k,a in enumerate(operations):
        for b in operations[k+1:]:
            if a.robot_id!=b.robot_id and _conflict(_row(a.duration,a.start,a.end,a.start_time),
                _row(b.duration,b.start,b.end,b.start_time),a.robot_id,b.robot_id,built.config):
                raise ArithmeticError('exported rows have a continuous TCP conflict')
    return solution,schedule


def _size(built):
    m = built.model
    m.update()
    return dict(variables=m.NumVars,binaries=m.NumBinVars,linear_constraints=m.NumConstrs,
        indicator_constraints=m.NumGenConstrs,directed_jobs=len(built.nodes),
        route_arcs=len(built.arcs),safety_pairs=len(built.safety_keys))


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) and abs(value)<1.e99 else None


def solve_built_milp(built, *, time_limit=600.,threads=4,mip_gap=0.,output_flag=True):
    """Reoptimize the joint MILP until safe, proved infeasible, or limited."""
    if not math.isfinite(time_limit) or time_limit<=0 or threads<1 or not 0<=mip_gap<1:
        raise ValueError('require finite time_limit>0, threads>=1 and 0<=mip_gap<1')
    gp = _gurobi()
    m = built.model
    m.Params.OutputFlag = int(output_flag)
    m.Params.Threads = threads
    m.Params.MIPGap = mip_gap
    m.Params.MIPGapAbs = 0.
    started,runtime,rounds,bound = time.perf_counter(),0.,0,None
    result = MilpResult('TIME_LIMIT',build_runtime=built.build_runtime,temporal_clearance=built.clearance)
    status_names = {getattr(gp.GRB,name):name for name in (
        'OPTIMAL','INFEASIBLE','INF_OR_UNBD','UNBOUNDED','CUTOFF','ITERATION_LIMIT',
        'NODE_LIMIT','TIME_LIMIT','SOLUTION_LIMIT','INTERRUPTED','NUMERIC','SUBOPTIMAL',
        'USER_OBJ_LIMIT','WORK_LIMIT','MEM_LIMIT') if hasattr(gp.GRB,name)}
    try:
        while True:
            remaining = time_limit-(time.perf_counter()-started)
            if remaining<=0:
                result.diagnostics = ('time budget exhausted during TCP constraint generation; no safe incumbent',)
                break
            m.Params.TimeLimit = remaining
            m.optimize()
            rounds += 1
            runtime += m.Runtime
            current_bound = _finite(m.ObjBound)
            if current_bound is not None:
                bound = current_bound if bound is None else max(bound,current_bound)
            result.status = status_names.get(m.Status,f'GUROBI_STATUS_{m.Status}')
            if not m.SolCount:
                result.diagnostics = ('Gurobi returned no incumbent; no feasible schedule is claimed',)
                break
            added = _separate(built)
            if not added:
                result.solution,result.schedule = _extract(built)
                result.cmax = result.schedule.cmax
                result.optimal = m.Status==gp.GRB.OPTIMAL and m.MIPGap<=1.e-9
                if m.Status==gp.GRB.OPTIMAL and not result.optimal:
                    result.status = 'GAP_LIMIT'
                break
            if output_flag:
                print(f'TCP MILP round {rounds}: added {added} full safety disjunctions',flush=True)
            result.status = 'TIME_LIMIT'
    except gp.GurobiError as exc:
        result.status = 'GUROBI_ERROR'
        result.diagnostics = (f'Gurobi error {exc.errno}: {exc.message}',)
    except ArithmeticError as exc:
        result.status = 'NUMERIC_FAILURE'
        result.solution,result.schedule,result.cmax = None,None,None
        result.diagnostics = (str(exc),)
    result.runtime,result.refinement_rounds = runtime,rounds
    result.best_bound = bound
    if result.cmax is not None and bound is not None:
        result.mip_gap = max(0.,result.cmax-bound)/max(abs(result.cmax),1.e-10)
    result.model_size = _size(built)
    return result


def solve_milp(taskset, config=TCP_SCIENTIFIC_CONFIG_V1, *, time_limit=600.,threads=4,
               mip_gap=0.,output_flag=True):
    built = None
    started = time.perf_counter()
    try:
        built = build_milp(taskset,config,output_flag=output_flag)
        return solve_built_milp(built,time_limit=time_limit,threads=threads,
            mip_gap=mip_gap,output_flag=output_flag)
    except RuntimeError as exc:
        return MilpResult('GUROBI_UNAVAILABLE',diagnostics=(str(exc),),
            build_runtime=time.perf_counter()-started)
    except Exception as exc:
        gp = _gurobi()
        if isinstance(exc,gp.GurobiError):
            return MilpResult('GUROBI_ERROR',diagnostics=(f'Gurobi error {exc.errno}: {exc.message}',),
                build_runtime=time.perf_counter()-started)
        raise
    finally:
        if built is not None:
            built.close()

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from enum import Enum
import hashlib
import json
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from numba import njit

from mrta_reference.certifier import CertificationReport, certify_schedule
from mrta_reference.model import (
    CanonicalSolution,
    FormalScope,
    OfficialMetrics,
    ParentWeld,
    ScheduleResult,
    ScheduleStatus,
    ScientificConfig,
    SplitKind,
)
from mrta_reference.scheduler import NativeReferenceEvaluator
from mrta_reference.solution import official_metrics
from mrta_reference.geometry import oriented_endpoints
from mrta_reference.tcp_scheduler import (
    tcp_conflict as _iafgi_tcp_conflict, initial_pair_conflict as _iafgi_initial_conflict,
)
from mrta_reference.solution import block_map
from mrta_search.direction import (
    ConstrainedDirectionResult,
    DirectionStatus,
    optimize_directions_with_initial_feasibility,
)


DirectionVectors = tuple[
    tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]
]
CandidateEvaluator = Callable[[CanonicalSolution, ScientificConfig], ScheduleResult]


@njit
def tcp_failure_order(completed, total, end_time):
    """The existing terminal-failure ordering, shared with native VND."""
    return completed, completed/total if total else 0., end_time


@njit
def tcp_operation_progress(operations, total):
    completed, end_time = 0, 0.
    for rows in operations:
        for row in rows:
            completed += int(row[8] == 3.)
        if len(rows):
            end_time = max(end_time, rows[-1,6])
    return tcp_failure_order(completed,total,end_time)


@njit
def iafgi_motion_risk(a, b, r, s, parameters):
    """Soft simultaneous unit-time traversal risk, never a feasibility mask."""
    left, right = np.zeros(9), np.zeros(9)
    left[0], left[6], right[0], right[6] = 1., 1., 1., 1.
    left[1:3], left[3:5] = a[0], a[1]
    right[1:3], right[3:5] = b[0], b[1]
    return 1.0 if _iafgi_tcp_conflict(left,right,r,s,parameters[3],parameters[4],parameters[5]) else 0.0


@njit
def iafgi_start_risk(a, b, r, s, parameters):
    if r < s:
        return 1.0 if _iafgi_initial_conflict(a,b,r,s,parameters) else 0.0
    return 1.0 if _iafgi_initial_conflict(b,a,s,r,parameters) else 0.0


class BaselineStatus(str, Enum):
    COMPLETED = "COMPLETED"
    TIME_LIMIT_NO_FEASIBLE = "TIME_LIMIT_NO_FEASIBLE"
    INITIALIZATION_FAILED = "INITIALIZATION_FAILED"
    CONSTRUCTION_REJECTED = "CONSTRUCTION_REJECTED"
    DIRECTION_INFEASIBLE = "DIRECTION_INFEASIBLE"
    DEADLOCK = "DEADLOCK"
    INFEASIBLE = "INFEASIBLE"
    NUMERIC_FAILURE = "NUMERIC_FAILURE"


@dataclass(frozen=True)
class BaselineBestEvent:
    elapsed: float
    cmax: float
    source: str


@dataclass
class BaselineAccounting:
    candidate_count: int = 0
    cheap_candidate_operations: int = 0
    direction_dp_calls: int = 0
    reference_calls: int = 0
    certifier_calls: int = 0
    construction_rejected: int = 0
    direction_infeasible: int = 0
    remaining_deadlock: int = 0
    initial_tcp_conflict: int = 0
    dispatch_deadlock: int = 0
    native_feasible: int = 0
    infeasible: int = 0
    numeric_failure: int = 0
    scheduler_time: float = 0.0
    certifier_time: float = 0.0
    direction_time: float = 0.0
    local_search_time: float = 0.0
    crossover_time: float = 0.0
    construction_time: float = 0.0
    factorial_local_search_time: float = 0.0
    population_management_time: float = 0.0
    vnd_pass_cap_hits: int = 0
    vnd_candidate_cap_hits: int = 0
    vnd_cache_hits: int = 0
    vnd_unique_calls: int = 0
    vnd_candidate_operations: int = 0
    vnd_move_cache_hits: int = 0
    vnd_priority_bound_rejections: int = 0
    vnd_schedule_bound_prunes: int = 0
    vnd_native_candidate_evaluations: int = 0
    tcp_gi_candidate_evaluations: int = 0
    initialization_reference_limit_hits: int = 0
    population_survival_events: int = 0
    optional_y_mutations_attempted: int = 0
    optional_y_mutations_accepted: int = 0
    factorial_window_cap_hits: int = 0
    factorial_call_cap_hits: int = 0
    wag_variant_cap_hits: int = 0
    route_combination_cap_hits: int = 0
    move_calls: int = 0
    swap_calls: int = 0
    lns_calls: int = 0
    optional_y_toggle_attempts: int = 0
    pattern_transition_proposals: int = 0
    legal_x_pattern_count: int = 0
    x_pattern_proposals: int = 0
    x_pattern_constructed: int = 0
    x_pattern_direction_evaluated: int = 0
    x_pattern_reference_evaluated: int = 0
    x_pattern_certified: int = 0
    x_pattern_accepted: int = 0
    x_pattern_global_best_updates: int = 0
    y_pattern_proposals: int = 0
    y_pattern_constructed: int = 0
    y_pattern_direction_evaluated: int = 0
    y_pattern_reference_evaluated: int = 0
    y_pattern_certified: int = 0
    y_pattern_accepted: int = 0
    y_pattern_global_best_updates: int = 0
    first_x_proposal_time: float | None = None
    first_x_c2_time: float | None = None
    first_x_reference_time: float | None = None
    pattern_transition_trace: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class EvaluatedCandidate:
    status: BaselineStatus
    solution: CanonicalSolution
    directions: DirectionVectors | None
    schedule: ScheduleResult | None
    certification: CertificationReport | None
    metrics: OfficialMetrics | None
    source: str
    completed_at: float
    diagnostics: tuple[str, ...] = ()
    native_scoring: bool = False


@dataclass(frozen=True)
class BaselineResult:
    method_id: str
    status: BaselineStatus
    solution: CanonicalSolution | None
    directions: DirectionVectors | None
    schedule: ScheduleResult | None
    certification: CertificationReport | None
    metrics: OfficialMetrics | None
    best_events: tuple[BaselineBestEvent, ...]
    time_to_first_certified: float | None
    iterations: int
    candidate_count: int
    reference_calls: int
    certifier_calls: int
    initialization_time: float
    search_time: float
    actual_runtime: float
    overshoot: float
    checkpoints: Mapping[float, float | None]
    diagnostics: tuple[str, ...]
    accounting: Mapping[str, int | float]
    best_source: str | None
    scope_id: str
    scope_hash: str
    method_config_hash: str
    termination_reason: str
    initial_candidate: EvaluatedCandidate | None
    initial_reference_calls: int
    timely_best: EvaluatedCandidate | None = None
    tcp_diagnostics: Mapping[str, Any] | None = None

    @property
    def final_certified(self) -> bool:
        return bool(self.certification and self.certification.certified)


def canonical_config_hash(config: Any) -> str:
    payload = asdict(config)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def solution_telemetry(
    solution: CanonicalSolution,
    directions: DirectionVectors,
    config: ScientificConfig,
) -> dict[str, Any]:
    """Return method-independent structural telemetry for one certified seed."""
    blocks = block_map(solution, config)
    process_loads = []
    route_empty = []
    route_hashes = []
    for route in solution.routes:
        process_loads.append(
            sum(config.process_time(blocks[item].length) for item in route.block_ids)
        )
        empty = 0.0
        for index in range(1, len(route.block_ids)):
            previous = blocks[route.block_ids[index - 1]]
            current = blocks[route.block_ids[index]]
            _, previous_end = oriented_endpoints(
                previous, directions[route.robot_id][index - 1]
            )
            current_start, _ = oriented_endpoints(
                current, directions[route.robot_id][index]
            )
            empty += math.dist(previous_end, current_start) / config.empty_speed
        route_empty.append(empty)
        encoded = json.dumps(
            list(route.block_ids), separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        route_hashes.append(hashlib.sha256(encoded).hexdigest())
    return {
        "initial_solution_hash": solution.canonical_hash,
        "initial_pattern_count": len(solution.patterns),
        "initial_optional_split_count": sum(
            pattern.kind.value != "WHOLE" and not pattern.mandatory
            for pattern in solution.patterns
        ),
        "initial_robot_block_counts": [
            len(route.block_ids) for route in solution.routes
        ],
        "initial_robot_process_loads": process_loads,
        "initial_route_proxy_costs": route_empty,
        "initial_route_empty_travel_proxy": route_empty,
        "initial_total_empty_travel_proxy": sum(route_empty),
        "initial_route_hashes": route_hashes,
        "initial_routes": [list(route.block_ids) for route in solution.routes],
        "initial_directions": [list(vector) for vector in directions],
        "initial_patterns": [
            {
                "parent_id": pattern.parent_id,
                "kind": pattern.kind.value,
                "t": pattern.t,
                "point_id": pattern.point_id,
                "mandatory": pattern.mandatory,
            }
            for pattern in solution.patterns
        ],
    }


class CommonBaselineEvaluator:
    """Track complete candidates under the supplied search objective."""

    def __init__(
        self,
        parents: Sequence[ParentWeld],
        config: ScientificConfig,
        scope: FormalScope,
        *,
        time_limit: float,
        checkpoints: Sequence[float] = (5.0, 30.0, 60.0),
        certify: bool = True,
        candidate_evaluator: CandidateEvaluator | None = None,
    ) -> None:
        if time_limit <= 0.0:
            raise ValueError("time_limit must be positive")
        if config.tcp_constraints:
            from mrta_reference.scope import TCP_SCOPE_V1
            scope = TCP_SCOPE_V1
        scope.validate_implemented()
        self.parents = tuple(parents)
        self.config = config
        self.scope = scope
        self.time_limit = float(time_limit)
        self.checkpoint_deadlines = tuple(float(value) for value in checkpoints)
        self.certify = certify
        if candidate_evaluator is not None and certify:
            raise ValueError('method-specific candidate evaluation requires certify=False')
        self.candidate_evaluator = candidate_evaluator
        self.started = time.perf_counter()
        self.deadline = self.started + self.time_limit
        self.accounting = BaselineAccounting()
        self.best: EvaluatedCandidate | None = None
        self.timely_best: EvaluatedCandidate | None = None
        self.best_events: list[BaselineBestEvent] = []
        self.first_certified: float | None = None
        self.failure_diagnostics: list[str] = []
        self.reference_evaluator = NativeReferenceEvaluator(scope)
        self._evaluated_routes: dict[tuple, EvaluatedCandidate] = {}
        self.tcp_phase = 'initialization'
        self.tcp_diagnostics = dict(
            initialization=dict(native_evaluations=0,initial_tcp_conflict=0,dispatch_deadlock=0,feasible=0,numeric_failure=0),
            search=dict(native_evaluations=0,initial_tcp_conflict=0,dispatch_deadlock=0,feasible=0,numeric_failure=0),
            first_failure=None,terminal_failure=None)

    def _count_tcp_outcome(self, outcome):
        counts = self.tcp_diagnostics[self.tcp_phase]
        counts['native_evaluations'] += 1
        counts[outcome] += 1
        field_name = 'native_feasible' if outcome=='feasible' else outcome
        if field_name in ('native_feasible','initial_tcp_conflict','dispatch_deadlock'):
            setattr(self.accounting,field_name,getattr(self.accounting,field_name)+1)

    def _remember_tcp_failure(self, outcome, route_ids, operations):
        """Keep first failure and the most advanced failure, without dispatch."""
        if outcome not in ('initial_tcp_conflict','dispatch_deadlock'):
            return
        completed_welds,completed_posts,next_tasks,next_kinds,ends = [],[],[],[],[]
        for route,ops in zip(route_ids,operations):
            completed_welds.append(sum(kind==2 for kind,_,_ in ops))
            done = sum(kind==3 for kind,_,_ in ops)
            completed_posts.append(done)
            completed_ids={node for kind,node,_ in ops if kind==3}
            next_tasks.append(next((node for node in route if node not in completed_ids),None))
            last_kind = next((kind for kind,_,_ in reversed(ops) if kind!=4),None)
            next_kinds.append(None if done>=len(route) else
                              1 if last_kind is None else 0 if last_kind==3 else last_kind+1)
            ends.append(ops[-1][2] if ops else 0.)
        witness = dict(phase=self.tcp_phase,reason=outcome,
            dispatch_code=1 if outcome=='initial_tcp_conflict' else 2,
            completed_weld_blocks=completed_welds,completed_post_blocks=completed_posts,
            next_tasks=next_tasks,next_operation_kinds=next_kinds,executed_end_times=ends)
        if self.tcp_diagnostics['first_failure'] is None:
            self.tcp_diagnostics['first_failure']=witness
        total=sum(len(route) for route in route_ids)
        completed=sum(completed_posts)
        if self._terminal_failure_improves(completed,total,max(ends,default=0.)):
            self.tcp_diagnostics['terminal_failure']=dict(witness,total_tasks=total,
                completed_tasks=completed,remaining_tasks=total-completed)
            if getattr(self,'_capture_initial_failure_routes',False):
                self._terminal_failure_routes=tuple(tuple(route) for route in route_ids)

    def native_initial_result(self,routes,travel,processing,points,parameters,ids,patterns,directions=None):
        """Memoize this run's existing native kernel; no alternate evaluator.

        Keys retain cuts, actual TCP geometry/durations, parameters and explicit
        directions. Only opt-in initialization paths use this cache.
        """
        from mrta_reference.tcp_scheduler import tcp_select_directions
        from .wag_vns import _priority_arrays
        vectors=(tcp_select_directions(routes,travel,points,parameters) if directions is None else directions)
        key=(tuple(patterns),tuple(float(p) for p in parameters),tuple(tuple(
            (ids[int(n)],*map(float,points[n].ravel()),float(processing[n]),int(bit))
            for n,bit in zip(route,bits)) for route,bits in zip(routes,vectors)))
        if not hasattr(self,'_initial_native_results'):
            self._initial_native_results={}
        if not hasattr(self,'_initial_native_times'):
            self._initial_native_times={}
        if key not in self._initial_native_results:
            started=time.perf_counter()
            native_code=np.full(1,-1,np.int64)
            dispatch_info=np.zeros(10)
            native=_priority_arrays(routes,travel,processing,points,parameters,vectors,
                native_code=native_code,dispatch_info=dispatch_info)
            duration=time.perf_counter()-started
            self.accounting.scheduler_time+=duration
            self._initial_native_times[key]=duration
            self.accounting.reference_calls+=1
            self.observe_tcp_native(native,routes,ids,native_code=int(native_code[0]),dispatch_info=dispatch_info)
            self._initial_native_results[key]=native
        return self._initial_native_results[key]

    def _terminal_failure_improves(self,completed,total,end_time):
        terminal=self.tcp_diagnostics['terminal_failure']
        if terminal is None:
            return True
        previous=terminal['completed_tasks']
        old_total=terminal['total_tasks']
        return tcp_failure_order(completed,total,end_time) > tcp_failure_order(
            previous,old_total,max(terminal['executed_end_times'],default=0.))

    def observe_tcp_vnd(self, state, ids):
        """Merge counts and two brief witnesses from evaluations already done in VND."""
        values,operations,routes,_,counts = state
        phase = self.tcp_diagnostics[self.tcp_phase]
        if len(values)>=14:self._observe_dispatch_cost(values[6:14])
        phase['native_evaluations'] += int(sum(counts))
        for key,count in zip(('initial_tcp_conflict','dispatch_deadlock','feasible','numeric_failure'),counts):
            phase[key] += int(count)
            field = 'native_feasible' if key=='feasible' else key
            if field in ('initial_tcp_conflict','dispatch_deadlock','native_feasible'):
                setattr(self.accounting,field,getattr(self.accounting,field)+int(count))
        for slot in (1,2):
            if math.isnan(values[slot]):
                continue
            offset = 4*slot
            compact = [[(int(op[8]),ids[int(op[7])],float(op[6])) for op in rows]
                       for rows in operations[offset:offset+4]]
            route_ids = [[ids[int(node)] for node in route] for route in routes[offset:offset+4]]
            code=(int(values[3+slot]) if len(values)>3+slot and math.isfinite(values[3+slot]) else
                  2 if any(len(rows) for rows in compact) else 1)
            reason = 'initial_tcp_conflict' if code==1 else 'dispatch_deadlock'
            self._remember_tcp_failure(reason,route_ids,compact)

    def _observe_dispatch_cost(self, values):
        keys=('evaluations','s2_seconds','s3a_seconds','s2_nodes','second_stage_calls',
              's2_time_limits','s2_node_limits','s2_root_feasible')
        costs=self.tcp_diagnostics[self.tcp_phase].setdefault('dispatch_cost',dict.fromkeys(keys,0.))
        for key,value in zip(keys,values):costs[key]+=float(value)

    def observe_tcp_native(self, native, routes, ids, native_code=None,dispatch_info=None):
        """Observe this existing kernel return; never schedule or change fitness."""
        if not self.config.tcp_constraints:
            return
        if dispatch_info is not None:
            info=dispatch_info
            self._observe_dispatch_cost((1.,info[8],info[9],info[2],info[3],
                float(info[1]==5),float(info[1]==3),float(info[1]==0 and info[2]==1)))
        value,_,operations,_ = native
        outcome = ('numeric_failure' if math.isnan(value) else 'feasible' if math.isfinite(value) else
                   'dispatch_deadlock' if any(len(ops) for ops in operations) else 'initial_tcp_conflict')
        if native_code is not None and native_code>=0:
            outcome={0:'feasible',1:'initial_tcp_conflict',2:'dispatch_deadlock',4:'numeric_failure'}.get(native_code,'numeric_failure')
        self._count_tcp_outcome(outcome)
        if outcome in ('initial_tcp_conflict','dispatch_deadlock'):
            completed=sum(int((ops[:,8]==3).sum()) for ops in operations if len(ops))
            total=sum(len(route) for route in routes)
            end_time=max((float(ops[-1,6]) for ops in operations if len(ops)),default=0.)
            if self.tcp_diagnostics['first_failure'] is not None and not self._terminal_failure_improves(completed,total,end_time):
                return
            route_ids = [[ids[int(node)] for node in route] for route in routes]
            compact = [[(int(op[8]),ids[int(op[7])],float(op[6])) for op in ops] for ops in operations]
            self._remember_tcp_failure(outcome,route_ids,compact)

    def observe_tcp_schedule(self, schedule, solution):
        if not self.config.tcp_constraints:
            return
        outcome = ('feasible' if schedule.feasible else 'initial_tcp_conflict' if
                   schedule.status is ScheduleStatus.INFEASIBLE and not schedule.operations else
                   'dispatch_deadlock' if schedule.status is ScheduleStatus.DEADLOCK else 'numeric_failure')
        self._count_tcp_outcome(outcome)
        if outcome in ('initial_tcp_conflict','dispatch_deadlock'):
            completed=sum(op.kind.value=='POST' for op in schedule.operations)
            total=sum(len(route.block_ids) for route in solution.routes)
            end_time=max((op.end_time for op in schedule.operations),default=0.)
            if self.tcp_diagnostics['first_failure'] is not None and not self._terminal_failure_improves(completed,total,end_time):
                return
            codes = {'MOVE':0,'SETUP':1,'WELD':2,'POST':3,'WAIT':4}
            compact = [[(codes[op.kind.value],op.block_id,float(op.end_time)) for op in schedule.operations
                        if op.robot_id==r] for r in range(4)]
            self._remember_tcp_failure(outcome,[list(route.block_ids) for route in solution.routes],compact)

    def start_tcp_search(self):
        if hasattr(self,'_initial_native_times'):
            self._initial_native_times.clear()
        if self.config.tcp_constraints:
            self.tcp_diagnostics['initialization_accounting_snapshot'] = dict(
                reference_calls=self.accounting.reference_calls,
                initial_tcp_conflict=self.accounting.initial_tcp_conflict,
                dispatch_deadlock=self.accounting.dispatch_deadlock,native_feasible=self.accounting.native_feasible,
                local_search_time=self.accounting.local_search_time)
        self.tcp_phase = 'search'

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    @property
    def expired(self) -> bool:
        return time.perf_counter() >= self.deadline

    def reject_construction(self, message: str) -> None:
        self.accounting.construction_rejected += 1
        self.failure_diagnostics.append(message)

    def inject_certified(
        self, candidate: EvaluatedCandidate, *, source: str
    ) -> EvaluatedCandidate:
        """Install an externally certified seed without charging evaluator calls."""
        if (
            candidate.status is not BaselineStatus.COMPLETED
            or candidate.directions is None
            or candidate.schedule is None
            or candidate.certification is None
            or not candidate.certification.certified
            or candidate.metrics is None
        ):
            raise ValueError("common seed must be a certified completed candidate")
        if candidate.solution.parents != self.parents:
            raise ValueError("common seed parents do not match evaluator instance")
        injected = replace(
            candidate,
            source=source,
            completed_at=self.elapsed,
            diagnostics=(),
        )
        self._record_best(injected)
        return injected

    def _record_best(self, candidate: EvaluatedCandidate) -> None:
        if candidate.metrics is None:
            return

        def improves(incumbent):
            if incumbent is None:
                return True
            if candidate.native_scoring:
                return candidate.metrics.cmax < incumbent.metrics.cmax
            return candidate.metrics.compare(incumbent.metrics) < 0

        if candidate.completed_at <= self.time_limit and improves(self.timely_best):
            self.timely_best = candidate
        if self.first_certified is None:
            self.first_certified = candidate.completed_at
        if improves(self.best):
            self.best = candidate
            has_x = any(
                pattern.kind is SplitKind.X_SPLIT
                for pattern in candidate.solution.patterns
            )
            has_y = any(
                pattern.kind is SplitKind.Y_SPLIT
                for pattern in candidate.solution.patterns
            )
            self.accounting.x_pattern_global_best_updates += int(has_x)
            self.accounting.y_pattern_global_best_updates += int(has_y)
            self.best_events.append(
                BaselineBestEvent(candidate.completed_at, candidate.metrics.cmax, candidate.source)
            )

    def evaluate(self, solution: CanonicalSolution, *, source: str,
                 native_schedule: ScheduleResult | None = None) -> EvaluatedCandidate:
        if native_schedule is not None and (self.certify or self.candidate_evaluator is None):
            raise ValueError("precomputed native schedules require an uncertified native evaluator")
        self.accounting.candidate_count += 1
        if self.certify:
            return self._evaluate(solution, source=source)
        # Explicit-direction individuals can share task order but have different
        # timelines. A precomputed result must therefore retain its directions
        # in this ordinary run-local memoization key.
        key = (self.config, self.scope, solution.parents, solution.patterns, solution.routes,
               None if native_schedule is None else tuple(tuple(bits) for bits in native_schedule.directions))
        previous = self._evaluated_routes.get(key)
        if previous is not None:
            return replace(previous, solution=solution, source=source)
        result = self._evaluate(solution, source=source, native_schedule=native_schedule)
        self._evaluated_routes[key] = result
        return result

    def _evaluate(self, solution: CanonicalSolution, *, source: str,
                  native_schedule: ScheduleResult | None = None) -> EvaluatedCandidate:
        has_x = any(pattern.kind is SplitKind.X_SPLIT for pattern in solution.patterns)
        has_y = any(pattern.kind is SplitKind.Y_SPLIT for pattern in solution.patterns)
        self.accounting.x_pattern_constructed += int(has_x)
        self.accounting.y_pattern_constructed += int(has_y)
        directions = ((),) * 4
        if self.candidate_evaluator is None:
            direction_started = time.perf_counter()
            direction: ConstrainedDirectionResult
            try:
                direction = optimize_directions_with_initial_feasibility(solution, self.config)
            except (ArithmeticError, OverflowError, ValueError) as error:
                self.accounting.numeric_failure += 1
                completed = self.elapsed
                self.failure_diagnostics.append(f"{source}: {error}")
                return EvaluatedCandidate(BaselineStatus.NUMERIC_FAILURE, solution, None, None, None, None,
                                          source, completed, (str(error),))
            self.accounting.direction_time += time.perf_counter() - direction_started
            self.accounting.direction_dp_calls += direction.route_dp_calls
            self.accounting.x_pattern_direction_evaluated += int(has_x)
            self.accounting.y_pattern_direction_evaluated += int(has_y)
            directions = direction.directions
            if direction.status is not DirectionStatus.FEASIBLE:
                self.accounting.direction_infeasible += 1
                return EvaluatedCandidate(BaselineStatus.DIRECTION_INFEASIBLE, solution, directions, None, None,
                                          None, source, self.elapsed, direction.diagnostics)

        scheduler_started = time.perf_counter()
        if has_x and self.accounting.first_x_reference_time is None:
            self.accounting.first_x_reference_time = scheduler_started - self.started
        try:
            if self.candidate_evaluator is None:
                schedule = self.reference_evaluator(solution, self.config, orientations=dict(enumerate(directions)))
            else:
                schedule = (native_schedule if native_schedule is not None
                            else self.candidate_evaluator(solution, self.config))
                directions = schedule.directions
        except (ArithmeticError, OverflowError, ValueError) as error:
            schedule = ScheduleResult(
                ScheduleStatus.NUMERIC_FAILURE,
                diagnostics=(str(error),),
                directions=directions,
                reference_policy_id=self.scope.reference_scheduler_policy_id,
                scope_id=self.scope.scope_id,
                scope_hash=self.scope.scope_hash,
            )
        self.accounting.scheduler_time += time.perf_counter() - scheduler_started
        self.accounting.reference_calls += int(native_schedule is None)
        if native_schedule is None:
            self.observe_tcp_schedule(schedule,solution)
        self.accounting.x_pattern_reference_evaluated += int(has_x)
        self.accounting.y_pattern_reference_evaluated += int(has_y)
        if schedule.status is ScheduleStatus.DEADLOCK:
            self.accounting.remaining_deadlock += 1
            return EvaluatedCandidate(
                BaselineStatus.DEADLOCK,
                solution,
                directions,
                schedule,
                None,
                None,
                source,
                self.elapsed,
                schedule.diagnostics,
            )
        if schedule.status is ScheduleStatus.INFEASIBLE:
            self.accounting.infeasible += 1
            return EvaluatedCandidate(
                BaselineStatus.INFEASIBLE,
                solution,
                directions,
                schedule,
                None,
                None,
                source,
                self.elapsed,
                schedule.diagnostics,
            )
        if schedule.status is not ScheduleStatus.FEASIBLE:
            self.accounting.numeric_failure += 1
            return EvaluatedCandidate(
                BaselineStatus.NUMERIC_FAILURE,
                solution,
                directions,
                schedule,
                None,
                None,
                source,
                self.elapsed,
                schedule.diagnostics,
            )

        certification = None
        if self.certify:
            cert_started = time.perf_counter()
            certification = certify_schedule(solution, schedule, self.config, scope=self.scope)
            self.accounting.certifier_time += time.perf_counter() - cert_started
            self.accounting.certifier_calls += 1
        if certification is not None and not certification.certified:
            self.accounting.numeric_failure += 1
            schedule = replace(
                schedule,
                status=ScheduleStatus.NUMERIC_FAILURE,
                cmax=None,
                diagnostics=(
                    "common baseline certification failure: "
                    + "; ".join(certification.errors),
                ),
            )
            result = EvaluatedCandidate(
                BaselineStatus.NUMERIC_FAILURE,
                solution,
                directions,
                schedule,
                certification,
                None,
                source,
                self.elapsed,
                schedule.diagnostics,
            )
            self.failure_diagnostics.extend(result.diagnostics)
            return result

        metrics = official_metrics(solution, schedule, self.config)
        self.accounting.x_pattern_certified += int(has_x and self.certify)
        self.accounting.y_pattern_certified += int(has_y and self.certify)
        self.accounting.x_pattern_accepted += int(has_x)
        self.accounting.y_pattern_accepted += int(has_y)
        result = EvaluatedCandidate(
            BaselineStatus.COMPLETED,
            solution,
            directions,
            schedule,
            certification,
            metrics,
            source,
            self.elapsed,
            (),
            native_scoring=self.candidate_evaluator is not None,
        )
        self._record_best(result)
        return result

    def checkpoint_values(self) -> dict[float, float | None]:
        return {
            deadline: min(
                (event.cmax for event in self.best_events if event.elapsed <= deadline),
                default=None,
            )
            if deadline <= self.time_limit
            else None
            for deadline in self.checkpoint_deadlines
        }

    def finish(
        self,
        *,
        method_id: str,
        method_config_hash: str,
        iterations: int,
        initialization_time: float,
        termination_reason: str = "COMPLETED_OTHER",
        initial_candidate: EvaluatedCandidate | None = None,
        initial_reference_calls: int = 0,
        diagnostics: Sequence[str] = (),
    ) -> BaselineResult:
        runtime = self.elapsed
        best = self.best
        if best is not None:
            status = BaselineStatus.COMPLETED
        elif self.accounting.numeric_failure:
            status = BaselineStatus.NUMERIC_FAILURE
        elif self.accounting.candidate_count == 0 or termination_reason == 'INITIALIZATION_ONLY':
            status = BaselineStatus.INITIALIZATION_FAILED
        else:
            status = BaselineStatus.TIME_LIMIT_NO_FEASIBLE
        return BaselineResult(
            timely_best=self.timely_best,
            method_id=method_id,
            status=status,
            solution=None if best is None else best.solution,
            directions=None if best is None else best.directions,
            schedule=None if best is None else best.schedule,
            certification=None if best is None else best.certification,
            metrics=None if best is None else best.metrics,
            best_events=tuple(self.best_events),
            time_to_first_certified=self.first_certified,
            iterations=iterations,
            candidate_count=self.accounting.candidate_count,
            reference_calls=self.accounting.reference_calls,
            certifier_calls=self.accounting.certifier_calls,
            initialization_time=initialization_time,
            search_time=max(0.0, runtime - initialization_time),
            actual_runtime=runtime,
            overshoot=max(0.0, runtime - self.time_limit),
            checkpoints=self.checkpoint_values(),
            diagnostics=tuple(diagnostics) + tuple(self.failure_diagnostics),
            accounting=asdict(self.accounting),
            best_source=None if best is None else best.source,
            scope_id=self.scope.scope_id,
            scope_hash=self.scope.scope_hash,
            method_config_hash=method_config_hash,
            termination_reason=termination_reason,
            initial_candidate=initial_candidate,
            initial_reference_calls=initial_reference_calls,
            tcp_diagnostics=({**self.tcp_diagnostics, 'available':True,
                'initialization_feasible':initial_candidate is not None,'final_feasible':best is not None,
                'initial_reference_calls':initial_reference_calls,
                'search_reference_calls':self.accounting.reference_calls-initial_reference_calls,
                'initialization_vnd_runtime_s':self.tcp_diagnostics.get('initialization_accounting_snapshot',{}).get(
                    'local_search_time',self.accounting.local_search_time),
                'search_vnd_runtime_s':self.accounting.local_search_time-self.tcp_diagnostics.get(
                    'initialization_accounting_snapshot',{}).get('local_search_time',self.accounting.local_search_time)}
                if self.config.tcp_constraints else None),
        )

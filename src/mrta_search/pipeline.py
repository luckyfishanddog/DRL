from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
import math
import random
import time
from pathlib import Path

from mrta_exact import EXACT_Y_SCOPE_CURRENT_SEMANTICS
from mrta_exact import ExactResult, ExactSolveStatus, exact_schedule_from_templates
from mrta_reference.certifier import CertificationReport, certify_schedule
from mrta_reference.model import (
    CandidateMove,
    CanonicalSolution,
    OfficialMetrics,
    ParentWeld,
    MoveType,
    ScheduleResult,
    ScheduleStatus,
    ScientificConfig,
    SplitKind,
)
from mrta_reference.scheduler import (
    NativeReferenceEvaluator,
    HardDeadlineReferenceEvaluator,
    ReferenceDeadlineExceeded,
    reference_schedule,
    resolve_reference_evaluator,
)
from mrta_reference.model import FormalScope, RunScientificIdentity, DEVELOPMENT_NO_REPAIR_V1
from mrta_reference.scope import FORMAL_SCOPE_V2, scope_for_config
from mrta_reference.provenance import (
    SourceProvenance,
    SourceProvenanceError,
    resolve_source_provenance,
)
from mrta_reference.scheduler import build_operation_templates, build_robot_routes
from mrta_reference.solution import block_map, official_metrics

from .direction import (
    ConstrainedDirectionResult,
    DirectionVectors,
    optimize_directions_with_initial_feasibility,
    refine_directions_bounded,
)
from .initialization import (
    InitializationResult,
    InitializationStatus,
    InitializationStrategy,
    JRRBCandidate,
    JRRBConstruction,
    build_joint_rail_region_rebuild_candidates,
    build_initial_solution,
)
from .lns import (
    AdaptiveOperatorState,
    CandidateSourceKind,
    CompleteCandidateIdentity,
    CompleteSearchCandidate,
    DestroyOperator,
    RepairOperator,
    CRRR_OPERATOR,
    atomic_complete_candidate,
    build_crrr_candidate,
    destroy_parents,
    destroy_size,
    lns_pair,
    repair_partial_state,
)
from .neighborhood import (
    ScreenedCandidate,
    candidate_key_order,
    generate_raw_attempts,
    screen_raw_attempts,
)
from .stats import ACTIVE_MOVE_TYPES, SearchStats
from .coordination_risk import CoordinationRisk, coordination_risk


REFERENCE_POLICY_ID = DEVELOPMENT_NO_REPAIR_V1
SA_OI_ALNS_V2_METHOD_ID = "SA_OI_ALNS_V2"
# Phase4-1A native 60s development smoke; generic SearchConfig keeps historical M64.
SA_OI_ALNS_V2_PRODUCTION_POOL_SIZE = 192
PATTERN_TRANSITION_BALANCED_FAMILY_V1 = "PATTERN_TRANSITION_BALANCED_FAMILY_V1"
V2_C2_PATTERN_FAMILY_STRATIFIED_V1 = "V2_C2_PATTERN_FAMILY_STRATIFIED_V1"
V2_C4_FAMILY_EXPLORE_EXPLOIT_V1 = "V2_C4_FAMILY_EXPLORE_EXPLOIT_V1"
BASELINE_C2 = "BASELINE_C2"
COORDINATION_AWARE_C2 = "COORDINATION_AWARE_C2"
CRRR_ACCESS_C2 = "CRRR_ACCESS_C2"
JRRB_OPERATOR = "JRRB"
DECISION_FAMILIES = ("STRUCTURAL", "TARGET_WHOLE", "TARGET_Y", "TARGET_X")


@dataclass(frozen=True)
class SearchConfig:
    m: int = 64
    kdp: int = 8
    kref: int = 2
    insertion_limit: int = 8
    construction_budget: int = 4
    kinit_ref: int = 2
    feasibility_bootstrap_budget: int = 1
    initialization_clearance_aware: bool = False
    initialization_region_cooperative: bool = False
    initialization_same_rail_boundary_rebalance: bool = False
    initialization_coordination_route_reorder: bool = False
    c2_mode: str = BASELINE_C2
    m_atomic: int | None = None
    m_lns: int = 16
    kref_total: int = 4
    destroy_rho: float = 0.15
    destroy_q_min: int = 2
    destroy_q_max: int = 8
    repair_insertion_limit: int = 8
    repair_evaluation_cap: int = 4096
    adaptive_reaction: float = 0.2
    adaptive_segment_length: int = 20
    reward_global_best: float = 8.0
    reward_accepted_improvement: float = 4.0
    reward_accepted_non_improvement: float = 1.0
    reward_rejected: float = 0.0
    reward_evaluation_failed: float = 0.0
    direction_refinement_budget: int = 4
    t0: float = 0.05
    cooling_rate: float = 0.995
    tmin: float = 1.0e-6
    max_iterations: int = 100
    time_limit: float | None = None
    hard_reference_deadline: bool = False
    certify: bool = True
    checkpoints: tuple[float, ...] = (1.0, 5.0, 30.0)
    enable_two_opt_star: bool = False
    enable_crrr: bool = False
    crrr_attempts: int = 8
    lns_incremental_scoring: bool = False
    enable_jrrb: bool = False
    jrrb_max_candidates: int = 16
    jrrb_kdp: int = 8
    jrrb_kref: int = 2

    def __post_init__(self) -> None:
        if not (1 <= self.kref <= self.kdp <= self.m):
            raise ValueError("require 1 <= Kref <= Kdp <= M")
        if self.insertion_limit < 2:
            raise ValueError("I_init must be at least 2")
        if not (1 <= self.construction_budget <= 5):
            raise ValueError(
                "B_init_pool must be between 1 and 5"
            )
        if not (1 <= self.kinit_ref <= self.construction_budget):
            raise ValueError("require 1 <= Kinit_ref <= B_init_pool")
        if self.feasibility_bootstrap_budget not in (0, 1):
            raise ValueError("B_init_bootstrap must be 0 or 1")
        if self.c2_mode not in (BASELINE_C2, COORDINATION_AWARE_C2, CRRR_ACCESS_C2):
            raise ValueError("unknown C2 mode")
        atomic = self.m - self.m_lns if self.m_atomic is None else self.m_atomic
        if min(atomic, self.m_lns) < 0 or atomic + self.m_lns > self.m:
            raise ValueError("atomic + LNS attempts must not exceed M")
        if self.kref_total < self.kref:
            raise ValueError("Kref_total must be at least Kref")
        if self.destroy_q_min < 1 or self.destroy_q_max < self.destroy_q_min:
            raise ValueError("invalid destroy q bounds")
        if self.repair_insertion_limit < 2 or self.repair_evaluation_cap < 1:
            raise ValueError("invalid repair bounds")
        if self.adaptive_segment_length < 1 or not (0.0 < self.adaptive_reaction <= 1.0):
            raise ValueError("invalid adaptive configuration")
        if self.direction_refinement_budget < 0:
            raise ValueError("Bdir must be non-negative")
        if self.t0 < 0.0 or self.tmin < 0.0:
            raise ValueError("temperatures must be non-negative")
        if not (0.0 < self.cooling_rate <= 1.0):
            raise ValueError("cooling_rate must be in (0,1]")
        if self.max_iterations < 0:
            raise ValueError("max_iterations must be non-negative")
        if self.time_limit is not None and self.time_limit < 0.0:
            raise ValueError("time_limit must be non-negative")
        if not (0 <= self.crrr_attempts <= 8):
            raise ValueError("CRRR attempts must be in 0..8")
        if self.enable_crrr and self.crrr_attempts > self.m_lns:
            raise ValueError("CRRR attempts must replace existing LNS attempts")
        if not 0 <= self.jrrb_max_candidates <= 16:
            raise ValueError("JRRB complete-candidate cap must be in 0..16")
        if not 0 <= self.jrrb_kref <= self.jrrb_kdp <= 8:
            raise ValueError("require 0 <= JRRB Kref <= Kdp <= 8")
        if self.enable_jrrb and not self.initialization_region_cooperative:
            raise ValueError("JRRB requires REGION cooperative initialization")
        if (
            self.initialization_same_rail_boundary_rebalance
            and not self.initialization_region_cooperative
        ):
            raise ValueError("same-rail initialization requires REGION cooperative initialization")
        if (
            self.initialization_coordination_route_reorder
            and not self.initialization_region_cooperative
        ):
            raise ValueError("coordination-route initialization requires REGION cooperative initialization")
        if (
            self.initialization_coordination_route_reorder
            and self.initialization_same_rail_boundary_rebalance
        ):
            raise ValueError("same-rail and coordination-route initializations share one slot")


@dataclass(frozen=True)
class DirectionEvaluatedCandidate:
    screened: CompleteSearchCandidate | ScreenedCandidate
    cheap_rank: int
    direction: ConstrainedDirectionResult

    @property
    def rerank_key(self) -> tuple[object, ...]:
        identity = (
            self.screened.candidate_identity
            if isinstance(self.screened, CompleteSearchCandidate)
            else candidate_key_order(self.screened.candidate.key)
        )
        return (
            self.screened.projected_process_makespan,
            math.inf
            if self.direction.total_empty_travel is None
            else self.direction.total_empty_travel,
            self.screened.split_count_delta,
            self.cheap_rank,
            identity,
        )


@dataclass(frozen=True)
class ReferenceEvaluatedCandidate:
    direction_candidate: DirectionEvaluatedCandidate
    schedule: ScheduleResult
    certification: CertificationReport | None
    metrics: OfficialMetrics | None
    cache_hit: bool = False


@dataclass(frozen=True)
class IterationResult:
    c1_candidates: tuple[ScreenedCandidate, ...]
    complete_candidates: tuple[CompleteSearchCandidate, ...]
    c3_candidates: tuple[DirectionEvaluatedCandidate, ...]
    c4_candidates: tuple[ReferenceEvaluatedCandidate, ...]
    proposal: ReferenceEvaluatedCandidate | None


class SearchStatus(str, Enum):
    COMPLETED = "COMPLETED"
    INITIALIZATION_FAILED = "INITIALIZATION_FAILED"
    NUMERIC_FAILURE = "NUMERIC_FAILURE"


@dataclass(frozen=True)
class SearchResult:
    status: SearchStatus
    best_solution: CanonicalSolution | None
    best_directions: DirectionVectors | None
    best_schedule: ScheduleResult | None
    best_metrics: OfficialMetrics | None
    final_certification: CertificationReport | None
    initialization: InitializationResult
    stats: SearchStats
    anytime: dict[float, dict[str, object]]
    runtime: float
    termination_reason: str


@dataclass(frozen=True)
class MicroGapResult:
    c_star: float
    c_coord: float
    c_ref: float
    search_gap: float
    scheduler_gap: float
    total_gap: float


def cscale_for(parents: Sequence[ParentWeld], config: ScientificConfig) -> float:
    return max(
        1.0,
        sum(config.process_time(parent.length) for parent in parents) / 4.0,
    )


def temperature(config: SearchConfig, reference_count: int) -> float:
    return max(config.tmin, config.t0 * (config.cooling_rate**reference_count))


def sa_accept(
    current_cmax: float,
    new_cmax: float,
    *,
    temperature_value: float,
    cscale: float,
    rng: random.Random,
) -> tuple[bool, float, float | None]:
    epsilon = 1.0e-9 * max(1.0, abs(current_cmax), abs(new_cmax))
    if new_cmax <= current_cmax + epsilon:
        return True, 1.0, None
    if temperature_value <= 0.0:
        return False, 0.0, None
    probability = math.exp(
        -(new_cmax - current_cmax) / (temperature_value * cscale)
    )
    draw = rng.random()
    return draw < probability, probability, draw


def rerank_c3(
    candidates: Sequence[DirectionEvaluatedCandidate], kref: int
) -> tuple[DirectionEvaluatedCandidate, ...]:
    return tuple(sorted(candidates, key=lambda item: item.rerank_key)[:kref])


def decision_family(candidate: CompleteSearchCandidate | ScreenedCandidate | CandidateMove) -> str:
    """Read historical transition families; no split move is generated now."""
    if isinstance(candidate, CompleteSearchCandidate):
        move = candidate.atomic_move
    elif isinstance(candidate, ScreenedCandidate):
        move = candidate.candidate
    else:
        move = candidate
    if move is None:
        return "STRUCTURAL"
    if move.key.move_type is MoveType.SPLIT_DEACTIVATE:
        return "TARGET_WHOLE"
    if move.split_pattern is not None:
        return {
            SplitKind.WHOLE: "TARGET_WHOLE",
            SplitKind.Y_SPLIT: "TARGET_Y",
            SplitKind.X_SPLIT: "TARGET_X",
        }[move.split_pattern.kind]
    return "STRUCTURAL"


def select_c2_by_family(candidates, kdp: int, *, seed: int, iteration: int):
    ranked = sorted(candidates, key=lambda item: item.cheap_score)
    families = DECISION_FAMILIES
    if kdp < len(families):
        offset = (seed + iteration) % len(families)
        families = families[offset:] + families[:offset]
    selected = []
    for family in families:
        candidate = next((row for row in ranked if decision_family(row) == family), None)
        if candidate is not None and len(selected) < kdp:
            selected.append(candidate)
    selected_ids = {id(row) for row in selected}
    selected.extend(row for row in ranked if id(row) not in selected_ids)
    return tuple(selected[:kdp])


@dataclass(frozen=True)
class CRRRAccessResult:
    """Deterministic C2 result plus access-gate diagnostics."""

    selected: tuple[CompleteSearchCandidate, ...]
    competitive: tuple[CompleteSearchCandidate, ...]
    rejected_count: int
    injected: CompleteSearchCandidate | None = None
    replaced: CompleteSearchCandidate | None = None


def _projected_process_makespan(
    solution: CanonicalSolution,
    config: ScientificConfig,
) -> float:
    blocks = block_map(solution, config)
    return max(
        sum(config.process_time(blocks[block_id].length) for block_id in route.block_ids)
        for route in solution.routes
    )


def _metric_comparison(left, right, epsilon: float) -> tuple[int, int]:
    improvements = sum(a < b - epsilon for a, b in zip(left, right))
    regressions = sum(a > b + epsilon for a, b in zip(left, right))
    return improvements, regressions


def select_c2_crrr_access(
    candidates,
    kdp: int,
    current: CanonicalSolution,
    current_schedule: ScheduleResult,
    config: ScientificConfig,
    *,
    seed: int,
    iteration: int,
) -> CRRRAccessResult:
    """Give at most one coordination-competitive CRRR candidate C2 access.

    The baseline family representatives remain protected. Every comparison
    uses the same pre-direction quantities for CRRR and non-CRRR candidates:
    projected process makespan, local travel change, static same-rail overlap,
    and first-task order excess. No direction or reference result is read.
    """
    baseline = select_c2_by_family(
        candidates, kdp, seed=seed, iteration=iteration,
    )
    if not baseline or kdp <= 0:
        return CRRRAccessResult(tuple(baseline), (), 0)
    ranked = tuple(sorted(candidates, key=lambda item: item.cheap_score))
    crrr = tuple(
        candidate for candidate in ranked
        if isinstance(candidate, CompleteSearchCandidate)
        and dict(candidate.provenance).get("operator") == CRRR_OPERATOR
    )
    baseline_ids = {id(candidate) for candidate in baseline}
    if not crrr:
        return CRRRAccessResult(tuple(baseline), (), len(crrr))

    epsilon = config.numeric_epsilon
    current_risk = coordination_risk(current, config)
    current_metrics = (
        _projected_process_makespan(current, config),
        0.0,
        current_risk.same_rail_overlap,
        current_risk.first_task_order_excess,
    )
    current_cmax = current_schedule.cmax
    if current_cmax is None:
        return CRRRAccessResult(tuple(baseline), (), len(crrr))

    candidate_metrics: dict[int, tuple[float, float, float, float]] = {}
    competitive = []
    for candidate in crrr:
        risk = coordination_risk(candidate.solution, config)
        metrics = (
            candidate.projected_process_makespan,
            candidate.local_directed_travel_delta,
            risk.same_rail_overlap,
            risk.first_task_order_excess,
        )
        candidate_metrics[id(candidate)] = metrics
        improvements, regressions = _metric_comparison(
            metrics, current_metrics, epsilon,
        )
        if (
            candidate.projected_process_makespan <= current_cmax + epsilon
            and improvements >= 2
            and regressions <= 1
        ):
            competitive.append(candidate)
    if not competitive:
        return CRRRAccessResult(tuple(baseline), (), len(crrr))
    if any(id(candidate) in baseline_ids for candidate in crrr):
        return CRRRAccessResult(
            tuple(baseline), tuple(competitive), len(crrr) - len(competitive),
        )

    protected_ids: set[int] = set()
    for family in DECISION_FAMILIES:
        representative = next(
            (candidate for candidate in ranked if decision_family(candidate) == family),
            None,
        )
        if representative is not None and id(representative) in baseline_ids:
            protected_ids.add(id(representative))
    replaceable = [
        candidate for candidate in baseline if id(candidate) not in protected_ids
    ]
    if not replaceable:
        return CRRRAccessResult(tuple(baseline), tuple(competitive), len(crrr) - len(competitive))

    competitive.sort(key=lambda candidate: (
        _metric_comparison(candidate_metrics[id(candidate)], current_metrics, epsilon)[1],
        -_metric_comparison(candidate_metrics[id(candidate)], current_metrics, epsilon)[0],
        candidate_metrics[id(candidate)][2] + candidate_metrics[id(candidate)][3],
        candidate_metrics[id(candidate)][0],
        candidate_metrics[id(candidate)][1],
        candidate.candidate_identity,
    ))
    victim_metrics: dict[int, tuple[float, float, float, float]] = {}
    for candidate in replaceable:
        risk = coordination_risk(candidate.solution, config)
        victim_metrics[id(candidate)] = (
            candidate.projected_process_makespan,
            candidate.local_directed_travel_delta,
            risk.same_rail_overlap,
            risk.first_task_order_excess,
        )
    choices = []
    for challenger_index, challenger in enumerate(competitive):
        for victim_index, victim in enumerate(baseline):
            if victim not in replaceable:
                continue
            improvements, regressions = _metric_comparison(
                candidate_metrics[id(challenger)], victim_metrics[id(victim)], epsilon,
            )
            if improvements >= 2 and regressions <= 2:
                choices.append((
                    -improvements,
                    regressions,
                    challenger_index,
                    -victim_index,
                    challenger.candidate_identity,
                    challenger,
                    victim,
                ))
    if not choices:
        return CRRRAccessResult(tuple(baseline), tuple(competitive), len(crrr) - len(competitive))
    *_, injected, replaced = min(choices)
    selected = list(baseline)
    selected[selected.index(replaced)] = injected
    return CRRRAccessResult(
        tuple(selected), tuple(competitive), len(crrr) - len(competitive),
        injected, replaced,
    )


def select_c2_coordination_aware(
    candidates,
    kdp: int,
    config: ScientificConfig,
    *,
    seed: int,
    iteration: int,
    coordination_slots: int = 2,
):
    """Retain family/cheap-score access and diversify at most two slots.

    Risk candidates must remain within the baseline Top-K processing-load
    cutoff and be Pareto-undominated on projected load, static overlap and
    first-task order excess. No oracle or downstream evaluation is used.
    """
    ranked = tuple(sorted(candidates, key=lambda item: item.cheap_score))
    if kdp <= 0 or not ranked:
        return ()
    coordination_slots = min(max(0, coordination_slots), kdp)
    selected = []
    selected_ids: set[int] = set()
    families = DECISION_FAMILIES
    if kdp < len(families):
        offset = (seed + iteration) % len(families)
        families = families[offset:] + families[:offset]
    for family in families:
        candidate = next((row for row in ranked if decision_family(row) == family), None)
        if candidate is not None and len(selected) < kdp:
            selected.append(candidate)
            selected_ids.add(id(candidate))
    baseline_slots = max(len(selected), kdp - coordination_slots)
    for candidate in ranked:
        if len(selected) >= baseline_slots:
            break
        if id(candidate) not in selected_ids:
            selected.append(candidate)
            selected_ids.add(id(candidate))
    baseline_cutoff = max(
        candidate.projected_process_makespan
        for candidate in ranked[: min(kdp, len(ranked))]
    )
    eligible = tuple(
        candidate for candidate in ranked
        if id(candidate) not in selected_ids
        and candidate.projected_process_makespan
        <= baseline_cutoff + config.numeric_epsilon
    )
    risks: dict[int, CoordinationRisk] = {
        id(candidate): coordination_risk(candidate.solution, config)
        for candidate in eligible
    }
    pareto = []
    for candidate in eligible:
        risk = risks[id(candidate)]
        dominated = any(
            other.projected_process_makespan
            <= candidate.projected_process_makespan + config.numeric_epsilon
            and risks[id(other)].same_rail_overlap
            <= risk.same_rail_overlap + config.numeric_epsilon
            and risks[id(other)].first_task_order_excess
            <= risk.first_task_order_excess + config.numeric_epsilon
            and (
                other.projected_process_makespan
                < candidate.projected_process_makespan - config.numeric_epsilon
                or risks[id(other)].same_rail_overlap
                < risk.same_rail_overlap - config.numeric_epsilon
                or risks[id(other)].first_task_order_excess
                < risk.first_task_order_excess - config.numeric_epsilon
            )
            for other in eligible if other is not candidate
        )
        if not dominated:
            pareto.append(candidate)
    pareto.sort(key=lambda candidate: (
        risks[id(candidate)].total,
        risks[id(candidate)].same_rail_overlap,
        risks[id(candidate)].first_task_order_excess,
        candidate.cheap_score,
    ))
    for candidate in pareto:
        if len(selected) >= kdp:
            break
        selected.append(candidate)
        selected_ids.add(id(candidate))
    for candidate in ranked:
        if len(selected) >= kdp:
            break
        if id(candidate) not in selected_ids:
            selected.append(candidate)
            selected_ids.add(id(candidate))
    return tuple(selected)


def select_c4_by_family(candidates, kref: int, *, seed: int, iteration: int):
    ranked = sorted(candidates, key=lambda item: item.rerank_key)
    if kref <= 1 or len(ranked) <= 1:
        return tuple(ranked[:kref])
    selected = [ranked[0]]
    offset = (seed + iteration) % len(DECISION_FAMILIES)
    for family in DECISION_FAMILIES[offset:] + DECISION_FAMILIES[:offset]:
        candidate = next((row for row in ranked if row is not selected[0]
                          and decision_family(row.screened) == family), None)
        if candidate is not None:
            selected.append(candidate)
            break
    selected_ids = {id(row) for row in selected}
    selected.extend(row for row in ranked if id(row) not in selected_ids)
    return tuple(selected[:kref])


def _proposal(
    candidates: Sequence[ReferenceEvaluatedCandidate],
) -> ReferenceEvaluatedCandidate | None:
    feasible = [item for item in candidates if item.metrics is not None]
    if not feasible:
        return None
    best = feasible[0]
    for item in feasible[1:]:
        assert best.metrics is not None and item.metrics is not None
        comparison = item.metrics.compare(best.metrics)
        if comparison < 0 or (
            comparison == 0
            and _complete_identity(item.direction_candidate.screened)
            < _complete_identity(best.direction_candidate.screened)
        ):
            best = item
    return best


def _complete_identity(
    candidate: CompleteSearchCandidate | ScreenedCandidate,
) -> tuple[object, ...] | object:
    if isinstance(candidate, CompleteSearchCandidate):
        return candidate.candidate_identity
    return candidate_key_order(candidate.candidate.key)


def _solution_of(
    candidate: CompleteSearchCandidate | ScreenedCandidate,
) -> CanonicalSolution:
    return candidate.solution


def _family_of(candidate: CompleteSearchCandidate | ScreenedCandidate) -> str:
    if isinstance(candidate, CompleteSearchCandidate):
        return candidate.source_kind.value
    return CandidateSourceKind.ATOMIC.value


def _move_name(candidate: CompleteSearchCandidate | ScreenedCandidate) -> str | None:
    if isinstance(candidate, CompleteSearchCandidate):
        return (
            None
            if candidate.atomic_move is None
            else candidate.atomic_move.key.move_type.value
        )
    return candidate.candidate.key.move_type.value


def _is_crrr(candidate: CompleteSearchCandidate | ScreenedCandidate) -> bool:
    return (
        isinstance(candidate, CompleteSearchCandidate)
        and dict(candidate.provenance).get("operator") == CRRR_OPERATOR
    )


def _x_patterns(solution: CanonicalSolution):
    return tuple(
        pattern for pattern in solution.patterns if pattern.kind is SplitKind.X_SPLIT
    )


def _y_patterns(solution: CanonicalSolution):
    return tuple(
        pattern for pattern in solution.patterns if pattern.kind is SplitKind.Y_SPLIT
    )


ReferenceEvaluator = Callable[..., ScheduleResult]


def generate_candidate_pool(
    current, current_directions, config, search_config, stats, *, seed,
    current_schedule=None, adaptive_state=None, scope=None, enable_x_split=False,
    atomic_budget=None, lns_budget=None, atomic_offset=0, lns_offset=0,
    lns_rng=None, seen_solutions=None, observer=None,
):
    """Shared production generator; explicit cursors continue a shadow attempt stream."""
    atomic_budget = atomic_budget if atomic_budget is not None else (
        search_config.m
        if current_schedule is None
        else (
            search_config.m - search_config.m_lns
            if search_config.m_atomic is None
            else search_config.m_atomic
        )
    )
    raw = generate_raw_attempts(
        current,
        config,
        m=atomic_budget,
        start_attempt=atomic_offset,
        seed=seed,
        stats=stats,
        moves=(
            ACTIVE_MOVE_TYPES + (MoveType.TWO_OPT_STAR,)
            if search_config.enable_two_opt_star
            else ACTIVE_MOVE_TYPES
        ),
        enable_x_split=enable_x_split,
        scope=scope,
    )
    stats.attempted_by_family[CandidateSourceKind.ATOMIC.value] += len(raw)
    stats.constructed_by_family[CandidateSourceKind.ATOMIC.value] += sum(
        attempt.candidate is not None for attempt in raw
    )
    for attempt in raw:
        pattern = None if attempt.candidate is None else attempt.candidate.split_pattern
        if attempt.candidate is not None:
            stats.decision_family_funnel[decision_family(attempt.candidate)]["generated"] += 1
        if pattern is not None and pattern.kind is SplitKind.X_SPLIT:
            stats.mark_first_x("proposal")
            stats.x_pattern_candidates_generated += 1
            if pattern.point_id is not None:
                stats.x_pattern_source_counts[pattern.point_id] += 1
        if pattern is not None and pattern.kind is SplitKind.Y_SPLIT:
            stats.y_pattern_candidates_generated += 1
    screened = screen_raw_attempts(
        current,
        current_directions,
        raw,
        config,
        stats,
        observer=observer,
        enable_x_split=enable_x_split,
        scope=scope,
    )
    stats.x_pattern_candidates_cheap_feasible += sum(
        bool(_x_patterns(item.solution)) for item in screened
    )
    stats.y_pattern_candidates_cheap_feasible += sum(
        bool(_y_patterns(item.solution)) for item in screened
    )
    complete: list[CompleteSearchCandidate] = []
    seen_solutions = {current.canonical_hash} if seen_solutions is None else seen_solutions
    for item in screened:
        stats.decision_family_funnel[decision_family(item)]["constructed"] += 1
        candidate = atomic_complete_candidate(current, current_directions, item, config)
        if candidate.solution.canonical_hash in seen_solutions:
            stats.duplicates += 1
            continue
        seen_solutions.add(candidate.solution.canonical_hash)
        complete.append(candidate)
        stats.decision_family_funnel[decision_family(candidate)]["cheap_valid"] += 1
        stats.valid_by_family[CandidateSourceKind.ATOMIC.value] += 1

    lns_budget = search_config.m_lns if lns_budget is None else lns_budget
    if current_schedule is not None and lns_budget:
        if adaptive_state is None:
            adaptive_state = AdaptiveOperatorState(
                search_config.adaptive_reaction,
                search_config.adaptive_segment_length,
            )
        if lns_rng is None:
            lns_rng = random.Random(seed + 7_919_119 * (current.revision + 1))
        q = destroy_size(
            len(current.parents),
            rho=search_config.destroy_rho,
            q_min=search_config.destroy_q_min,
            q_max=search_config.destroy_q_max,
        )
        crrr_budget = search_config.crrr_attempts if search_config.enable_crrr else 0
        original_lns_budget = lns_budget - crrr_budget
        for ordinal in range(lns_offset, lns_offset + original_lns_budget):
            stats.decision_family_funnel["STRUCTURAL"]["generated"] += 1
            stats.raw_attempts += 1
            stats.attempted_by_family[CandidateSourceKind.LNS_REPAIRED.value] += 1
            stats.original_lns_attempted += 1
            pair = adaptive_state.select(lns_rng)
            generation_started = time.perf_counter()
            partial = destroy_parents(
                current,
                current_schedule,
                pair[0],
                q=q,
                seed=seed + 104_729 * ordinal,
                config=config,
            )
            repair_started = time.perf_counter()
            repaired = repair_partial_state(
                current,
                current_directions,
                partial,
                pair[0],
                pair[1],
                config,
                insertion_limit=search_config.repair_insertion_limit,
                max_insertion_evaluations=search_config.repair_evaluation_cap,
                incremental_scoring=search_config.lns_incremental_scoring,
            )
            stats.repair_time += time.perf_counter() - repair_started
            stats.candidate_generation_time += repair_started - generation_started
            stats.repair_insertion_evaluations += repaired.insertion_evaluations
            if observer is not None:
                candidate_for_trace = repaired.candidate
                status = ("CONSTRUCTION_REJECTED" if candidate_for_trace is None else
                          "IDENTITY" if candidate_for_trace.solution.canonical_hash == current.canonical_hash else
                          "DUPLICATE" if candidate_for_trace.solution.canonical_hash in seen_solutions else "VALID")
                observer("lns_attempt", (ordinal, pair, partial, repaired, status))
            if repaired.candidate is None:
                stats.rejection_reasons[
                    f"LNS:{repaired.rejection_reason or 'REPAIR_FAILED'}"
                ] += 1
                continue
            stats.constructed += 1
            stats.constructed_by_family[CandidateSourceKind.LNS_REPAIRED.value] += 1
            stats.original_lns_constructed += 1
            candidate = repaired.candidate
            stats.decision_family_funnel["STRUCTURAL"]["constructed"] += 1
            if candidate.solution.canonical_hash in seen_solutions:
                stats.duplicates += 1
                stats.rejection_reasons["DUPLICATE_CANONICAL_SOLUTION"] += 1
                continue
            seen_solutions.add(candidate.solution.canonical_hash)
            complete.append(candidate)
            stats.decision_family_funnel["STRUCTURAL"]["cheap_valid"] += 1
            stats.cheap_feasible += 1
            stats.valid_by_family[CandidateSourceKind.LNS_REPAIRED.value] += 1
            stats.original_lns_valid_unique += 1

        for crrr_index in range(crrr_budget):
            ordinal = lns_offset + original_lns_budget + crrr_index
            stats.decision_family_funnel["STRUCTURAL"]["generated"] += 1
            stats.raw_attempts += 1
            stats.attempted_by_family[CandidateSourceKind.LNS_REPAIRED.value] += 1
            stats.crrr_attempted += 1
            generation_started = time.perf_counter()
            repaired = build_crrr_candidate(
                current,
                current_directions,
                current_schedule,
                config,
                attempt_index=crrr_index,
                insertion_limit=search_config.repair_insertion_limit,
                max_insertion_evaluations=search_config.repair_evaluation_cap,
            )
            elapsed = time.perf_counter() - generation_started
            stats.candidate_generation_time += elapsed
            stats.repair_time += elapsed
            stats.crrr_generation_time += elapsed
            stats.repair_insertion_evaluations += repaired.insertion_evaluations
            candidate = repaired.candidate
            status = (
                "CONSTRUCTION_REJECTED"
                if candidate is None
                else "IDENTITY"
                if candidate.solution.canonical_hash == current.canonical_hash
                else "DUPLICATE"
                if candidate.solution.canonical_hash in seen_solutions
                else "VALID"
            )
            if observer is not None:
                observer("crrr_attempt", (ordinal, repaired, status))
            if candidate is None:
                reason = repaired.rejection_reason or "REPAIR_FAILED"
                stats.rejection_reasons[f"CRRR:{reason}"] += 1
                stats.crrr_rejection_reasons[reason] += 1
                continue
            stats.constructed += 1
            stats.constructed_by_family[CandidateSourceKind.LNS_REPAIRED.value] += 1
            stats.crrr_constructed += 1
            stats.decision_family_funnel["STRUCTURAL"]["constructed"] += 1
            if candidate.solution.canonical_hash in seen_solutions:
                stats.duplicates += 1
                stats.rejection_reasons["DUPLICATE_CANONICAL_SOLUTION"] += 1
                stats.crrr_rejection_reasons["DUPLICATE_CANONICAL_SOLUTION"] += 1
                continue
            seen_solutions.add(candidate.solution.canonical_hash)
            complete.append(candidate)
            stats.decision_family_funnel["STRUCTURAL"]["cheap_valid"] += 1
            stats.cheap_feasible += 1
            stats.valid_by_family[CandidateSourceKind.LNS_REPAIRED.value] += 1
            stats.crrr_valid_unique += 1

    return tuple(screened), tuple(complete), lns_rng


def evaluate_iteration(
    current: CanonicalSolution,
    current_directions: DirectionVectors,
    config: ScientificConfig,
    search_config: SearchConfig,
    stats: SearchStats,
    *,
    seed: int,
    reference_evaluator: ReferenceEvaluator | None = None,
    current_schedule: ScheduleResult | None = None,
    adaptive_state: AdaptiveOperatorState | None = None,
    scope: FormalScope | None = None,
    enable_x_split: bool = False,
    family_access_policy: bool | None = None,
    observer=None,
    ranker=None,
) -> IterationResult:
    scope = scope_for_config(scope,config)
    family_access = bool(scope and scope.x_split_rule_id) if family_access_policy is None else family_access_policy
    if family_access and not (scope and scope.x_split_rule_id):
        raise ValueError("decision-family access policies require FORMAL_SCOPE_V2")
    reference_evaluator = resolve_reference_evaluator(scope, reference_evaluator)
    attempts_before = stats.raw_attempts
    screened, complete, _ = generate_candidate_pool(
        current, current_directions, config, search_config, stats, seed=seed,
        current_schedule=current_schedule, adaptive_state=adaptive_state,
        scope=scope, enable_x_split=enable_x_split, observer=observer,
    )

    cheap_ranked = tuple(sorted(complete, key=lambda item: item.cheap_score))
    c2_started = time.perf_counter()
    if ranker is not None:
        if not family_access or current_schedule is None or current_schedule.cmax is None:
            raise ValueError("Learned ranking requires a certified V2 current state")
        c2 = ranker.select_c2(current,current_directions,current_schedule.cmax,cheap_ranked,config,
                             seed=stats.seed,iteration=stats.iterations,k=search_config.kdp)
    else:
        if family_access and search_config.c2_mode == COORDINATION_AWARE_C2:
            c2 = select_c2_coordination_aware(
                cheap_ranked, search_config.kdp, config,
                seed=stats.seed, iteration=stats.iterations,
            )
        elif family_access and search_config.c2_mode == CRRR_ACCESS_C2:
            access = select_c2_crrr_access(
                cheap_ranked, search_config.kdp, current, current_schedule, config,
                seed=stats.seed, iteration=stats.iterations,
            )
            c2 = access.selected
            stats.crrr_access_competitive += len(access.competitive)
            stats.crrr_access_rejected += access.rejected_count
            stats.crrr_access_injected += int(access.injected is not None)
        else:
            c2 = (
                select_c2_by_family(cheap_ranked, search_config.kdp, seed=stats.seed, iteration=stats.iterations)
                if family_access else cheap_ranked[: search_config.kdp]
            )
    stats.c2_selection_time += time.perf_counter() - c2_started
    if observer is not None:
        observer("selection", (tuple(complete), tuple(c2)))
    stats.kdp_count += len(c2)
    stats.per_iteration_kdp.append(len(c2))

    c3 = []
    global_ranks = {id(row): rank for rank, row in enumerate(cheap_ranked)}
    for candidate in c2:
        cheap_rank = global_ranks[id(candidate)]
        decision = decision_family(candidate)
        funnel = stats.decision_family_funnel[decision]
        funnel["C2_selected"] += 1
        funnel["direction_evaluated"] += 1
        if decision == "TARGET_X":
            stats.mark_first_x("c2")
        started = time.perf_counter()
        direction = optimize_directions_with_initial_feasibility(
            candidate.solution, config
        )
        stats.direction_dp_time += time.perf_counter() - started
        move_name = _move_name(candidate)
        if move_name is not None:
            stats.c3_by_move[move_name] += 1
        c3.append(DirectionEvaluatedCandidate(candidate, cheap_rank, direction))
        funnel["direction_feasible"] += int(direction.total_empty_travel is not None)
        if _is_crrr(candidate):
            stats.crrr_c2_selected += 1
            stats.crrr_direction_feasible += int(direction.total_empty_travel is not None)
        elif candidate.source_kind is CandidateSourceKind.LNS_REPAIRED:
            stats.original_lns_c2_selected += 1
            stats.original_lns_direction_feasible += int(direction.total_empty_travel is not None)
        else:
            stats.atomic_c2_selected += 1
        if _x_patterns(candidate.solution):
            stats.x_pattern_candidates_c3 += 1
        if _y_patterns(candidate.solution):
            stats.y_pattern_candidates_c3 += 1
    feasible_c3 = [item for item in c3 if item.direction.total_empty_travel is not None]
    c4_started = time.perf_counter()
    if ranker is not None:
        shortlist = ranker.select_c4(current,current_directions,current_schedule.cmax,feasible_c3,config,
                                     seed=stats.seed,iteration=stats.iterations,k=search_config.kref)
    else:
        shortlist = (
            select_c4_by_family(feasible_c3, search_config.kref, seed=stats.seed, iteration=stats.iterations)
            if family_access else rerank_c3(feasible_c3, search_config.kref)
        )
    stats.c4_selection_time += time.perf_counter() - c4_started

    cache: dict[tuple[object, ...], ReferenceEvaluatedCandidate] = {}
    c4 = []
    calls_before = stats.nref
    for item in shortlist:
        decision = decision_family(item.screened)
        funnel = stats.decision_family_funnel[decision]
        funnel["C4_selected"] += 1
        if _is_crrr(item.screened):
            stats.crrr_c4_selected += 1
        elif isinstance(item.screened, CompleteSearchCandidate) and item.screened.source_kind is CandidateSourceKind.LNS_REPAIRED:
            stats.original_lns_c4_selected += 1
        else:
            stats.atomic_c4_selected += 1
        move_name = _move_name(item.screened)
        family = _family_of(item.screened)
        has_x = bool(_x_patterns(_solution_of(item.screened)))
        if has_x:
            stats.x_pattern_candidates_reference_evaluated += 1
        has_y = bool(_y_patterns(_solution_of(item.screened)))
        if has_y:
            stats.y_pattern_candidates_reference_evaluated += 1
        stats.c4_by_family[family] += 1
        if move_name is not None:
            stats.c4_by_move[move_name] += 1
        cache_key = (
            EXACT_Y_SCOPE_CURRENT_SEMANTICS if scope is None else scope.scope_hash,
            config.scientific_hash,
            _solution_of(item.screened).canonical_hash,
            item.direction.directions,
            REFERENCE_POLICY_ID if scope is None else scope.reference_scheduler_policy_id,
        )
        if cache_key in cache:
            cached = cache[cache_key]
            evaluated = ReferenceEvaluatedCandidate(
                item,
                cached.schedule,
                cached.certification,
                cached.metrics,
                True,
            )
            c4.append(evaluated)
            continue
        orientation_map = {
            robot: item.direction.directions[robot] for robot in range(4)
        }
        started = time.perf_counter()
        funnel["reference_evaluated"] += 1
        if _is_crrr(item.screened):
            stats.crrr_reference_evaluated += 1
        elif isinstance(item.screened, CompleteSearchCandidate) and item.screened.source_kind is CandidateSourceKind.LNS_REPAIRED:
            stats.original_lns_reference_evaluated += 1
        if decision == "TARGET_X":
            stats.mark_first_x("reference")
        try:
            schedule = reference_evaluator(
                item.screened.solution,
                config,
                orientations=orientation_map,
            )
        except ReferenceDeadlineExceeded:
            break
        except (ArithmeticError, OverflowError, ValueError) as error:
            schedule = ScheduleResult(
                ScheduleStatus.NUMERIC_FAILURE,
                diagnostics=(str(error),),
                directions=item.direction.directions,
            )
        scheduler_duration = time.perf_counter() - started
        reference_ended = time.perf_counter()
        certification = None
        metrics = None
        effective_status = schedule.status
        if schedule.status is ScheduleStatus.FEASIBLE:
            cert_started = time.perf_counter()
            certification = (certify_schedule(_solution_of(item.screened), schedule, config, scope=scope)
                             if search_config.certify else None)
            if search_config.certify:stats.certifier_time += time.perf_counter() - cert_started
            if not search_config.certify or certification.certified:
                funnel["certified"] += int(search_config.certify)
                metrics = official_metrics(_solution_of(item.screened), schedule, config)
                if has_x:
                    stats.x_pattern_candidates_certified += int(search_config.certify)
                if has_y:
                    stats.y_pattern_candidates_certified += int(search_config.certify)
            else:
                effective_status = ScheduleStatus.NUMERIC_FAILURE
                schedule = replace(
                    schedule, status=ScheduleStatus.NUMERIC_FAILURE, cmax=None,
                    diagnostics=(
                        "candidate FEASIBLE schedule failed certification: "
                        + "; ".join(certification.errors),
                    ),
                    directions=item.direction.directions,
                )
        stats.record_reference(
            effective_status,
            scheduler_duration,
            initialization=False,
            schedule=schedule,
            reference_start=(
                None if stats.run_started is None else started - stats.run_started
            ),
            reference_end=(
                None
                if stats.run_started is None
                else reference_ended - stats.run_started
            ),
        )
        if _is_crrr(item.screened):
            stats.crrr_reference_status[effective_status.value] += 1
        elif isinstance(item.screened, CompleteSearchCandidate) and item.screened.source_kind is CandidateSourceKind.LNS_REPAIRED:
            stats.original_lns_reference_status[effective_status.value] += 1
        evaluated = ReferenceEvaluatedCandidate(
            item, schedule, certification, metrics, False
        )
        cache[cache_key] = evaluated
        c4.append(evaluated)
    stats.per_iteration_nref.append(stats.nref - calls_before)
    stats.per_iteration_attempts.append(stats.raw_attempts - attempts_before)
    if observer is not None:
        observer("iteration_evaluation", (tuple(c3), tuple(c4), _proposal(c4)))
    return IterationResult(
        tuple(screened), tuple(complete), tuple(c3), tuple(c4), _proposal(c4)
    )


def _jrrb_complete_candidate(
    candidate: JRRBCandidate,
    current: CanonicalSolution,
    config: ScientificConfig,
) -> CompleteSearchCandidate:
    current_blocks = block_map(current, config)
    current_routes = tuple(route.block_ids for route in current.routes)
    current_loads = tuple(
        sum(config.process_time(current_blocks[item].length) for item in route)
        for route in current_routes
    )
    provenance = (
        ("operator", JRRB_OPERATOR),
        ("window", candidate.window),
        ("scheme", candidate.scheme),
        ("b_up", candidate.b_up),
        ("b_low", candidate.b_low),
        ("b_up_changed", candidate.b_up_changed),
        ("b_low_changed", candidate.b_low_changed),
        ("changed_parent_ids", candidate.changed_parent_ids),
        ("cross_rail_parent_changes", candidate.cross_rail_parent_changes),
        ("same_rail_robot_changes", candidate.same_rail_robot_changes),
        ("reordered_routes", candidate.reordered_routes),
        ("cheap_components", candidate.components),
    )
    identity = CompleteCandidateIdentity(
        current.revision,
        CandidateSourceKind.LNS_REPAIRED.value,
        (
            JRRB_OPERATOR,
            candidate.window,
            candidate.scheme,
            candidate.b_up,
            candidate.b_low,
            candidate.solution.canonical_hash,
        ),
    )
    return CompleteSearchCandidate(
        CandidateSourceKind.LNS_REPAIRED,
        candidate.solution,
        identity,
        candidate.components[1],
        candidate.components[4],
        0,
        candidate.components[2] - (max(current_loads) - min(current_loads)),
        provenance,
    )


def _jrrb_direction_shortlist(
    rows: Sequence[tuple[JRRBCandidate, DirectionEvaluatedCandidate]],
    limit: int,
) -> tuple[tuple[JRRBCandidate, DirectionEvaluatedCandidate], ...]:
    if not rows or limit <= 0:
        return ()
    rankings = (
        lambda row: (
            row[0].components[0],
            math.inf if row[1].direction.total_empty_travel is None else row[1].direction.total_empty_travel,
            row[0].solution.canonical_hash,
        ),
        lambda row: (
            row[0].components[1], row[0].components[3], row[0].components[5],
            row[0].solution.canonical_hash,
        ),
    )
    ordered = [sorted(rows, key=key) for key in rankings]
    selected = []
    seen = set()
    for rank in range(max(len(items) for items in ordered)):
        for items in ordered:
            if rank >= len(items):
                continue
            row = items[rank]
            identity = row[0].solution.canonical_hash
            if identity in seen:
                continue
            seen.add(identity)
            selected.append(row)
            if len(selected) == limit:
                return tuple(selected)
    return tuple(selected)


def evaluate_jrrb_step(
    current: CanonicalSolution,
    current_directions: DirectionVectors,
    current_schedule: ScheduleResult,
    current_metrics: OfficialMetrics,
    config: ScientificConfig,
    search_config: SearchConfig,
    stats: SearchStats,
    *,
    run_started: float,
    reference_evaluator: ReferenceEvaluator,
    scope: FormalScope | None,
    observer=None,
) -> ReferenceEvaluatedCandidate | None:
    """Run the one-shot bounded JRRB funnel under the common wall clock."""
    stats.jrrb_initial_cmax = current_metrics.cmax
    construction_started = time.perf_counter()
    construction = build_joint_rail_region_rebuild_candidates(
        current,
        current_directions,
        current_schedule,
        config,
        max_candidates=search_config.jrrb_max_candidates,
    )
    construction_elapsed = time.perf_counter() - construction_started
    stats.jrrb_construction_time += construction_elapsed
    stats.jrrb_attempted += construction.attempted
    stats.jrrb_constructed += construction.constructed
    stats.jrrb_valid_unique += construction.valid_unique
    for reason, count in construction.rejection_reasons:
        stats.jrrb_rejection_reasons[reason] += count
    stats.jrrb_cross_rail_candidates += sum(
        candidate.cross_rail_parent_changes > 0 for candidate in construction.candidates
    )
    stats.jrrb_both_boundaries_changed += sum(
        candidate.b_up_changed and candidate.b_low_changed
        for candidate in construction.candidates
    )
    stats.jrrb_reordered_four_routes += sum(
        candidate.reordered_routes == 4 for candidate in construction.candidates
    )
    if observer is not None:
        observer("jrrb_pool", construction)
    deadline = search_config.time_limit
    direction_rows = []
    for rank, candidate in enumerate(construction.candidates[: search_config.jrrb_kdp]):
        if deadline is not None and time.perf_counter() - run_started >= deadline:
            break
        complete = _jrrb_complete_candidate(candidate, current, config)
        dp_started = time.perf_counter()
        direction = optimize_directions_with_initial_feasibility(candidate.solution, config)
        elapsed = time.perf_counter() - dp_started
        stats.direction_dp_time += elapsed
        stats.jrrb_direction_time += elapsed
        stats.jrrb_direction_evaluated += 1
        if direction.total_empty_travel is None:
            continue
        stats.jrrb_direction_feasible += 1
        direction_rows.append((candidate, DirectionEvaluatedCandidate(complete, rank, direction)))
    shortlist = _jrrb_direction_shortlist(direction_rows, search_config.jrrb_kref)
    best = None
    for candidate, item in shortlist:
        if deadline is not None and time.perf_counter() - run_started >= deadline:
            break
        orientations = {robot: item.direction.directions[robot] for robot in range(4)}
        reference_started = time.perf_counter()
        try:
            schedule = reference_evaluator(
                candidate.solution,
                config,
                orientations=orientations,
            )
        except ReferenceDeadlineExceeded:
            break
        except (ArithmeticError, OverflowError, ValueError) as error:
            schedule = ScheduleResult(
                ScheduleStatus.NUMERIC_FAILURE,
                diagnostics=(str(error),),
                directions=item.direction.directions,
            )
        reference_elapsed = time.perf_counter() - reference_started
        reference_ended = time.perf_counter()
        stats.jrrb_reference_time += reference_elapsed
        stats.jrrb_reference_evaluated += 1
        certification = None
        metrics = None
        effective_status = schedule.status
        if schedule.status is ScheduleStatus.FEASIBLE:
            cert_started = time.perf_counter()
            certification = certify_schedule(candidate.solution, schedule, config, scope=scope)
            stats.certifier_time += time.perf_counter() - cert_started
            if certification.certified:
                stats.jrrb_certified += 1
                metrics = official_metrics(candidate.solution, schedule, config)
            else:
                effective_status = ScheduleStatus.NUMERIC_FAILURE
                schedule = replace(
                    schedule,
                    status=ScheduleStatus.NUMERIC_FAILURE,
                    cmax=None,
                    diagnostics=(
                        "JRRB FEASIBLE schedule failed certification: "
                        + "; ".join(certification.errors),
                    ),
                    directions=item.direction.directions,
                )
        stats.record_reference(
            effective_status,
            reference_elapsed,
            initialization=False,
            schedule=schedule,
            reference_start=reference_started - run_started,
            reference_end=reference_ended - run_started,
        )
        stats.jrrb_reference_status[effective_status.value] += 1
        evaluated = ReferenceEvaluatedCandidate(item, schedule, certification, metrics, False)
        within_deadline = deadline is None or reference_ended - run_started <= deadline
        if metrics is not None and certification is not None and certification.certified and not within_deadline:
            stats.jrrb_late_certified += 1
        if not within_deadline or metrics is None or certification is None or not certification.certified:
            continue
        eps = 1.0e-9 * max(1.0, abs(current_metrics.cmax), abs(metrics.cmax))
        if metrics.cmax >= current_metrics.cmax - eps:
            continue
        if best is None or metrics.compare(best.metrics) < 0:
            best = evaluated
    if best is not None:
        stats.jrrb_strict_cmax_improvements = 1
        stats.jrrb_post_cmax = best.metrics.cmax
    else:
        stats.jrrb_post_cmax = current_metrics.cmax
    if observer is not None:
        observer("jrrb_evaluation", (construction, tuple(row[1] for row in direction_rows), shortlist, best))
    return best


def _run_bounded_sa_oi_inner(
    parents: Sequence[ParentWeld],
    config: ScientificConfig = ScientificConfig(),
    search_config: SearchConfig = SearchConfig(),
    *,
    seed: int = 0,
    reference_evaluator: ReferenceEvaluator | None = None,
    scope: FormalScope | None = None,
    source_provenance: SourceProvenance | None = None,
    source_commit: str | None = None,
    allow_unverified_source: bool = False,
    formal_result: bool = False,
    initialization_override: InitializationResult | None = None,
    enable_x_split: bool = False,
    family_access_policy: bool | None = None,
    observer=None,
    ranker=None,
    _run_started: float | None = None,
) -> SearchResult:
    started = time.perf_counter() if _run_started is None else _run_started
    scope = scope_for_config(scope,config)
    if enable_x_split and (
        scope is None or scope.optional_x_split_policy != "FINITE_GEOMETRIC_X_SPLIT_V1"
    ):
        raise ValueError("X_SPLIT search requires EXPERIMENTAL_X_SPLIT_SCOPE_V1")
    reference_evaluator = resolve_reference_evaluator(scope, reference_evaluator)
    stats = SearchStats(EXACT_Y_SCOPE_CURRENT_SEMANTICS if scope is None else scope.scope_id, seed)
    if scope is not None:
        root = Path(__file__).resolve().parents[2]
        if source_provenance is not None and source_commit is not None:
            raise ValueError("provide source_provenance or source_commit, not both")
        if source_provenance is None:
            source_provenance = resolve_source_provenance(
                root,
                source_commit=source_commit,
                allow_unverified_source=allow_unverified_source,
            )
        if formal_result:
            verified = resolve_source_provenance(root)
            if source_provenance != verified:
                raise SourceProvenanceError(
                    "formal result provenance does not match the executing DRL tree"
                )
            source_provenance.require_formal_result()
        stats.scientific_identity = RunScientificIdentity.from_scope(
            scope, config, source_provenance
        )
        stats.development_only = not formal_result
    stats.run_started = started
    stats.requested_budget = search_config.time_limit
    rng = random.Random(seed)
    if initialization_override is None:
        initialization = build_initial_solution(
            parents,
            config,
            stats,
            insertion_limit=search_config.insertion_limit,
            construction_budget=search_config.construction_budget,
            kinit_ref=search_config.kinit_ref,
            feasibility_bootstrap_budget=search_config.feasibility_bootstrap_budget,
            portfolio=True,
            clearance_aware=search_config.initialization_clearance_aware,
            region_cooperative=search_config.initialization_region_cooperative,
            same_rail_boundary_rebalance=(
                search_config.initialization_same_rail_boundary_rebalance
            ),
            coordination_route_reorder=(
                search_config.initialization_coordination_route_reorder
            ),
            reference_evaluator=reference_evaluator,
            scope=scope,
            certify=search_config.certify,
        )
    else:
        initialization = initialization_override
        if (
            initialization.status is not InitializationStatus.SUCCESS
            or initialization.solution is None
            or initialization.solution.parents != tuple(parents)
            or initialization.directions is None
            or initialization.schedule is None
            or (search_config.certify and (initialization.certification is None
                                          or not initialization.certification.certified))
        ):
            raise ValueError("initialization_override must be a matching certified seed")
    if initialization.status is not InitializationStatus.SUCCESS:
        runtime = time.perf_counter() - started
        stats.actual_runtime = runtime
        stats.overshoot = (
            None
            if search_config.time_limit is None
            else max(0.0, runtime - search_config.time_limit)
        )
        status = (
            SearchStatus.NUMERIC_FAILURE
            if initialization.status is InitializationStatus.NUMERIC_FAILURE
            else SearchStatus.INITIALIZATION_FAILED
        )
        stats.assert_invariants(
            kdp=search_config.kdp, kref=search_config.kref_total, m=search_config.m
        )
        return SearchResult(
            status,
            None,
            None,
            None,
            None,
            None,
            initialization,
            stats,
            stats.anytime(search_config.checkpoints),
            runtime,
            status.value,
        )

    assert initialization.solution is not None
    assert initialization.directions is not None
    assert initialization.schedule is not None
    current_solution = initialization.solution
    current_directions = initialization.directions
    current_schedule = initialization.schedule
    current_metrics = official_metrics(current_solution, current_schedule, config)
    best_solution = current_solution
    best_directions = current_directions
    best_schedule = current_schedule
    best_metrics = current_metrics
    stats.record_best(time.perf_counter() - started, best_metrics.cmax)
    scale = cscale_for(parents, config)
    adaptive = AdaptiveOperatorState(
        search_config.adaptive_reaction,
        search_config.adaptive_segment_length,
    )

    def record_lns_observation(
        evaluated: ReferenceEvaluatedCandidate,
        reward: float | None,
        *,
        global_best: bool = False,
    ) -> None:
        candidate = evaluated.direction_candidate.screened
        if not isinstance(candidate, CompleteSearchCandidate):
            return
        pair = lns_pair(candidate)
        if pair is None:
            return
        label = f"{pair[0].value}+{pair[1].value}"
        stats.operator_pair_uses[label] += 1
        if reward is not None:
            stats.operator_pair_rewards[label] += reward
        if global_best:
            stats.operator_pair_global_bests[label] += 1
        adaptive.record(pair, reward)

    def observe_boundary():
        if observer is not None:
            observer("boundary", {
                "solution": current_solution, "directions": current_directions,
                "schedule": current_schedule, "metrics": current_metrics,
                "iteration": stats.iterations, "elapsed": time.perf_counter() - started,
                "adaptive": adaptive, "rng_state": rng.getstate(),
                "temperature": temperature(search_config, stats.nref),
                "nref": stats.nref,
                "operator_pair_uses": dict(stats.operator_pair_uses),
                "operator_pair_rewards": dict(stats.operator_pair_rewards),
                "operator_pair_global_bests": dict(stats.operator_pair_global_bests),
            })

    observe_boundary()
    if search_config.enable_jrrb:
        jrrb_best = evaluate_jrrb_step(
            current_solution,
            current_directions,
            current_schedule,
            current_metrics,
            config,
            search_config,
            stats,
            run_started=started,
            reference_evaluator=reference_evaluator,
            scope=scope,
            observer=observer,
        )
        if jrrb_best is not None:
            current_solution = jrrb_best.direction_candidate.screened.solution
            current_directions = jrrb_best.direction_candidate.direction.directions
            current_schedule = jrrb_best.schedule
            current_metrics = jrrb_best.metrics
            best_solution = current_solution
            best_directions = current_directions
            best_schedule = current_schedule
            best_metrics = current_metrics
            stats.best_improvement_cmax.append(best_metrics.cmax)
            stats.record_best(time.perf_counter() - started, best_metrics.cmax)
        observe_boundary()
    termination_reason = "ITERATION_LIMIT"
    for iteration in range(search_config.max_iterations):
        if (
            (iteration > 0 or search_config.enable_jrrb)
            and
            search_config.time_limit is not None
            and time.perf_counter() - started >= search_config.time_limit
        ):
            termination_reason = "TIME_LIMIT"
            break
        iteration_calls_before = stats.nref
        result = evaluate_iteration(
            current_solution,
            current_directions,
            config,
            search_config,
            stats,
            seed=seed + iteration * 65_537,
            reference_evaluator=reference_evaluator,
            current_schedule=current_schedule,
            adaptive_state=adaptive,
            scope=scope,
            enable_x_split=enable_x_split,
            family_access_policy=family_access_policy,
            observer=observer,
            ranker=ranker,
        )
        stats.iterations += 1
        proposal = result.proposal
        for evaluated in result.c4_candidates:
            if evaluated is proposal:
                continue
            if evaluated.schedule.status is ScheduleStatus.NUMERIC_FAILURE:
                reward = None
            elif evaluated.metrics is None:
                reward = search_config.reward_evaluation_failed
            else:
                reward = search_config.reward_rejected
            record_lns_observation(evaluated, reward)
        if proposal is None or proposal.metrics is None:
            stats.proposal_trajectory.append((iteration, None, False, None))
            stats.per_iteration_nref[-1] = stats.nref - iteration_calls_before
            observe_boundary()
            continue
        remaining_refinement = min(
            search_config.direction_refinement_budget,
            max(0, search_config.kref_total - (stats.nref - iteration_calls_before)),
        )
        proposal_refined = False
        if remaining_refinement:
            base_candidate = proposal.direction_candidate
            refined = refine_directions_bounded(
                _solution_of(base_candidate.screened),
                base_candidate.direction.directions,
                proposal.schedule,
                config,
                max_calls=remaining_refinement,
                reference_evaluator=reference_evaluator,
                stats=stats,
                scope=scope,
                certify=search_config.certify,
            )
            if refined.improved:
                proposal_refined = True
                refined_metrics = official_metrics(
                    _solution_of(base_candidate.screened), refined.schedule, config
                )
                refined_direction = ConstrainedDirectionResult(
                    base_candidate.direction.status,
                    refined.directions,
                    refined_metrics.total_empty_travel,
                    base_candidate.direction.diagnostics,
                    base_candidate.direction.legal_first_combinations,
                    base_candidate.direction.route_dp_calls,
                )
                refined_candidate = DirectionEvaluatedCandidate(
                    base_candidate.screened,
                    base_candidate.cheap_rank,
                    refined_direction,
                )
                certification = None if not search_config.certify else certify_schedule(
                    _solution_of(base_candidate.screened), refined.schedule, config, scope=scope
                )
                proposal = ReferenceEvaluatedCandidate(
                    refined_candidate,
                    refined.schedule,
                    certification,
                    refined_metrics,
                    False,
                )
        stats.per_iteration_nref[-1] = stats.nref - iteration_calls_before
        if observer is not None:
            observer("post_c4", proposal)
        current_before = current_metrics
        accepted, _, _ = sa_accept(
            current_metrics.cmax,
            proposal.metrics.cmax,
            temperature_value=temperature(search_config, stats.nref),
            cscale=scale,
            rng=rng,
        )
        if not accepted:
            stats.proposal_trajectory.append(
                (
                    iteration,
                    proposal.direction_candidate.screened.solution.canonical_hash,
                    False,
                    proposal.metrics.cmax,
                )
            )
            record_lns_observation(proposal, search_config.reward_rejected)
            observe_boundary()
            continue
        stats.proposal_trajectory.append(
            (
                iteration,
                proposal.direction_candidate.screened.solution.canonical_hash,
                True,
                proposal.metrics.cmax,
            )
        )
        candidate = proposal.direction_candidate.screened
        family = _family_of(candidate)
        move_name = _move_name(candidate)
        stats.accepted_by_family[family] += 1
        strict_cmax_improvement = proposal.metrics.cmax < current_before.cmax - 1.0e-9 * max(
            1.0, abs(current_before.cmax), abs(proposal.metrics.cmax)
        )
        if _is_crrr(candidate):
            stats.crrr_accepted += 1
            stats.crrr_strict_cmax_improvements += int(strict_cmax_improvement)
        stats.decision_family_funnel[decision_family(candidate)]["accepted"] += 1
        accepted_has_x = bool(_x_patterns(_solution_of(candidate)))
        accepted_has_y = bool(_y_patterns(_solution_of(candidate)))
        if accepted_has_x:
            stats.x_pattern_candidates_accepted += 1
        if accepted_has_y:
            stats.y_pattern_candidates_accepted += 1
        if move_name is not None:
            stats.accepted_by_move[move_name] += 1
        current_solution = _solution_of(candidate)
        current_directions = proposal.direction_candidate.direction.directions
        current_schedule = proposal.schedule
        current_metrics = proposal.metrics
        global_best = current_metrics.compare(best_metrics) < 0
        if global_best:
            stats.decision_family_funnel[decision_family(candidate)]["global_best_update"] += 1
            best_solution = current_solution
            best_directions = current_directions
            best_schedule = current_schedule
            best_metrics = current_metrics
            best_family = (
                "DIRECTION_REFINEMENT" if proposal_refined else family
            )
            stats.improvements_by_family[best_family] += 1
            if move_name is not None:
                stats.best_improvement_by_move[move_name] += 1
            stats.best_improvement_cmax.append(best_metrics.cmax)
            stats.record_best(time.perf_counter() - started, best_metrics.cmax)
            if accepted_has_x:
                stats.x_pattern_global_best_updates += 1
            if accepted_has_y:
                stats.y_pattern_global_best_updates += 1
        if global_best:
            reward = search_config.reward_global_best
        elif strict_cmax_improvement:
            reward = search_config.reward_accepted_improvement
        else:
            reward = search_config.reward_accepted_non_improvement
        record_lns_observation(proposal, reward, global_best=global_best)
        observe_boundary()

    cert_started = time.perf_counter()
    final_certification = (certify_schedule(best_solution, best_schedule, config, scope=scope)
                           if search_config.certify else None)
    if search_config.certify:stats.certifier_time += time.perf_counter() - cert_started
    runtime = time.perf_counter() - started
    stats.actual_runtime = runtime
    stats.overshoot = (
        None
        if search_config.time_limit is None
        else max(0.0, runtime - search_config.time_limit)
    )
    status = (
        SearchStatus.COMPLETED
        if not search_config.certify or final_certification.certified
        else SearchStatus.NUMERIC_FAILURE
    )
    if status is SearchStatus.NUMERIC_FAILURE:
        termination_reason = "NUMERIC_FAILURE"
    stats.operator_sequence = list(adaptive.selection_history)
    stats.final_operator_weights = {
        f"{pair[0].value}+{pair[1].value}": weight
        for pair, weight in adaptive.weights.items()
    }
    stats.assert_invariants(
        kdp=search_config.kdp, kref=search_config.kref_total, m=search_config.m
    )
    return SearchResult(
        status,
        best_solution,
        best_directions,
        best_schedule,
        best_metrics,
        final_certification,
        initialization,
        stats,
        stats.anytime(search_config.checkpoints),
        runtime,
        termination_reason,
    )


def run_bounded_sa_oi(
    parents: Sequence[ParentWeld],
    config: ScientificConfig = ScientificConfig(),
    search_config: SearchConfig = SearchConfig(),
    *,
    seed: int = 0,
    reference_evaluator: ReferenceEvaluator | None = None,
    scope: FormalScope | None = None,
    source_provenance: SourceProvenance | None = None,
    source_commit: str | None = None,
    allow_unverified_source: bool = False,
    formal_result: bool = False,
    initialization_override: InitializationResult | None = None,
    enable_x_split: bool = False,
    family_access_policy: bool | None = None,
    observer=None,
    ranker=None,
    budget_started_at: float | None = None,
) -> SearchResult:
    """Run ALNS, optionally isolating all NATIVE calls behind one hard deadline."""
    started = time.perf_counter() if budget_started_at is None else budget_started_at
    scope = scope_for_config(scope,config)
    evaluator = resolve_reference_evaluator(scope, reference_evaluator)
    worker = None
    if search_config.hard_reference_deadline and search_config.time_limit is not None:
        worker = HardDeadlineReferenceEvaluator(
            evaluator,
            started + search_config.time_limit,
        )
        evaluator = worker
    try:
        result = _run_bounded_sa_oi_inner(
            parents,
            config,
            search_config,
            seed=seed,
            reference_evaluator=evaluator,
            scope=scope,
            source_provenance=source_provenance,
            source_commit=source_commit,
            allow_unverified_source=allow_unverified_source,
            formal_result=formal_result,
            initialization_override=initialization_override,
            enable_x_split=enable_x_split,
            family_access_policy=family_access_policy,
            observer=observer,
            ranker=ranker,
            _run_started=started,
        )
    finally:
        if worker is not None:
            worker.close()
    runtime = time.perf_counter() - started
    result.stats.actual_runtime = runtime
    result.stats.overshoot = (
        None
        if search_config.time_limit is None
        else max(0.0, runtime - search_config.time_limit)
    )
    if worker is not None:
        result.stats.reference_worker_startup_time = worker.startup_seconds
        result.stats.hard_deadline_terminations = worker.deadline_terminations
    termination_reason = (
        "TIME_LIMIT" if worker is not None and worker.expired else result.termination_reason
    )
    return replace(
        result,
        runtime=runtime,
        termination_reason=termination_reason,
        anytime=result.stats.anytime(search_config.checkpoints),
    )


def run_sa_oi_alns_v2(
    parents: Sequence[ParentWeld],
    config: ScientificConfig = ScientificConfig(),
    search_config: SearchConfig | None = None,
    *,
    seed: int = 0,
    source_provenance: SourceProvenance | None = None,
    source_commit: str | None = None,
    allow_unverified_source: bool = False,
    formal_result: bool = False,
    observer=None,
    ranker=None,
    budget_started_at: float | None = None,
) -> SearchResult:
    # Explicit historical configs are honored unchanged. Only this V2 default
    # adopts the measured production pool; expensive evaluation budgets stay fixed.
    if search_config is None:
        search_config = replace(
            SearchConfig(), m=SA_OI_ALNS_V2_PRODUCTION_POOL_SIZE,
            m_lns=SA_OI_ALNS_V2_PRODUCTION_POOL_SIZE // 4,
        )
    return run_bounded_sa_oi(
        parents,
        config,
        search_config,
        seed=seed,
        scope=FORMAL_SCOPE_V2,
        source_provenance=source_provenance,
        source_commit=source_commit,
        allow_unverified_source=allow_unverified_source,
        formal_result=formal_result,
        enable_x_split=True,
        observer=observer,
        ranker=ranker,
        budget_started_at=budget_started_at,
    )


def micro_gap_decomposition(
    search: SearchResult,
    exact: ExactResult,
    config: ScientificConfig,
) -> MicroGapResult:
    if search.stats.scope_id != EXACT_Y_SCOPE_CURRENT_SEMANTICS:
        raise ValueError("development exact gaps cannot label a formal-scope run")
    if (
        search.status is not SearchStatus.COMPLETED
        or search.best_solution is None
        or search.best_directions is None
        or search.best_schedule is None
        or search.best_schedule.cmax is None
    ):
        raise ValueError("micro decomposition requires a completed FEASIBLE search")
    if exact.status is not ExactSolveStatus.OPTIMAL or exact.best_cmax is None:
        raise ValueError("micro decomposition requires current-scope exact optimum")
    routes = build_robot_routes(
        search.best_solution,
        config,
        {robot: search.best_directions[robot] for robot in range(4)},
    )
    templates = {
        route.robot_id: build_operation_templates(route, config) for route in routes
    }
    coordination = exact_schedule_from_templates(
        templates,
        config,
        directions=search.best_directions,
    )
    if coordination.status is not ScheduleStatus.FEASIBLE or coordination.schedule is None or coordination.schedule.cmax is None:
        raise RuntimeError("fixed search solution has no exact-coordination schedule")
    c_star = exact.best_cmax
    c_coord = coordination.schedule.cmax
    c_ref = search.best_schedule.cmax
    tolerance = 1.0e-9 * max(1.0, abs(c_star), abs(c_coord), abs(c_ref))
    if c_coord < c_star - tolerance:
        raise RuntimeError("negative search gap: exact scope/directions/semantics mismatch")
    if c_coord > c_ref + tolerance:
        raise RuntimeError("exact coordination is worse than reference: implementation inconsistency")
    search_gap = c_coord - c_star
    scheduler_gap = c_ref - c_coord
    total_gap = c_ref - c_star
    if abs(total_gap - search_gap - scheduler_gap) > tolerance:
        raise RuntimeError("micro gap decomposition identity failed")
    return MicroGapResult(
        c_star,
        c_coord,
        c_ref,
        search_gap,
        scheduler_gap,
        total_gap,
    )


def phase3_alns_config(budget: float, *, policy: str = "V2") -> SearchConfig:
    """Phase-3 comparison config: wall clock is primary; iterations are safety only."""
    if policy not in ("V2", "V3_NO_TWO_OPT_STAR", "V3_TWO_OPT_STAR"):
        raise ValueError(f"unsupported ALNS policy: {policy}")
    v3 = policy != "V2"
    return SearchConfig(
        construction_budget=5 if v3 else 4,
        kinit_ref=5 if v3 else 2,
        time_limit=budget,
        max_iterations=100000,
        checkpoints=(5.0, 30.0, 60.0),
        enable_two_opt_star=policy == "V3_TWO_OPT_STAR",
    )

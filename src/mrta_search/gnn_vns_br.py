"""Shared fixed-task graphs, workspace evaluation and AssignmentGAT.

The retired bottleneck-ranking search is not part of this module. Traditional
VNS and the native TCP scheduler consume the interfaces retained here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mrta_baselines.hga import (
    _HGAWorkspace, _insert_fixed_oriented, _materialize_directions,
    _materialize_segments, _merge_fixed_arrays, _move_segments,
    _oriented_route_cost, _put_oriented, _repair_oriented_first,
)
from mrta_baselines.wag_vns import (
    NATIVE_DIAGNOSTIC_FIELDS,_home,_numeric_templates,_priority_arrays,_schedule_from_arrays,
)
from mrta_reference.fixed_taskset import FixedTaskset
from mrta_reference.model import ScientificConfig, ScheduleStatus
from mrta_reference.scope import FORMAL_SCOPE_V2
from mrta_reference.scope import TCP_SCOPE_V1, TCP_EVENT_POLICY_ID
from mrta_reference.tcp_scheduler import initial_pair_conflict


@dataclass(frozen=True)
class FeatureConfig:
    # Median sum(process_time(atom.length))/4 over the 3000 scale1000 TRAIN
    # layouts. A training run may fit another TRAIN-only value, saved in its
    # checkpoint and reused unchanged for every graph at inference.
    time_ref: float = 6193.805663528889
    length_ref: float = 24.0
    x_bounds: tuple = (0., 20.)
    y_bounds: tuple = (0., 12.)

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in (self.time_ref, self.length_ref)):
            raise ValueError('feature reference scales must be finite and positive')
        if tuple(self.x_bounds) != (0., 20.) or tuple(self.y_bounds) != (0., 12.):
            raise ValueError('graph coordinates require the fixed 20m by 12m platform')


@dataclass
class State:
    routes: list
    bits: list
    value: float
    completion: np.ndarray
    costs: np.ndarray
    loads: np.ndarray
    operations: list
    evaluation_status: ScheduleStatus | None = None
    native_trace: np.ndarray | None = None
    native_code: int | None = None

    @property
    def feasible(self):
        return self.status is ScheduleStatus.FEASIBLE

    @property
    def status(self):
        if self.evaluation_status is not None:
            return self.evaluation_status
        if math.isnan(self.value):
            return ScheduleStatus.NUMERIC_FAILURE
        return ScheduleStatus.FEASIBLE if math.isfinite(self.value) else ScheduleStatus.DEADLOCK

    @property
    def bottleneck(self):
        return int(np.argmax(self.completion if self.feasible else self.costs))


@dataclass
class LocalGraph:
    nodes: torch.Tensor
    edges: torch.Tensor
    relations: torch.Tensor
    edge_attr: torch.Tensor
    action_nodes: torch.Tensor
    action_features: torch.Tensor
    action_members: torch.Tensor
    task_ids: tuple
    parent_ids: tuple
    atom_nodes: tuple
    feedback_valid: torch.Tensor
    normalization: FeatureConfig


# Each column is a physical quantity or a one-hot categorical observation.
NODE_FEATURES = (
    'is_task_node', 'is_robot_node', 'start_x', 'start_y', 'end_x', 'end_y',
    'length', 'u_start', 'u_end', 'is_assigned', 'route_position', 'direction',
)
ROBOT_FEATURES = (
    'is_task_node', 'is_robot_node', 'R1', 'R2', 'R3', 'R4', 'tcp_x', 'tcp_y',
    'processing_load', 'empty_time', 'completion', 'waiting_time',
)
EDGE_RELATIONS = ('self', 'task_robot', 'parent_next', 'parent_prev',
                  'route_next', 'route_prev', 'space_neighbor')
# Relation-specific meanings: task_robot=(eligible, owner, T_start, T_end),
# route=(0, 0, T_empty, 0), space=(T00, T01, T10, T11), others=zeros.
EDGE_FEATURES = ('relation_value_0', 'relation_value_1', 'relation_value_2', 'relation_value_3')
ACTION_FEATURES = (
    'M1', 'M2', 'M3', 'M4', 'M5', 'M6',
    'source_processing_delta', 'target_processing_delta',
    'source_empty_delta', 'target_empty_delta', 'route_peak_delta',
    'source_job_fraction',
    'flip', 'portion_none', 'portion_start', 'portion_end',
)


class SparseGATLayer(nn.Module):
    """Vectorized incoming-edge attention; no dynamic-split output heads."""

    def __init__(self, input_dim, hidden=64, heads=4):
        super().__init__()
        if hidden % heads:
            raise ValueError('hidden dimension must be divisible by heads')
        self.heads, self.width = heads, hidden // heads
        self.linear = nn.Linear(input_dim, hidden, bias=False)
        self.source = nn.Parameter(torch.empty(heads, self.width))
        self.destination = nn.Parameter(torch.empty(heads, self.width))
        self.relation = nn.Embedding(len(EDGE_RELATIONS), heads)
        self.edge_bias = nn.Linear(len(EDGE_FEATURES), heads, bias=False)
        self.bias = nn.Parameter(torch.zeros(hidden))
        nn.init.xavier_uniform_(self.source)
        nn.init.xavier_uniform_(self.destination)
        nn.init.zeros_(self.relation.weight)

    def forward(self, x, edges, relations, edge_attr):
        h = self.linear(x).reshape(len(x), self.heads, self.width)
        source, destination = edges
        logits = F.leaky_relu(
            (h[source] * self.source).sum(-1)
            + (h[destination] * self.destination).sum(-1)
            + self.relation(relations) + self.edge_bias(edge_attr), .2)
        index = destination[:, None].expand(-1, self.heads)
        maximum = logits.new_full((len(x), self.heads), -torch.inf)
        maximum.scatter_reduce_(0, index, logits.detach(), reduce='amax', include_self=True)
        weights = (logits - maximum[destination]).exp()
        denominator = weights.new_zeros((len(x), self.heads))
        denominator.scatter_add_(0, index, weights)
        weights = weights / denominator[destination].clamp_min(1.e-12)
        output = h.new_zeros(h.shape)
        output.index_add_(0, destination, h[source] * weights[:, :, None])
        return output.reshape(len(x), -1) + self.bias


class RelationalGATEncoder(nn.Module):
    """Encode task and robot nodes with the same relation-aware layers."""

    def __init__(self, hidden=64, heads=4, *, use_edge_features=True, normalization=FeatureConfig(), gat_layers=2,
                 residual_norm=False, dropout=.1):
        super().__init__()
        if type(gat_layers) is not int or not 1 <= gat_layers <= 5:
            raise ValueError('GAT depth must be in 1..5')
        self.gat_layers = gat_layers
        self.residual_norm = residual_norm
        self.use_edge_features = use_edge_features
        self.normalization, self.trained = normalization, False
        self.task_projection = nn.Linear(len(NODE_FEATURES), hidden)
        self.robot_projection = nn.Linear(len(ROBOT_FEATURES), hidden)
        self.feedback_embedding = nn.Embedding(2, hidden)
        # Keep layer1/layer2 names and construction order for old checkpoints.
        for index in range(1,gat_layers+1):
            setattr(self,f'layer{index}',SparseGATLayer(hidden,hidden,heads))
        if residual_norm:
            self.residual_dropout = nn.Dropout(dropout)
            for index in range(1, gat_layers + 1):
                setattr(self, f'norm{index}', nn.LayerNorm(hidden))

    def encode(self, graph):
        if graph.normalization != self.normalization:
            raise ValueError('graph/model normalization differs')
        edge_attr = graph.edge_attr if self.use_edge_features else torch.zeros_like(graph.edge_attr)
        x = torch.where(graph.nodes[:, 1:2].bool(), self.robot_projection(graph.nodes),
                        self.task_projection(graph.nodes))
        feedback = torch.zeros_like(x)
        feedback[graph.nodes[:, 1].bool()] = self.feedback_embedding(graph.feedback_valid.long())
        x = x + feedback
        h = F.elu(x)
        for index in range(1,self.gat_layers+1):
            update = F.elu(getattr(self,f'layer{index}')(h,graph.edges,graph.relations,edge_attr))
            if self.residual_norm:
                h = getattr(self, f'norm{index}')(h + self.residual_dropout(update))
            else:
                h = update
        return h




def _task_to_robot_edges(graph):
    is_task = graph.nodes[:, 0].bool()
    return (graph.relations == EDGE_RELATIONS.index('task_robot')) & is_task[graph.edges[0]]


class AssignmentGAT(RelationalGATEncoder):
    """Predict the four masked robot scores for each unassigned atomic task."""

    def __init__(self, *, normalization=FeatureConfig(), gat_layers=2, residual_norm=False, dropout=.1):
        hidden = 64
        super().__init__(hidden, heads=4, normalization=normalization, gat_layers=gat_layers,
                         residual_norm=residual_norm, dropout=dropout)
        self.match = nn.Sequential(
            nn.Linear(2 * hidden + len(EDGE_FEATURES), hidden), nn.ELU(), nn.Linear(hidden, 1))

    def forward(self, graph):
        embedding = self.encode(graph)
        pairs = _task_to_robot_edges(graph)
        tasks, robots = graph.edges[:, pairs]
        attributes = graph.edge_attr[pairs]
        # local_graph sorts task-to-robot edges by task, then robot index.
        scores = self.match(torch.cat((embedding[tasks], embedding[robots], attributes), dim=1)).reshape(-1, 4)
        return scores.masked_fill(~attributes[:, 0].reshape(-1, 4).bool(), -torch.inf)








def route_identity(routes, bits):
    return tuple(tuple(map(int, r)) for r in routes), tuple(tuple(map(int, d)) for d in bits)












class FixedWorkspace:
    """Reuse static fixed-task numeric tables, never HGA's search routines."""

    def __init__(self, taskset, config=ScientificConfig(), *, normalization=FeatureConfig(), diagnose=False):
        if not isinstance(taskset, FixedTaskset):
            raise TypeError('fixed-task GNN workspace requires immutable atom boundaries')
        self.taskset, self.config = taskset, config
        self.normalization = normalization
        self.diagnose = diagnose
        self.numeric = _HGAWorkspace(taskset.parents, config, TCP_SCOPE_V1 if config.tcp_constraints else FORMAL_SCOPE_V2,
                                     patterns=taskset.patterns)
        w = self.numeric
        self.index = {identifier: i for i, identifier in enumerate(w.ids)}
        self.scale = max(1., sum(config.process_time(p.length) for p in taskset.parents) / 4.)
        self.lengths = np.linalg.norm(w.points[:, 1] - w.points[:, 0], axis=1)
        self.centers = w.points.mean(axis=1)
        self.evaluations = 0
        self._evaluated = {}
        self.initial_candidates = []
        self.initialization = {}
        # The graph order follows FixedTaskset.tasks, independently of the
        # numeric catalog of every possible merged job.
        self.atom_nodes = tuple(self.index[t.task_id] for t in taskset.tasks)
        self.atom_index = {n: i for i, n in enumerate(self.atom_nodes)}
        self.job_atoms = tuple(tuple(self.atom_index[int(n)] for n in
                              w.atomic_nodes[w.fixed_starts[j]:w.fixed_stops[j]])
                               for j in range(len(w.ids)))
        self.parent_edges = []
        parents = {}
        for i, task in enumerate(taskset.tasks):
            parents.setdefault(task.source_parent_id, []).append(i)
        for group in parents.values():
            group.sort(key=lambda i: taskset.tasks[i].u_start)
            self.parent_edges.extend(zip(group, group[1:]))
        self.spatial_edges = {}
        for n in self.atom_nodes:
            nearest = sorted((float(w.travel[n, m].min()), m) for m in self.atom_nodes if n != m)[:4]
            for _, m in nearest:
                for a, b in ((n, m), (m, n)):
                    self.spatial_edges[self.atom_index[a], self.atom_index[b]] = w.travel[a, b].reshape(4).copy()
        self.home_travel = np.empty((4, len(self.atom_nodes), 2))
        # Reuse the native MOVE template for initial TCP approach times. This
        # constructs motion data only; it never runs scheduling/coordination.
        for r in range(4):
            home = np.array(_home(r, config))
            for i, n in enumerate(self.atom_nodes):
                points = np.array([[home, home], w.points[n]])
                for bit in (0, 1):
                    ops = _numeric_templates(np.array([0, 1], np.int64), np.array([0, bit], np.int64),
                        points, np.array([config.process_time(0.), w.processing[n]]),
                        config.empty_speed, config.t_pre, config.t_post)
                    self.home_travel[r, i, bit] = ops[ops[:, 8] == 0, 0].sum()

    def costs(self, routes, bits):
        w = self.numeric
        costs = np.array([_oriented_route_cost(r, d, w.travel, w.processing)
                          for r, d in zip(routes, bits)])
        loads = np.array([w.processing[r].sum() for r in routes])
        return costs, loads

    def evaluate(self, routes, bits):
        return self._evaluate(routes, bits, partial=False)

    def evaluate_partial(self, routes, bits):
        """Evaluate a legal prefix with the same, single native dispatch call."""
        return self._evaluate(routes, bits, partial=True)

    def _evaluate(self, routes, bits, *, partial):
        # Validate before consulting the cache: a cached prefix is not a
        # complete solution merely because its native schedule was feasible.
        try:
            (self.validate_partial if partial else self.validate)(routes, bits)
        except (ValueError, IndexError, TypeError):
            return State(routes, bits, math.inf, np.zeros(4), np.zeros(4), np.zeros(4),
                         [np.empty((0, 9)) for _ in range(4)], ScheduleStatus.INFEASIBLE)
        key = (self.config, self.numeric.scope,tuple(float(x) for x in self.numeric.parameters),route_identity(routes, bits))
        if key in self._evaluated:
            return self._evaluated[key]
        w = self.numeric
        trace = None
        native_code = np.full(1, -1, np.int64)
        if self.diagnose and not self.config.tcp_constraints:
            trace = np.empty((8,len(NATIVE_DIAGNOSTIC_FIELDS)))
            # Do not supply pair_status: that would change the original early
            # return and cause an unvisited rail to be evaluated after failure.
            value,vectors,operations,completion = _priority_arrays(
                routes,w.travel,w.processing,w.points,w.parameters,bits,diagnostic=trace)
        elif self.config.tcp_constraints:
            trace=np.zeros(2)
            value,vectors,operations,completion = _priority_arrays(
                routes,w.travel,w.processing,w.points,w.parameters,bits,native_code=native_code,dispatch_info=trace)
        else:
            value,vectors,operations,completion = _priority_arrays(
                routes,w.travel,w.processing,w.points,w.parameters,bits)
        self.evaluations += 1
        costs, loads = self.costs(routes, vectors)
        status = ScheduleStatus.FEASIBLE if math.isfinite(value) else ScheduleStatus.DEADLOCK
        if self.config.tcp_constraints:
            status = {0: ScheduleStatus.FEASIBLE, 1: ScheduleStatus.INFEASIBLE,
                      2: ScheduleStatus.DEADLOCK}.get(int(native_code[0]), ScheduleStatus.NUMERIC_FAILURE)
            if native_code[0] == 0 and not math.isfinite(value):
                status = ScheduleStatus.NUMERIC_FAILURE
        if (math.isnan(value) or not np.isfinite(costs).all() or not np.isfinite(completion).all()
                or any(not np.isfinite(ops).all() for ops in operations)):
            status = ScheduleStatus.NUMERIC_FAILURE
        result = State([r.copy() for r in routes], [d.copy() for d in vectors], float(value),
                       completion,costs,loads,operations,status,trace,
                       int(native_code[0]) if self.config.tcp_constraints else None)
        self._evaluated[key] = result
        return result

    def restore(self, payload):
        """Read a completed TRAIN teacher without rerunning its algorithm."""
        routes = [np.array([self.index[i] for i in row], np.int64) for row in payload['routes']]
        bits = [np.array(row, np.int64) for row in payload['directions']]
        self.validate(routes, bits)
        return self.evaluate(routes, bits)

    def solution(self, state):
        return self.numeric.solution(state.routes, self.numeric.initial_selected)

    def schedule_result(self, state):
        """Package the already computed arrays; do not invoke the kernel again."""
        result = _schedule_from_arrays(state.value, state.bits, state.operations, state.completion,
                                      self.numeric.ids, TCP_EVENT_POLICY_ID if self.config.tcp_constraints else
                                      'NATIVE_PRIORITY_FOUR_ROBOTS_EXPLICIT_DIRECTIONS')
        return replace(result, status=state.status, cmax=state.value if state.feasible else None)

    def diagnostic_record(self, state):
        """Decode the trace attached to this cached evaluation; no scheduling."""
        trace = state.native_trace
        if trace is None:
            return dict(available=False,evaluation_status=state.status.value)
        if self.config.tcp_constraints:
            return dict(available=True,evaluation_status=state.status.value,
                selected_strategy='S3a-only',native_code=state.native_code,
                completed_jobs=int(trace[1]))
        names = ('upper_initial','upper_forward','upper_reverse','lower_initial','lower_forward',
                 'lower_reverse','cross_rail')
        stages = {0:'NONE',1:'SAME_RAIL_INITIAL',2:'FOLLOW_CURRENT_OPERATION',3:'FOLLOW_WAIT',
                  4:'CROSS_RAIL_INITIAL',5:'CROSS_RAIL_OPERATION',6:'DIRECTION_SELECTION',8:'CMAX_CUTOFF'}
        integer_fields = {'outcome','stage','blocked_robot','blocker_robot','blocked_operation_kind',
                          'blocker_operation_kind','blocked_node','blocker_node','current_operation_kind','current_node'}
        events = {}
        for index,name in enumerate(names,1):
            row = trace[index]
            event = {key:(int(value) if key in integer_fields else float(value)) if math.isfinite(value) else None
                     for key,value in zip(NATIVE_DIAGNOSTIC_FIELDS,row)}
            event['status'] = 'FAILED' if row[0] < 0 else 'SUCCESS' if row[0] > 0 else 'NOT_ATTEMPTED'
            event['stage_name'] = stages.get(event['stage'],'NOT_ATTEMPTED')
            for key in ('same_rail_order','tcp','delay_same_rail_order','delay_tcp'):
                event[key] = event[key] == 1
            for key in ('blocked','blocker','current'):
                node = event[f'{key}_node']
                event[f'{key}_weld_id'] = self.numeric.ids[node] if node is not None and 0 <= node < len(self.numeric.ids) else None
            events[name] = event
        stage,event_index = int(trace[0,2]),int(trace[0,3])
        root = events[names[event_index-1]] if event_index else {}
        failures = [event for event in events.values() if event['status'] == 'FAILED']
        waits = [event for event in failures if 4 in (event['blocked_operation_kind'],event['blocker_operation_kind'])]
        upper_both = all(events[key]['status']=='FAILED' for key in ('upper_forward','upper_reverse'))
        lower_both = all(events[key]['status']=='FAILED' for key in ('lower_forward','lower_reverse'))
        initial = [events[key] for key in ('upper_initial','lower_initial') if events[key]['status']=='FAILED']
        primary_stage = {0:'NONE',1:'SAME_RAIL_INITIAL',2:'SAME_RAIL_BOTH_PRIORITIES',
                         4:'CROSS_RAIL_INITIAL',5:'CROSS_RAIL_OPERATION',6:'DIRECTION_SELECTION'}.get(stage,'UNKNOWN')
        reason = ('SAME_RAIL_ORDER_AND_TCP' if root.get('same_rail_order') and root.get('tcp') else
                  'SAME_RAIL_ORDER' if root.get('same_rail_order') else 'TCP' if root.get('tcp') else primary_stage)
        if stage == 2:
            reason = 'BOTH_PRIORITY_ORDERS_FAILED'
        decisive = ([events['upper_forward'],events['upper_reverse']] if stage==2 and event_index==2 else
                    [events['lower_forward'],events['lower_reverse']] if stage==2 and event_index==5 else [root])
        return dict(available=True,evaluation_status=state.status.value,pair_status=[int(trace[0,0]),int(trace[0,1])],
            events=events,final_failure=root,failure_stage=primary_stage,failure_reason=reason,
            same_rail_initial_order_conflict=any(e['same_rail_order'] for e in initial),
            same_rail_initial_tcp_conflict=any(e['tcp'] for e in initial),
            upper_both_priorities_failed=upper_both,lower_both_priorities_failed=lower_both,
            has_wait_conflict=bool(waits),wait_conflict_same_rail_order=any(e['same_rail_order'] for e in waits),
            wait_conflict_tcp=any(e['tcp'] for e in waits),
            decisive_wait_conflict=any(4 in (e.get('blocked_operation_kind'),e.get('blocker_operation_kind')) for e in decisive),
            cross_rail_initial_conflict=stage==4,cross_rail_operation_conflict=stage==5,
            cross_rail_wait_conflict=stage==5 and 4 in (root.get('blocked_operation_kind'),root.get('blocker_operation_kind')))

    def validate_partial(self, routes, bits):
        w = self.numeric
        if len(routes) != 4 or len(bits) != 4:
            raise ValueError('exactly four routes and direction vectors are required')
        coverage = np.zeros(len(w.atomic_nodes), np.int64)
        for r in range(4):
            if len(routes[r]) != len(bits[r]) or np.any((bits[r] != 0) & (bits[r] != 1)):
                raise ValueError('invalid direction genes')
            if np.any((routes[r] < 0) | (routes[r] >= len(w.ids))):
                raise ValueError('unknown merged job')
            if np.any(~w.eligible[routes[r], r]):
                raise ValueError('robot reachability violation')
            for node in routes[r]:
                coverage[w.fixed_starts[node]:w.fixed_stops[node]] += 1
        if np.any(coverage > 1):
            raise ValueError('fixed atoms cannot be covered more than once')
        merged, ds = _merge_fixed_arrays(routes, bits, w.fixed_starts, w.fixed_stops, w.fixed_lookup)
        if any(not np.array_equal(a, b) for a, b in zip(routes, merged)):
            raise ValueError('contiguous owned atoms have not been merged')
        return True

    def validate(self, routes, bits):
        self.validate_partial(routes, bits)
        w = self.numeric
        if sum(int(w.fixed_stops[n] - w.fixed_starts[n]) for route in routes for n in route) != len(w.atomic_nodes):
            raise ValueError('fixed atoms must be covered exactly once')
        return True

    def _initial_coverage(self, state):
        w = self.numeric
        return sum(int(w.fixed_stops[n] - w.fixed_starts[n]) for row in state.routes for n in row)

    def _initial_pending(self, state):
        """Read the next uncommitted operation from this call's native arrays."""
        pending = []
        for robot, route in enumerate(state.routes):
            committed = int(np.count_nonzero(state.operations[robot][:, 8] != 4))
            if committed >= 4 * len(route) - 1:
                continue
            job = 0 if committed < 3 else 1 + (committed - 3) // 4
            kind = committed + 1 if committed < 3 else (committed - 3) % 4
            pending.append((robot, int(route[job]), kind))
        return pending

    def _initial_rail_overlap(self, routes):
        # A ranking hint only. Native dispatch alone decides feasibility.
        # Retaining a low-interaction lane avoids committing both same-rail
        # robots to overlapping longitudinal regions early in construction.
        risk = 0.
        for left in (0, 2):
            if len(routes[left]) and len(routes[left + 1]):
                a = self.numeric.points[routes[left], :, 0]
                b = self.numeric.points[routes[left + 1], :, 0]
                risk += max(0., float(a.max() + self.config.same_rail_sd - b.min()))
        # Shared-band tasks with a choice of rail should stay with interacting
        # jobs when possible. Splitting nearby jobs across rails introduces DD
        # conflicts even when each rail uses only one robot.
        upper = np.concatenate((routes[0], routes[1]))
        lower = np.concatenate((routes[2], routes[3]))
        if len(upper) and len(lower):
            a, b = self.numeric.points[upper], self.numeric.points[lower]
            gap = np.maximum(a.min(axis=1)[:, None, :] - b.max(axis=1)[None, :, :],
                             b.min(axis=1)[None, :, :] - a.max(axis=1)[:, None, :])
            risk += self.config.opposing_rail_dd * int(np.count_nonzero(
                (gap[:, :, 0] <= self.config.opposing_rail_dd)
                & (gap[:, :, 1] < self.config.opposing_rail_dd)))
        return risk



    def _initial_deadlock_progress(self, state):
        w = self.numeric
        completed = sum(int(w.fixed_stops[int(op[7])] - w.fixed_starts[int(op[7])])
                        for ops in state.operations for op in ops if op[8] == 3)
        posts = sum(int(np.count_nonzero(ops[:, 8] == 3)) for ops in state.operations)
        return (-completed, -posts, -sum(map(len, state.operations)),
                -self._initial_coverage(state), float(max(state.costs)))

    def _initial_conflicts(self, routes, bits):
        w = self.numeric
        return sum(bool(initial_pair_conflict(w.points[routes[r][0], bits[r][0]],
                       w.points[routes[s][0], bits[s][0]], r, s, w.parameters))
                   for r in range(4) for s in range(r + 1, 4) if len(routes[r]) and len(routes[s]))

    def _initial_repair_candidates(self, state, limit):
        """Whole-job insertion and eligible relocation; no dispatch or swap.

        Pending jobs are candidates, not an inferred causal conflict pair.
        All changed ownership is canonicalized by the existing fixed merger.
        """
        w = self.numeric
        pools = {'FIRST_TCP': [], 'INSERTION': [], 'MOVE': []}
        seen = {route_identity(state.routes, state.bits)}
        original_conflicts = self._initial_conflicts(state.routes, state.bits)

        def offer(kind, routes, bits, priority, group):
            routes, bits = _merge_fixed_arrays(routes, bits, w.fixed_starts, w.fixed_stops, w.fixed_lookup)
            try:
                self.validate(routes, bits)
            except (ValueError, IndexError, TypeError):
                return
            # Relocating a first job can expose an illegal first TCP pair.
            # Reuse the existing exact initial-position predicate so those
            # impossible candidates do not occupy the small repair budget.
            if self.config.tcp_constraints:
                conflicts = self._initial_conflicts(routes, bits)
                if conflicts and (state.native_code != 1 or conflicts >= original_conflicts):
                    return
            identity = route_identity(routes, bits)
            if identity in seen:
                return
            seen.add(identity)
            costs, _ = self.costs(routes, bits)
            rank = (priority, self._initial_rail_overlap(routes),
                    float(max(costs) - max(state.costs)), float(costs.sum() - state.costs.sum()))
            pools[kind].append((rank, group, routes, bits))

        if state.native_code == 1:
            routes, bits = _repair_oriented_first(state.routes, state.bits, w.points,
                w.travel, w.parameters, len(w.processing))
            offer('FIRST_TCP', routes, bits, (0, 0), (-1,))

        for robot, node, _ in self._initial_pending(state):
            position = int(np.flatnonzero(state.routes[robot] == node)[0])
            count = len(state.routes[robot])
            for offset in (1, 2, 3, -1, -2, -3):
                target = position + offset
                if not 0 <= target < count:
                    continue
                if target > position:
                    segments = ((robot, 0, position, False), (robot, position + 1, target + 1, False),
                                (robot, position, position + 1, False), (robot, target + 1, count, False))
                else:
                    segments = ((robot, 0, target, False), (robot, position, position + 1, False),
                                (robot, target, position, False), (robot, position + 1, count, False))
                for flip in (False, True):
                    routes, bits = list(state.routes), list(state.bits)
                    routes[robot] = _materialize_segments(segments, state.routes)
                    bits[robot] = _materialize_directions(segments, state.bits)
                    if flip:
                        bits[robot][target] = 1 - bits[robot][target]
                    offer('INSERTION', routes, bits, (int(offset < 0), int(flip)), (robot, node))

            # Use the existing joint insertion helper for a promising target
            # gap. The source job is removed before choosing that gap.
            reduced, directions = list(state.routes), list(state.bits)
            reduced[robot] = np.delete(reduced[robot], position)
            directions[robot] = np.delete(directions[robot], position)
            targets = sorted((int(r) for r in np.flatnonzero(w.eligible[node]) if r != robot),
                             key=lambda r: (r // 2 != robot // 2, r))
            for other in targets:
                eligible = w.eligible.copy()
                eligible[node] = False
                eligible[node, other] = True
                chosen, gap, _ = _insert_fixed_oriented(node, reduced, directions, eligible,
                    w.travel, w.processing, w.fixed_starts, w.fixed_stops, w.fixed_lookup, False)
                if chosen != other:
                    continue
                gaps = dict.fromkeys((int(gap), max(0, int(gap) - 1),
                                      min(len(reduced[other]), int(gap) + 1)))
                for gap in gaps:
                    # M1's static interval descriptors only materialize a
                    # whole relocation; no M1--M6 search or scoring is called.
                    a, b = _move_segments(state.routes, 1, robot, position, other, gap - 1)
                    for flip in (False, True):
                        routes, bits = list(state.routes), list(state.bits)
                        routes[robot] = _materialize_segments(a, state.routes)
                        bits[robot] = _materialize_directions(a, state.bits)
                        routes[other] = _materialize_segments(b, state.routes)
                        bits[other] = _materialize_directions(b, state.bits)
                        if flip:
                            bits[other][gap] = 1 - bits[other][gap]
                        offer('MOVE', routes, bits, (int(robot // 2 != other // 2), int(flip)),
                              (robot, node, other))

        for values in pools.values():
            values.sort(key=lambda item: item[0])
        # Reserve opportunities for relocation after insertion has failed,
        # rather than filling every native slot with orientation variants.
        selected = []
        first = min(1, len(pools['FIRST_TCP']))
        quotas = {'FIRST_TCP': first, 'INSERTION': (limit-first+1) // 2, 'MOVE': (limit-first) // 2}
        used = {}
        for kind, values in pools.items():
            indices, groups = [], set()
            quota = min(quotas[kind], len(values))
            # One job's three nearby gaps must not crowd out another pending
            # job or every other eligible receiving robot. Within this small
            # representative set, keep the same geometry/cost ordering.
            for index, (_, group, _, _) in enumerate(values):
                if len(indices) == quota:
                    break
                if group not in groups:
                    groups.add(group)
                    indices.append(index)
            for index in range(len(values)):
                if len(indices) == quota:
                    break
                if index not in indices:
                    indices.append(index)
            used[kind] = set(indices)
            selected.extend((kind, values[index][2], values[index][3]) for index in indices)
        for kind, values in pools.items():
            for index, (_, _, routes, bits) in enumerate(values):
                if len(selected) == limit:
                    break
                if index not in used[kind]:
                    selected.append((kind, routes, bits))
        selected.sort(key=lambda item: ('FIRST_TCP', 'INSERTION', 'MOVE').index(item[0]))
        return selected[:limit]

    def _repair_deadlocked_initial_state(self, state, deadline, *, max_evaluations=16):
        """Two layers for a complete code-1/2 state; 16 calls total across roots."""
        stats = self.initialization
        self._initial_repair_witness = state
        for key in ('repair_roots', 'repair_evaluations', 'repair_depth'):
            stats.setdefault(key, 0)
        stats.setdefault('repair_operation', '')
        if (state.native_code not in (1, 2) or state.status not in (ScheduleStatus.DEADLOCK, ScheduleStatus.INFEASIBLE)
                or stats['repair_roots'] >= 2 or max_evaluations <= 0 or time.perf_counter() >= deadline):
            return None
        try:
            self.validate(state.routes, state.bits)
        except (ValueError, IndexError, TypeError):
            return None
        stats['repair_roots'] += 1
        start_calls = self.evaluations
        budget = min(16, max_evaluations, 16 - stats['repair_evaluations'])
        parents = [(state, '')]
        first_limit = min(8, max(1, budget // 2))
        second_limit = min(4, max(1, (budget-first_limit) // 2))
        for depth, limit in ((1, first_limit), (2, second_limit)):
            failed = []
            for parent, path in parents:
                if time.perf_counter() >= deadline or self.evaluations - start_calls >= budget:
                    break
                for operation, routes, bits in self._initial_repair_candidates(parent, limit):
                    if time.perf_counter() >= deadline or self.evaluations - start_calls >= budget:
                        break
                    try:
                        self.validate(routes, bits)
                    except (ValueError, IndexError, TypeError):
                        stats['structural_invalid_evaluations'] = stats.get('structural_invalid_evaluations', 0) + 1
                        continue
                    previous = self.evaluations
                    candidate = self.evaluate(routes, bits)
                    fresh = self.evaluations - previous
                    stats['repair_evaluations'] += fresh
                    chain = f'{path}>{operation}' if path else operation
                    if (candidate.feasible and candidate.native_code == 0 and math.isfinite(candidate.value)):
                        self.validate(candidate.routes, candidate.bits)
                        stats.update(repair_operation=chain, repair_depth=depth)
                        return candidate
                    if candidate.status is ScheduleStatus.DEADLOCK:
                        stats['deadlock_evaluations'] = stats.get('deadlock_evaluations', 0) + fresh
                        failed.append((candidate, chain))
                        if (self._initial_repair_witness.native_code == 1 or
                            self._initial_deadlock_progress(candidate) < self._initial_deadlock_progress(self._initial_repair_witness)):
                            self._initial_repair_witness = candidate
                    elif candidate.native_code == 1:
                        stats['initial_conflict_evaluations'] = stats.get('initial_conflict_evaluations', 0) + fresh
                        failed.append((candidate, chain))
                        if (self._initial_repair_witness.native_code == 1 and
                            self._initial_conflicts(candidate.routes, candidate.bits) <
                            self._initial_conflicts(self._initial_repair_witness.routes, self._initial_repair_witness.bits)):
                            self._initial_repair_witness = candidate
                    elif candidate.status is ScheduleStatus.NUMERIC_FAILURE:
                        stats['numeric_failure_evaluations'] = stats.get('numeric_failure_evaluations', 0) + fresh
            parents = sorted(failed, key=lambda item: (item[0].native_code == 1,
                self._initial_conflicts(item[0].routes, item[0].bits), self._initial_deadlock_progress(item[0])))[:2]
            if not parents:
                break
        return None

    def initialize_feasible(self, rng, deadline=None, *, max_evaluations=32, mode='first_feasible'):
        """Six bounded complete constructions, optionally retaining the best native Cmax."""
        if max_evaluations < 1:
            raise ValueError('initialization evaluation budget must be positive')
        if mode not in ('first_feasible', 'best_of_k'):
            raise ValueError('unknown initialization mode')
        max_evaluations = min(32, max_evaluations)
        started = time.perf_counter()
        deadline = min(deadline if deadline is not None else started + 5., started + 5.)
        base_calls = self.evaluations
        stats = dict(method=('COMPLETE_GREEDY_FIRST_FEASIBLE' if mode == 'first_feasible'
                             else 'COMPLETE_GREEDY_BEST_OF_K'), mode=mode, status='DEADLOCK', failure_reason='',
                     attempted_sources=[], construction_attempts=0, construction_s=0.,
                     construction_evaluations=0, covered_atoms=0, completed_posts=0,
                     native_evaluations=0, max_evaluations=max_evaluations,
                     initial_conflict_evaluations=0, deadlock_evaluations=0,
                     numeric_failure_evaluations=0, structural_invalid_evaluations=0,
                     repair_roots=0, repair_evaluations=0, repair_operation='', repair_depth=0,
                     distinct_candidates=0, feasible_candidates=0, first_feasible_cmax_s=None,
                     first_feasible_native_cmax_s=None,
                     initial_native_cmax_s=None)
        self.initialization = stats
        self.initial_candidates = []
        self._initial_repair_roots = []
        failures, seeds, identities, feasible = [], set(), set(), []
        best_failure, best_source, last_error = None, '', ''
        sources = ('restricted_first', 'load_travel', 'spatial', 'randomized_insertion',
                   'randomized_insertion', 'randomized_insertion')

        def accepted(state):
            return state.status is ScheduleStatus.FEASIBLE and state.native_code == 0 and math.isfinite(state.value)

        def remember(state, source):
            nonlocal best_failure, best_source
            if best_failure is None or (
                    state.native_code != 2, self._initial_deadlock_progress(state)) < (
                    best_failure.native_code != 2, self._initial_deadlock_progress(best_failure)):
                best_failure, best_source = state, source
            stats['covered_atoms'] = max(stats['covered_atoms'], self._initial_coverage(state))
            stats['completed_posts'] = max(stats['completed_posts'], sum(
                int(np.count_nonzero(ops[:, 8] == 3)) for ops in state.operations))

        def success(state, source):
            self.validate(state.routes, state.bits)
            stats.update(status='FEASIBLE', failure_reason='', source=source,
                         covered_atoms=len(self.numeric.atomic_nodes),
                         initial_native_cmax_s=state.value,
                         native_evaluations=self.evaluations-base_calls,
                         runtime_s=time.perf_counter()-started)
            self.initial_candidates = sorted((item[0] for item in feasible), key=lambda item: item.value) or [state]
            return state

        for attempt, source in enumerate(sources):
            if time.perf_counter() >= deadline or self.evaluations-base_calls >= max_evaluations:
                break
            label = source if attempt < 4 else f'{source}_restart_{attempt-3}'
            construct_rng = rng
            if attempt >= 4:
                seed = rng.getrandbits(64)
                while seed in seeds:
                    seed += 1
                seeds.add(seed)
                construct_rng = random.Random(seed)
            stats['attempted_sources'].append(label)
            stats['construction_attempts'] += 1
            tick = time.perf_counter()
            try:
                routes, bits = self._construct_initial(source, construct_rng, deadline=deadline)
                self.validate(routes, bits)
            except TimeoutError as error:
                last_error = str(error)
                break
            except (ValueError, IndexError, TypeError) as error:
                stats['structural_invalid_evaluations'] += 1
                last_error = f'{label}: {error}'
                continue
            finally:
                stats['construction_s'] += time.perf_counter()-tick
            if time.perf_counter() >= deadline:
                break
            identity = route_identity(routes, bits)
            if identity in identities:
                continue
            identities.add(identity)
            stats['distinct_candidates'] = len(identities)
            previous = self.evaluations
            state = self.evaluate(routes, bits)
            fresh = self.evaluations-previous
            stats['construction_evaluations'] += fresh
            if accepted(state):
                feasible.append((state, label))
                stats['feasible_candidates'] = len(feasible)
                if stats['first_feasible_cmax_s'] is None:
                    stats['first_feasible_cmax_s'] = state.value
                    stats['first_feasible_native_cmax_s'] = state.value
                if mode == 'first_feasible':
                    return success(state, label)
                continue
            remember(state, label)
            if state.native_code == 1:
                stats['initial_conflict_evaluations'] += fresh
            elif state.status is ScheduleStatus.DEADLOCK and state.native_code == 2:
                stats['deadlock_evaluations'] += fresh
            else:
                stats['numeric_failure_evaluations'] += fresh
            if state.native_code not in (1, 2):
                continue
            if route_identity(state.routes, state.bits) in {
                    route_identity(old.routes, old.bits) for old, _ in failures}:
                continue
            failures.append((state, label))
            initial = sorted((pair for pair in failures if pair[0].native_code == 1),
                             key=lambda pair: self._initial_conflicts(pair[0].routes, pair[0].bits))
            blocked = sorted((pair for pair in failures if pair[0].native_code == 2),
                             key=lambda pair: self._initial_deadlock_progress(pair[0]))
            # Try initial-position repair first. If it needs no native call,
            # the remaining root can use the unspent shared repair budget.
            failures = ([initial[0], blocked[0]] if initial and blocked else (blocked or initial)[:2])

        if feasible:
            return success(*min(feasible, key=lambda item: item[0].value))

        self._initial_repair_roots = [state for state, _ in failures]
        for index, (state, source) in enumerate(failures):
            remaining = min(max_evaluations-(self.evaluations-base_calls), 16-stats['repair_evaluations'])
            if remaining <= 0 or time.perf_counter() >= deadline:
                break
            allowance = max(1, remaining // (len(failures)-index))
            repaired = self._repair_deadlocked_initial_state(state, deadline, max_evaluations=allowance)
            if repaired is not None and accepted(repaired):
                feasible.append((repaired, source))
                stats['feasible_candidates'] = 1
                stats['first_feasible_cmax_s'] = repaired.value
                stats['first_feasible_native_cmax_s'] = repaired.value
                return success(repaired, source)
            remember(self._initial_repair_witness, source)

        stop = ('TIME_LIMIT' if time.perf_counter() >= deadline else
                'EVALUATION_LIMIT' if self.evaluations-base_calls >= max_evaluations else
                'NO_FEASIBLE_COMPLETE_CANDIDATE')
        code = best_failure.native_code if best_failure is not None else None
        status = (best_failure.status.value if best_failure is not None else
                  'STRUCTURAL_INVALID' if stats['structural_invalid_evaluations'] else 'NUMERIC_FAILURE')
        if stop in ('TIME_LIMIT', 'EVALUATION_LIMIT'):
            status = stop
        elif status == 'FEASIBLE':
            status = 'NUMERIC_FAILURE'
        pending = ', '.join(f'R{r+1}:{("MOVE", "SETUP", "WELD", "POST")[kind]}:{self.numeric.ids[node]}'
                            for r, node, kind in self._initial_pending(best_failure)) if best_failure is not None else ''
        stats.update(status=status, failure_native_code=code, failure_pending=pending,
                     source=best_source, native_evaluations=self.evaluations-base_calls,
                     runtime_s=time.perf_counter()-started,
                     failure_reason=f'{stop}; native_code={code}; source={best_source}; pending={pending}; '
                                    f'construct_s={stats["construction_s"]:.6f}; '
                                    f'repair_evaluations={stats["repair_evaluations"]}; error={last_error}')
        return None

    def _construct_initial(self, source, rng, *, deadline=None):
        """Four small construction sources on the unchanged fixed atoms."""
        w = self.numeric
        if source not in ('restricted_first', 'load_travel', 'spatial', 'randomized_insertion'):
            raise ValueError(f'unknown construction source: {source}')
        routes = [np.empty(0, np.int64) for _ in range(4)]
        bits = [np.empty(0, np.int64) for _ in range(4)]
        if source == 'spatial':
            # Spatial greedy assignment; atom boundaries remain unchanged.
            groups = [[], []]
            for node in sorted(w.atomic_nodes, key=lambda n: (-self.lengths[n], int(n))):
                if deadline is not None and time.perf_counter() >= deadline:
                    raise TimeoutError('complete spatial construction deadline')
                eligible = [rail for rail in (0, 1) if np.any(w.eligible[node, 2 * rail:2 * rail + 2])]
                if not eligible:
                    raise ValueError(f'fixed atom has no eligible robot: {w.ids[node]}')
                # Shared-band jobs stay on a consistent rail. Balancing them
                # across rails adds DD interactions without helping this
                # feasibility-only stage.
                rail = min(eligible)
                groups[rail].append(int(node))
            for rail, nodes in enumerate(groups):
                nodes.sort(key=lambda n: (self.centers[n, 0], self.centers[n, 1], n))
                if not len(nodes):
                    continue
                assigned = [[], []]
                for node in nodes:
                    # Prefer one active robot per rail; use the other when
                    # hard qualification requires it, never relax eligibility.
                    preferred = 2 * rail
                    robot = preferred if w.eligible[node, preferred] else 2 * rail + 1 - (preferred % 2)
                    if not w.eligible[node, robot]:
                        raise ValueError(f'no qualified spatial owner: {w.ids[node]}')
                    assigned[robot % 2].append(node)
                for side, owned in enumerate(assigned):
                    r = 2 * rail + side
                    routes[r] = np.array(owned, np.int64)
                    bits[r] = np.zeros(len(owned), np.int64)
            routes, bits = _merge_fixed_arrays(routes, bits, w.fixed_starts, w.fixed_stops, w.fixed_lookup)
            rail_work = [sum(float(w.processing[routes[r]].sum()) for r in (left, left + 1))
                         for left in (0, 2)]
            # The light rail clears the shared band while the heavy rail is
            # still outside it. Both routes sweep in the same Y order, rather
            # than approaching the shared band from both sides at the end.
            ascending = rail_work[1] > rail_work[0]
            for r in range(4):
                pending = list(map(int, routes[r]))
                ordered, directions = [], []
                point = np.array(_home(r, self.config))
                while pending:
                    if deadline is not None and time.perf_counter() >= deadline:
                        raise TimeoutError('complete spatial ordering deadline')
                    _, _, _, node, direction = min(
                        ((self.centers[n, 1] if ascending else -self.centers[n, 1]),
                         (self.config.workspace_y[1] - w.points[n, 1-d, 1] if r < 2 else
                          w.points[n, 1-d, 1] - self.config.workspace_y[0]),
                         float(np.linalg.norm(w.points[n, d] - point)), n, d)
                        for n in pending for d in (0, 1))
                    pending.remove(node)
                    ordered.append(node); directions.append(direction)
                    point = w.points[node, 1 - direction]
                routes[r] = np.array(ordered, np.int64)
                bits[r] = np.array(directions, np.int64)
        else:
            pending = list(map(int, w.atomic_nodes))
            if source == 'randomized_insertion':
                rng.shuffle(pending)
            elif source == 'restricted_first':
                pending.sort(key=lambda n: (int(w.eligible[n].sum()), -w.processing[n], n))
            else:
                pending.sort(key=lambda n: (-w.processing[n], n))
            for node in pending:
                if deadline is not None and time.perf_counter() >= deadline:
                    raise TimeoutError(f'complete {source} construction deadline')
                if source == 'load_travel':
                    choices = []
                    for robot in np.flatnonzero(w.eligible[node]):
                        eligible = w.eligible.copy()
                        eligible[node] = False; eligible[node, robot] = True
                        r, position, bit = _insert_fixed_oriented(node, routes, bits, eligible,
                            w.travel, w.processing, w.fixed_starts, w.fixed_stops, w.fixed_lookup, False)
                        if r < 0:
                            continue
                        proposed, ds = list(routes), list(bits)
                        _put_oriented(proposed, ds, node, bit, r, position)
                        proposed, ds = _merge_fixed_arrays(proposed, ds, w.fixed_starts, w.fixed_stops, w.fixed_lookup)
                        costs, loads = self.costs(proposed, ds)
                        choices.append((float(max(loads) + .5 * max(costs - loads)),
                                        float(max(costs)), int(r), proposed, ds))
                    if not choices:
                        raise ValueError(f'no qualified load/travel insertion: {w.ids[node]}')
                    _, _, _, routes, bits = min(choices, key=lambda item: item[:3])
                else:
                    r, position, bit = _insert_fixed_oriented(
                        node, routes, bits, w.eligible, w.travel, w.processing,
                        w.fixed_starts, w.fixed_stops, w.fixed_lookup, True)
                    if r < 0:
                        raise ValueError(f'no qualified fixed insertion: {w.ids[node]}')
                    _put_oriented(routes, bits, node, bit, r, position)
                    routes, bits = _merge_fixed_arrays(routes, bits, w.fixed_starts, w.fixed_stops, w.fixed_lookup)
        return _repair_oriented_first(routes, bits, w.points, w.travel, w.parameters, len(w.processing))








def local_graph(workspace, state, actions):
    """Complete atomic heterograph, shared by supervision and inference.

    Numeric merged-job IDs remain search metadata. Every graph task node is
    one immutable FixedTaskset.tasks entry. No scheduler is invoked here.
    """
    w = workspace.numeric
    norm = workspace.normalization
    robot_base = len(workspace.taskset.tasks)
    x = np.zeros((robot_base + 4, len(NODE_FEATURES)), np.float32)
    origin = np.array([norm.x_bounds[0], norm.y_bounds[0]])
    span = np.array([norm.x_bounds[1] - norm.x_bounds[0], norm.y_bounds[1] - norm.y_bounds[0]])
    def coordinates(points):
        return 2. * (np.asarray(points) - origin) / span - 1.
    owners = np.full(robot_base, -1, np.int64)
    for j, task in enumerate(workspace.taskset.tasks):
        x[j, 0] = 1.
        x[j, 2:6] = coordinates([task.start, task.end]).flatten()
        x[j, 6:9] = (task.length / norm.length_ref, task.u_start, task.u_end)
    for r in range(4):
        for i, node in enumerate(state.routes[r]):
            atoms = workspace.job_atoms[int(node)]
            owners[list(atoms)] = r
            x[list(atoms), 9:12] = (1., i / max(1, len(state.routes[r]) - 1), int(state.bits[r][i]))
    feedback = np.full(4, state.feasible, bool)
    approach = workspace.home_travel.copy()
    for r in range(4):
        x[robot_base + r, 1] = 1.
        x[robot_base + r, 2 + r] = 1.
        tcp = _home(r, workspace.config)
        if len(state.routes[r]):
            tail, bit = int(state.routes[r][-1]), int(state.bits[r][-1])
            tcp = w.points[tail, 1 - bit]
            approach[r] = w.travel[tail, list(workspace.atom_nodes), bit, :]
        x[robot_base + r, 6:8] = coordinates(tcp)
        ops = state.operations[r] if len(state.operations) == 4 else np.empty((0, 9))
        empty = float((ops[ops[:, 8] == 0, 6] - ops[ops[:, 8] == 0, 5]).sum())
        waiting = float((ops[ops[:, 8] == 4, 6] - ops[ops[:, 8] == 4, 5]).sum())
        # Partial timelines are not complete observations. The validity bit
        # is embedded separately, keeping both node types at twelve inputs.
        completion = float(state.completion[r]) if np.isfinite(state.completion[r]) else 0.
        if not feedback[r]:
            empty = completion = waiting = 0.
        x[robot_base + r, 8:12] = np.array([state.loads[r], empty, completion, waiting]) / norm.time_ref

    edges = {(i, i, 0): (0., 0., 0., 0.) for i in range(len(x))}
    for a, b in workspace.parent_edges:
        edges[a, b, 2] = (0., 0., 0., 0.)
        edges[b, a, 3] = (0., 0., 0., 0.)
    for (a, b), travel in workspace.spatial_edges.items():
        edges[a, b, 6] = tuple(travel / norm.time_ref)
    def endpoints(node, direction):
        atoms = workspace.job_atoms[int(node)]
        return (atoms[0], atoms[-1]) if direction == 0 else (atoms[-1], atoms[0])
    for r in range(4):
        for i in range(1, len(state.routes[r])):
            a, b = map(int, state.routes[r][i - 1:i + 1])
            da, db = map(int, state.bits[r][i - 1:i + 1])
            entry_a, exit_a = endpoints(a, da)
            entry_b, exit_b = endpoints(b, db)
            edges[exit_a, entry_b, 4] = (0., 0., float(w.travel[a, b, da, db]) / norm.time_ref, 0.)
            # Reversing a job transition uses the other job's exit and entry
            # atoms, which need not equal the forward endpoints.
            edges[exit_b, entry_a, 5] = (0., 0., float(w.travel[b, a, db, da]) / norm.time_ref, 0.)
    for j, n in enumerate(workspace.atom_nodes):
        for robot in range(4):
            attr = (float(w.eligible[n, robot]), float(owners[j] == robot),
                    *map(float, approach[robot, j] / norm.time_ref))
            edges[j, robot_base + robot, 1] = attr
            edges[robot_base + robot, j, 1] = attr
    ordered = sorted(edges)
    involved, membership = [], []
    for k, a in enumerate(actions):
        groups = (workspace.job_atoms[a.moved], workspace.job_atoms[a.v] if a.v >= 0 else (robot_base + a.rv,),
                  (robot_base + a.ru,), (robot_base + a.rv,))
        involved.append([group[0] for group in groups])
        membership.extend((n, 4 * k + j) for j, group in enumerate(groups) for n in group)
    return LocalGraph(
        torch.from_numpy(x),
        torch.tensor([(a, b) for a, b, _ in ordered], dtype=torch.long).t().contiguous(),
        torch.tensor([relation for _, _, relation in ordered], dtype=torch.long),
        torch.tensor([edges[key] for key in ordered], dtype=torch.float32),
        torch.tensor(involved, dtype=torch.long).reshape(-1, 4),
        torch.tensor(np.array([a.features for a in actions]), dtype=torch.float32).reshape(-1, len(ACTION_FEATURES)),
        torch.tensor(membership, dtype=torch.long).reshape(-1, 2).t().contiguous(),
        tuple(t.task_id for t in workspace.taskset.tasks),
        tuple(t.source_parent_id for t in workspace.taskset.tasks), workspace.atom_nodes,
        torch.from_numpy(feedback), norm)


def initial_assignment_graph(workspace):
    """Build the graph available before assigning or scheduling any task."""
    zeros = np.zeros(4)
    empty = State([()] * 4, [()] * 4, math.inf, zeros, zeros, zeros, [], ScheduleStatus.INFEASIBLE)
    return local_graph(workspace, empty, ())















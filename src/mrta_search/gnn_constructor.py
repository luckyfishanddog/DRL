"""GNN welding assignment and complete-parent route construction.

The fixed-pattern policies and the joint all-pattern constructor share the existing
two-layer GAT and native legal insertion states. CompleteParentGNN scores mode,
robot assignment, insertion positions and directions as a single atomic action.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
import itertools
from itertools import product
import math
import random
import time
from typing import Mapping, NamedTuple, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from mrta_reference.geometry import (
    _axis_band_interval,
    blocks_for_pattern,
    build_legal_pattern_catalog,
    oriented_endpoints,
    robot_is_eligible,
    whole_eligible_rails,
)
from mrta_reference.model import (
    CanonicalSolution,
    Operation,
    ParentWeld,
    Rail,
    RobotRoute,
    Route,
    ScientificConfig,
    SplitKind,
    SplitPattern,
    WeldingBlock,
)
from mrta_reference.scope import FORMAL_SCOPE_V2
from mrta_reference.scheduler import build_operation_templates
from mrta_reference.solution import canonicalize, block_map

from .direction import _initial_error


NODE_DIM = 20
DYNAMIC_DIM = 13
CONFLICT_STATE_DIM = 12
# Static risk and measured blocking deliberately have different relation IDs.
GRAPH_RELATIONS = ('self', 'near', 'rail_risk', 'eligible', 'same_parent',
                   'rail_robots', 'successor', 'predecessor', 'blocked_by',
                   'blocks', 'owner')
_RELATION_MIGRATION = (0, 1, 2, 3, 2, 2, 1, 1, 2, 2, 3)
BVNS_EDGE_DIM = 6
BVNS_ACTION_EXTRA_DIM = 32
CHILD_JOINT_FEATURE_DIM = 80

# Candidate ranking uses one small GNN; the existing allocation policies and
# their parameters remain separate and are not loaded or retrained for it.
VND_NODE_DIM = 32
VND_ACTION_DIM = 35


class SparseGATLayer(nn.Module):
    """Shared sparse attention primitive retained by the fixed constructors."""
    def __init__(self,input_dim,hidden_dim,heads=4):
        super().__init__()
        if hidden_dim%heads: raise ValueError('hidden dimension must divide heads')
        self.heads=heads;self.width=hidden_dim//heads
        self.linear=nn.Linear(input_dim,hidden_dim,bias=False)
        self.src=nn.Parameter(torch.empty(heads,self.width));self.dst=nn.Parameter(torch.empty(heads,self.width))
        self.relation=nn.Embedding(4,heads);self.bias=nn.Parameter(torch.zeros(hidden_dim));self.reset_parameters()
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear.weight);nn.init.xavier_uniform_(self.src);nn.init.xavier_uniform_(self.dst);nn.init.zeros_(self.relation.weight)
    def forward(self,x,edge_index,edge_type,*,incoming_edges=None):
        h=self.linear(x).view(x.shape[0],self.heads,self.width);source,destination=edge_index
        logits=(h[source]*self.src).sum(-1)+(h[destination]*self.dst).sum(-1)+self.relation(edge_type)
        logits=nn.functional.leaky_relu(logits,.2);out=torch.zeros_like(h)
        if incoming_edges is None:
            for node in range(x.shape[0]):
                mask=destination==node
                if bool(mask.any()):
                    alpha=torch.softmax(logits[mask],dim=0)
                    out[node]=(alpha.unsqueeze(-1)*h[source[mask]]).sum(0)
        else:
            for node,indices in enumerate(incoming_edges):
                if indices.numel():
                    alpha=torch.softmax(logits[indices],dim=0)
                    out[node]=(alpha.unsqueeze(-1)*h[source[indices]]).sum(0)
        return out.reshape(x.shape[0],-1)+self.bias


def _vnd_attention(layer, x, edge_index, edge_type, edge_features=None):
    """Vectorized form of the existing SparseGATLayer attention calculation."""
    h = layer.linear(x).view(len(x),layer.heads,layer.width)
    source,destination = edge_index
    logits = (h[source]*layer.src).sum(-1)+(h[destination]*layer.dst).sum(-1)+layer.relation(edge_type)
    if edge_features is not None:
        logits = logits+layer.edge_projection(edge_features)
    logits = torch.nn.functional.leaky_relu(logits,.2)
    index = destination[:,None].expand_as(logits)
    maxima = logits.new_full((len(x),layer.heads),-torch.inf)
    maxima.scatter_reduce_(0,index,logits,reduce='amax',include_self=True)
    weights = torch.exp(logits-maxima[destination])
    normalizer = weights.new_zeros((len(x),layer.heads))
    normalizer.index_add_(0,destination,weights)
    weights = weights/normalizer[destination].clamp_min(1.e-12)
    output = h.new_zeros(h.shape)
    output.index_add_(0,destination,weights[:,:,None]*h[source])
    return output.reshape(len(x),-1)+layer.bias


class HGAVNDCandidateGNN(nn.Module):
    """One route-state encoder and a two-output priority/log-cost action head."""
    def __init__(self, hidden_dim=32, heads=2):
        super().__init__()
        self.layer1 = SparseGATLayer(VND_NODE_DIM,hidden_dim,heads)
        self.layer2 = SparseGATLayer(hidden_dim,hidden_dim,heads)
        for layer in (self.layer1,self.layer2):
            layer.relation = nn.Embedding(6,heads)
            nn.init.zeros_(layer.relation.weight)
        self.action = nn.Sequential(nn.Linear(5*hidden_dim+VND_ACTION_DIM,64),
                                    nn.ReLU(),nn.Linear(64,2))

    def forward(self, inputs):
        h = torch.nn.functional.elu(_vnd_attention(self.layer1,inputs['nodes'],
            inputs['edges'],inputs['relations']))
        h = _vnd_attention(self.layer2,h,inputs['edges'],inputs['relations'])
        indices = inputs['indices']
        pooled = h.new_zeros((len(indices),h.shape[1]))
        pooled.index_add_(0,inputs['affected_owner'],h[inputs['affected_nodes']])
        counts = torch.bincount(inputs['affected_owner'],minlength=len(indices)).clamp_min(1)
        pooled = pooled/counts[:,None]
        return self.action(torch.cat((h[indices].reshape(len(indices),-1),pooled,inputs['features']),dim=1))


def hga_vnd_inputs(workspace, routes, directions, actions, native_cmax):
    """Inputs contain only the current state and action, never its outcome.

    Relations: self, eligibility, successor, predecessor, same parent, owner.
    Directed states, robot workloads and affected ranges are explicit. The
    accepted flag (action column 8) and all candidate labels are ignored.
    """
    import numpy as np
    from mrta_baselines.hga import _vnd_candidate_context,_oriented_route_cost
    active = [int(n) for r in routes for n in r]
    lookup = {n:i for i,n in enumerate(active)}
    offset = len(active)
    scale = max(1.,sum(workspace.processing[n] for n in active)/4)
    loads = np.array([sum(workspace.processing[n] for n in r) for r in routes])
    costs = np.array([_oriented_route_cost(r,d,workspace.travel,workspace.processing) for r,d in zip(routes,directions)])
    moves = costs-loads
    rows,edges,relations = [],[],[]
    def edge(a,b,relation):
        edges.append((a,b));relations.append(relation)
    for r,(route,bits) in enumerate(zip(routes,directions)):
        for k,(node,bit) in enumerate(zip(route,bits)):
            node,bit = int(node),int(bit)
            start,end = workspace.points[node,bit],workspace.points[node,1-bit]
            pattern = workspace.patterns[workspace.node_pattern[node]]
            row = [1.,0.,start[0]/20,start[1]/12,end[0]/20,end[1]/12,
                float(np.linalg.norm(end-start))/24,workspace.processing[node]/scale,
                *(float(x) for x in workspace.eligible[node]),
                *(float(r==s) for s in range(4)),float(bit),k/max(1,len(route)-1),
                loads[r]/scale,moves[r]/scale,max(loads)/scale,max(costs)/scale,
                float(native_cmax is not None),native_cmax/scale if native_cmax is not None else 0.,
                *(float(pattern.kind is kind) for kind in (SplitKind.WHOLE,SplitKind.Y_SPLIT,SplitKind.X_SPLIT)),
                0. if workspace.node_child[node]==0 else float(workspace.node_child[node]==1),
                1. if workspace.node_child[node]==0 else float(workspace.node_child[node]==2),
                len(route)/max(1,offset),r/3,float(r%2==0)]
            rows.append(row)
            i = lookup[node]
            for robot in range(4):
                if workspace.eligible[node,robot]:
                    edge(i,offset+robot,1);edge(offset+robot,i,1)
            edge(i,offset+r,5);edge(offset+r,i,5)
            if k:
                before = lookup[int(route[k-1])]
                edge(before,i,2);edge(i,before,3)
    for r in range(4):
        row = [0.]*VND_NODE_DIM
        row[1],row[12+r] = 1.,1.
        row[18:24] = [loads[r]/scale,moves[r]/scale,max(loads)/scale,max(costs)/scale,
            float(native_cmax is not None),native_cmax/scale if native_cmax is not None else 0.]
        row[29:32] = [len(routes[r])/max(1,offset),r/3,float(r%2==0)]
        rows.append(row)
    parents = {}
    for node in active:
        parents.setdefault(int(workspace.parent_index[node]),[]).append(lookup[node])
    for group in parents.values():
        for a in group:
            for b in group:
                if a!=b:edge(a,b,4)
    for i in range(len(rows)):edge(i,i,0)
    features,affected = _vnd_candidate_context(routes,directions,actions,workspace.travel,
        workspace.processing,workspace.eligible,workspace.parent_index,workspace.oriented_scratch)
    local = np.full(len(workspace.ids),-1,np.int64)
    local[active] = np.arange(len(active))
    affected_owner,affected_nodes = np.nonzero(affected)
    affected_nodes = local[affected_nodes]
    indices = np.column_stack((local[actions[:,1]],local[actions[:,2]],offset+actions[:,3],offset+actions[:,5]))
    return dict(nodes=torch.tensor(rows,dtype=torch.float32),edges=torch.tensor(edges,dtype=torch.long).T.contiguous(),
        relations=torch.tensor(relations,dtype=torch.long),indices=torch.tensor(indices,dtype=torch.long).reshape(-1,4),
        features=torch.tensor(features,dtype=torch.float32).reshape(-1,VND_ACTION_DIM),
        affected_nodes=torch.tensor(affected_nodes,dtype=torch.long),affected_owner=torch.tensor(affected_owner,dtype=torch.long))


def batch_hga_vnd_inputs(groups):
    result = {key:[] for key in groups[0]}
    node_offset = action_offset = 0
    for group in groups:
        for key,value in group.items():
            if key in ('edges','indices','affected_nodes'):value = value+node_offset
            elif key=='affected_owner':value = value+action_offset
            result[key].append(value)
        node_offset += len(group['nodes'])
        action_offset += len(group['features'])
    return {key:torch.cat(values,dim=1 if key=='edges' else 0) for key,values in result.items()}


@dataclass(frozen=True)
class BlockRobotGraph:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    blocks: tuple[WeldingBlock, ...]
    block_index: Mapping[str, int]
    robot_offset: int
    edge_features: torch.Tensor | None = None
    empty_speed: float = .20

    @cached_property
    def block_points(self):
        return self.node_features.new_tensor([(b.start,b.end) for b in self.blocks]).reshape(-1,2,2)

    @cached_property
    def directed_transfer_distances(self):
        return directed_transfer_distances(self,self.edge_index)

    @cached_property
    def parent_block_indices(self):
        grouped = {}
        for index, block in enumerate(self.blocks):
            grouped.setdefault(block.parent_id, []).append(index)
        return grouped

    @cached_property
    def incoming_edges(self):
        destination = self.edge_index[1]
        return tuple(torch.where(destination == node)[0] for node in range(len(self.node_features)))

    @cached_property
    def legacy_attention_edges(self):
        """Exact four-relation topology for historical checkpoints/stages."""
        pairs, types, known = [], [], set()
        for pair, relation in zip(self.edge_index.T.tolist(), self.edge_type.tolist()):
            if relation > 4:
                continue
            relation = 2 if relation == 4 else relation
            key = (*pair, relation)
            if key not in known:
                pairs.append(pair); types.append(relation); known.add(key)
        edges = torch.tensor(pairs, dtype=torch.long).T.contiguous()
        incoming = tuple(torch.where(edges[1] == node)[0] for node in range(len(self.node_features)))
        return edges, torch.tensor(types, dtype=torch.long), incoming


def directed_transfer_distances(graph, edges):
    """Four end-to-start distances: 00,01,10,11; no schedule feedback."""
    source,destination = edges
    count = len(graph.blocks)
    valid = (source<count)&(destination<count)&(source!=destination)
    points = graph.block_points
    a,b = points[source.clamp_max(count-1)],points[destination.clamp_max(count-1)]
    values = torch.stack([torch.linalg.vector_norm(a[:,1-i]-b[:,j],dim=1)
                          for i in (0,1) for j in (0,1)],dim=1)
    return values*valid[:,None]


@dataclass(frozen=True)
class ConstructionResult:
    solution: CanonicalSolution
    inference_seconds: float
    legal_action_fraction: float
    assignments: tuple[tuple[str, int], ...]


def fixed_split_patterns(
    parents: Sequence[ParentWeld], config: ScientificConfig
) -> tuple[SplitPattern, ...]:
    """Choose WHOLE whenever legal, otherwise the first catalogued mandatory Y split."""
    ordered = tuple(sorted(parents, key=lambda item: item.parent_id))
    catalog = build_legal_pattern_catalog(ordered, config, FORMAL_SCOPE_V2)
    result: list[SplitPattern] = []
    for parent in ordered:
        options = catalog[parent.parent_id]
        if whole_eligible_rails(parent.start, parent.end, config):
            result.append(next(item for item in options if item.kind is SplitKind.WHOLE))
            continue
        mandatory_y = tuple(
            item
            for item in options
            if item.kind is SplitKind.Y_SPLIT and item.mandatory
        )
        if not mandatory_y:
            raise ValueError(f"{parent.parent_id}: fixed split rule has no mandatory Y option")
        result.append(mandatory_y[0])
    return tuple(result)


def fixed_blocks(
    parents: Sequence[ParentWeld],
    patterns: Sequence[SplitPattern],
    config: ScientificConfig,
) -> tuple[WeldingBlock, ...]:
    by_parent = {parent.parent_id: parent for parent in parents}
    blocks = tuple(
        block
        for pattern in patterns
        for block in blocks_for_pattern(by_parent[pattern.parent_id], pattern, config)
    )
    return tuple(
        sorted(
            blocks,
            key=lambda block: (-config.process_time(block.length), block.block_id),
        )
    )


def _eligible_robots(block: WeldingBlock, config: ScientificConfig) -> tuple[int, ...]:
    robots = tuple(robot for robot in range(4) if robot_is_eligible(block, robot, config))
    if not robots:
        raise ValueError(f"{block.block_id}: no eligible robot")
    return robots


def build_block_robot_graph(
    blocks: Sequence[WeldingBlock],
    patterns: Sequence[SplitPattern],
    config: ScientificConfig,
    *,
    include_weld_edges: bool = True,
    include_parent_edges: bool = False,
    base_graph=None,
    state=None,
    block_nodes=None,
    feedback=None,
) -> BlockRobotGraph:
    """Separate geometric risk, route relations and actual NATIVE blocker evidence.

    A cached geometry graph can be supplied to update only the current routes
    and observed timeline context during each step of joint reconstruction.
    """
    if base_graph is not None:
        graph = base_graph
        edges = [tuple(pair) for pair in graph.edge_index.T.tolist()]
        types = graph.edge_type.tolist()
        nodes = block_nodes or {}
        evidence = feedback or {}
        rows = torch.cat((graph.node_features[:, :NODE_DIM],
                          graph.node_features.new_zeros((len(graph.node_features), CONFLICT_STATE_DIM))), 1)

        def link(a, b, relation):
            edges.append((a, b)); types.append(relation)

        if state is not None:
            robot_wait = evidence.get('robot_wait', (0.,)*4)
            completion = evidence.get('completion', (0.,)*4)
            for robot, (route, bits) in enumerate(zip(state.routes, state.directions)):
                context = [state.loads[robot]/2500., sum(state.arc_costs[robot])/2500.,
                           robot_wait[robot]/2500., completion[robot]/2500.]
                rows[graph.robot_offset+robot, NODE_DIM+robot] = 1.
                rows[graph.robot_offset+robot, NODE_DIM+4:] = rows.new_tensor((
                    len(route)/max(1, len(nodes)), 0., *context,
                    max(state.loads)/2500., (max(state.loads)-min(state.loads))/2500.))
                for position, (block, direction) in enumerate(zip(route, bits)):
                    i = nodes[block]
                    parent = graph.blocks[i].parent_id
                    rows[i, NODE_DIM+robot] = 1.
                    rows[i, NODE_DIM+4:] = rows.new_tensor((
                        position/max(1, len(route)-1), direction, *context,
                        evidence.get('parent_wait', {}).get(parent, 0.)/2500.,
                        evidence.get('parent_blocked', {}).get(parent, 0.)/2500.))
                    link(i, graph.robot_offset+robot, 10)
                    link(graph.robot_offset+robot, i, 10)
                    if position:
                        before = nodes[route[position-1]]
                        link(before, i, 6); link(i, before, 7)
        # These edges refer to the last measured NATIVE rollout, never to proximity.
        # A native child ID can recur at a different cut. Keep observed edges
        # on the exact origin-mode nodes that produced the NATIVE evidence.
        observed_nodes = {**nodes, **evidence.get('observed_nodes', {})}
        for blocked, blocker in evidence.get('blocked_pairs', ()):
            if blocked in observed_nodes and blocker in observed_nodes:
                a, b = observed_nodes[blocked], observed_nodes[blocker]
                link(a, b, 8); link(b, a, 9)
        return replace(graph, node_features=rows,
                       edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous(),
                       edge_type=torch.tensor(types, dtype=torch.long))
    ordered = tuple(blocks)
    forced = {pattern.parent_id: pattern.mandatory for pattern in patterns}
    rows: list[list[float]] = []
    midpoints: list[tuple[float, float]] = []
    eligibilities: list[tuple[int, ...]] = []
    for block in ordered:
        mx = (block.start[0] + block.end[0]) / 2.0
        my = (block.start[1] + block.end[1]) / 2.0
        dx = block.end[0] - block.start[0]
        dy = block.end[1] - block.start[1]
        length = block.length
        eligible = _eligible_robots(block, config)
        midpoints.append((mx, my))
        eligibilities.append(eligible)
        rows.append(
            [
                1.0,
                0.0,
                block.start[0] / 20.0,
                block.start[1] / 12.0,
                block.end[0] / 20.0,
                block.end[1] / 12.0,
                mx / 20.0,
                my / 12.0,
                dx / 20.0,
                dy / 12.0,
                length / 24.0,
                dx / length,
                dy / length,
                config.process_time(length) / 2500.0,
                *(float(robot in eligible) for robot in range(4)),
                float(forced[block.parent_id]),
                0.0,
            ]
        )
    for robot in range(4):
        one_hot = [float(index == robot) for index in range(4)]
        rows.append([0.0, 1.0, *([0.0] * 12), *one_hot, 0.0, robot / 3.0])

    edges: list[tuple[int, int]] = []
    edge_types: list[int] = []

    def add(source: int, destination: int, relation: int) -> None:
        edges.append((source, destination))
        edge_types.append(relation)

    node_count = len(ordered) + 4
    for node in range(node_count):
        add(node, node, 0)
    if include_weld_edges:
        for index, midpoint in enumerate(midpoints):
            nearest = sorted(
                (math.dist(midpoint, other), other_index)
                for other_index, other in enumerate(midpoints)
                if other_index != index
            )[:4]
            for _, other_index in nearest:
                add(index, other_index, 1)
        for left in range(len(ordered)):
            left_x = sorted((ordered[left].start[0], ordered[left].end[0]))
            left_rails = {0 if robot < 2 else 1 for robot in eligibilities[left]}
            related: list[tuple[float, int]] = []
            for right in range(len(ordered)):
                if left == right:
                    continue
                right_rails = {0 if robot < 2 else 1 for robot in eligibilities[right]}
                if not left_rails.intersection(right_rails):
                    continue
                right_x = sorted((ordered[right].start[0], ordered[right].end[0]))
                gap = max(0.0, max(left_x[0], right_x[0]) - min(left_x[1], right_x[1]))
                if gap <= config.interference_dx + config.numeric_epsilon:
                    related.append((math.dist(midpoints[left], midpoints[right]), right))
            for _, right in sorted(related)[:4]:
                add(left, right, 2)
    robot_offset = len(ordered)
    if include_parent_edges:
        for i, left in enumerate(ordered):
            for j, right in enumerate(ordered):
                if i != j and left.parent_id == right.parent_id:
                    add(i,j,4)
    for block_index, eligible in enumerate(eligibilities):
        for robot in eligible:
            add(block_index, robot_offset + robot, 3)
            add(robot_offset + robot, block_index, 3)
    if include_parent_edges:
        for robot in range(4):
            add(robot_offset+robot, robot_offset+(robot ^ 1), 5)
    return BlockRobotGraph(
        node_features=torch.tensor(rows, dtype=torch.float32),
        edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous(),
        edge_type=torch.tensor(edge_types, dtype=torch.long),
        blocks=ordered,
        block_index={block.block_id: index for index, block in enumerate(ordered)},
        robot_offset=robot_offset,
        empty_speed=config.empty_speed,
    )


class _BlockRobotGAT(nn.Module):
    def __init__(self, hidden_dim: int = 64, heads: int = 4) -> None:
        super().__init__()
        self.layer1 = SparseGATLayer(NODE_DIM, hidden_dim, heads)
        self.layer2 = SparseGATLayer(hidden_dim, hidden_dim, heads)
        random_state = torch.random.get_rng_state()
        for layer in (self.layer1, self.layer2):
            layer.relation = nn.Embedding(len(GRAPH_RELATIONS), heads)
            nn.init.zeros_(layer.relation.weight)
        # Expanding relation storage must not change the initialization of any
        # existing policy head or the seeded behavior of historical stages.
        torch.random.set_rng_state(random_state)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Existing Joint4 parameters are copied exactly; new relations inherit
        # the corresponding old semantic prior instead of resetting the actor.
        for name in ('layer1.relation.weight', 'layer2.relation.weight'):
            key = prefix+name
            if key in state_dict and state_dict[key].shape[0] == 4:
                state_dict[key] = state_dict[key][list(_RELATION_MIGRATION)].clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def graph_features(self, graph):
        features = graph.node_features
        width = self.layer1.linear.in_features
        return torch.nn.functional.pad(features, (0, width-features.shape[1]))

    def encode_static(self, graph: BlockRobotGraph) -> torch.Tensor:
        if getattr(self,'child_joint',False):graph=child_joint_graph(graph)
        if getattr(self, 'conflict_graph', False):
            hidden = torch.nn.functional.elu(_vnd_attention(
                self.layer1, self.graph_features(graph), graph.edge_index, graph.edge_type,getattr(graph,'edge_features',None)))
            return _vnd_attention(self.layer2, hidden, graph.edge_index, graph.edge_type,getattr(graph,'edge_features',None))
        edges, types, incoming = graph.legacy_attention_edges
        hidden = torch.nn.functional.elu(self.layer1(self.graph_features(graph), edges, types,
                                                    incoming_edges=incoming))
        return self.layer2(hidden, edges, types, incoming_edges=incoming)


class BlockAssignmentGNN(_BlockRobotGAT):
    """Two-layer, hidden-64 GAT with a lightweight dynamic assignment head."""

    def __init__(self, hidden_dim: int = 64, heads: int = 4) -> None:
        super().__init__(hidden_dim, heads)
        self.policy = nn.Sequential(
            nn.Linear(2 * hidden_dim + DYNAMIC_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def action_logits(
        self,
        graph: BlockRobotGraph,
        embeddings: torch.Tensor,
        block_id: str,
        dynamic_rows: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        block_embedding = embeddings[graph.block_index[block_id]].expand(4, -1)
        robot_embeddings = embeddings[graph.robot_offset : graph.robot_offset + 4]
        logits = self.policy(
            torch.cat((block_embedding, robot_embeddings, dynamic_rows), dim=1)
        ).squeeze(1)
        return logits.masked_fill(~legal_mask, -torch.inf)

    def action_probabilities(
        self,
        graph: BlockRobotGraph,
        embeddings: torch.Tensor,
        block_id: str,
        dynamic_rows: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return P(robot | block, partial assignment, graph) on legal actions."""
        return torch.softmax(
            self.action_logits(
                graph, embeddings, block_id, dynamic_rows, legal_mask
            ),
            dim=0,
        )


class BlockAssignmentRankingModel(nn.Module):
    """Small joint assignment/ranking model used by the initial-solution study.

    ``encoder_kind='gnn'`` retains the frozen two-layer, four-head GAT.  The MLP
    ablation consumes the identical node and dynamic features but performs no
    message passing.  Weld-edge ablation is controlled when the graph is built,
    so it is used consistently during both training and inference.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        heads: int = 4,
        *,
        encoder_kind: str = "gnn",
    ) -> None:
        super().__init__()
        if encoder_kind not in {"gnn", "mlp"}:
            raise ValueError("encoder_kind must be 'gnn' or 'mlp'")
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.encoder_kind = encoder_kind
        if encoder_kind == "gnn":
            self.layer1 = SparseGATLayer(NODE_DIM, hidden_dim, heads)
            self.layer2 = SparseGATLayer(hidden_dim, hidden_dim, heads)
        else:
            self.node_mlp = nn.Sequential(
                nn.Linear(NODE_DIM, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        fused_dim = 2 * hidden_dim + DYNAMIC_DIM
        self.assignment_head = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.ranking_head = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode_static(self, graph: BlockRobotGraph) -> torch.Tensor:
        if self.encoder_kind == "mlp":
            return self.node_mlp(graph.node_features)
        hidden = torch.nn.functional.elu(
            self.layer1(graph.node_features, graph.edge_index, graph.edge_type,
                        incoming_edges=graph.incoming_edges)
        )
        return self.layer2(hidden, graph.edge_index, graph.edge_type,incoming_edges=graph.incoming_edges)

    def _rows(
        self,
        graph: BlockRobotGraph,
        embeddings: torch.Tensor,
        block_id: str,
        dynamic_rows: torch.Tensor,
    ) -> torch.Tensor:
        block_embedding = embeddings[graph.block_index[block_id]].expand(4, -1)
        robot_embeddings = embeddings[graph.robot_offset : graph.robot_offset + 4]
        return torch.cat((block_embedding, robot_embeddings, dynamic_rows), dim=1)

    def action_logits(
        self,
        graph: BlockRobotGraph,
        embeddings: torch.Tensor,
        block_id: str,
        dynamic_rows: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.assignment_head(
            self._rows(graph, embeddings, block_id, dynamic_rows)
        ).squeeze(1)
        return logits.masked_fill(~legal_mask, -torch.inf)

    def ordering_score(
        self,
        graph: BlockRobotGraph,
        embeddings: torch.Tensor,
        block_id: str,
        robot: int,
        dynamic_rows: torch.Tensor,
    ) -> torch.Tensor:
        if robot not in range(4):
            raise ValueError("robot must be 0..3")
        return self.ranking_head(
            self._rows(graph, embeddings, block_id, dynamic_rows)[robot]
        ).squeeze(0)


JOINT_DYNAMIC_DIM = 41
JOINT_PARENT_DIM = 12


class JointInsertionGNN(BlockAssignmentGNN):
    """The existing two-layer GAT with conditional parent/insertion heads."""

    def __init__(self, hidden_dim=64, heads=4, *, normalize_inputs=False, opportunity_features=False,parent_action_features=False):
        super().__init__(hidden_dim, heads)
        self.hidden_dim, self.heads = hidden_dim, heads
        self.opportunity_features=opportunity_features
        self.joint_feature_dim=JOINT_DYNAMIC_DIM+8*int(opportunity_features)
        self.parent_feature_dim=JOINT_PARENT_DIM+8*int(opportunity_features)
        self.parent_action_features=parent_action_features
        self.policy = nn.Identity()  # Assignment-only head is not used here.
        self.parent_head = nn.Sequential(nn.Linear(hidden_dim+self.parent_feature_dim,hidden_dim),
                                         nn.ReLU(),nn.Linear(hidden_dim,1))
        self.insertion_head = nn.Sequential(nn.Linear(4*hidden_dim+self.joint_feature_dim,hidden_dim),
                                            nn.ReLU(),nn.Linear(hidden_dim,1))
        if parent_action_features:
            self.parent_action_head=nn.Sequential(nn.Linear(9*hidden_dim+self.parent_feature_dim+2*self.joint_feature_dim+17,32),
                                                  nn.ReLU(),nn.Linear(32,1))
        # Optional TRAIN-fitted scaling; the default preserves V1 checkpoints
        # and logits exactly. No new direction head or encoder is introduced.
        self.normalize_inputs = normalize_inputs
        if normalize_inputs:
            for prefix,dim in (('joint',self.joint_feature_dim),('parent',self.parent_feature_dim)):
                self.register_buffer(prefix+'_mean',torch.zeros(dim))
                self.register_buffer(prefix+'_scale',torch.ones(dim))

    def fit_input_scaling(self, steps):
        if not self.normalize_inputs:
            raise ValueError('input scaling is disabled')
        for prefix,key in (('joint','features'),('parent','parent_features')):
            rows=torch.cat([s[key] for s in steps if s[key] is not None and len(s[key])])
            if not torch.isfinite(rows).all():
                raise ValueError('nonfinite TRAIN features')
            getattr(self,prefix+'_mean').copy_(rows.mean(0))
            getattr(self,prefix+'_scale').copy_(rows.std(0,unbiased=False).clamp_min(1e-3))

    def fit_opportunity_scaling(self,steps):
        """Fit only the eight appended TRAIN features; retain legacy scalers."""
        if not self.opportunity_features or not self.normalize_inputs:
            raise ValueError('normalized opportunity inputs are required')
        for prefix,key in (('joint','features'),('parent','parent_features')):
            rows=torch.cat([s[key][:,-8:] for s in steps if s[key] is not None and len(s[key])])
            if not torch.isfinite(rows).all():raise ValueError('nonfinite TRAIN opportunities')
            getattr(self,prefix+'_mean')[-8:].copy_(rows.mean(0))
            getattr(self,prefix+'_scale')[-8:].copy_(rows.std(0,unbiased=False).clamp_min(1e-3))

    def scale_inputs(self, features, prefix):
        if self.normalize_inputs:
            return (features-getattr(self,prefix+'_mean'))/getattr(self,prefix+'_scale')
        return features

    def parent_logits(self, graph, embeddings, parent_ids, features):
        pooled = torch.stack([embeddings[graph.parent_block_indices[p]].mean(0) for p in parent_ids])
        return self.parent_head(torch.cat((pooled,self.scale_inputs(features,'parent')),dim=1)).squeeze(1)

    def joint_action_logits(self, embeddings, indices, features):
        context = embeddings[indices.clamp_min(0)] * (indices>=0).unsqueeze(-1)
        return self.insertion_head(torch.cat((context.flatten(1),self.scale_inputs(features,'joint')),dim=1)).squeeze(1)

    def parent_action_scores(self,graph,embeddings,inputs):
        """One learned scalar per WHOLE or complete split action; no log-product."""
        rows=self.parent_action_rows(graph,embeddings,inputs)
        return self.parent_action_head(rows).squeeze(1)

    def parent_action_rows(self,graph,embeddings,inputs):
        """The same complete-action inputs, cacheable when the base is frozen."""
        if not self.parent_action_features:raise ValueError('complete parent scoring head is disabled')
        pooled={p:embeddings[graph.parent_block_indices[p]].mean(0) for p in dict.fromkeys(inputs['parent_ids'])}
        parent=torch.stack([pooled[p] for p in inputs['parent_ids']])
        indices=inputs['child_indices'];mask=inputs['child_mask']
        context=embeddings[indices.clamp_min(0)]*(indices>=0).unsqueeze(-1)
        context=context*mask[:,:,None,None]
        dynamic=self.scale_inputs(inputs['child_features'],'joint')*mask[:,:,None]
        features=torch.cat((parent,self.scale_inputs(inputs['parent_features'],'parent'),context.flatten(1),
            dynamic.flatten(1),inputs['after_features'],mask),dim=1)
        return features

    def contextualize_state(self, graph, embeddings, routes, directions):
        """Legacy policies retain their original static embeddings exactly."""
        return embeddings


class CoordinationJointInsertionGNN(JointInsertionGNN):
    """Refresh route/order/direction and same-rail context at every decision.

    These edges describe the student's current partial solution only. They do
    not assert schedulability: complete candidates still need NATIVE and the
    independent certifier. The original static policy/checkpoints are intact.
    """

    def __init__(self, hidden_dim=64, heads=4, *, normalize_inputs=True, opportunity_features=False,parent_action_features=False):
        super().__init__(hidden_dim, heads, normalize_inputs=normalize_inputs,opportunity_features=opportunity_features,
                         parent_action_features=parent_action_features)
        # Keep each weld's own geometry when attention neighborhoods coincide.
        self.geometry_skip = nn.Linear(NODE_DIM, hidden_dim)
        self.route_direction = nn.Embedding(2, hidden_dim)
        self.route_messages = nn.ModuleDict({
            relation: nn.Linear(hidden_dim, hidden_dim, bias=False)
            for relation in ('successor', 'predecessor', 'owner', 'rail')
        })
        self.route_norm = nn.LayerNorm(hidden_dim)
        self.use_dynamic_context = True

    def encode_static(self, graph):
        return super().encode_static(graph) + self.geometry_skip(self.graph_features(graph))

    def contextualize_state(self, graph, embeddings, routes, directions):
        if not self.use_dynamic_context:
            return embeddings
        if len(routes) != 4 or len(directions) != 4:
            raise ValueError('dynamic context expects four directed routes')
        edges = {name: [] for name in self.route_messages}
        placed, bits = [], []
        for robot, (route, ds) in enumerate(zip(routes, directions)):
            if len(route) != len(ds) or any(d not in (0, 1) for d in ds):
                raise ValueError('dynamic context has invalid route directions')
            nodes = [graph.block_index[b] for b in route]
            placed.extend(nodes)
            bits.extend(ds)
            owner = graph.robot_offset + robot
            for node in nodes:
                edges['owner'].extend(((node, owner), (owner, node)))
            edges['successor'].extend(zip(nodes[:-1], nodes[1:]))
            edges['predecessor'].extend(zip(nodes[1:], nodes[:-1]))
        if len(set(placed)) != len(placed):
            raise ValueError('dynamic context contains duplicate blocks')
        for robot in range(4):
            edges['rail'].append((graph.robot_offset + robot,
                                  graph.robot_offset + (robot ^ 1)))
        edge_tensors = {
            name: torch.tensor(pairs, dtype=torch.long, device=embeddings.device).t()
            for name, pairs in edges.items() if pairs
        }
        h = embeddings
        if placed:
            indices = torch.tensor(placed, dtype=torch.long, device=h.device)
            orientation = torch.tensor(bits, dtype=torch.long, device=h.device)
            h = h.index_add(0, indices, self.route_direction(orientation))
        # Ordered neighbors -> route owner -> same-rail partner is three hops.
        # Reuse the same transforms at each hop; no future route is supplied.
        for _ in range(3):
            message = torch.zeros_like(h)
            degree = h.new_zeros((len(h), 1))
            for relation, (source, destination) in edge_tensors.items():
                message = message.index_add(0, destination,
                                            self.route_messages[relation](h[source]))
                degree = degree.index_add(0, destination,
                                          h.new_ones((len(destination), 1)))
            h = self.route_norm(h + nn.functional.elu(message / degree.clamp_min(1)))
        return h


class ModeJointInsertionGNN(CoordinationJointInsertionGNN):
    """Choose legal parent modes before constructing their directed routes."""

    def __init__(self, hidden_dim=64, heads=4, *, normalize_inputs=True, opportunity_features=False,parent_action_features=False):
        super().__init__(hidden_dim, heads, normalize_inputs=normalize_inputs,opportunity_features=opportunity_features,
                         parent_action_features=parent_action_features)
        self.use_dynamic_context = False
        self.mode_head = nn.Sequential(nn.Linear(hidden_dim + 12, hidden_dim),
                                       nn.ReLU(), nn.Linear(hidden_dim, 1))

    def mode_logits(self, graph, embeddings, parent_ids, features):
        pooled = {parent: embeddings[graph.parent_block_indices[parent]].mean(0)
                  for parent in dict.fromkeys(parent_ids)}
        context = torch.stack([pooled[parent] for parent in parent_ids])
        return self.mode_head(torch.cat((context, features), dim=1)).squeeze(1)


def legal_mode_inputs(parents, config):
    """Static parent geometry and each currently legal mode, in catalog order."""
    parents = tuple(sorted(parents, key=lambda parent: parent.parent_id))
    graph, _, _ = joint_graph(joint_geometry(parents, fixed_split_patterns(parents, config), config), config)
    catalog = build_legal_pattern_catalog(parents, config, FORMAL_SCOPE_V2)
    candidates, features = [], []
    for parent in parents:
        for pattern in catalog[parent.parent_id]:
            children = blocks_for_pattern(parent, pattern, config)
            lengths = [child.length for child in children]
            process = [config.process_time(length) for length in lengths]
            candidates.append(pattern)
            features.append([float(pattern.kind is SplitKind.WHOLE),
                             float(pattern.kind is SplitKind.Y_SPLIT),
                             float(pattern.kind is SplitKind.X_SPLIT), float(pattern.mandatory),
                             pattern.t if pattern.t is not None else .5,
                             float(pattern.rail is Rail.UPPER), float(pattern.rail is Rail.LOWER),
                             len(children)/2, min(lengths)/parent.length, max(lengths)/parent.length,
                             min(process)/2500, max(process)/2500])
    return graph, tuple(candidates), torch.tensor(features, dtype=torch.float32).reshape(-1, 12)


def select_gnn_patterns(parents, model, config):
    """One deterministic argmax per parent; no route or teacher is an input."""
    graph, candidates, features = legal_mode_inputs(parents, config)
    model.eval()
    with torch.inference_mode():
        embeddings = model.encode_static(graph)
        logits = model.mode_logits(graph, embeddings, tuple(p.parent_id for p in candidates), features)
        if not torch.isfinite(logits).all():
            raise ValueError('NONFINITE_MODE_LOGITS')
        best = {}
        for index, pattern in enumerate(candidates):
            previous = best.get(pattern.parent_id)
            if previous is None or logits[index] > logits[previous]:
                best[pattern.parent_id] = index
    return tuple(candidates[best[parent.parent_id]] for parent in sorted(parents,key=lambda p:p.parent_id))


@dataclass(frozen=True)
class JointCompletionResult:
    solution: CanonicalSolution | None
    directions: tuple[tuple[int, ...], ...] | None
    actions: tuple
    inference_seconds: float
    rejection_reason: str | None = None
    oriented_state: object | None = None
    # Beam decoding returns complete plans here; the caller selects with NATIVE.
    candidates: tuple[JointCompletionResult, ...] = ()


@dataclass(frozen=True)
class JointGeometry:
    """Geometry and fixed patterns only: deliberately has no ownership/routes."""
    parents: tuple[ParentWeld, ...]
    patterns: tuple[SplitPattern, ...]
    revision: int = 0


def joint_geometry(parents, patterns, config):
    parents=tuple(sorted(parents,key=lambda p:p.parent_id))
    patterns=tuple(sorted(patterns,key=lambda p:p.parent_id))
    ids=[p.parent_id for p in parents]
    if len(set(ids))!=len(ids) or len(patterns)!=len(parents) or {p.parent_id for p in patterns}!=set(ids):
        raise ValueError('one fixed pattern per distinct parent is required')
    geometry=JointGeometry(parents,patterns)
    # Existing formal pattern validation; no complete assignment is invented.
    block_map(geometry,config,scope=FORMAL_SCOPE_V2)
    return geometry


def joint_graph(reference, config):
    blocks = block_map(reference,config,scope=FORMAL_SCOPE_V2)
    graph = build_block_robot_graph(tuple(sorted(blocks.values(),key=lambda b:b.block_id)),
                                    reference.patterns,config,include_parent_edges=True)
    return graph, blocks, {p.parent_id:p for p in reference.patterns}


def joint_start_state(reference, routes, directions, pending, blocks, config):
    pending = set(pending)
    if not pending <= {p.parent_id for p in reference.parents}:
        raise ValueError('unknown pending parent')
    actual = [b for route in routes for b in route]
    expected = {b for b in blocks if blocks[b].parent_id not in pending}
    if len(actual)!=len(set(actual)) or set(actual)!=expected:
        raise ValueError('partial state must remove each pending parent completely')
    state = oriented_route_state(routes,directions,blocks,config)
    for r,route in enumerate(routes):
        if any(not robot_is_eligible(blocks[b],r,config) for b in route):
            raise ValueError('illegal retained assignment')
        patterns={p.parent_id:p for p in reference.patterns}
        for b in route:
            p=patterns[blocks[b].parent_id]
            if p.kind is SplitKind.X_SPLIT:
                required=(0 if p.rail is Rail.UPPER else 2)+int(b.endswith('::1'))
                if r!=required:
                    raise ValueError('retained X_SPLIT child has wrong robot')
    return state


def remaining_robot_work(state,blocks,patterns,config,*,insertion_limit=8,check_initial_feasibility=True):
    """Current legal insertion opportunities, not allocated load or a mask.

    Eligibility shares the exact existing reach/rail/mode/head/sibling query.
    A flexible child's processing time is counted for every eligible robot.
    Zero current options does not prune a future parent or force a fallback.
    """
    placed={b for route in state.routes for b in route}
    eligible=[0.]*4;exclusive=[0.]*4
    for child in blocks.values():
        if child.block_id in placed:continue
        robots=[r for r in range(4) if robot_is_eligible(child,r,config) and
                has_joint_block_candidate(state,child,patterns[child.parent_id],blocks,config,
                    insertion_limit=insertion_limit,check_initial_feasibility=check_initial_feasibility,robot_id=r)]
        processing=config.process_time(child.length)
        for r in robots:eligible[r]+=processing
        if len(robots)==1:exclusive[robots[0]]+=processing
    scale=max(1.,sum(config.process_time(b.length) for b in blocks.values()))
    return tuple(v/scale for v in eligible+exclusive)


def joint_opportunity_deltas(state,variants,blocks,patterns,config,*,insertion_limit=8,
                             check_initial_feasibility=True,reuse=True,normalize=True,stats=None):
    """Four action-level changes on the SAME post-action remaining block set.

    An insertion places one child. Its unplaced sibling stays in U_a and uses
    the real sibling-position restriction. These are block opportunities, not
    a claim that a selected first child guarantees completion of its parent.
    All membership queries use the existing insertion-existence function.

    Local reuse follows that function's dependencies: length, possible sibling
    neighbours, own head (including its alternate direction), and ALL other
    heads. Loads, internal non-head directions and travel do not affect it.
    reuse=False is the direct full calculation for small numerical comparisons.
    Nothing is cached across decision states or inference calls.
    """
    from mrta_reference.geometry import oriented_endpoints
    before_placed={b for route in state.routes for b in route}
    cache={};queries=hits=0
    scale=max(1.,sum(config.process_time(b.length) for b in blocks.values())) if normalize else 1.
    def context(s):
        heads=tuple((r,oriented_endpoints(blocks[route[0]],s.directions[r][0])[0])
                    for r,route in enumerate(s.routes) if route)
        siblings=[]
        for route in s.routes:
            positions={}
            for i,b in enumerate(route):positions.setdefault(blocks[b].parent_id,[]).append((i,b))
            siblings.append(positions)
        return heads,siblings
    def available(s,b,r,ctx):
        nonlocal queries,hits
        if reuse:
            heads,siblings=ctx;route=s.routes[r]
            key=(b.block_id,r,len(route),route[0] if route else None,
                 s.directions[r][0] if route else None,tuple(p for p in heads if p[0]!=r),
                 tuple(i for i,sibling in siblings[r].get(b.parent_id,()) if sibling!=b.block_id))
            if key in cache:hits+=1;return cache[key]
        value=has_joint_block_candidate(s,b,patterns[b.parent_id],blocks,config,
            insertion_limit=insertion_limit,check_initial_feasibility=check_initial_feasibility,robot_id=r)
        queries+=1
        if reuse:cache[key]=value
        return value
    before_context=context(state) if reuse else None
    rows=[]
    for after,action in variants:
        placed={b for route in after.routes for b in route}
        if action.block_id in before_placed or placed!=before_placed|{action.block_id}:
            raise ValueError('opportunity delta expects one actual child insertion')
        remaining=[b for b in blocks.values() if b.block_id not in placed]
        after_context=context(after) if reuse else None
        delta=[]
        for r in range(4):
            before=sum(config.process_time(b.length) for b in remaining if available(state,b,r,before_context))
            post=sum(config.process_time(b.length) for b in remaining if available(after,b,r,after_context))
            delta.append((post-before)/scale)
        rows.append(tuple(delta))
    if stats is not None:
        stats['queries']=stats.get('queries',0)+queries
        stats['cache_hits']=stats.get('cache_hits',0)+hits
    return tuple(rows)


def joint_parent_inputs(state, pending, blocks, patterns, config, *, insertion_limit=8,check_initial_feasibility=True,
                        include_opportunities=False,filter_legal_parents=True):
    scale = max(1.0,sum(config.process_time(b.length) for b in blocks.values()))
    travel = [sum(arcs) for arcs in state.arc_costs]
    grouped = {}
    for block in blocks.values():
        grouped.setdefault(block.parent_id, []).append(block)
    prefix = [*(v/scale for v in state.loads), *(v/scale for v in travel)]
    opportunities=remaining_robot_work(state,blocks,patterns,config,insertion_limit=insertion_limit,
        check_initial_feasibility=check_initial_feasibility) if include_opportunities else ()
    ids, features = [], []
    for p in sorted(pending):
        children = sorted(grouped[p],key=lambda b:b.block_id)
        if filter_legal_parents and not has_joint_block_candidate(state,children[0],patterns[p],blocks,config,
                                         insertion_limit=insertion_limit,
                                         check_initial_feasibility=check_initial_feasibility):
            continue
        legal = [r for r in range(4) if robot_is_eligible(children[0],r,config)]
        if patterns[p].kind is SplitKind.X_SPLIT:
            legal = [0 if patterns[p].rail is Rail.UPPER else 2]
        ids.append(p)
        features.append([*prefix,
                         sum(config.process_time(b.length) for b in children)/scale,
                         min(state.loads[r]+travel[r] for r in legal)/scale,
                         len(pending)/max(1,len(patterns)),len(children)/2,*opportunities])
    return tuple(ids),torch.tensor(features,dtype=torch.float32).reshape(-1,JOINT_PARENT_DIM+8*int(include_opportunities))


def joint_candidate_inputs(graph, state, variants, blocks, config, *, include_opportunities=False,patterns=None,
                           insertion_limit=8,check_initial_feasibility=True):
    """Only geometry, the current prefix and executable local next states."""
    from mrta_reference.geometry import oriented_endpoints
    scale = max(1.0,sum(config.process_time(b.length) for b in blocks.values()))
    n = max(1,len(blocks))
    old_travel = [sum(arcs) for arcs in state.arc_costs]
    prefix = [*(v/scale for v in state.loads), *(v/scale for v in old_travel)]
    opportunities=remaining_robot_work(state,blocks,patterns,config,insertion_limit=insertion_limit,
        check_initial_feasibility=check_initial_feasibility) if include_opportunities else ()
    route_lengths = [len(route)/n for route in state.routes]
    # A position's eight direction variants share identical route geometry.
    # These local caches retain the original sums and min/max operations.
    bounds = {}
    arc_sums = {id(arcs): value for arcs, value in zip(state.arc_costs, old_travel)}
    endpoints = {}
    def oriented(block_id, direction):
        key = (block_id, direction)
        if key not in endpoints:
            endpoints[key] = oriented_endpoints(blocks[block_id], direction)
        return endpoints[key]
    def route_bounds(route):
        if route not in bounds:
            bounds[route] = (max(max(blocks[b].start[0],blocks[b].end[0]) for b in route),
                             min(min(blocks[b].start[0],blocks[b].end[0]) for b in route))
        return bounds[route]
    def arc_sum(arcs):
        key = id(arcs)
        if key not in arc_sums:
            arc_sums[key] = sum(arcs)
        return arc_sums[key]
    def overlap(s,r):
        left,right = (r//2*2,r//2*2+1)
        if not s.routes[left] or not s.routes[right]:
            return 0.0
        left_end = route_bounds(s.routes[left])[0]
        right_start = route_bounds(s.routes[right])[1]
        return max(0.0,left_end+config.interference_dx-right_start)/20
    def first_x(s,r):
        return (oriented(s.routes[r][0],s.directions[r][0])[0][0]/20
                if s.routes[r] else 0.0)
    old_overlap = [overlap(state,r) for r in range(4)]
    old_first_x = [first_x(state,r) for r in range(4)]
    indices, features = [], []
    for after,action in variants:
        r,k = action.robot,action.position
        route = state.routes[r]
        pre = route[k-1] if k else None
        post = route[k] if k<len(route) else None
        indices.append([graph.block_index[action.block_id],graph.robot_offset+r,
                        graph.block_index[pre] if pre else -1,graph.block_index[post] if post else -1])
        start,end = oriented(action.block_id,action.direction)
        pre_old = state.directions[r][k-1] if pre else 0
        post_old = state.directions[r][k] if post else 0
        pre_new = after.directions[r][k-1] if pre else 0
        post_new = after.directions[r][k+1] if post else 0
        incoming = (math.dist(oriented(pre,pre_new)[1],start)/config.empty_speed if pre else 0)
        outgoing = (math.dist(end,oriented(post,post_new)[0])/config.empty_speed if post else 0)
        old_arc = (math.dist(oriented(pre,pre_old)[1],oriented(post,post_old)[0])/config.empty_speed if pre and post else 0)
        estimated = [p+arc_sum(arcs) for p,arcs in zip(after.loads,after.arc_costs)]
        features.append([*prefix,
                         *(v/scale for v in estimated),*route_lengths,
                         k/max(1,len(route)),float(pre is not None),float(post is not None),float(action.direction),
                         pre_old,pre_new,post_old,post_new,len(action.neighbour_changes)/2,
                         incoming/scale,outgoing/scale,old_arc/scale,(after.travel-state.travel)/scale,
                         old_overlap[r],overlap(after,r),float(r%2==0),
                         start[0]/20,start[1]/12,end[0]/20,end[1]/12,
                         old_first_x[r],first_x(after,r),old_first_x[r^1],max(estimated)/scale,sum(estimated)/scale,*opportunities])
    return torch.tensor(indices,dtype=torch.long).reshape(-1,4),torch.tensor(features,dtype=torch.float32).reshape(-1,JOINT_DYNAMIC_DIM+8*int(include_opportunities))


def prepare_joint_teacher_steps(reference, routes, directions, pending, actions, config, *, insertion_limit=8,include_opportunities=False):
    """Validate every teacher label against the inference action set; never skip."""
    graph,blocks,patterns = joint_graph(reference,config)
    state = joint_start_state(reference,routes,directions,pending,blocks,config)
    pending = set(pending)
    steps = []
    cursor = 0
    while pending:
        if cursor>=len(actions):
            raise ValueError('teacher trajectory ended before complete parent coverage')
        raw = actions[cursor]
        parent = blocks[raw['block_id']].parent_id
        ids,parent_features = joint_parent_inputs(state,pending,blocks,patterns,config,insertion_limit=insertion_limit,
                                                  include_opportunities=include_opportunities)
        if parent not in ids:
            raise ValueError(f'teacher parent absent from legal candidates: {parent}')
        children = sorted((b for b in blocks.values() if b.parent_id==parent),key=lambda b:b.block_id)
        for child_index,child in enumerate(children):
            if cursor>=len(actions) or actions[cursor]['block_id']!=child.block_id:
                raise ValueError('teacher must place both children atomically in block order')
            raw = actions[cursor]
            action = OrientedInsertionAction(raw['block_id'],raw['robot'],raw['position'],raw['direction'],
                                              tuple(tuple(c) for c in raw['neighbour_changes']))
            variants = joint_block_candidates(state,child,patterns[parent],blocks,config,insertion_limit=insertion_limit)
            matches = [i for i,(_,a) in enumerate(variants) if joint_action_key(a)==joint_action_key(action)]
            if len(matches)!=1:
                raise ValueError(f'teacher action missing/ambiguous: {joint_action_key(action)}; candidates={len(variants)}')
            indices,features = joint_candidate_inputs(graph,state,variants,blocks,config,
                include_opportunities=include_opportunities,patterns=patterns,insertion_limit=insertion_limit)
            steps.append(dict(parent_ids=ids if child_index==0 else (),parent_features=parent_features if child_index==0 else None,
                              parent_target=ids.index(parent) if child_index==0 else None,
                              indices=indices,features=features,target=matches[0],
                              candidate_actions=tuple(a for _,a in variants),
                              state_routes=state.routes,state_directions=state.directions,
                              pending_parent_ids=tuple(sorted(pending)),teacher_action_key=joint_action_key(action)))
            state = variants[matches[0]][0]
            cursor += 1
        pending.remove(parent)
    if cursor!=len(actions):
        raise ValueError('teacher trajectory contains extra actions')
    return graph,steps,state


class _JointActionUnavailable(ValueError):
    """An ordinary policy dead end, distinct from corrupt inputs/numerics."""




def mrv_parent(state, parent_ids, blocks, patterns, config, *, insertion_limit=8):
    """Cheap robot/position count product, then LPT and stable parent ID.

    parent_ids is the same feasible-first-child pool used by the learned head.
    Counts use current route lengths for every child, without enumerating joint
    combinations or changing any direction/start/sibling candidate pruning.
    """
    def priority(parent):
        children=sorted((b for b in blocks.values() if b.parent_id==parent),key=lambda b:b.block_id)
        choices=1
        for child in children:
            robots=[r for r in range(4) if robot_is_eligible(child,r,config)]
            if patterns[parent].kind is SplitKind.X_SPLIT:
                robots=[(0 if patterns[parent].rail is Rail.UPPER else 2)+int(child.block_id.endswith('::1'))]
            choices*=sum(len(bounded_insertion_positions(len(state.routes[r]),insertion_limit)) for r in robots)
        return choices,-sum(config.process_time(b.length) for b in children),parent
    return min(parent_ids,key=priority)


def rule_action_costs(variants,preferred_owners):
    """The existing soft ownership and unrounded P+MOVE ordering."""
    costs=[]
    for after,action in variants:
        completion=tuple(p+sum(arcs) for p,arcs in zip(after.loads,after.arc_costs))
        costs.append((int(action.robot!=preferred_owners[action.block_id]),max(completion),sum(completion)))
    return costs


def rule_guided_action_logits(logits, variants, preferred_owners):
    """Parameter-free rank fusion over the unchanged legal insertion pool.

    A rule owner is only a preference. Every supplied action receives a score;
    rank fusion neither removes actions nor fixes a robot or direction. The
    existing greedy/sample decoder operates on the resulting negative ranks.
    """
    values=logits.detach().cpu().tolist()
    costs=rule_action_costs(variants,preferred_owners)
    neural_order=sorted(range(len(values)),key=lambda i:(-values[i],i))
    rule_order=sorted(range(len(values)),key=lambda i:(costs[i],i))
    neural_rank={i:r for r,i in enumerate(neural_order)}
    rule_rank={i:r for r,i in enumerate(rule_order)}
    fused_order=sorted(range(len(values)),key=lambda i:(neural_rank[i]+rule_rank[i],costs[i],-values[i],i))
    fused_rank={i:r for r,i in enumerate(fused_order)}
    return logits.new_tensor([-fused_rank[i] for i in range(len(values))])


def rule_anchored_action_logits(logits,variants,preferred_owners):
    """Freeze the rule cost ordering; let the GNN distinguish equal-cost actions.

    This is a frozen-policy diagnostic, not a learned Cmax residual estimator.
    All actions retain finite ranks and remain available to sampling. Costs use
    the same unrounded values as rank fusion; no tolerance or weight is added.
    """
    costs=rule_action_costs(variants,preferred_owners)
    values=logits.detach().cpu().tolist()
    order=sorted(range(len(values)),key=lambda i:(costs[i],-values[i],i))
    ranks={i:r for r,i in enumerate(order)}
    return logits.new_tensor([-ranks[i] for i in range(len(values))])


def diverse_parent_indices(state,parent_ids,parent_logits,blocks,patterns,config,*,parent_limit=4,insertion_limit=8,
                           check_initial_feasibility=True):
    """Keep learned top-K and at most two legal qualification/load representatives."""
    order=sorted(range(len(parent_ids)),key=lambda i:(-float(parent_logits[i]),i))
    chosen=order[:parent_limit];available=order[parent_limit:]
    information={}
    for i in order:
        children=sorted((b for b in blocks.values() if b.parent_id==parent_ids[i]),key=lambda b:b.block_id)
        robots=tuple(r for r in range(4) if has_joint_block_candidate(state,children[0],patterns[parent_ids[i]],blocks,config,
            insertion_limit=insertion_limit,robot_id=r,check_initial_feasibility=check_initial_feasibility))
        information[i]=(robots,sum(config.process_time(b.length) for b in children))
    if available and len(chosen)<8:
        scarce=max(available,key=lambda i:(information[i][1]/max(1,len(information[i][0])),information[i][1],
            -len(information[i][0]),float(parent_logits[i]),-i))
        chosen.append(scarce);available.remove(scarce)
    if available and len(chosen)<8:
        profiles={information[i][0] for i in chosen}
        low_load=max(available,key=lambda i:(information[i][0] not in profiles,
            max(state.loads)-min(state.loads[r] for r in information[i][0]),information[i][1],float(parent_logits[i]),-i))
        chosen.append(low_load)
    return tuple(chosen)


def diverse_child_indices(variants,logits,*,limit=2):
    """Keep neural best, then a different robot/load or insertion structure."""
    order=sorted(range(len(variants)),key=lambda i:(-float(logits[i]),i))
    if not order:return ()
    chosen=[order[0]]
    if limit==1:return tuple(chosen)
    first=variants[chosen[0]][1]
    other=[i for i in order[1:] if variants[i][1].robot!=first.robot]
    if other:chosen.append(min(other,key=lambda i:(max(variants[i][0].loads),-float(logits[i]),i)))
    else:
        other=[i for i in order[1:] if variants[i][1].position!=first.position]
        if other:chosen.append(other[0])
        elif len(order)>1:chosen.append(order[1])
    return tuple(chosen)


def parent_action_inputs(graph,state,plans,blocks,config):
    """Existing child features plus exact final partial loads/travel/head geometry."""
    from mrta_reference.geometry import oriented_endpoints
    n=len(plans);dim=plans[0]['child_features'].shape[1]
    indices=torch.full((n,2,4),-1,dtype=torch.long);features=torch.zeros(n,2,dim);mask=torch.zeros(n,2)
    scale=max(1.,sum(config.process_time(b.length) for b in blocks.values()));after_rows=[]
    for i,plan in enumerate(plans):
        count=len(plan['actions']);indices[i,:count]=plan['child_indices'];features[i,:count]=plan['child_features'];mask[i,:count]=1.
        after=plan['state'];moves=[sum(a) for a in after.arc_costs];pm=[p+m for p,m in zip(after.loads,moves)]
        overlaps=[];gaps=[]
        for left,right in ((0,1),(2,3)):
            if not after.routes[left] or not after.routes[right]:overlaps.append(0.);gaps.append(0.);continue
            upper=max(max(blocks[b].start[0],blocks[b].end[0]) for b in after.routes[left])
            lower=min(min(blocks[b].start[0],blocks[b].end[0]) for b in after.routes[right])
            overlaps.append(max(0.,upper+config.interference_dx-lower)/20.)
            starts=[oriented_endpoints(blocks[after.routes[r][0]],after.directions[r][0])[0][0] for r in (left,right)]
            gaps.append((starts[1]-starts[0])/20.)
        after_rows.append([*(p/scale for p in after.loads),*(m/scale for m in moves),max(after.loads)/scale,
                           max(pm)/scale,sum(moves)/scale,*overlaps,*gaps])
    return dict(parent_ids=tuple(p['parent_id'] for p in plans),parent_features=torch.stack([p['parent_features'] for p in plans]),
        child_indices=indices,child_features=features,child_mask=mask,after_features=torch.tensor(after_rows,dtype=torch.float32))


def joint_parent_action_candidates(graph,state,parent_ids,parent_logits,embeddings,model,blocks,patterns,config,
                                   *,parent_limit=4,child_limit=2,insertion_limit=8,current_embeddings=None,
                                   check_initial_feasibility=True,prefer_legal_start_recovery=True,timing=None,
                                   diverse=False,retain_inputs=False,parent_features=None):
    """Bounded complete parent actions scored by the existing conditional heads.

    Every softmax uses its full legal pool, before either top-k truncation.
    Branches retain immutable insertion states; only complete parents return.
    At most two children from the existing catalog, two branches per child.
    """
    if not 1<=parent_limit<=8 or not 1<=child_limit<=2:
        raise ValueError('parent_limit must be 1..8 and child_limit must be 1..2')
    if not torch.isfinite(parent_logits).all():raise ValueError('NONFINITE_PARENT_LOGITS')
    parent_logp=torch.log_softmax(parent_logits,dim=0)
    ranking=sorted(range(len(parent_ids)),key=lambda i:(-float(parent_logits[i]),i))
    order=(diverse_parent_indices(state,parent_ids,parent_logits,blocks,patterns,config,
        parent_limit=parent_limit,insertion_limit=insertion_limit,check_initial_feasibility=
        check_initial_feasibility(state) if callable(check_initial_feasibility) else check_initial_feasibility)
        if diverse else ranking[:parent_limit])
    if retain_inputs and parent_features is None:
        ids,values=joint_parent_inputs(state,parent_ids,blocks,patterns,config,insertion_limit=insertion_limit,
            include_opportunities=getattr(model,'opportunity_features',False))
        parent_features=torch.stack([values[ids.index(p)] for p in parent_ids])
    plans=[]
    def check(s):
        return check_initial_feasibility(s) if callable(check_initial_feasibility) else check_initial_feasibility
    for index in order:
        rank=ranking.index(index)+1
        parent=parent_ids[index]
        children=sorted((b for b in blocks.values() if b.parent_id==parent),key=lambda b:b.block_id)
        if len(children) not in (1,2):raise ValueError('existing parent catalog must contain one or two children')
        branches=[(state,(),float(parent_logp[index]),(),(),(),())]
        for child_index,child in enumerate(children):
            following=[]
            for partial,actions,score,logs,sizes,ranks,inputs in branches:
                tick=time.perf_counter() if timing is not None else 0.
                variants=joint_block_candidates(partial,child,patterns[parent],blocks,config,
                    insertion_limit=insertion_limit,check_initial_feasibility=check(partial),
                    prefer_legal_start_recovery=prefer_legal_start_recovery)
                if timing is not None:
                    timing['candidate_generation_s']=timing.get('candidate_generation_s',0.)+time.perf_counter()-tick
                    timing['insertion_candidates']=timing.get('insertion_candidates',0)+len(variants)
                if not variants:continue
                tick=time.perf_counter() if timing is not None else 0.
                indices,features=joint_candidate_inputs(graph,partial,variants,blocks,config,
                    include_opportunities=getattr(model,'opportunity_features',False),patterns=patterns,
                    insertion_limit=insertion_limit,check_initial_feasibility=check(partial))
                if timing is not None:
                    timing['feature_s']=timing.get('feature_s',0.)+time.perf_counter()-tick
                tick=time.perf_counter() if timing is not None else 0.
                context=(current_embeddings if child_index==0 and current_embeddings is not None else
                         model.contextualize_state(graph,embeddings,partial.routes,partial.directions))
                logits=model.joint_action_logits(context,indices,features)
                if timing is not None:
                    timing['network_s']=timing.get('network_s',0.)+time.perf_counter()-tick
                if not torch.isfinite(logits).all():raise ValueError('NONFINITE_INSERTION_LOGITS')
                logp=torch.log_softmax(logits,dim=0)
                selected=(diverse_child_indices(variants,logits,limit=child_limit) if diverse else
                          sorted(range(len(variants)),key=lambda i:(-float(logits[i]),i))[:child_limit])
                for child_rank,i in enumerate(selected,1):
                    after,action=variants[i];value=float(logp[i])
                    retained=inputs+((indices[i].clone(),features[i].clone()),) if retain_inputs else ()
                    following.append((after,actions+(action,),score+value,logs+(value,),sizes+(len(variants),),ranks+(child_rank,),retained))
            branches=following
        for after,actions,score,logs,sizes,ranks,inputs in branches:
            plan=dict(parent_id=parent,parent_rank=rank,state=after,actions=actions,score=score,
                parent_log_probability=float(parent_logp[index]),child_log_probabilities=logs,
                child_pool_sizes=sizes,child_ranks=ranks)
            if retain_inputs:plan.update(parent_features=parent_features[index].clone(),
                child_indices=torch.stack([x[0] for x in inputs]),child_features=torch.stack([x[1] for x in inputs]))
            plans.append(plan)
    return tuple(plans)


def _decode_joint(reference, routes, directions, pending_parent_ids, model, config,
                  *, insertion_limit, choose,allow_partial_start_conflicts=False,prefer_legal_start_recovery=True,
                  parent_selection_mode='learned',action_selection_mode='gnn',action_observer=None,
                  forced_action=None,parent_observer=None,joint_greedy=False,parent_joint=False,
                  parent_candidate_limit=4,parent_action_observer=None,parent_cmax=False,diverse_candidates=False):
    """Shared state transitions and action space for inference and training."""
    from .direction import _initial_error
    from mrta_reference.geometry import oriented_endpoints
    if parent_selection_mode not in ('learned','mrv'):
        raise ValueError('parent_selection_mode must be learned or mrv')
    if action_selection_mode not in ('gnn','gnn_rank','rule_guided','rule','rule_anchored'):
        raise ValueError('unknown action_selection_mode')
    started = time.perf_counter()
    actions = []
    try:
        graph,blocks,patterns = joint_graph(reference,config)
        preferred_owners=dict(rule_assignment(graph.blocks,config)) if action_selection_mode in ('rule','rule_guided','rule_anchored') else None
        state = joint_start_state(reference,routes,directions,pending_parent_ids,blocks,config)
        pending = set(pending_parent_ids)
        embeddings = model.encode_static(graph)
        opportunities=getattr(model,'opportunity_features',False)
        def valid_start(s):
            points={r:oriented_endpoints(blocks[route[0]],s.directions[r][0])[0]
                    for r,route in enumerate(s.routes) if route}
            return _initial_error(points,config) is None
        def check_start(s):
            # A destroyed state's exposed heads are not its final deployment.
            # Once a legal partial start is restored, retain the original prune.
            return not allow_partial_start_conflicts or valid_start(s)
        while pending:
            if parent_observer is not None:parent_observer(state,tuple(sorted(pending)),tuple(actions))
            ids,features = joint_parent_inputs(state,pending,blocks,patterns,config,insertion_limit=insertion_limit,
                                               check_initial_feasibility=check_start(state),include_opportunities=opportunities)
            if not ids:
                raise _JointActionUnavailable('NO_LEGAL_PARENT_ACTION')
            forcing=forced_action is not None
            joint_first=None
            if forcing:
                parent=blocks[forced_action.block_id].parent_id
                if parent not in ids:raise ValueError('forced parent is not a current legal action')
                current_embeddings=model.contextualize_state(graph,embeddings,state.routes,state.directions)
            elif parent_selection_mode=='learned':
                current_embeddings = model.contextualize_state(graph,embeddings,state.routes,state.directions)
                parent_logits = model.parent_logits(graph,current_embeddings,ids,features)
                if not torch.isfinite(parent_logits).all():
                    raise ValueError('NONFINITE_PARENT_LOGITS')
                if parent_joint:
                    plans=joint_parent_action_candidates(graph,state,ids,parent_logits,embeddings,model,blocks,patterns,config,
                        parent_limit=parent_candidate_limit,child_limit=2,insertion_limit=insertion_limit,
                        current_embeddings=current_embeddings,check_initial_feasibility=check_start,
                        prefer_legal_start_recovery=prefer_legal_start_recovery,diverse=diverse_candidates,
                        retain_inputs=parent_cmax,parent_features=features)
                    if not plans:raise _JointActionUnavailable('NO_LEGAL_PARENT_COMPLETION')
                    if parent_cmax:
                        inputs=parent_action_inputs(graph,state,plans,blocks,config)
                        scores=model.parent_action_scores(graph,current_embeddings,inputs)
                        if not torch.isfinite(scores).all():raise ValueError('NONFINITE_PARENT_ACTION_SCORES')
                        best=plans[choose(scores,'parent_action')]
                    else:best=max(plans,key=lambda p:p['score'])
                    if parent_action_observer is not None:
                        parent_action_observer(state,plans,best)
                    # One commit after both children have been evaluated. A
                    # failed speculative branch never appends a real action.
                    state=best['state'];actions.extend(best['actions'])
                    pending.remove(best['parent_id'])
                    continue
                elif joint_greedy:
                    # Normalize over ALL currently legal parents. Each of the
                    # two examined parents retains its own full conditional
                    # insertion pool, including neighbour direction changes.
                    parent_logp=torch.log_softmax(parent_logits,dim=0)
                    order=sorted(range(len(ids)),key=lambda i:(-float(parent_logits[i]),i))[:2]
                    best_score=None
                    for index in order:
                        candidate_parent=ids[index]
                        child=min((b for b in blocks.values() if b.parent_id==candidate_parent),key=lambda b:b.block_id)
                        variants=joint_block_candidates(state,child,patterns[candidate_parent],blocks,config,
                            insertion_limit=insertion_limit,check_initial_feasibility=check_start(state),
                            prefer_legal_start_recovery=prefer_legal_start_recovery)
                        if not variants:continue
                        indices,dynamic=joint_candidate_inputs(graph,state,variants,blocks,config,
                            include_opportunities=opportunities,patterns=patterns,insertion_limit=insertion_limit,
                            check_initial_feasibility=check_start(state))
                        logits=model.joint_action_logits(current_embeddings,indices,dynamic)
                        if not torch.isfinite(logits).all():raise ValueError('NONFINITE_INSERTION_LOGITS')
                        conditional=torch.log_softmax(logits,dim=0)
                        selected=int(torch.argmax(conditional))
                        score=float(parent_logp[index]+conditional[selected])
                        if best_score is None or score>best_score:
                            best_score=score
                            joint_first=(candidate_parent,variants,logits,selected)
                    if joint_first is None:raise _JointActionUnavailable('NO_LEGAL_CHILD_INSERTION')
                    parent=joint_first[0]
                else:
                    parent = ids[choose(parent_logits,'parent')]
            else:
                parent = mrv_parent(state,ids,blocks,patterns,config,insertion_limit=insertion_limit)
            children = sorted((b for b in blocks.values() if b.parent_id==parent),key=lambda b:b.block_id)
            for child_index,child in enumerate(children):
                if child_index==0 and joint_first is not None:
                    _,variants,logits,selected=joint_first
                    if action_observer is not None:
                        action_observer(graph,state,variants,logits,selected,preferred_owners)
                    state,action=variants[selected]
                    actions.append(action)
                    continue
                variants = joint_block_candidates(state,child,patterns[parent],blocks,config,insertion_limit=insertion_limit,
                                                   check_initial_feasibility=check_start(state),
                                                   prefer_legal_start_recovery=prefer_legal_start_recovery)
                if not variants:
                    raise _JointActionUnavailable('NO_LEGAL_CHILD_INSERTION')
                indices,dynamic = joint_candidate_inputs(graph,state,variants,blocks,config,
                    include_opportunities=opportunities,patterns=patterns,insertion_limit=insertion_limit,
                    check_initial_feasibility=check_start(state))
                # The parent decision and its first child see the identical
                # state. Reuse only without gradients; training keeps its
                # original independent autograd accumulation paths.
                if child_index or parent_selection_mode!='learned' or torch.is_grad_enabled():
                    current_embeddings = model.contextualize_state(graph,embeddings,state.routes,state.directions)
                logits = model.joint_action_logits(current_embeddings,indices,dynamic)
                if not torch.isfinite(logits).all():
                    raise ValueError('NONFINITE_INSERTION_LOGITS')
                raw_logits=logits
                if action_selection_mode=='gnn_rank':
                    values=logits.detach().cpu().tolist()
                    order=sorted(range(len(variants)),key=lambda i:(-values[i],i))
                    ranks={i:r for r,i in enumerate(order)}
                    logits=logits.new_tensor([-ranks[i] for i in range(len(variants))])
                elif action_selection_mode=='rule':
                    costs=rule_action_costs(variants,preferred_owners)
                    order=sorted(range(len(variants)),key=lambda i:(costs[i],i))
                    ranks={i:r for r,i in enumerate(order)}
                    logits=logits.new_tensor([-ranks[i] for i in range(len(variants))])
                elif action_selection_mode=='rule_anchored':
                    logits=rule_anchored_action_logits(logits,variants,preferred_owners)
                elif preferred_owners is not None:
                    logits=rule_guided_action_logits(logits,variants,preferred_owners)
                if forcing and child_index==0:
                    matching=[i for i,(_,a) in enumerate(variants) if joint_action_key(a)==joint_action_key(forced_action)]
                    if len(matching)!=1:raise ValueError('forced first-child action is not in the unchanged legal pool')
                    selected=matching[0]
                    forced_action=None
                else:selected=choose(logits,'insertion')
                if action_observer is not None:
                    action_observer(graph,state,variants,raw_logits,selected,preferred_owners)
                state,action = variants[selected]
                actions.append(action)
            pending.remove(parent)
        if allow_partial_start_conflicts and not valid_start(state):
            raise _JointActionUnavailable('UNRESOLVED_PARTIAL_START_CONFLICT')
        solution = canonicalize(reference.parents,reference.patterns,
                                tuple(Route(r,state.routes[r]) for r in range(4)),config,scope=FORMAL_SCOPE_V2,
                                revision=reference.revision+1)
        if solution.patterns!=reference.patterns or tuple(r.block_ids for r in solution.routes)!=state.routes:
            # A completed policy path can make retained optional siblings
            # adjacent. Canonicalization then merges them into WHOLE, for which
            # the old child directions are no longer a valid explicit vector.
            # Reject this ordinary action-path dead end, as the rule repairer
            # does; do not abort the entire solver or silently reuse directions.
            raise _JointActionUnavailable('FIXED_PATTERN_CHANGED')
        return JointCompletionResult(solution,state.directions,tuple(actions),time.perf_counter()-started,
                                     oriented_state=state)
    except _JointActionUnavailable as error:
        return JointCompletionResult(None,None,tuple(actions),time.perf_counter()-started,str(error))


def construct_or_repair_with_gnn(reference, routes, directions, pending_parent_ids,
                                 model: JointInsertionGNN, config, *, insertion_limit=8,
                                 decode_mode='greedy', seed=0,allow_partial_start_conflicts=False,prefer_legal_start_recovery=True,
                                 parent_selection_mode='learned',action_selection_mode='gnn',action_observer=None,
                                 forced_action=None,parent_observer=None,parent_candidate_limit=4,parent_action_observer=None,
                                 diverse_candidates=False):
    """No-gradient decoding; complete results are scheduled outside.

    The opt-in partial-start repair can restore heads exposed by destruction.
    It retains the normal prune as soon as the partial start is legal and never
    returns an unresolved conflicting full start. Default decoding and training
    retain their original action space. When restoration is available, prefer
    it to staying in conflict; the preference can be disabled for ablation.
    parent_selection_mode changes only parent ordering: learned head or cheap
    deterministic MRV-LPT. Both retain the same insertion head and action pool.
    action_selection_mode='rule_guided' fuses neural/rule ranks at inference;
    the default gnn path remain unchanged.
    'rule' and 'gnn_rank' are controlled ranking ablations using the same
    negative ordinal sampling scale and the complete original candidate pool.
    'rule_anchored' tests neural tie-breaking within the original rule costs.
    action_observer reads a pool before transition; it does not choose actions.
    'joint_greedy' adds finite lookahead over the top two learned parents and
    maximizes log P(parent) + log P(first-child insertion). It changes the
    search strategy; subsequent split children still use legal greedy insertion.
    'parent_joint' evaluates complete parents within top-K (K<=8), with top-two
    child branches and the conditional probability of every split child.
    'parent_cmax' uses the learned complete-action scalar and bounded diverse
    proposals. 'parent_cmax_sample' samples these same scores at temperature 1.
    """
    if decode_mode not in ('greedy','sample','joint_greedy','parent_joint','parent_cmax','parent_cmax_sample'):
        raise ValueError('unknown GNN decode_mode')
    if decode_mode in ('joint_greedy','parent_joint','parent_cmax','parent_cmax_sample') and (parent_selection_mode!='learned' or action_selection_mode!='gnn'):
        raise ValueError('joint decoding requires the learned parent and GNN insertion heads')
    if decode_mode.startswith('parent_cmax') and not getattr(model,'parent_action_features',False):
        raise ValueError('parent_cmax requires the complete action scoring head')
    generator=None
    if decode_mode in ('sample','parent_cmax_sample'):
        generator=torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
    def choose(logits,kind):
        if decode_mode in ('greedy','joint_greedy','parent_joint','parent_cmax'):
            return int(torch.argmax(logits))
        return int(torch.multinomial(torch.softmax(logits,dim=0),1,generator=generator).item())
    model.eval()
    with torch.inference_mode():
        return _decode_joint(reference,routes,directions,pending_parent_ids,model,config,
                             insertion_limit=insertion_limit,choose=choose,
                             allow_partial_start_conflicts=allow_partial_start_conflicts,
                             prefer_legal_start_recovery=prefer_legal_start_recovery,
                             parent_selection_mode=parent_selection_mode,action_selection_mode=action_selection_mode,
                             action_observer=action_observer,forced_action=forced_action,parent_observer=parent_observer,
                             joint_greedy=decode_mode=='joint_greedy',parent_joint=decode_mode in ('parent_joint','parent_cmax','parent_cmax_sample'),
                             parent_candidate_limit=parent_candidate_limit,parent_action_observer=parent_action_observer,
                             parent_cmax=decode_mode.startswith('parent_cmax'),
                             diverse_candidates=diverse_candidates or decode_mode.startswith('parent_cmax'))


class CompleteParentGNN(ModeJointInsertionGNN):
    """Two existing GAT layers and one joint mode/assignment/insertion scorer."""

    def __init__(self, hidden_dim=64, heads=4, *, normalize_inputs=True,
                 opportunity_features=True, parent_action_features=True, remaining_workload_features=False):
        super().__init__(hidden_dim, heads, normalize_inputs=normalize_inputs,
                         opportunity_features=opportunity_features, parent_action_features=True)
        width=self.parent_action_head[0].in_features
        self.remaining_workload_features=remaining_workload_features
        self.compact_parent_limit=6 if remaining_workload_features else None
        self.parent_action_head=nn.Sequential(nn.Linear(width+12+4*int(remaining_workload_features),32),nn.ReLU(),nn.Linear(32,1))

    def parent_action_rows(self,graph,embeddings,inputs):
        rows=torch.cat((super().parent_action_rows(graph,embeddings,inputs),inputs['mode_features']),1)
        if self.remaining_workload_features:
            rows=torch.cat((rows,inputs['remaining_eligible_workload']),1)
        return rows


def complete_parent_space(parents, config, *, compact=False):
    """Encode every legal pattern once; aliases distinguish alternative geometries.

    Routes/actions retain native block IDs. Only GAT node IDs are namespaced,
    so mutually exclusive modes never overwrite one another's geometry.
    """
    parents=tuple(sorted(parents,key=lambda p:p.parent_id))
    catalog=build_legal_pattern_catalog(parents,config,FORMAL_SCOPE_V2)
    nodes=[];indices={};options={}
    for parent in parents:
        for k,pattern in enumerate(catalog[parent.parent_id]):
            children=blocks_for_pattern(parent,pattern,config)
            options[pattern]=children
            for child in children:
                alias=f'{parent.parent_id}@{k}/{child.block_id}'
                indices[pattern,child.block_id]=len(nodes)
                nodes.append(replace(child,block_id=alias))
    graph=build_block_robot_graph(nodes,tuple(p for ps in catalog.values() for p in ps),config,
                                  include_parent_edges=True)
    space=dict(parents=parents,catalog=catalog,options=options,indices=indices,graph=graph)
    if compact:
        flexibility={};workload={}
        for parent in parents:
            classes={};flex=0
            for pattern in catalog[parent.parent_id]:
                row=[0.]*4;count=1
                for child in options[pattern]:
                    robots=((0 if pattern.rail is Rail.UPPER else 2)+int(child.block_id.endswith('::1')), ) if pattern.kind is SplitKind.X_SPLIT else _eligible_robots(child,config)
                    count*=len(robots)
                    work=config.process_time(child.length)/len(robots)
                    for robot in robots:row[robot]+=work
                flex+=count;classes.setdefault(pattern.kind,[]).append(row)
            # Equal weight per mode KIND, then equal weight per cut in that kind.
            workload[parent.parent_id]=tuple(sum(sum(row[r] for row in rows)/len(rows)
                for rows in classes.values())/len(classes) for r in range(4))
            flexibility[parent.parent_id]=flex
        space.update(flexibility=flexibility,remaining_parent_workload=workload,
            original_processing={p.parent_id:config.process_time(p.length) for p in parents})
    return space


class ParentAssignment(NamedTuple):
    """A legal mode and its owners in blocks_for_pattern order (spatial for X)."""

    parent_id: str
    pattern: SplitPattern
    robots: tuple[int, ...]


def _blocks_by_parent(blocks):
    grouped = {}
    for block in blocks.values():
        grouped.setdefault(block.parent_id, []).append(block)
    return grouped


def parent_assignment_targets(solution: CanonicalSolution, config: ScientificConfig) -> tuple[ParentAssignment, ...]:
    """Read ownership from a complete solution without preserving its route order."""
    children = _blocks_by_parent(block_map(solution, config, scope=FORMAL_SCOPE_V2))
    owners = assignment_targets(solution)
    return tuple(ParentAssignment(p.parent_id, p, tuple(owners[b.block_id] for b in children[p.parent_id]))
                 for p in solution.patterns)


def decode_parent_assignments(
    parents: Sequence[ParentWeld], assignments: Sequence[ParentAssignment], config: ScientificConfig,
    *, coordination_aware: bool = False, decision_observer=None, insertion_observer=None,
) -> JointCompletionResult:
    """Insert fixed assignments in LPT order with optional nominal coordination scoring."""

    started = time.perf_counter()
    pending = {parent.parent_id for parent in parents}
    assigned = {action.parent_id: action for action in assignments}
    if len(assigned) != len(assignments) or assigned.keys() != pending:
        raise ValueError('exactly one assignment per parent is required')
    if any(action.parent_id != action.pattern.parent_id for action in assignments):
        raise ValueError('assignment and pattern parent differ')
    patterns = tuple(assigned[p].pattern for p in sorted(assigned))
    blocks = block_map(JointGeometry(tuple(parents), patterns), config, scope=FORMAL_SCOPE_V2)
    children = _blocks_by_parent(blocks)
    priorities = {}
    inward_x = [-math.inf] * 4
    side = (1, -1, 1, -1)
    for parent_id, pattern, robots in assignments:
        siblings = children[parent_id]
        choices = [joint_block_robots(block, pattern, config) for block in siblings]
        if len(robots) != len(siblings):
            raise ValueError(f'{parent_id}: one owner per selected block is required')
        for block, robot, eligible in zip(siblings, robots, choices):
            if robot not in eligible or not robot_is_eligible(block, robot, config):
                raise ValueError(f'illegal assignment {block.block_id} -> R{robot}')
            inward_x[robot] = max(inward_x[robot], side[robot] * block.start[0], side[robot] * block.end[0])
        priorities[parent_id] = (-sum(config.process_time(b.length) for b in siblings),
                                 math.prod(map(len, choices)), parent_id)

    empty = ((),) * 4
    state = oriented_route_state(empty, empty, blocks, config)
    nominal = NominalRouteCoordination.from_state(state, blocks, config) if coordination_aware else None
    actions, deferred = [], []

    def insert(block, pattern, robot):
        nonlocal state, nominal
        # Partial heads may conflict before a later block supplies a new head.
        # The common generator prefers exact legal starts whenever available.
        variants = joint_block_candidates(state, block, pattern, blocks, config, robot_id=robot,
                                          check_initial_feasibility=False)
        if not variants:
            raise ValueError(f'{block.parent_id}: same-robot siblings require a separating block')

        def travel_score(row):
            candidate, action = row
            route, bits = candidate.routes[robot], candidate.directions[robot]
            first, _ = oriented_endpoints(blocks[route[0]], bits[0])
            travel = sum(candidate.arc_costs[robot])
            # Prefer room at the start for a partner to traverse its range.
            # This distance term ranks candidates without rejecting overlaps.
            shortfall = max(0., side[robot] * first[0] + inward_x[robot ^ 1] + config.interference_dx)
            return travel + shortfall / config.empty_speed, travel, action.position, bits

        if nominal is None:
            state, action = min(variants, key=travel_score)
        else:
            def coordinated_candidate(row):
                updated = nominal.with_changed_route(row[0], robot, blocks, config)
                features = updated.features()
                score = (features['exposure_score'], max(features['same_rail_order_seconds']), *travel_score(row))
                return score, row, updated

            ranked = map(coordinated_candidate, variants)
            if insertion_observer is not None:
                ranked = tuple(ranked)
                insertion_observer(state, pattern, variants, tuple(score for score, _, _ in ranked))
            _, (state, action), nominal = min(ranked, key=lambda candidate: candidate[0])
        actions.append(action)

    for parent_id in sorted(pending, key=priorities.__getitem__):
        if decision_observer is not None:
            decision_observer(state, blocks, frozenset(pending))
        _, pattern, robots = assigned[parent_id]
        for block, robot in zip(children[parent_id], robots):
            route = state.routes[robot]
            if len(route) == 1 and blocks[route[0]].parent_id == parent_id:
                # Adjacent siblings would be merged by canonicalization.
                deferred.append((block, pattern, robot))
            else:
                insert(block, pattern, robot)
        pending.remove(parent_id)
    for block, pattern, robot in deferred:
        insert(block, pattern, robot)

    solution = canonicalize(parents, patterns, dict(enumerate(state.routes)), config, scope=FORMAL_SCOPE_V2)
    return JointCompletionResult(solution, state.directions, tuple(actions), time.perf_counter() - started,
                                 oriented_state=state)


@dataclass(frozen=True)
class ParentAssignmentSpace:
    graph: BlockRobotGraph
    parent_ids: tuple[str, ...]
    actions: tuple[ParentAssignment, ...]
    action_parents: torch.Tensor
    child_nodes: torch.Tensor
    owners: torch.Tensor
    active_children: torch.Tensor
    modes: torch.Tensor
    processing: torch.Tensor
    children: Mapping[SplitPattern, tuple[WeldingBlock, ...]]
    block_nodes: Mapping[tuple[SplitPattern, str], int]
    remaining_processing: torch.Tensor

    @cached_property
    def action_index(self):
        return {action: index for index, action in enumerate(self.actions)}

    @cached_property
    def robot_masks(self):
        return tuple(sum(1 << robot for robot in set(action.robots)) for action in self.actions)

    @cached_property
    def parent_robot_masks(self):
        grouped = {parent: set() for parent in self.parent_ids}
        for action, mask in zip(self.actions, self.robot_masks):
            grouped[action.parent_id].add(mask)
        return {parent: tuple(sorted(masks)) for parent, masks in grouped.items()}

    def coverage_masks(self, pending):
        """Exact 16-state OR DP over one legal assignment per remaining parent."""
        reachable = {0}
        for parent in self.parent_ids:
            if parent in pending:
                reachable = {covered | mask for covered in reachable for mask in self.parent_robot_masks[parent]}
        return frozenset(reachable)

    @cached_property
    def four_robot_cover_possible(self):
        return 15 in self.coverage_masks(self.parent_ids)

    def coverage_diagnostic(self):
        reachable = self.coverage_masks(self.parent_ids)
        available = 0
        for mask in reachable:
            available |= mask
        return dict(four_robot_cover_possible=15 in reachable, reachable_masks=sorted(reachable),
                    robots_without_legal_task=[r for r in range(4) if not available & (1 << r)],
                    reason=('legal four-robot cover exists' if 15 in reachable else
                            'no combination of one legal pattern/owner tuple per parent covers all four robots'))

    @cached_property
    def workload_profiles(self):
        """Processing profiles from legal whole/split and owner tuples."""
        profiles = []
        for parent in range(len(self.parent_ids)):
            work = self.processing[self.action_parents == parent].unique(dim=0)
            forced_robot = work.amin(dim=0)
            residual = (work - forced_robot).reshape(-1, 2, 2)
            rail_totals = residual.sum(dim=2, keepdim=True)
            forced_rail = rail_totals.amin(dim=0)
            # Attribute rail-restricted work to the robots of each legal tuple.
            # Any remaining work can shift between the tuple alternatives.
            restricted = (residual * (forced_rail / rail_totals.clamp_min(1e-8))).flatten(1)
            minimum = float(work.sum(dim=1).min())
            forced_fraction = float(forced_robot.sum() + forced_rail.sum()) / minimum
            profiles.append((forced_fraction, minimum, parent, residual.flatten(1), restricted, forced_robot))
        order = tuple((parent, work, restricted) for _, _, parent, work, restricted, _ in
                      sorted(profiles, key=lambda p: (-p[0], -p[1], p[2])))
        return torch.stack([profile[-1] for profile in profiles]), order


def parent_assignment_space(parents: Sequence[ParentWeld], config: ScientificConfig) -> ParentAssignmentSpace:
    """Prepare compact rows for all legal mode/owner tuples once per geometry."""

    space = complete_parent_space(parents, config, compact=True)
    parent_ids = tuple(p.parent_id for p in space['parents'])
    actions, action_parents, child_nodes, owners, masks, modes, processing = [], [], [], [], [], [], []
    for index, parent_id in enumerate(parent_ids):
        for pattern in space['catalog'][parent_id]:
            children = space['options'][pattern]
            nodes = tuple(space['indices'][pattern, b.block_id] for b in children)
            times = tuple(config.process_time(b.length) / 2500. for b in children)
            for robots in product(*(joint_block_robots(b, pattern, config) for b in children)):
                actions.append(ParentAssignment(parent_id, pattern, robots))
                action_parents.append(index)
                child_nodes.append(nodes if len(nodes) == 2 else (*nodes, 0))
                owners.append(robots if len(robots) == 2 else (*robots, 0))
                masks.append((True, len(robots) == 2))
                modes.append([float(pattern.kind is kind) for kind in (SplitKind.WHOLE, SplitKind.X_SPLIT, SplitKind.Y_SPLIT)]
                             + [float(pattern.mandatory), pattern.t if pattern.t is not None else .5])
                loads = [0.] * 4
                for robot, seconds in zip(robots, times):
                    loads[robot] += seconds
                processing.append(loads)
    return ParentAssignmentSpace(space['graph'], parent_ids, tuple(actions),
                                 torch.tensor(action_parents, dtype=torch.long),
                                 torch.tensor(child_nodes, dtype=torch.long).reshape(-1, 2),
                                 torch.tensor(owners, dtype=torch.long).reshape(-1, 2),
                                 torch.tensor(masks, dtype=torch.bool).reshape(-1, 2),
                                 torch.tensor(modes, dtype=torch.float32).reshape(-1, 5),
                                 torch.tensor(processing, dtype=torch.float32).reshape(-1, 4),
                                 space['options'], space['indices'],
                                 torch.tensor([space['remaining_parent_workload'][p] for p in parent_ids],
                                              dtype=torch.float32).reshape(-1, 4) / 2500.)


class ParentAssignmentGNN(_BlockRobotGAT):
    """Shared two-layer GAT and a single score for each legal joint action."""

    def __init__(self, hidden_dim: int = 64, heads: int = 4) -> None:
        super().__init__(hidden_dim, heads)
        # Each child sees its own and its robot's embeddings, plus seven state
        # features from its robot and that robot's same-rail partner.
        self.policy = nn.Sequential(nn.Linear(4 * hidden_dim + 4 * 7 + 5 + 4, hidden_dim),
                                    nn.ReLU(), nn.Linear(hidden_dim, 1))

    def assignment_logits(self, space, embeddings, state, blocks, pending, config):
        """Return indices into space.actions and batched scores for pending parents."""
        indices, inputs = self.assignment_rows(space, embeddings, state, blocks, pending, config)
        return indices, self.policy(inputs).squeeze(1)

    def assignment_rows(self, space, embeddings, state, blocks, pending, config):
        indices, features = self.assignment_features(space, embeddings, state, blocks, pending, config)
        return indices, self.embed_assignment_rows(space, embeddings, indices, features)

    @staticmethod
    def embed_assignment_rows(space, embeddings, indices, features):
        owners = space.owners.to(indices.device)[indices]
        context = features[:, :28].reshape(-1, 2, 14)
        children = torch.cat((embeddings[space.child_nodes.to(indices.device)[indices]],
                              embeddings[space.graph.robot_offset + owners], context), dim=-1)
        children = (children * space.active_children.to(indices.device)[indices, :, None]).flatten(1)
        return torch.cat((children, features[:, 28:]), dim=1)

    def assignment_features(self, space, embeddings, state, blocks, pending, config):
        device = embeddings.device
        pending_mask = torch.tensor([p in pending for p in space.parent_ids], device=device, dtype=torch.bool)
        indices = torch.where(pending_mask[space.action_parents.to(device)])[0]
        rows = []
        for robot, (route, bits) in enumerate(zip(state.routes, state.directions)):
            if route:
                head, _ = oriented_endpoints(blocks[route[0]], bits[0])
                _, tail = oriented_endpoints(blocks[route[-1]], bits[-1])
            else:
                head = tail = _home(robot, config)
            rows.append((state.loads[robot] / 2500., sum(state.arc_costs[robot]) / 2500.,
                         head[0] / 20., head[1] / 12., tail[0] / 20., tail[1] / 12., float(bool(route))))
        robot_state = embeddings.new_tensor(rows)
        owners = space.owners.to(device)[indices]
        children = torch.cat((robot_state[owners], robot_state[owners ^ 1]), dim=-1).flatten(1)
        projected = space.processing.to(embeddings)[indices] + robot_state[:, 0]
        inputs = torch.cat((children, space.modes.to(embeddings)[indices], projected), dim=1)
        return indices, inputs


COARSE_ASSIGNMENT_LIMIT = 8
FINE_INSERTION_LIMIT = 6
COORDINATION_FEATURES = 9
_WORKLOAD_FEATURES = 24


@torch.no_grad()
def _forecast_workload(space, indices, projected, state, pending_mask, *, include_move=False):
    """One greedy pass over remaining parents, batched across candidate actions."""
    if not len(indices):
        return projected.new_empty((0, _WORKLOAD_FEATURES))
    candidate_parents = space.action_parents.to(indices.device)[indices]
    current = projected.new_tensor(state.loads).expand_as(projected) / 2500.
    move = projected.new_tensor([sum(arcs) for arcs in state.arc_costs]).expand_as(projected) / 2500.
    forced_robot, order = space.workload_profiles
    forced_robot = forced_robot.to(projected)
    forced = (forced_robot[pending_mask].sum(0) - forced_robot[candidate_parents]).clamp_min(0.)
    # MOVE remains a separate feature; it must not enter processing Pmax.
    # Historical policies can explicitly retain their original input semantics.
    movement = move if include_move else torch.zeros_like(move)
    expected = projected + movement + forced
    pending = pending_mask.tolist()
    for parent, work, rail_work in order:
        if not pending[parent]:
            continue
        work, rail_work = work.to(projected), rail_work.to(projected)
        proposals = expected[:, None, :] + work
        peak = proposals.amax(dim=2)
        # Among equally good peaks, prefer lower total squared load.
        spread = proposals.square().sum(dim=2).masked_fill(peak != peak.amin(1, keepdim=True), math.inf)
        selected = spread.argmin(dim=1)
        remaining = (candidate_parents != parent)[:, None]
        expected += work[selected] * remaining
        forced += rail_work[selected] * remaining
    flexible = (expected - projected - movement - forced).clamp_min(0.)
    peak = expected.amax(1, keepdim=True)
    same_rail_gap = expected[:, ::2] - expected[:, 1::2]
    return torch.cat((current, move, forced, flexible, expected, peak,
                      peak - expected.amin(1, keepdim=True), same_rail_gap), dim=1)


class _JointAssignmentGNN(ParentAssignmentGNN):
    def __init__(self, hidden_dim: int = 64, heads: int = 4, *, workload_lookahead: bool = False):
        super().__init__(hidden_dim, heads)
        self.geometry_skip = nn.Linear(NODE_DIM, hidden_dim)
        self.workload_lookahead = workload_lookahead
        width = self.policy[0].in_features + (_WORKLOAD_FEATURES if workload_lookahead else 9)
        self.policy = nn.Sequential(nn.Linear(width, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def encode_static(self, graph):
        return super().encode_static(graph) + self.geometry_skip(self.graph_features(graph))

    def assignment_features(self, space, embeddings, state, blocks, pending, config):
        indices, rows = super().assignment_features(space, embeddings, state, blocks, pending, config)
        owners = space.owners.to(indices.device)[indices]
        active = space.active_children.to(indices.device)[indices]
        occupied = torch.tensor([bool(route) for route in state.routes], device=indices.device)
        # Same-robot siblings need a pre-existing block between them to be
        # representable as a committed split in the canonical solution.
        keep = ~(active[:, 1] & (owners[:, 0] == owners[:, 1]) & ~occupied[owners[:, 0]])
        indices, rows = indices[keep], rows[keep]
        pending_mask = torch.tensor([p in pending for p in space.parent_ids], device=indices.device)
        if self.workload_lookahead:
            forecast = _forecast_workload(space, indices, rows[:, -4:], state, pending_mask,
                                          include_move=not getattr(self, 'imitation_balance', False))
            return indices, torch.cat((rows, forecast), dim=1)
        work = space.remaining_processing.to(rows)
        remaining = (work[pending_mask].sum(0) - work[space.action_parents.to(indices.device)[indices]]).clamp_min(0.)
        expected = rows[:, -4:] + remaining
        shares = expected / expected.sum(1, keepdim=True).clamp_min(1e-6)
        return indices, torch.cat((rows, remaining, shares, shares.amax(1, keepdim=True)), dim=1)


class CoarseToFineGNN(_JointAssignmentGNN):
    """One geometry encoder, an assignment logit and a complete-insertion logit."""

    def __init__(self, hidden_dim: int = 64, heads: int = 4):
        super().__init__(hidden_dim, heads)
        width = self.policy[0].in_features + 4 * hidden_dim + 22 + COORDINATION_FEATURES
        self.insertion_head = nn.Sequential(nn.Linear(width, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def insertion_logits(self, rows, *, use_coordination=True):
        if not use_coordination:
            rows = torch.cat((rows[:, :-COORDINATION_FEATURES],
                              torch.zeros_like(rows[:, -COORDINATION_FEATURES:])), dim=1)
        return self.insertion_head(rows).squeeze(1)

    def complete_logits(self, coarse_rows, fine_rows, *, use_coordination=True):
        return self.policy(coarse_rows).squeeze(1) + self.insertion_logits(fine_rows, use_coordination=use_coordination)


def loadfirst_proxy(processing, move, penalty):
    """Per-robot P+MOVE with a soft processing spread penalty, in seconds."""
    return (processing+move).amax(-1)+penalty*(processing.amax(-1)-processing.amin(-1))


def loadfirst_near_indices(values, learned, *, limit):
    """Let the existing GNN rank only within 0.1% (at least 1s) of best J.

    This tolerance applies to the requested combined scalar, not to Pmax.
    Every retained option is near the same minimum; no chained tie bands.
    """
    if not len(values) or limit<=0:
        return ()
    tolerance=max(1.,.001*abs(float(values.min())))
    eligible=torch.where(values<=values.min()+tolerance)[0].tolist()
    return tuple(sorted(eligible,key=lambda i:(-float(learned[i]),float(values[i]),i))[:limit])


def bounded_route_pareto(objectives, scores, *, limit, groups=None):
    """Bounded Pareto retention, then the unchanged learned score.

    Dimensions are separate costs, never a fitted/hand-weighted time model.
    Reserve Q/M corners and owner/mode/parent diversity by dominance count.
    """
    if not len(scores) or limit<=0:
        return ()
    costs=objectives.detach()
    scores=scores.detach()
    dominates=(costs[:,None,:]<=costs[None,:,:]).all(2) & (costs[:,None,:]<costs[None,:,:]).any(2)
    counts=dominates.sum(0).tolist()
    order=sorted(range(len(scores)),key=lambda i:(counts[i],-float(scores[i]),i))
    threshold=counts[order[min(limit,len(order))-1]]
    eligible=[i for i in order if counts[i]<=threshold]
    chosen=[]
    def add(i):
        if i not in chosen and len(chosen)<limit:
            chosen.append(i)
    # Qmax and actual route MOVE are explicit corners; P spread stays secondary.
    for column in range(min(2,costs.shape[1])):
        add(min(eligible,key=lambda i:(counts[i],float(costs[i,column]),-float(scores[i]),i)))
    add(order[0])
    if groups is not None:
        columns = (1,2,0,*range(3,len(groups[0])))
        for column in columns:
            covered={groups[i][column] for i in chosen}
            for i in eligible:
                if groups[i][column] not in covered:
                    add(i);covered.add(groups[i][column])
                if len(chosen)>=max(4,limit-2):
                    break
    for i in order:
        add(i)
    return tuple(sorted(chosen,key=lambda i:(-float(scores[i]),i)))


def route_assignment_objectives(space, indices, features, state, blocks, config):
    """External coarse P+MOVE proxy; checkpoint features remain untouched.

    The arc splice estimate holds current neighbour bits fixed and examines
    the two directions only to screen assignments. GNN still commits the
    position/direction jointly; this does not optimize or rewrite a route.
    """
    moves=[sum(arcs) for arcs in state.arc_costs]
    endpoints={b:oriented_endpoints(blocks[b],bit) for route,bits in zip(state.routes,state.directions)
               for b,bit in zip(route,bits)}
    cache={};rows=[]
    for i,index in enumerate(indices.tolist()):
        action=space.actions[index];projected=moves.copy()
        for child,robot in zip(space.children[action.pattern],action.robots):
            key=(action.pattern,child.block_id,robot)
            if key not in cache:
                route=state.routes[robot];best=math.inf
                for position in range(len(route)+1):
                    before=endpoints[route[position-1]][1] if position else None
                    after=endpoints[route[position]][0] if position<len(route) else None
                    removed=state.arc_costs[robot][position-1] if before is not None and after is not None else 0.
                    for bit in (0,1):
                        start,end=oriented_endpoints(child,bit)
                        delta=((math.dist(before,start)/config.empty_speed if before is not None else 0.)+
                               (math.dist(end,after)/config.empty_speed if after is not None else 0.)-removed)
                        best=min(best,delta)
                cache[key]=best
            projected[robot]+=cache[key]
        move=features.new_tensor(projected).clamp_min(0.)
        processing=features[i,-8:-4]*2500.
        rows.append(torch.stack(((processing+move).max(),move.sum(),processing.max()-processing.min(),
                                  (processing[::2]-processing[1::2]).abs().sum())))
    return torch.stack(rows)


def shortlist_assignments(space, indices, logits, *, owner_alternatives=False, processing=None,
                          route_objectives=None, loadfirst_values=None):
    """Retain learned scores, with slots for distinct parents and mode families."""
    if loadfirst_values is not None:
        return tuple(int(indices[i]) for i in loadfirst_near_indices(loadfirst_values,logits,
                                                                    limit=COARSE_ASSIGNMENT_LIMIT))
    if route_objectives is not None:
        groups=[(space.actions[i].parent_id,space.actions[i].robots,space.actions[i].pattern.kind)
                for i in indices.tolist()]
        return tuple(int(indices[i]) for i in bounded_route_pareto(route_objectives,logits,
                     limit=COARSE_ASSIGNMENT_LIMIT,groups=groups))
    if processing is not None:
        peak = processing.amax(1)
        # A 1% processing band permits owner diversity without allowing the
        # learned score to overrule a materially better final processing load.
        tolerance = max(1. / 2500., .01 * float(peak.min()))
        keep = peak <= peak.min() + tolerance
        gaps = (processing[:, ::2] - processing[:, 1::2]).abs().sum(1)
        keep &= gaps <= gaps[keep].min() + tolerance
        eligible = torch.where(keep)[0].tolist()
        order = sorted(eligible, key=lambda i: (-float(logits[i]), float(peak[i]), int(indices[i])))
        chosen = []
        def add(position):
            index = int(indices[position])
            if index not in chosen and len(chosen) < COARSE_ASSIGNMENT_LIMIT:
                chosen.append(index)
        add(min(eligible, key=lambda i: (float(peak[i]), float(gaps[i]), -float(logits[i]))))
        owners = set()
        for i in order:
            owner = space.actions[int(indices[i])].robots
            if owner not in owners:
                add(i)
                owners.add(owner)
            if len(chosen) >= 4:
                break
        for kind in (SplitKind.X_SPLIT, SplitKind.Y_SPLIT, SplitKind.WHOLE):
            for i in order:
                if space.actions[int(indices[i])].pattern.kind is kind:
                    add(i)
                    break
        parents = {space.actions[i].parent_id for i in chosen}
        for i in order:
            parent = space.actions[int(indices[i])].parent_id
            if parent not in parents:
                add(i)
                parents.add(parent)
        for i in order:
            add(i)
        return tuple(chosen)
    order = indices[torch.argsort(logits, descending=True, stable=True)].tolist()
    chosen, parents, kinds = [], set(), set()
    for index in order:
        action = space.actions[index]
        if action.parent_id in parents:
            continue
        chosen.append(index)
        parents.add(action.parent_id)
        kinds.add(action.pattern.kind)
        if len(chosen) == COARSE_ASSIGNMENT_LIMIT // 2:
            break
    for index in order:
        kind = space.actions[index].pattern.kind
        if kind not in kinds:
            chosen.append(index)
            kinds.add(kind)
    if owner_alternatives:
        for primary in chosen[:2]:
            pattern = space.actions[primary].pattern
            alternate = next((i for i in order if space.actions[i].pattern == pattern and i not in chosen), None)
            if alternate is not None:
                chosen.append(alternate)
    return tuple(dict.fromkeys((*chosen, *order)))[:COARSE_ASSIGNMENT_LIMIT]


class AssignmentInsertion(NamedTuple):
    assignment_index: int
    state: object
    actions: tuple


def assignment_insertions(space, index, state, blocks, config):
    """Expand just one fixed-owner assignment and return only atomic parent actions."""

    assignment = space.actions[index]
    children = space.children[assignment.pattern]
    local_blocks = dict(blocks, **{b.block_id: b for b in children})
    branches = [(state, ())]
    for child, robot in zip(children, assignment.robots):
        limit = FINE_INSERTION_LIMIT if len(children) == 1 else (3 if child is children[0] else 2)
        next_branches = []
        for partial, actions in branches:
            variants = joint_block_candidates(partial, child, assignment.pattern, local_blocks, config,
                                              robot_id=robot, check_initial_feasibility=False)
            for i in structural_child_indices(variants, limit=limit):
                after, action = variants[i]
                next_branches.append((after, (*actions, action)))
        branches = next_branches
    return tuple(AssignmentInsertion(index, after, actions) for after, actions in branches)


def assignment_insertion_rows(space, embeddings, state, blocks, selected, nominal, plans, coarse_rows, config):
    """Use committed and proposed geometry for local neighbors and complete outcomes."""
    prior_nodes = {b.block_id: space.block_nodes[pattern, b.block_id]
                   for pattern in selected.values() for b in space.children[pattern]}
    scales = max(1., float(space.remaining_processing.sum()) * 2500. / 4.)
    neighbor_indices, scalars, contexts = [], [], []
    for plan in plans:
        assignment = space.actions[plan.assignment_index]
        new_blocks = {b.block_id: b for b in space.children[assignment.pattern]}
        new_nodes = {b: space.block_nodes[assignment.pattern, b] for b in new_blocks}
        after = plan.state
        indices, local = [], []
        for action in plan.actions:
            route, bits = after.routes[action.robot], after.directions[action.robot]
            k = route.index(action.block_id)
            for j in (k - 1, k + 1):
                if 0 <= j < len(route):
                    neighbor = route[j]
                    indices.append(new_nodes[neighbor] if neighbor in new_nodes else prior_nodes[neighbor])
                else:
                    indices.append(-1)
            local.extend((k / max(1, len(route) - 1), float(bits[k]), bits[k-1] if k else 0.,
                          bits[k+1] if k + 1 < len(route) else 0., len(action.neighbour_changes) / 2.))
        if len(plan.actions) == 1:
            indices.extend((-1, -1))
            local.extend((0.,) * 5)
        moves = tuple(sum(arcs) for arcs in after.arc_costs)
        p_move = tuple(p + m for p, m in zip(after.loads, moves))
        outcome = (*after.loads, max(after.loads), *p_move, max(p_move), sum(moves), sum(moves) - state.travel)
        if nominal is None:
            updated, coordination = None, (0.,) * COORDINATION_FEATURES
        else:
            robots = tuple(dict.fromkeys(assignment.robots))
            updated = nominal.with_changed_routes(after, robots, dict(blocks, **new_blocks), config)
            feature = updated.features()
            coordination = (*feature['same_rail_order_seconds'], *feature['proximity_seconds'], feature['exposure_score'])
        neighbor_indices.append(indices)
        scalars.append((*local, *(v / scales for v in outcome), *(v / scales for v in coordination)))
        contexts.append(updated)
    neighbors = torch.tensor(neighbor_indices, dtype=torch.long, device=embeddings.device)
    context_rows = embeddings[neighbors.clamp_min(0)] * (neighbors >= 0).unsqueeze(-1)
    return torch.cat((coarse_rows, context_rows.flatten(1), embeddings.new_tensor(scalars)), dim=1), tuple(contexts)


def legal_assignment_starts(plans, blocks, space, config):
    """Prefer an exact legal start across complete parent actions, as in fixed decoding."""
    from .direction import _initial_error

    indices = []
    for i, plan in enumerate(plans):
        pattern = space.actions[plan.assignment_index].pattern
        proposed = {b.block_id: b for b in space.children[pattern]}
        points = {r: oriented_endpoints(proposed.get(route[0]) or blocks[route[0]], bits[0])[0]
                  for r, (route, bits) in enumerate(zip(plan.state.routes, plan.state.directions)) if route}
        if _initial_error(points, config) is None:
            indices.append(i)
    return tuple(indices) or tuple(range(len(plans)))


@torch.no_grad()
def construct_coarse_to_fine_gnn(parents, model, config, *, space=None, embeddings=None,
                                state=None, selected=None, use_coordination=True, owner_alternatives=False, observer=None):
    """Construct one solution, or resume a frozen rollout after a forced parent action."""

    started = time.perf_counter()
    space = parent_assignment_space(parents, config) if space is None else space
    embeddings = model.encode_static(space.graph) if embeddings is None else embeddings
    selected = {} if selected is None else dict(selected)
    blocks = {b.block_id: b for pattern in selected.values() for b in space.children[pattern]}
    empty = ((),) * 4
    state = oriented_route_state(empty, empty, blocks, config) if state is None else state
    nominal = NominalRouteCoordination.from_state(state, blocks, config) if use_coordination else None
    pending = set(space.parent_ids) - selected.keys()
    actions = []
    while pending:
        indices, coarse_rows = model.assignment_rows(space, embeddings, state, blocks, pending, config)
        coarse_logits = model.policy(coarse_rows).squeeze(1)
        order = shortlist_assignments(space, indices, coarse_logits, owner_alternatives=owner_alternatives)
        plans = tuple(plan for index in order for plan in assignment_insertions(space, index, state, blocks, config))
        if not plans:
            return JointCompletionResult(None, None, tuple(actions), time.perf_counter() - started,
                                         rejection_reason='NO_COMPLETE_PARENT_ACTION')
        plans = tuple(plans[i] for i in legal_assignment_starts(plans, blocks, space, config))
        by_index = {index: i for i, index in enumerate(indices.tolist())}
        plan_indices = [by_index[plan.assignment_index] for plan in plans]
        fine_rows, contexts = assignment_insertion_rows(space, embeddings, state, blocks, selected, nominal, plans,
                                                      coarse_rows[plan_indices], config)
        logits = coarse_logits[plan_indices] + model.insertion_logits(fine_rows, use_coordination=use_coordination)
        best = int(logits.argmax())
        if observer is not None:
            observer(state, blocks, selected, pending, nominal, indices, coarse_rows, order, plans, fine_rows, logits, best)
        chosen = plans[best]
        assignment = space.actions[chosen.assignment_index]
        state, nominal = chosen.state, contexts[best]
        selected[assignment.parent_id] = assignment.pattern
        blocks.update((b.block_id, b) for b in space.children[assignment.pattern])
        pending.remove(assignment.parent_id)
        actions.extend(chosen.actions)
    solution = canonicalize(parents, tuple(selected.values()), dict(enumerate(state.routes)), config, scope=FORMAL_SCOPE_V2)
    return JointCompletionResult(solution, state.directions, tuple(actions), time.perf_counter() - started,
                                 oriented_state=state)


_VNEXT_LOCAL_COLUMNS = (8, 9, 10, 11, 16, 19, 20, 21, 22, 23, 24, 28)
_VNEXT_FEATURE_DIM = len(_VNEXT_LOCAL_COLUMNS) + 8
_VNEXT_TIME_SAMPLES = 12
_VNEXT_JOINT_PRIOR = (-5., -1.5, -1., -1., -3., -1.5)
# Measured NATIVE feedback enters the same outcome vector: work actually moved off
# the critical robot for waiting/blocked parents, the candidate critical-robot
# route cycle, and how many critical children changed hands.
_VNEXT_FEEDBACK_OUTCOMES = 4


def vnext_outcome(model, values):
    """Append the measured-feedback slots when the actor was built with them."""
    outcome = torch.as_tensor(values)
    if getattr(model, 'feedback_outcomes', False):
        outcome = torch.cat((outcome, outcome.new_zeros(_VNEXT_FEEDBACK_OUTCOMES)))
    return outcome
_VNEXT_VALUE_CHILD_DIM = 9 + _VNEXT_FEATURE_DIM
_VNEXT_VALUE_EXTRA_DIM = 2 * _VNEXT_VALUE_CHILD_DIM + 16 + 1 + 8 + 1 + 6 + 1


class VNextGNN(_JointAssignmentGNN):
    """Assignment and distilled directed insertion with a shared geometry encoder."""

    def __init__(self, hidden_dim: int = 64, heads: int = 4, *, workload_lookahead: bool = False,
                 joint_actions: bool = False, cmax_value: bool = False, bounded_assignment: bool = False,
                 schedule_feedback: bool = False, imitation_balance: bool = False,
                 feedback_outcomes: bool = False):
        super().__init__(hidden_dim, heads, workload_lookahead=workload_lookahead)
        if imitation_balance and (not workload_lookahead or not joint_actions or schedule_feedback or cmax_value):
            raise ValueError('imitation balancing uses the existing workload joint actor without extra heads')
        if feedback_outcomes and not joint_actions:
            raise ValueError('measured outcome features require the joint VNext actor')
        self.imitation_balance = imitation_balance
        self.schedule_feedback = schedule_feedback
        if schedule_feedback:
            if not joint_actions or cmax_value:
                raise ValueError('schedule feedback requires the joint policy without a value head')
            # Observed completion/WAIT and mapped parent WAIT/blocker intervals.
            self.policy[0] = nn.Linear(self.policy[0].in_features + 13, hidden_dim)
        self.bounded_assignment = bounded_assignment
        if joint_actions and not workload_lookahead:
            raise ValueError('joint VNext actions require workload estimates')
        self.joint_weights = (nn.Parameter(torch.tensor(_VNEXT_JOINT_PRIOR
                                                         + ((0.,) * _VNEXT_FEEDBACK_OUTCOMES)))
                              if joint_actions and feedback_outcomes else
                              nn.Parameter(torch.tensor(_VNEXT_JOINT_PRIOR)) if joint_actions else None)
        # The four extra coefficients start at zero, so a model built with this
        # switch scores exactly like the original actor until it is trained.
        self.feedback_outcomes = bool(feedback_outcomes) and joint_actions
        self.insertion_head = nn.Sequential(nn.Linear(4 * hidden_dim + _VNEXT_FEATURE_DIM, hidden_dim),
                                            nn.ReLU(), nn.Linear(hidden_dim, 1))
        for name, size in (('assignment', self.policy[0].in_features), ('insertion', _VNEXT_FEATURE_DIM)):
            self.register_buffer(name + '_mean', torch.zeros(size))
            self.register_buffer(name + '_scale', torch.ones(size))
        self.cmax_value_head = None
        if cmax_value:
            self.enable_cmax_value()

    def enable_conflict_graph(self):
        """Extend only the existing input projections, retaining all old weights."""
        if getattr(self, 'conflict_graph', False):
            return self
        for owner, name in ((self.layer1, 'linear'), (self, 'geometry_skip')):
            old = getattr(owner, name)
            layer = nn.Linear(NODE_DIM+CONFLICT_STATE_DIM, old.out_features,
                              bias=old.bias is not None).to(old.weight)
            with torch.no_grad():
                layer.weight.zero_()
                layer.weight[:, :NODE_DIM].copy_(old.weight)
                if old.bias is not None:
                    layer.bias.copy_(old.bias)
            setattr(owner, name, layer)
        self.conflict_graph = True
        return self

    def enable_bvns_features(self):
        """Add zero-initialized inputs inside the same GAT and insertion head."""
        if getattr(self,'bvns_features',False):return self
        self.enable_conflict_graph()
        for owner,name in ((self.layer1,'linear'),(self,'geometry_skip')):
            old = getattr(owner,name)
            layer = nn.Linear(old.in_features+2,old.out_features,bias=old.bias is not None).to(old.weight)
            with torch.no_grad():
                layer.weight.zero_();layer.weight[:,:old.in_features].copy_(old.weight)
                if old.bias is not None:layer.bias.copy_(old.bias)
            setattr(owner,name,layer)
        for layer in (self.layer1,self.layer2):
            layer.edge_projection = nn.Linear(BVNS_EDGE_DIM,layer.heads,bias=False).to(layer.linear.weight)
            nn.init.zeros_(layer.edge_projection.weight)
        old = self.insertion_head[0]
        layer = nn.Linear(old.in_features+BVNS_ACTION_EXTRA_DIM,old.out_features).to(old.weight)
        with torch.no_grad():
            layer.weight.zero_();layer.weight[:,:old.in_features].copy_(old.weight);layer.bias.copy_(old.bias)
        self.insertion_head[0] = layer
        self.insertion_mean = torch.cat((self.insertion_mean,self.insertion_mean.new_zeros(BVNS_ACTION_EXTRA_DIM)))
        self.insertion_scale = torch.cat((self.insertion_scale,self.insertion_scale.new_ones(BVNS_ACTION_EXTRA_DIM)))
        self.bvns_features = True
        return self

    def enable_child_joint(self):
        """Reuse the original insertion MLP for ONE whole child-action score."""
        self.enable_bvns_features()
        if getattr(self,'child_joint',False):return self
        extra=CHILD_JOINT_FEATURE_DIM-self.insertion_mean.numel()
        old=self.insertion_head[0]
        layer=nn.Linear(old.in_features+extra,old.out_features).to(old.weight)
        with torch.no_grad():
            layer.weight.zero_();layer.weight[:,:old.in_features].copy_(old.weight);layer.bias.copy_(old.bias)
        self.insertion_head[0]=layer
        self.insertion_mean=torch.cat((self.insertion_mean,self.insertion_mean.new_zeros(extra)))
        self.insertion_scale=torch.cat((self.insertion_scale,self.insertion_scale.new_ones(extra)))
        self.child_joint=True
        return self

    def assignment_scores(self, rows):
        return self.policy((rows - self.assignment_mean) / self.assignment_scale).squeeze(1)

    def assignment_contribution(self, rows):
        scores = self.assignment_scores(rows)
        return .35 * (scores.tanh() if self.bounded_assignment else scores)

    def assignment_logits(self, space, embeddings, state, blocks, pending, config):
        indices, rows = self.assignment_rows(space, embeddings, state, blocks, pending, config)
        return indices, self.assignment_scores(rows)

    def insertion_logits(self, embeddings, indices, features):
        neighbors = embeddings[indices.clamp_min(0)] * (indices >= 0).unsqueeze(-1)
        if getattr(self,'child_joint',False) and features.shape[1]<self.insertion_mean.numel():
            features=F.pad(features,(0,self.insertion_mean.numel()-features.shape[1]))
        normalized = (features - self.insertion_mean) / self.insertion_scale
        return self.insertion_head(torch.cat((neighbors.flatten(1), normalized), dim=1)).squeeze(1)

    def joint_scores(self, space, embeddings, indices, assignment, outcomes):
        rows = self.embed_assignment_rows(space, embeddings, indices, assignment)
        return self.assignment_contribution(rows) + outcomes @ self.joint_weights

    def feedback_context(self, space, indices, feedback, reference):
        context = reference.new_zeros((len(indices), 13))
        if feedback is None:
            return context
        context[:, :8] = reference.new_tensor((*feedback['completion'], *feedback['robot_wait'])) / 2500.
        for i, index in enumerate(indices.tolist()):
            parent = space.actions[index].parent_id
            owners = space.actions[index].robots
            context[i, 8:12] = reference.new_tensor((feedback['parent_wait'].get(parent, 0.),
                feedback['parent_blocked'].get(parent, 0.),
                max(feedback['completion'][r] for r in owners),
                sum(feedback['robot_wait'][r] for r in set(owners)))) / 2500.
        context[:, 12] = 1.
        return context

    def feedback_scores(self, space, embeddings, inputs):
        """One learned joint score; insertion decisions receive terminal credit too."""
        rows = self.embed_assignment_rows(space, embeddings, inputs['indices'], inputs['assignment'])
        coarse = self.assignment_contribution(torch.cat((rows, inputs['context']), dim=1))
        count = len(rows)
        insertion = self.insertion_logits(embeddings, inputs['insertion_indices'].reshape(-1, 4),
                                           inputs['insertion_features'].reshape(-1, _VNEXT_FEATURE_DIM))
        mask = inputs['insertion_mask']
        fine = (insertion.reshape(count, 2) * mask).sum(1) / mask.sum(1).clamp_min(1.)
        return coarse + fine + inputs['outcomes'] @ self.joint_weights

    def enable_child_transfer_head(self):
        """One small action head; existing construction parameters stay intact."""
        if getattr(self, 'child_transfer_head', None) is not None:
            return self
        hidden = self.policy[0].out_features
        width = 5 * hidden + _VNEXT_FEATURE_DIM + 17
        self.child_transfer_head = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.register_buffer('child_transfer_mean', torch.zeros(width))
        self.register_buffer('child_transfer_scale', torch.ones(width))
        return self

    def child_transfer_scores(self, rows):
        normalized = (rows - self.child_transfer_mean) / self.child_transfer_scale
        return self.child_transfer_head(normalized).squeeze(1)

    def enable_cmax_value(self):
        """Attach the only trainable head; old checkpoints keep their exact keys."""
        if self.joint_weights is None or not self.workload_lookahead:
            raise ValueError('Cmax value learning requires the joint workload VNext model')
        if self.cmax_value_head is None:
            width = self.policy[0].in_features + _VNEXT_VALUE_EXTRA_DIM
            hidden = self.policy[0].out_features
            self.cmax_value_head = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, 1))
            nn.init.zeros_(self.cmax_value_head[-1].weight)
            nn.init.zeros_(self.cmax_value_head[-1].bias)
            self.register_buffer('cmax_value_mean', torch.zeros(width))
            self.register_buffer('cmax_value_scale', torch.ones(width))
        self.requires_grad_(False)
        self.cmax_value_head.requires_grad_(True)

    def cmax_values(self, features):
        return self.cmax_value_head((features - self.cmax_value_mean) / self.cmax_value_scale).squeeze(1)

    def cmax_value_inputs(self, space, embeddings, state, pending, plans, scores):
        """The same complete-parent features are used for labels and inference."""
        indices = torch.tensor([p.assignment_index for p in plans], device=embeddings.device)
        assignment = torch.stack([p.assignment_features for p in plans])
        rows = self.embed_assignment_rows(space, embeddings, indices, assignment)
        rows = (rows - self.assignment_mean) / self.assignment_scale
        count = max(1, len(space.parent_ids))
        route_context = [value for route, bits in zip(state.routes, state.directions)
                         for value in (len(route) / count, bits[0] if bits else 0,
                                       bits[-1] if bits else 0, sum(bits) / max(1, len(bits)))]
        extras = []
        for plan, score in zip(plans, scores):
            if len(plan.insertion_features) != len(plan.actions):
                raise ValueError('complete-parent value features require every child insertion')
            child_rows = []
            lengths = [len(route) for route in state.routes]
            for action, inputs in zip(plan.actions, plan.insertion_features):
                robot = action.robot
                position = plan.state.routes[robot].index(action.block_id)
                final_direction = plan.state.directions[robot][position]
                detail = rows.new_tensor((1., *(float(robot == r) for r in range(4)),
                                          action.position / max(1, lengths[robot]), action.position / count,
                                          final_direction, len(action.neighbour_changes) / 2.))
                child_rows.append(torch.cat((detail, inputs.to(rows))))
                lengths[robot] += 1
            while len(child_rows) < 2:
                child_rows.append(rows.new_zeros(_VNEXT_VALUE_CHILD_DIM))
            after = rows.new_tensor((*route_context, len(pending) / count,
                                     *(p / 2500. for p in plan.state.loads),
                                     *(sum(arcs) / 2500. for arcs in plan.state.arc_costs),
                                     (plan.state.travel - state.travel) / 45.))
            extras.append(torch.cat((*child_rows, after, plan.outcome.to(rows), score.reshape(1).to(rows))))
        return torch.cat((rows, torch.stack(extras)), dim=1)




def _sample_directed_positions(states, robot, endpoints, weld_seconds, config, times):
    """Sample MOVE/SETUP/WELD/POST geometry at a fixed grid, without pair sweeps."""
    xy = torch.tensor([[endpoints[b, d] for b, d in zip(s.routes[robot], s.directions[robot])]
                       for s in states], dtype=torch.float32)
    weld = torch.tensor([[weld_seconds[b] for b in s.routes[robot]] for s in states], dtype=torch.float32)
    moves = torch.tensor([(0., *s.arc_costs[robot]) for s in states], dtype=torch.float32)
    process = weld + config.t_pre + config.t_post
    completion = (process + moves).cumsum(1)
    start = completion - process
    t = times.expand(len(states), -1).contiguous()
    slot = torch.searchsorted(completion.contiguous(), t, right=True).clamp_max(weld.shape[1] - 1)
    gather = slot[:, :, None].expand(-1, -1, 2)
    begin, end = xy[:, :, 0], xy[:, :, 1]
    previous = torch.cat((begin[:, :1], end[:, :-1]), dim=1).gather(1, gather)
    begin, end = begin.gather(1, gather), end.gather(1, gather)
    begin_time, move_time = start.gather(1, slot), moves.gather(1, slot)
    move_fraction = ((t - begin_time + move_time) / move_time.clamp_min(1e-6)).clamp(0., 1.)
    weld_fraction = ((t - begin_time - config.t_pre) / weld.gather(1, slot)).clamp(0., 1.)
    moving = previous + move_fraction.unsqueeze(-1) * (begin - previous)
    processing = begin + weld_fraction.unsqueeze(-1) * (end - begin)
    points = torch.where((t < begin_time).unsqueeze(-1), moving, processing)
    return points, t < completion[:, -1:], start, start + config.t_pre + weld


def vnext_insertion_inputs(graph, state, variants, blocks, config):
    """Directed local context plus fixed-size samples of nominal relative positions."""
    indices, local = joint_candidate_inputs(graph, state, variants, blocks, config)
    robot = variants[0][1].robot
    states = tuple(after for after, _ in variants)
    horizon = max(1., max(p + sum(arcs) for after in states for p, arcs in zip(after.loads, after.arc_costs)))
    times = (torch.arange(_VNEXT_TIME_SAMPLES, dtype=torch.float32) + .5) * (horizon / _VNEXT_TIME_SAMPLES)
    endpoints = {(b, d): oriented_endpoints(block, d) for b, block in blocks.items() for d in (0, 1)}
    weld_seconds = {b: block.length / config.weld_speed for b, block in blocks.items()}
    xy, active, starts, finishes = _sample_directed_positions(states, robot, endpoints, weld_seconds, config, times)
    gap_deficit = torch.zeros_like(active, dtype=torch.float32)
    near_same, near_cross = torch.zeros_like(active), torch.zeros_like(active)
    valid_gap = torch.full_like(gap_deficit, 20.)
    for other in range(4):
        if other == robot or not state.routes[other]:
            continue
        peer, present, _, _ = _sample_directed_positions((state,), other, endpoints, weld_seconds, config, times)
        delta = peer - xy
        simultaneous = active & present
        near = simultaneous & (delta[:, :, 0].abs() <= config.interference_dx) & (delta[:, :, 1].abs() <= config.interference_dy)
        if other == robot ^ 1:
            gap = delta[:, :, 0] * (1 if robot % 2 == 0 else -1)
            valid_gap = torch.where(simultaneous, gap, valid_gap)
            gap_deficit = (config.interference_dx - gap).clamp_min(0.) * simultaneous
            near_same = near
        else:
            near_cross |= near
    positions = torch.tensor([a.position for _, a in variants]).unsqueeze(1)
    dynamics = torch.stack(((gap_deficit > 0).float().mean(1), gap_deficit.mean(1) / 20.,
        valid_gap.amin(1) / 20., near_same.float().mean(1), near_cross.float().mean(1),
        starts.gather(1, positions).squeeze(1) / horizon, finishes.gather(1, positions).squeeze(1) / horizon,
        torch.tensor([s.loads[robot] / horizon for s in states])), dim=1)
    return indices, torch.cat((local[:, _VNEXT_LOCAL_COLUMNS], dynamics), dim=1)


@torch.no_grad()
def child_transfer_inputs(space, embeddings, current, feedback, transfers, model, config):
    """Frozen graph/insertion inputs plus observed loads for full block moves.

    Nominal spatial features are inherited insertion inputs, never real WAIT.
    The final scalar feature is the old, frozen insertion head's output; only
    the new action head learns how to use it and the source-robot context.
    """
    blocks = block_map(current.solution, config, scope=FORMAL_SCOPE_V2)
    nodes = {b.block_id: space.block_nodes[p, b.block_id]
             for p in current.solution.patterns for b in space.children[p]}
    graph = replace(space.graph, block_index=nodes)
    groups = {}
    for i, transfer in enumerate(transfers):
        groups.setdefault((transfer.action.block_id, transfer.action.robot), []).append(i)
    before = current.oriented_state
    old_moves = [sum(arcs) for arcs in before.arc_costs]
    rows = [None] * len(transfers)
    for (block_id, destination), positions in groups.items():
        group = [transfers[i] for i in positions]
        variants = tuple((t.state, t.action) for t in group)
        indices, features = vnext_insertion_inputs(graph, group[0].partial, variants, blocks, config)
        context = embeddings[indices.clamp_min(0)] * (indices >= 0).unsqueeze(-1)
        old_scores = model.insertion_logits(embeddings, indices, features)
        source = group[0].move.key.source_robot_id
        seconds = feedback['block_processing'][block_id]
        loads = feedback['processing']
        projected = list(loads)
        projected[source] -= seconds
        projected[destination] += seconds
        for k, i in enumerate(positions):
            transfer = transfers[i]
            moves = [sum(arcs) for arcs in transfer.state.arc_costs]
            extras = embeddings.new_tensor((seconds / 2500., loads[source] / 2500., loads[destination] / 2500.,
                projected[source] / 2500., projected[destination] / 2500., max(loads) / 2500.,
                max(projected) / 2500., (max(projected) - max(loads)) / 2500.,
                old_moves[source] / 45., old_moves[destination] / 45.,
                (moves[source] - old_moves[source]) / 45., (moves[destination] - old_moves[destination]) / 45.,
                (sum(moves) - sum(old_moves)) / 45., feedback['completion'][source] / 2500.,
                feedback['completion'][destination] / 2500., feedback['block_wait'][block_id] / 2500.))
            normalized = (features[k] - model.insertion_mean) / model.insertion_scale
            rows[i] = torch.cat((context[k].flatten(), embeddings[space.graph.robot_offset + source],
                                 normalized, extras, old_scores[k:k + 1]))
    width = 5 * embeddings.shape[1] + _VNEXT_FEATURE_DIM + 17
    return torch.stack(rows) if rows else embeddings.new_empty((0, width))


class VNextJointAction(NamedTuple):
    assignment_index: int
    state: object
    actions: tuple
    assignment_features: torch.Tensor
    outcome: torch.Tensor
    insertion_features: tuple[torch.Tensor, ...] = ()
    insertion_indices: tuple[torch.Tensor, ...] = ()
    graph: object = None


def child_joint_graph(graph):
    """Same observable dynamic graph for construction, fitting and online search."""
    if graph.node_features.shape[1]==34 and graph.edge_features is not None:return graph
    rows=F.pad(graph.node_features,(0,max(0,32-graph.node_features.shape[1])))[:,:32]
    robots=rows[graph.robot_offset:graph.robot_offset+4]
    cycles=robots[:,26]+robots[:,27]
    completion=robots[:,29]
    observed=completion if bool(completion.max()>0) else cycles
    critical=int(observed.argmax());slack=observed.max()-observed
    context=rows.new_zeros((len(rows),2))
    context[graph.robot_offset:graph.robot_offset+4,0]=F.one_hot(torch.tensor(critical),4)
    context[graph.robot_offset:graph.robot_offset+4,1]=slack
    owned=rows[:graph.robot_offset,20:24]
    context[:graph.robot_offset,0]=owned[:,critical]
    context[:graph.robot_offset,1]=owned@slack
    times=graph.directed_transfer_distances/graph.empty_speed/45.
    source,target=graph.edge_index
    bits=rows[:,25].long().clamp(0,1)
    active=(rows[:,20:24].sum(1)>0)
    actual=((graph.edge_type==6)|(graph.edge_type==7))&active[source]&active[target]
    choice=torch.where(graph.edge_type==7,2*(1-bits[source])+1-bits[target],2*bits[source]+bits[target])
    selected=times.gather(1,choice[:,None]).squeeze(1)*actual
    return replace(graph,node_features=torch.cat((rows,context),1),
        edge_features=torch.cat((times,selected[:,None],actual.float()[:,None]),1))


class ChildJointScorer:
    """One nonlinear existing-head score over the WHOLE action relation set.

    No per-parent scores are averaged. Child/robot/boundary roles interact
    before pooling; full four-route deltas enter the same old insertion MLP.
    The no-op has its own actual current-plan representation and is labelled.
    """
    def __init__(self,model,space,workspace,config):
        self.model,self.space,self.workspace,self.config=model,space,workspace,config
        self.cache={};self.encodings=self.score_batches=self.scored_actions=0
        self.encoding_seconds=self.feature_seconds=self.scoring_seconds=0.

    def encode(self,current,schedule):
        key=current.signature
        if key in self.cache:return self.cache[key]
        clock=time.perf_counter()
        nodes={b.block_id:self.space.block_nodes[p,b.block_id] for p in current.solution.patterns
               for b in self.space.children[p]}
        waits=[sum(op.duration for op in schedule.operations if op.robot_id==r and op.kind.value=='WAIT')
               for r in range(4)] if schedule.feasible else [0.]*4
        graph=build_block_robot_graph((),(),self.config,base_graph=self.space.graph,state=current.state,
            block_nodes=nodes,feedback=dict(completion=schedule.robot_completion if schedule.feasible else [0.]*4,
                                           robot_wait=waits,blocked_pairs=[]))
        graph=child_joint_graph(graph)
        z=self.model.encode_static(graph)
        self.cache[key]=(graph,z,waits);self.encodings+=1;self.encoding_seconds+=time.perf_counter()-clock
        return self.cache[key]

    def inputs(self,current,schedule,candidates):
        graph,z,waits=self.encode(current,schedule)
        clock=time.perf_counter();contexts=[];features=[]
        old_blocks=self.workspace.blocks(current.solution.patterns)
        cycles=self.workspace.cycles(current.state)
        completion=schedule.robot_completion if schedule.feasible else cycles
        total=max(1.,sum(current.state.loads));horizon=max(1.,max(cycles))
        old_directions={b:d for row,bits in zip(current.state.routes,current.directions) for b,d in zip(row,bits)}
        old_patterns={p.parent_id:p for p in current.solution.patterns}
        for candidate in candidates:
            blocks=self.workspace.blocks(candidate.solution.patterns)
            nodes={b.block_id:self.space.block_nodes[p,b.block_id] for p in candidate.solution.patterns
                   for b in self.space.children[p]}
            contexts_i=[];local=[];four_times=[];nominal=[];flow=[0.]*16
            for move in candidate.moves:
                child=blocks[move.block_id];r,k=move.target,move.position
                route=candidate.state.routes[r];bits=candidate.directions[r]
                predecessor=blocks[route[k-1]] if k else None
                successor=blocks[route[k+1]] if k+1<len(route) else None
                b=z[nodes[move.block_id]];destination=z[graph.robot_offset+r]
                source=z[graph.robot_offset+move.source] if move.source>=0 else z.new_zeros(z.shape[1])
                pre=z[nodes[predecessor.block_id]] if predecessor is not None else z.new_zeros(z.shape[1])
                post=z[nodes[successor.block_id]] if successor is not None else z.new_zeros(z.shape[1])
                sign=1.-2.*move.direction
                contexts_i.append(torch.cat((b*(1+destination.tanh()),destination+b*source.tanh(),
                    pre*(1+b.tanh())*sign,post*(1+b.tanh())*sign)))
                before_bit=bits[k-1] if k else 0;after_bit=bits[k+1] if k+1<len(route) else 0
                before_time=sum(self.config.process_time(blocks[v].length) for v in route[:k])+sum(candidate.state.arc_costs[r][:max(0,k)])
                nominal.append((before_time/horizon,(before_time+self.config.process_time(child.length))/horizon,
                                candidate.state.loads[r]/horizon))
                local.append((k/max(1,len(route)-1),move.direction,before_bit,before_bit,after_bit,after_bit,0.,0.))
                times=[]
                for left,right in ((predecessor,child),(child,successor)):
                    times.extend(math.dist(oriented_endpoints(left,a)[1],oriented_endpoints(right,d)[0])/
                        self.config.empty_speed/45. if left is not None and right is not None else 0.
                        for a in (0,1) for d in (0,1))
                four_times.append(times)
                if move.source>=0:flow[move.source*4+r]+=1/max(1,len(candidate.moves))
            if contexts_i:
                contexts.append(torch.stack(contexts_i).mean(0))
                summary=[sum(x[i] for x in local)/len(local) for i in range(8)]
                transition=[sum(x[i] for x in four_times)/len(four_times) for i in range(8)]
                nominal_summary=[sum(x[i] for x in nominal)/len(nominal) for i in range(3)]
            else:
                contexts.append(z[graph.robot_offset:graph.robot_offset+4].flatten())
                summary=[0.]*8;transition=[0.]*8
                nominal_summary=[0.,0.,sum(candidate.state.loads)/4/horizon]
            after=self.workspace.cycles(candidate.state)
            # The original 20 columns remain finite local/nominal summaries;
            # the appended 60 columns specify the complete joint relation.
            base=[*(v/total for v in after),*summary,*([0.]*5),*nominal_summary]
            operators=('noop','relocate_child','swap_children','cycle3','cycle4','mode')
            moved=sum(self.config.process_time(blocks[m.block_id].length) for m in candidate.moves)
            changed=sum(old_patterns[p.parent_id]!=p for p in candidate.solution.patterns)
            sources={m.source for m in candidate.moves if m.source>=0};targets={m.target for m in candidate.moves}
            flips=sum(m.direction!=old_directions.get(m.block_id,m.direction) for m in candidate.moves)
            mask=sum(1<<r for r in sources|targets)
            extra=[*(float(candidate.operator==op) for op in operators),*(v/2500. for v in cycles),
                *(v/2500. for v in candidate.route_delta_s),*(v/2500. for v in completion),
                *((max(completion)-v)/2500. for v in completion),*(v/2500. for v in waits),
                float(schedule.feasible),len(candidate.moves)/max(1,len(blocks)),moved/total,
                len(sources)/4.,len(targets)/4.,flips/max(1,len(candidate.moves)),
                changed/max(1,len(current.solution.patterns)),mask/15.,max(after)/2500.,
                (max(after)-max(cycles))/2500.,*flow,*transition]
            values=base+extra
            if len(values)!=CHILD_JOINT_FEATURE_DIM:raise ValueError(f'joint action feature width {len(values)}')
            features.append(values)
        self.feature_seconds+=time.perf_counter()-clock
        return torch.stack(contexts),z.new_tensor(features)

    def __call__(self,current,schedule,candidates):
        if not candidates:return []
        context,features=self.inputs(current,schedule,candidates)
        clock=time.perf_counter()
        normalized=(features-self.model.insertion_mean)/self.model.insertion_scale
        values=self.model.insertion_head(torch.cat((context,normalized),1)).squeeze(1)
        self.score_batches+=1;self.scored_actions+=len(candidates)
        self.scoring_seconds+=time.perf_counter()-clock
        return values


class BottleneckActionScorer:
    """Batch adapter for the existing actor, with one encoding per search state.

    Current native completion/WAIT is observed input. No candidate NATIVE outcome
    is available here. Future geometric insertions are deterministic actions,
    not measured blocking. All scoring/training callers use these same rows.
    """
    def __init__(self, model, space, workspace, config):
        self.model,self.space,self.workspace,self.config = model,space,workspace,config
        self.context_key = self.context = None
        self.encodings = self.score_batches = self.scored_actions = 0
        self.encoding_seconds = self.feature_seconds = self.scoring_seconds = 0.
        self.static_transition_times = None

    def encode(self, current, schedule):
        if self.context_key == current.signature:return self.context
        clock = time.perf_counter()
        nodes = {b.block_id:self.space.block_nodes[p,b.block_id]
                 for p in current.solution.patterns for b in self.space.children[p]}
        wait = [sum(op.duration for op in schedule.operations
                    if op.robot_id==r and op.kind.value=='WAIT') for r in range(4)]
        feedback = dict(source='observed current NATIVE_PRIORITY schedule; no NATIVE search input',
            completion=list(schedule.robot_completion) if schedule.feasible else [0.]*4,
            robot_wait=wait if schedule.feasible else [0.]*4,blocked_pairs=[])
        graph = build_block_robot_graph((),(),self.config,base_graph=self.space.graph,
            state=current.state,block_nodes=nodes,feedback=feedback)
        if getattr(self.model,'bvns_features',False):
            if self.static_transition_times is None:
                self.static_transition_times = self.space.graph.directed_transfer_distances/self.config.empty_speed/45.
            prefix = self.space.graph.edge_index.shape[1]
            dynamic = directed_transfer_distances(self.space.graph,graph.edge_index[:,prefix:])/self.config.empty_speed/45.
            times = torch.cat((self.static_transition_times,dynamic))
            node_context = graph.node_features.new_zeros((len(graph.node_features),2))
            directions = torch.full((len(graph.node_features),),-1,dtype=torch.long)
            critical = self.workspace.bottleneck(current,schedule)[0]
            completion = schedule.robot_completion if schedule.feasible else self.workspace.cycles(current.state)
            slack = [(max(completion)-v)/2500. for v in completion]
            for r,(route,bits) in enumerate(zip(current.state.routes,current.directions)):
                node_context[graph.robot_offset+r] = node_context.new_tensor((float(r==critical),slack[r]))
                for b,d in zip(route,bits):
                    node_context[nodes[b]] = node_context.new_tensor((float(r==critical),slack[r]))
                    directions[nodes[b]] = d
            source,destination = graph.edge_index
            actual = ((graph.edge_type==6)|(graph.edge_type==7))&(directions[source]>=0)&(directions[destination]>=0)
            a,b = directions[source].clamp_min(0),directions[destination].clamp_min(0)
            choice = torch.where(graph.edge_type==7,2*(1-a)+(1-b),2*a+b)
            selected_time = times.gather(1,choice[:,None]).squeeze(1)*actual
            graph = replace(graph,node_features=torch.cat((graph.node_features,node_context),dim=1),
                edge_features=torch.cat((times,selected_time[:,None],actual.float()[:,None]),dim=1))
        embeddings = self.model.encode_static(graph)
        self.context_key,self.context = current.signature,(graph,embeddings)
        self.encodings += 1;self.encoding_seconds += time.perf_counter()-clock
        return self.context

    def _score(self, current, schedule, descriptions, count):
        _,z = self.encode(current,schedule)
        clock = time.perf_counter()
        groups,rows,assignment_cache = {},[],{}
        for description in descriptions:
            index,before,actions,after,blocks,pending,patterns,owner,metadata = description
            parent = self.space.actions[index].parent_id
            key = before.routes,before.directions,tuple(sorted(pending)),tuple(patterns)
            if key not in assignment_cache:
                ix,features = self.model.assignment_features(self.space,z,before,blocks,set(pending),self.config)
                assignment_cache[key] = {i:features[k] for k,i in enumerate(ix.tolist())}
            if index not in assignment_cache[key]:continue
            record = dict(index=index,before=before,after=after,actions=actions,owner=owner,
                          blocks=blocks,assignment=assignment_cache[key][index],
                          metadata=metadata,pending=pending,
                          inputs=[None]*len(actions),indices=[None]*len(actions))
            row_id = len(rows);rows.append(record)
            state = before
            nodes = {b.block_id:self.space.block_nodes[p,b.block_id]
                     for p in patterns for b in self.space.children[p]}
            graph = replace(self.space.graph,block_index=nodes)
            for child_id,action in enumerate(actions):
                r,k = action.robot,action.position
                routes = list(state.routes);bits = list(state.directions)
                routes[r] = routes[r][:k]+(action.block_id,)+routes[r][k:]
                bits[r] = bits[r][:k]+(action.direction,)+bits[r][k:]
                inserted = self.workspace.state(routes,bits,blocks)
                group_key = state.routes,state.directions,r,tuple(patterns)
                group = groups.setdefault(group_key,dict(before=state,blocks=blocks,graph=graph,variants=[],owners=[]))
                group['variants'].append((inserted,action));group['owners'].append((row_id,child_id))
                state = inserted
        for group in groups.values():
            indices,features = vnext_insertion_inputs(group['graph'],group['before'],
                tuple(group['variants']),group['blocks'],self.config)
            for k,(row_id,child_id) in enumerate(group['owners']):
                inputs = features[k]
                if getattr(self.model,'bvns_features',False):
                    action = group['variants'][k][1]
                    inputs = torch.cat((inputs,self.extra_features(current,schedule,rows[row_id],
                        group['before'],action,group['blocks'],z)))
                rows[row_id]['inputs'][child_id] = inputs
                rows[row_id]['indices'][child_id] = indices[k]
        plans,owners = [],[]
        critical = self.workspace.bottleneck(current,schedule)[0]
        for row in rows:
            state,before = row['after'],row['before']
            moves = z.new_tensor([sum(arcs) for arcs in state.arc_costs])
            expected = row['assignment'][-8:-4]
            if not self.model.imitation_balance:
                expected = expected+(moves-z.new_tensor([sum(arcs) for arcs in before.arc_costs]))/2500.
            lo,hi = [],[]
            # Geometric risk remains potential risk, separate from native WAIT.
            blocks = row['blocks']
            for route in state.routes:
                points = [blocks[b] for b in route]
                lo.append(min((min(b.start[0],b.end[0]) for b in points),default=math.inf))
                hi.append(max((max(b.start[0],b.end[0]) for b in points),default=-math.inf))
            overlap = sum(max(0.,hi[r]+self.config.interference_dx-lo[r+1]) for r in (0,2))/20.
            risk = max((float(x[_VNEXT_FEATURE_DIM-8]+2*x[_VNEXT_FEATURE_DIM-7]+.5*x[_VNEXT_FEATURE_DIM-4])
                        for x in row['inputs']),default=0.)
            nominal = max(self.workspace.cycles(state))/2500.
            outcome = z.new_tensor((float(expected.max()),float(expected.max()-expected.min()),nominal,
                                    (state.travel-before.travel)/45.,overlap,risk))
            outcome = vnext_outcome(self.model,outcome)
            if self.model.feedback_outcomes:
                outcome = torch.cat((outcome[:6],z.new_tensor((0.,0.,self.workspace.cycles(state)[critical]/2500.,0.))))
            plans.append(VNextJointAction(row['index'],state,row['actions'],row['assignment'],outcome,
                tuple(row['inputs']),tuple(row['indices'])))
            owners.append(row['owner'])
        self.feature_seconds += time.perf_counter()-clock
        if not plans:return [0.]*count
        clock = time.perf_counter()
        # graph=None in each plan deliberately reuses z: one batched actor call,
        # with the unchanged assignment/joint/insertion heads and no second GNN.
        values = imitation_joint_scores(self.space,z,self.model,plans)
        owner_index = torch.tensor(owners,dtype=torch.long,device=z.device)
        total = z.new_zeros(count);total.index_add_(0,owner_index,values)
        divisor = torch.bincount(owner_index,minlength=count).clamp_min(1)
        self.scoring_seconds += time.perf_counter()-clock
        self.score_batches += 1;self.scored_actions += count
        return total/divisor

    def extra_features(self, current, schedule, row, before, action, blocks, reference):
        meta = row['metadata'];cycles = self.workspace.cycles(current.state)
        completion = schedule.robot_completion if schedule.feasible else cycles
        critical = self.workspace.bottleneck(current,schedule)[0]
        delta = meta.get('route_delta_s',tuple(b-a for a,b in zip(cycles,self.workspace.cycles(row['after']))))
        transfers = meta.get('transfers',{})
        lengths = sum(x['length_m'] for values in transfers.values() for x in values)
        values = [*(float(meta['operator']==kind) for kind in ('relocate','swap','two_opt','lns')),
            *(x/2500. for x in cycles),*(x/2500. for x in delta),
            *((max(completion)-x)/2500. for x in completion),*(float(r==critical) for r in range(4)),
            len(transfers)/6.,lengths/20.,float(meta.get('pending_count',0))/max(1,len(self.space.parent_ids)),
            float(schedule.feasible)]
        route = before.routes[action.robot];k = action.position
        child = blocks[action.block_id]
        predecessor = blocks[route[k-1]] if k else None
        successor = blocks[route[k]] if k<len(route) else None
        for left,right in ((predecessor,child),(child,successor)):
            values.extend(math.dist(oriented_endpoints(left,i)[1],oriented_endpoints(right,j)[0])/
                          self.config.empty_speed/45. if left is not None and right is not None else 0.
                          for i in (0,1) for j in (0,1))
        return reference.new_tensor(values)

    def __call__(self, current, schedule, candidates):
        descriptions = []
        for owner,candidate in enumerate(candidates):
            blocks = self.workspace.blocks(candidate.solution.patterns)
            patterns = {p.parent_id:p for p in candidate.solution.patterns}
            selected = candidate.parents
            if candidate.operator=='two_opt' and len(selected)>2:selected = (selected[0],selected[-1])
            robot_by_block = {b:r for r,route in enumerate(candidate.state.routes) for b in route}
            for parent in selected:
                pattern = patterns[parent]
                children = self.space.children[pattern]
                target = ParentAssignment(parent,pattern,tuple(robot_by_block[b.block_id] for b in children))
                index = self.space.action_index[target]
                routes,bits = [],[]
                for route,vector in zip(candidate.state.routes,candidate.directions):
                    keep = [k for k,b in enumerate(route) if blocks[b].parent_id!=parent]
                    routes.append(tuple(route[k] for k in keep));bits.append(tuple(vector[k] for k in keep))
                before = self.workspace.state(routes,bits,blocks)
                partial = before;actions = []
                for child in children:
                    r = robot_by_block[child.block_id]
                    final_route = candidate.state.routes[r];position = final_route.index(child.block_id)
                    k = sum(b in partial.routes[r] for b in final_route[:position])
                    direction = candidate.directions[r][position]
                    action = OrientedInsertionAction(child.block_id,r,k,direction);actions.append(action)
                    routes = list(partial.routes);bits = list(partial.directions)
                    routes[r] = routes[r][:k]+(child.block_id,)+routes[r][k:]
                    bits[r] = bits[r][:k]+(direction,)+bits[r][k:]
                    partial = self.workspace.state(routes,bits,blocks)
                descriptions.append((index,before,tuple(actions),candidate.state,blocks,(parent,),
                                     candidate.solution.patterns,owner,dict(operator=candidate.operator,
                                         route_delta_s=candidate.route_delta_s,transfers=candidate.transfers,pending_count=0)))
        return self._score(current,schedule,descriptions,len(candidates))

    def partial_scores(self, current, schedule, proposals):
        descriptions = [(p['index'],p['before'],p['actions'],p['state'],p['blocks'],p['pending'],
                         tuple(sorted(p['patterns'].values(),key=lambda x:x.parent_id)),i,
                         dict(operator='lns',pending_count=max(0,len(p['pending'])-1)))
                        for i,p in enumerate(proposals)]
        return self._score(current,schedule,descriptions,len(proposals))


def coverage_preserving_assignments(space, indices, state, pending):
    """Exact 16-state OR DP, retaining only assignments with a full completion."""
    if not space.four_robot_cover_possible:
        return torch.ones_like(indices, dtype=torch.bool)
    parents = [p for p in space.parent_ids if p in pending]
    masks = space.parent_robot_masks
    prefix = [{0}]
    for parent in parents:
        prefix.append({a | b for a in prefix[-1] for b in masks[parent]})
    suffix = [None] * (len(parents) + 1)
    suffix[-1] = {0}
    for i in range(len(parents) - 1, -1, -1):
        suffix[i] = {a | b for a in suffix[i + 1] for b in masks[parents[i]]}
    remaining = {p: {a | b for a in prefix[i] for b in suffix[i + 1]} for i, p in enumerate(parents)}
    covered = sum(1 << r for r, route in enumerate(state.routes) if route)
    return torch.tensor([any(covered | space.robot_masks[i] | mask == 15
                             for mask in remaining[space.actions[i].parent_id]) for i in indices.tolist()],
                        device=indices.device, dtype=torch.bool)


def imitation_joint_scores(space, embeddings, model, plans, *, graph_cache=None):
    """The original joint actor plus its existing directed insertion head."""
    if not isinstance(plans, dict) and any(plan.graph is not None for plan in plans):
        # Replay the exact per-step graph used to generate the action. Neither
        # a static embedding nor a future candidate's NATIVE label enters replay.
        encoded, values = ({} if graph_cache is None else graph_cache), []
        for plan in plans:
            graph = plan.graph
            if graph is not None and id(graph) not in encoded:
                encoded[id(graph)] = model.encode_static(graph)
            local = encoded[id(graph)] if graph is not None else embeddings
            values.append(imitation_joint_scores(space, local, model, (plan._replace(graph=None),))[0])
        return torch.stack(values)
    inputs = plans if isinstance(plans,dict) else vnext_policy_inputs(space, plans, model)
    coarse = model.joint_scores(space, embeddings, inputs['indices'], inputs['assignment'], inputs['outcomes'])
    fine = model.insertion_logits(embeddings, inputs['insertion_indices'].reshape(-1, 4),
                                 inputs['insertion_features'].reshape(-1, model.insertion_mean.numel())).reshape(-1, 2)
    mask = inputs['insertion_mask']
    return coarse + .65 * (fine * mask).sum(1) / mask.sum(1).clamp_min(1.)


def vnext_policy_inputs(space, plans, model, feedback=None):
    """Compact exact replay rows, without a retained trajectory autograd graph."""
    reference = plans[0].assignment_features
    indices = torch.tensor([p.assignment_index for p in plans], dtype=torch.long, device=reference.device)
    child_indices, child_features, mask = [], [], []
    for plan in plans:
        size = len(plan.actions)
        child_indices.append(torch.stack((*plan.insertion_indices,
            *((torch.full((4,), -1, dtype=torch.long, device=reference.device),) * (2 - size)))))
        child_features.append(torch.stack((*(F.pad(x,(0,model.insertion_mean.numel()-x.numel()))
            if getattr(model,'child_joint',False) else x for x in plan.insertion_features),
            *((reference.new_zeros(model.insertion_mean.numel()),) * (2 - size)))))
        mask.append((1., float(size == 2)))
    return dict(indices=indices, assignment=torch.stack([p.assignment_features for p in plans]),
                outcomes=torch.stack([p.outcome for p in plans]),
                context=model.feedback_context(space, indices, feedback, reference),
                insertion_indices=torch.stack(child_indices), insertion_features=torch.stack(child_features),
                insertion_mask=reference.new_tensor(mask))


def representative_child_indices(variants, *, limit):
    """Spread positions/directions before scoring, with no MOVE/risk preference."""
    groups = {}
    for i, (_, action) in enumerate(variants):
        groups.setdefault((action.robot, action.position, action.direction), []).append(i)
    positions = sorted({key[1] for key in groups})
    if len(positions) > max(1, limit // 2):
        slots = max(1, limit // 2)
        positions = [positions[round(i * (len(positions) - 1) / max(1, slots - 1))] for i in range(slots)]
    chosen = []
    for position in positions:
        for key in sorted(groups):
            if key[1] == position:
                # Keep committed directions when possible; no separate direction pass.
                chosen.append(min(groups[key], key=lambda i: (len(variants[i][1].neighbour_changes), i)))
    return tuple(chosen[:limit])


def feedback_shortlist(space, indices, logits):
    """Twelve feedback-only assignments covering robots, modes and owners."""
    limit = 12
    order = indices[torch.argsort(logits, descending=True, stable=True)].tolist()
    chosen, robots, kinds, parents = [], set(), set(), set()
    def add(index):
        if index not in chosen:
            chosen.append(index)
            action = space.actions[index]
            robots.update(action.robots)
            kinds.add(action.pattern.kind)
            parents.add(action.parent_id)
    if not order:
        return ()
    add(order[0])
    for robot in range(4):
        if robot not in robots:
            index = next((i for i in order if robot in space.actions[i].robots), None)
            if index is not None:
                add(index)
    for kind in (SplitKind.WHOLE, SplitKind.X_SPLIT, SplitKind.Y_SPLIT):
        if kind not in kinds:
            index = next((i for i in order if space.actions[i].pattern.kind is kind), None)
            if index is not None:
                add(index)
    # Retain a same-parent owner alternative as well as cross-parent coverage.
    alternative = next((i for i in order if i not in chosen and any(
        space.actions[i].parent_id == space.actions[j].parent_id
        and space.actions[i].robots != space.actions[j].robots for j in chosen)), None)
    if alternative is not None:
        add(alternative)
    for index in order:
        if len(chosen) >= limit:
            break
        if space.actions[index].parent_id not in parents:
            add(index)
    return tuple(dict.fromkeys((*chosen, *order)))[:limit]


def vnext_value_candidate_indices(space, plans, scores):
    """Top action, same-parent mode/owner alternative, then another parent."""
    order = torch.argsort(scores, descending=True, stable=True).tolist()
    unique = []
    for index in order:
        plan = plans[index]
        if any(space.actions[plan.assignment_index] == space.actions[plans[i].assignment_index]
               and plan.state.routes == plans[i].state.routes
               and plan.state.directions == plans[i].state.directions for i in unique):
            continue
        unique.append(index)
    if not unique:
        return ()
    chosen = unique[:1]
    first = space.actions[plans[chosen[0]].assignment_index]
    second = next((i for i in unique[1:] if space.actions[plans[i].assignment_index].parent_id == first.parent_id
                   and space.actions[plans[i].assignment_index] != first), None)
    if second is not None:
        chosen.append(second)
    third = next((i for i in unique[1:] if space.actions[plans[i].assignment_index].parent_id != first.parent_id), None)
    if third is not None:
        chosen.append(third)
    return tuple((chosen + [i for i in unique if i not in chosen])[:3])


def vnext_joint_actions(space, embeddings, model, state, blocks, nodes, pending, config, *,
                        assignment_indices=None, preserve_prefix=False, feedback=None, prefer_start_recovery=True,
                        fixed_directions=None, conflict_core=False, assignment_targets=None):
    """Rank directed insertions of eight assignments, or twelve with feedback."""

    dynamic_graph = None
    cmax_driven = getattr(model, 'conflict_graph', False)
    if cmax_driven:
        dynamic_graph = build_block_robot_graph((), (), config, base_graph=space.graph,
            state=state, block_nodes=nodes, feedback=feedback)
        cache=getattr(model,'_child_construction_cache',None)
        key=(state.routes,state.directions,tuple(sorted(nodes.items()))) if cache is not None and feedback is None else None
        if key is not None and key in cache:embeddings=cache[key]
        else:
            embeddings = model.encode_static(dynamic_graph)
            if key is not None:cache[key]=embeddings
    indices, features = model.assignment_features(space, embeddings, state, blocks, pending, config)
    balancing = getattr(model, 'imitation_balance', False)
    route_aware = getattr(model, 'route_aware', False)
    load_first = getattr(model, 'load_first_lambda', None)
    if balancing:
        keep = coverage_preserving_assignments(space, indices, state, pending)
        indices, features = indices[keep], features[keep]
        if not len(indices):
            return (), features.new_empty(0)
    rows = model.embed_assignment_rows(space, embeddings, indices, features)
    use_feedback = getattr(model, 'schedule_feedback', False)
    if use_feedback:
        rows = torch.cat((rows, model.feedback_context(space, indices, feedback, rows)), dim=1)
    logits = model.assignment_contribution(rows)
    # The coarse stage uses the workload forecast. Reranking adds the actual
    # change in route MOVE and the spatial risk after committing both children.
    positions = {index: i for i, index in enumerate(indices.tolist())}
    loadfirst_values=None
    if load_first is not None and assignment_indices is None:
        coarse=route_assignment_objectives(space,indices,features,state,blocks,config)
        loadfirst_values=coarse[:,0]+load_first*coarse[:,2]
    # Conflict repair keeps the checkpoint and feature semantics, but must not
    # freeze the original 1% processing band before a joint exchange completes.
    # Exact coverage and the formal mode/owner catalog still apply. Complete
    # plans alone may be pruned against a measured feasible NATIVE Cmax bound.
    shortlist = (feedback_shortlist(space, indices, logits)
                 if conflict_core and assignment_indices is None else
                 shortlist_assignments(space,indices,logits,loadfirst_values=loadfirst_values)
                 if load_first is not None and assignment_indices is None else
                 shortlist_assignments(space,indices,logits,route_objectives=
                    route_assignment_objectives(space,indices,features,state,blocks,config))
                 if route_aware and assignment_indices is None else
                 shortlist_assignments(space, indices, logits, owner_alternatives=True,
                                      processing=features[:, -8:-4]) if balancing and assignment_indices is None else
                 feedback_shortlist(space, indices, logits) if use_feedback and assignment_indices is None else
                 shortlist_assignments(space, indices, logits + features[:, -4:-2] @ model.joint_weights[:2],
                                       owner_alternatives=True) if assignment_indices is None
                 else tuple(index for index in assignment_indices if index in positions))
    if conflict_core and assignment_indices is not None:
        shortlist = tuple(sorted(shortlist, key=lambda i: -float(logits[positions[i]])))
        if not cmax_driven:
            shortlist = shortlist[:12]
    if cmax_driven and conflict_core and assignment_indices is None:
        # Reserve the best legal cut for each (parent, mode kind, owner tuple).
        # No processing band or receiving robot is fixed before the exchange.
        structures = {}
        for index in indices[torch.argsort(logits, descending=True, stable=True)].tolist():
            action = space.actions[index]
            structures.setdefault((action.parent_id, action.pattern.kind, action.robots), index)
        shortlist = tuple(structures.values())
    targeted = tuple(index for parent in pending for index in (assignment_targets or {}).get(parent, ())
                     if index in positions)
    if conflict_core and targeted:
        # Directed Relocate/Swap actions remain available even when their learned
        # logits fall outside the ordinary twelve-assignment shortlist.
        shortlist = tuple(dict.fromkeys((*targeted, *shortlist)))
    before_move = features.new_tensor([sum(arcs) for arcs in state.arc_costs])
    x_low = [min((min(blocks[b].start[0], blocks[b].end[0]) for b in route), default=math.inf)
             for route in state.routes]
    x_high = [max((max(blocks[b].start[0], blocks[b].end[0]) for b in route), default=-math.inf)
              for route in state.routes]
    plans = []
    for index in shortlist:
        assignment = space.actions[index]
        children = space.children[assignment.pattern]
        local_blocks = {**blocks, **{b.block_id: b for b in children}}
        local_nodes = {**nodes, **{b.block_id: space.block_nodes[assignment.pattern, b.block_id] for b in children}}
        graph = replace(space.graph, block_index=local_nodes)
        partials = [(state, (), 0., (), ())]
        lo, hi = x_low.copy(), x_high.copy()
        for child_index, (child, robot) in enumerate(zip(children, assignment.robots)):
            lo[robot] = min(lo[robot], child.start[0], child.end[0])
            hi[robot] = max(hi[robot], child.start[0], child.end[0])
            expanded = []
            for partial, actions, risk, retained_inputs, retained_indices in partials:
                variants = joint_block_candidates(partial, child, assignment.pattern, local_blocks, config,
                                                  robot_id=robot, check_initial_feasibility=False,
                                                  **(dict(insertion_limit=max(8,len(partial.routes[robot])+1),
                                                          prefer_legal_start_recovery=prefer_start_recovery and not fixed_directions) if balancing else {}))
                if preserve_prefix:
                    variants = tuple((after, action) for after, action in variants if not action.neighbour_changes)
                if fixed_directions:
                    variants = tuple((after, action) for after, action in variants
                                     if all(block not in fixed_directions or direction == fixed_directions[block]
                                            for block, _, direction in action.neighbour_changes))
                    # Apply the existing head preference after eliminating
                    # forbidden flips, before learned/structural pruning.
                    if prefer_start_recovery:
                        variants = prefer_joint_legal_starts(variants,local_blocks,config)
                if not variants:
                    continue
                representatives = (representative_child_indices(variants, limit=6 if len(children) == 1 else 4)
                                   if use_feedback else structural_child_indices(variants, limit=12))
                variants = tuple(variants[i] for i in representatives)
                ix, inputs = vnext_insertion_inputs(graph, partial, variants, local_blocks, config)
                risk_by_option = inputs[:, -8] + 2. * inputs[:, -7] + .5 * inputs[:, -4]
                move_delta = inputs.new_tensor([after.travel - partial.travel for after, _ in variants])
                if use_feedback:
                    retained = range(len(variants))
                else:
                    fine = .65 * model.insertion_logits(embeddings, ix, inputs)
                    if not balancing and not cmax_driven:
                        fine = fine - move_delta / 32. - 1.5 * risk_by_option
                    if load_first is not None:
                        processing=features[positions[index],-8:-4]*2500.
                        moves=inputs.new_tensor([[sum(arcs) for arcs in after.arc_costs] for after,_ in variants])
                        values=loadfirst_proxy(processing.expand_as(moves),moves,load_first)
                        retained=loadfirst_near_indices(values,fine,limit=2)
                    elif route_aware:
                        processing=features[positions[index],-8:-4]*2500.
                        moves=inputs.new_tensor([[sum(arcs) for arcs in after.arc_costs] for after,_ in variants])
                        costs=torch.stack(((processing+moves).amax(1),moves.sum(1),
                                           inputs[:,-8],inputs[:,-7],inputs[:,-4]),1)
                        retained=bounded_route_pareto(costs,fine,limit=2)
                    else:
                        keep = 2 if conflict_core or len(children) == 2 and child_index == 0 else 1
                        retained = torch.argsort(fine, descending=True, stable=True)[:keep].tolist()
                for i in retained:
                    after, action = variants[i]
                    expanded.append((after, (*actions, action), max(risk, float(risk_by_option[i])),
                                     (*retained_inputs, inputs[i].detach()), (*retained_indices, ix[i].detach())))
            partials = expanded
        overlap = sum(max(0., hi[r] + config.interference_dx - lo[r + 1]) for r in (0, 2)) / 20.
        assignment_features = features[positions[index]]
        for after, actions, risk, retained_inputs, retained_indices in partials:
            moves = before_move.new_tensor([sum(arcs) for arcs in after.arc_costs])
            expected = assignment_features[-8:-4]
            if not balancing:
                expected = expected + (moves - before_move) / 2500.
            peak = float(expected.max())
            nominal = max(p + m for p, m in zip(after.loads, moves.tolist())) / 2500.
            outcome = moves.new_tensor((peak, peak - float(expected.min()), nominal,
                                        (after.travel - state.travel) / 45., overlap, risk))
            outcome = vnext_outcome(model, outcome)
            plans.append(VNextJointAction(index, after, actions, assignment_features, outcome,
                                          retained_inputs, retained_indices))
    legal = (tuple(range(len(plans))) if balancing and not prefer_start_recovery else
             legal_assignment_starts(plans, blocks, space, config))
    plans = tuple(plans[i] for i in legal)
    if not plans:
        return plans, logits[:0]
    if conflict_core:
        # The existing assignment, joint and directed insertion heads select
        # modes, owners, positions and bits together. Retain alternatives for
        # sampling; do not apply LoadFirst/Pareto or a monotone route proxy.
        scores = imitation_joint_scores(space, embeddings, model, plans)
        order = torch.argsort(scores, descending=True, stable=True).tolist()
        retained, assignments = [], set()
        for i in order:
            if plans[i].assignment_index not in assignments:
                retained.append(i)
                assignments.add(plans[i].assignment_index)
        mandatory, counts = [], {}
        for i in order:
            assignment = plans[i].assignment_index
            if assignment in targeted and counts.get(assignment, 0) < 4:
                mandatory.append(i)
                counts[assignment] = counts.get(assignment, 0) + 1
        retained = tuple(dict.fromkeys((*mandatory, *retained, *order)))
        if not cmax_driven:
            retained = retained[:24]
        return tuple(plans[i]._replace(graph=dynamic_graph) for i in retained), scores[list(retained)]
    if cmax_driven:
        scores = imitation_joint_scores(space, embeddings, model, plans)
        return tuple(plan._replace(graph=dynamic_graph) for plan in plans), scores
    if load_first is not None:
        scores=imitation_joint_scores(space,embeddings,model,plans)
        processing=torch.stack([p.assignment_features[-8:-4]*2500. for p in plans])
        moves=processing.new_tensor([[sum(arcs) for arcs in p.state.arc_costs] for p in plans])
        values=loadfirst_proxy(processing,moves,load_first)
        retained=loadfirst_near_indices(values,scores,limit=16)
        return tuple(plans[i] for i in retained),scores[list(retained)]
    if route_aware:
        scores=imitation_joint_scores(space,embeddings,model,plans)
        costs=[];groups=[]
        for plan in plans:
            processing=plan.assignment_features[-8:-4]*2500.
            moves=processing.new_tensor([sum(arcs) for arcs in plan.state.arc_costs])
            costs.append(torch.stack(((processing+moves).max(),moves.sum(),processing.max()-processing.min(),
                (processing[::2]-processing[1::2]).abs().sum(),plan.outcome[4],plan.outcome[5])))
            action=space.actions[plan.assignment_index]
            groups.append((action.parent_id,action.robots,action.pattern.kind,
                           tuple(a.direction for a in plan.actions)))
        retained=bounded_route_pareto(torch.stack(costs),scores,limit=16,groups=groups)
        return tuple(plans[i] for i in retained),scores[list(retained)]
    if balancing:
        # Apply processing priorities again to the actual surviving insertions.
        # No learned score can resurrect an assignment outside these bands.
        forecast = torch.stack([p.assignment_features[-8:-4] for p in plans])
        peaks = forecast.amax(1)
        tolerance = max(1. / 2500., .01 * float(peaks.min()))
        keep = peaks <= peaks.min() + tolerance
        gaps = (forecast[:, ::2] - forecast[:, 1::2]).abs().sum(1)
        keep &= gaps <= gaps[keep].min() + tolerance
        positions = torch.where(keep)[0].tolist()
        # Stable score ties use actual MOVE and spatial risk last.
        positions.sort(key=lambda i: (plans[i].state.travel, float(plans[i].outcome[-1]), i))
        plans = tuple(plans[i] for i in positions)
        return plans, imitation_joint_scores(space, embeddings, model, plans)
    if use_feedback:
        return plans, model.feedback_scores(space, embeddings, vnext_policy_inputs(space, plans, model, feedback))
    selection = torch.tensor([positions[p.assignment_index] for p in plans], dtype=torch.long)
    scores = logits[selection] + torch.stack([p.outcome for p in plans]) @ model.joint_weights
    return plans, scores


@dataclass(frozen=True)
class _VNextPartialState:
    state: object
    selected: dict
    blocks: dict
    nodes: dict
    pending: frozenset
    score: float = 0.
    actions: tuple = ()
    decisions: tuple = ()
    proxy: float | None = None


def _construct_vnext_joint_beam(parents, model, config, *, space, embeddings, state, selected,
                               deadline, step_observer, decision_observer, beam_width=2):
    """Keep a small diverse global beam, using only the existing GNN scores."""

    started = time.perf_counter()
    fixed_directions = ({b:d for route,bits in zip(state.routes,state.directions) for b,d in zip(route,bits)}
                        if state is not None and getattr(model,'imitation_balance',False) else None)
    space = parent_assignment_space(parents, config) if space is None else space
    if embeddings is None and not getattr(model,'child_joint',False):embeddings=model.encode_static(space.graph)
    selected = {} if selected is None else dict(selected)
    blocks = {b.block_id: b for pattern in selected.values() for b in space.children[pattern]}
    nodes = {b.block_id: space.block_nodes[pattern, b.block_id]
             for pattern in selected.values() for b in space.children[pattern]}
    state = oriented_route_state(((),) * 4, ((),) * 4, blocks, config) if state is None else state
    beam = [_VNextPartialState(state, selected, blocks, nodes, frozenset(space.parent_ids) - selected.keys())]
    load_first=getattr(model,'load_first_lambda',None)
    while any(partial.pending for partial in beam):
        expanded, failures = [], []
        for partial in beam:
            if not partial.pending:
                expanded.append(partial)
                continue
            if deadline is not None and time.perf_counter() >= deadline:
                return JointCompletionResult(None, None, partial.actions, time.perf_counter() - started,
                                             rejection_reason='TIME_LIMIT')
            try:
                plans, scores = vnext_joint_actions(space, embeddings, model, partial.state, partial.blocks,
                                                    partial.nodes, partial.pending, config,
                                                    **(dict(fixed_directions=fixed_directions) if fixed_directions else {}))
                if not plans:
                    raise ValueError('NO_COMPLETE_PARENT_ACTION')
                if not torch.isfinite(scores).all():
                    raise ValueError('NONFINITE_JOINT_SCORES')
            except (ValueError, ArithmeticError) as error:
                failures.append(f'{error}; pending={sorted(partial.pending)}')
                continue
            if step_observer is not None:
                step_observer(partial.state, partial.selected, plans, scores)
            log_probs = scores.log_softmax(0)
            ranked=torch.argsort(scores,descending=True,stable=True).tolist()
            if getattr(model,'child_joint',False):
                choices=[];structures=set()
                for index in ranked:
                    assignment=space.actions[plans[index].assignment_index]
                    structure=(assignment.parent_id,assignment.pattern,assignment.robots)
                    if structure in structures:continue
                    structures.add(structure);choices.append(index)
                    if len(choices)>=4:break
            else:choices=ranked[:2]
            for index in choices:
                plan = plans[index]
                assignment = space.actions[plan.assignment_index]
                children = space.children[assignment.pattern]
                decisions = (*partial.decisions, (assignment, plan.actions, plan.state)) if decision_observer else ()
                expanded.append(_VNextPartialState(
                    plan.state, {**partial.selected, assignment.parent_id: assignment.pattern},
                    {**partial.blocks, **{b.block_id: b for b in children}},
                    {**partial.nodes, **{b.block_id: space.block_nodes[assignment.pattern, b.block_id] for b in children}},
                    partial.pending - {assignment.parent_id}, partial.score + float(log_probs[index]),
                    (*partial.actions, *plan.actions), decisions,
                    float(loadfirst_proxy(plan.assignment_features[-8:-4]*2500.,
                        plan.assignment_features.new_tensor([sum(arcs) for arcs in plan.state.arc_costs]),load_first))
                        if load_first is not None else None))
        if not expanded:
            return JointCompletionResult(None, None, beam[0].actions, time.perf_counter() - started,
                                         rejection_reason=' | '.join(failures))
        beam = [];child_structures=set()
        if load_first is not None:
            # Cumulative learned log probabilities cannot revive a distant-J
            # branch when the two global partial beams are merged.
            minimum=min(p.proxy for p in expanded)
            tolerance=max(1.,.001*abs(minimum))
            expanded=[p for p in expanded if p.proxy<=minimum+tolerance]
        for partial in sorted(expanded, key=lambda p: -p.score):
            if getattr(model,'child_joint',False):
                structure=(tuple(sorted((p.parent_id,p.pattern_id) for p in partial.selected.values())),
                           tuple(tuple(sorted(row)) for row in partial.state.routes))
                if structure in child_structures:continue
                child_structures.add(structure)
            if any(partial.selected == kept.selected and partial.state.routes == kept.state.routes
                   and partial.state.directions == kept.state.directions for kept in beam):
                continue
            beam.append(partial)
            if len(beam) == beam_width:
                break
    completed, failures = [], []
    for partial in beam:
        try:
            if (getattr(model,'load_first_lambda',None) is not None or getattr(model,'route_aware',False) or
                getattr(model,'imitation_balance',False) and space.four_robot_cover_possible) and not all(partial.state.routes):
                raise ValueError('LEGAL_FOUR_ROBOT_COVER_NOT_COMPLETED')
            solution = canonicalize(parents, partial.selected.values(), dict(enumerate(partial.state.routes)),
                                    config, scope=FORMAL_SCOPE_V2)
            if tuple(route.block_ids for route in solution.routes) != partial.state.routes:
                raise ValueError('CANONICALIZATION_CHANGED_DIRECTED_ROUTES')
        except (ValueError, ArithmeticError) as error:
            failures.append(str(error))
            continue
        completed.append(JointCompletionResult(solution, partial.state.directions, partial.actions,
                                               time.perf_counter() - started, oriented_state=partial.state))
        if decision_observer is not None and len(completed) == 1:
            for decision in partial.decisions:
                decision_observer(*decision)
    if not completed:
        return JointCompletionResult(None, None, beam[0].actions, time.perf_counter() - started,
                                     rejection_reason=' | '.join(failures))
    return replace(completed[0], candidates=tuple(completed), inference_seconds=time.perf_counter() - started)


def _construct_vnext_joint(parents, model, config, *, space, embeddings, state, selected, rng,
                          deadline, step_observer, decision_observer, beam_width=1,
                          feedback=None, policy_observer=None):

    if beam_width in (2,4):
        if rng is not None:
            raise ValueError('width-two joint construction is deterministic; rng must be None')
        return _construct_vnext_joint_beam(parents, model, config, space=space, embeddings=embeddings,
                                           state=state, selected=selected, deadline=deadline,
                                           step_observer=step_observer, decision_observer=decision_observer,
                                           beam_width=beam_width)
    started = time.perf_counter()
    preserve_prefix = getattr(model, 'schedule_feedback', False) and state is not None
    fixed_directions = ({b:d for route,bits in zip(state.routes,state.directions) for b,d in zip(route,bits)}
                        if state is not None and getattr(model,'imitation_balance',False) else None)
    space = parent_assignment_space(parents, config) if space is None else space
    if embeddings is None and not getattr(model,'child_joint',False):embeddings=model.encode_static(space.graph)
    selected = {} if selected is None else dict(selected)
    blocks = {b.block_id: b for pattern in selected.values() for b in space.children[pattern]}
    nodes = {b.block_id: space.block_nodes[pattern, b.block_id]
             for pattern in selected.values() for b in space.children[pattern]}
    pending = set(space.parent_ids) - selected.keys()
    actions = []
    empty = ((),) * 4
    state = oriented_route_state(empty, empty, blocks, config) if state is None else state
    while pending:
        if deadline is not None and time.perf_counter() >= deadline:
            return JointCompletionResult(None, None, tuple(actions), time.perf_counter() - started,
                                         rejection_reason='TIME_LIMIT')
        options = dict(feedback=feedback, preserve_prefix=preserve_prefix) if getattr(model, 'schedule_feedback', False) else {}
        if fixed_directions:
            options['fixed_directions'] = fixed_directions
        plans, scores = vnext_joint_actions(space, embeddings, model, state, blocks, nodes, pending, config, **options)
        if not plans:
            return JointCompletionResult(None, None, tuple(actions), time.perf_counter() - started,
                                         rejection_reason='NO_COMPLETE_PARENT_ACTION')
        if not torch.isfinite(scores).all():
            raise ArithmeticError('NONFINITE_JOINT_SCORES')
        if step_observer is not None:
            step_observer(state, selected, plans, scores)
        best = int(scores.argmax())
        if getattr(model, 'cmax_value_head', None) is not None:
            keep = vnext_value_candidate_indices(space, plans, scores)
            inputs = model.cmax_value_inputs(space, embeddings, state, pending,
                                              tuple(plans[i] for i in keep), scores[list(keep)])
            best = keep[int(model.cmax_values(inputs).argmax())]
        if rng is not None and getattr(model, 'schedule_feedback', False):
            best = rng.choices(range(len(plans)), weights=scores.softmax(0).tolist())[0]
        elif rng is not None and len(plans) > 1 and rng.random() < .25:
            top = torch.argsort(scores, descending=True, stable=True)[:3]
            best = rng.choices(top.tolist(), weights=(scores[top] / .6).softmax(0).tolist())[0]
        if policy_observer is not None:
            policy_observer(vnext_policy_inputs(space, plans, model, feedback), best)
        plan = plans[best]
        assignment = space.actions[plan.assignment_index]
        state = plan.state
        for block in space.children[assignment.pattern]:
            blocks[block.block_id] = block
            nodes[block.block_id] = space.block_nodes[assignment.pattern, block.block_id]
        actions.extend(plan.actions)
        selected[assignment.parent_id] = assignment.pattern
        pending.remove(assignment.parent_id)
        if decision_observer is not None:
            decision_observer(assignment, plan.actions, state)
    solution = canonicalize(parents, selected.values(), dict(enumerate(state.routes)), config, scope=FORMAL_SCOPE_V2)
    if (getattr(model,'load_first_lambda',None) is not None or getattr(model,'route_aware',False) or
        getattr(model,'imitation_balance',False) and space.four_robot_cover_possible) and not all(state.routes):
        return JointCompletionResult(None,None,tuple(actions),time.perf_counter()-started,
                                     rejection_reason='LEGAL_FOUR_ROBOT_COVER_NOT_COMPLETED')
    if tuple(route.block_ids for route in solution.routes) != state.routes:
        return JointCompletionResult(None, None, tuple(actions), time.perf_counter() - started,
                                     rejection_reason='CANONICALIZATION_CHANGED_DIRECTED_ROUTES')
    return JointCompletionResult(solution, state.directions, tuple(actions), time.perf_counter() - started,
                                 oriented_state=state)


@torch.no_grad()
def construct_vnext_gnn(parents, model, config, *, decision_observer=None, space=None, embeddings=None,
                        state=None, selected=None, rng=None, deadline=None, step_observer=None, beam_width=1,
                        feedback=None, policy_observer=None):
    """Construct greedily or return a diverse beam; ChildJoint also permits four."""

    if getattr(model,'load_first_lambda',None) is not None or getattr(model,'route_aware',False):
        space=parent_assignment_space(parents,config) if space is None else space
        if not space.four_robot_cover_possible:
            return JointCompletionResult(None,None,(),0.,rejection_reason='NO_LEGAL_FOUR_ROBOT_COVER')

    if beam_width not in (1, 2, 4) or beam_width==4 and not getattr(model,'child_joint',False):
        raise ValueError('supported joint beam widths are 1, 2 and ChildJoint 4')
    if getattr(model, 'cmax_value_head', None) is not None and (beam_width != 1 or rng is not None):
        raise ValueError('Cmax value construction uses deterministic width one')
    if getattr(model, 'joint_weights', None) is not None:
        return _construct_vnext_joint(parents, model, config, space=space, embeddings=embeddings, state=state,
                                      selected=selected, rng=rng, deadline=deadline, step_observer=step_observer,
                                      decision_observer=decision_observer, beam_width=beam_width,
                                      feedback=feedback, policy_observer=policy_observer)
    if beam_width != 1:
        raise ValueError('width-two construction requires the joint VNext scoring model')
    started = time.perf_counter()
    space = parent_assignment_space(parents, config)
    embeddings = model.encode_static(space.graph)
    blocks, nodes, selected, actions = {}, {}, [], []
    state = oriented_route_state(((),) * 4, ((),) * 4, blocks, config)
    pending = set(space.parent_ids)
    while pending:
        indices, logits = model.assignment_logits(space, embeddings, state, blocks, pending, config)
        if not len(indices):
            return JointCompletionResult(None, None, tuple(actions), time.perf_counter() - started,
                                         rejection_reason='NO_LEGAL_ASSIGNMENT')
        assignment = space.actions[int(indices[logits.argmax()])]
        children = space.children[assignment.pattern]
        local_blocks = {**blocks, **{b.block_id: b for b in children}}
        local_nodes = {**nodes, **{b.block_id: space.block_nodes[assignment.pattern, b.block_id] for b in children}}
        graph = replace(space.graph, block_index=local_nodes)
        after, inserted = state, []
        for child, robot in zip(children, assignment.robots):
            variants = joint_block_candidates(after, child, assignment.pattern, local_blocks, config,
                                              robot_id=robot, check_initial_feasibility=False)
            if not variants:
                return JointCompletionResult(None, None, tuple(actions), time.perf_counter() - started,
                                             rejection_reason='NO_COMPLETE_PARENT_ACTION')
            ix, features = vnext_insertion_inputs(graph, after, variants, local_blocks, config)
            after, action = variants[int(model.insertion_logits(embeddings, ix, features).argmax())]
            inserted.append(action)
        if decision_observer is not None:
            decision_observer(assignment, tuple(inserted), after)
        state, blocks, nodes = after, local_blocks, local_nodes
        selected.append(assignment.pattern)
        actions.extend(inserted)
        pending.remove(assignment.parent_id)
    solution = canonicalize(parents, selected, dict(enumerate(state.routes)), config, scope=FORMAL_SCOPE_V2)
    return JointCompletionResult(solution, state.directions, tuple(actions), time.perf_counter() - started,
                                 oriented_state=state)


def gnn_parent_orders(space,state,pending,selected,model,config,*,proposal_graph_mode='native'):
    """Reuse the existing parent head on inference-available task graphs.

    Retained parents use their committed modes; uncommitted parents use the
    catalog default, never a future teacher mode. The full action pool still
    considers every legal mode. One set of GAT weights serves both graphs.
    """
    _,blocks,patterns=complete_parent_view(space,selected)
    key=tuple(patterns.values())
    cached=space.get('parent_proposal_graph')
    if cached is None or cached[0]!=key:
        graph=build_block_robot_graph(tuple(sorted(blocks.values(),key=lambda b:b.block_id)),key,config,
                                     include_parent_edges=True)
        space['parent_proposal_graph']=(key,graph)
    else:graph=cached[1]
    ids,features=joint_parent_inputs(state,pending,blocks,patterns,config,
        include_opportunities=getattr(model,'opportunity_features',False),filter_legal_parents=False)
    if proposal_graph_mode=='native':
        embeddings=model.contextualize_state(graph,model.encode_static(graph),state.routes,state.directions)
        logits=model.parent_logits(graph,embeddings,ids,features)
    elif proposal_graph_mode in ('catalog_mean','catalog_max'):
        view,_,_=complete_parent_view(space,selected)
        embeddings=model.contextualize_state(view,model.encode_static(space['graph']),state.routes,state.directions)
        if proposal_graph_mode=='catalog_mean':
            logits=model.parent_logits(space['graph'],embeddings,ids,features)
        else:
            contexts=[];dynamic=[];owners=[]
            total=max(1.,sum(config.process_time(b.length) for b in blocks.values()))
            moves=[sum(arcs) for arcs in state.arc_costs]
            for index,parent in enumerate(ids):
                for pattern in space['catalog'][parent]:
                    children=space['options'][pattern]
                    context=embeddings[[space['indices'][pattern,b.block_id] for b in children]].mean(0)
                    row=features[index].clone()
                    robots=((0 if pattern.rail is Rail.UPPER else 2),) if pattern.kind is SplitKind.X_SPLIT else _eligible_robots(children[0],config)
                    row[8]=sum(config.process_time(b.length) for b in children)/total
                    row[9]=min(state.loads[r]+moves[r] for r in robots)/total
                    row[11]=len(children)/2
                    contexts.append(context);dynamic.append(row);owners.append(index)
            values=model.parent_head(torch.cat((torch.stack(contexts),model.scale_inputs(torch.stack(dynamic),'parent')),1)).squeeze(1)
            logits=torch.stack([values[[i for i,p in enumerate(owners) if p==index]].max() for index in range(len(ids))])
    else:raise ValueError('unknown proposal graph representation')
    if not torch.isfinite(logits).all():raise ValueError('NONFINITE_PARENT_PROPOSAL_LOGITS')
    gnn=tuple(ids[i] for i in sorted(range(len(ids)),key=lambda i:(-float(logits[i]),ids[i])))
    mrv=tuple(sorted(pending,key=lambda p:(space['flexibility'][p],-space['original_processing'][p],p)))
    lpt=tuple(sorted(pending,key=lambda p:(-space['original_processing'][p],space['flexibility'][p],p)))
    return dict(gnn=gnn,mrv=mrv,lpt=lpt)


def compact_parent_ids(space,pending,*,parent_limit=4,strategy=None,orders=None):
    """Legacy MRV/LPT selection or a measured existing-head ranking."""
    if strategy is not None:
        if parent_limit not in (4,6,8,12,16):raise ValueError('ranked parent limit must be 4,6,8,12 or 16')
        if strategy not in ('gnn','mrv','lpt','gnn_mrv_lpt'):raise ValueError('unknown parent proposal strategy')
        if strategy!='gnn_mrv_lpt':return tuple(orders[strategy][:parent_limit])
        chosen=list(orders['gnn'][:max(0,parent_limit-2)])
        for name in ('mrv','lpt'):
            extra=next((p for p in orders[name] if p not in chosen),None)
            if extra is not None:chosen.append(extra)
        for p in orders['gnn']:
            if len(chosen)>=min(parent_limit,len(pending)):break
            if p not in chosen:chosen.append(p)
        return tuple(chosen[:parent_limit])
    if parent_limit not in (4,6):raise ValueError('compact parent limit must be 4 or 6')
    count=parent_limit//2
    scarce=sorted(pending,key=lambda p:(space['flexibility'][p],-space['original_processing'][p],p))[:count]
    long=sorted(pending,key=lambda p:(-space['original_processing'][p],space['flexibility'][p],p))[:count]
    return tuple(dict.fromkeys(scarce+long))


def remaining_eligible_workload(space,pending):
    """Category-averaged remaining eligibility shares, not a load lower bound."""
    pending=tuple(sorted(pending))
    work=[sum(space['remaining_parent_workload'][p][r] for p in pending) for r in range(4)]
    total=sum(work)
    return torch.tensor([w/total if total else 0. for w in work],dtype=torch.float32)


def complete_parent_view(space, selected):
    patterns={p.parent_id:selected.get(p.parent_id,space['catalog'][p.parent_id][0]) for p in space['parents']}
    blocks={b.block_id:b for p in patterns.values() for b in space['options'][p]}
    index={b.block_id:space['indices'][p,b.block_id] for p in patterns.values() for b in space['options'][p]}
    return replace(space['graph'],block_index=index),blocks,patterns


def structural_child_indices(variants, *, limit):
    """Bounded weight-independent representatives of robot, direction and position.

    Preserve the cheapest exact neighbour configuration for each position and
    direction, then round-robin robots/directions before filling by travel.
    No teacher action or old policy logit participates in this selection.
    """
    order=sorted(range(len(variants)),key=lambda i:(variants[i][0].travel,i))
    groups={}
    for i in order:
        a=variants[i][1]
        groups.setdefault((a.robot,a.direction),[]).append(i)
    chosen=[]
    for depth in range(limit):
        for key in sorted(groups):
            values=groups[key]
            # Distinct insertion positions before further neighbour variants.
            positions={};rest=[]
            for i in values:
                position=variants[i][1].position
                if position not in positions:positions[position]=i
                else:rest.append(i)
            spread=list(positions.values())+rest
            if depth<len(spread):chosen.append(spread[depth])
            if len(chosen)>=limit:return tuple(chosen)
    return tuple(chosen)


def complete_parent_candidates(space,state,pending,selected,config,*,first_limit=16,second_limit=8,
                               parent_limit=None,include_remaining_workload=False,candidate_parent_ids=None,
                               remaining_after_parent=False):
    """Every unassigned parent/mode gets complete bounded sequential proposals.

    WHOLE exposes its bounded insertion pool. Split branches retain at most
    first_limit*second_limit actions, never the full child Cartesian product.
    """
    plans=[]
    parents=(tuple(candidate_parent_ids) if candidate_parent_ids is not None else sorted(pending)
             if parent_limit is None else compact_parent_ids(space,pending,parent_limit=parent_limit))
    if not set(parents)<=set(pending):raise ValueError('candidate parent is not pending')
    remaining=remaining_eligible_workload(space,pending) if include_remaining_workload and not remaining_after_parent else None
    for parent in parents:
        if include_remaining_workload and remaining_after_parent:
            remaining=remaining_eligible_workload(space,set(pending)-{parent})
        for pattern in space['catalog'][parent]:
            graph,blocks,patterns=complete_parent_view(space,dict(selected,**{parent:pattern}))
            children=space['options'][pattern]
            scale=max(1.,sum(config.process_time(b.length) for b in blocks.values()))
            moves=[sum(a) for a in state.arc_costs]
            legal=_eligible_robots(children[0],config)
            pf=torch.tensor([*(p/scale for p in state.loads),*(v/scale for v in moves),
                sum(config.process_time(b.length) for b in children)/scale,
                min(state.loads[r]+moves[r] for r in legal)/scale,len(pending)/len(patterns),len(children)/2,
                *([0.]*8)],dtype=torch.float32)
            branches=[(state,(),(),())]
            for child_no,child in enumerate(children):
                following=[]
                for partial,actions,indices,features in branches:
                    variants=joint_block_candidates(partial,child,pattern,blocks,config,insertion_limit=8)
                    keep=(range(len(variants)) if len(children)==1 and parent_limit is None else
                          structural_child_indices(variants,limit=first_limit if child_no==0 else second_limit))
                    kept=tuple(variants[i] for i in keep)
                    if not kept:continue
                    ix,fs=joint_candidate_inputs(graph,partial,kept,blocks,config)
                    fs=torch.cat((fs,torch.zeros(len(fs),8)),1)
                    for i,(after,action) in enumerate(kept):
                        following.append((after,actions+(action,),indices+(ix[i],),features+(fs[i],)))
                branches=following
            lengths=[b.length for b in children];processing=[config.process_time(v) for v in lengths]
            mode=torch.tensor([float(pattern.kind is SplitKind.WHOLE),float(pattern.kind is SplitKind.Y_SPLIT),
                float(pattern.kind is SplitKind.X_SPLIT),float(pattern.mandatory),pattern.t if pattern.t is not None else .5,
                float(pattern.rail is Rail.UPPER),float(pattern.rail is Rail.LOWER),len(children)/2,
                min(lengths)/sum(lengths),max(lengths)/sum(lengths),min(processing)/2500,max(processing)/2500])
            mode_plans=[]
            for after,actions,indices,features in branches:
                plan=dict(parent_id=parent,pattern=pattern,state=after,actions=actions,
                    child_indices=torch.stack(indices),child_features=torch.stack(features),parent_features=pf,mode_features=mode)
                if remaining is not None:plan['remaining_eligible_workload']=remaining
                mode_plans.append(plan)
            if mode_plans:
                # Geometry-dependent final features use this mode's native blocks.
                after_rows=parent_action_inputs(graph,state,mode_plans,blocks,config)['after_features']
                for plan,row in zip(mode_plans,after_rows):plan['after_features']=row
                plans.extend(mode_plans)
    return tuple(plans)


def reflected_start_parent_orders(space, state, pending, selected, model, config):
    """Score an empty prefix in equivalent coordinates with the same parent head."""

    _, blocks, patterns = complete_parent_view(space, selected)
    if any(state.routes):
        raise ValueError('reflected startup ranking requires empty routes')
    graph = space['parent_proposal_graph'][1]
    ids, features = joint_parent_inputs(state, pending, blocks, patterns, config,
        include_opportunities=model.opportunity_features, filter_legal_parents=False)
    orders = []
    for flip_x, flip_y in ((True, False), (False, True), (True, True)):
        robots = [r ^ int(flip_x) ^ (2 * int(flip_y)) for r in range(4)]
        rows = graph.node_features.clone()
        welds = rows[:graph.robot_offset]
        if flip_x:
            welds[:, [2, 4, 6]] = sum(config.workspace_x) / 20 - welds[:, [2, 4, 6]]
            welds[:, [8, 11]] *= -1
        if flip_y:
            welds[:, [3, 5, 7]] = sum(config.workspace_y) / 12 - welds[:, [3, 5, 7]]
            welds[:, [9, 12]] *= -1
        welds[:, 14:18] = welds[:, [14 + r for r in robots]]
        nodes = torch.arange(len(rows))
        nodes[graph.robot_offset:] = graph.robot_offset + torch.tensor(robots)
        reflected = replace(graph, node_features=rows, edge_index=nodes[graph.edge_index])
        columns = list(range(features.shape[1]))
        for start in (0, 4, *range(12, len(columns), 4)):
            columns[start:start + 4] = [start + r for r in robots]
        embeddings = model.contextualize_state(reflected, model.encode_static(reflected), state.routes, state.directions)
        logits = model.parent_logits(reflected, embeddings, ids, features[:, columns]).tolist()
        orders.append(tuple(p for _, p in sorted(zip((-value for value in logits), ids))))
    return tuple(orders)


def route_distance_parent_orders(space, state, selected, gnn_order, config, *, gaps):
    """Rank pending parents by distance from the current directed route for each robot."""
    from mrta_reference.geometry import oriented_endpoints

    _, blocks, patterns = complete_parent_view(space, selected)
    routes = tuple(tuple(oriented_endpoints(blocks[b], d) for b, d in zip(route, directions))
                   for route, directions in zip(state.routes, state.directions))
    distances = [{} for _ in routes]
    for parent in gnn_order:
        pattern = patterns[parent]
        for child in space['options'][pattern]:
            for robot in _eligible_robots(child, config):
                if not has_joint_block_candidate(state, child, pattern, blocks, config, robot_id=robot):
                    continue
                route = routes[robot]
                ends = child.start, child.end
                if route:
                    distance = min(math.dist(route[-1][1], point) for point in ends)
                    if gaps:
                        distance = min(distance, *(math.dist(point, route[0][0]) for point in ends))
                        for position in bounded_insertion_positions(len(route), 8)[1:-1]:
                            before, after = route[position - 1][1], route[position][0]
                            detour = min(math.dist(before, a) + math.dist(b, after) for a, b in (ends, ends[::-1]))
                            distance = min(distance, detour - math.dist(before, after))
                else:
                    boundary = config.workspace_x[robot % 2]
                    distance = min(abs(point[0] - boundary) for point in ends)
                distances[robot][parent] = min(distance, distances[robot].get(parent, math.inf))
    return tuple(tuple(sorted((p for p in gnn_order if p in costs), key=costs.__getitem__)) for costs in distances)


def supplement_parent_ids(gnn_order, supplemental_orders, limit):
    chosen = list(gnn_order[:limit // 2])
    selected = set(chosen)
    rankings = [iter(order) for order in supplemental_orders]
    while len(chosen) < limit and rankings:
        for ranking in rankings.copy():
            parent = next((p for p in ranking if p not in selected), None)
            if parent is None:
                rankings.remove(ranking)
                continue
            chosen.append(parent)
            selected.add(parent)
            if len(chosen) == limit:
                break
    return tuple((chosen + [p for p in gnn_order if p not in selected])[:limit])


def route_progress_supplements(space, state, pending, selected, model, config, gnn_order):
    """Use one parent head and geometric supplements for the current route stage."""
    route_lengths = tuple(map(len, state.routes))
    if not any(route_lengths):
        return reflected_start_parent_orders(space, state, pending, selected, model, config)
    if min(route_lengths) < 3:
        shortest = sorted(range(4), key=lambda r: (route_lengths[r], r))[:2]
        ends = route_distance_parent_orders(space, state, selected, gnn_order, config, gaps=False)
        return tuple(ends[r] for r in shortest)
    if 3 * len(pending) <= len(space['parents']):
        return route_distance_parent_orders(space, state, selected, gnn_order, config, gaps=True)
    ends = route_distance_parent_orders(space, state, selected, gnn_order, config, gaps=False)
    whole = tuple(p for p in gnn_order if space['catalog'][p][0].kind is SplitKind.WHOLE)
    return (*ends, whole)


def route_progress_complete_candidates(space, state, pending, selected, model, config, *,
                                       parent_limit=16, first_limit=16, second_limit=8):
    """Generate exactly the measured whole-parent pool, with the full bounded WHOLE variants."""
    order = gnn_parent_orders(space, state, pending, selected, model, config)['gnn']
    supplements = route_progress_supplements(space, state, pending, selected, model, config, order)
    ids = supplement_parent_ids(order, supplements, parent_limit)
    return complete_parent_candidates(space, state, pending, selected, config,
        first_limit=first_limit, second_limit=second_limit, candidate_parent_ids=ids,
        include_remaining_workload=True, remaining_after_parent=True)


def complete_parent_inputs(plans):
    """Collate exactly the same complete-action pool for training and decoding."""
    n=len(plans);dim=plans[0]['child_features'].shape[1]
    indices=torch.full((n,2,4),-1,dtype=torch.long);features=torch.zeros(n,2,dim);mask=torch.zeros(n,2)
    for i,p in enumerate(plans):
        k=len(p['actions']);indices[i,:k]=p['child_indices'];features[i,:k]=p['child_features'];mask[i,:k]=1
    result=dict(parent_ids=tuple(p['parent_id'] for p in plans),
        parent_features=torch.stack([p['parent_features'] for p in plans]),child_indices=indices,
        child_features=features,child_mask=mask,after_features=torch.stack([p['after_features'] for p in plans]),
        mode_features=torch.stack([p['mode_features'] for p in plans]))
    if 'remaining_eligible_workload' in plans[0]:
        result['remaining_eligible_workload']=torch.stack([p['remaining_eligible_workload'] for p in plans])
    return result


def construct_complete_parent_gnn(parents,model,config,*,seed=None,space=None,state=None,selected=None,
                                  pending=None,observer=None,forced_plan=None,parent_limit=None,
                                  parent_strategy=None,proposal_graph_mode='native',remaining_after_parent=False,
                                  first_limit=None,second_limit=None):
    """Empty routes -> joint actions -> complete solution, with no other solver."""
    started=time.perf_counter();actions=[]
    stored_parent_limit = getattr(model, 'compact_parent_limit', None)
    if parent_limit is None:
        parent_limit = stored_parent_limit
    # The saved 16-parent branch uses the measured route-progress pool.
    if parent_strategy is None and stored_parent_limit == 16:
        parent_strategy = 'route_progress'
    if first_limit is None:
        first_limit = 16 if parent_strategy == 'route_progress' else 8
    if second_limit is None:
        second_limit = 8 if parent_strategy == 'route_progress' else 4
    compact=parent_limit is not None
    space=complete_parent_space(parents,config,compact=compact) if space is None else space
    selected={} if selected is None else dict(selected)
    pending={p.parent_id for p in parents}-set(selected) if pending is None else set(pending)
    _,blocks,_=complete_parent_view(space,selected)
    state=oriented_route_state(((),)*4,((),)*4,blocks,config) if state is None else state
    generator=None if seed is None else torch.Generator().manual_seed(seed)
    model.eval()
    with torch.inference_mode():
        embeddings=model.encode_static(space['graph'])
        while pending:
            options=dict(first_limit=first_limit,second_limit=second_limit,parent_limit=parent_limit,
                         include_remaining_workload=True,remaining_after_parent=remaining_after_parent) if compact else {}
            if parent_strategy == 'route_progress':
                plans = route_progress_complete_candidates(space, state, pending, selected, model, config,
                    parent_limit=parent_limit, first_limit=first_limit, second_limit=second_limit)
            elif parent_strategy is not None:
                orders=gnn_parent_orders(space,state,pending,selected,model,config,proposal_graph_mode=proposal_graph_mode)
                options['candidate_parent_ids']=compact_parent_ids(space,pending,parent_limit=parent_limit,
                    strategy=parent_strategy,orders=orders)
                plans=complete_parent_candidates(space,state,pending,selected,config,**options)
            else:
                plans=complete_parent_candidates(space,state,pending,selected,config,**options)
            if not plans:return JointCompletionResult(None,None,tuple(actions),time.perf_counter()-started,'NO_COMPLETE_PARENT_ACTION',state)
            context=model.contextualize_state(complete_parent_view(space,selected)[0],embeddings,state.routes,state.directions)
            scores=model.parent_action_scores(space['graph'],context,complete_parent_inputs(plans))
            if not torch.isfinite(scores).all():raise ValueError('NONFINITE_COMPLETE_PARENT_SCORE')
            index=int(scores.argmax()) if generator is None else int(torch.multinomial(torch.softmax(scores,0),1,generator=generator))
            best=plans[index] if forced_plan is None else forced_plan
            if forced_plan is not None:
                match=[p for p in plans if p['pattern']==best['pattern'] and tuple(map(joint_action_key,p['actions']))==tuple(map(joint_action_key,best['actions']))]
                if len(match)!=1:raise ValueError('forced complete action is outside inference pool')
                best=match[0];forced_plan=None
            if observer is not None:observer(space,state,tuple(sorted(pending)),dict(selected),plans,best)
            state=best['state'];selected[best['parent_id']]=best['pattern'];pending.remove(best['parent_id']);actions.extend(best['actions'])
        solution=canonicalize(space['parents'],tuple(selected[p.parent_id] for p in space['parents']),
            tuple(Route(r,state.routes[r]) for r in range(4)),config,scope=FORMAL_SCOPE_V2)
        if tuple(r.block_ids for r in solution.routes)!=state.routes:
            raise ValueError('complete joint action unexpectedly changed under canonicalization')
        return JointCompletionResult(solution,state.directions,tuple(actions),time.perf_counter()-started,oriented_state=state)




def _home(robot: int, config: ScientificConfig) -> tuple[float, float]:
    return (
        config.workspace_x[0] if robot in (0, 2) else config.workspace_x[1],
        config.by[1] if robot < 2 else config.by[0],
    )


def dynamic_features(
    block: WeldingBlock,
    assigned: Sequence[Sequence[str]],
    blocks: Mapping[str, WeldingBlock],
    config: ScientificConfig,
    step: int,
    total_steps: int,
) -> torch.Tensor:
    total_process = max(
        1.0, sum(config.process_time(item.length) for item in blocks.values())
    )
    loads = [
        sum(config.process_time(blocks[block_id].length) for block_id in route)
        for route in assigned
    ]
    rail_loads = (loads[0] + loads[1], loads[2] + loads[3])
    mx = (block.start[0] + block.end[0]) / 2.0
    rows: list[list[float]] = []
    for robot in range(4):
        route = assigned[robot]
        last = (
            _home(robot, config)
            if not route
            else (
                (blocks[route[-1]].start[0] + blocks[route[-1]].end[0]) / 2.0,
                (blocks[route[-1]].start[1] + blocks[route[-1]].end[1]) / 2.0,
            )
        )
        xs = [
            value
            for block_id in route
            for value in (blocks[block_id].start[0], blocks[block_id].end[0])
        ]
        rail = 0 if robot < 2 else 1
        partner = robot + 1 if robot % 2 == 0 else robot - 1
        side_distance = mx / 20.0 if robot % 2 == 0 else (20.0 - mx) / 20.0
        rows.append(
            [
                loads[robot] / total_process,
                len(route) / max(1, total_steps),
                rail_loads[rail] / total_process,
                (rail_loads[0] - rail_loads[1]) / total_process,
                loads[partner] / total_process,
                last[0] / 20.0,
                last[1] / 12.0,
                (min(xs) if xs else last[0]) / 20.0,
                (max(xs) if xs else last[0]) / 20.0,
                math.dist(last, (mx, (block.start[1] + block.end[1]) / 2.0)) / 24.0,
                (loads[robot] + config.process_time(block.length)) / total_process,
                side_distance,
                step / max(1, total_steps - 1),
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


def rule_assignment(
    blocks: Sequence[WeldingBlock], config: ScientificConfig
) -> tuple[tuple[str, int], ...]:
    """One deterministic WAG-style rail balance plus spatial boundary assignment."""
    rail_groups: list[list[WeldingBlock]] = [[], []]
    flexible: list[WeldingBlock] = []
    for block in blocks:
        eligible = _eligible_robots(block, config)
        upper = any(robot < 2 for robot in eligible)
        lower = any(robot >= 2 for robot in eligible)
        if upper and lower:
            flexible.append(block)
        else:
            rail_groups[0 if upper else 1].append(block)
    rail_loads = [
        sum(config.process_time(block.length) for block in group)
        for group in rail_groups
    ]
    for block in sorted(
        flexible,
        key=lambda item: (-config.process_time(item.length), item.block_id),
    ):
        rail = min(range(2), key=lambda index: (rail_loads[index], index))
        rail_groups[rail].append(block)
        rail_loads[rail] += config.process_time(block.length)

    owner: dict[str, int] = {}
    for rail, group in enumerate(rail_groups):
        ordered = sorted(
            group,
            key=lambda item: (
                (item.start[0] + item.end[0]) / 2.0,
                item.block_id,
            ),
        )
        best = None
        for boundary in range(len(ordered) + 1):
            left = sum(config.process_time(item.length) for item in ordered[:boundary])
            right = sum(config.process_time(item.length) for item in ordered[boundary:])
            candidate = (max(left, right), abs(left - right), boundary)
            if best is None or candidate < best:
                best = candidate
        boundary = best[2]  # type: ignore[index]
        left_robot, right_robot = ((0, 1) if rail == 0 else (2, 3))
        for block in ordered[:boundary]:
            owner[block.block_id] = left_robot
        for block in ordered[boundary:]:
            owner[block.block_id] = right_robot
    return tuple((block.block_id, owner[block.block_id]) for block in blocks)


def solution_from_assignment(
    parents: Sequence[ParentWeld],
    patterns: Sequence[SplitPattern],
    blocks: Sequence[WeldingBlock],
    assignment: Sequence[tuple[str, int]],
    config: ScientificConfig,
) -> CanonicalSolution:
    by_id = {block.block_id: block for block in blocks}
    assigned: list[list[str]] = [[] for _ in range(4)]
    seen: set[str] = set()
    for block_id, robot in assignment:
        if block_id in seen or block_id not in by_id:
            raise ValueError(f"duplicate or unknown assigned block: {block_id}")
        if not robot_is_eligible(by_id[block_id], robot, config):
            raise ValueError(f"illegal assignment {block_id} -> R{robot}")
        seen.add(block_id)
        assigned[robot].append(block_id)
    if seen != set(by_id):
        raise ValueError(f"assignment coverage mismatch: missing={sorted(set(by_id) - seen)}")
    # One common deterministic same-direction spatial order.  Both adjacent
    # robots progress in increasing X, which mirrors the simple WAG boundary
    # construction and reduces opposing-route conflicts without a route pool.
    routes = tuple(
        Route(
            robot,
            tuple(
                sorted(
                    assigned[robot],
                    key=lambda block_id: (
                        (by_id[block_id].start[0] + by_id[block_id].end[0]) / 2.0,
                        block_id,
                    ),
                )
            ),
        )
        for robot in range(4)
    )
    return canonicalize(parents, patterns, routes, config, scope=FORMAL_SCOPE_V2)


def solution_from_ordered_routes(
    parents: Sequence[ParentWeld],
    patterns: Sequence[SplitPattern],
    blocks: Sequence[WeldingBlock],
    routes: Sequence[Sequence[str]],
    config: ScientificConfig,
) -> CanonicalSolution:
    """Validate ordered routes before passing them to the canonical model."""
    if len(routes) != 4:
        raise ValueError("exactly four robot routes are required")
    by_id = {block.block_id: block for block in blocks}
    actual = [block_id for route in routes for block_id in route]
    if len(actual) != len(set(actual)):
        raise ValueError("a ranked welding block is assigned more than once")
    if set(actual) != set(by_id):
        raise ValueError(
            "ranked route coverage mismatch: "
            f"missing={sorted(set(by_id) - set(actual))}, "
            f"extra={sorted(set(actual) - set(by_id))}"
        )
    for robot, route in enumerate(routes):
        for block_id in route:
            if not robot_is_eligible(by_id[block_id], robot, config):
                raise ValueError(f"illegal ranked assignment {block_id} -> R{robot}")
    return canonicalize(
        parents,
        patterns,
        tuple(Route(robot, tuple(route)) for robot, route in enumerate(routes)),
        config,
        scope=FORMAL_SCOPE_V2,
    )


def _validate_predecessors(
    block_ids: set[str],
    predecessors: Mapping[str, Sequence[str]] | None,
) -> dict[str, set[str]]:
    result = {block_id: set() for block_id in block_ids}
    for block_id, required in (predecessors or {}).items():
        if block_id not in block_ids:
            raise ValueError(f"unknown precedence target: {block_id}")
        result[block_id] = set(required)
        unknown = result[block_id] - block_ids
        if unknown:
            raise ValueError(f"unknown predecessors for {block_id}: {sorted(unknown)}")
        if block_id in result[block_id]:
            raise ValueError(f"self precedence for {block_id}")
    return result


def dag_safe_ordered_routes(
    model: BlockAssignmentRankingModel,
    graph: BlockRobotGraph,
    embeddings: torch.Tensor,
    assignment: Sequence[tuple[str, int]],
    config: ScientificConfig,
    *,
    predecessors: Mapping[str, Sequence[str]] | None = None,
) -> tuple[tuple[str, ...], ...]:
    """Construct four routes through one global topological append sequence.

    The fixed WHOLE/mandatory-Y representation has coverage children but no
    parent-child temporal edge: the two mandatory-Y children are allowed to run
    in parallel on different rails.  ``predecessors`` therefore defaults to the
    empty relation, while keeping the constructor safe for any explicit frozen
    precedence relation supplied by a caller.  Every route edge and every
    supplied precedence edge follows the returned global append order, so their
    union cannot contain a cross-robot cycle.
    """
    by_id = {block.block_id: block for block in graph.blocks}
    owners: dict[str, int] = {}
    for block_id, robot in assignment:
        if block_id in owners or block_id not in by_id:
            raise ValueError(f"duplicate or unknown assigned block: {block_id}")
        if not robot_is_eligible(by_id[block_id], robot, config):
            raise ValueError(f"illegal assignment {block_id} -> R{robot}")
        owners[block_id] = robot
    if set(owners) != set(by_id):
        raise ValueError("assignment does not cover the graph blocks")
    required = _validate_predecessors(set(by_id), predecessors)
    remaining = set(by_id)
    scheduled: set[str] = set()
    routes: list[list[str]] = [[] for _ in range(4)]
    step = 0
    while remaining:
        ready = {
            block_id
            for block_id in remaining
            if required[block_id].issubset(scheduled)
        }
        if not ready:
            unresolved = {key: sorted(required[key] - scheduled) for key in sorted(remaining)}
            raise ValueError(f"precedence graph contains a cycle: {unresolved}")

        chosen: str | None = None
        # Rotate the robot turn so ranking comparisons remain within one robot;
        # the expert data provide no meaningful cross-robot ordering labels.
        for offset in range(4):
            robot = (step + offset) % 4
            candidates = sorted(block_id for block_id in ready if owners[block_id] == robot)
            if not candidates:
                continue
            scored: list[tuple[float, str]] = []
            for block_id in candidates:
                rows = dynamic_features(
                    by_id[block_id], routes, by_id, config, step, len(by_id)
                )
                score = model.ordering_score(
                    graph, embeddings, block_id, robot, rows
                )
                scored.append((float(score.detach()), block_id))
            chosen = min(scored, key=lambda item: (-item[0], item[1]))[1]
            break
        if chosen is None:
            raise AssertionError("ready tasks have no assigned robot")
        routes[owners[chosen]].append(chosen)
        remaining.remove(chosen)
        scheduled.add(chosen)
        step += 1
    return tuple(tuple(route) for route in routes)


def construct_ranked_solution(
    parents: Sequence[ParentWeld],
    config: ScientificConfig,
    model: BlockAssignmentRankingModel,
    *,
    assignment_kind: str,
    include_weld_edges: bool = True,
    predecessors: Mapping[str, Sequence[str]] | None = None,
) -> ConstructionResult:
    """Create a direct fixed-split solution with learned within-robot ordering."""
    if assignment_kind not in {"RULE", "MODEL"}:
        raise ValueError("assignment_kind must be RULE or MODEL")
    started = time.perf_counter()
    patterns = fixed_split_patterns(parents, config)
    blocks = fixed_blocks(parents, patterns, config)
    graph = build_block_robot_graph(
        blocks, patterns, config, include_weld_edges=include_weld_edges
    )
    by_id = {block.block_id: block for block in blocks}
    model.eval()
    with torch.inference_mode():
        embeddings = model.encode_static(graph)
        if assignment_kind == "RULE":
            assignment = rule_assignment(blocks, config)
        else:
            partial: list[list[str]] = [[] for _ in range(4)]
            rows: list[tuple[str, int]] = []
            for step, block in enumerate(blocks):
                mask = torch.tensor(
                    [robot_is_eligible(block, robot, config) for robot in range(4)],
                    dtype=torch.bool,
                )
                logits = model.action_logits(
                    graph,
                    embeddings,
                    block.block_id,
                    dynamic_features(block, partial, by_id, config, step, len(blocks)),
                    mask,
                )
                robot = int(torch.argmax(logits).item())
                partial[robot].append(block.block_id)
                rows.append((block.block_id, robot))
            assignment = tuple(rows)
        routes = dag_safe_ordered_routes(
            model,
            graph,
            embeddings,
            assignment,
            config,
            predecessors=predecessors,
        )
    solution = solution_from_ordered_routes(
        parents, patterns, blocks, routes, config
    )
    elapsed = time.perf_counter() - started
    return ConstructionResult(solution, elapsed, 1.0, tuple(assignment))


def construct_solution(
    parents: Sequence[ParentWeld],
    config: ScientificConfig,
    *,
    model: BlockAssignmentGNN | None = None,
) -> ConstructionResult:
    started = time.perf_counter()
    patterns = fixed_split_patterns(parents, config)
    blocks = fixed_blocks(parents, patterns, config)
    if model is None:
        assignment = rule_assignment(blocks, config)
        elapsed = time.perf_counter() - started
        return ConstructionResult(
            solution_from_assignment(parents, patterns, blocks, assignment, config),
            elapsed,
            1.0,
            assignment,
        )

    graph = build_block_robot_graph(blocks, patterns, config)
    assigned: list[list[str]] = [[] for _ in range(4)]
    by_id = {block.block_id: block for block in blocks}
    assignment_rows: list[tuple[str, int]] = []
    legal = 0
    model.eval()
    with torch.inference_mode():
        embeddings = model.encode_static(graph)
        for step, block in enumerate(blocks):
            mask = torch.tensor(
                [robot_is_eligible(block, robot, config) for robot in range(4)],
                dtype=torch.bool,
            )
            probabilities = model.action_probabilities(
                graph,
                embeddings,
                block.block_id,
                dynamic_features(block, assigned, by_id, config, step, len(blocks)),
                mask,
            )
            robot = int(torch.argmax(probabilities).item())
            legal += int(bool(mask[robot]))
            assigned[robot].append(block.block_id)
            assignment_rows.append((block.block_id, robot))
    elapsed = time.perf_counter() - started
    assignment = tuple(assignment_rows)
    return ConstructionResult(
        solution_from_assignment(parents, patterns, blocks, assignment, config),
        elapsed,
        legal / max(1, len(blocks)),
        assignment,
    )


def assignment_targets(solution: CanonicalSolution) -> dict[str, int]:
    return {
        block_id: route.robot_id
        for route in solution.routes
        for block_id in route.block_ids
    }


# Shared fixed-constructor neighborhood operations. These are the only parts
# retained from the retired SA/LNS stack: directed insertion variants and their
# bounded position helpers, used by the fixed and joint construction policies.
def bounded_insertion_positions(length: int, limit: int) -> tuple[int, ...]:
    if limit < 2:
        raise ValueError("I_init must be at least 2")
    if length + 1 <= limit:
        return tuple(range(length + 1))
    return tuple(sorted({math.floor(index * length / (limit - 1)) for index in range(limit)}))

@dataclass(frozen=True)
class OrientedInsertionAction:
    block_id: str
    robot: int
    position: int
    direction: int
    neighbour_changes: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class OrientedRouteState:
    routes: tuple[tuple[str, ...], ...]
    directions: tuple[tuple[int, ...], ...]
    loads: tuple[float, ...]
    arc_costs: tuple[tuple[float, ...], ...]

    @property
    def travel(self) -> float:
        return sum(sum(arcs) for arcs in self.arc_costs)


def _loads(
    routes: Sequence[Sequence[str]],
    blocks: Mapping[str, WeldingBlock],
    config: ScientificConfig,
) -> tuple[float, float, float, float]:
    return tuple(
        sum(config.process_time(blocks[item].length) for item in route)
        for route in routes
    )  # type: ignore[return-value]


def _route_arc_costs(
    route: Sequence[str],
    hints: Sequence[int],
    blocks: Mapping[str, WeldingBlock],
    config: ScientificConfig,
) -> tuple[float, ...]:
    """Cache the directed costs of one route without changing proxy semantics."""
    costs = []
    for index in range(len(route) - 1):
        _, end = oriented_endpoints(blocks[route[index]], hints[index])
        start, _ = oriented_endpoints(blocks[route[index + 1]], hints[index + 1])
        costs.append(math.dist(end, start) / config.empty_speed)
    return tuple(costs)


def _insert_route_arc_costs(
    route: Sequence[str],
    hints: Sequence[int],
    costs: Sequence[float],
    block: WeldingBlock,
    position: int,
    hint: int,
    blocks: Mapping[str, WeldingBlock],
    config: ScientificConfig,
) -> tuple[float, ...]:
    """Update only the one or two arcs touched by an insertion."""
    if not route:
        return ()
    before = tuple(costs[: max(0, position - 1)])
    after = tuple(costs[position:])
    inserted: list[float] = []
    if position:
        _, end = oriented_endpoints(blocks[route[position - 1]], hints[position - 1])
        start, _ = oriented_endpoints(block, hint)
        inserted.append(math.dist(end, start) / config.empty_speed)
    if position < len(route):
        _, end = oriented_endpoints(block, hint)
        start, _ = oriented_endpoints(blocks[route[position]], hints[position])
        inserted.append(math.dist(end, start) / config.empty_speed)
    return before + tuple(inserted) + after


_NOMINAL_ROBOT_PAIRS = tuple(itertools.combinations(range(4), 2))


_Intervals = tuple[tuple[float, float], ...]


def _nominal_route_templates(state, robot, blocks, config):
    route = RobotRoute(robot, tuple(blocks[b] for b in state.routes[robot]), state.directions[robot])
    return build_operation_templates(route, config)


def _nominal_pair_intervals(first_ops, second_ops, config, *, same_rail):
    proximity, order = [], []
    eps = config.numeric_epsilon
    i = j = 0
    # Each route is contiguous and ordered: sweep overlapping phases.
    while i < len(first_ops) and j < len(second_ops):
        a, b = first_ops[i], second_ops[j]
        lo, hi = max(a.start_time, b.start_time), min(a.end_time, b.end_time)
        if hi > lo + eps:
            pa, pb = a.point_at(lo), b.point_at(lo)
            va = tuple((y - x) / a.duration for x, y in zip(a.start, a.end))
            vb = tuple((y - x) / b.duration for x, y in zip(b.start, b.end))
            near = (0.0, hi - lo)
            for axis, limit in ((0, config.interference_dx), (1, config.interference_dy)):
                near = _axis_band_interval(va[axis] - vb[axis], pa[axis] - pb[axis], limit + eps, *near)
                if near is None or near[1] <= near[0]:
                    near = None
                    break
            if near is not None:
                proximity.append((lo + near[0], lo + near[1]))
            if same_rail:
                # The first robot is the left robot (0 or 2).
                d0 = pa[0] + config.interference_dx - pb[0] - eps
                velocity = va[0] - vb[0]
                d1 = d0 + velocity * (hi - lo)
                if max(d0, d1) > 0.0:
                    start, end = lo, hi
                    if d0 <= 0.0:
                        start = lo - d0 / velocity
                    elif d1 <= 0.0:
                        end = lo - d0 / velocity
                    order.append((start, end))
        if a.end_time <= b.end_time:
            i += 1
        else:
            j += 1
    return tuple(proximity), tuple(order)


def _nominal_union_seconds(intervals):
    total = 0.0
    end = -math.inf
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


@dataclass(frozen=True)
class NominalRouteCoordination:
    """Operation templates and pair exposures for a partial directed route set."""

    templates: tuple[tuple[Operation, ...], ...]
    pair_intervals: tuple[tuple[_Intervals, _Intervals], ...]

    @classmethod
    def from_state(cls, state: OrientedRouteState, blocks, config):
        templates = tuple(_nominal_route_templates(state, robot, blocks, config) for robot in range(4))
        intervals = tuple(_nominal_pair_intervals(templates[a], templates[b], config, same_rail=a // 2 == b // 2)
                          for a, b in _NOMINAL_ROBOT_PAIRS)
        return cls(templates, intervals)

    def with_changed_route(self, state: OrientedRouteState, robot: int, blocks, config):
        """Update the one route changed by an insertion, including neighbor flips."""
        route = _nominal_route_templates(state, robot, blocks, config)
        templates = self.templates[:robot] + (route,) + self.templates[robot + 1:]
        return self._with_templates(templates, (robot,), config)

    def with_changed_routes(self, state: OrientedRouteState, robots: tuple[int, ...], blocks, config):
        """For a split action, sweep each affected pair once on the final prefix."""
        if len(robots) == 1:
            return self.with_changed_route(state, robots[0], blocks, config)
        templates = tuple(_nominal_route_templates(state, robot, blocks, config) if robot in robots else previous
                          for robot, previous in enumerate(self.templates))
        return self._with_templates(templates, robots, config)

    def _with_templates(self, templates, robots, config):
        intervals = tuple(
            _nominal_pair_intervals(templates[a], templates[b], config, same_rail=a // 2 == b // 2)
            if a in robots or b in robots else previous
            for (a, b), previous in zip(_NOMINAL_ROBOT_PAIRS, self.pair_intervals)
        )
        return NominalRouteCoordination(templates, intervals)

    def features(self):
        """Union exposures per robot on simultaneous, no-wait timelines."""
        completion = tuple(ops[-1].end_time if ops else 0.0 for ops in self.templates)
        proximity = [[] for _ in range(4)]
        order = [[] for _ in range(4)]
        for (a, b), (near, crossing) in zip(_NOMINAL_ROBOT_PAIRS, self.pair_intervals):
            proximity[a].extend(near)
            proximity[b].extend(near)
            order[a].extend(crossing)
            order[b].extend(crossing)
        exposure = tuple(_nominal_union_seconds(near + crossing) for near, crossing in zip(proximity, order))
        return dict(nominal_completion=completion, nominal_cmax=max(completion),
                    total_nominal_time=sum(completion), exposure_seconds=exposure,
                    proximity_seconds=tuple(_nominal_union_seconds(v) for v in proximity),
                    same_rail_order_seconds=tuple(_nominal_union_seconds(v) for v in order),
                    exposure_score=max(t + e for t, e in zip(completion, exposure)))


def oriented_route_state(routes, directions, blocks, config) -> OrientedRouteState:
    if len(routes) != 4 or len(directions) != 4:
        raise ValueError("four explicit routes and direction vectors are required")
    if any(len(route) != len(bits) or any(bit not in (0, 1) for bit in bits)
           for route, bits in zip(routes, directions)):
        raise ValueError("direction length/value mismatch")
    routes = tuple(tuple(route) for route in routes)
    directions = tuple(tuple(bits) for bits in directions)
    return OrientedRouteState(routes, directions, _loads(routes, blocks, config),
                              tuple(_route_arc_costs(route, directions[r], blocks, config)
                                    for r, route in enumerate(routes)))


def oriented_insert_variants(
    state: OrientedRouteState, block: WeldingBlock, robot: int, position: int,
    blocks: Mapping[str, WeldingBlock], config: ScientificConfig, *,
    fixed_direction: int | None = None, locked_directions: Mapping[str, int] | None = None,
    max_evaluations: int = 8, keep: int = 2, seed: int = 0,
    check_initial_feasibility: bool = True,
) -> tuple[tuple[tuple[OrientedRouteState, OrientedInsertionAction], ...], int]:
    """One (block, robot, position, direction) decision with adjacent flips.

    Only arcs incident to the inserted block or its immediate neighbours are
    recomputed. Other routes and non-adjacent directions are retained verbatim.
    No route DP, scheduler or certifier is called here.
    Disabling the start check is only for a non-executed partial repair state;
    its caller must validate the completed start before returning a solution.
    """
    locked = locked_directions or {}
    route = state.routes[robot]
    if not 0 <= position <= len(route) or not robot_is_eligible(block, robot, config):
        raise ValueError("ineligible robot or invalid insertion position")
    new_route = route[:position] + (block.block_id,) + route[position:]
    original = dict(zip(route, state.directions[robot]))
    local = tuple(i for i in (position - 1, position, position + 1) if 0 <= i < len(new_route))
    choices = []
    for i in local:
        item = new_route[i]
        if item in locked:
            choices.append((locked[item],))
        elif fixed_direction is not None:
            choices.append((fixed_direction if i == position else original[item],))
        else:
            choices.append((0, 1))
    combinations = list(itertools.product(*choices))
    random.Random(seed).shuffle(combinations)
    # A local direction combination changes only this robot's vector. Keep
    # immutable route data once, and reuse identical geometry calculations.
    routes = state.routes[:robot] + (new_route,) + state.routes[robot + 1:]
    base_vector = list(state.directions[robot])
    base_vector.insert(position, 0)
    insertion_index = local.index(position)
    duration = config.process_time(block.length)
    loads = tuple(value + (duration if r == robot else 0.0)
                  for r, value in enumerate(state.loads))
    base_costs = _insert_route_arc_costs(route, state.directions[robot], state.arc_costs[robot],
                                         block, position, 0, blocks, config)
    refreshed_arcs = tuple(range(max(0, position - 2), min(len(new_route) - 1, position + 2)))
    arc_cache = {}
    other_points = ({r: oriented_endpoints(blocks[items[0]], state.directions[r][0])[0]
                     for r, items in enumerate(state.routes) if r != robot and items}
                    if check_initial_feasibility else {})
    first_block = blocks[new_route[0]]
    legal_first = {}
    route_totals = tuple(sum(arcs) for arcs in state.arc_costs)
    rows = []
    used = 0
    for bits in combinations[:max(0, max_evaluations)]:
        used += 1
        hint = bits[insertion_index]
        vector = base_vector.copy()
        for i, bit in zip(local, bits):
            vector[i] = bit
        if check_initial_feasibility:
            first = vector[0]
            if first not in legal_first:
                points = dict(other_points)
                points[robot] = oriented_endpoints(first_block, first)[0]
                legal_first[first] = _initial_error(points, config) is None
            if not legal_first[first]:
                continue
        directions = state.directions[:robot] + (tuple(vector),) + state.directions[robot + 1:]
        # Reuse old arcs, splice the insertion, then refresh only up to four
        # arcs touched by the predecessor/new block/successor direction tuple.
        costs = list(base_costs)
        for i in refreshed_arcs:
            key = (i, vector[i], vector[i + 1])
            if key not in arc_cache:
                _, end = oriented_endpoints(blocks[new_route[i]], vector[i])
                start, _ = oriented_endpoints(blocks[new_route[i + 1]], vector[i + 1])
                arc_cache[key] = math.dist(end, start) / config.empty_speed
            costs[i] = arc_cache[key]
        arcs = state.arc_costs[:robot] + (tuple(costs),) + state.arc_costs[robot + 1:]
        changes = tuple((new_route[i], original[new_route[i]], vector[i]) for i in local
                        if i != position and original[new_route[i]] != vector[i])
        action = OrientedInsertionAction(block.block_id, robot, position, hint, changes)
        candidate = OrientedRouteState(routes, directions, loads, arcs)
        rows.append((candidate, action))
    # Retain the original within-route and then robot-order summations exactly.
    rows.sort(key=lambda row: (sum(route_totals[:robot] + (sum(row[0].arc_costs[robot]),)
                                   + route_totals[robot + 1:]), row[0].directions))
    return tuple(rows[:keep]), used


def joint_action_key(action: OrientedInsertionAction) -> tuple:
    return (action.block_id, action.robot, action.position, action.direction,
            tuple(tuple(change) for change in action.neighbour_changes))


def joint_block_robots(block, pattern, config):
    """Eligible owners for a block, with spatial ownership for formal X splits."""
    if pattern.kind is SplitKind.X_SPLIT:
        return ((0 if pattern.rail.value == "UPPER" else 2) + int(block.block_id.endswith("::1")),)
    return tuple(r for r in range(4) if robot_is_eligible(block, r, config))


def _joint_insertion_locations(state, block, pattern, blocks, config, insertion_limit, robot_id=None):
    """Common robot/position pool, including direction-independent sibling pruning."""
    for robot in joint_block_robots(block, pattern, config):
        if robot_id is not None and robot != robot_id:
            continue
        route = state.routes[robot]
        for position in bounded_insertion_positions(len(route), insertion_limit):
            if any(blocks[route[i]].parent_id == block.parent_id and route[i] != block.block_id
                   for i in (position - 1, position) if 0 <= i < len(route)):
                continue
            yield robot, position


def has_joint_block_candidate(state, block, pattern, blocks, config, *,
                              insertion_limit=8, check_initial_feasibility=True, robot_id=None):
    """Exact membership of the joint action pool, without building route costs.

    The public generator evaluates every local direction tuple (at most eight)
    and retains all eight. At position 0 the new head has both directions; at
    position 1 the previous head may flip; later positions leave it unchanged.
    Other robots' heads stay fixed. Arc costs and sorting cannot remove the
    last legal tuple, so the same initial-head check decides existence.
    """
    points = None
    unchanged_legal = None
    legal_heads = {}
    for robot, position in _joint_insertion_locations(state, block, pattern, blocks, config, insertion_limit, robot_id):
        # Match oriented_insert_variants' validation for malformed forced X
        # assignments, after the same position/sibling filtering.
        if not robot_is_eligible(block, robot, config):
            raise ValueError("ineligible robot or invalid insertion position")
        if not check_initial_feasibility:
            return True
        if points is None:
            points = {r: oriented_endpoints(blocks[route[0]], state.directions[r][0])[0]
                      for r, route in enumerate(state.routes) if route}
        if position >= 2:
            if unchanged_legal is None:
                unchanged_legal = _initial_error(points, config) is None
            if unchanged_legal:
                return True
            continue
        head = block if position == 0 else blocks[state.routes[robot][0]]
        key = robot, head.block_id
        if key not in legal_heads:
            legal_heads[key] = False
            for direction in (0, 1):
                candidate_points = dict(points)
                candidate_points[robot] = oriented_endpoints(head, direction)[0]
                if _initial_error(candidate_points, config) is None:
                    legal_heads[key] = True
                    break
        if legal_heads[key]:
            return True
    return False


def joint_block_candidates(
    state: OrientedRouteState, block: WeldingBlock, pattern: SplitPattern,
    blocks: Mapping[str, WeldingBlock], config: ScientificConfig, *,
    insertion_limit: int = 8, first_only: bool = False, check_initial_feasibility: bool = True,
    prefer_legal_start_recovery: bool = True, robot_id: int | None = None,
):
    """Shared student/teacher-replay action set, including neighbour flips.

    All at-most-eight local direction configurations are exposed. The existing
    bounded position rule is identical at training and inference. No teacher
    label or future schedule is accepted by this function.
    """
    rows = []
    for robot, position in _joint_insertion_locations(state, block, pattern, blocks, config, insertion_limit, robot_id):
        variants, _ = oriented_insert_variants(state, block, robot, position, blocks, config,
                                               max_evaluations=8, keep=8,
                                               check_initial_feasibility=check_initial_feasibility)
        for inserted, action in variants:
            rows.append((inserted, action))
            if first_only:
                return tuple(rows)
    if not check_initial_feasibility and prefer_legal_start_recovery:
        rows=prefer_joint_legal_starts(rows,blocks,config)
    return tuple(rows)


def prefer_joint_legal_starts(variants, blocks, config):
    """Existing initial-head preference, also applied after fixed-bit filtering."""
    restored=[]
    for inserted,action in variants:
        points={r:oriented_endpoints(blocks[route[0]],inserted.directions[r][0])[0]
                for r,route in enumerate(inserted.routes) if route}
        if _initial_error(points,config) is None:
            restored.append((inserted,action))
    return tuple(restored or variants)

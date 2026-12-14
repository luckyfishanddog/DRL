"""Score original, fixed-owner neighborhood moves from evaluated TCP states."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .cmaxrank_fixed_route import OPERATORS, _flips, _seed_numba, _surrogate, fixed_eligibility
from .tcp_cmax_route_gnn import (
    EDGE_DIM, ROBOT_FEATURES, WELD_FEATURES, DirectedWeldGraph, EdgeConditionedAttention, native_rank,
)
from .traditional_vns import _propose


PROPOSALS = 160
LABEL_BUDGET, SEARCH_BUDGET = 8, 4
TIMES = ('move_s', 'setup_s', 'weld_s', 'post_s', 'wait_s', 'completion_s')
FEASIBLE = 'FEASIBLE'
ROBOT_COLS = ROBOT_FEATURES.index('scheduled')
POSITION_COLS = 6
MOVE_TYPES = OPERATORS


@dataclass
class Start:
    routes: list[np.ndarray]
    bits: list[np.ndarray]
    status: str
    cmax: float | None
    timeline: np.ndarray | None  # Four rows, with columns in TIMES order.
    score: tuple

    @property
    def feasible(self):
        return self.status == FEASIBLE

    @classmethod
    def evaluated(cls, state):
        timeline = None
        if state.feasible:
            totals = [np.bincount(ops[:, 8].astype(np.int64), weights=ops[:, 6] - ops[:, 5], minlength=5)
                      for ops in state.operations]
            timeline = np.column_stack((totals, state.completion))
        return cls(state.routes, state.bits, state.status.value, state.value if state.feasible else None,
                   timeline, native_rank(state))

    @classmethod
    def archived(cls, row, config):
        """Restore the saved native outcome without spending extra TCP calls."""
        routes, bits = ([np.array(seq, dtype=np.int64) for seq in row[key]] for key in ('routes', 'directions'))
        timeline = None
        if row['status'] == FEASIBLE:
            count = np.array(list(map(len, routes)))
            setup, post = count * config.t_pre, count * config.t_post
            weld = np.asarray(row['processing_s']) - setup - post
            timeline = np.column_stack((row['move_s'], setup, weld, post, row['wait_s'], row['completion_s']))
        return cls(routes, bits, row['status'], row['cmax_s'], timeline, tuple(row['score']))

    def record(self):
        return dict(routes=[row.tolist() for row in self.routes], bits=[row.tolist() for row in self.bits],
                    status=self.status, cmax=self.cmax, timeline=None if self.timeline is None else self.timeline.tolist(),
                    score=self.score)

    @classmethod
    def from_record(cls, row):
        routes, bits = ([np.array(seq, dtype=np.int64) for seq in row[key]] for key in ('routes', 'bits'))
        return cls(routes, bits, row['status'], row['cmax'],
                   None if row['timeline'] is None else np.asarray(row['timeline']), tuple(row['score']))


@dataclass
class Move:
    operator: int
    robot: int
    route: np.ndarray
    bits: np.ndarray
    surrogate: float

    def genes(self, start):
        routes, bits = list(start.routes), list(start.bits)
        routes[self.robot], bits[self.robot] = self.route, self.bits
        return routes, bits

    def identity(self):
        return self.robot, tuple((2 * self.route + self.bits).tolist())

    def record(self):
        return [self.operator, self.robot, (2 * self.route + self.bits).tolist(), self.surrogate]

    @classmethod
    def from_record(cls, rec):
        operator, robot, tokens, surrogate = rec
        route, bits = np.divmod(np.asarray(tokens, dtype=np.int64), 2)
        return cls(operator, robot, route, bits, surrogate)


def _same_jobs_and_legal(start, move):
    return (np.array_equal(np.sort(move.route), np.sort(start.routes[move.robot]))
            and move.bits.shape == move.route.shape and np.isin(move.bits, (0, 1)).all())


def candidates(workspace, start, seed, *, proposals=PROPOSALS):
    """Keep the first occurrence of each legal original move, before any TCP calls."""
    workspace.validate(start.routes, start.bits)
    if not start.feasible:
        return []
    w = workspace.numeric
    mask = fixed_eligibility(workspace, start.routes)
    _seed_numba(int(seed))
    moves, seen = [], set()

    def collect(operator, routes, bits):
        changed = [r for r in range(4) if not (np.array_equal(routes[r], start.routes[r])
                   and np.array_equal(bits[r], start.bits[r]))]
        if len(changed) != 1:
            return
        robot, = changed
        move = Move(operator, robot, routes[robot], bits[robot], 0.)
        key = move.identity()
        if key in seen or not _same_jobs_and_legal(start, move):
            return
        seen.add(key)
        move.surrogate = _surrogate(routes, bits, w.travel, w.processing)
        moves.append(move)

    for k in range(proposals):
        operator = OPERATORS[k % len(OPERATORS)]
        valid, routes, bits = _propose(start.routes, start.bits, operator, mask,
                                       w.fixed_starts, w.fixed_stops, w.fixed_lookup)
        if valid:
            collect(operator, routes, bits)
    for routes, bits in _flips(start.routes, start.bits):
        collect(4, routes, bits)
    return moves


def surrogate_order(moves):
    return sorted(range(len(moves)), key=lambda idx: moves[idx].surrogate)


def label_selection(moves, seed):
    ordered = surrogate_order(moves)
    head = ordered[:SEARCH_BUDGET]
    groups = {}
    for i in ordered[SEARCH_BUDGET:]:
        move = moves[i]
        groups.setdefault((move.operator, move.robot), []).append(i)
    rng = np.random.default_rng(seed)
    strata = [list(rng.permutation(group)) for group in groups.values()]
    while strata and len(head) < LABEL_BUDGET:
        for g in rng.permutation(len(strata)):
            head.append(int(strata[g].pop()))
            if len(head) == LABEL_BUDGET:
                break
        strata = [group for group in strata if group]
    return head


def evaluate_move(workspace, start, move):
    if not start.feasible or not _same_jobs_and_legal(start, move):
        raise ValueError('local TCP labels require a feasible start and the same fixed jobs on every robot')
    routes, bits = move.genes(start)
    state = workspace.evaluate(routes, bits)
    if state.native_code is None:
        raise ValueError('local action failed fixed-task validation before TCP dispatch')
    return state, start.cmax - state.value if state.feasible else None


@dataclass
class MoveBatch:
    welds: np.ndarray
    robots: np.ndarray
    edges: np.ndarray
    relation: np.ndarray
    edge_features: np.ndarray
    members: np.ndarray
    links: np.ndarray
    positions: np.ndarray
    action: np.ndarray
    moved_robots: np.ndarray
    operator: np.ndarray
    critical: int


def _route_context(order, bits, sentinel):
    previous = np.r_[sentinel, order[:-1]]
    following = np.r_[order[1:], sentinel]
    p_dir, f_dir = np.r_[0, bits[:-1]], np.r_[bits[1:], 0]
    inverse = np.argsort(order, kind='stable')
    return (order[inverse], previous[inverse], following[inverse], bits[inverse],
            p_dir[inverse], f_dir[inverse], inverse)


def move_batch(workspace, start, moves):
    """Encode current native timing and before/after links without a TCP call."""
    if not start.feasible or start.timeline is None or not moves:
        raise ValueError('move features require a native feasible state and at least one candidate')
    owners = np.empty(len(workspace.atom_nodes), dtype=np.int64)
    for r, route in enumerate(start.routes):
        for job in route:
            owners[list(workspace.job_atoms[job])] = r
    graph = DirectedWeldGraph(workspace, owners)
    plan = graph.tokens(start.routes, start.bits)
    prefix = graph.prefix(plan, score_actions=False)
    count = len(graph.jobs)
    numeric_to_local = np.full(len(workspace.numeric.ids), -1, dtype=np.int64)
    numeric_to_local[graph.jobs] = np.arange(count)
    prev = {r: _route_context(numeric_to_local[start.routes[r]], start.bits[r], count + r)
            for r in {move.robot for move in moves}}
    critical = int(np.argmax(start.timeline[:, -1]))
    robot_features = np.column_stack((prefix.robots.numpy()[:, :ROBOT_COLS],
                                      start.timeline / graph.time_ref, np.arange(4) == critical))
    edge_features = np.zeros((prefix.route_features.shape[0], 4 * EDGE_DIM), dtype=np.float32)
    edge_features[:, :EDGE_DIM] = prefix.route_features.numpy()
    members, links, positions, actions = [], [], [], []
    for i, move in enumerate(moves):
        jobs, p, s, bit, pd, sd, pos = prev[move.robot]
        _, q, t, new_bit, qd, td, new_pos = _route_context(numeric_to_local[move.route], move.bits, count + move.robot)
        changed = (p != q) | (s != t) | (bit != new_bit) | (pd != qd) | (sd != td) | (pos != new_pos)
        j, p, s, bit, pd, sd, pos, q, t, new_bit, qd, td, new_pos = (
            col[changed] for col in (jobs, p, s, bit, pd, sd, pos, q, t, new_bit, qd, td, new_pos))
        denominator = max(1, len(jobs) - 1)
        members.append(np.column_stack((j, p, s, q, t)))
        features = graph.link_features
        links.append(np.column_stack((features[p, j, pd, bit], features[j, s, bit, sd],
                                      features[q, j, qd, new_bit], features[j, t, new_bit, td])))
        positions.append(np.column_stack((pos / denominator, new_pos / denominator, bit, new_bit,
                                          (new_pos - pos) / denominator, bit != new_bit)))
        actions.append(np.full(len(j), i, dtype=np.int64))
    return MoveBatch(prefix.welds.numpy(), robot_features.astype(np.float32),
                     np.column_stack((graph.edges.numpy(), prefix.route_edges.numpy())).astype(np.int32),
                     np.r_[graph.relations.numpy(), prefix.route_relations.numpy()].astype(np.uint8),
                     np.vstack((graph.edge_features.numpy(), edge_features)).astype(np.float16),
                     np.vstack(members).astype(np.int32), np.vstack(links).astype(np.float16),
                     np.vstack(positions).astype(np.float32), np.concatenate(actions),
                     np.asarray([m.robot for m in moves]), np.asarray([MOVE_TYPES.index(m.operator) for m in moves]),
                     critical)


class LocalMoveGNN(nn.Module):
    """One native-feasibility head and one conditional TCP-Cmax gain head."""

    def __init__(self):
        super().__init__()
        hidden = 64
        self.weld = nn.Linear(len(WELD_FEATURES), hidden)
        self.robot = nn.Linear(ROBOT_COLS + len(TIMES) + 1, hidden)
        self.edge = nn.Linear(4 * EDGE_DIM, hidden, bias=False)
        self.relation = nn.Embedding(6, hidden)
        self.layers = nn.ModuleList(EdgeConditionedAttention(hidden) for _ in range(3))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in self.layers)
        self.dropout = nn.Dropout(.1)
        self.link = nn.Linear(EDGE_DIM, 16, bias=False)
        self.operator = nn.Embedding(len(MOVE_TYPES), 8)
        self.member = nn.Sequential(nn.Linear(5 * hidden + 4 * 16 + POSITION_COLS, hidden), nn.ELU())
        self.shared = nn.Sequential(nn.Linear(5 * hidden + 8, hidden), nn.ELU())
        self.feasible = nn.Linear(hidden, 1)
        self.gain = nn.Linear(hidden, 1)

    def forward(self, batch):
        tensor = torch.from_numpy
        edges = tensor(batch.edges).long()
        relation = tensor(batch.relation).long()
        condition = F.elu(self.edge(tensor(batch.edge_features).float()) + self.relation(relation))
        x = F.elu(torch.cat((self.weld(tensor(batch.welds)), self.robot(tensor(batch.robots)))))
        for layer, norm in zip(self.layers, self.norms):
            x = norm(x + self.dropout(F.elu(layer(x, edges, layer.condition(condition)))))
        members = x[tensor(batch.members).long()].flatten(1)
        links = self.link(tensor(batch.links).float().reshape(-1, 4, EDGE_DIM)).flatten(1)
        update = self.member(torch.cat((members, links, tensor(batch.positions)), dim=1))
        index = tensor(batch.action)
        count = len(batch.operator)
        counts = torch.bincount(index, minlength=count).unsqueeze(1)
        avg = update.new_zeros(count, update.shape[1]).index_add_(0, index, update) / counts
        peak = update.new_full(avg.shape, -torch.inf).scatter_reduce_(0, index[:, None].expand_as(update), update,
                                                                      reduce='amax', include_self=True)
        robots = x[-4:]
        context = x.mean(0).expand(count, -1)
        bottleneck = robots[batch.critical].expand(count, -1)
        shared = self.shared(torch.cat((avg, peak, robots[tensor(batch.moved_robots)], bottleneck, context,
                                        self.operator(tensor(batch.operator))), dim=1))
        return self.feasible(shared).squeeze(1), self.gain(shared).squeeze(1)


@torch.inference_mode()
def predict_moves(workspace, start, moves, model, scale):
    logits, gain = model(move_batch(workspace, start, moves))
    return logits.sigmoid().numpy(), gain.numpy() * scale

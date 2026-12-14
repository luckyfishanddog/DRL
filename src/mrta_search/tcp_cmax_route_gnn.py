"""Fixed-owner directed weld graphs and native TCP insertion rollouts."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from mrta_baselines.hga import _repair_oriented_first
from mrta_baselines.wag_vns import _home
from mrta_reference.fixed_taskset import long_segment_count
from mrta_reference.geometry import max_min_y_split_parameter, whole_eligible_rails
from mrta_reference.model import ScheduleStatus
from .cmaxrank_fixed_route import numeric_owners, ownership_of
from .gnn_vns_br import State, initial_assignment_graph
from .per_robot_route_decoder import canonical_jobs, home_times
from .traditional_vns import INITIAL_CANDIDATES, _legacy_ownerships, _state_score


ROBOTS = 4
BEAM_WIDTH = 6
INITIAL_TCP_BUDGET = INITIAL_CANDIDATES * BEAM_WIDTH
EMPTY_PLAN = ((), (), (), ())
Plan = tuple[tuple[int, ...], ...]  # Each token is 2 * local job index + direction.

WELD_EDGE_FEATURES = (
    'travel', 'distance', 'dx', 'dy', 'cosine', 'sine', 'parallel', 'perpendicular',
    'adjacency', 'same_parent', 'consecutive_atoms', 'different_y_regions', 'shared_band',
    'opposing_rail_proximity', 'same_rail_order_risk', 'entry_risk', 'exit_risk',
    'gap_x', 'gap_y', 'original_neighbor', 'directional_neighbor', 'shared_band_neighbor',
    'home_link', 'route_end', 'eligible', 'owner', 'different_rail', 'left_to_right',
)
TRAVEL = WELD_EDGE_FEATURES.index('travel')
HOME_LINK = WELD_EDGE_FEATURES.index('home_link')
ROUTE_END = WELD_EDGE_FEATURES.index('route_end')
ELIGIBILITY_FEATURES = slice(WELD_EDGE_FEATURES.index('eligible'), WELD_EDGE_FEATURES.index('left_to_right'))
EDGE_DIM = len(WELD_EDGE_FEATURES)
WELD, ELIGIBLE, ROBOT, SELF, ROUTE_NEXT, ROUTE_PREV = range(6)
WELD_FEATURES = (
    'start_x', 'start_y', 'end_x', 'end_y', 'direction_x', 'direction_y', 'length', 'processing',
    'parent_index', 'u_start', 'u_end', 'horizontal', 'vertical', 'oblique', 'long_region_split',
    'parent_y_split', 'merged', 'long_x_parent', 'below_band', 'touches_band', 'above_band',
    'inside_band', 'connects_upper', 'connects_lower', 'eligible_both_rails',
    *(f'eligible_r{r}' for r in range(ROBOTS)), *(f'owner_r{r}' for r in range(ROBOTS)),
    'inserted', 'route_position', 'direction',
)
ROBOT_FEATURES = (
    *(f'r{r}' for r in range(ROBOTS)), 'upper', 'lower', 'home_x', 'home_y', 'tail_x', 'tail_y',
    'has_tail', 'tail_direction', 'scheduled', 'remaining', 'move', 'wait', 'valid_feedback',
    'completion_estimate', 'bottleneck',
)
PROCESSING = slice(ROBOT_FEATURES.index('scheduled'), ROBOT_FEATURES.index('move'))


@torch.inference_mode()
def fixed_ownerships(workspace, model, seed):
    """Use the original GAT-3 candidate generator without running its decoder."""
    probabilities = model(initial_assignment_graph(workspace)).softmax(1).numpy()
    return list(_legacy_ownerships(probabilities, seed))


def _parent_geometry(workspace):
    config = workspace.config
    y_cut, long_x, regional_cuts = [], [], []
    for parent in workspace.numeric.parents:
        split = not whole_eligible_rails(parent.start, parent.end, config)
        y_cut.append(split)
        long_x.append(abs(parent.start[1] - parent.end[1]) <= config.numeric_epsilon
                      and long_segment_count(parent.length) > 1)
        regional_cuts.append((0., max_min_y_split_parameter(parent, config), 1.) if split else (0., 1.))
    return np.asarray(y_cut), np.asarray(long_x), regional_cuts


def _directed_weld_edges(graph, region, shared, connection):
    """Build all four endpoint combinations; choose sparse message edges afterwards."""
    w = graph.workspace.numeric
    c = graph.workspace.config
    n = len(graph.jobs)
    points = graph.points
    span = graph.span
    travel = w.travel[graph.jobs[:, None], graph.jobs[None, :]]
    start = points[None, :, None, :, :]
    end = points[:, None, ::-1, None, :]
    delta = start - end
    entry_delta = points[None, :, None, :, :] - points[:, None, :, None, :]
    exit_delta = entry_delta[:, :, ::-1, ::-1]
    tangent = graph.tangent[:, None, None, None, :] * np.array([1., -1.])[None, None, :, None, None]
    other = graph.tangent[None, :, None, None, :] * np.array([1., -1.])[None, None, None, :, None]
    cosine = (tangent * other).sum(-1)
    sine = tangent[..., 0] * other[..., 1] - tangent[..., 1] * other[..., 0]

    lo, hi = points.min(axis=1), points.max(axis=1)
    gaps = np.maximum(0., np.maximum(lo[:, None] - hi[None], lo[None] - hi[:, None]))
    same_parent = graph.parent[:, None] == graph.parent[None]
    consecutive = same_parent & ((graph.stops[:, None] == graph.starts[None])
                                 | (graph.starts[:, None] == graph.stops[None]))
    distinct = graph.owners[:, None] != graph.owners[None]
    same_rail = (graph.owners[:, None] // 2 == graph.owners[None] // 2) & distinct
    opposed = (graph.owners[:, None] // 2 != graph.owners[None] // 2)
    left = graph.owners[:, None] % 2 == 0
    sd, dd, eps = c.same_rail_sd, c.opposing_rail_dd, c.numeric_epsilon
    # Bounds cover every combination of two points along the weld segments.
    # These are geometric possibilities. Temporal overlap is decided by TCP.
    order_gap = np.where(left, lo[None, :, 0] - hi[:, None, 0], lo[:, None, 0] - hi[None, :, 0])
    rail_risk = same_rail & (order_gap < sd - eps)
    cross_risk = opposed & (gaps[..., 0] <= dd + eps) & (gaps[..., 1] < dd - eps)
    shared_pair = shared[:, None] | shared[None]
    shared_near = ((shared[:, None] & shared[None]) | (shared[:, None] & connection[None])
                   | (connection[:, None] & shared[None]))
    shared_near &= (gaps[..., 0] <= dd + eps) & (gaps[..., 1] < dd - eps)

    def endpoint_risk(diff):
        ordered_x = np.where(left[..., None, None], diff[..., 0], -diff[..., 0])
        return ((same_rail[..., None, None] & (ordered_x < sd - eps))
                | (opposed[..., None, None] & (np.abs(diff[..., 0]) <= dd + eps)
                   & (np.abs(diff[..., 1]) < dd - eps)))

    atom_to_job = np.empty(len(graph.workspace.atom_nodes), np.int64)
    for job, numeric in enumerate(graph.jobs):
        atom_to_job[list(graph.workspace.job_atoms[numeric])] = job
    original_neighbor = np.zeros((n, n), bool)
    for a, b in graph.workspace.spatial_edges:
        original_neighbor[atom_to_job[a], atom_to_job[b]] = True
    for a, b in graph.workspace.parent_edges:
        i, j = atom_to_job[a], atom_to_job[b]
        consecutive[i, j] = consecutive[j, i] = True

    # With large layouts, retain a nearest incoming and outgoing message for
    # each direction pair in addition to every parent, boundary and risk edge.
    direction_near = np.zeros_like(travel, dtype=bool)
    if n > 1:
        nearest = travel.copy()
        nearest[np.arange(n), np.arange(n)] = np.inf
        for a in range(2):
            for b in range(2):
                direction_near[np.arange(n), nearest[:, :, a, b].argmin(axis=1), a, b] = True
                direction_near[nearest[:, :, a, b].argmin(axis=0), np.arange(n), a, b] = True

    def metric(x):
        return x[..., None, None]

    fields = (
        travel / graph.time_ref, travel * c.empty_speed / graph.length_ref,
        delta[..., 0] / span[0], delta[..., 1] / span[1], cosine, sine,
        np.abs(sine) <= eps, np.abs(cosine) <= eps, np.exp(-np.linalg.norm(delta, axis=-1) / dd),
        metric(same_parent), metric(consecutive), metric((region[:, None] != region[None]).any(-1)),
        metric(shared_pair), metric(cross_risk), metric(rail_risk), endpoint_risk(entry_delta),
        endpoint_risk(exit_delta), metric(gaps[..., 0] / span[0]), metric(gaps[..., 1] / span[1]),
        metric(original_neighbor), direction_near, metric(shared_near), 0., 0., 0.,
        0., metric(opposed), metric(same_rail & left),
    )
    attributes = np.stack(np.broadcast_arrays(*fields), axis=-1).astype(np.float32)
    message_edges = (original_neighbor | same_parent | consecutive | cross_risk | rail_risk
                     | shared_near | direction_near.any(axis=(2, 3)))
    if n <= 24:
        message_edges[:] = True
    np.fill_diagonal(message_edges, False)
    return attributes, np.nonzero(message_edges)


@dataclass
class Prefix:
    welds: torch.Tensor
    robots: torch.Tensor
    route_edges: torch.Tensor
    route_features: torch.Tensor
    route_relations: torch.Tensor
    actions: np.ndarray
    neighbors: torch.Tensor
    action_features: torch.Tensor


class DirectedWeldGraph:
    """An ownership-specific catalog of maximal legal jobs and four robots."""

    def __init__(self, workspace, owners):
        self.workspace = workspace
        w = workspace.numeric
        owners = np.asarray(owners)
        atoms = np.asarray(workspace.atom_nodes)
        if (owners.shape != atoms.shape or not np.issubdtype(owners.dtype, np.integer)
                or np.any((owners < 0) | (owners >= ROBOTS)) or not w.eligible[atoms, owners].all()):
            raise ValueError('each fixed atom must have one eligible owner')
        self.atomic_owners = numeric_owners(workspace, owners)
        by_robot = canonical_jobs(workspace, self.atomic_owners)
        self.jobs = np.concatenate(by_robot)
        self.owners = np.repeat(np.arange(ROBOTS), list(map(len, by_robot)))
        self.job_index = {node: i for i, node in enumerate(self.jobs)}
        self.points = w.points[self.jobs]
        self.starts, self.stops = w.fixed_starts[self.jobs], w.fixed_stops[self.jobs]
        self.parent = w.parent_index[self.jobs]
        self.parent_ids = tuple(w.parents[i].parent_id for i in self.parent)
        self.eligible = w.eligible[self.jobs]
        if not self.eligible[np.arange(len(self.jobs)), self.owners].all():
            raise ValueError('a merged job lost its fixed owner qualification')

        norm, config = workspace.normalization, workspace.config
        self.time_ref, self.length_ref = norm.time_ref, norm.length_ref
        self.origin = np.array([norm.x_bounds[0], norm.y_bounds[0]])
        self.span = np.array([norm.x_bounds[1], norm.y_bounds[1]]) - self.origin
        self.home = np.array([_home(r, config) for r in range(ROBOTS)])
        self.processing = w.processing[self.jobs] / self.time_ref
        self.total = np.bincount(self.owners, weights=self.processing, minlength=ROBOTS)
        self.robot_static = np.column_stack((np.eye(ROBOTS), np.eye(2)[np.arange(ROBOTS) // 2],
                                             self.xy(self.home))).astype(np.float32)
        direction = self.points[:, 1] - self.points[:, 0]
        length = np.linalg.norm(direction, axis=1)
        self.tangent = direction / length[:, None]

        low, high = config.by
        eps = config.numeric_epsilon
        y_min, y_max = self.points[:, :, 1].min(axis=1), self.points[:, :, 1].max(axis=1)
        shared = (y_min <= high + eps) & (y_max >= low - eps)
        below, above = y_min < low - eps, y_max > high + eps
        regions = np.stack((below, shared, above), axis=-1)
        connection = shared & (below | above)
        shared_eligible = self.eligible[:, :2].any(1) & self.eligible[:, 2:].any(1)
        y_cut, long_x, regional_cuts = _parent_geometry(workspace)
        tasks = [workspace.taskset.tasks[workspace.atom_index[node]] for node in w.atomic_nodes]
        u_start = np.array([tasks[i].u_start for i in self.starts])
        u_end = np.array([tasks[i - 1].u_end for i in self.stops])
        regional_long = []
        for pi, u, v in zip(self.parent, u_start, u_end):
            cuts = regional_cuts[pi]
            regional_long.append(any(min(v, hi) > max(u, lo) + eps
                                     and long_segment_count(math.dist(w.parents[pi].point(hi),
                                                                       w.parents[pi].point(lo))) > 1
                                     for lo, hi in zip(cuts, cuts[1:])))
        horizontal, vertical = np.abs(direction[:, 1]) <= eps, np.abs(direction[:, 0]) <= eps
        self.weld_static = np.column_stack((
            self.xy(self.points).reshape(len(self.jobs), 4), self.tangent, length / self.length_ref,
            self.processing, self.parent / max(1, len(w.parents) - 1), u_start, u_end,
            horizontal, vertical, ~(horizontal | vertical), regional_long, y_cut[self.parent],
            self.stops - self.starts > 1, long_x[self.parent], regions, shared & ~(below | above),
            connection & above, connection & below, shared_eligible, self.eligible, np.eye(ROBOTS)[self.owners],
        )).astype(np.float32)

        n = len(self.jobs)
        self.link_features = np.zeros((n + ROBOTS, n + ROBOTS, 2, 2, EDGE_DIM), np.float32)
        self.link_features[:n, :n], (source, target) = _directed_weld_edges(self, regions, shared, connection)
        self._home_links()
        node = np.arange(n + ROBOTS)
        weld, robot = np.nonzero(self.eligible)
        r_src, r_dst = np.nonzero(~np.eye(ROBOTS, dtype=bool))
        src = np.concatenate((source, weld, n + robot, n + r_src, node))
        dst = np.concatenate((target, n + robot, weld, n + r_dst, node))
        self.edges = torch.from_numpy(np.stack((src, dst)))
        self.relations = torch.from_numpy(np.repeat([WELD, ELIGIBLE, ROBOT, SELF],
                                                  [len(source), 2 * len(weld), len(r_src), len(node)]))
        self.edge_features = torch.from_numpy(self.link_features[src, dst].reshape(len(src), 4 * EDGE_DIM))

    def xy(self, point):
        return 2. * (point - self.origin) / self.span - 1.

    def _home_links(self):
        n = len(self.jobs)
        for r in range(ROBOTS):
            home = self.home[r]
            link = self.link_features[n + r, :n]
            travel = home_times(self.workspace.home_travel, self.workspace.numeric.fixed_starts,
                                self.workspace.numeric.fixed_stops, self.jobs, r) / self.time_ref
            dx, dy = ((self.points - home) / self.span).transpose(2, 0, 1)
            link[..., :4] = np.stack((travel, travel * self.time_ref * self.workspace.config.empty_speed
                                      / self.length_ref, dx, dy), axis=-1)[:, None]
            link[..., HOME_LINK] = 1.
            link[..., ELIGIBILITY_FEATURES] = np.column_stack((self.eligible[:, r], self.owners == r,
                                                             self.owners // 2 != r // 2))[:, None, None]
            reverse = self.link_features[:n, n + r]
            reverse[..., ROUTE_END] = 1.  # A terminal gap has no return-to-home MOVE.
            reverse[..., ELIGIBILITY_FEATURES] = link[..., ELIGIBILITY_FEATURES].transpose(0, 2, 1, 3)
        for r in range(ROBOTS):
            for s in range(ROBOTS):
                link = self.link_features[n + r, n + s]
                link[..., 2:4] = (self.home[s] - self.home[r]) / self.span
                link[..., WELD_EDGE_FEATURES.index('different_rail')] = r // 2 != s // 2
                link[..., WELD_EDGE_FEATURES.index('left_to_right')] = r // 2 == s // 2 and r < s

    def prefix(self, plan, estimate=None, *, feedback: State | None = None, score_actions=True):
        """Materialize a shared four-robot state. Prefixes require no TCP calls."""
        n = len(self.jobs)
        inserted = np.zeros((n, 3), np.float32)
        tails, tail_dir = self.home.copy(), np.zeros(ROBOTS)
        scheduled, moves, waiting = np.zeros(ROBOTS), np.zeros(ROBOTS), np.zeros(ROBOTS)
        has_tail = np.array([bool(row) for row in plan])
        route_src, route_dst, route_dir_src, route_dir_dst = [], [], [], []
        gaps = []
        for r, row in enumerate(plan):
            jobs, directions = np.divmod(np.asarray(row, np.int64), 2)
            prev = np.r_[n + r, jobs] * 2 + np.r_[0, directions]
            following = np.r_[jobs, n + r] * 2 + np.r_[directions, 0]
            gaps.append(np.stack((prev, following), axis=-1))
            if len(row):
                inserted[jobs] = np.column_stack((np.ones(len(row)), np.arange(len(row)) / max(1, len(row) - 1),
                                                  directions))
                tails[r], tail_dir[r] = self.points[jobs[-1], 1 - directions[-1]], directions[-1]
                scheduled[r] = self.processing[jobs].sum()
                moves[r] = self.link_features[jobs[:-1], jobs[1:], directions[:-1], directions[1:], TRAVEL].sum()
                route_src.extend(jobs[:-1])
                route_dst.extend(jobs[1:])
                route_dir_src.extend(directions[:-1])
                route_dir_dst.extend(directions[1:])
        remaining = (self.total - scheduled).clip(0.)
        valid = (feedback is not None and feedback.feasible
                 and self.tokens(feedback.routes, feedback.bits) == plan)
        if valid:
            waiting = np.array([ops[ops[:, 8] == 4, 0].sum() for ops in feedback.operations]) / self.time_ref
        if estimate is None:
            estimate = self.total + moves + waiting
        bottleneck = np.arange(ROBOTS) == np.argmax(estimate)
        robots = np.column_stack((self.robot_static, self.xy(tails), has_tail, tail_dir, scheduled, remaining,
                                  moves, waiting, np.full(ROBOTS, valid), estimate, bottleneck)).astype(np.float32)

        a, b, da, db = (np.asarray(seq, dtype=np.int64) for seq in
                        (route_src, route_dst, route_dir_src, route_dir_dst))
        route_edges = torch.from_numpy(np.stack((np.r_[a, b], np.r_[b, a])))
        route_features = torch.from_numpy(self.link_features[np.r_[a, b], np.r_[b, a],
                                                            np.r_[da, db], np.r_[db, da]])
        route_relations = torch.from_numpy(np.repeat([ROUTE_NEXT, ROUTE_PREV], len(a)))
        actions, neighbors, action_features = self._actions(inserted, gaps, remaining, scheduled) if score_actions else (
            np.empty((0, 4), np.int64), np.empty((0, 2), np.int64), np.empty((0, 10), np.float32))
        return Prefix(torch.from_numpy(np.column_stack((self.weld_static, inserted))), torch.from_numpy(robots),
                      route_edges, route_features, route_relations, actions,
                      torch.from_numpy(neighbors), torch.from_numpy(action_features))

    def _actions(self, inserted, gaps, remaining, scheduled):
        actions, neighbors, features = [], [], []
        for r, links in enumerate(gaps):
            jobs = np.flatnonzero((self.owners == r) & ~inserted[:, 0].astype(bool))
            count = len(links)
            job = np.repeat(jobs, 2 * count)
            position = np.tile(np.repeat(np.arange(count), 2), len(jobs))
            direction = np.tile([0, 1], len(jobs) * count)
            actions.append(np.column_stack((job, np.full(len(job), r), position, direction)))
            neighbors.append(links[position])
            context = np.r_[scheduled[r], np.where(np.arange(ROBOTS) != r, remaining, 0.)]
            features.append(np.column_stack((position / max(1, count - 1), direction,
                                            position == 0, position == count - 1, np.full(len(job), 1. / count),
                                            np.broadcast_to(context, (len(job), len(context))))))
        return np.concatenate(actions), np.concatenate(neighbors), np.concatenate(features).astype(np.float32)

    def arrays(self, plan):
        rows = [np.asarray(row, np.int64) for row in plan]
        return [self.jobs[row // 2] for row in rows], [row % 2 for row in rows]

    def tokens(self, routes, bits):
        return tuple(tuple(2 * self.job_index[n] + int(bit) for n, bit in zip(route, ds))
                     for route, ds in zip(routes, bits))


def insert(plan, action):
    job, robot, position, direction = map(int, action)
    row = plan[robot]
    new = row[:position] + (2 * job + direction,) + row[position:]
    return plan[:robot] + (new,) + plan[robot + 1:]


class EdgeConditionedAttention(nn.Module):
    """Incoming relational attention with a destination-gated edge value."""

    def __init__(self, hidden=64, heads=4):
        super().__init__()
        self.heads, self.width = heads, hidden // heads
        self.nodes = nn.Linear(hidden, hidden + 2 * heads)
        self.condition = nn.Linear(hidden, hidden + heads)
        self.destination_gate = nn.Linear(hidden, heads)

    def forward(self, x, edges, condition):
        source, target = edges
        size = self.heads * self.width
        val, src, dst = self.nodes(x).split((size, self.heads, self.heads), dim=1)
        edge_val, edge_logit = condition.split((size, self.heads), dim=1)
        logits = F.leaky_relu(src[source] + dst[target] + edge_logit, .2)
        index = target[:, None].expand(-1, self.heads)
        maximum = logits.new_full((len(x), self.heads), -torch.inf)
        maximum.scatter_reduce_(0, index, logits.detach(), reduce='amax', include_self=True)
        weights = (logits - maximum[target]).exp()
        denominator = weights.new_zeros((len(x), self.heads)).scatter_add_(0, index, weights)
        weights = weights / denominator[target]
        gate = self.destination_gate(x).sigmoid()[target, :, None]
        message = val[source].reshape(-1, self.heads, self.width) + gate * edge_val.reshape(
            -1, self.heads, self.width)
        out = val.new_zeros((len(x), self.heads, self.width))
        out.index_add_(0, target, message * weights[..., None])
        return out.reshape_as(val)


class DirectedRouteGAT(nn.Module):
    """Three message-passing layers and one policy for every insertion action."""

    def __init__(self):
        super().__init__()
        hidden, actions = 64, 32
        self.weld_in = nn.Linear(len(WELD_FEATURES), hidden)
        self.robot_in = nn.Linear(len(ROBOT_FEATURES), hidden)
        self.edge_in = nn.Linear(4 * EDGE_DIM, hidden, bias=False)
        self.route_in = nn.Linear(EDGE_DIM, hidden, bias=False)
        self.relation = nn.Embedding(6, hidden)
        self.layers = nn.ModuleList(EdgeConditionedAttention(hidden) for _ in range(3))
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in self.layers)
        self.dropout = nn.Dropout(.1)
        self.value = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))
        nn.init.constant_(self.value[-1].bias, -3.)
        self.feasible = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))
        self.pool = nn.Linear(2 * hidden, actions)
        self.robot_action = nn.Linear(hidden + 2, actions, bias=False)
        self.weld_action = nn.Linear(hidden, actions, bias=False)
        self.predecessor = nn.Linear(hidden, actions, bias=False)
        self.successor = nn.Linear(hidden, actions, bias=False)
        self.link = nn.Linear(EDGE_DIM, 2 * actions, bias=False)
        self.gap = nn.Linear(10, actions, bias=False)
        self.policy = nn.Sequential(nn.ELU(), nn.Linear(actions, 1))

    def prepare(self, graph):
        edge = self.edge_in(graph.edge_features) + self.relation(graph.relations)
        conditions = tuple(layer.condition(F.elu(edge)) for layer in self.layers)
        transitions = self.link(torch.from_numpy(graph.link_features)).chunk(2, dim=-1)
        return conditions, transitions

    def forward(self, graph, prefix, prepared):
        static, links = prepared
        edges = torch.cat((graph.edges, prefix.route_edges), dim=1)
        route = F.elu(self.route_in(prefix.route_features) + self.relation(prefix.route_relations))
        x = F.elu(torch.cat((self.weld_in(prefix.welds), self.robot_in(prefix.robots))))
        for layer, norm, cached in zip(self.layers, self.norm, static):
            condition = torch.cat((cached, layer.condition(route)))
            x = norm(x + self.dropout(F.elu(layer(x, edges, condition))))

        weld, robots = x[:-ROBOTS], x[-ROBOTS:]
        context = torch.cat((weld.mean(0), robots.mean(0)))
        robot_context = torch.cat((robots, weld.mean(0).expand(ROBOTS, -1)), dim=1)
        # Fixed welding/setup/post gives a lower bound per robot. Learn the
        # additional completion time from the native timelines.
        completion = F.softplus(self.value(robot_context).squeeze(-1)) + prefix.robots[:, PROCESSING].sum(1)
        feasible = self.feasible(context).squeeze(-1)
        if not len(prefix.actions):
            return None, completion, feasible
        job, robot, _, direction = torch.from_numpy(prefix.actions).unbind(1)
        prev, following = prefix.neighbors.unbind(1)
        a, da, b, db = prev // 2, prev % 2, following // 2, following % 2
        robot_state = torch.column_stack((robots, completion, (completion == completion.max()).to(x.dtype)))
        logits = self.policy(self.weld_action(weld)[job] + self.robot_action(robot_state)[robot]
                             + self.predecessor(x)[a] + self.successor(x)[b]
                             + links[0][a, job, da, direction] + links[1][job, b, direction, db]
                             + self.gap(prefix.action_features) + self.pool(context)).squeeze(-1)
        return logits, completion, feasible


@dataclass
class Rollout:
    actions: list
    potentials: list[float]
    estimates: list[np.ndarray]
    log_probability: float
    terminal: Plan
    state: State


@torch.inference_mode()
def sample_rollout(graph, model, prepared, generator):
    """The caller keeps the sampling policy and potential fixed across this rollout."""
    plan, estimate = EMPTY_PLAN, None
    actions, potentials, estimates, likelihood = [], [], [], []
    for _ in graph.jobs:
        prefix = graph.prefix(plan, estimate)
        logits, completion, _ = model(graph, prefix, prepared)
        logp = logits.log_softmax(0)
        pick = int(torch.multinomial(logp.exp(), 1, generator=generator))
        estimate = completion.numpy()
        potentials.append(-float(completion.max()))
        estimates.append(estimate)
        likelihood.append(float(logp[pick]))
        action = tuple(prefix.actions[pick].tolist())
        actions.append(action)
        plan = insert(plan, action)
    state, terminal = evaluate_plan(graph, plan)
    return Rollout(actions, potentials, estimates, float(np.mean(likelihood)), terminal, state)


def terminal_rewards(state, time_ref):
    return float(state.feasible), -state.value / time_ref if state.feasible else 0.


def native_rank(state):
    # FixedWorkspace can mark invalid numeric arrays even after a code-0 dispatch.
    return (0, 0., 0., 0.) if state.status is ScheduleStatus.NUMERIC_FAILURE else _state_score(state)


def shaped_rewards(potential, terminal_cmax_reward):
    """Gamma=1. The terminal potential is zero and Cmax enters once."""
    current = np.asarray(potential, dtype=np.float64)
    rewards = np.diff(np.r_[current, 0.])
    rewards[-1] += terminal_cmax_reward
    return rewards


def evaluate_plan(graph, plan):
    workspace, w = graph.workspace, graph.workspace.numeric
    routes, bits = graph.arrays(plan)
    if workspace._initial_conflicts(routes, bits):
        routes, bits = _repair_oriented_first(routes, bits, w.points, w.travel, w.parameters, len(w.processing))
    if not np.array_equal(ownership_of(workspace, routes), graph.atomic_owners):
        raise ValueError('route construction changed an atom owner')
    state = workspace.evaluate(routes, bits)
    if state.native_code is None:
        raise ValueError('completed plan did not reach native TCP')
    return state, graph.tokens(state.routes, state.bits)


@dataclass
class BeamCandidate:
    state: State
    plan: Plan
    terminal: Plan
    predicted_completion: np.ndarray
    feasibility: float


@torch.inference_mode()
def beam_candidates(graph, model, width=BEAM_WIDTH, *, remaining_budget=BEAM_WIDTH):
    if not 1 <= width <= BEAM_WIDTH or not 0 <= remaining_budget <= BEAM_WIDTH:
        raise ValueError('beam width and TCP budget must fit the six-candidate limit')
    if not remaining_budget:
        return []
    prepared = model.prepare(graph)
    beam = [(0., EMPTY_PLAN, None)]
    for _ in graph.jobs:
        expanded = {}
        for score, plan, estimate in beam:
            prefix = graph.prefix(plan, estimate)
            logits, completion, _ = model(graph, prefix, prepared)
            logp = logits.log_softmax(0).numpy()
            for index in np.argsort(-logp, kind='stable')[:width]:
                new_plan = insert(plan, prefix.actions[index])
                candidate = score + float(logp[index])
                if new_plan not in expanded or candidate > expanded[new_plan][0]:
                    expanded[new_plan] = (candidate, new_plan, completion.numpy())
        beam = sorted(expanded.values(), key=lambda member: -member[0])[:width]
    result, evaluated = [], set()
    for _, plan, estimate in beam[:remaining_budget]:
        state, terminal = evaluate_plan(graph, plan)
        if terminal in evaluated:
            continue
        evaluated.add(terminal)
        # Terminal heads see the route genes, without leaking native WAIT
        # or completion into the predictions used for error measurement.
        prefix = graph.prefix(terminal, estimate, score_actions=False)
        _, predicted, logit = model(graph, prefix, prepared)
        completion = predicted.numpy() * graph.time_ref
        feasibility = float(logit.sigmoid())
        result.append(BeamCandidate(state, plan, terminal, completion, feasibility))
    return result


def best_candidate(candidates):
    return max(candidates, key=lambda candidate: native_rank(candidate.state))

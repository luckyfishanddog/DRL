"""Per-robot route-sequence decoder conditioned on a frozen assignment.

The decoder consumes a *fixed* robot ownership and may only permute/direct the
canonical merged jobs owned by each robot.  It never changes ownership.  A
causal transformer produces the state after the already selected jobs; a
pointer head scores every remaining (job, direction) pair using the geometry of
the transition from the previous job.  Training is teacher forced on the saved
HGA-K5 routes.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

JOB_FEATURE_DIM = 73
MAX_JOBS = 256


def canonical_jobs(workspace, owners):
    """Materialise the maximal owned atom runs exactly like _merge_fixed_arrays."""
    w = workspace.numeric
    owners = np.asarray(owners, dtype=np.int64)
    count = len(owners)
    result = [[] for _ in range(4)]
    atom = 0
    while atom < count:
        end = atom + 1
        while end < count and owners[end] == owners[atom] and w.fixed_lookup[atom, end + 1] >= 0:
            end += 1
        node = int(w.fixed_lookup[atom, end])
        if node < 0:
            raise ValueError("owned atom run is not a legal fixed merged job")
        result[int(owners[atom])].append(node)
        atom = end
    return [np.asarray(sorted(row), dtype=np.int64) for row in result]


def job_features(prefix, points, processing, eligible_count, u_start, u_end,
                 starts, stops, jobs, time_ref, length_ref, bounds):
    """Build the static per-job feature matrix from cached layout arrays."""
    jobs = np.asarray(jobs, dtype=np.int64)
    lo, hi = np.asarray(starts)[jobs], np.asarray(stops)[jobs]
    mean = (prefix[hi] - prefix[lo]) / (hi - lo)[:, None]
    pts = points[jobs].reshape(-1, 4)
    origin = np.asarray((bounds[0][0], bounds[1][0]), dtype=np.float32)
    span = np.asarray((bounds[0][1] - bounds[0][0], bounds[1][1] - bounds[1][0]), dtype=np.float32)
    coords = 2. * (pts - np.tile(origin, 2)) / np.tile(span, 2) - 1.
    length = np.linalg.norm(points[jobs, 1] - points[jobs, 0], axis=1) / length_ref
    feature = np.column_stack((
        mean, coords, length, processing[jobs] / time_ref,
        u_start[lo], u_end[hi - 1], eligible_count[jobs],
    )).astype(np.float32)
    if feature.shape[1] != JOB_FEATURE_DIM:
        raise ValueError("unexpected job feature width")
    return feature


def home_times(home_travel, starts, stops, jobs, robot):
    """Approach time from the robot home to each job under either direction."""
    jobs = np.asarray(jobs, dtype=np.int64)
    return np.stack((home_travel[robot, np.asarray(starts)[jobs], 0],
                     home_travel[robot, np.asarray(stops)[jobs] - 1, 1]), axis=1).astype(np.float32)


class RouteTransformerDecoder(nn.Module):
    """Causal pointer decoder over the jobs of one robot."""

    def __init__(self, hidden=64, heads=4, layers=2, feedforward=128, direction=8,
                 time_ref=1., empty_speed=1., span=(20., 12.)):
        super().__init__()
        self.hidden = hidden
        self.time_ref = float(time_ref)
        self.empty_speed = float(empty_speed)
        self.span = tuple(map(float, span))
        self.job = nn.Sequential(nn.Linear(JOB_FEATURE_DIM, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        self.robot = nn.Linear(hidden, hidden)
        self.context = nn.Linear(JOB_FEATURE_DIM, hidden)
        self.start = nn.Parameter(torch.zeros(hidden))
        self.direction = nn.Embedding(2, direction)
        self.token = nn.Linear(hidden + direction, hidden)
        self.position = nn.Embedding(MAX_JOBS + 1, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, feedforward, dropout=0., batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.query = nn.Linear(3 * hidden, hidden)
        self.direction_query = nn.Embedding(2, hidden)
        self.job_direction = nn.Sequential(nn.Linear(hidden + direction, 16), nn.ELU(), nn.Linear(16, 1))
        self.relation = nn.Sequential(nn.Linear(6, 8), nn.ELU(), nn.Linear(8, 1))

    @staticmethod
    def _causal(length, device):
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def _state(self, tokens, padding):
        return self.encoder(tokens, mask=self._causal(tokens.shape[1], tokens.device),
                            src_key_padding_mask=padding)

    def _scores(self, query, key, points, parent, u_start, u_end, home_time, home_xy,
                previous_job, previous_direction, first):
        batch, steps, hidden = query.shape
        jobs = key.shape[1]
        device = query.device
        safe = previous_job.clamp(min=0)
        rows = torch.arange(batch, device=device)[:, None]
        columns = torch.arange(steps, device=device)[None, :]
        pairs = points[rows, safe]
        previous_point = pairs[rows, columns, 1 - previous_direction]
        previous_point = torch.where((previous_job < 0)[:, :, None], home_xy[:, None, :], previous_point)
        difference = points[:, None, :, :, :] - previous_point[:, :, None, None, :]
        distance = difference.norm(dim=-1) / self.empty_speed / self.time_ref
        distance = torch.where(first[:, :, None, None].bool(), home_time[:, None, :, :] / self.time_ref, distance)
        dx = difference[..., 0] / self.span[0]
        dy = difference[..., 1] / self.span[1]
        parent_same = (parent[:, None, :] == parent.gather(1, safe)[:, :, None]).float()
        parent_same = torch.where(first[:, :, None].bool(), torch.zeros_like(parent_same), parent_same)
        previous_u = torch.where(previous_direction == 0, u_end.gather(1, safe), u_start.gather(1, safe))
        previous_u = torch.where(previous_job < 0, torch.zeros_like(previous_u), previous_u)
        entry_u = torch.stack((u_start, u_end), dim=2)
        gap = (entry_u[:, None, :, :] - previous_u[:, :, None, None]).abs()
        relation = torch.stack((distance, first[:, :, None, None].expand_as(distance), dx, dy,
                                parent_same[:, :, :, None].expand_as(gap), gap), dim=-1)
        direction_query = query[:, :, None, :] + self.direction_query.weight[None, None, :, :]
        base = torch.einsum("btdh,bjh->btdj", direction_query, key) / math.sqrt(hidden)
        base = base.permute(0, 1, 3, 2)
        direction = self.direction.weight[None, None, :, :].expand(batch, jobs, 2, -1)
        jobs_direction = self.job_direction(torch.cat(
            (key[:, :, None, :].expand(batch, jobs, 2, hidden), direction), dim=-1)).squeeze(-1)
        return base + jobs_direction[:, None, :, :] + self.relation(relation).squeeze(-1)

    def forward(self, batch):
        feature, points = batch["feature"], batch["points"]
        key = self.job(feature)
        target, directions, length = batch["target"], batch["direction"], batch["length"]
        batch_size, steps = target.shape
        context = self.context(batch["context"])
        tokens = (self.start[None, :] + self.robot(batch["robot"]) + context)[:, None, :]
        if steps > 1:
            selected = key.gather(1, target[:, :steps - 1, None].expand(batch_size, steps - 1, self.hidden))
            token = self.token(torch.cat((selected, self.direction(directions[:, :steps - 1])), dim=-1))
            token = token + self.position(torch.arange(1, steps, device=feature.device))[None, :, :]
            tokens = torch.cat((tokens, token), dim=1)
        padding = torch.arange(steps, device=feature.device)[None, :] > (length[:, None] - 1)
        hidden = self._state(tokens, padding)
        query = self.query(torch.cat((hidden, batch["robot"][:, None, :].expand(batch_size, steps, self.hidden),
                                      context[:, None, :].expand(batch_size, steps, self.hidden)), dim=-1))
        previous_job = torch.cat((torch.full((batch_size, 1), -1, dtype=torch.long, device=feature.device),
                                  target[:, :-1]), dim=1)
        previous_direction = torch.cat((torch.zeros((batch_size, 1), dtype=torch.long, device=feature.device),
                                        directions[:, :-1]), dim=1)
        first = torch.arange(steps, device=feature.device)[None, :].eq(0).float()
        scores = self._scores(query, key, points, batch["parent"], batch["u_start"], batch["u_end"],
                              batch["home_time"], batch["home_xy"], previous_job,
                              previous_direction, first)
        onehot = torch.zeros(batch_size, steps, key.shape[1], device=feature.device)
        onehot.scatter_(2, target[:, :, None], 1.)
        used = onehot.cumsum(1) - onehot
        legal = used.lt(.5) & batch["job_mask"][:, None, :]
        legal = legal & (torch.arange(steps, device=feature.device)[None, :] < length[:, None])[:, :, None]
        logits = scores.masked_fill(~legal[:, :, :, None], -torch.inf).reshape(batch_size * steps, -1)
        labels = (target * 2 + directions).reshape(-1)
        weight = batch["weight"][:, None].expand(batch_size, steps).reshape(-1)
        valid = (torch.arange(steps, device=feature.device)[None, :] < length[:, None]).reshape(-1)
        loss = F.cross_entropy(logits[valid], labels[valid], reduction="none")
        total = (loss * weight[valid]).sum() / weight[valid].sum().clamp_min(1.)
        with torch.no_grad():
            predicted = logits[valid].argmax(dim=1)
            correct = predicted.eq(labels[valid])
            jobs_correct = predicted.div(2, rounding_mode="floor").eq(target.reshape(-1)[valid])
        return total, correct.sum(), jobs_correct.sum(), valid.sum(), weight[valid].sum()

    @torch.no_grad()
    def decode(self, feature, points, parent, u_start, u_end, home_time, home_xy, robot, context,
               job_mask=None):
        """Return the chosen job order and per-job directions for one lane."""
        feature = torch.as_tensor(feature, dtype=torch.float32)
        key = self.job(feature)
        jobs = len(feature)
        device = feature.device
        context_feature = self.context(torch.as_tensor(context, dtype=torch.float32))
        start = self.start + self.robot(torch.as_tensor(robot, dtype=torch.float32)) + context_feature
        tokens = [start]
        order, directions = [], []
        points = torch.as_tensor(points, dtype=torch.float32)[None]
        parent = torch.as_tensor(parent, dtype=torch.long)[None]
        u_start = torch.as_tensor(u_start, dtype=torch.float32)[None]
        u_end = torch.as_tensor(u_end, dtype=torch.float32)[None]
        home_time = torch.as_tensor(home_time, dtype=torch.float32)[None]
        home_xy = torch.as_tensor(home_xy, dtype=torch.float32)[None]
        robot = torch.as_tensor(robot, dtype=torch.float32)[None]
        context_feature = context_feature[None]
        available = torch.ones(jobs, dtype=torch.bool, device=device)
        if job_mask is not None:
            available = torch.as_tensor(job_mask, dtype=torch.bool)
        for step in range(jobs):
            hidden = self._state(torch.stack(tokens, dim=0)[None], None)[:, -1]
            query = self.query(torch.cat((hidden, robot, context_feature), dim=-1))[:, None, :]
            previous_job = torch.full((1, 1), order[-1] if order else -1, dtype=torch.long, device=device)
            previous_direction = torch.full((1, 1), directions[-1] if directions else 0, dtype=torch.long,
                                            device=device)
            first = torch.full((1, 1), 0. if order else 1., dtype=torch.float32, device=device)
            scores = self._scores(query, key[None], points, parent, u_start, u_end, home_time, home_xy,
                                  previous_job, previous_direction, first)
            scores = scores[0, 0].masked_fill(~available[:, None], -torch.inf)
            flat = int(scores.reshape(-1).argmax())
            job, direction = divmod(flat, 2)
            if not bool(available[job]):
                raise RuntimeError("route decoder selected an unavailable job")
            order.append(job)
            directions.append(direction)
            available[job] = False
            token = self.token(torch.cat((key[job], self.direction.weight[direction]), dim=-1))
            tokens.append(token + self.position.weight[step + 1])
        return order, directions


def load_decoder(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]["model"]
    model = RouteTransformerDecoder(**settings)
    model.load_state_dict(checkpoint["best_state"])
    return model.eval(), checkpoint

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
        gap = torch.where(first[:, :, None, None].bool(), torch.zeros_like(gap), gap)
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


class SharedStateRouteDecoder(nn.Module):
    """Four fixed-owner routes with synchronous, history-only state exchange.

    A round emits at most one directed job per robot. All four queries see
    the same previous global state. Only after all choices are made are the
    local states, endpoints and remaining-job summaries shared for the next
    round. These rounds impose no physical TCP precedence.
    """

    def __init__(self, hidden=64, time_ref=1., empty_speed=.2, span=(20., 12.)):
        super().__init__()
        self.hidden, self.time_ref = hidden, float(time_ref)
        self.empty_speed, self.span = float(empty_speed), tuple(span)
        self.job = nn.Sequential(nn.Linear(JOB_FEATURE_DIM, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        self.robot = nn.Linear(64, hidden)
        self.initial = nn.Linear(2 * hidden, hidden)
        self.global_state = nn.Sequential(nn.Linear(4 * (2 * hidden + 8), hidden), nn.Tanh())
        self.query = nn.Linear(2 * hidden, hidden)
        self.direction = nn.Embedding(2, hidden)
        self.transition = nn.Sequential(nn.Linear(6, 16), nn.ELU(), nn.Linear(16, 1))
        self.update = nn.GRUCell(2 * hidden, hidden)

    def transition_features(self, batch, previous, directions):
        """Return distance, first, dx, dy, parent_same, gap for both entries."""
        points = batch['points']
        count, jobs = points.shape[:2]
        rows = torch.arange(count, device=points.device)[:, None]
        first = previous.lt(0)
        safe = previous.clamp_min(0)
        exit_point = points[rows, safe, 1 - directions]
        exit_point = torch.where(first[..., None], batch['home_xy'], exit_point)
        difference = points[:, None] - exit_point[:, :, None, None]
        distance = difference.norm(dim=-1) / self.empty_speed
        distance = torch.where(first[:, :, None, None], batch['home_time'], distance) / self.time_ref
        previous_parent = batch['parent'].gather(1, safe)
        same = batch['parent'][:, None].eq(previous_parent[:, :, None]) & ~first[:, :, None]
        previous_u = torch.where(directions.eq(0), batch['u_end'].gather(1, safe),
                                 batch['u_start'].gather(1, safe))
        entry_u = torch.stack((batch['u_start'], batch['u_end']), dim=-1)
        gap = (entry_u[:, None] - previous_u[:, :, None, None]).abs()
        gap = torch.where(first[:, :, None, None], torch.zeros_like(gap), gap)
        return torch.stack((distance, first[:, :, None, None].expand(count, 4, jobs, 2).float(),
                            difference[..., 0] / self.span[0], difference[..., 1] / self.span[1],
                            same[..., None].expand_as(gap).float(), gap), dim=-1)

    def _global(self, batch, key, local, available, previous, directions,
                prefix_processing_time, prefix_empty_travel_time):
        count = len(key)
        owned = (batch['owner'][:, None].eq(torch.arange(4, device=key.device)[None, :, None])
                 & batch['job_mask'][:, None])
        remaining = available[:, None] & owned
        number = remaining.sum(-1, keepdim=True)
        pool = torch.einsum('brn,bnh->brh', remaining.to(key.dtype), key) / number.clamp_min(1)
        rows = torch.arange(count, device=key.device)[:, None]
        first = previous.lt(0)
        endpoint = batch['points'][rows, previous.clamp_min(0), 1 - directions]
        endpoint = torch.where(first[..., None], batch['home_xy'], endpoint)
        scale = key.new_tensor(self.span)
        total = owned.sum(-1, keepdim=True).clamp_min(1)
        fraction = number / total
        processing = batch['feature'][..., 69]
        work = (remaining * processing[:, None]).sum(-1, keepdim=True)
        geometry = torch.cat((endpoint / scale, directions[..., None].float(), first[..., None].float(),
                              fraction, work, prefix_processing_time[..., None],
                              prefix_empty_travel_time[..., None]), dim=-1)
        return self.global_state(torch.cat((local, pool, geometry), dim=-1).reshape(count, -1))

    def rollout(self, batch, *, teacher=False, sample=False, generator=None):
        """Return Bx4xT targets and log probabilities normalized by job count."""
        key = self.job(batch['feature'])
        count, jobs = key.shape[:2]
        robot_ids = torch.arange(4, device=key.device)
        owned = batch['owner'][:, None].eq(robot_ids[None, :, None]) & batch['job_mask'][:, None]
        lengths = owned.sum(-1)
        mean = torch.einsum('brn,bnh->brh', owned.to(key.dtype), key) / lengths[..., None].clamp_min(1)
        local = torch.tanh(self.initial(torch.cat((self.robot(batch['robot']), mean), dim=-1)))
        previous = torch.full((count, 4), -1, dtype=torch.long, device=key.device)
        direction = torch.zeros_like(previous)
        available = batch['job_mask'].clone()
        # Both prefixes use time_ref, just like remaining processing and the
        # transition time. These are construction times, without TCP waiting.
        prefix_processing_time = key.new_zeros((count, 4))
        prefix_empty_travel_time = key.new_zeros((count, 4))
        global_state = self._global(batch, key, local, available, previous, direction,
                                    prefix_processing_time, prefix_empty_travel_time)
        targets, bits, probabilities = [], [], []
        correct = key.new_zeros(())
        jobs_correct = key.new_zeros(())
        rows = torch.arange(count, device=key.device)[:, None]
        for step in range(int(lengths.max())):
            active = lengths.gt(step)
            query = self.query(torch.cat((local, global_state[:, None].expand(-1, 4, -1)), dim=-1))
            query = query[:, :, None] + self.direction.weight[None, None]
            scores = torch.einsum('brdh,bnh->brnd', query, key) / math.sqrt(self.hidden)
            relation = self.transition_features(batch, previous, direction)
            scores = scores + self.transition(relation).squeeze(-1)
            legal = owned & available[:, None]
            scores = scores.masked_fill(~legal[..., None], -torch.inf).flatten(-2)
            scores = torch.where(active[..., None], scores, torch.zeros_like(scores))
            log_probs = scores.log_softmax(-1)
            if teacher:
                target = batch['target'][:, :, step]
                bit = batch['direction'][:, :, step]
                if (active & ~legal.gather(2, target[..., None]).squeeze(-1)).any():
                    raise ValueError('teacher sequence repeats a job or changes fixed ownership')
                if ((bit < 0) | (bit > 1)).any():
                    raise ValueError('direction must be 0 or 1')
                choice = target * 2 + bit
                predicted = scores.argmax(-1)
                correct = correct + (predicted.eq(choice) & active).sum()
                jobs_correct = jobs_correct + (predicted.div(2, rounding_mode='floor').eq(target) & active).sum()
            else:
                choice = (torch.multinomial(log_probs.exp().reshape(-1, jobs * 2), 1, generator=generator)
                          .reshape(count, 4) if sample else scores.argmax(-1))
                target, bit = choice.div(2, rounding_mode='floor'), choice % 2
            probabilities.append(log_probs.gather(2, choice[..., None]).squeeze(-1) * active)
            targets.append(target)
            bits.append(bit)
            prefix_processing_time = prefix_processing_time + torch.where(
                active, batch['feature'][..., 69].gather(1, target), 0.)
            prefix_empty_travel_time = prefix_empty_travel_time + torch.where(
                active, relation[rows, robot_ids[None], target, bit, 0], 0.)
            selected = key[rows, target]
            new_local = self.update(torch.cat((selected, self.direction(bit)), dim=-1).reshape(-1, 2 * self.hidden),
                                    local.reshape(-1, self.hidden)).reshape(count, 4, self.hidden)
            local = torch.where(active[..., None], new_local, local)
            previous = torch.where(active, target, previous)
            direction = torch.where(active, bit, direction)
            # Padded lanes must never clear another lane's job zero.
            consumed = torch.zeros_like(available, dtype=torch.long)
            consumed.scatter_add_(1, target, active.long())
            available = available & consumed.eq(0)
            global_state = self._global(batch, key, local, available, previous, direction,
                                        prefix_processing_time, prefix_empty_travel_time)
        total = lengths.sum(-1).clamp_min(1)
        logp = torch.stack(probabilities, dim=-1).sum((1, 2)) / total
        return dict(target=torch.stack(targets, dim=-1), direction=torch.stack(bits, dim=-1),
                    length=lengths, logp=logp, correct=correct, jobs_correct=jobs_correct,
                    tokens=lengths.sum())

    def forward(self, batch):
        return self.rollout(batch, teacher=True)


class JointRouteDecoder(nn.Module):
    """One autoregressive sequence over all four robots' merged jobs.

    The next action is a (job, direction) pair; the job's frozen owner decides
    which robot route is extended.  At every step the model sees all remaining
    jobs and the four robots' last jobs/directions, so it learns the complete
    four-robot route combination rather than four independent orderings.
    """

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
        self.token = nn.Linear(2 * hidden + direction, hidden)
        self.position = nn.Embedding(MAX_JOBS + 1, hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, feedforward, dropout=0., batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.query = nn.Linear(2 * hidden, hidden)
        self.direction_query = nn.Embedding(2, hidden)
        self.job_direction = nn.Sequential(nn.Linear(hidden + direction, 16), nn.ELU(), nn.Linear(16, 1))
        self.relation = nn.Sequential(nn.Linear(6, 8), nn.ELU(), nn.Linear(8, 1))

    @staticmethod
    def _causal(length, device):
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def _state(self, tokens, padding=None):
        return self.encoder(tokens, mask=self._causal(tokens.shape[1], tokens.device),
                            src_key_padding_mask=padding)

    def _prefix(self, target, direction, owner):
        batch, steps = target.shape
        device = target.device
        last_job = torch.full((batch, 4), -1, dtype=torch.long, device=device)
        last_direction = torch.zeros((batch, 4), dtype=torch.long, device=device)
        previous_job = torch.zeros((batch, steps, 4), dtype=torch.long, device=device)
        previous_direction = torch.zeros((batch, steps, 4), dtype=torch.long, device=device)
        for step in range(steps):
            previous_job[:, step] = last_job
            previous_direction[:, step] = last_direction
            robot = owner.gather(1, target[:, step:step + 1])
            last_job.scatter_(1, robot, target[:, step:step + 1])
            last_direction.scatter_(1, robot, direction[:, step:step + 1])
        return previous_job, previous_direction

    def _scores(self, query, key, points, parent, u_start, u_end, home_time, home_xy,
                owner, previous_job, previous_direction):
        batch, steps, hidden = query.shape
        jobs = key.shape[1]
        device = query.device
        rows = torch.arange(batch, device=device)[:, None, None]
        owner_index = owner[:, None, :].expand(batch, steps, jobs)
        previous_job = previous_job.gather(2, owner_index)
        previous_direction = previous_direction.gather(2, owner_index)
        first = previous_job < 0
        safe = previous_job.clamp(min=0)
        previous_point = points[rows, safe, 1 - previous_direction]
        origin = home_xy[:, None, :, :].expand(batch, steps, 4, 2)
        origin = origin.gather(2, owner_index[:, :, :, None].expand(batch, steps, jobs, 2))
        previous_point = torch.where(first[:, :, :, None], origin, previous_point)
        difference = points[:, None, :, :, :] - previous_point[:, :, :, None, :]
        distance = difference.norm(dim=-1) / self.empty_speed / self.time_ref
        home = home_time.gather(1, owner[:, None, :, None].expand(batch, 1, jobs, 2))
        home = home.expand(batch, steps, jobs, 2)
        distance = torch.where(first[:, :, :, None], home / self.time_ref, distance)
        dx = difference[..., 0] / self.span[0]
        dy = difference[..., 1] / self.span[1]
        flat = safe.reshape(batch * steps, jobs)
        parent_flat = parent[:, None, :].expand(batch, steps, jobs).reshape(batch * steps, jobs)
        previous_parent = parent_flat.gather(1, flat).reshape(batch, steps, jobs)
        parent_same = (parent[:, None, :] == previous_parent).float()
        parent_same = torch.where(first, torch.zeros_like(parent_same), parent_same)
        end_flat = u_end[:, None, :].expand(batch, steps, jobs).reshape(batch * steps, jobs)
        start_flat = u_start[:, None, :].expand(batch, steps, jobs).reshape(batch * steps, jobs)
        end_values = end_flat.gather(1, flat).reshape(batch, steps, jobs)
        start_values = start_flat.gather(1, flat).reshape(batch, steps, jobs)
        previous_u = torch.where(previous_direction == 0, end_values, start_values)
        entry_u = torch.stack((u_start, u_end), dim=2)
        gap = (entry_u[:, None, :, :] - previous_u[:, :, :, None]).abs()
        gap = torch.where(first[:, :, :, None], torch.zeros_like(gap), gap)
        relation = torch.stack((distance, first[:, :, :, None].float().expand_as(distance), dx, dy,
                                parent_same[:, :, :, None].expand_as(distance), gap), dim=-1)
        direction_query = query[:, :, None, :] + self.direction_query.weight[None, None, :, :]
        base = torch.einsum("btdh,bjh->btdj", direction_query, key) / math.sqrt(hidden)
        base = base.permute(0, 1, 3, 2)
        direction = self.direction.weight[None, None, :, :].expand(batch, jobs, 2, -1)
        jobs_direction = self.job_direction(torch.cat(
            (key[:, :, None, :].expand(batch, jobs, 2, hidden), direction), dim=-1)).squeeze(-1)
        return base + jobs_direction[:, None, :, :] + self.relation(relation).squeeze(-1)

    def _logits(self, batch):
        feature, points = batch["feature"], batch["points"]
        key = self.job(feature)
        target, directions, length = batch["target"], batch["direction"], batch["length"]
        batch_size, steps = target.shape
        context = self.context(batch["context"])
        robot = batch["robot"]
        owner = batch["owner"]
        tokens = (self.start[None, :] + context)[:, None, :]
        if steps > 1:
            selected = key.gather(1, target[:, :steps - 1, None].expand(batch_size, steps - 1, self.hidden))
            selected_owner = owner.gather(1, target[:, :steps - 1])
            token = self.token(torch.cat((selected, self.direction(directions[:, :steps - 1]),
                                          robot.gather(1, selected_owner[:, :, None].expand(
                                              batch_size, steps - 1, self.hidden))), dim=-1))
            token = token + self.position(torch.arange(1, steps, device=feature.device))[None, :, :]
            tokens = torch.cat((tokens, token), dim=1)
        padding = torch.arange(steps, device=feature.device)[None, :] > (length[:, None] - 1)
        hidden = self._state(tokens, padding)
        query = self.query(torch.cat((hidden, context[:, None, :].expand(batch_size, steps, self.hidden)), dim=-1))
        previous_job, previous_direction = self._prefix(target, directions, owner)
        return self._scores(query, key, points, batch["parent"], batch["u_start"], batch["u_end"],
                            batch["home_time"], batch["home_xy"], owner, previous_job, previous_direction)

    def forward(self, batch):
        feature = batch["feature"]
        target, directions, length = batch["target"], batch["direction"], batch["length"]
        batch_size, steps = target.shape
        scores = self._logits(batch)
        onehot = torch.zeros(batch_size, steps, feature.shape[1], device=feature.device)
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

    def sequence_log_prob(self, batch):
        target, directions, length = batch["target"], batch["direction"], batch["length"]
        scores = self._logits(batch)
        logits = scores.reshape(target.shape[0], target.shape[1], -1)
        chosen = logits.gather(2, (target * 2 + directions)[:, :, None]).squeeze(2)
        mask = torch.arange(target.shape[1], device=target.device)[None, :] < length[:, None]
        return (chosen * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

    @torch.no_grad()
    def generate_prefix(self, batch, steps):
        feature, key = batch["feature"], self.job(batch["feature"])
        batch_size, jobs = feature.shape[0], feature.shape[1]
        device = feature.device
        context = self.context(batch["context"])
        tokens = (self.start[None, :] + context)[:, None, :]
        hidden = self._state(tokens, None)[:, 0]
        query = self.query(torch.cat((hidden, context), dim=-1))[:, None, :]
        previous_job = torch.full((batch_size, 1, 4), -1, dtype=torch.long, device=device)
        previous_direction = torch.zeros((batch_size, 1, 4), dtype=torch.long, device=device)
        scores = self._scores(query, key, batch["points"], batch["parent"], batch["u_start"],
                              batch["u_end"], batch["home_time"], batch["home_xy"], batch["owner"],
                              previous_job, previous_direction)[:, 0]
        selected = torch.zeros(batch_size, jobs, dtype=torch.bool, device=device)
        jobs_out, directions_out = [], []
        for step in range(steps):
            if step:
                target = torch.stack(jobs_out, dim=1)
                direction = torch.stack(directions_out, dim=1)
                dummy = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
                target = torch.cat((target, dummy), dim=1)
                direction = torch.cat((direction, dummy), dim=1)
                length = torch.full((batch_size,), step + 1, dtype=torch.long, device=device)
                scores = self._logits(dict(batch, target=target, direction=direction, length=length))[:, step]
            scores = scores.masked_fill(selected[:, :, None], -torch.inf)
            flat = scores.reshape(batch_size, -1).argmax(dim=1)
            job = flat.div(2, rounding_mode="floor")
            direction = flat.remainder(2)
            jobs_out.append(job)
            directions_out.append(direction)
            selected.scatter_(1, job[:, None], True)
        return torch.stack(jobs_out, dim=1), torch.stack(directions_out, dim=1)

    @torch.no_grad()
    def decode(self, feature, points, parent, u_start, u_end, home_time, home_xy, owner,
               robot, context):
        feature = torch.as_tensor(feature, dtype=torch.float32)
        points = torch.as_tensor(points, dtype=torch.float32)
        parent = torch.as_tensor(parent, dtype=torch.long)
        u_start = torch.as_tensor(u_start, dtype=torch.float32)
        u_end = torch.as_tensor(u_end, dtype=torch.float32)
        home_time = torch.as_tensor(home_time, dtype=torch.float32)
        home_xy = torch.as_tensor(home_xy, dtype=torch.float32)
        owner = torch.as_tensor(owner, dtype=torch.long)
        robot = torch.as_tensor(robot, dtype=torch.float32)
        context = torch.as_tensor(context, dtype=torch.float32)
        key = self.job(feature)
        jobs = len(feature)
        context_feature = self.context(context)
        start = self.start + context_feature
        tokens = [start]
        previous_job = torch.full((1, 4), -1, dtype=torch.long)
        previous_direction = torch.zeros((1, 4), dtype=torch.long)
        available = torch.ones(jobs, dtype=torch.bool)
        order, directions = [], []
        for step in range(jobs):
            hidden = self._state(torch.stack(tokens, dim=0)[None])[:, -1]
            query = self.query(torch.cat((hidden, context_feature[None]), dim=-1))[:, None, :]
            scores = self._scores(query, key[None], points[None], parent[None], u_start[None],
                                  u_end[None], home_time[None], home_xy[None], owner[None],
                                  previous_job[:, None, :], previous_direction[:, None, :])
            scores = scores[0, 0].masked_fill(~available[:, None], -torch.inf)
            flat = int(scores.reshape(-1).argmax())
            job, direction = divmod(flat, 2)
            if not bool(available[job]):
                raise RuntimeError("joint decoder selected an unavailable job")
            order.append(job)
            directions.append(direction)
            available[job] = False
            robot_owner = int(owner[job])
            previous_job[0, robot_owner] = job
            previous_direction[0, robot_owner] = direction
            token = self.token(torch.cat((key[job], self.direction.weight[direction], robot[robot_owner])))
            tokens.append(token + self.position.weight[step + 1])
        routes = [[] for _ in range(4)]
        bits = [[] for _ in range(4)]
        for job, direction in zip(order, directions, strict=True):
            robot_owner = int(owner[job])
            routes[robot_owner].append(job)
            bits[robot_owner].append(direction)
        return [np.asarray(row, np.int64) for row in routes], [np.asarray(row, np.int64) for row in bits]


class JointPointerDecoder(JointRouteDecoder):
    """GRU pointer over the joint four-robot action sequence.

    Inherits the tested candidate scoring from ``JointRouteDecoder`` but uses
    one recurrent state instead of a transformer, which keeps inference fast
    enough for the original 16-candidate initialization budget.
    """

    def __init__(self, hidden=64, direction=8, time_ref=1., empty_speed=1., span=(20., 12.)):
        nn.Module.__init__(self)
        self.hidden = hidden
        self.time_ref = float(time_ref)
        self.empty_speed = float(empty_speed)
        self.span = tuple(map(float, span))
        self.job = nn.Sequential(nn.Linear(JOB_FEATURE_DIM, hidden), nn.ELU(), nn.Linear(hidden, hidden))
        self.robot = nn.Linear(hidden, hidden)
        self.context = nn.Linear(JOB_FEATURE_DIM, hidden)
        self.start = nn.Parameter(torch.zeros(hidden))
        self.direction = nn.Embedding(2, direction)
        self.gru = nn.GRUCell(2 * hidden + direction, hidden)
        self.query = nn.Linear(2 * hidden, hidden)
        self.direction_query = nn.Embedding(2, hidden)
        self.job_direction = nn.Sequential(nn.Linear(hidden + direction, 16), nn.ELU(), nn.Linear(16, 1))
        self.relation = nn.Sequential(nn.Linear(6, 8), nn.ELU(), nn.Linear(8, 1))

    def _initial(self, robot, context):
        return torch.tanh(self.start[None, :] + self.context(context) + self.robot(robot.mean(dim=1)))

    def _step(self, hidden, context, key, points, parent, u_start, u_end, home_time, home_xy,
              owner, last_job, last_direction):
        query = self.query(torch.cat((hidden, self.context(context)), dim=-1))[:, None, :]
        return self._scores(query, key, points, parent, u_start, u_end, home_time, home_xy,
                            owner, last_job[:, None, :], last_direction[:, None, :])[:, 0]

    def _advance(self, hidden, key, robot, owner, job, direction):
        robot_id = owner.gather(1, job[:, None])
        selected = key.gather(1, job[:, None, None].expand(job.shape[0], 1, self.hidden)).squeeze(1)
        robot_embedding = robot.gather(1, robot_id[:, :, None].expand(job.shape[0], 1, self.hidden)).squeeze(1)
        token = torch.cat((selected, self.direction(direction), robot_embedding), dim=-1)
        return self.gru(token, hidden), robot_id.squeeze(1)

    def forward(self, batch):
        feature, key = batch["feature"], self.job(batch["feature"])
        target, directions, length = batch["target"], batch["direction"], batch["length"]
        batch_size, steps = target.shape
        device = feature.device
        hidden = self._initial(batch["robot"], batch["context"])
        last_job = torch.full((batch_size, 4), -1, dtype=torch.long, device=device)
        last_direction = torch.zeros((batch_size, 4), dtype=torch.long, device=device)
        available = batch["job_mask"].clone()
        weight = batch["weight"]
        loss_sum = feature.new_zeros(())
        correct_sum, jobs_sum, count_sum, weight_sum = 0, 0, 0., 0.
        for step in range(steps):
            scores = self._step(hidden, batch["context"], key, batch["points"], batch["parent"],
                                batch["u_start"], batch["u_end"], batch["home_time"], batch["home_xy"],
                                batch["owner"], last_job, last_direction)
            logits = scores.reshape(batch_size, -1)
            legal = available[:, :, None].expand(batch_size, feature.shape[1], 2).reshape(batch_size, -1)
            logits = logits.masked_fill(~legal, -torch.inf)
            valid = step < length
            logits = torch.where(valid[:, None], logits, torch.zeros_like(logits))
            label = target[:, step] * 2 + directions[:, step]
            loss = F.cross_entropy(logits, label, reduction="none")
            loss = torch.where(valid, loss, torch.zeros_like(loss))
            weight_step = weight * valid.float()
            loss_sum = loss_sum + (loss * weight_step).sum()
            weight_sum += float(weight_step.sum())
            with torch.no_grad():
                predicted = logits.argmax(dim=1)
                correct = predicted.eq(label) & valid
                jobs_correct = predicted.div(2, rounding_mode="floor").eq(target[:, step]) & valid
            correct_sum += int(correct.sum())
            jobs_sum += int(jobs_correct.sum())
            count_sum += int(valid.sum())
            hidden, robot_id = self._advance(hidden, key, batch["robot"], batch["owner"],
                                             target[:, step], directions[:, step])
            last_job.scatter_(1, robot_id[:, None], target[:, step:step + 1])
            last_direction.scatter_(1, robot_id[:, None], directions[:, step:step + 1])
            available.scatter_(1, target[:, step:step + 1], False)
        total = loss_sum / max(1e-9, weight_sum)
        return total, correct_sum, jobs_sum, count_sum, weight_sum

    def sequence_log_prob(self, batch):
        feature, key = batch["feature"], self.job(batch["feature"])
        target, directions, length = batch["target"], batch["direction"], batch["length"]
        batch_size, steps = target.shape
        device = feature.device
        hidden = self._initial(batch["robot"], batch["context"])
        last_job = torch.full((batch_size, 4), -1, dtype=torch.long, device=device)
        last_direction = torch.zeros((batch_size, 4), dtype=torch.long, device=device)
        available = batch["job_mask"].clone()
        chosen = torch.zeros(batch_size, device=device)
        for step in range(steps):
            scores = self._step(hidden, batch["context"], key, batch["points"], batch["parent"],
                                batch["u_start"], batch["u_end"], batch["home_time"], batch["home_xy"],
                                batch["owner"], last_job, last_direction)
            logits = scores.reshape(batch_size, -1)
            legal = available[:, :, None].expand(batch_size, feature.shape[1], 2).reshape(batch_size, -1)
            logits = logits.masked_fill(~legal, -torch.inf)
            valid = step < length
            logits = torch.where(valid[:, None], logits, torch.zeros_like(logits))
            label = target[:, step] * 2 + directions[:, step]
            value = logits.gather(1, label[:, None]).squeeze(1)
            chosen += torch.where(valid, value, torch.zeros_like(value))
            hidden, robot_id = self._advance(hidden, key, batch["robot"], batch["owner"],
                                             target[:, step], directions[:, step])
            last_job.scatter_(1, robot_id[:, None], target[:, step:step + 1])
            last_direction.scatter_(1, robot_id[:, None], directions[:, step:step + 1])
            available.scatter_(1, target[:, step:step + 1], False)
        return chosen / length.clamp_min(1)

    @torch.no_grad()
    def generate_prefix(self, batch, steps):
        feature, key = batch["feature"], self.job(batch["feature"])
        batch_size = feature.shape[0]
        device = feature.device
        hidden = self._initial(batch["robot"], batch["context"])
        last_job = torch.full((batch_size, 4), -1, dtype=torch.long, device=device)
        last_direction = torch.zeros((batch_size, 4), dtype=torch.long, device=device)
        available = batch["job_mask"].clone()
        jobs, directions = [], []
        for _ in range(steps):
            scores = self._step(hidden, batch["context"], key, batch["points"], batch["parent"],
                                batch["u_start"], batch["u_end"], batch["home_time"], batch["home_xy"],
                                batch["owner"], last_job, last_direction)
            logits = scores.reshape(batch_size, -1).masked_fill(
                ~available[:, :, None].expand(batch_size, feature.shape[1], 2).reshape(batch_size, -1),
                -torch.inf)
            flat = logits.argmax(dim=1)
            job = flat.div(2, rounding_mode="floor")
            direction = flat.remainder(2)
            jobs.append(job)
            directions.append(direction)
            hidden, robot_id = self._advance(hidden, key, batch["robot"], batch["owner"], job, direction)
            last_job.scatter_(1, robot_id[:, None], job[:, None])
            last_direction.scatter_(1, robot_id[:, None], direction[:, None])
            available.scatter_(1, job[:, None], False)
        return torch.stack(jobs, dim=1), torch.stack(directions, dim=1)

    @torch.no_grad()
    def decode(self, feature, points, parent, u_start, u_end, home_time, home_xy, owner,
               robot, context):
        feature = torch.as_tensor(feature, dtype=torch.float32)
        points = torch.as_tensor(points, dtype=torch.float32)
        parent = torch.as_tensor(parent, dtype=torch.long)
        u_start = torch.as_tensor(u_start, dtype=torch.float32)
        u_end = torch.as_tensor(u_end, dtype=torch.float32)
        home_time = torch.as_tensor(home_time, dtype=torch.float32)
        home_xy = torch.as_tensor(home_xy, dtype=torch.float32)
        owner = torch.as_tensor(owner, dtype=torch.long)
        robot = torch.as_tensor(robot, dtype=torch.float32)
        context = torch.as_tensor(context, dtype=torch.float32)
        key = self.job(feature)
        jobs = len(feature)
        hidden = self._initial(robot[None], context[None])
        last_job = torch.full((1, 4), -1, dtype=torch.long)
        last_direction = torch.zeros((1, 4), dtype=torch.long)
        available = torch.ones(jobs, dtype=torch.bool)
        order, directions = [], []
        for _ in range(jobs):
            scores = self._step(hidden, context[None], key[None], points[None], parent[None],
                                u_start[None], u_end[None], home_time[None], home_xy[None],
                                owner[None], last_job, last_direction)[0]
            scores = scores.masked_fill(~available[:, None], -torch.inf)
            flat = int(scores.reshape(-1).argmax())
            job, direction = divmod(flat, 2)
            if not bool(available[job]):
                raise RuntimeError("joint pointer selected an unavailable job")
            order.append(job)
            directions.append(direction)
            available[job] = False
            hidden, robot_id = self._advance(hidden, key[None], robot[None], owner[None],
                                             torch.tensor([job]), torch.tensor([direction]))
            last_job[0, int(robot_id)] = job
            last_direction[0, int(robot_id)] = direction
        routes = [[] for _ in range(4)]
        bits = [[] for _ in range(4)]
        for job, direction in zip(order, directions, strict=True):
            robot_owner = int(owner[job])
            routes[robot_owner].append(job)
            bits[robot_owner].append(direction)
        return [np.asarray(row, np.int64) for row in routes], [np.asarray(row, np.int64) for row in bits]


def load_joint_decoder(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = JointRouteDecoder(**checkpoint["settings"]["model"])
    model.load_state_dict(checkpoint["best_state"])
    return model.eval(), checkpoint

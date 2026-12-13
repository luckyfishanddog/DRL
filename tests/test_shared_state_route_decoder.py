from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_k5_shared_state_route as study
from mrta_search.per_robot_route_decoder import SharedStateRouteDecoder


def problem(owners=(0, 1, 2, 3, 0, 2)):
    torch.manual_seed(7)
    n = len(owners)
    example = dict(jobs=np.arange(n), feature=np.random.default_rng(1).normal(size=(n, 73)).astype('f'),
                   points=np.arange(n * 4, dtype='f').reshape(n, 2, 2) / 3,
                   parent=np.arange(n), u_start=np.linspace(0, .5, n), u_end=np.linspace(.5, 1, n),
                   owner=np.array(owners), robot=np.zeros((4, 64), 'f'),
                   home_xy=np.array([[0, 12], [20, 12], [0, 0], [20, 0]], 'f'),
                   home_time=np.arange(4 * n * 2, dtype='f').reshape(4, n, 2) + 10)
    plan = dict(target=[np.flatnonzero(example['owner'] == r).tolist() for r in range(4)],
                direction=[[0] * owners.count(r) for r in range(4)], feasible=True, cmax=100.)
    return example, plan


def test_first_job_uses_robot_home_and_neutral_parent_gap():
    example, plan = problem()
    batch = study.collate([(example, plan)])
    model = SharedStateRouteDecoder(time_ref=2., empty_speed=.2)
    previous = torch.full((1, 4), -1, dtype=torch.long)
    bits = torch.zeros((1, 4), dtype=torch.long)
    features = model.transition_features(batch, previous, bits)
    torch.testing.assert_close(features[0, ..., 0], batch['home_time'][0] / 2.)
    delta = batch['points'][:, None] - batch['home_xy'][:, :, None, None]
    torch.testing.assert_close(features[..., 2], delta[..., 0] / 20)
    torch.testing.assert_close(features[..., 3], delta[..., 1] / 12)
    assert (features[..., 1] == 1).all()
    assert (features[..., 4:] == 0).all()
    # Changing job zero cannot change any OTHER candidate's first geometry.
    batch['points'][0, 0] += 100
    batch['parent'][0, 0] = 999
    batch['u_start'][0, 0] = 99
    changed = model.transition_features(batch, previous, bits)
    torch.testing.assert_close(features[:, :, 1:], changed[:, :, 1:])


def test_later_job_uses_actual_directed_exit_and_parameters():
    example, plan = problem()
    batch = study.collate([(example, plan)])
    previous = torch.tensor([[4, 1, 2, 3]])
    bits = torch.tensor([[1, 0, 1, 0]])
    features = SharedStateRouteDecoder().transition_features(batch, previous, bits)
    assert (features[..., 1] == 0).all()
    delta = batch['points'][0, 0, 0] - batch['points'][0, 4, 0]
    assert features[0, 0, 0, 0, 2].item() == pytest.approx(delta[0].item() / 20)
    assert features[0, 0, 4, 0, 4].item() == 1
    assert features[0, 0, 0, 0, 5].item() == pytest.approx(
        abs(float(batch['u_start'][0, 0] - batch['u_start'][0, 4])))


def test_batch_padding_does_not_change_route_probability():
    example, plan = problem()
    bigger, bigger_plan = problem((0, 1, 2, 3, 0, 2, 1, 3))
    model = SharedStateRouteDecoder().eval()
    with torch.no_grad():
        individual = model(study.collate([(example, plan)]))['logp'][0]
        batched = model(study.collate([(example, plan), (bigger, bigger_plan)]))['logp'][0]
    torch.testing.assert_close(individual, batched, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('owners', [(0, 1, 2, 3, 0, 2), (0, 0, 0, 0, 0, 0)])
def test_greedy_sample_and_scoring_preserve_ownership(owners):
    example, plan = problem(owners)
    batch = study.collate([(example, plan)])
    model = SharedStateRouteDecoder().eval()
    for sample in (False, True):
        with torch.no_grad():
            decoded = model.rollout(batch, sample=sample, generator=torch.Generator().manual_seed(1))
        for robot in range(4):
            length = int(decoded['length'][0, robot])
            chosen = decoded['target'][0, robot, :length].tolist()
            assert len(set(chosen)) == length
            assert sorted(chosen) == np.flatnonzero(example['owner'] == robot).tolist()
        replay = {**batch, 'target': decoded['target'], 'direction': decoded['direction']}
        output = model(replay)
        torch.testing.assert_close(output['logp'], decoded['logp'])
        (-output['logp'].mean()).backward()
        assert model.global_state[0].weight.grad is not None
        assert model.global_state[0].weight.grad.abs().sum() > 0


def test_future_teacher_direction_does_not_change_previous_round_scores():
    example, plan = problem()
    batch = study.collate([(example, plan)])
    model = SharedStateRouteDecoder().eval()
    # Second-round directions cannot affect first-round predictions. Capture
    # queries before consumption, including the simultaneous four-lane round.
    queries = []
    hook = model.query.register_forward_hook(lambda module, args, output: queries.append(output.detach().clone()))
    model(batch)
    first = queries[0].clone()
    queries.clear()
    batch['direction'][:, :, -1] = 1
    model(batch)
    torch.testing.assert_close(first, queries[0])
    hook.remove()


@pytest.mark.parametrize('mode', ['teacher', 'greedy', 'sample'])
def test_shared_prefix_times_follow_each_robot_actual_route(mode):
    example, plan = problem((0, 0, 0, 1, 2, 2))
    example['feature'][:, 69] = np.arange(1, 7, dtype='f') / 10
    batch = study.collate([(example, plan)])
    model = SharedStateRouteDecoder(time_ref=2., empty_speed=.2).eval()
    shared = []
    hook = model.global_state[0].register_forward_pre_hook(
        lambda module, args: shared.append(args[0].detach().reshape(1, 4, -1).clone()))
    with torch.no_grad():
        result = model.rollout(batch, teacher=mode == 'teacher', sample=mode == 'sample',
                               generator=torch.Generator().manual_seed(19))
    hook.remove()
    processing = np.zeros(4)
    travel = np.zeros(4)
    remaining = np.array([example['feature'][example['owner'] == r, 69].sum() for r in range(4)])
    np.testing.assert_allclose(shared[0][0, :, -2:], 0.)
    for step, snapshot in enumerate(shared[1:]):
        for robot in range(4):
            if step >= int(result['length'][0, robot]):
                continue
            job = int(result['target'][0, robot, step])
            bit = int(result['direction'][0, robot, step])
            processing[robot] += example['feature'][job, 69]
            remaining[robot] -= example['feature'][job, 69]
            if step == 0:
                travel[robot] += example['home_time'][robot, job, bit] / model.time_ref
            else:
                previous = int(result['target'][0, robot, step - 1])
                previous_bit = int(result['direction'][0, robot, step - 1])
                delta = example['points'][job, bit] - example['points'][previous, 1 - previous_bit]
                travel[robot] += np.linalg.norm(delta) / model.empty_speed / model.time_ref
        np.testing.assert_allclose(snapshot[0, :, -2], processing, atol=1e-6)
        np.testing.assert_allclose(snapshot[0, :, -1], travel, rtol=1e-6)
        np.testing.assert_allclose(snapshot[0, :, -3], remaining, atol=1e-6)


def test_native_quality_ordering_uses_feasibility_and_real_cmax():
    def plan(job, feasible, value):
        return dict(target=[[job], [], [], []], direction=[[0], [], [], []], feasible=feasible, cmax=value)
    plans = [plan(0, True, 10.), plan(1, True, 20.), plan(2, False, None), plan(3, False, None)]
    assert set(study.ordered_pairs(plans)) == {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)}
    plans[1]['cmax'] = 10.
    assert (0, 1) not in study.ordered_pairs(plans)


def test_generated_route_quality_contributes_to_training_gradient():
    example, plan = problem()
    example.update(key=('layout', 0), teacher=plan, baseline={**plan}, weight=1.)
    model = SharedStateRouteDecoder()
    # Same ownership, different directed complete route, with an actual-style
    # infeasible outcome. Only the extra feedback changes the ranking target.
    generated = {**plan, 'direction': [[1] * len(row) for row in plan['target']],
                             'feasible': False, 'cmax': None}
    base, _ = study.loss_batch(model, [example], {})
    with_feedback, stats = study.loss_batch(model, [example], {example['key']: [generated]})
    assert stats['rank_pairs'] > 0
    assert with_feedback > base
    gradient = torch.autograd.grad(with_feedback - base, model.query.weight)[0]
    assert gradient.abs().sum() > 0


def test_repaired_route_is_rescored_instead_of_raw_generated_sequence(monkeypatch):
    from types import SimpleNamespace
    example, plan = problem()
    model = SharedStateRouteDecoder().eval()
    decoded = model(study.collate([(example, plan)]))
    # Use teacher targets as a deterministic decoder result.
    decoded['target'] = study.collate([(example, plan)])['target']
    decoded['direction'] = study.collate([(example, plan)])['direction']
    changed = []
    def repair(routes, bits, *unused):
        bits = [1 - row for row in bits]
        changed.extend(bits)
        return routes, bits
    monkeypatch.setattr(study, '_repair_oriented_first', repair)
    monkeypatch.setattr(study, 'route_record', lambda *args: None)
    workspace = SimpleNamespace(numeric=SimpleNamespace(points=None, travel=None, parameters=None, processing=[0] * 6))
    routes, bits = study.repaired_plan(workspace, example, decoded)
    for actual, expected in zip(bits, changed):
        np.testing.assert_array_equal(actual, expected)
    assert bits[0].tolist() == [1, 1]

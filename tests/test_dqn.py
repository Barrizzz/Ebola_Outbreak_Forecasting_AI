import json
from dataclasses import replace

import numpy as np
import pytest

from outbreak.config import ROOT, check_unseen, load_config
from outbreak.dqn import (
    FEATURES,
    Batch,
    DQNPolicy,
    Network,
    select_actions,
    zone_features,
)
from outbreak.env import (
    SyncEnv,
    TrainingRun,
    forecast_log_error,
    freshness_reward,
    train_dqn,
)
from outbreak.forecast import NegBinFit
from outbreak.network import prepare_world
from outbreak.scenarios import LinkSpec, Scenario
from outbreak.sync import INTERNET, SKIP, SMS
from tests.test_policies import observe


def _run(path, reward="A", **settings):
    scenario = Scenario(
        name="test", default_link=LinkSpec((0.4, 0.8), (0.3, 0.9)), data_path=path
    )
    small = {
        "train_seeds": (100, 101),
        "episodes": 4,
        "warmup_days": 20,
        "batch_days": 4,
        **settings,
    }
    config = replace(load_config().dqn, **small)
    return TrainingRun(
        scenario,
        ("direct", "sms", "relay", "relay_sms"),
        reward,
        1,
        seed=0,
        config=config,
    )


def test_old_data_costs_more_where_cases_change_fast():
    assert freshness_reward(np.array([0]), np.array([50]))[0] == 0
    slow, fast, older = freshness_reward(np.array([7, 7, 14]), np.array([0, 50, 50]))
    assert older < fast < slow < 0


def test_reward_b_adds_the_forecast_error_once_a_week(outbreak_csv):
    run = _run(outbreak_csv, "B")
    world = prepare_world(run.scenario, "direct", 100)
    model = NegBinFit(np.array([3.0, 0.0, 0.0]), 0.0)
    fresh_only, with_error = (
        SyncEnv(world, "direct", run, None),
        SyncEnv(world, "direct", run, model),
    )
    skip = np.full(fresh_only.sim.n_zones, SKIP)
    for day in range(14):
        penalty = fresh_only.step(skip) - with_error.step(skip)
        if day % 7 == 6:
            expected = forecast_log_error(
                np.full(4, 3.0), with_error.weekly_truth[day + 7]
            )
            np.testing.assert_allclose(penalty, expected)
        else:
            assert (penalty == 0).all()


def test_backpropagation_matches_numerical_gradients():
    rng = np.random.default_rng(0)
    network = Network([4, 5, 3], rng)
    network.weights = [weight.astype(float) for weight in network.weights]
    network.biases = [bias.astype(float) for bias in network.biases]
    x, upstream = rng.normal(size=(6, 4)), rng.normal(size=(6, 3))
    analytic = network.backward(network.forward(x)[1], upstream)
    for param, grad in zip(network.params, analytic):
        index = tuple(rng.integers(0, size) for size in param.shape)
        start, outputs = param[index], []
        for shift in (1e-6, -1e-6):
            param[index] = start + shift
            outputs.append(float((network.forward(x)[0] * upstream).sum()))
        param[index] = start
        assert grad[index] == pytest.approx(
            (outputs[0] - outputs[1]) / 2e-6, rel=1e-4, abs=1e-6
        )


def test_the_largest_gains_over_skipping_win_the_slots():
    q = np.array([[0.0, 1.0, 0.5], [0.0, 3.0, 0.0], [0.0, 0.2, 2.0], [0.0, 9.0, 9.0]])
    feasible = np.array([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=bool)
    assert select_actions(q, feasible, daily_capacity=2).tolist() == [
        SKIP,
        INTERNET,
        SMS,
        SKIP,
    ]


def test_features_have_the_promised_shape():
    assert zone_features(observe([1, 2, 3])).shape == (3, FEATURES)


def test_learning_lowers_the_loss_on_a_fixed_batch():
    rng = np.random.default_rng(0)
    agent = DQNPolicy(seed=0, lr=1e-2)
    states = rng.random((16, 5, FEATURES)).astype(np.float32)
    batch = Batch(
        states=states,
        actions=rng.integers(0, 3, (16, 5)),
        rewards=-states[:, :, 0],
        next_states=states,
        next_feasible=np.ones((16, 5, 3), dtype=bool),
        done=np.ones(
            16, dtype=np.float32
        ),  # no future value, so this is plain regression
    )
    losses = [agent.learn(batch, daily_capacity=2) for _ in range(200)]
    assert losses[-1] < losses[0] / 5


def test_a_saved_policy_acts_the_same_after_loading(tmp_path):
    agent = DQNPolicy(seed=3)
    agent.save(tmp_path / "agent.npz")
    seen = observe([5, 1, 8, 2], last7=[1, 9, 0, 4])
    np.testing.assert_array_equal(
        agent.act(seen), DQNPolicy.load(tmp_path / "agent.npz").act(seen)
    )


def test_the_stored_checkpoints_load():
    checkpoints = sorted((ROOT / "models" / "capacity_4").glob("dqn_*.npz"))
    assert len(checkpoints) == 6
    for path in checkpoints:
        assert (DQNPolicy.load(path).act(observe([5, 1, 8, 2])) != SKIP).sum() <= 2


@pytest.mark.parametrize("reward", ["A", "B"])
def test_training_cycles_through_the_setups(outbreak_csv, reward):
    agent, log = train_dqn(_run(outbreak_csv, reward))
    assert log["setup"].tolist() == ["direct", "sms", "relay", "relay_sms"]
    assert agent.epsilon == 0.0


def test_bad_training_settings_are_rejected(outbreak_csv):
    with pytest.raises(ValueError, match="reward"):
        _run(outbreak_csv, reward="C")
    with pytest.raises(ValueError, match="daily_capacity"):
        replace(_run(outbreak_csv), daily_capacity=0)


def test_test_seeds_must_not_be_training_seeds():
    check_unseen([0, 1], (100, 101))
    with pytest.raises(ValueError, match=r"\[100\]"):
        check_unseen([0, 100], (100, 101))


def test_the_default_config_tests_on_unseen_seeds():
    config = load_config()
    check_unseen(list(config.test_seeds), config.dqn.train_seeds)
    assert json.dumps(config.setups) == '["direct", "sms", "relay", "relay_sms"]'

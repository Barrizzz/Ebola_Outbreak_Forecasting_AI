from dataclasses import replace

import numpy as np
import pytest

from outbreak.experiment.rl import TrainConfig, build_policy, evaluate_policy, train_dqn
from outbreak.policy.base import INTERNET, SKIP, SMS, pick_top
from outbreak.policy.dqn import FEATURES, DQNPolicy, _Network, select_actions, zone_features
from outbreak.policy.rules import RULES, FixedRotation, make_rule
from outbreak.rewards import forecast_log_error, reward_a, reward_b
from outbreak.scenario import LinkSpec, Scenario
from outbreak.sim.env import Observation


def _observation(age, last7=None, prev7=None, level=None, budget=2, has_sms=True):
    zones = len(age)
    level = np.full(zones, 2) if level is None else np.asarray(level)
    feasible = np.column_stack([np.ones(zones, bool), level == 2, has_sms & (level >= 1)])
    return Observation(
        day=10,
        age=np.asarray(age),
        age_full=np.asarray(age),
        seen_last7=np.zeros(zones) if last7 is None else np.asarray(last7, float),
        seen_prev7=np.zeros(zones) if prev7 is None else np.asarray(prev7, float),
        seen_total=np.zeros(zones),
        level=level,
        feasible=feasible,
        server_up=True,
        tree=False,
        has_sms=has_sms,
        budget=budget,
    )


# --- rules ---------------------------------------------------------------------


def test_pick_top_respects_the_budget_and_never_picks_an_unreachable_zone():
    observation = _observation([1, 9, 5, 7], level=[2, 0, 1, 2], budget=2)
    actions = pick_top(np.array([1.0, 9.0, 5.0, 7.0]), observation)
    assert actions.tolist() == [SKIP, SKIP, SMS, INTERNET]  # zone 1 is unreachable; zone 2 only by SMS


def test_the_rules_pick_what_they_say():
    observation = _observation([6, 2, 4], last7=[10, 50, 20], prev7=[8, 45, 10], budget=1)
    assert np.flatnonzero(make_rule("max_age").act(observation)).tolist() == [0]  # oldest data
    assert np.flatnonzero(make_rule("most_cases").act(observation)).tolist() == [1]  # most cases
    assert np.flatnonzero(make_rule("age_x_change").act(observation)).tolist() == [2]  # 4 x 10 = 40 beats 12 and 10


def test_fixed_rotation_serves_every_zone_in_turn():
    rule, served = FixedRotation(), []
    for _ in range(4):
        served += np.flatnonzero(rule.act(_observation([0] * 4, budget=1))).tolist()
    assert served == [0, 1, 2, 3]


@pytest.mark.parametrize("name", sorted(RULES))
def test_every_rule_stays_within_the_budget(name):
    observation = _observation(list(range(6)), last7=list(range(6)), budget=3)
    assert (make_rule(name).act(observation) != SKIP).sum() == 3


# --- rewards -------------------------------------------------------------------


def test_reward_a_punishes_old_data_more_where_cases_change_fast():
    assert reward_a(np.array([0]), np.array([50]))[0] == 0  # fresh data costs nothing
    slow, fast = reward_a(np.array([7, 7]), np.array([0, 50]))
    assert fast < slow < 0
    older = reward_a(np.array([14]), np.array([50]))[0]
    assert older < fast


def test_reward_b_adds_the_forecast_penalty_only_on_the_weekly_day():
    age, change, error = np.array([3]), np.array([5]), forecast_log_error(np.array([10.0]), np.array([30.0]))
    assert reward_b(age, change, error, weekly=False)[0] == reward_a(age, change)[0]
    assert reward_b(age, change, error, weekly=True)[0] == pytest.approx(reward_a(age, change)[0] - error[0])


# --- DQN -----------------------------------------------------------------------


def test_backpropagation_matches_numerical_gradients():
    rng = np.random.default_rng(0)
    network = _Network([4, 5, 3], rng)
    for layer in range(2):
        network.weights[layer] = network.weights[layer].astype(np.float64)
        network.biases[layer] = network.biases[layer].astype(np.float64)
    x = rng.normal(size=(6, 4))
    upstream = rng.normal(size=(6, 3))
    out, activations = network.forward(x)
    analytic = network.backward(activations, upstream)
    for param, grad in zip(network.params, analytic):
        index = tuple(rng.integers(0, size) for size in param.shape)
        old = param[index]
        param[index] = old + 1e-6
        plus = float((network.forward(x)[0] * upstream).sum())
        param[index] = old - 1e-6
        minus = float((network.forward(x)[0] * upstream).sum())
        param[index] = old
        assert grad[index] == pytest.approx((plus - minus) / 2e-6, rel=1e-4, abs=1e-6)


def test_select_actions_takes_the_largest_gains_within_the_budget():
    q = np.array([[0.0, 1.0, 0.5], [0.0, 3.0, 0.0], [0.0, 0.2, 2.0], [0.0, 9.0, 9.0]])
    feasible = np.array([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=bool)
    actions = select_actions(q, feasible, budget=2)
    assert actions.tolist() == [SKIP, INTERNET, SMS, SKIP]  # zone 3 has no working channel


def test_features_have_the_promised_shape():
    assert zone_features(_observation([1, 2, 3])).shape == (3, FEATURES)


def test_learning_lowers_the_loss_on_a_fixed_batch():
    rng = np.random.default_rng(0)
    agent = DQNPolicy(seed=0, lr=1e-2)
    states = rng.random((16, 5, FEATURES)).astype(np.float32)
    actions = rng.integers(0, 3, (16, 5))
    rewards = -states[:, :, 0]  # a learnable pattern
    feasible = np.ones((16, 5, 3), dtype=bool)
    done = np.ones(16, dtype=np.float32)  # no bootstrapping: a plain regression
    first = agent.learn(states, actions, rewards, states, feasible, done, budget=2)
    for _ in range(200):
        last = agent.learn(states, actions, rewards, states, feasible, done, budget=2)
    assert last < first / 5


def test_a_saved_policy_acts_the_same_after_loading(tmp_path):
    agent = DQNPolicy(seed=3)
    agent.save(tmp_path / "agent.npz")
    loaded = DQNPolicy.load(tmp_path / "agent.npz")
    observation = _observation([5, 1, 8, 2], last7=[1, 9, 0, 4], budget=2)
    np.testing.assert_array_equal(agent.act(observation), loaded.act(observation))


def _scenario(path):
    return Scenario(name="test", default_link=LinkSpec((0.4, 0.8), (0.3, 0.9)), data_path=path)


@pytest.mark.parametrize("reward", ["A", "B"])
def test_training_runs_and_the_trained_policy_keeps_the_budget(outbreak_csv, reward):
    config = TrainConfig(scenario=_scenario(outbreak_csv), reward=reward, train_seeds=(100, 101), budget=1, episodes=4, warmup_days=20, batch_days=4)
    agent, history = train_dqn(config)
    assert len(history) == 4 and history["setup"].tolist() == ["direct", "sms", "relay", "relay_sms"]
    assert agent.epsilon == 0.0
    scores, rises = evaluate_policy(config.scenario, "sms", 0, "dqn", agent, budget=1)
    assert scores["syncs"] <= 70  # at most one sync a day
    assert {"aoi_mean", "wis_ar", "wis_staleness_sms", "detection_delay_mean"} <= set(scores)


def test_a_budget_makes_data_older_than_no_budget(outbreak_csv):
    scenario = _scenario(outbreak_csv)
    unlimited, _ = evaluate_policy(scenario, "direct", 0, "unlimited", build_policy("unlimited", "unlimited"), budget=1)
    budgeted, _ = evaluate_policy(scenario, "direct", 0, "max_age", build_policy("rule", "max_age"), budget=1)
    assert budgeted["aoi_mean"] > unlimited["aoi_mean"]
    assert np.isnan(unlimited["budget"]) and budgeted["budget"] == 1


def test_training_and_test_settings_are_checked(outbreak_csv):
    with pytest.raises(ValueError):
        TrainConfig(scenario=_scenario(outbreak_csv), reward="C")
    with pytest.raises(ValueError):
        replace(TrainConfig(scenario=_scenario(outbreak_csv)), budget=0)

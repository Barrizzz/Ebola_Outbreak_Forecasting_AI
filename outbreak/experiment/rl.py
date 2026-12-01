# What this file is for -------------------------------------------------------
# RQ3: train the DQN sync policy, then compare it with the fixed rules.
#
#   train_dqn       trains one DQN on a set of TRAINING outage seeds, cycling
#                   through the four setups, with Reward A or Reward B
#   evaluate_policy runs one policy (a rule, the DQN, or "unlimited") on one
#                   setup and one TEST seed, and scores it with the forecasters
#
# Training and test seeds never overlap, so the DQN is always tested on outages
# it has never seen. The outbreak itself is the same; only the network differs.
#
# "unlimited" is the no-budget reference: every zone syncs whenever it can, as
# in RQ1. It shows how much the budget costs; it is not a competitor.

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from outbreak.experiment.pipeline import simulate, trace_scores
from outbreak.forecast.ar import NegBinFit, design_matrix, fit_negbin, rolling7
from outbreak.policy.dqn import DQNPolicy, zone_features
from outbreak.policy.rules import make_rule
from outbreak.rewards import forecast_log_error, reward_a, reward_b
from outbreak.scenario import Scenario
from outbreak.sim.env import SyncEnv
from outbreak.sim.world import World, prepare_run

RL_SETUPS = ("direct", "sms", "relay", "relay_sms")


@dataclass(frozen=True)
class TrainConfig:
    scenario: Scenario
    reward: str = "A"  # "A" fresh data, "B" fresh data + forecast accuracy
    setups: tuple[str, ...] = RL_SETUPS
    train_seeds: tuple[int, ...] = tuple(range(100, 120))
    budget: int = 4
    episodes: int = 80
    seed: int = 0  # the network's own initialisation and exploration
    lr: float = 5e-4
    gamma: float = 0.9
    batch_days: int = 32
    warmup_days: int = 500
    buffer_days: int = 20000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_fraction: float = 0.7  # share of the episodes over which exploration fades
    error_weight: float = 1.0  # Reward B: weight of the weekly forecast penalty
    reward_scale: float = 0.1  # keeps Q-values in a range where the Huber loss works well

    def __post_init__(self) -> None:
        if self.reward not in ("A", "B"):
            raise ValueError("reward must be 'A' or 'B'")
        if self.budget < 1 or self.episodes < 1:
            raise ValueError("budget and episodes must be at least 1")


# The fixed forecaster inside Reward B: the 1-week-ahead autoregression fitted
# once on complete reported data. Refitting the real forecaster on every
# training day would be far too slow; scoring uses the real, refitted one.
def reward_forecaster(world: World) -> NegBinFit | None:
    reported = world.reported.reindex(columns=world.zones).to_numpy(dtype=float)
    truth = world.truth.reindex(columns=world.zones).to_numpy(dtype=float)
    totals, true_totals = rolling7(reported), rolling7(truth)
    days = np.arange(14, totals.shape[0] - 7)
    design = design_matrix(totals[days].reshape(-1), totals[days - 7].reshape(-1))
    return fit_negbin(design, true_totals[days + 7].reshape(-1))


class _Replay:
    # Past days, stored whole (every zone at once) so the budget can be applied
    # to the learning targets

    def __init__(self, capacity: int, zones: int, features: int) -> None:
        self.states = np.zeros((capacity, zones, features), dtype=np.float32)
        self.next_states = np.zeros_like(self.states)
        self.actions = np.zeros((capacity, zones), dtype=int)
        self.rewards = np.zeros((capacity, zones), dtype=np.float32)
        self.next_feasible = np.zeros((capacity, zones, 3), dtype=bool)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.capacity, self.size, self._next = capacity, 0, 0

    def add(self, state, action, reward, next_state, next_feasible, done) -> None:
        slot = self._next
        self.states[slot], self.actions[slot], self.rewards[slot] = state, action, reward
        self.next_states[slot], self.next_feasible[slot], self.done[slot] = next_state, next_feasible, done
        self._next = (slot + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, rng: np.random.Generator, days: int) -> tuple:
        index = rng.integers(0, self.size, days)
        return (self.states[index], self.actions[index], self.rewards[index], self.next_states[index], self.next_feasible[index], self.done[index])


def train_dqn(config: TrainConfig, log: Callable[[dict], None] | None = None) -> tuple[DQNPolicy, pd.DataFrame]:
    agent = DQNPolicy(seed=config.seed, lr=config.lr, gamma=config.gamma)
    rng = np.random.default_rng(config.seed)
    replay = None
    forecaster = None
    history = []
    fade = max(int(config.episodes * config.epsilon_fraction), 1)

    for episode in range(config.episodes):
        setup = config.setups[episode % len(config.setups)]
        train_seed = config.train_seeds[(episode // len(config.setups)) % len(config.train_seeds)]
        agent.epsilon = config.epsilon_start + (config.epsilon_end - config.epsilon_start) * min(episode / fade, 1.0)
        world = prepare_run(config.scenario, setup, train_seed)
        env = SyncEnv(world, setup, config.budget)
        if replay is None:
            replay = _Replay(config.buffer_days, env.n_zones, zone_features(env.observe()).shape[1])
        if forecaster is None and config.reward == "B":
            forecaster = reward_forecaster(world)

        true_totals = rolling7(env.truth)
        true_change = true_totals - np.vstack([np.zeros((7, env.n_zones)), true_totals[:-7]])
        true_next = np.vstack([true_totals[7:], np.full((7, env.n_zones), np.nan)])

        observation = env.observe()
        state = zone_features(observation)
        total_reward, ages, losses = 0.0, [], []
        while True:
            actions = agent.act(observation)
            env.step(actions)
            day = env.day
            age = day - env.as_of
            if config.reward == "A":
                reward = reward_a(age, true_change[day])
            else:
                weekly = day % 7 == 6 and day + 7 < env.days
                error = np.zeros(env.n_zones)
                if weekly and forecaster is not None:
                    seen = np.column_stack([env.window_sum(env.known, day, back) for back in (0, 1)])
                    error = forecast_log_error(forecaster.mean(design_matrix(seen[:, 0], seen[:, 1])), true_next[day])
                reward = reward_b(age, true_change[day], error, weekly, config.error_weight)
            total_reward += float(reward.sum())
            ages.append(float(age.mean()))

            done = env.done
            if done:
                next_observation, next_state = observation, state
            else:
                next_observation = env.observe()
                next_state = zone_features(next_observation)
            replay.add(state, actions, reward * config.reward_scale, next_state, next_observation.feasible, float(done))
            if replay.size >= config.warmup_days:
                losses.append(agent.learn(*replay.sample(rng, config.batch_days), config.budget))
            if done:
                break
            observation, state = next_observation, next_state

        row = {
            "reward": config.reward,
            "run": config.seed,
            "episode": episode,
            "setup": setup,
            "train_seed": train_seed,
            "epsilon": agent.epsilon,
            "return_per_day": total_reward / env.days,
            "mean_aoi": float(np.mean(ages)),
            "loss": float(np.mean(losses)) if losses else float("nan"),
        }
        history.append(row)
        if log is not None:
            log(row)
    agent.epsilon = 0.0
    return agent, pd.DataFrame(history)


def evaluate_policy(
    scenario: Scenario,
    setup: str,
    seed: int,
    policy_name: str,
    policy,
    budget: int | None,
    methods: Sequence[str] = ("ar", "staleness_sms"),
) -> tuple[dict, pd.DataFrame]:
    # Run one policy on one setup and one test seed. policy=None means unlimited.
    world = prepare_run(scenario, setup, seed)
    trace = simulate(world, setup, methods=methods, policy=policy, budget=budget if policy is not None else None)
    keys = {"scenario": scenario.name, "setup": setup, "seed": seed, "policy": policy_name}
    return {**keys, "budget": budget if policy is not None else np.nan, **trace_scores(trace, methods)}, trace.rises.assign(**keys)


def build_policy(kind: str, name: str, model_path: str | None = None, seed: int = 0):
    # kind: "unlimited", "rule" or "dqn"
    if kind == "unlimited":
        return None
    if kind == "rule":
        return make_rule(name, seed)
    if kind == "dqn":
        from pathlib import Path

        return DQNPolicy.load(Path(model_path))
    raise ValueError(f"Unknown policy kind {kind!r}")

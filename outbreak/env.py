"""Train the DQN sync policy on simulated outages, with the two rewards of RQ3.

The rewards use true case counts, but only as a training signal: the policy itself
sees nothing the office would not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from outbreak.config import DqnConfig
from outbreak.data import rolling7
from outbreak.dqn import ACTIONS, FEATURES, Batch, DQNPolicy, zone_features
from outbreak.forecast import NegBinFit, design_matrix, fit_negbin
from outbreak.network import World, prepare_world
from outbreak.scenarios import Scenario
from outbreak.sync import Observation, SyncSimulator, week_total

AGE_CAP_DAYS = 60
BASE_WEIGHT = 0.05  # keeps a zone with no change in cases from being worth nothing


@dataclass(frozen=True)
class TrainingRun:
    scenario: Scenario
    setups: tuple[str, ...]
    reward: str  # "A": fresh data; "B": fresh data and a good forecast
    daily_capacity: int
    seed: int  # network initialisation and exploration
    config: DqnConfig

    def __post_init__(self) -> None:
        if self.reward not in ("A", "B"):
            raise ValueError("reward must be 'A' or 'B'")
        if self.daily_capacity < 1:
            raise ValueError("daily_capacity must be at least 1")


def freshness_reward(age: np.ndarray, true_change: np.ndarray) -> np.ndarray:
    """Reward A per zone: minus data age in weeks, weighted by how fast true cases change."""
    weight = np.log1p(np.abs(true_change)) + BASE_WEIGHT
    return -weight * np.minimum(age, AGE_CAP_DAYS) / 7.0


def forecast_log_error(predicted: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Relative miss, so large and small zones are judged on one scale."""
    return np.abs(np.log1p(np.maximum(predicted, 0.0)) - np.log1p(truth))


class SyncEnv:
    """The sync simulator with a reward per zone per day."""

    def __init__(
        self, world: World, setup: str, run: TrainingRun, forecaster: NegBinFit | None
    ) -> None:
        self.sim = SyncSimulator(world, setup, run.daily_capacity)
        self.forecaster = forecaster
        self.error_weight = run.config.error_weight
        self.weekly_truth = rolling7(self.sim.truth)
        previous = np.vstack([np.zeros((7, self.sim.n_zones)), self.weekly_truth[:-7]])
        self.true_change = self.weekly_truth - previous

    def observe(self) -> Observation:
        return self.sim.observe()

    def step(self, actions: np.ndarray) -> np.ndarray:
        """Simulate one day and return each zone's reward."""
        sim = self.sim
        sim.step(actions)
        day = sim.day
        reward = freshness_reward(day - sim.as_of, self.true_change[day])
        is_week_end = day % 7 == 6 and day + 7 < sim.days
        if self.forecaster is not None and is_week_end:
            design = design_matrix(
                week_total(sim.known, day, 0), week_total(sim.known, day, 1)
            )
            error = forecast_log_error(
                self.forecaster.mean(design), self.weekly_truth[day + 7]
            )
            reward = reward - self.error_weight * error
        return reward


class ReplayBuffer:
    """Past days, stored with every zone together so learning targets respect the daily limit."""

    def __init__(self, max_days: int, zones: int) -> None:
        self._days = Batch(
            states=np.zeros((max_days, zones, FEATURES), dtype=np.float32),
            actions=np.zeros((max_days, zones), dtype=int),
            rewards=np.zeros((max_days, zones), dtype=np.float32),
            next_states=np.zeros((max_days, zones, FEATURES), dtype=np.float32),
            next_feasible=np.zeros((max_days, zones, ACTIONS), dtype=bool),
            done=np.zeros(max_days, dtype=np.float32),
        )
        self.max_days, self.size, self._next = max_days, 0, 0

    def add(self, day: Batch) -> None:
        for stored, value in zip(self._days, day):
            stored[self._next] = value
        self._next = (self._next + 1) % self.max_days
        self.size = min(self.size + 1, self.max_days)

    def sample(self, rng: np.random.Generator, days: int) -> Batch:
        index = rng.integers(0, self.size, days)
        return Batch(*(stored[index] for stored in self._days))


def fit_reward_forecaster(world: World) -> NegBinFit | None:
    """One-week-ahead model for Reward B, fitted once because refitting daily is too slow."""
    reported, truth = (
        rolling7(world.reported.to_numpy(float)),
        rolling7(world.truth.to_numpy(float)),
    )
    days = np.arange(14, reported.shape[0] - 7)
    design = design_matrix(reported[days].reshape(-1), reported[days - 7].reshape(-1))
    return fit_negbin(design, truth[days + 7].reshape(-1))


def train_dqn(run: TrainingRun) -> tuple[DQNPolicy, pd.DataFrame]:
    """Train one DQN, cycling through the setups and training seeds; also returns its log."""
    config = run.config
    agent = DQNPolicy(run.seed, config.lr, config.gamma)
    rng = np.random.default_rng(run.seed)
    replay, forecaster, log = None, None, []
    fade_episodes = max(int(config.episodes * config.epsilon_fraction), 1)

    for episode in range(config.episodes):
        setup = run.setups[episode % len(run.setups)]
        outage_seed = config.train_seeds[
            episode // len(run.setups) % len(config.train_seeds)
        ]
        faded = min(episode / fade_episodes, 1.0)
        agent.epsilon = (
            config.epsilon_start + (config.epsilon_end - config.epsilon_start) * faded
        )
        world = prepare_world(run.scenario, setup, outage_seed)
        if run.reward == "B" and forecaster is None:
            forecaster = fit_reward_forecaster(world)
        if replay is None:
            replay = ReplayBuffer(config.buffer_days, len(world.zones))
        env = SyncEnv(world, setup, run, forecaster)
        log.append(
            {
                "reward": run.reward,
                "run": run.seed,
                "daily_capacity": run.daily_capacity,
                "episode": episode,
                "setup": setup,
                "train_seed": outage_seed,
                "epsilon": agent.epsilon,
                **_train_episode(agent, env, replay, rng, config),
            }
        )
    agent.epsilon = 0.0
    return agent, pd.DataFrame(log)


def _train_episode(
    agent: DQNPolicy,
    env: SyncEnv,
    replay: ReplayBuffer,
    rng: np.random.Generator,
    config: DqnConfig,
) -> dict[str, float]:
    observation = env.observe()
    state = zone_features(observation)
    total_reward, ages, losses = 0.0, [], []
    while not env.sim.done:
        actions = agent.act(observation)
        reward = env.step(actions)
        total_reward += float(reward.sum())
        ages.append(float((env.sim.day - env.sim.as_of).mean()))

        next_observation = observation if env.sim.done else env.observe()
        next_state = zone_features(next_observation)
        day = Batch(
            state,
            actions,
            reward * config.reward_scale,
            next_state,
            next_observation.feasible,
            env.sim.done,
        )
        replay.add(day)
        if replay.size >= config.warmup_days:
            losses.append(
                agent.learn(
                    replay.sample(rng, config.batch_days), env.sim.daily_capacity
                )
            )
        observation, state = next_observation, next_state
    return {
        "return_per_day": total_reward / env.sim.days,
        "mean_aoi": float(np.mean(ages)),
        "loss": float(np.mean(losses)) if losses else float("nan"),
    }

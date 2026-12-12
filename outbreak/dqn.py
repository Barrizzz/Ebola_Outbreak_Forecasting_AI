"""The learned sync policy: a double DQN in numpy, with one network shared by all zones."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np

from outbreak.network import Level
from outbreak.policies import assign_slots
from outbreak.sync import INTERNET, SKIP, SMS, Observation

FEATURES = 15
ACTIONS = 3
HIDDEN_LAYERS = (64, 64)
TARGET_UPDATE_RATE = 0.01


class Batch(NamedTuple):
    """Stored days; arrays are days x zones (x ...)."""

    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    next_feasible: np.ndarray
    done: np.ndarray


def zone_features(observation: Observation) -> np.ndarray:
    """State of every zone, scaled to roughly 0..1."""
    zones = observation.age.size
    last7, prev7 = observation.seen_last7, observation.seen_prev7
    daily_capacity = (
        observation.daily_capacity if observation.daily_capacity is not None else zones
    )
    columns = [
        np.minimum(observation.age, 60) / 30.0,
        np.minimum(observation.age_full, 60) / 30.0,
        np.log1p(last7) / 5.0,
        np.log1p(prev7) / 5.0,
        (np.log1p(last7) - np.log1p(prev7)) / 3.0,
        np.log1p(observation.seen_total) / 8.0,
        *(observation.level == level for level in Level),
        observation.feasible[:, INTERNET],
        observation.feasible[:, SMS],
        np.full(zones, float(observation.server_up)),
        np.full(zones, float(observation.tree)),
        np.full(zones, float(observation.has_sms)),
        np.full(zones, daily_capacity / zones),
    ]
    return np.column_stack(columns).astype(np.float32)


def select_actions(
    q: np.ndarray, feasible: np.ndarray, daily_capacity: int | None
) -> np.ndarray:
    """Sync the zones whose best working channel gains most over skipping.

    Acting and building learning targets both use this, so the network learns the
    value of what it will really do.
    """
    sync_q = np.where(feasible[:, 1:], q[:, 1:], -np.inf)
    channels = 1 + np.argmax(sync_q, axis=1)
    gain = sync_q.max(axis=1) - q[:, SKIP]
    return assign_slots(gain, channels, np.isfinite(gain), daily_capacity)


class Network:
    """Fully connected ReLU network with a linear output."""

    def __init__(self, sizes: list[int], rng: np.random.Generator) -> None:
        self.weights = [
            rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)).astype(np.float32)
            for fan_in, fan_out in pairwise(sizes)
        ]
        self.biases = [np.zeros(fan_out, dtype=np.float32) for fan_out in sizes[1:]]

    @property
    def params(self) -> list[np.ndarray]:
        return [*self.weights, *self.biases]

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """The output, and every layer's activations for `backward`."""
        activations = [x]
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            x = x @ weight + bias
            if layer < len(self.weights) - 1:
                x = np.maximum(x, 0.0)
            activations.append(x)
        return x, activations

    def backward(
        self, activations: list[np.ndarray], grad: np.ndarray
    ) -> list[np.ndarray]:
        """Gradients in the order of `params`, from the gradient at the output."""
        weight_grads, bias_grads = [], []
        for layer in reversed(range(len(self.weights))):
            weight_grads.append(activations[layer].T @ grad)
            bias_grads.append(grad.sum(axis=0))
            if layer > 0:
                grad = (grad @ self.weights[layer].T) * (activations[layer] > 0)
        return [*reversed(weight_grads), *reversed(bias_grads)]

    def move_towards(self, other: Network, rate: float) -> None:
        for mine, theirs in zip(self.params, other.params):
            mine *= 1.0 - rate
            mine += rate * theirs


class DQNPolicy:
    def __init__(self, seed: int, lr: float = 5e-4, gamma: float = 0.9) -> None:
        self.seed, self.lr, self.gamma = seed, lr, gamma
        self._rng = np.random.default_rng(seed)
        sizes = [FEATURES, *HIDDEN_LAYERS, ACTIONS]
        self.online = Network(sizes, self._rng)
        self.target = Network(sizes, self._rng)
        self.target.move_towards(self.online, rate=1.0)
        self.epsilon = 0.0  # chance of a random day; above 0 only while training
        self._moments = [
            (np.zeros_like(p), np.zeros_like(p)) for p in self.online.params
        ]
        self._steps = 0

    def act(self, observation: Observation) -> np.ndarray:
        if self.epsilon > 0 and self._rng.random() < self.epsilon:
            q = self._rng.random((observation.age.size, ACTIONS))
        else:
            q = self.online.forward(zone_features(observation))[0]
        return select_actions(q, observation.feasible, observation.daily_capacity)

    def learn(self, batch: Batch, daily_capacity: int | None) -> float:
        """One gradient step; returns the Huber loss before it."""
        days, zones, features = batch.states.shape
        q, activations = self.online.forward(batch.states.reshape(-1, features))
        taken = (np.arange(q.shape[0]), batch.actions.reshape(-1))

        next_states = batch.next_states.reshape(-1, features)
        next_online = self.online.forward(next_states)[0].reshape(days, zones, ACTIONS)
        next_target = self.target.forward(next_states)[0].reshape(days, zones, ACTIONS)
        next_actions = np.stack(
            [
                select_actions(
                    next_online[day], batch.next_feasible[day], daily_capacity
                )
                for day in range(days)
            ]
        )
        next_value = np.take_along_axis(next_target, next_actions[..., None], axis=2)[
            ..., 0
        ]
        target = batch.rewards + self.gamma * (1.0 - batch.done[:, None]) * next_value

        error = q[taken] - target.reshape(-1)
        loss = np.mean(
            np.where(np.abs(error) <= 1.0, 0.5 * error**2, np.abs(error) - 0.5)
        )
        grad = np.zeros_like(q)
        grad[taken] = np.clip(error, -1.0, 1.0) / error.size
        self._adam_step(self.online.backward(activations, grad.astype(np.float32)))
        self.target.move_towards(self.online, TARGET_UPDATE_RATE)
        return float(loss)

    def _adam_step(
        self,
        grads: list[np.ndarray],
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self._steps += 1
        correction1, correction2 = 1 - beta1**self._steps, 1 - beta2**self._steps
        for param, grad, (m, v) in zip(self.online.params, grads, self._moments):
            m *= beta1
            m += (1 - beta1) * grad
            v *= beta2
            v += (1 - beta2) * grad**2
            param -= (
                self.lr * (m / correction1) / (np.sqrt(v / correction2) + eps)
            ).astype(param.dtype)

    def save(self, path: Path) -> None:
        arrays = {
            f"w{index}": weight for index, weight in enumerate(self.online.weights)
        }
        arrays |= {f"b{index}": bias for index, bias in enumerate(self.online.biases)}
        np.savez(path, seed=self.seed, gamma=self.gamma, **arrays)

    @classmethod
    def load(cls, path: Path) -> DQNPolicy:
        with np.load(path) as stored:
            policy = cls(seed=int(stored["seed"]), gamma=float(stored["gamma"]))
            for index in range(len(policy.online.weights)):
                policy.online.weights[index] = stored[f"w{index}"].astype(np.float32)
                policy.online.biases[index] = stored[f"b{index}"].astype(np.float32)
        policy.target.move_towards(policy.online, rate=1.0)
        return policy

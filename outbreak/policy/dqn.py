# What this file is for -------------------------------------------------------
# The learned sync policy for RQ3: a deep Q-network (DQN) at the central office
# that picks, each day, which zones sync and through which channel.
#
# How it decides:
#   - For every zone it builds a small state vector from what the office sees
#     (data age, recent cases, case change, today's connection, the setup).
#   - One shared network maps a zone's state to three Q-values:
#         Q(skip), Q(sync by internet), Q(sync by SMS)
#     ("Q-value" = its guess of the total future reward of that action).
#   - The gain of syncing a zone is its best working channel's Q minus Q(skip).
#     The `budget` zones with the largest gain are synced; the rest skip.
#
# How it learns (standard DQN [9], [10]):
#   - experience replay: past days are stored and re-sampled at random
#   - a target network, a slowly-following copy, makes the learning targets steady
#   - double DQN: the online network picks tomorrow's actions (under the budget,
#     exactly as it would really act), the target network values them
#   - Huber loss and the Adam optimiser
#
# Sharing one network over all zones means every day gives 29 lessons instead
# of one, and the same policy works for any number of zones or any budget.
#
# Written in plain numpy so the project needs no deep learning library.

from __future__ import annotations

from pathlib import Path

import numpy as np

from outbreak.policy.base import INTERNET, SKIP, SMS, Observation

FEATURES = 15
ACTIONS = 3  # skip, internet, sms


# The state vector of every zone, zones x FEATURES, roughly on a 0..1 scale.
def zone_features(observation: Observation) -> np.ndarray:
    zones = observation.age.size
    last7, prev7 = observation.seen_last7, observation.seen_prev7
    level = observation.level
    budget = observation.budget if observation.budget is not None else zones
    columns = [
        np.minimum(observation.age, 60) / 30.0,
        np.minimum(observation.age_full, 60) / 30.0,
        np.log1p(last7) / 5.0,
        np.log1p(prev7) / 5.0,
        (np.log1p(last7) - np.log1p(prev7)) / 3.0,
        np.log1p(observation.seen_total) / 8.0,
        level == 0,
        level == 1,
        level == 2,
        observation.feasible[:, INTERNET],
        observation.feasible[:, SMS],
        np.full(zones, float(observation.server_up)),
        np.full(zones, float(observation.tree)),
        np.full(zones, float(observation.has_sms)),
        np.full(zones, budget / zones),
    ]
    return np.column_stack(columns).astype(np.float32)


# Turn Q-values into today's actions under the budget (used to act AND to build
# the learning targets, so both follow the same rule).
def select_actions(q: np.ndarray, feasible: np.ndarray, budget: int | None) -> np.ndarray:
    zones = q.shape[0]
    sync_q = np.where(feasible[:, 1:], q[:, 1:], -np.inf)
    channel = 1 + np.argmax(sync_q, axis=1)
    best = sync_q[np.arange(zones), channel - 1]
    reachable = np.isfinite(best)
    gain = np.where(reachable, best - q[:, SKIP], -np.inf)
    order = np.lexsort((np.arange(zones), -gain))
    limit = zones if budget is None else budget
    chosen = [zone for zone in order if reachable[zone]][:limit]
    actions = np.full(zones, SKIP)
    actions[chosen] = channel[chosen]
    return actions


class _Network:
    # A fully connected network with ReLU hidden layers and a linear output

    def __init__(self, sizes: list[int], rng: np.random.Generator) -> None:
        self.weights = [rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)).astype(np.float32) for fan_in, fan_out in zip(sizes[:-1], sizes[1:])]
        self.biases = [np.zeros(fan_out, dtype=np.float32) for fan_out in sizes[1:]]

    @property
    def params(self) -> list[np.ndarray]:
        return [*self.weights, *self.biases]

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        activations = [x]
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            x = x @ weight + bias
            if layer < len(self.weights) - 1:
                x = np.maximum(x, 0.0)
            activations.append(x)
        return x, activations

    def backward(self, activations: list[np.ndarray], grad: np.ndarray) -> list[np.ndarray]:
        weight_grads, bias_grads = [], []
        for layer in reversed(range(len(self.weights))):
            weight_grads.append(activations[layer].T @ grad)
            bias_grads.append(grad.sum(axis=0))
            if layer > 0:
                grad = (grad @ self.weights[layer].T) * (activations[layer] > 0)
        return [*reversed(weight_grads), *reversed(bias_grads)]

    def copy_from(self, other: _Network, tau: float = 1.0) -> None:
        for mine, theirs in zip(self.params, other.params):
            mine *= 1.0 - tau
            mine += tau * theirs


class DQNPolicy:
    name = "dqn"

    def __init__(
        self,
        seed: int = 0,
        hidden: tuple[int, ...] = (64, 64),
        lr: float = 5e-4,
        gamma: float = 0.9,
        tau: float = 0.01,
    ) -> None:
        self.seed, self.hidden, self.lr, self.gamma, self.tau = seed, tuple(hidden), lr, gamma, tau
        self._rng = np.random.default_rng(seed)
        sizes = [FEATURES, *hidden, ACTIONS]
        self.online = _Network(sizes, self._rng)
        self.target = _Network(sizes, self._rng)
        self.target.copy_from(self.online)
        self.epsilon = 0.0  # chance of a random day while training; 0 when evaluating
        self._moments = [(np.zeros_like(p), np.zeros_like(p)) for p in self.online.params]
        self._steps = 0

    def q_values(self, features: np.ndarray) -> np.ndarray:
        return self.online.forward(features)[0]

    def act(self, observation: Observation) -> np.ndarray:
        if self.epsilon > 0 and self._rng.random() < self.epsilon:
            # Explore: random Q-values give random zones and random working channels
            q = self._rng.random((observation.age.size, ACTIONS))
        else:
            q = self.q_values(zone_features(observation))
        return select_actions(q, observation.feasible, observation.budget)

    # One gradient step on a batch of stored days. Arrays are days x zones (x ...).
    def learn(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        next_feasible: np.ndarray,
        done: np.ndarray,
        budget: int | None,
    ) -> float:
        days, zones, features = states.shape
        q, activations = self.online.forward(states.reshape(-1, features))
        flat_actions = actions.reshape(-1)
        q_taken = q[np.arange(q.shape[0]), flat_actions]

        next_flat = next_states.reshape(-1, features)
        next_online = self.online.forward(next_flat)[0].reshape(days, zones, ACTIONS)
        next_target = self.target.forward(next_flat)[0].reshape(days, zones, ACTIONS)
        next_actions = np.stack([select_actions(next_online[day], next_feasible[day], budget) for day in range(days)])
        next_value = np.take_along_axis(next_target, next_actions[..., None], axis=2)[..., 0]
        target = rewards + self.gamma * (1.0 - done[:, None]) * next_value

        error = q_taken - target.reshape(-1)
        loss = float(np.mean(np.where(np.abs(error) <= 1.0, 0.5 * error**2, np.abs(error) - 0.5)))
        grad = np.zeros_like(q)
        grad[np.arange(q.shape[0]), flat_actions] = np.clip(error, -1.0, 1.0) / error.size
        self._adam(self.online.backward(activations, grad.astype(np.float32)))
        self.target.copy_from(self.online, self.tau)
        return loss

    def _adam(self, grads: list[np.ndarray], beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self._steps += 1
        correction1, correction2 = 1 - beta1**self._steps, 1 - beta2**self._steps
        for param, grad, (m, v) in zip(self.online.params, grads, self._moments):
            m *= beta1
            m += (1 - beta1) * grad
            v *= beta2
            v += (1 - beta2) * grad**2
            param -= (self.lr * (m / correction1) / (np.sqrt(v / correction2) + eps)).astype(param.dtype)

    def save(self, path: Path) -> None:
        arrays = {f"w{index}": weight for index, weight in enumerate(self.online.weights)}
        arrays |= {f"b{index}": bias for index, bias in enumerate(self.online.biases)}
        np.savez(path, hidden=np.array(self.hidden), gamma=self.gamma, seed=self.seed, **arrays)

    @classmethod
    def load(cls, path: Path) -> DQNPolicy:
        with np.load(path) as stored:
            policy = cls(seed=int(stored["seed"]), hidden=tuple(int(size) for size in stored["hidden"]), gamma=float(stored["gamma"]))
            for index in range(len(policy.online.weights)):
                policy.online.weights[index] = stored[f"w{index}"].astype(np.float32)
                policy.online.biases[index] = stored[f"b{index}"].astype(np.float32)
        policy.target.copy_from(policy.online)
        return policy

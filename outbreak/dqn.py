"""The learned sync policy: a double DQN in PyTorch, with one network shared by all zones."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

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


def build_network(generator: torch.Generator) -> nn.Sequential:
    """Fully connected ReLU network with a linear output, one value per action."""
    first, second = HIDDEN_LAYERS
    network = nn.Sequential(
        nn.Linear(FEATURES, first),
        nn.ReLU(),
        nn.Linear(first, second),
        nn.ReLU(),
        nn.Linear(second, ACTIONS),
    )
    for layer in network:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(
                layer.weight, nonlinearity="relu", generator=generator
            )
            nn.init.zeros_(layer.bias)
    return network


class DQNPolicy:
    def __init__(self, seed: int, lr: float = 5e-4, gamma: float = 0.9) -> None:
        self.seed, self.gamma = seed, gamma
        self._rng = np.random.default_rng(seed)  # exploration
        self.online = build_network(torch.Generator().manual_seed(seed))
        self.target = copy.deepcopy(self.online)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.epsilon = 0.0  # chance of a random day; above 0 only while training
        self._frozen: list[tuple[np.ndarray, np.ndarray]] | None = None  # set by load

    def act(self, observation: Observation) -> np.ndarray:
        if self.epsilon > 0 and self._rng.random() < self.epsilon:
            q = self._rng.random((observation.age.size, ACTIONS))
        else:
            q = self.q_values(zone_features(observation))
        return select_actions(q, observation.feasible, observation.daily_capacity)

    def q_values(self, features: np.ndarray) -> np.ndarray:
        """Each zone's value of skip, internet and SMS.

        A loaded policy computes them in NumPy float32, the arithmetic the stored
        agents were tested with in the paper; PyTorch rounds marginally differently,
        which can flip zones whose values are nearly tied. It is also faster.
        """
        if self._frozen is None:
            with torch.no_grad():
                return self.online(torch.from_numpy(features)).numpy()
        hidden = features
        for layer, (weight, bias) in enumerate(self._frozen, start=1):
            hidden = hidden @ weight + bias
            if layer < len(self._frozen):
                hidden = np.maximum(hidden, 0.0)
        return hidden

    def learn(self, batch: Batch, daily_capacity: int | None) -> float:
        """One gradient step; returns the Huber loss before it."""
        self._frozen = None  # the weights change, so act through the network again
        target = self._learning_target(batch, daily_capacity)
        actions = torch.from_numpy(batch.actions).long().unsqueeze(-1)
        q = self.online(torch.from_numpy(batch.states)).gather(-1, actions).squeeze(-1)
        loss = nn.functional.huber_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._update_target()
        return loss.item()

    @torch.no_grad()
    def _learning_target(
        self, batch: Batch, daily_capacity: int | None
    ) -> torch.Tensor:
        """Double DQN: the online network picks the next actions, the target one values them."""
        next_states = torch.from_numpy(batch.next_states)
        next_q = self.online(next_states).numpy()
        next_actions = np.stack(
            [
                select_actions(q, feasible, daily_capacity)
                for q, feasible in zip(next_q, batch.next_feasible)
            ]
        )
        chosen = torch.from_numpy(next_actions).long().unsqueeze(-1)
        next_value = self.target(next_states).gather(-1, chosen).squeeze(-1)
        not_done = 1.0 - torch.from_numpy(batch.done).unsqueeze(-1)
        return torch.from_numpy(batch.rewards) + self.gamma * not_done * next_value

    @torch.no_grad()
    def _update_target(self) -> None:
        for slow, fast in zip(self.target.parameters(), self.online.parameters()):
            slow.lerp_(fast, TARGET_UPDATE_RATE)

    def save(self, path: Path) -> None:
        torch.save(
            {
                "seed": self.seed,
                "gamma": self.gamma,
                "network": self.online.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> DQNPolicy:
        """A trained policy for acting; the optimiser's state is not stored."""
        stored = torch.load(path, weights_only=True)
        policy = cls(seed=stored["seed"], gamma=stored["gamma"])
        policy.online.load_state_dict(stored["network"])
        policy.target.load_state_dict(stored["network"])
        policy._frozen = [
            (layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
            for layer in policy.online
            if isinstance(layer, nn.Linear)
        ]
        return policy

"""Learned sync policy (stub)."""

from __future__ import annotations

from outbreak.policy.base import Observation


class DQNPolicy:
    """Deep Q-network sync policy implementing SyncPolicy."""

    def __init__(self, seed: int) -> None:
        """Build the network and any replay state from an explicit seed."""
        raise NotImplementedError

    def act(self, observation: Observation) -> bool:
        """Return True to attempt a sync for this zone today."""
        raise NotImplementedError

    def update(
        self,
        observation: Observation,
        action: bool,
        reward: float,
        next_observation: Observation,
    ) -> None:
        """Learn from one transition."""
        raise NotImplementedError

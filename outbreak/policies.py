"""Fixed rules that choose which zones sync each day, and the slot assignment they share."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from outbreak.sync import INTERNET, SKIP, SMS, Observation


class Policy(Protocol):
    def act(self, observation: Observation) -> np.ndarray:
        """Return SKIP, INTERNET or SMS for every zone, at most daily_capacity of them not SKIP."""
        ...


def assign_slots(
    scores: np.ndarray,
    channels: np.ndarray,
    reachable: np.ndarray,
    daily_capacity: int | None,
    tie_break: np.ndarray | None = None,
) -> np.ndarray:
    """Give the day's slots to the reachable zones with the highest scores.

    `channels` is the channel each zone would use. Ties go to the higher
    `tie_break`, then to the earlier zone.
    """
    zones = scores.size
    ties = np.zeros(zones) if tie_break is None else tie_break
    order = np.lexsort((np.arange(zones), -ties, -scores))
    chosen = order[reachable[order]][
        : zones if daily_capacity is None else daily_capacity
    ]
    actions = np.full(zones, SKIP)
    actions[chosen] = channels[chosen]
    return actions


def rank_and_sync(scores: np.ndarray, observation: Observation) -> np.ndarray:
    """Sync the top zones, each by internet when it works and by SMS otherwise."""
    feasible = observation.feasible
    channels = np.where(feasible[:, INTERNET], INTERNET, SMS)
    reachable = feasible[:, INTERNET] | feasible[:, SMS]
    return assign_slots(
        scores.astype(float),
        channels,
        reachable,
        observation.daily_capacity,
        observation.age,
    )


class FixedRotation:
    """Zones take turns in a fixed order."""

    def __init__(self) -> None:
        self._next = 0

    def act(self, observation: Observation) -> np.ndarray:
        zones = observation.age.size
        turns_away = (np.arange(zones) - self._next) % zones
        actions = rank_and_sync(-turns_away, observation)
        synced = np.flatnonzero(actions)
        if synced.size:
            last = synced[np.argmax(turns_away[synced])]
            self._next = (last + 1) % zones
        return actions


class MaxAge:
    """Oldest data first."""

    def act(self, observation: Observation) -> np.ndarray:
        return rank_and_sync(observation.age, observation)


class MostCases:
    """Most cases seen in the last 7 days first."""

    def act(self, observation: Observation) -> np.ndarray:
        return rank_and_sync(observation.seen_last7, observation)


class AgeTimesChange:
    """Largest data age times week-on-week change in seen cases first."""

    def act(self, observation: Observation) -> np.ndarray:
        change = np.abs(observation.seen_last7 - observation.seen_prev7)
        return rank_and_sync(observation.age * change, observation)


class RandomZones:
    """Any reachable zones, as a floor."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, observation: Observation) -> np.ndarray:
        return rank_and_sync(self._rng.random(observation.age.size), observation)


RULES = {
    "fixed_rotation": FixedRotation,
    "max_age": MaxAge,
    "most_cases": MostCases,
    "age_x_change": AgeTimesChange,
    "random": RandomZones,
}


def make_rule(name: str, seed: int = 0) -> Policy:
    """Build a fixed rule; only the random rule uses the seed."""
    if name not in RULES:
        raise ValueError(f"Unknown rule {name!r}; expected one of {sorted(RULES)}")
    return RandomZones(seed) if name == "random" else RULES[name]()

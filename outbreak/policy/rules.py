# What this file is for -------------------------------------------------------
# The fixed sync rules the DQN is compared with (RQ3). Each one scores every
# zone, then syncs the top `budget` zones that can be reached today, each by its
# best working channel (outbreak/policy/base.py).
#
#   fixed_rotation  zones take turns in a fixed order: a fixed sync schedule,
#                   like the fixed designs used in real systems [4], [6]
#   max_age         the zone with the oldest data first (baseline in [8])
#   most_cases      the zone with the most recent cases first: the greedy rule
#                   (greedy baselines in [9], [10])
#   age_x_change    (data age) x (change in cases last week): balances old data
#                   and fast growth (slide 5, rule 3)
#   random          any reachable zones, as a sanity floor
#
# The rules see only what the office sees, exactly like the DQN, and like the
# DQN they never waste a slot on a zone that cannot be reached today.

from __future__ import annotations

import numpy as np

from outbreak.policy.base import Observation, pick_top


class FixedRotation:
    name = "fixed_rotation"

    def __init__(self) -> None:
        self._next = 0

    def act(self, observation: Observation) -> np.ndarray:
        zones = observation.age.size
        # Distance in the rotation from the zone whose turn it is: smaller goes first
        scores = -((np.arange(zones) - self._next) % zones).astype(float)
        actions = pick_top(scores, observation)
        synced = np.flatnonzero(actions)
        if synced.size:
            # The turn passes to the zone after the last one served
            last = max(synced, key=lambda zone: (zone - self._next) % zones)
            self._next = (last + 1) % zones
        return actions


class MaxAge:
    name = "max_age"

    def act(self, observation: Observation) -> np.ndarray:
        return pick_top(observation.age.astype(float), observation)


class MostCases:
    name = "most_cases"

    def act(self, observation: Observation) -> np.ndarray:
        return pick_top(observation.seen_last7.astype(float), observation)


class AgeTimesChange:
    name = "age_x_change"

    def act(self, observation: Observation) -> np.ndarray:
        change = np.abs(observation.seen_last7 - observation.seen_prev7)
        return pick_top(observation.age * change, observation)


class RandomRule:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def act(self, observation: Observation) -> np.ndarray:
        return pick_top(self._rng.random(observation.age.size), observation)


RULES = {
    "fixed_rotation": FixedRotation,
    "max_age": MaxAge,
    "most_cases": MostCases,
    "age_x_change": AgeTimesChange,
    "random": RandomRule,
}


def make_rule(name: str, seed: int = 0):
    if name not in RULES:
        raise ValueError(f"Unknown rule {name!r}; expected one of {sorted(RULES)}")
    return RULES[name](seed) if name == "random" else RULES[name]()

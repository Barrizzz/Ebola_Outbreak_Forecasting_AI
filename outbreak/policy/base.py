# What this file is for -------------------------------------------------------
# What every sync policy (fixed rule or DQN) looks like, and the shared way of
# turning "how much I want each zone" into today's actions under the budget.
#
# A policy is called once a day with the office's Observation and returns one
# channel per zone: SKIP, INTERNET (full records) or SMS (a count only), with at
# most `budget` zones not skipped.

from __future__ import annotations

from typing import Protocol

import numpy as np

from outbreak.sim.env import INTERNET, SKIP, SMS, Observation

__all__ = ["INTERNET", "SKIP", "SMS", "Observation", "SyncPolicy", "pick_top"]


class SyncPolicy(Protocol):
    name: str

    def act(self, observation: Observation) -> np.ndarray:
        ...


# Sync the `budget` reachable zones with the highest score, each by its best
# working channel (internet, which carries full records, before SMS). Ties go to
# the zone with the older data, then to the earlier zone in the list.
def pick_top(scores: np.ndarray, observation: Observation) -> np.ndarray:
    feasible = observation.feasible
    reachable = feasible[:, INTERNET] | feasible[:, SMS]
    actions = np.full(scores.shape[0], SKIP)
    if not reachable.any():
        return actions
    budget = observation.budget if observation.budget is not None else scores.shape[0]
    order = np.lexsort((np.arange(scores.shape[0]), -observation.age, -np.asarray(scores, float)))
    chosen = [zone for zone in order if reachable[zone]][:budget]
    for zone in chosen:
        actions[zone] = INTERNET if feasible[zone, INTERNET] else SMS
    return actions

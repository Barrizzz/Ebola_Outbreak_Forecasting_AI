"""Sync policy protocol."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass(frozen=True)
class Observation:
    """What a policy sees for one zone on one day."""

    zone: str
    date: pd.Timestamp
    staleness_days: int
    unsynced_cases: int
    link_up: bool


class SyncPolicy(Protocol):
    """Decides when a node pushes its data."""

    def act(self, observation: Observation) -> bool:
        """Return True to attempt a sync for this zone today."""
        ...

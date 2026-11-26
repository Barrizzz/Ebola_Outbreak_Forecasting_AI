# Reporting nodes and the central store they sync to.

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd


class Node:
    # A health zone holding reports it has not yet pushed, one record per day

    def __init__(self, zone: str, link_up_prob: float = 1.0, seed: int | np.random.SeedSequence = 0) -> None:
        # The link draw is only used by the every_k / threshold runner; the sync
        # designs take their connection levels from a shared schedule instead
        self.zone = zone
        self.link_up_prob = link_up_prob
        self._rng = np.random.default_rng(seed)
        self._pending: list[tuple[pd.Timestamp, int]] = []

    @property
    def unsynced_cases(self) -> int:
        # Cases held locally and not yet pushed
        return sum(cases for _, cases in self._pending)

    @property
    def pending_dates(self) -> list[pd.Timestamp]:
        # Days whose records are held locally
        return [date for date, _ in self._pending]

    @property
    def pending(self) -> list[tuple[pd.Timestamp, int]]:
        # A copy of the records held locally
        return list(self._pending)

    def receive(self, date: pd.Timestamp, cases: int) -> None:
        # Record the cases reported to this node on a given day
        self._pending.append((date, cases))

    def draw_link(self) -> bool:
        # Draw whether the link is up today
        return bool(self._rng.binomial(1, self.link_up_prob))

    def flush(self) -> list[tuple[pd.Timestamp, int]]:
        # Return all pending records and clear them
        records, self._pending = self._pending, []
        return records

    def flush_first(self, days: int) -> list[tuple[pd.Timestamp, int]]:
        # Return the oldest `days` records and keep the rest, for a short session
        records, self._pending = self._pending[:days], self._pending[days:]
        return records


class CentralStore:
    # The forecaster's view of each zone, as of the newest data it has received

    def __init__(self, zones: Iterable[str], start: pd.Timestamp) -> None:
        # An empty store, treating `start` as every zone's last update
        self.last_synced: dict[str, pd.Timestamp] = {zone: start for zone in zones}
        self._records: dict[str, list[tuple[pd.Timestamp, int]]] = {zone: [] for zone in self.last_synced}
        # SMS totals spread over days whose full records have not arrived yet
        self._provisional: dict[str, dict[pd.Timestamp, int]] = {zone: {} for zone in self.last_synced}

    def ingest(
        self,
        zone: str,
        records: list[tuple[pd.Timestamp, int]],
        now: pd.Timestamp,
        as_of: pd.Timestamp | None = None,
    ) -> None:
        # Store full records pushed by a zone. `as_of` is the day the newest data in
        # the push was current (earlier than `now` when a hub relayed it); it
        # defaults to `now`. Full records replace any SMS estimate for their days.
        self._records[zone].extend(records)
        for date, _ in records:
            self._provisional[zone].pop(date, None)
        self.last_synced[zone] = max(self.last_synced[zone], now if as_of is None else as_of)

    def estimated_dates(self, zone: str) -> set[pd.Timestamp]:
        # Days the store has an SMS estimate for, still waiting for full records
        return set(self._provisional[zone])

    def ingest_summary(self, zone: str, dates: Sequence[pd.Timestamp], total: int, now: pd.Timestamp) -> None:
        # An SMS carries only the number of new cases since the zone's previous
        # report, so spread that total as evenly as whole counts allow over the
        # days it covers. Earlier estimates stay until full records replace them.
        if not dates:
            return
        cumulative = np.rint(total * np.arange(len(dates) + 1) / len(dates)).astype(int)
        self._provisional[zone].update(zip(dates, np.diff(cumulative).tolist()))
        self.last_synced[zone] = max(self.last_synced[zone], now)

    def staleness(self, zone: str, now: pd.Timestamp) -> int:
        # Age of information: days since the newest data the store holds for the zone
        return (now - self.last_synced[zone]).days

    def history(self) -> pd.DataFrame:
        # Everything received so far, full records and SMS estimates, with columns zone, date, cases
        rows = [(zone, date, cases) for zone, records in self._records.items() for date, cases in records]
        rows += [
            (zone, date, cases)
            for zone, estimates in self._provisional.items()
            for date, cases in estimates.items()
        ]
        return pd.DataFrame(rows, columns=["zone", "date", "cases"])

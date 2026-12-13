"""A slow, object-per-zone version of the sync setups, used to check outbreak.sync.

It shares no code with the array simulator, so the two can only agree day by day
if both move data the same way.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from outbreak.network import Level, Schedule
from outbreak.sync import SETUPS

Records = list[tuple[pd.Timestamp, int]]


class Office:
    def __init__(self, zones: list[str], start: pd.Timestamp) -> None:
        self.newest = dict.fromkeys(zones, start)
        self.records: dict[str, dict[pd.Timestamp, int]] = {zone: {} for zone in zones}
        self.estimates: dict[str, dict[pd.Timestamp, int]] = {
            zone: {} for zone in zones
        }

    def store_records(self, zone: str, records: Records) -> None:
        for date, cases in records:
            self.records[zone][date] = cases
            self.estimates[zone].pop(date, None)
        self.newest[zone] = max(self.newest[zone], records[-1][0])

    def store_text(self, zone: str, dates: list[pd.Timestamp], total: int) -> None:
        cumulative = np.rint(total * np.arange(len(dates) + 1) / len(dates)).astype(int)
        self.estimates[zone].update(zip(dates, np.diff(cumulative).tolist()))
        self.newest[zone] = max(self.newest[zone], dates[-1])

    def counts(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        held = {zone: self.records[zone] | self.estimates[zone] for zone in self.newest}
        return pd.DataFrame(held).reindex(dates).fillna(0)


class ReferenceSync:
    """Every zone syncs whenever its connection allows."""

    def __init__(
        self,
        setup: str,
        zone_hubs: dict[str, str],
        schedule: Schedule,
        short_days: int,
        lag_days: int,
    ) -> None:
        self.setup, self.zone_hubs, self.schedule = SETUPS[setup], zone_hubs, schedule
        self.short_days, self.lag = short_days, pd.Timedelta(days=lag_days)
        self.queues: dict[str, Records] = {zone: [] for zone in zone_hubs}
        self.hub_batches: dict[str, list[tuple[str, Records, pd.Timestamp]]] = (
            defaultdict(list)
        )
        self.office = Office(list(zone_hubs), schedule.levels.index[0])

    def step(self, date: pd.Timestamp, reports: dict[str, int]) -> None:
        for zone, cases in reports.items():
            self.queues[zone].append((date, cases))
        server_up = self.schedule.server_up[date]
        for zone in self.queues:
            if self.schedule.levels.at[date, zone] == Level.INTERNET and (
                self.setup.tree or server_up
            ):
                records = self._flush(zone, date)
                if self.setup.tree:
                    self.hub_batches[self.zone_hubs[zone]].append((zone, records, date))
                else:
                    self.office.store_records(zone, records)
        if server_up:
            self._forward(date)
            if self.setup.sms:
                self._text(date)

    def held_cases(self, zone: str) -> int:
        at_hub = [
            batch
            for batch in self.hub_batches[self.zone_hubs[zone]]
            if batch[0] == zone
        ]
        waiting = self.queues[zone] + [
            record for _, records, _ in at_hub for record in records
        ]
        return sum(cases for _, cases in waiting)

    def _flush(self, zone: str, date: pd.Timestamp) -> Records:
        short = self.schedule.short_session.at[date, zone]
        size = self.short_days if short else len(self.queues[zone])
        records, self.queues[zone] = self.queues[zone][:size], self.queues[zone][size:]
        return records

    def _forward(self, date: pd.Timestamp) -> None:
        for hub, batches in self.hub_batches.items():
            if self.schedule.hub_up.at[date, hub]:
                for zone, records, arrived in batches:
                    if arrived <= date - self.lag:
                        self.office.store_records(zone, records)
                self.hub_batches[hub] = [
                    batch for batch in batches if batch[2] > date - self.lag
                ]

    def _text(self, date: pd.Timestamp) -> None:
        for zone, queue in self.queues.items():
            if self.schedule.levels.at[date, zone] == Level.SMS:
                new = [
                    (day, cases)
                    for day, cases in queue
                    if day not in self.office.estimates[zone]
                ]
                if new:
                    self.office.store_text(
                        zone, [day for day, _ in new], sum(cases for _, cases in new)
                    )

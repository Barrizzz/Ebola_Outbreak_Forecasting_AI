# The four synchronization setups compared in RQ1 (star / tree x internet only /
# internet + SMS), plus the no-outage reference.
#
#                    internet only     internet + SMS
#   star             DirectSync        SmsFallback
#   tree (hub)       RelayHub          RelaySms

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

import pandas as pd

from outbreak.sim.network import CentralStore, Node
from outbreak.sim.outages import Level, Schedule


class SyncDesign(Protocol):
    name: str

    def step(self, date: pd.Timestamp, nodes: Sequence[Node], store: CentralStore, schedule: Schedule) -> set[str]:
        # Move today's data and return the zones whose data reached the server today
        ...

    def held_cases(self, node: Node) -> int:
        # Cases from this zone that the server has not received in full yet
        ...


class DirectSync:
    # Each zone stores its data offline and pushes it straight to the server on any
    # internet day (SORMAS direct setup). A short session only fits the oldest few days.

    name = "direct"

    def __init__(self, short_session_days: int) -> None:
        self.short_session_days = short_session_days

    def step(self, date: pd.Timestamp, nodes: Sequence[Node], store: CentralStore, schedule: Schedule) -> set[str]:
        if not schedule.server_up[date]:
            return set()
        updated = set()
        for node in nodes:
            if schedule.levels.at[date, node.zone] == Level.INTERNET:
                short = bool(schedule.short_session.at[date, node.zone])
                records = node.flush_first(self.short_session_days) if short else node.flush()
                if records:
                    # The newest day pushed is how current the server now is for this zone
                    store.ingest(node.zone, records, date, as_of=records[-1][0])
                    updated.add(node.zone)
        return updated

    def held_cases(self, node: Node) -> int:
        return node.unsynced_cases


class IdealSync(DirectSync):
    # Direct sync run on an always-connected schedule: the best any design could do
    name = "ideal"


class SmsFallback(DirectSync):
    # Direct sync on internet days. On phone-signal-only days the zone texts the
    # number of new cases since its previous report; the full records follow on
    # the next internet day.

    name = "sms"

    def step(self, date: pd.Timestamp, nodes: Sequence[Node], store: CentralStore, schedule: Schedule) -> set[str]:
        updated = super().step(date, nodes, store, schedule)
        if schedule.server_up[date]:
            updated |= send_sms(date, nodes, store, schedule)
        return updated


class RelayHub:
    # Tree, internet only. Each zone hands its data to its provincial hub, which
    # forwards it to the server (SORMAS health-zone setup). A zone reaches its hub
    # only on an internet day, and a short session only fits the oldest few days,
    # exactly as in DirectSync. The hub needs its own link and the server, and
    # forwards a batch only after `lag_days` of processing.

    name = "relay"

    def __init__(self, zone_hubs: Mapping[str, str], lag_days: int, short_session_days: int) -> None:
        self.zone_hubs = dict(zone_hubs)
        self.lag_days = lag_days
        self.short_session_days = short_session_days
        # hub -> list of (zone, records, as_of, arrived)
        self._held: dict[str, list[tuple[str, list[tuple[pd.Timestamp, int]], pd.Timestamp, pd.Timestamp]]] = {
            hub: [] for hub in set(self.zone_hubs.values())
        }

    def step(self, date: pd.Timestamp, nodes: Sequence[Node], store: CentralStore, schedule: Schedule) -> set[str]:
        for node in nodes:
            if schedule.levels.at[date, node.zone] == Level.INTERNET and node.pending_dates:
                short = bool(schedule.short_session.at[date, node.zone])
                records = node.flush_first(self.short_session_days) if short else node.flush()
                # The newest day handed over is how current this batch is
                self._held[self.zone_hubs[node.zone]].append((node.zone, records, records[-1][0], date))
        return self._forward(date, store, schedule)

    def _forward(self, date: pd.Timestamp, store: CentralStore, schedule: Schedule) -> set[str]:
        updated = set()
        if not schedule.server_up[date]:
            return updated
        ready_before = date - pd.Timedelta(days=self.lag_days)
        for hub, batches in self._held.items():
            if not schedule.hub_up.at[date, hub]:
                continue
            keep = []
            for zone, records, as_of, arrived in batches:
                if arrived <= ready_before:
                    store.ingest(zone, records, date, as_of=as_of)
                    updated.add(zone)
                else:
                    keep.append((zone, records, as_of, arrived))
            self._held[hub] = keep
        return updated

    def held_cases(self, node: Node) -> int:
        at_hub = sum(
            cases
            for zone, records, _, _ in self._held[self.zone_hubs[node.zone]]
            if zone == node.zone
            for _, cases in records
        )
        return node.unsynced_cases + at_hub


class RelaySms(RelayHub):
    # Tree, internet + SMS. Full records travel through the hub as in RelayHub. On
    # a phone-signal-only day the zone texts the number of new cases since its
    # previous report straight to the central office: an SMS goes over the phone
    # network, not through the hub (the DHIS2 SMS reporting in [6]).

    name = "relay_sms"

    def step(self, date: pd.Timestamp, nodes: Sequence[Node], store: CentralStore, schedule: Schedule) -> set[str]:
        updated = super().step(date, nodes, store, schedule)
        if schedule.server_up[date]:
            updated |= send_sms(date, nodes, store, schedule)
        return updated


def send_sms(date: pd.Timestamp, nodes: Sequence[Node], store: CentralStore, schedule: Schedule) -> set[str]:
    # Every zone on a phone-signal-only day texts the cases it holds that the
    # server has neither in full nor as an earlier estimate
    updated = set()
    for node in nodes:
        if schedule.levels.at[date, node.zone] != Level.SMS:
            continue
        already_reported = store.estimated_dates(node.zone)
        new = [(day, cases) for day, cases in node.pending if day not in already_reported]
        if new:
            store.ingest_summary(node.zone, [day for day, _ in new], sum(cases for _, cases in new), date)
            updated.add(node.zone)
    return updated

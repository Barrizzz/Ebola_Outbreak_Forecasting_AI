"""Move case data from zones to the central office, one day at a time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from outbreak.network import Level, World

SKIP, INTERNET, SMS = 0, 1, 2


class Setup(NamedTuple):
    tree: bool  # full records travel through a province hub
    sms: bool  # zones can text a case count straight to the office


SETUPS = {
    "ideal": Setup(tree=False, sms=False),
    "direct": Setup(tree=False, sms=False),
    "sms": Setup(tree=False, sms=True),
    "relay": Setup(tree=True, sms=False),
    "relay_sms": Setup(tree=True, sms=True),
}


@dataclass(frozen=True)
class Observation:
    """What the office knows at the start of a day; arrays have one entry per zone."""

    day: int
    age: np.ndarray  # AoI: days since the newest data of any kind
    age_full: np.ndarray  # days since the newest full records
    seen_last7: np.ndarray  # cases the office holds for the last 7 days
    seen_prev7: np.ndarray  # cases the office holds for the 7 days before that
    seen_total: np.ndarray
    level: np.ndarray  # today's connection Level
    feasible: np.ndarray  # zones x (skip, internet, sms): channels that can work today
    server_up: bool
    tree: bool
    has_sms: bool
    daily_capacity: int | None


class HubBatch(NamedTuple):
    zone: int
    start: int
    stop: int
    handed_over: int


class SyncSimulator:
    """The office's copy of the outbreak under one setup.

    `daily_capacity` is how many zones' reports the office can fully process in a day
    (staff time and airtime, not bandwidth); a policy chooses which. With None, every
    zone uses whatever its connection allows.
    """

    def __init__(
        self, world: World, setup: str, daily_capacity: int | None = None
    ) -> None:
        if setup not in SETUPS:
            raise ValueError(
                f"Unknown setup {setup!r}; expected one of {sorted(SETUPS)}"
            )
        if daily_capacity is not None and daily_capacity < 1:
            raise ValueError("daily_capacity must be at least 1, or None for no limit")
        self.tree, self.has_sms = SETUPS[setup]
        self.daily_capacity = daily_capacity
        self.zones = list(world.zones)
        schedule = world.schedule
        self.reported = world.reported[self.zones].to_numpy(dtype=float)
        self.truth = world.truth[self.zones].to_numpy(dtype=float)
        self.levels = schedule.levels[self.zones].to_numpy(dtype=int)
        self.short = schedule.short_session[self.zones].to_numpy(dtype=bool)
        hubs = sorted(set(world.zone_hubs.values()))
        self.hub_of = np.array(
            [hubs.index(world.zone_hubs[zone]) for zone in self.zones]
        )
        self.hub_up = schedule.hub_up[hubs].to_numpy(dtype=bool)
        self.server_up = schedule.server_up.to_numpy(dtype=bool)
        self.sms_lost = schedule.sms_lost[self.zones].to_numpy(dtype=bool)
        self.short_days = world.scenario.short_session_days
        self.sms_daily_counts = world.scenario.sms_daily_counts
        self.lag_days = world.scenario.hub_lag_days
        self.days, self.n_zones = self.reported.shape

        self.day = -1  # the last day stepped
        self.unsent_from = np.zeros(
            self.n_zones, dtype=int
        )  # first day still held at the zone
        self.full_until = np.zeros(
            self.n_zones, dtype=int
        )  # full records held for days before this
        self.sms_until = np.zeros(
            self.n_zones, dtype=int
        )  # days before this were texted
        self.covered = np.zeros(
            (self.days + 1, self.n_zones), dtype=bool
        )  # days held in any form
        self.known = np.zeros(
            (self.days, self.n_zones)
        )  # full records plus SMS estimates
        self.full = np.zeros((self.days, self.n_zones))  # full records only
        self.as_of = np.zeros(
            self.n_zones, dtype=int
        )  # day the newest data was current
        self.as_of_full = np.zeros(self.n_zones, dtype=int)
        self.ever = np.zeros(
            self.n_zones, dtype=bool
        )  # has the office ever heard from the zone?
        self.updated = np.zeros(
            self.n_zones, dtype=bool
        )  # did data reach the office today?
        self.syncs = 0
        self._hub_batches: list[HubBatch] = []

    @property
    def done(self) -> bool:
        return self.day >= self.days - 1

    def observe(self) -> Observation:
        """The office's view at the start of the next day, before anyone acts."""
        day = self.day + 1
        level = self.levels[day]
        up = bool(self.server_up[day])
        feasible = np.zeros((self.n_zones, 3), dtype=bool)
        feasible[:, SKIP] = True
        feasible[:, INTERNET] = (level == Level.INTERNET) & (self.tree or up)
        feasible[:, SMS] = self.has_sms & (level >= Level.SMS) & up
        return Observation(
            day=day,
            age=day - self.as_of,
            age_full=day - self.as_of_full,
            seen_last7=week_total(self.known, day, 0),
            seen_prev7=week_total(self.known, day, 1),
            seen_total=self.known[: day + 1].sum(axis=0),
            level=level.copy(),
            feasible=feasible,
            server_up=up,
            tree=self.tree,
            has_sms=self.has_sms,
            daily_capacity=self.daily_capacity,
        )

    def step(self, actions: np.ndarray | None = None) -> None:
        """Simulate one day; `actions` holds SKIP, INTERNET or SMS per zone, None means no limit."""
        if self.done:
            raise RuntimeError("The outbreak is over")
        day = self.day = self.day + 1
        self.updated[:] = False
        level, up = self.levels[day], bool(self.server_up[day])
        if actions is None:
            internet = level == Level.INTERNET
            sms = (level == Level.SMS) & self.has_sms
        else:
            self._check_actions(actions)
            # A channel the connection cannot carry fails but still uses its slot
            internet = (actions == INTERNET) & (level == Level.INTERNET)
            sms = (actions == SMS) & (level >= Level.SMS) & self.has_sms

        if self.tree or up:
            for zone in np.flatnonzero(internet):
                self._send_records(zone, day)
        if self.tree and up:
            self._forward_from_hubs(day)
        if up:
            # A lost text uses its slot; the zone's next text covers the same days again
            for zone in np.flatnonzero(sms & ~self.sms_lost[day]):
                self._send_text(zone, day)

    def held_cases(self) -> np.ndarray:
        """Cases not yet at the office in full, whether at the zone or at its hub."""
        end = self.day + 1
        held = np.array(
            [
                self.reported[self.unsent_from[zone] : end, zone].sum()
                for zone in range(self.n_zones)
            ]
        )
        for batch in self._hub_batches:
            held[batch.zone] += self.reported[
                batch.start : batch.stop, batch.zone
            ].sum()
        return held

    def complete_until(self, view: str) -> np.ndarray:
        """First day per zone the office has no data for, in the "full" or "all" view."""
        # A text can overtake full records still waiting at a hub, so the newest
        # day held does not mean every earlier day is held
        return (
            self.full_until.copy()
            if view == "full"
            else np.argmin(self.covered, axis=0)
        )

    def counts(self, view: str) -> np.ndarray:
        """Daily counts the office holds: "full" records only, or "all" with SMS estimates."""
        return self.full if view == "full" else self.known

    def _check_actions(self, actions: np.ndarray) -> None:
        if actions.shape != (self.n_zones,):
            raise ValueError("actions needs one channel per zone")
        requested = int((actions != SKIP).sum())
        if self.daily_capacity is not None and requested > self.daily_capacity:
            raise ValueError(
                f"{requested} syncs requested but daily_capacity is {self.daily_capacity}"
            )

    def _send_records(self, zone: int, day: int) -> None:
        start = self.unsent_from[zone]
        stop = (
            min(start + self.short_days, day + 1) if self.short[day, zone] else day + 1
        )
        self.unsent_from[zone] = stop
        self.syncs += 1
        if self.tree:
            self._hub_batches.append(HubBatch(zone, start, stop, day))
        else:
            self._store_records(zone, start, stop)

    def _forward_from_hubs(self, day: int) -> None:
        waiting = []
        for batch in self._hub_batches:
            ready = batch.handed_over <= day - self.lag_days
            if ready and self.hub_up[day, self.hub_of[batch.zone]]:
                self._store_records(batch.zone, batch.start, batch.stop)
            else:
                waiting.append(batch)
        self._hub_batches = waiting

    def _store_records(self, zone: int, start: int, stop: int) -> None:
        self.known[start:stop, zone] = self.reported[start:stop, zone]
        self.full[start:stop, zone] = self.reported[start:stop, zone]
        self.covered[start:stop, zone] = True
        self.full_until[zone] = max(self.full_until[zone], stop)
        self.as_of[zone] = max(self.as_of[zone], stop - 1)
        self.as_of_full[zone] = max(self.as_of_full[zone], stop - 1)
        self.ever[zone] = True
        self.updated[zone] = True

    def _send_text(self, zone: int, day: int) -> None:
        start = max(self.unsent_from[zone], self.sms_until[zone])
        if start > day:
            return
        counts = self.reported[start : day + 1, zone]
        if not self.sms_daily_counts:
            # With only a total, the office spreads it over the days it covers
            days = counts.size
            cumulative = np.rint(counts.sum() * np.arange(days + 1) / days)
            counts = np.diff(cumulative)
        self.known[start : day + 1, zone] = counts
        self.covered[start : day + 1, zone] = True
        self.sms_until[zone] = day + 1
        self.as_of[zone] = day
        self.ever[zone] = True
        self.updated[zone] = True
        self.syncs += 1


def week_total(daily: np.ndarray, day: int, weeks_back: int) -> np.ndarray:
    """Per-zone sum over the 7 days ending `weeks_back` weeks before `day`."""
    end = day - 7 * weeks_back
    if end < 0:
        return np.zeros(daily.shape[1])
    return daily[max(end - 6, 0) : end + 1].sum(axis=0)

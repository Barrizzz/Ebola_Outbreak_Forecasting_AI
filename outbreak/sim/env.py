# What this file is for -------------------------------------------------------
# A fast, array-based version of the sync simulation, with an optional daily
# SYNC BUDGET: the central office can only sync K zones a day, so someone (a
# fixed rule or the DQN) has to choose which zones, and through which channel.
#
# Without a budget it moves data exactly like the objects in designs.py (a test
# checks this day by day), so RQ1, RQ2 and RQ3 all run on the same network.
#
# Pipeline step 3 (sync), for every experiment.
#
# Jargon, once:
#   setup   = topology x channel. Star or tree (relay hub), internet only or
#             internet + SMS. "ideal" is the no-outage reference.
#   channel = how one sync travels: internet (all full records the zone holds,
#             or only the oldest few on a short session) or SMS (a count only).
#   AoI     = age of information: days since the newest data the office holds.
#   budget  = how many zones the office can sync per day (None = no limit).

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from outbreak.sim.outages import Level
from outbreak.sim.world import World

SKIP, INTERNET, SMS = 0, 1, 2
CHANNELS = ("skip", "internet", "sms")

# setup name -> (tree topology?, SMS channel?)
SETUPS = {
    "ideal": (False, False),
    "direct": (False, False),
    "sms": (False, True),
    "relay": (True, False),
    "relay_sms": (True, True),
}


# What a sync policy sees on one day, before it acts. Every array has one entry
# per zone, in the order of SyncEnv.zones.
@dataclass(frozen=True)
class Observation:
    day: int
    age: np.ndarray  # AoI: days since the newest data of any kind (full or SMS)
    age_full: np.ndarray  # days since the newest FULL records
    seen_last7: np.ndarray  # cases the office holds for the last 7 days
    seen_prev7: np.ndarray  # cases the office holds for the 7 days before that
    seen_total: np.ndarray  # all cases the office holds for the zone
    level: np.ndarray  # today's connection Level (0 none, 1 phone signal, 2 internet)
    feasible: np.ndarray  # (zones, 3) bool: which channels can work today; skip always can
    server_up: bool
    tree: bool
    has_sms: bool
    budget: int | None


class SyncEnv:
    def __init__(self, world: World, setup: str, budget: int | None = None) -> None:
        if setup not in SETUPS:
            raise ValueError(f"Unknown setup {setup!r}; expected one of {sorted(SETUPS)}")
        if budget is not None and budget < 1:
            raise ValueError("budget must be at least 1, or None for no limit")
        if world.scenario is None:
            raise ValueError("The world must carry its scenario; build it with prepare_run")
        self.world = world
        self.setup = setup
        self.tree, self.has_sms = SETUPS[setup]
        self.budget = budget
        self.zones = list(world.zones)
        schedule = world.schedule
        self.reported = world.reported.reindex(columns=self.zones).to_numpy(dtype=float)
        self.truth = world.truth.reindex(columns=self.zones).to_numpy(dtype=float)
        self.levels = schedule.levels.reindex(columns=self.zones).to_numpy(dtype=int)
        self.short = schedule.short_session.reindex(columns=self.zones).to_numpy(dtype=bool)
        hubs = sorted(set(world.zone_hubs.values()))
        self.hub_of = np.array([hubs.index(world.zone_hubs[zone]) for zone in self.zones])
        self.hub_up = schedule.hub_up.reindex(columns=hubs).to_numpy(dtype=bool)
        self.server_up = schedule.server_up.to_numpy(dtype=bool)
        self.short_days = world.scenario.short_session_days
        self.lag_days = world.scenario.hub_lag_days
        self.days, self.n_zones = self.reported.shape
        self.reset()

    # Start the outbreak again from day 0 with an empty office.
    def reset(self) -> None:
        days, zones = self.days, self.n_zones
        self.day = -1  # the last day stepped
        self.node_from = np.zeros(zones, dtype=int)  # first day the zone has not handed over yet
        self.full_until = np.zeros(zones, dtype=int)  # the office has full records for days before this
        self.sms_until = np.zeros(zones, dtype=int)  # the office has SMS estimates for days before this
        self.covered = np.zeros((days + 1, zones), dtype=bool)  # days the office holds in full or by SMS
        self.known = np.zeros((days, zones))  # the office's daily counts: full records + SMS estimates
        self.full = np.zeros((days, zones))  # full records only
        self.as_of = np.zeros(zones, dtype=int)  # day the newest data of any kind was current
        self.as_of_full = np.zeros(zones, dtype=int)  # day the newest full records were current
        self.ever = np.zeros(zones, dtype=bool)  # has the office ever heard from the zone?
        self.updated = np.zeros(zones, dtype=bool)  # zones whose data reached the office today
        self.syncs = 0  # sync actions that moved data, over the whole run
        self._hub: list[tuple[int, int, int, int, int]] = []  # (zone, start, stop, as_of, handed_over_on)

    @property
    def done(self) -> bool:
        return self.day >= self.days - 1

    # The office's view at the start of the next day, before anyone acts.
    def observe(self) -> Observation:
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
            seen_last7=self.window_sum(self.known, day, 0),
            seen_prev7=self.window_sum(self.known, day, 1),
            seen_total=self.known[: day + 1].sum(axis=0),
            level=level.copy(),
            feasible=feasible,
            server_up=up,
            tree=self.tree,
            has_sms=self.has_sms,
            budget=self.budget,
        )

    # Move one day of data. `actions` gives each zone a channel (SKIP, INTERNET or
    # SMS); None means no budget: every zone uses whatever its connection allows,
    # exactly as the fixed designs in designs.py do.
    def step(self, actions: np.ndarray | None = None) -> None:
        if self.done:
            raise RuntimeError("The outbreak is over; call reset()")
        day = self.day = self.day + 1
        self.updated[:] = False
        level = self.levels[day]
        up = bool(self.server_up[day])
        if actions is None:
            internet = level == Level.INTERNET
            sms = (level == Level.SMS) & self.has_sms
        else:
            actions = np.asarray(actions)
            if actions.shape != (self.n_zones,):
                raise ValueError("actions needs one channel per zone")
            if self.budget is not None and int((actions != SKIP).sum()) > self.budget:
                raise ValueError(f"{int((actions != SKIP).sum())} syncs requested but the budget is {self.budget}")
            # An action the connection cannot carry simply fails (and still used its slot)
            internet = (actions == INTERNET) & (level == Level.INTERNET)
            sms = (actions == SMS) & (level >= Level.SMS) & self.has_sms

        for zone in np.flatnonzero(internet):
            start = self.node_from[zone]
            if start > day or not (self.tree or up):
                continue
            stop = min(start + self.short_days, day + 1) if self.short[day, zone] else day + 1
            self.node_from[zone] = stop
            if self.tree:
                self._hub.append((zone, start, stop, stop - 1, day))
            else:
                self._ingest(zone, start, stop, stop - 1)
            self.syncs += 1

        if self.tree and up:
            self._forward(day)

        if up:
            for zone in np.flatnonzero(sms):
                self._text(zone, day)

    # Cases the zone has not got to the office in full yet (at the zone or at its hub).
    def held_cases(self) -> np.ndarray:
        day = self.day
        held = np.array([self.reported[self.node_from[zone] : day + 1, zone].sum() for zone in range(self.n_zones)])
        for zone, start, stop, _, _ in self._hub:
            held[zone] += self.reported[start:stop, zone].sum()
        return held

    # Sum of `matrix` over the 7 days ending `weeks_back` weeks before `day`.
    @staticmethod
    def window_sum(matrix: np.ndarray, day: int, weeks_back: int) -> np.ndarray:
        end = day - 7 * weeks_back
        if end < 0:
            return np.zeros(matrix.shape[1])
        return matrix[max(end - 6, 0) : end + 1].sum(axis=0)

    # The first day the office does NOT have data for, per zone, in one view:
    # "full" counts full records only, "all" also counts SMS estimates.
    def complete_until(self, view: str) -> np.ndarray:
        # An SMS can overtake full records still waiting at a hub, so the newest
        # day held does not mean every earlier day is held
        return self.full_until.copy() if view == "full" else np.argmin(self.covered, axis=0)

    def matrix(self, view: str) -> np.ndarray:
        return self.full if view == "full" else self.known

    # Full records for days start..stop-1 reach the office. They arrive in order,
    # so they always continue exactly where the office's full records stop.
    def _ingest(self, zone: int, start: int, stop: int, as_of: int) -> None:
        self.known[start:stop, zone] = self.reported[start:stop, zone]
        self.full[start:stop, zone] = self.reported[start:stop, zone]
        self.covered[start:stop, zone] = True
        self.full_until[zone] = max(self.full_until[zone], stop)
        self.as_of[zone] = max(self.as_of[zone], as_of)
        self.as_of_full[zone] = max(self.as_of_full[zone], as_of)
        self.ever[zone] = True
        self.updated[zone] = True

    # Each hub that can reach the office forwards every batch it has held for at
    # least lag_days.
    def _forward(self, day: int) -> None:
        keep = []
        for batch in self._hub:
            zone, start, stop, as_of, handed_over = batch
            if self.hub_up[day, self.hub_of[zone]] and handed_over <= day - self.lag_days:
                self._ingest(zone, start, stop, as_of)
            else:
                keep.append(batch)
        self._hub = keep

    # An SMS: the number of new cases since the zone's previous report, for the
    # days the zone still holds that the office has no estimate for, spread as
    # evenly as whole counts allow (as in CentralStore.ingest_summary).
    def _text(self, zone: int, day: int) -> None:
        start = max(self.node_from[zone], self.sms_until[zone])
        if start > day:
            return
        days = day + 1 - start
        total = self.reported[start : day + 1, zone].sum()
        cumulative = np.rint(total * np.arange(days + 1) / days)
        self.known[start : day + 1, zone] = np.diff(cumulative)
        self.covered[start : day + 1, zone] = True
        self.sms_until[zone] = day + 1
        self.as_of[zone] = max(self.as_of[zone], day)
        self.ever[zone] = True
        self.updated[zone] = True
        self.syncs += 1

# Daily connection levels and scheduled outages, drawn once per seed and shared by
# every sync design so that all designs face exactly the same connection problems.

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np
import pandas as pd


class Level(IntEnum):
    # A zone's best connection on one day
    NONE = 0
    SMS = 1
    INTERNET = 2


@dataclass(frozen=True)
class Schedule:
    levels: pd.DataFrame  # date x zone, Level values
    short_session: pd.DataFrame  # date x zone, True when an internet session only fits a few days of records
    hub_up: pd.DataFrame  # date x hub, True when the hub's own link to the server is up
    server_up: pd.Series  # by date, False while the central server is down


def draw_schedule(
    dates: pd.DatetimeIndex,
    internet_probs: Mapping[str, float],
    sms_probs: Mapping[str, float],
    hubs: Iterable[str],
    hub_link_prob: float,
    short_session_prob: float,
    seed: int | np.random.SeedSequence,
) -> Schedule:
    # One uniform draw per zone-day picks the level: below the internet probability
    # is internet, the next sms_prob of the range is SMS only, the rest is nothing
    rng = np.random.default_rng(seed)
    zones = sorted(internet_probs)
    internet = np.array([internet_probs[zone] for zone in zones])
    sms = np.array([sms_probs[zone] for zone in zones])
    if np.any(internet + sms > 1.0 + 1e-9):
        raise ValueError("internet and SMS probabilities must add up to at most 1 per zone")
    draws = rng.random((len(dates), len(zones)))
    levels = np.where(draws < internet, Level.INTERNET, np.where(draws < internet + sms, Level.SMS, Level.NONE))
    short = rng.random((len(dates), len(zones))) < short_session_prob
    hub_names = sorted(set(hubs))
    hub_up = rng.random((len(dates), len(hub_names))) < hub_link_prob
    return Schedule(
        levels=pd.DataFrame(levels.astype(int), index=dates, columns=zones),
        short_session=pd.DataFrame(short, index=dates, columns=zones),
        hub_up=pd.DataFrame(hub_up, index=dates, columns=hub_names),
        server_up=pd.Series(True, index=dates),
    )


def with_blackout(schedule: Schedule, zones: Iterable[str], start: pd.Timestamp, days: int) -> Schedule:
    # No connection at all in the given zones for `days` days from `start`, as in
    # the armed conflict that stopped the response in the Beni region
    levels = schedule.levels.copy()
    affected = [zone for zone in zones if zone in levels.columns]
    levels.loc[_window(levels.index, start, days), affected] = int(Level.NONE)
    return replace(schedule, levels=levels)


def with_server_failure(schedule: Schedule, start: pd.Timestamp, days: int) -> Schedule:
    # The central server accepts nothing for `days` days from `start`, as in the
    # data centre fire that shut down national reporting
    server_up = schedule.server_up.copy()
    server_up[_window(server_up.index, start, days)] = False
    return replace(schedule, server_up=server_up)


@dataclass(frozen=True)
class Spell:
    # One kind of random outage: on average `per_year` cuts start in each zone
    # per year, each lasting between min_days and max_days (inclusive)
    label: str
    per_year: float
    min_days: int
    max_days: int


def with_spells(schedule: Schedule, spells: Iterable[Spell], seed: int | np.random.SeedSequence) -> Schedule:
    # Cut random outage spells into each zone's schedule: during a spell the zone
    # has no connection at all. Spells of each kind start independently per zone
    # and day, so short, medium and long cuts can overlap.
    rng = np.random.default_rng(seed)
    levels = schedule.levels.to_numpy().copy()
    days, zones = levels.shape
    for spell in spells:
        starts = rng.random((days, zones)) < spell.per_year / 365.0
        lengths = rng.integers(spell.min_days, spell.max_days + 1, size=(days, zones))
        for day, zone in zip(*np.nonzero(starts)):
            levels[day : day + lengths[day, zone], zone] = int(Level.NONE)
    frame = pd.DataFrame(levels, index=schedule.levels.index, columns=schedule.levels.columns)
    return replace(schedule, levels=frame)


# The words a connectivity file may use for each level
LEVEL_WORDS = {
    "none": Level.NONE,
    "cut": Level.NONE,
    "0": Level.NONE,
    "phone": Level.SMS,
    "phone only": Level.SMS,
    "sms": Level.SMS,
    "1": Level.SMS,
    "internet": Level.INTERNET,
    "2": Level.INTERNET,
}


def parse_levels(table: pd.DataFrame) -> pd.DataFrame:
    # Read a connectivity table with columns date, zone, level (one row per zone
    # per day you want to set; level is none / phone / internet, or 0 / 1 / 2).
    # Returns the same rows with a proper date and an integer Level.
    missing = {"date", "zone", "level"} - set(table.columns)
    if missing:
        raise ValueError(f"The connectivity file needs the columns date, zone and level; missing: {sorted(missing)}")
    words = table["level"].astype(str).str.strip().str.lower()
    unknown = sorted(set(words) - set(LEVEL_WORDS))
    if unknown:
        raise ValueError(f"Unknown connection level(s) {unknown}; use none, phone or internet (or 0, 1, 2)")
    return pd.DataFrame(
        {
            "date": pd.to_datetime(table["date"]),
            "zone": table["zone"].astype(str).str.strip(),
            "level": words.map(LEVEL_WORDS).astype(int),
        }
    )


def with_levels(schedule: Schedule, table: pd.DataFrame) -> Schedule:
    # Set the given zones' connection on the given days, overriding whatever was
    # drawn. Days outside the outbreak are ignored; an unknown zone is an error,
    # so a typo cannot silently do nothing.
    table = parse_levels(table)
    unknown = sorted(set(table["zone"]) - set(schedule.levels.columns))
    if unknown:
        raise ValueError(f"The connectivity file names zones that are not in the data: {unknown}")
    table = table[table["date"].isin(schedule.levels.index)]
    levels = schedule.levels.copy()
    for zone, rows in table.groupby("zone"):
        levels.loc[rows["date"].to_numpy(), zone] = rows["level"].to_numpy()
    return replace(schedule, levels=levels)


def always_connected(schedule: Schedule) -> Schedule:
    # The no-outage reference: internet every day with full sessions, hubs and server always up
    return Schedule(
        levels=pd.DataFrame(int(Level.INTERNET), index=schedule.levels.index, columns=schedule.levels.columns),
        short_session=pd.DataFrame(False, index=schedule.levels.index, columns=schedule.levels.columns),
        hub_up=pd.DataFrame(True, index=schedule.hub_up.index, columns=schedule.hub_up.columns),
        server_up=pd.Series(True, index=schedule.server_up.index),
    )


def _window(dates: pd.DatetimeIndex, start: pd.Timestamp, days: int) -> np.ndarray:
    # Mask of the dates from start (inclusive) for `days` days; empty if outside the calendar
    return (dates >= start) & (dates < start + pd.Timedelta(days=days))

"""Each zone's connection on every day, with outages, shared by all sync setups."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np
import pandas as pd

from outbreak.data import inject_delays, load_cases, load_zone_provinces
from outbreak.scenarios import Scenario, Spell


class Level(IntEnum):
    """A zone's best connection on one day."""

    NONE = 0
    SMS = 1
    INTERNET = 2


@dataclass(frozen=True)
class Schedule:
    levels: pd.DataFrame  # date x zone, Level values
    short_session: pd.DataFrame  # date x zone, True when only a few days of records fit
    hub_up: pd.DataFrame  # date x hub, True when the hub can reach the server
    server_up: pd.Series  # by date, False while the central server is down
    sms_lost: pd.DataFrame  # date x zone, True when a text sent that day never arrives


@dataclass(frozen=True)
class ResolvedEvent:
    label: str
    start: pd.Timestamp
    days: int
    zones: list[str] | None  # None when it hits every zone (server failure)


@dataclass(frozen=True)
class World:
    """Everything one simulated run needs, fixed by its scenario and seed."""

    scenario: Scenario
    truth: pd.DataFrame  # date x zone, true new cases; only for scoring and rewards
    reported: pd.DataFrame  # date x zone, cases after the clinic reporting delay
    zones: list[str]
    zone_hubs: dict[str, str]  # zone -> the province hub it relays through
    schedule: Schedule
    events: list[ResolvedEvent]


def prepare_world(scenario: Scenario, setup: str, seed: int) -> World:
    """Build one run; every setup with the same scenario and seed gets the same network."""
    final = load_cases(scenario.data_path, scenario.provinces)
    zones = sorted(final["zone"].unique())
    provinces = load_zone_provinces(scenario.data_path, scenario.provinces)
    zone_hubs = {zone: provinces[zone] for zone in zones}
    truth = final.pivot(index="date", columns="zone", values="cases")

    # Separate streams, in a fixed order, so changing one part of the simulation
    # never shifts the random draws of another
    link_seed, schedule_seed, delay_seed, spell_seed, sms_seed = np.random.SeedSequence(
        seed
    ).spawn(5)
    internet, phone_only = scenario.link_probs(zone_hubs, link_seed)
    events = resolve_events(scenario, zone_hubs)
    schedule = draw_schedule(
        truth.index,
        internet,
        phone_only,
        zone_hubs.values(),
        scenario.hub_link_prob,
        scenario.short_session_prob,
        schedule_seed,
    )
    lost = np.random.default_rng(sms_seed).random(truth.shape) < scenario.sms_loss_prob
    lost = pd.DataFrame(lost, index=truth.index, columns=truth.columns)
    schedule = replace(schedule, sms_lost=lost)
    if setup == "ideal":
        schedule = always_connected(schedule)
    else:
        schedule = with_spells(schedule, scenario.outage_spells, spell_seed)
        schedule = with_events(schedule, events)

    delayed = inject_delays(
        final, scenario.delay_mean, scenario.delay_dispersion, delay_seed
    )
    reported = delayed.pivot(index="date", columns="zone", values="reported_cases")
    return World(scenario, truth, reported, zones, zone_hubs, schedule, events)


def resolve_events(
    scenario: Scenario, zone_provinces: Mapping[str, str]
) -> list[ResolvedEvent]:
    """Turn each scenario event into the zones it hits."""
    resolved = []
    for event in scenario.events:
        zones = None
        if event.kind == "blackout":
            hit = {
                zone
                for target in event.targets
                for zone in scenario.zones_in(target, zone_provinces)
            }
            zones = sorted(hit)
        label = event.label or event.kind
        resolved.append(
            ResolvedEvent(label, pd.Timestamp(event.start), event.days, zones)
        )
    return resolved


def draw_schedule(
    dates: pd.DatetimeIndex,
    internet_probs: Mapping[str, float],
    sms_probs: Mapping[str, float],
    hubs: Iterable[str],
    hub_link_prob: float,
    short_session_prob: float,
    seed: int | np.random.SeedSequence,
) -> Schedule:
    """Draw every zone's level, session length and hub link for every day."""
    rng = np.random.default_rng(seed)
    zones = sorted(internet_probs)
    internet = np.array([internet_probs[zone] for zone in zones])
    sms = np.array([sms_probs[zone] for zone in zones])
    if np.any(internet + sms > 1.0 + 1e-9):
        raise ValueError(
            "internet and SMS probabilities must add up to at most 1 per zone"
        )
    draws = rng.random((len(dates), len(zones)))
    no_internet = np.where(draws < internet + sms, Level.SMS, Level.NONE)
    levels = np.where(draws < internet, Level.INTERNET, no_internet)
    short = rng.random((len(dates), len(zones))) < short_session_prob
    hub_names = sorted(set(hubs))
    hub_up = rng.random((len(dates), len(hub_names))) < hub_link_prob
    return Schedule(
        levels=pd.DataFrame(levels.astype(int), index=dates, columns=zones),
        short_session=pd.DataFrame(short, index=dates, columns=zones),
        hub_up=pd.DataFrame(hub_up, index=dates, columns=hub_names),
        server_up=pd.Series(True, index=dates),
        sms_lost=pd.DataFrame(False, index=dates, columns=zones),
    )


def with_spells(
    schedule: Schedule, spells: Iterable[Spell], seed: int | np.random.SeedSequence
) -> Schedule:
    """Cut random outage spells into the schedule; spells of different kinds can overlap."""
    rng = np.random.default_rng(seed)
    levels = schedule.levels.to_numpy().copy()
    for spell in spells:
        starts = rng.random(levels.shape) < spell.per_year / 365.0
        lengths = rng.integers(spell.min_days, spell.max_days + 1, size=levels.shape)
        for day, zone in zip(*np.nonzero(starts)):
            levels[day : day + lengths[day, zone], zone] = int(Level.NONE)
    cut = pd.DataFrame(
        levels, index=schedule.levels.index, columns=schedule.levels.columns
    )
    return replace(schedule, levels=cut)


def with_events(schedule: Schedule, events: Iterable[ResolvedEvent]) -> Schedule:
    """Apply scheduled blackouts and server failures."""
    levels, server_up = schedule.levels.copy(), schedule.server_up.copy()
    for event in events:
        end = event.start + pd.Timedelta(days=event.days)
        window = (levels.index >= event.start) & (levels.index < end)
        if event.zones is None:
            server_up[window] = False
        else:
            levels.loc[window, event.zones] = int(Level.NONE)
    return replace(schedule, levels=levels, server_up=server_up)


def always_connected(schedule: Schedule) -> Schedule:
    """The no-outage reference: full internet sessions every day, hubs and server up."""
    return Schedule(
        levels=schedule.levels.assign(
            **dict.fromkeys(schedule.levels.columns, int(Level.INTERNET))
        ),
        short_session=schedule.short_session & False,
        hub_up=schedule.hub_up | True,
        server_up=schedule.server_up | True,
        sms_lost=schedule.sms_lost & False,
    )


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


def with_levels(schedule: Schedule, table: pd.DataFrame) -> Schedule:
    """Override connections from a table with columns date, zone and level.

    Days outside the outbreak are ignored. Unknown zones and levels raise, so a
    typo cannot silently do nothing.
    """
    missing = {"date", "zone", "level"} - set(table.columns)
    if missing:
        raise ValueError(
            f"The connectivity file needs the columns date, zone and level; missing: {sorted(missing)}"
        )
    words = table["level"].astype(str).str.strip().str.lower()
    unknown_words = sorted(set(words) - set(LEVEL_WORDS))
    if unknown_words:
        raise ValueError(
            f"Unknown connection level(s) {unknown_words}; use none, phone or internet (or 0, 1, 2)"
        )
    zones = table["zone"].astype(str).str.strip()
    unknown_zones = sorted(set(zones) - set(schedule.levels.columns))
    if unknown_zones:
        raise ValueError(
            f"The connectivity file names zones that are not in the data: {unknown_zones}"
        )

    changes = pd.DataFrame(
        {
            "date": pd.to_datetime(table["date"]),
            "zone": zones,
            "level": words.map(LEVEL_WORDS).astype(int),
        }
    )
    changes = changes[changes["date"].isin(schedule.levels.index)]
    levels = schedule.levels.copy()
    for zone, rows in changes.groupby("zone"):
        levels.loc[rows["date"].to_numpy(), zone] = rows["level"].to_numpy()
    return replace(schedule, levels=levels)

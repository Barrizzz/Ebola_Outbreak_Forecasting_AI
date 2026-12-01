# What this file is for -------------------------------------------------------
# Build everything one simulated run needs, in one place: the true case counts,
# the late clinic reports, each zone's chance of a connection, the day-by-day
# connection schedule, the scheduled outages, and the topology object that
# actually moves the data.
#
# Pipeline steps 1-3 (real data -> outages -> sync).
#
# Both experiments call prepare_run, so a run is always built the same way.
# That is what makes the comparison fair: with the same scenario and the same
# seed, every topology faces exactly the same network.
#
# Jargon, once:
#   topology = who sends to whom.
#       star = each zone sends straight to the central office.
#       tree = each zone sends to its province hub, and the hub forwards.
#   seed = the number that fixes every random draw, so a run can be repeated.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from outbreak.data.loader import load_cases, load_zone_provinces
from outbreak.scenario import Scenario
from outbreak.sim.delay import inject_delays
from outbreak.sim.designs import DirectSync, IdealSync, RelayHub, RelaySms, SmsFallback, SyncDesign
from outbreak.sim.network import Node
from outbreak.sim.outages import (
    Schedule,
    always_connected,
    draw_schedule,
    with_blackout,
    with_server_failure,
    with_spells,
)

# The four topologies, and what each one means in plain words.
TOPOLOGIES = {
    "ideal": "reference only: internet every day, no outages at all",
    "direct": "star, internet only: each zone sends straight to the office",
    "relay": "tree, internet only: each zone sends to its province hub, the hub forwards to the office",
    "sms": "star, internet + SMS: full records on internet days, a short text otherwise",
    "relay_sms": "tree, internet + SMS: full records through the hub, a short text straight to the office otherwise",
}


# One scheduled outage, already turned into the zones it actually hits.
# zones is None for a server failure, which stops everything everywhere.
@dataclass(frozen=True)
class ResolvedEvent:
    label: str
    start: pd.Timestamp
    days: int
    zones: list[str] | None


# Everything one run needs. Build it with prepare_run below.
@dataclass
class World:
    truth: pd.DataFrame  # date x zone, the true new cases (used ONLY for scoring)
    reported: pd.DataFrame  # date x zone, cases after the clinic reporting delay
    zones: list[str]
    zone_hubs: dict[str, str]  # zone -> its province hub
    nodes: list[Node]
    design: SyncDesign  # the topology object that moves data each day
    schedule: Schedule  # each zone's connection on each day
    events: list[ResolvedEvent]
    internet: dict[str, float]  # per zone, chance of internet on a given day
    phone_only: dict[str, float]  # per zone, chance of phone signal but no internet
    scenario: Scenario | None = None  # the scenario the run was built from

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.truth.index


# Build one run from a scenario, a topology name and a seed.
# The seed is split into independent streams, in this fixed order, so that
# changing the topology cannot change a single random draw. (Spawning a fourth
# stream leaves the first three exactly as they were.)
def prepare_run(scenario: Scenario, topology: str, seed: int) -> World:
    if topology not in TOPOLOGIES:
        raise ValueError(f"Unknown topology {topology!r}; expected one of {sorted(TOPOLOGIES)}")

    final = load_cases(scenario.data_path, scenario.provinces)
    zones = sorted(final["zone"].unique())
    # A zone's relay hub is its province office.
    provinces = load_zone_provinces(scenario.data_path, scenario.provinces)
    zone_hubs = {zone: provinces[zone] for zone in zones}

    truth = final.pivot(index="date", columns="zone", values="cases")
    dates = truth.index

    link_seed, schedule_seed, delay_seed, spell_seed = np.random.SeedSequence(seed).spawn(4)
    internet, phone_only = scenario.link_probs(zone_hubs, link_seed)
    events = resolve_events(scenario, zone_hubs)
    schedule = build_schedule(scenario, topology, dates, internet, phone_only, zone_hubs, events, schedule_seed, spell_seed)

    # Clinics report a few days late, so the zone itself does not have today's
    # cases today. This happens before any network problem.
    reported = inject_delays(final, scenario.delay_mean, scenario.delay_dispersion, delay_seed)
    reported = reported.pivot(index="date", columns="zone", values="reported_cases")

    return World(
        truth=truth,
        reported=reported,
        zones=zones,
        zone_hubs=zone_hubs,
        nodes=[Node(zone) for zone in zones],
        design=make_topology(scenario, topology, zone_hubs),
        schedule=schedule,
        events=events,
        internet=internet,
        phone_only=phone_only,
        scenario=scenario,
    )


# Turn each scenario event into the list of zones it hits.
# A blackout names zones, provinces or areas. A server failure hits everything,
# which we write as None.
def resolve_events(scenario: Scenario, zone_provinces: dict[str, str]) -> list[ResolvedEvent]:
    resolved = []
    for event in scenario.events:
        zones = None
        if event.kind == "blackout":
            zones = sorted({zone for target in event.targets for zone in scenario.zones_in(target, zone_provinces)})
        resolved.append(ResolvedEvent(event.label or event.kind, pd.Timestamp(event.start), event.days, zones))
    return resolved


# Draw the day-by-day connection schedule, then cut the scheduled outages into it.
# The "ideal" topology is the no-outage reference, so it ignores the events.
def build_schedule(
    scenario: Scenario,
    topology: str,
    dates: pd.DatetimeIndex,
    internet: dict[str, float],
    phone_only: dict[str, float],
    zone_hubs: dict[str, str],
    events: list[ResolvedEvent],
    seed: np.random.SeedSequence,
    spell_seed: np.random.SeedSequence | None = None,
) -> Schedule:
    schedule = draw_schedule(
        dates,
        internet,
        phone_only,
        zone_hubs.values(),
        scenario.hub_link_prob,
        scenario.short_session_prob,
        seed,
    )
    if topology == "ideal":
        return always_connected(schedule)
    if scenario.outage_spells:
        # Random outage spells of different lengths (short, medium, long cuts)
        schedule = with_spells(schedule, scenario.outage_spells, spell_seed if spell_seed is not None else seed)
    for event in events:
        if event.zones is None:
            schedule = with_server_failure(schedule, event.start, event.days)
        else:
            schedule = with_blackout(schedule, event.zones, event.start, event.days)
    return schedule


# Build the object that moves data each day. A fresh one every run, because the
# relay hub remembers the batches it is still holding.
def make_topology(scenario: Scenario, topology: str, zone_hubs: dict[str, str]) -> SyncDesign:
    if topology == "ideal":
        return IdealSync(scenario.short_session_days)
    if topology == "direct":
        return DirectSync(scenario.short_session_days)
    if topology == "sms":
        return SmsFallback(scenario.short_session_days)
    if topology == "relay_sms":
        return RelaySms(zone_hubs, scenario.hub_lag_days, scenario.short_session_days)
    return RelayHub(zone_hubs, scenario.hub_lag_days, scenario.short_session_days)

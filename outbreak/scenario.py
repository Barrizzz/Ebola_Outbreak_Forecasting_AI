# Scenarios: the network situation a simulated outbreak runs under. A scenario sets
# how connected zones are (random ranges drawn per seed, or fixed values), which
# zones, provinces or areas are cut off or reduced to phone signal, and which events
# happen when. Any outbreak dataset in the HDX health-zone layout can be replayed
# under any scenario.

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from outbreak.config import default_data_path
from outbreak.sim.outages import Spell

# Named connection states a zone or area can be set to
PRESETS = {
    "dead": {"internet": 0.0, "phone_signal": 0.0},
    "phone_only": {"internet": 0.0, "phone_signal": 1.0},
    "full": {"internet": 1.0, "phone_signal": 0.0},
}
EVENT_TYPES = ("blackout", "server_down")


@dataclass(frozen=True)
class LinkSpec:
    # How connected a zone is. Each value is a (low, high) range; a zone draws a
    # value uniformly from it for every seed. A fixed value has low == high.
    internet: tuple[float, float]  # probability of internet on a given day
    phone_signal: tuple[float, float]  # probability of phone signal on a day without internet


@dataclass(frozen=True)
class Event:
    kind: str  # "blackout": the targets have no connection at all; "server_down": the server accepts nothing
    start: str
    days: int
    targets: tuple[str, ...] = ()  # zones, provinces or areas (blackout only)
    label: str = ""


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str = ""
    default_link: LinkSpec = LinkSpec((0.3, 0.9), (0.4, 0.8))
    areas: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # named groups of zones
    overrides: tuple[tuple[str, LinkSpec], ...] = ()  # (zone, province or area, link), applied in order
    events: tuple[Event, ...] = ()
    outage_spells: tuple[Spell, ...] = ()  # random short / medium / long cuts per zone
    delay_mean: float = 3.0  # mean clinic-to-zone reporting delay in days
    delay_dispersion: float = 2.0  # negative binomial size; variance = m + m^2 / size
    short_session_prob: float = 0.3  # chance an internet day is only a short session
    short_session_days: int = 3  # days of records a short session can push
    hub_link_prob: float = 0.9  # daily probability a relay hub can reach the server
    hub_lag_days: int = 1  # days a hub holds a batch before forwarding it
    data_path: Path = field(default_factory=default_data_path)
    provinces: tuple[str, ...] = ("North Kivu", "Ituri", "South Kivu")

    def __post_init__(self) -> None:
        for link in [self.default_link, *(link for _, link in self.overrides)]:
            for low, high in (link.internet, link.phone_signal):
                if not 0.0 <= low <= high <= 1.0:
                    raise ValueError(f"Scenario {self.name!r}: ranges must satisfy 0 <= low <= high <= 1")
        for event in self.events:
            if event.kind not in EVENT_TYPES:
                raise ValueError(f"Scenario {self.name!r}: unknown event type {event.kind!r}; expected one of {EVENT_TYPES}")
            if event.days < 0:
                raise ValueError(f"Scenario {self.name!r}: event days must be >= 0")
            if event.kind == "blackout" and not event.targets:
                raise ValueError(f"Scenario {self.name!r}: a blackout needs targets")
            pd.Timestamp(event.start)  # raises on a bad date
        for spell in self.outage_spells:
            if spell.per_year < 0 or not 1 <= spell.min_days <= spell.max_days:
                raise ValueError(f"Scenario {self.name!r}: outage spell {spell.label!r} needs per_year >= 0 and 1 <= min <= max days")
        if not (0.0 <= self.short_session_prob <= 1.0 and 0.0 <= self.hub_link_prob <= 1.0):
            raise ValueError("short_session_prob and hub_link_prob must be between 0 and 1")
        if self.short_session_days < 1 or self.hub_lag_days < 0:
            raise ValueError("short_session_days must be >= 1 and hub_lag_days >= 0")
        if self.delay_mean < 0 or self.delay_dispersion <= 0:
            raise ValueError("delay mean must be >= 0 and dispersion > 0")

    def zones_in(self, target: str, zone_provinces: Mapping[str, str]) -> list[str]:
        # A target is an area defined in the scenario, a province, or a single zone
        if target in self.areas:
            unknown = sorted(set(self.areas[target]) - set(zone_provinces))
            if unknown:
                raise ValueError(f"Scenario {self.name!r}: area {target!r} names zones not in the data: {unknown}")
            return sorted(self.areas[target])
        in_province = sorted(zone for zone, province in zone_provinces.items() if province == target)
        if in_province:
            return in_province
        if target in zone_provinces:
            return [target]
        raise ValueError(f"Scenario {self.name!r}: {target!r} is not a zone, province or area")

    def link_probs(self, zone_provinces: Mapping[str, str], seed: int | np.random.SeedSequence) -> tuple[dict[str, float], dict[str, float]]:
        # Each zone's daily probability of internet and of phone signal only.
        # Every zone draws from the default ranges first, in name order, so an
        # override on one zone never changes the values drawn for the others.
        rng = np.random.default_rng(seed)
        links = {zone: _draw(self.default_link, rng) for zone in sorted(zone_provinces)}
        for target, link in self.overrides:
            for zone in self.zones_in(target, zone_provinces):
                links[zone] = _draw(link, rng)
        internet = {zone: values[0] for zone, values in links.items()}
        phone_only = {zone: (1.0 - values[0]) * values[1] for zone, values in links.items()}
        return internet, phone_only

    def with_overrides(self, targets: list[str], preset: str) -> Scenario:
        # A copy with extra targets set to a preset, named after the change
        if not targets:
            return self
        extra = tuple((target, _link(preset, self.default_link)) for target in targets)
        return replace(self, name=f"{self.name}+{preset}:{','.join(targets)}", overrides=self.overrides + extra)


def load_scenario(path: Path) -> Scenario:
    # Read a scenario JSON file; see scenarios/baseline.json for every field
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    connectivity = raw.get("connectivity", {})
    default = _link(connectivity.get("default", {}), LinkSpec((0.3, 0.9), (0.4, 0.8)))
    network = raw.get("network", {})
    delay = raw.get("reporting_delay", {})
    data = raw.get("data", {})
    return Scenario(
        name=raw.get("name", Path(path).stem),
        description=raw.get("description", ""),
        default_link=default,
        areas={name: tuple(zones) for name, zones in connectivity.get("areas", {}).items()},
        overrides=tuple((target, _link(value, default)) for target, value in connectivity.get("overrides", {}).items()),
        events=tuple(
            Event(
                kind=event["type"],
                start=event["start"],
                days=int(event["days"]),
                targets=tuple(event.get("targets", ())),
                label=event.get("label", event["type"]),
            )
            for event in raw.get("events", [])
        ),
        outage_spells=tuple(
            Spell(label, float(spec["per_year"]), *(int(day) for day in _range(spec["days"])))
            for label, spec in raw.get("outage_spells", {}).items()
        ),
        delay_mean=float(delay.get("mean", 3.0)),
        delay_dispersion=float(delay.get("dispersion", 2.0)),
        short_session_prob=float(network.get("short_session_prob", 0.3)),
        short_session_days=int(network.get("short_session_days", 3)),
        hub_link_prob=float(network.get("hub_link_prob", 0.9)),
        hub_lag_days=int(network.get("hub_lag_days", 1)),
        data_path=Path(data["path"]) if "path" in data else default_data_path(),
        provinces=tuple(data.get("provinces", ("North Kivu", "Ituri", "South Kivu"))),
    )


def _link(value: str | Mapping[str, Any], default: LinkSpec) -> LinkSpec:
    # A preset name, or {"internet": x or [low, high], "phone_signal": ...}; a missing key keeps the default range
    if isinstance(value, str):
        if value not in PRESETS:
            raise ValueError(f"Unknown connection preset {value!r}; expected one of {sorted(PRESETS)}")
        value = PRESETS[value]
    return LinkSpec(
        internet=_range(value.get("internet", default.internet)),
        phone_signal=_range(value.get("phone_signal", default.phone_signal)),
    )


def _range(value: float | list[float] | tuple[float, float]) -> tuple[float, float]:
    if isinstance(value, (int, float)):
        return float(value), float(value)
    low, high = value
    return float(low), float(high)


def _draw(link: LinkSpec, rng: np.random.Generator) -> tuple[float, float]:
    return float(rng.uniform(*link.internet)), float(rng.uniform(*link.phone_signal))

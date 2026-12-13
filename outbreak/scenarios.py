"""Network scenarios: how connected zones are, and which outages happen when."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from outbreak.config import DEFAULT_DATA

PRESETS = {
    "dead": {"internet": 0.0, "phone_signal": 0.0},
    "phone_only": {"internet": 0.0, "phone_signal": 1.0},
    "full": {"internet": 1.0, "phone_signal": 0.0},
}
EVENT_TYPES = ("blackout", "server_down")


@dataclass(frozen=True)
class LinkSpec:
    """Ranges a zone's daily connection probabilities are drawn from, once per seed."""

    internet: tuple[float, float]  # probability of internet on a given day
    phone_signal: tuple[
        float, float
    ]  # probability of phone signal on a day without internet


@dataclass(frozen=True)
class Spell:
    """A kind of random outage that starts `per_year` times a year in each zone."""

    label: str
    per_year: float
    min_days: int
    max_days: int


@dataclass(frozen=True)
class Event:
    kind: str  # one of EVENT_TYPES
    start: str
    days: int
    targets: tuple[str, ...] = ()  # zones, provinces or areas (blackout only)
    label: str = ""


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str = ""
    default_link: LinkSpec = LinkSpec((0.3, 0.9), (0.4, 0.8))
    areas: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict
    )  # named groups of zones
    overrides: tuple[
        tuple[str, LinkSpec], ...
    ] = ()  # (zone, province or area, link), applied in order
    events: tuple[Event, ...] = ()
    outage_spells: tuple[Spell, ...] = ()  # random short / medium / long cuts per zone
    delay_mean: float = 3.0  # mean clinic-to-zone reporting delay in days
    delay_dispersion: float = 2.0  # negative binomial size; variance = m + m^2 / size
    short_session_prob: float = 0.3  # chance an internet day is only a short session
    short_session_days: int = 3  # days of records a short session can push
    hub_link_prob: float = 0.9  # daily probability a relay hub can reach the server
    hub_lag_days: int = 1  # days a hub holds a batch before forwarding it
    sms_loss_prob: float = 0.0  # chance a text never reaches the office
    sms_daily_counts: bool = False  # a text lists every day, not just one total
    data_path: Path = DEFAULT_DATA
    provinces: tuple[str, ...] = ("North Kivu", "Ituri", "South Kivu")

    def __post_init__(self) -> None:
        for link in [self.default_link, *(link for _, link in self.overrides)]:
            for low, high in (link.internet, link.phone_signal):
                if not 0.0 <= low <= high <= 1.0:
                    raise ValueError(
                        f"Scenario {self.name!r}: ranges must satisfy 0 <= low <= high <= 1"
                    )
        for event in self.events:
            if event.kind not in EVENT_TYPES:
                raise ValueError(
                    f"Scenario {self.name!r}: unknown event type {event.kind!r}; expected one of {EVENT_TYPES}"
                )
            if event.days < 0:
                raise ValueError(f"Scenario {self.name!r}: event days must be >= 0")
            if event.kind == "blackout" and not event.targets:
                raise ValueError(f"Scenario {self.name!r}: a blackout needs targets")
            pd.Timestamp(event.start)  # raises on a bad date
        for spell in self.outage_spells:
            if spell.per_year < 0 or not 1 <= spell.min_days <= spell.max_days:
                raise ValueError(
                    f"Scenario {self.name!r}: outage spell {spell.label!r} needs per_year >= 0 and 1 <= min <= max days"
                )
        if not (
            0.0 <= self.short_session_prob <= 1.0 and 0.0 <= self.hub_link_prob <= 1.0
        ):
            raise ValueError(
                "short_session_prob and hub_link_prob must be between 0 and 1"
            )
        if not 0.0 <= self.sms_loss_prob <= 1.0:
            raise ValueError("sms_loss_prob must be between 0 and 1")
        if self.short_session_days < 1 or self.hub_lag_days < 0:
            raise ValueError("short_session_days must be >= 1 and hub_lag_days >= 0")
        if self.delay_mean < 0 or self.delay_dispersion <= 0:
            raise ValueError("delay mean must be >= 0 and dispersion > 0")

    def zones_in(self, target: str, zone_provinces: Mapping[str, str]) -> list[str]:
        """Resolve an area name, a province or a single zone to a list of zones."""
        if target in self.areas:
            unknown = sorted(set(self.areas[target]) - set(zone_provinces))
            if unknown:
                raise ValueError(
                    f"Scenario {self.name!r}: area {target!r} names zones not in the data: {unknown}"
                )
            return sorted(self.areas[target])
        in_province = sorted(
            zone for zone, province in zone_provinces.items() if province == target
        )
        if in_province:
            return in_province
        if target in zone_provinces:
            return [target]
        raise ValueError(
            f"Scenario {self.name!r}: {target!r} is not a zone, province or area"
        )

    def link_probs(
        self, zone_provinces: Mapping[str, str], seed: int | np.random.SeedSequence
    ) -> tuple[dict[str, float], dict[str, float]]:
        """Each zone's daily probability of internet and of phone signal only."""
        # Every zone draws from the default first, so an override on one zone
        # never changes the values drawn for the others
        rng = np.random.default_rng(seed)
        links = {zone: _draw(self.default_link, rng) for zone in sorted(zone_provinces)}
        for target, link in self.overrides:
            for zone in self.zones_in(target, zone_provinces):
                links[zone] = _draw(link, rng)
        internet = {zone: values[0] for zone, values in links.items()}
        phone_only = {
            zone: (1.0 - values[0]) * values[1] for zone, values in links.items()
        }
        return internet, phone_only


def load_scenario(path: Path) -> Scenario:
    """Read a scenario file; config/scenarios/baseline.json shows every field.

    A file with "extends": "other.json" starts from that file (relative to its own
    folder) and changes only what it lists; nested sections merge, lists replace.
    """
    path = Path(path)
    raw = _read_scenario(path)
    connectivity = raw.get("connectivity", {})
    default = _link(connectivity.get("default", {}), Scenario.default_link)
    network = raw.get("network", {})
    delay = raw.get("reporting_delay", {})
    data = raw.get("data", {})
    return Scenario(
        name=raw.get("name", path.stem),
        description=raw.get("description", ""),
        default_link=default,
        areas={
            name: tuple(zones) for name, zones in connectivity.get("areas", {}).items()
        },
        overrides=tuple(
            (target, _link(value, default))
            for target, value in connectivity.get("overrides", {}).items()
        ),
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
            Spell(
                label,
                float(spec["per_year"]),
                *(int(day) for day in _range(spec["days"])),
            )
            for label, spec in raw.get("outage_spells", {}).items()
        ),
        delay_mean=float(delay.get("mean", Scenario.delay_mean)),
        delay_dispersion=float(delay.get("dispersion", Scenario.delay_dispersion)),
        short_session_prob=float(
            network.get("short_session_prob", Scenario.short_session_prob)
        ),
        short_session_days=int(
            network.get("short_session_days", Scenario.short_session_days)
        ),
        hub_link_prob=float(network.get("hub_link_prob", Scenario.hub_link_prob)),
        hub_lag_days=int(network.get("hub_lag_days", Scenario.hub_lag_days)),
        sms_loss_prob=float(network.get("sms_loss_prob", Scenario.sms_loss_prob)),
        sms_daily_counts=bool(
            network.get("sms_daily_counts", Scenario.sms_daily_counts)
        ),
        data_path=Path(data["path"]) if "path" in data else DEFAULT_DATA,
        provinces=tuple(data.get("provinces", Scenario.provinces)),
    )


def _read_scenario(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = raw.pop("extends", None)
    if base is None:
        return raw
    parent = _read_scenario(path.parent / base)
    parent.pop("name", None)  # a variant is named by its own file, never its parent's
    return _merge(parent, raw)


def _merge(base: dict[str, Any], changes: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in changes.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _link(value: str | Mapping[str, Any], default: LinkSpec) -> LinkSpec:
    if isinstance(value, str):
        if value not in PRESETS:
            raise ValueError(
                f"Unknown connection preset {value!r}; expected one of {sorted(PRESETS)}"
            )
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

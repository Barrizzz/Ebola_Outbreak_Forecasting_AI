"""Run the simulation from the sidebar's choices and shape the results into tables.

Nothing here draws anything, so it can be tested without a browser.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

# Let `import outbreak` work when Streamlit runs this from the app/ folder
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from outbreak.config import DEFAULT_DATA, load_config
from outbreak.data import load_cases, load_zone_provinces, rolling7
from outbreak.agent import TrainedAgent
from outbreak.network import ResolvedEvent, prepare_world, with_levels
from outbreak.policies import RULES, Policy, make_rule
from outbreak.scenarios import Event, LinkSpec, Scenario, Spell
from outbreak.simulate import Trace, simulate, trace_scores

DEFAULT_PROVINCES = ["North Kivu", "Ituri", "South Kivu"]
MODELS = ROOT / "models"  # one folder of trained DQNs per daily capacity: capacity_<K>/

# The four sync setups, in the words the sidebar uses
SETUPS = {
    "direct": "Star, internet only",
    "sms": "Star, internet + SMS",
    "relay": "Tree (via province hub), internet only",
    "relay_sms": "Tree (via province hub), internet + SMS",
    "ideal": "Ideal reference (no outages at all)",
}
# The random outage spells used in the research scenarios
SPELLS = (
    Spell("short", 6.0, 1, 2),
    Spell("medium", 3.0, 3, 7),
    Spell("long", 1.0, 14, 30),
)
CONNECTION = {0: "cut", 1: "phone only", 2: "internet"}
NO_LIMIT = "No daily limit: every zone syncs whenever it can"
FORECASTERS = {
    "staleness_sms": "Staleness-aware (knows each zone's data age)",
    "ar": "Plain autoregressive",
}


def outbreak_file(upload: bytes | None) -> Path:
    """The built-in outbreak file, or the upload saved to the temporary folder."""
    if upload is None:
        return DEFAULT_DATA
    name = hashlib.sha1(upload).hexdigest()[:12]
    path = Path(tempfile.gettempdir()) / f"outbreak_upload_{name}.csv"
    path.write_bytes(upload)
    return path


def provinces_in(data_path: Path) -> list[str]:
    """The provinces in an outbreak file."""
    raw = pd.read_csv(
        data_path, skiprows=[1], usecols=["province"], dtype=str, keep_default_na=False
    )
    return sorted(
        province
        for province in raw["province"].unique()
        if province and not province.startswith("#")
    )


def zones_in(data_path: Path, provinces: list[str]) -> dict[str, str]:
    """Every zone with at least one case, and its province."""
    zones = sorted(load_cases(data_path, tuple(provinces))["zone"].unique())
    provinces_of = load_zone_provinces(data_path, tuple(provinces))
    return {zone: provinces_of[zone] for zone in zones}


def build_scenario(settings: dict, data_path: Path) -> Scenario:
    """Turn the sidebar's choices into the Scenario the research code runs."""
    overrides = []
    for preset, internet, phone in (
        ("dead", 0.0, 0.0),
        ("phone_only", 0.0, 1.0),
        ("full", 1.0, 0.0),
    ):
        for target in settings.get(preset, []):
            overrides.append((target, LinkSpec((internet, internet), (phone, phone))))
    events = tuple(
        Event(
            kind="blackout" if event["type"] == "Blackout" else "server_down",
            start=str(pd.Timestamp(event["start"]).date()),
            days=int(event["days"]),
            targets=tuple(
                target.strip()
                for target in str(event.get("targets") or "").split(",")
                if target.strip()
            ),
            label=f"{event['type'].lower()} {pd.Timestamp(event['start']).date()}",
        )
        for event in settings.get("events", [])
    )
    return Scenario(
        name="app",
        default_link=LinkSpec(tuple(settings["internet"]), tuple(settings["phone"])),
        overrides=tuple(overrides),
        events=events,
        outage_spells=SPELLS if settings.get("spells", True) else (),
        delay_mean=float(settings.get("delay_mean", 3.0)),
        data_path=data_path,
        provinces=tuple(settings["provinces"]),
    )


def trained_capacities() -> list[int]:
    """The daily capacities that have trained DQNs in `models/`."""
    return sorted(
        int(folder.name.split("_")[1])
        for folder in MODELS.glob("capacity_*")
        if any(folder.glob("dqn_*.pt"))
    )


def agents_capacity(daily_capacity: int) -> int | None:
    """The trained capacity closest to the one chosen (the smaller on a tie), if any."""
    trained = trained_capacities()
    if not trained:
        return None
    return min(trained, key=lambda k: (abs(k - daily_capacity), k))


def policy_choices(daily_capacity: int = 4) -> list[str]:
    """No daily limit, each fixed rule, and the DQNs trained closest to this capacity."""
    choices = [NO_LIMIT] + [f"Rule: {name}" for name in RULES]
    trained = agents_capacity(daily_capacity)
    if trained is not None:
        folder = MODELS / f"capacity_{trained}"
        choices += [f"DQN: {path.stem}" for path in sorted(folder.glob("dqn_*.pt"))]
    return choices


def make_policy(choice: str, seed: int, daily_capacity: int = 4) -> Policy | None:
    """Build the policy object for one of those options."""
    if choice == NO_LIMIT:
        return None
    kind, name = choice.split(": ", 1)
    if kind == "Rule":
        return make_rule(name, seed)
    folder = MODELS / f"capacity_{agents_capacity(daily_capacity)}"
    return TrainedAgent.load(folder / f"{name}.pt")


@dataclass
class RunResult:
    trace: Trace  # everything the simulation recorded, every day and zone
    levels: (
        pd.DataFrame
    )  # date x zone: the connection each zone had each day (0 cut, 1 phone, 2 internet)
    zone_hubs: dict[str, str]  # zone -> its province hub
    server_up: pd.Series  # by date: was the central office's server working?
    hub_up: pd.DataFrame  # date x hub: could each hub reach the office?
    scores: dict[str, float]  # the headline numbers over the whole outbreak
    events: list[ResolvedEvent]  # the scheduled outages, for marking them on the charts


def run(
    settings: dict, data_path: Path, connectivity: pd.DataFrame | None = None
) -> RunResult:
    """Run one whole outbreak with the sidebar's choices."""
    scenario = build_scenario(settings, data_path)
    setup, seed = settings["setup"], int(settings["seed"])
    world = prepare_world(scenario, setup, seed)
    if connectivity is not None and setup != "ideal":
        world = replace(world, schedule=with_levels(world.schedule, connectivity))
    policy = make_policy(settings["policy"], seed, int(settings["daily_capacity"]))
    daily_capacity = int(settings["daily_capacity"]) if policy is not None else None
    trace = simulate(
        world, setup, list(FORECASTERS), load_config().forecast, policy, daily_capacity
    )
    return RunResult(
        trace=trace,
        levels=world.schedule.levels.reindex(columns=world.zones),
        zone_hubs=world.zone_hubs,
        server_up=world.schedule.server_up,
        hub_up=world.schedule.hub_up,
        scores=trace_scores(trace, list(FORECASTERS)),
        events=world.events,
    )


def zone_snapshot(
    result: RunResult, day: pd.Timestamp, forecaster: str
) -> pd.DataFrame:
    """One row per zone: its link, data age, stuck cases, and what the office saw that day."""
    trace = result.trace
    index = trace.dates.get_loc(day)
    true_last7 = rolling7(trace.truth)[index]
    forecast = trace.mean[forecaster][index, :, 0]
    table = pd.DataFrame(
        {
            "zone": trace.zones,
            "province": [result.zone_hubs[zone] for zone in trace.zones],
            "connection": [
                CONNECTION[int(level)] for level in result.levels.iloc[index]
            ],
            "synced today": trace.updated[index],
            "data age (days)": trace.age["all"][index],
            "cases stuck at zone": trace.held[index].astype(int),
            "office saw, last 7 days": trace.seen["all"][index, :, 0].astype(int),
            "true, last 7 days": true_last7.astype(int),
            "forecast, next 7 days": np.round(forecast, 1),
        }
    )
    return table.sort_values("true, last 7 days", ascending=False, ignore_index=True)


def network_layout(
    zones: list[str], zone_hubs: dict[str, str], tree: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Where to draw each node and line of the network picture."""
    ordered = sorted(zones, key=lambda zone: (zone_hubs[zone], zone))
    angles = {
        zone: 2 * np.pi * position / len(ordered)
        for position, zone in enumerate(ordered)
    }
    nodes = [{"name": "Central office", "kind": "office", "x": 0.0, "y": 0.0}]
    nodes += [
        {
            "name": zone,
            "kind": "zone",
            "x": np.cos(angles[zone]),
            "y": np.sin(angles[zone]),
        }
        for zone in ordered
    ]
    lines = []
    if tree:
        for hub in sorted({zone_hubs[zone] for zone in zones}):
            mine = [angles[zone] for zone in ordered if zone_hubs[zone] == hub]
            angle = float(np.arctan2(np.mean(np.sin(mine)), np.mean(np.cos(mine))))
            x, y = 0.45 * np.cos(angle), 0.45 * np.sin(angle)
            nodes.append({"name": f"{hub} hub", "kind": "hub", "x": x, "y": y})
            lines.append(
                {
                    "from": f"{hub} hub",
                    "to": "Central office",
                    "x": x,
                    "y": y,
                    "x2": 0.0,
                    "y2": 0.0,
                }
            )
    position = {node["name"]: (node["x"], node["y"]) for node in nodes}
    for zone in ordered:
        target = f"{zone_hubs[zone]} hub" if tree else "Central office"
        x2, y2 = position[target]
        lines.append(
            {
                "from": zone,
                "to": target,
                "x": position[zone][0],
                "y": position[zone][1],
                "x2": x2,
                "y2": y2,
            }
        )
    return pd.DataFrame(nodes), pd.DataFrame(lines)


def line_states(result: RunResult, lines: pd.DataFrame, day: pd.Timestamp) -> list[str]:
    """The connection each line of the network picture stands for on one day."""
    states = []
    for source in lines["from"]:
        if source.endswith(" hub"):
            hub = source[: -len(" hub")]
            states.append("internet" if result.hub_up.at[day, hub] else "cut")
        else:
            states.append(CONNECTION[int(result.levels.at[day, source])])
    return states


def zone_history(result: RunResult, zone: str, forecaster: str) -> pd.DataFrame:
    """True cases, the office's view and the earlier forecast for one zone, for charting."""
    trace = result.trace
    z = trace.zones.index(zone)
    forecast = np.full(len(trace.dates), np.nan)
    forecast[7:] = trace.mean[forecaster][:-7, z, 0]
    wide = pd.DataFrame(
        {
            "date": trace.dates,
            "true cases": rolling7(trace.truth)[:, z],
            "office's view": trace.seen["all"][:, z, 0],
            "forecast (made 7 days earlier)": forecast,
        }
    )
    return wide.melt("date", var_name="line", value_name="cases (7-day total)").dropna()


def zone_timeline(result: RunResult, zone: str) -> pd.DataFrame:
    """The zone's data age and connection on every day."""
    trace = result.trace
    z = trace.zones.index(zone)
    return pd.DataFrame(
        {
            "date": trace.dates,
            "data age (days)": trace.age["all"][:, z],
            "connection": [CONNECTION[int(level)] for level in result.levels[zone]],
        }
    )


def connectivity_csv(result: RunResult) -> str:
    """Every zone's daily connection as a CSV that can be edited and uploaded again."""
    long = (
        result.levels.rename_axis("date")
        .reset_index()
        .melt("date", var_name="zone", value_name="level")
    )
    long["level"] = long["level"].map({0: "none", 1: "phone", 2: "internet"})
    long["date"] = long["date"].dt.date
    return long.to_csv(index=False)


def headline(name: str, scores: dict[str, float], forecaster: str) -> dict:
    """The headline numbers of one run, as one row of the Compare table."""
    return {
        "run": name,
        "data age (days)": round(scores["aoi_mean"], 2),
        "forecast error (WIS)": round(scores[f"wis_{forecaster}"], 3),
        "forecast error (MAE)": round(scores[f"mae_{forecaster}"], 3),
        "detection delay (days)": round(scores["detection_delay_mean"], 2),
        "rises seen within 7 days": f"{scores['detected_within_7_days']:.0%}",
        "rises missed": int(scores["missed_rises"]),
        "syncs": int(scores["syncs"]),
    }

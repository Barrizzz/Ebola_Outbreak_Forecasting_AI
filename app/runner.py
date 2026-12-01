# What this file is for -------------------------------------------------------
# The helpers behind the Streamlit tool (app/main.py). Nothing in here draws
# anything: each function takes the choices made in the sidebar, runs the
# research code in outbreak/, and returns plain tables that main.py shows.
# Keeping it separate means it can be tested without opening a browser
# (tests/test_app.py).
#
# The flow, from the sidebar to the screen:
#
#   sidebar choices  ──► build_scenario() ──► run() ──► RunResult
#                                                          │
#        ┌──────────────────────┬──────────────────────────┼─────────────────────┐
#        ▼                      ▼                          ▼                     ▼
#   zone_snapshot()      network_layout()           zone_history()        compare()
#   "Zones on this day"  the network picture        "One zone over time"  "Compare" tab
#   table                (nodes + lines)            charts                table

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

from outbreak.data.loader import load_cases, load_zone_provinces  # noqa: E402
from outbreak.experiment.pipeline import Trace, simulate, trace_scores  # noqa: E402
from outbreak.forecast.ar import rolling7  # noqa: E402
from outbreak.policy.dqn import DQNPolicy  # noqa: E402
from outbreak.policy.rules import RULES, make_rule  # noqa: E402
from outbreak.scenario import Event, LinkSpec, Scenario  # noqa: E402
from outbreak.sim.outages import Spell, with_levels  # noqa: E402
from outbreak.sim.world import prepare_run  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "raw" / "MOH-By-Health-Zone.csv"
DEFAULT_PROVINCES = ["North Kivu", "Ituri", "South Kivu"]
MODELS = ROOT / "results" / "dqn" / "models"

# The four sync setups, in the words the sidebar uses
SETUPS = {
    "direct": "Star, internet only",
    "sms": "Star, internet + SMS",
    "relay": "Tree (via province hub), internet only",
    "relay_sms": "Tree (via province hub), internet + SMS",
    "ideal": "Ideal reference (no outages at all)",
}
# The random outage spells used in the research scenarios
SPELLS = (Spell("short", 6.0, 1, 2), Spell("medium", 3.0, 3, 7), Spell("long", 1.0, 14, 30))
CONNECTION = {0: "cut", 1: "phone only", 2: "internet"}
NO_BUDGET = "No budget: every zone syncs whenever it can"
FORECASTERS = {"staleness_sms": "Staleness-aware (knows each zone's data age)", "ar": "Plain autoregressive"}


# ---------------------------------------------------------------------------
# Reading the outbreak file
# ---------------------------------------------------------------------------

# Save an uploaded outbreak file to the computer's temporary folder, so the
# research code can read it like any other file. The same upload always gets
# the same name, so it is only saved once.
def save_upload(content: bytes) -> Path:
    path = Path(tempfile.gettempdir()) / f"outbreak_upload_{hashlib.sha1(content).hexdigest()[:12]}.csv"
    path.write_bytes(content)
    return path


# The provinces in an outbreak file. Shown in the sidebar as "Provinces to
# include" when you upload your own data.
def provinces_in(data_path: Path) -> list[str]:
    raw = pd.read_csv(data_path, skiprows=[1], usecols=["province"], dtype=str, keep_default_na=False)
    return sorted(province for province in raw["province"].unique() if province and not province.startswith("#"))


# Every zone with at least one case, and its province. Fills the zone pickers
# ("Cut off completely", "Phone signal only", ...) and the event targets.
def zones_in(data_path: Path, provinces: list[str]) -> dict[str, str]:
    zones = sorted(load_cases(data_path, provinces)["zone"].unique())
    provinces_of = load_zone_provinces(data_path, provinces)
    return {zone: provinces_of[zone] for zone in zones}


# ---------------------------------------------------------------------------
# From sidebar choices to a scenario
# ---------------------------------------------------------------------------

# Turn the sidebar's choices (one plain dictionary, see main.py) into the
# Scenario the research code runs. Every zone gets its daily chance of internet
# and phone signal from the two sliders; the zone pickers then override them.
def build_scenario(settings: dict, data_path: Path) -> Scenario:
    overrides = []
    for preset, internet, phone in (("dead", 0.0, 0.0), ("phone_only", 0.0, 1.0), ("full", 1.0, 0.0)):
        for target in settings.get(preset, []):
            overrides.append((target, LinkSpec((internet, internet), (phone, phone))))
    events = tuple(
        Event(
            kind="blackout" if event["type"] == "Blackout" else "server_down",
            start=str(pd.Timestamp(event["start"]).date()),
            days=int(event["days"]),
            targets=tuple(target.strip() for target in str(event.get("targets") or "").split(",") if target.strip()),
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


# ---------------------------------------------------------------------------
# Sync policies
# ---------------------------------------------------------------------------

# The options of the sidebar's "Who decides which zones sync?" box: no budget,
# each fixed rule, and every trained DQN in results/dqn/models/.
def policy_choices() -> list[str]:
    choices = [NO_BUDGET] + [f"Rule: {name}" for name in RULES]
    choices += [f"DQN: {path.stem}" for path in sorted(MODELS.glob("dqn_*.npz"))]
    return choices


# Build the policy object for one of those options. None means no budget.
def make_policy(choice: str, seed: int):
    if choice == NO_BUDGET:
        return None
    kind, name = choice.split(": ", 1)
    if kind == "Rule":
        return make_rule(name, seed)
    return DQNPolicy.load(MODELS / f"{name}.npz")


# ---------------------------------------------------------------------------
# Running the simulation
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    trace: Trace  # everything the simulation recorded, every day and zone
    levels: pd.DataFrame  # date x zone: the connection each zone had each day (0 cut, 1 phone, 2 internet)
    zone_hubs: dict[str, str]  # zone -> its province hub
    server_up: pd.Series  # by date: was the central office's server working?
    hub_up: pd.DataFrame  # date x hub: could each hub reach the office?
    scores: dict[str, float]  # the headline numbers over the whole outbreak
    events: list  # the scheduled outages, for marking them on the charts


# Run one whole outbreak with the sidebar's choices. This is the slow step
# (5-10 seconds); main.py caches it, so moving the day slider never re-runs it.
# `connectivity` is your uploaded connection file, applied on top of
# everything else (it wins), except in the ideal reference.
def run(settings: dict, data_path: Path, connectivity: pd.DataFrame | None = None) -> RunResult:
    scenario = build_scenario(settings, data_path)
    setup, seed = settings["setup"], int(settings["seed"])
    world = prepare_run(scenario, setup, seed)
    if connectivity is not None and setup != "ideal":
        world = replace(world, schedule=with_levels(world.schedule, connectivity))
    policy = make_policy(settings["policy"], seed)
    budget = int(settings["budget"]) if policy is not None else None
    trace = simulate(world, setup, methods=list(FORECASTERS), policy=policy, budget=budget)
    return RunResult(
        trace=trace,
        levels=world.schedule.levels.reindex(columns=world.zones),
        zone_hubs=world.zone_hubs,
        server_up=world.schedule.server_up,
        hub_up=world.schedule.hub_up,
        scores=trace_scores(trace, list(FORECASTERS)),
        events=world.events,
    )


# ---------------------------------------------------------------------------
# What the screen shows for one day
# ---------------------------------------------------------------------------

# One row per zone on the chosen day: its connection, how old the office's data
# is, how many cases are stuck at the zone, what the office saw against the
# truth, and the forecast for next week. This is the "Zones on this day" table,
# and the same numbers appear when you hover a node in the network picture.
def zone_snapshot(result: RunResult, day: pd.Timestamp, forecaster: str) -> pd.DataFrame:
    trace = result.trace
    index = trace.dates.get_loc(day)
    true_last7 = rolling7(trace.truth)[index]
    forecast = trace.mean[forecaster][index, :, 0]
    table = pd.DataFrame(
        {
            "zone": trace.zones,
            "province": [result.zone_hubs[zone] for zone in trace.zones],
            "connection": [CONNECTION[int(level)] for level in result.levels.iloc[index]],
            "synced today": trace.updated[index],
            "data age (days)": trace.age[index],
            "cases stuck at zone": trace.held[index].astype(int),
            "office saw, last 7 days": trace.seen["all"][index, :, 0].astype(int),
            "true, last 7 days": true_last7.astype(int),
            "forecast, next 7 days": np.round(forecast, 1),
        }
    )
    return table.sort_values("true, last 7 days", ascending=False, ignore_index=True)


# Where to draw each node and line of the network picture. The central office
# sits in the middle and the zones on a circle around it, grouped by province.
# In a tree setup each province hub sits on an inner circle between its zones
# and the office. Returns two tables: nodes (name, kind, x, y) and lines
# (from, to, x, y, x2, y2).
def network_layout(zones: list[str], zone_hubs: dict[str, str], tree: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = sorted(zones, key=lambda zone: (zone_hubs[zone], zone))
    angles = {zone: 2 * np.pi * position / len(ordered) for position, zone in enumerate(ordered)}
    nodes = [{"name": "Central office", "kind": "office", "x": 0.0, "y": 0.0}]
    nodes += [{"name": zone, "kind": "zone", "x": np.cos(angles[zone]), "y": np.sin(angles[zone])} for zone in ordered]
    lines = []
    if tree:
        for hub in sorted(set(zone_hubs[zone] for zone in zones)):
            mine = [angles[zone] for zone in ordered if zone_hubs[zone] == hub]
            angle = float(np.arctan2(np.mean(np.sin(mine)), np.mean(np.cos(mine))))
            x, y = 0.45 * np.cos(angle), 0.45 * np.sin(angle)
            nodes.append({"name": f"{hub} hub", "kind": "hub", "x": x, "y": y})
            lines.append({"from": f"{hub} hub", "to": "Central office", "x": x, "y": y, "x2": 0.0, "y2": 0.0})
    position = {node["name"]: (node["x"], node["y"]) for node in nodes}
    for zone in ordered:
        target = f"{zone_hubs[zone]} hub" if tree else "Central office"
        x2, y2 = position[target]
        lines.append({"from": zone, "to": target, "x": position[zone][0], "y": position[zone][1], "x2": x2, "y2": y2})
    return pd.DataFrame(nodes), pd.DataFrame(lines)


# The state of every line on the chosen day, as the network picture styles it:
# a zone's line shows its connection (internet, phone only, cut); a hub's line
# shows whether the hub could reach the office.
def line_states(result: RunResult, lines: pd.DataFrame, day: pd.Timestamp) -> list[str]:
    states = []
    for source in lines["from"]:
        if source.endswith(" hub"):
            hub = source[: -len(" hub")]
            states.append("internet" if result.hub_up.at[day, hub] else "cut")
        else:
            states.append(CONNECTION[int(result.levels.at[day, source])])
    return states


# ---------------------------------------------------------------------------
# One zone over the whole outbreak
# ---------------------------------------------------------------------------

# Three weekly case lines for one zone, in long form for the chart:
#   true cases           what really happened (the last 7 days, each day)
#   office's view        what the central office had received by that day
#   forecast             the 1-week forecast made 7 days earlier, so it lines
#                        up with the true cases it was trying to predict
# Shown as the "One zone over time" case chart.
def zone_history(result: RunResult, zone: str, forecaster: str) -> pd.DataFrame:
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


# The zone's data age and connection on every day: the "Data age" chart and the
# coloured connection strip under it.
def zone_timeline(result: RunResult, zone: str) -> pd.DataFrame:
    trace = result.trace
    z = trace.zones.index(zone)
    return pd.DataFrame(
        {
            "date": trace.dates,
            "data age (days)": trace.age[:, z],
            "connection": [CONNECTION[int(level)] for level in result.levels[zone]],
        }
    )


# ---------------------------------------------------------------------------
# Connectivity file template
# ---------------------------------------------------------------------------

# The connection every zone had on every day of the current run, as a CSV with
# columns date, zone, level. The "Download this run's connectivity" button
# gives you this file: edit it (for example in Excel), keep only the rows you
# want to change, and upload it again to cut or restore any zone on any day.
def connectivity_csv(result: RunResult) -> str:
    long = result.levels.rename_axis("date").reset_index().melt("date", var_name="zone", value_name="level")
    long["level"] = long["level"].map({0: "none", 1: "phone", 2: "internet"})
    long["date"] = long["date"].dt.date
    return long.to_csv(index=False)


# ---------------------------------------------------------------------------
# Compare tab
# ---------------------------------------------------------------------------

# The headline numbers of one run, as one row of the Compare table.
def headline(name: str, scores: dict[str, float], forecaster: str) -> dict:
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

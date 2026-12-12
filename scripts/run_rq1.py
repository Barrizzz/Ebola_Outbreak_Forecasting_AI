"""RQ1: how the sync setups compare on data age, forecast error and detection."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import pandas as pd

from outbreak.config import ForecastConfig
from outbreak.network import ResolvedEvent, prepare_world
from outbreak.scenarios import Scenario, load_scenario
from outbreak.simulate import (
    ZONE_METRICS,
    error_scores,
    forecast_rows,
    network_scores,
    simulate,
    zone_scores,
)
from scripts.common import compare, parse_args, run_jobs, write_tables

METHOD = "ar"
REFERENCE = "direct"
HEADLINE = [
    "aoi_mean",
    "aoi_worst_zone",
    "mae",
    "wis",
    "false_decline_rate",
    "detection_delay_mean",
    "detection_delay_capped",
    "detected_within_7_days",
    "missed_rises",
]
EVENT_AFTERMATH_DAYS = 14


def main(argv: Sequence[str] | None = None) -> None:
    args, config = parse_args("Compare the sync setups (RQ1).", "rq1", argv)
    scenarios = [load_scenario(path) for path in config.scenarios]
    setups = ["ideal", *config.setups]
    jobs = [
        (scenario, setup, seed, config.forecast)
        for scenario, seed, setup in product(scenarios, args.seeds, setups)
    ]
    outputs = run_jobs(run_setup, jobs, args.workers)

    per_run = pd.DataFrame([output["scores"] for output in outputs])
    by_week = pd.DataFrame([row for output in outputs for row in output["weeks"]])
    events = pd.DataFrame([row for output in outputs for row in output["events"]])
    extra = ["aoi_p90", "rises", "updates", "unsent_cases_end"]
    summary, paired = compare(
        per_run, ["scenario"], "setup", [REFERENCE], [*HEADLINE, *extra]
    )
    zero = pd.DataFrame([output["zero"] for output in outputs])
    weeks, weeks_paired = compare(
        by_week, ["scenario", "week"], "setup", [REFERENCE], ["mae", "wis"]
    )
    zones, zones_paired = compare(
        pd.concat([output["zones"] for output in outputs]),
        ["scenario", "zone"],
        "setup",
        [REFERENCE],
        ZONE_METRICS,
    )
    tables = {
        "per_run": per_run,
        "summary": pd.concat([summary, zero.drop_duplicates("scenario")]),
        "paired": paired,
        "zones": zones,
        "zones_paired": zones_paired,
        "by_week": weeks,
        "by_week_paired": weeks_paired,
        "rises": pd.concat([output["rises"] for output in outputs]),
    }
    if not events.empty:
        tables["events"], tables["events_paired"] = compare(
            events,
            ["scenario", "event"],
            "setup",
            [REFERENCE],
            ["aoi_mean", "mae", "false_decline_rate"],
        )
    write_tables(tables, args.out)


def run_setup(
    scenario: Scenario, setup: str, seed: int, config: ForecastConfig
) -> dict:
    """Simulate one setup on one seed and score it, overall and around each event."""
    world = prepare_world(scenario, setup, seed)
    trace = simulate(world, setup, [METHOD], config)
    forecasts = forecast_rows(trace, METHOD)
    week1 = forecasts[forecasts["week"] == 1]
    zero = forecast_rows(trace, "always_zero")
    keys = {"scenario": scenario.name, "setup": setup, "seed": seed}
    return {
        "scores": {**keys, **network_scores(trace), **error_scores(week1)},
        "zero": {
            "scenario": scenario.name,
            "setup": "always_zero",
            **error_scores(zero[zero["week"] == 1]),
        },
        "weeks": [
            {**keys, "week": week, **error_scores(rows)}
            for week, rows in forecasts.groupby("week")
        ],
        "events": [
            {**keys, **scores}
            for event in world.events
            for scores in event_scores(week1, event)
        ],
        "rises": trace.rises.assign(**keys),
        "zones": zone_scores(trace).assign(**keys),
    }


def event_scores(week1: pd.DataFrame, event: ResolvedEvent) -> list[dict]:
    """Scores during an event and the two weeks after it, in the zones it hit."""
    end = event.start + pd.Timedelta(days=event.days + EVENT_AFTERMATH_DAYS)
    hit = (week1["date"] >= event.start) & (week1["date"] < end)
    if event.zones is not None:
        hit &= week1["zone"].isin(event.zones)
    if not hit.any():
        return []
    return [
        {
            "event": event.label,
            "aoi_mean": float(week1.loc[hit, "age"].mean()),
            **error_scores(week1[hit]),
        }
    ]


if __name__ == "__main__":
    main()

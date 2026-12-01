# Run one synchronization design (RQ1) through the outage simulation and the forecaster.

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from outbreak.config import DesignConfig
from outbreak.experiment.pipeline import forecast_rows, simulate
from outbreak.metrics import (
    crps_scores,
    detection_summary,
    false_decline_rate,
    mae,
    mean_with_ci,
    wis_scores,
)
from outbreak.sim.world import prepare_run

__all__ = [
    "DesignRun",
    "event_scores",
    "mean_with_ci",
    "outbreak_series",
    "run_design",
    "run_scores",
    "week_scores",
    "zero_baseline_scores",
]

@dataclass(frozen=True)
class DesignRun:
    forecasts: pd.DataFrame  # one row per origin day, zone and week ahead
    rises: pd.DataFrame  # one row per true rise, with how many days the central office took to see it
    links: pd.DataFrame  # each zone's connectivity in this run
    events: list[tuple[str, pd.Timestamp, int, list[str] | None]]  # label, start, days, zones hit (None: all)


def run_design(config: DesignConfig) -> DesignRun:
    # Simulate every day of the outbreak under one design, one scenario and one seed
    # (outbreak/experiment/pipeline.py): zones receive their delayed reports, the
    # design moves data toward the server, the forecaster refits on what the server
    # holds, and open rises are checked against the server's view. Connectivity,
    # the daily connection levels and the delays depend only on the scenario and
    # the seed, so every design with the same scenario and seed faces exactly the
    # same network.
    scenario = config.scenario
    world = prepare_run(scenario, config.design, config.seed)
    trace = simulate(
        world,
        config.design,
        methods=[config.forecaster],
        horizon_weeks=config.horizon_weeks,
        refit_every=config.refit_every,
        train_days=config.train_days,
    )
    keys = {"scenario": scenario.name, "design": config.design, "seed": config.seed}
    forecasts = forecast_rows(trace, config.forecaster)
    forecasts = forecasts.assign(**keys)[
        ["date", "zone", "scenario", "design", "seed", "y_pred", "family", "alpha_total", "staleness_days",
         "unsynced_cases", "updated", "true_last7", "seen_last7", "week", "y_true"]
    ]
    events = [(event.label, event.start, event.days, event.zones) for event in world.events]
    links = pd.DataFrame(
        {
            "zone": world.zones,
            "province": [world.zone_hubs[zone] for zone in world.zones],
            "internet": [world.internet[zone] for zone in world.zones],
            "phone_only": [world.phone_only[zone] for zone in world.zones],
        }
    )
    return DesignRun(forecasts=forecasts, rises=trace.rises.assign(**keys), links=links.assign(**keys), events=events)


def run_scores(run: DesignRun) -> dict[str, float]:
    # Headline metrics for one run, on 1-week-ahead forecasts
    week1 = run.forecasts[run.forecasts["week"] == 1]
    return {
        "aoi_mean": float(week1["staleness_days"].mean()),
        "aoi_p90": float(week1["staleness_days"].quantile(0.9)),
        "mae": mae(week1["y_true"], week1["y_pred"]),
        "wis": float(wis_scores(week1).mean()),
        "crps": float(crps_scores(week1).mean()),
        "false_decline_rate": false_decline_rate(week1),
        **detection_summary(run.rises),
        "updates": int(week1["updated"].sum()),
        "unsent_cases_end": int(week1.loc[week1["date"] == week1["date"].max(), "unsynced_cases"].sum()),
    }


def zero_baseline_scores(run: DesignRun) -> dict[str, float]:
    # Forecast scores of always predicting zero on the same targets, for scale
    week1 = run.forecasts[run.forecasts["week"] == 1].assign(y_pred=0.0, alpha_total=0.0)
    return {
        "mae": mae(week1["y_true"], week1["y_pred"]),
        "wis": float(wis_scores(week1).mean()),
        "crps": float(crps_scores(week1).mean()),
        "false_decline_rate": false_decline_rate(week1),
    }


def week_scores(run: DesignRun) -> list[dict[str, float]]:
    # MAE and WIS for each week ahead
    return [
        {"week": week, "mae": mae(group["y_true"], group["y_pred"]), "wis": float(wis_scores(group).mean())}
        for week, group in run.forecasts.groupby("week")
    ]


def event_scores(run: DesignRun, after_days: int = 14) -> list[dict[str, float]]:
    # AoI, MAE and false declines during each scheduled event and the `after_days`
    # that follow it, in the zones it hit (all zones for a server failure)
    week1 = run.forecasts[run.forecasts["week"] == 1]
    rows = []
    for name, start, days, zones in run.events:
        end = start + pd.Timedelta(days=days + after_days)
        rows_in = week1[(week1["date"] >= start) & (week1["date"] < end)]
        if zones is not None:
            rows_in = rows_in[rows_in["zone"].isin(zones)]
        if rows_in.empty:
            continue
        rows.append(
            {
                "event": name,
                "aoi_mean": float(rows_in["staleness_days"].mean()),
                "mae": mae(rows_in["y_true"], rows_in["y_pred"]),
                "false_decline_rate": false_decline_rate(rows_in),
            }
        )
    return rows


def outbreak_series(run: DesignRun) -> pd.DataFrame:
    # Whole-outbreak daily view (sum over zones): true cases last week, what the
    # server had for last week, the forecast for next week and the true next week
    week1 = run.forecasts[run.forecasts["week"] == 1]
    series = week1.groupby("date")[["true_last7", "seen_last7", "y_pred", "y_true"]].sum()
    series = series.rename(columns={"y_pred": "forecast_next7", "y_true": "true_next7"})
    first = run.forecasts.iloc[0]
    return series.reset_index().assign(scenario=first["scenario"], design=first["design"], seed=first["seed"])

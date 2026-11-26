# Run one synchronization design (RQ1) through the outage simulation and the forecaster.

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from outbreak.config import DesignConfig
from outbreak.forecast.negbin import NegBinForecaster
from outbreak.metrics import (
    DETECTION_LIMIT_DAYS,
    crps_scores,
    detection_summary,
    false_decline_rate,
    mae,
    mean_with_ci,
    rise_flags,
    rise_onsets,
    wis_scores,
)
from outbreak.sim.network import CentralStore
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

_NEVER_SYNCED = {"family": "never_synced", "mean": 0.0, "alpha_daily": 0.0, "alpha_total": 0.0}


@dataclass(frozen=True)
class DesignRun:
    forecasts: pd.DataFrame  # one row per origin day, zone and week ahead
    rises: pd.DataFrame  # one row per true rise, with how many days the central office took to see it
    links: pd.DataFrame  # each zone's connectivity in this run
    events: list[tuple[str, pd.Timestamp, int, list[str] | None]]  # label, start, days, zones hit (None: all)


def run_design(config: DesignConfig) -> DesignRun:
    # Simulate every day of the outbreak under one design, one scenario and one seed.
    # Each day: zones receive their delayed reports, the design moves data toward
    # the server, the forecaster refits on what the server holds, and open rises
    # are checked against the server's view. Connectivity, the daily connection
    # levels and the delays depend only on the scenario and the seed, so every
    # design with the same scenario and seed faces exactly the same network.
    scenario = config.scenario
    # Everything the run needs is built in one place, the same way for every
    # design, so designs with the same scenario and seed face the same network.
    world = prepare_run(scenario, config.design, config.seed)
    zones, zone_hubs, nodes = world.zones, world.zone_hubs, world.nodes
    internet, phone_only = world.internet, world.phone_only
    truth, reported, schedule, design = world.truth, world.reported, world.schedule, world.design
    dates = truth.index
    events = [(event.label, event.start, event.days, event.zones) for event in world.events]

    store = CentralStore(zones, dates[0])
    forecaster = NegBinForecaster(config.window_days)

    true_last7 = truth.rolling(7, min_periods=1).sum()
    targets = {week: truth.rolling(7).sum().shift(-7 * week) for week in range(1, config.horizon_weeks + 1)}
    last_origin = dates[-7 * config.horizon_weeks - 1] if len(dates) > 7 * config.horizon_weeks else None
    # Only rises with a full detection window before the data ends are scored
    open_rises = [
        (zone, onset)
        for zone, onset in rise_onsets(truth)
        if onset <= dates[-1] - pd.Timedelta(days=DETECTION_LIMIT_DAYS)
    ]
    rises = []

    rows = []
    for day, date in enumerate(dates):
        for node in nodes:
            node.receive(date, int(reported.at[date, node.zone]))
        updated = design.step(date, nodes, store, schedule)
        history = store.history()
        seen_last7 = _seen_daily(history, dates[: day + 1], zones).rolling(7, min_periods=1).sum()
        open_rises = _check_rises(open_rises, rise_flags(seen_last7), date, rises)

        if last_origin is None or date > last_origin:
            continue
        forecaster.fit(history)
        predicted = forecaster.predict(7).set_index("zone").to_dict("index")
        for node in nodes:
            forecast = predicted.get(node.zone, _NEVER_SYNCED)
            common = {
                "date": date,
                "zone": node.zone,
                "scenario": scenario.name,
                "design": config.design,
                "seed": config.seed,
                "y_pred": forecast["mean"],  # a constant-rate model predicts the same total for every week ahead
                "family": forecast["family"],
                "alpha_daily": forecast["alpha_daily"],
                "alpha_total": forecast["alpha_total"],
                "staleness_days": store.staleness(node.zone, date),
                "unsynced_cases": design.held_cases(node),
                "updated": node.zone in updated,
                "true_last7": int(true_last7.at[date, node.zone]),
                "seen_last7": int(seen_last7.at[date, node.zone]),
            }
            for week, target in targets.items():
                rows.append({**common, "week": week, "y_true": int(target.at[date, node.zone])})

    forecasts = pd.DataFrame(rows)
    keys = {"scenario": scenario.name, "design": config.design, "seed": config.seed}
    rises_table = pd.DataFrame(rises, columns=["zone", "onset", "detected_on", "delay_days"])
    links = pd.DataFrame(
        {
            "zone": zones,
            "province": [zone_hubs[zone] for zone in zones],
            "internet": [internet[zone] for zone in zones],
            "phone_only": [phone_only[zone] for zone in zones],
        }
    )
    return DesignRun(forecasts=forecasts, rises=rises_table.assign(**keys), links=links.assign(**keys), events=events)


def _seen_daily(history: pd.DataFrame, dates: pd.DatetimeIndex, zones: list[str]) -> pd.DataFrame:
    # Daily cases the server holds (full records plus SMS estimates), date x zone
    if history.empty:
        return pd.DataFrame(0, index=dates, columns=zones)
    daily = history.groupby(["date", "zone"])["cases"].sum().unstack(fill_value=0)
    return daily.reindex(index=dates, columns=zones, fill_value=0)


def _check_rises(
    open_rises: list[tuple[str, pd.Timestamp]],
    seen_flags: pd.DataFrame,
    date: pd.Timestamp,
    closed: list[tuple],
) -> list[tuple[str, pd.Timestamp]]:
    # A rise is detected on the first day the server's own data shows a rise (same
    # rule as the truth) on any day from its onset on. Unseen after
    # DETECTION_LIMIT_DAYS it is missed. Closed rises go to `closed`; the rest are returned.
    still_open = []
    for zone, onset in open_rises:
        if onset > date:
            still_open.append((zone, onset))
        elif seen_flags.loc[onset:date, zone].any():
            closed.append((zone, onset, date, float((date - onset).days)))
        elif (date - onset).days >= DETECTION_LIMIT_DAYS:
            closed.append((zone, onset, pd.NaT, float("nan")))
        else:
            still_open.append((zone, onset))
    return still_open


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

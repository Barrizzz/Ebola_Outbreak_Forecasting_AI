"""The daily loop every experiment runs: sync, forecast, detect, then score."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from outbreak.config import ForecastConfig
from outbreak.data import rolling7
from outbreak.forecast import METHODS, ARForecaster
from outbreak.metrics import (
    DETECTION_LIMIT_DAYS,
    MOVING_CASES,
    detection_summary,
    false_decline_rate,
    mae,
    rise_flags,
    rise_onsets,
    wis_scores,
)
from outbreak.network import World
from outbreak.policies import Policy
from outbreak.sync import SKIP, SMS, SyncSimulator, week_total

VIEWS = ("all", "full")
ZONE_DETECTION = (
    "rises",
    "missed_rises",
    "detection_delay_mean",
    "detection_delay_capped",
)
ZONE_METRICS = ["cases", "data_age", *ZONE_DETECTION]


@dataclass(frozen=True)
class Trace:
    """Everything recorded in one run; arrays start with days x zones."""

    zones: list[str]
    dates: pd.DatetimeIndex
    horizon_weeks: int
    truth: np.ndarray  # true new cases; used only for scoring
    origins: np.ndarray  # day indices that are forecast and scored
    mean: dict[str, np.ndarray]  # method -> days x zones x weeks ahead
    alpha: dict[str, np.ndarray]  # method -> days x zones x weeks ahead
    seen: dict[
        str, np.ndarray
    ]  # view -> 7-day totals seen that day: this week, 1 and 2 weeks back
    age: dict[str, np.ndarray]  # view -> data age in days
    updated: np.ndarray  # did data reach the office that day?
    held: np.ndarray  # cases not at the office in full yet
    never: np.ndarray  # True while the office has never heard from the zone
    rises: pd.DataFrame  # zone, onset, detected_on, delay_days (NaN when missed)
    syncs: int
    actions: np.ndarray | None = None  # SKIP, INTERNET or SMS chosen by a policy

    def targets(self) -> np.ndarray:
        """True cases in each week ahead of each day, NaN past the end of the data."""
        totals = rolling7(self.truth)
        out = np.full((*totals.shape, self.horizon_weeks), np.nan)
        for week in range(1, self.horizon_weeks + 1):
            out[: -7 * week, :, week - 1] = totals[7 * week :]
        return out


def simulate(
    world: World,
    setup: str,
    methods: Iterable[str],
    config: ForecastConfig,
    policy: Policy | None = None,
    daily_capacity: int | None = None,
    weeks: Sequence[int] | None = None,
) -> Trace:
    """Run the whole outbreak; without a policy every zone syncs whenever it can.

    `weeks` limits forecasting to those weeks ahead (default: all), which saves
    time when only some are scored; the days scored stay the same.
    """
    sim = SyncSimulator(world, setup, daily_capacity)
    shape = (sim.days, sim.n_zones)
    last_origin = sim.days - 7 * config.horizon_weeks - 1
    forecasters = {name: ARForecaster(METHODS[name], config, weeks) for name in methods}

    seen = {view: np.zeros((*shape, 3)) for view in VIEWS}
    age = {view: np.zeros(shape, dtype=int) for view in VIEWS}
    updated, never = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=bool)
    held = np.zeros(shape)
    actions = None if policy is None else np.zeros(shape, dtype=np.int8)
    mean = {
        name: np.full((*shape, config.horizon_weeks), np.nan) for name in forecasters
    }
    alpha = {
        name: np.full((*shape, config.horizon_weeks), np.nan) for name in forecasters
    }
    onsets = [
        (zone, day)
        for zone, day in rise_onsets(sim.truth)
        if day < sim.days - DETECTION_LIMIT_DAYS
    ]
    detected: dict[tuple[int, int], int] = {}

    for day in range(sim.days):
        if policy is None:
            sim.step()
        else:
            actions[day] = chosen = policy.act(sim.observe())
            sim.step(chosen)
        for view in VIEWS:
            counts = sim.counts(view)
            seen[view][day] = np.stack(
                [week_total(counts, day, back) for back in range(3)], axis=1
            )
        age["all"][day] = day - sim.as_of
        age["full"][day] = day - sim.as_of_full
        updated[day], held[day], never[day] = sim.updated, sim.held_cases(), ~sim.ever
        _detect_rises(onsets, detected, sim.known, day)

        if day > last_origin:
            continue
        for name, forecaster in forecasters.items():
            view = forecaster.method.view
            if day % config.refit_every_days == 0:
                forecaster.fit(
                    day,
                    sim.counts(view),
                    sim.complete_until(view),
                    seen[view],
                    age[view],
                )
            mean[name][day], alpha[name][day] = forecaster.predict(
                seen[view][day], age[view][day]
            )

    return Trace(
        zones=sim.zones,
        dates=world.truth.index,
        horizon_weeks=config.horizon_weeks,
        truth=sim.truth,
        origins=np.arange(max(last_origin + 1, 0)),
        mean=mean,
        alpha=alpha,
        seen=seen,
        age=age,
        updated=updated,
        held=held,
        never=never,
        rises=_rises_table(onsets, detected, sim.zones, world.truth.index),
        syncs=sim.syncs,
        actions=actions,
    )


def _detect_rises(
    onsets: list[tuple[int, int]],
    detected: dict[tuple[int, int], int],
    known: np.ndarray,
    day: int,
) -> None:
    """Record rises the office's own counts show for the first time today."""
    open_rises = [
        (zone, onset)
        for zone, onset in onsets
        if onset <= day <= onset + DETECTION_LIMIT_DAYS
        and (zone, onset) not in detected
    ]
    if not open_rises:
        return
    flags = rise_flags(known[: day + 1])
    for zone, onset in open_rises:
        if flags[onset:, zone].any():
            detected[zone, onset] = day


def _rises_table(
    onsets: list[tuple[int, int]],
    detected: dict[tuple[int, int], int],
    zones: list[str],
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    rows = []
    for zone, onset in onsets:
        found = detected.get((zone, onset))
        seen_on = pd.NaT if found is None else dates[found]
        delay = float("nan") if found is None else float(found - onset)
        rows.append((zones[zone], dates[onset], seen_on, delay))
    return pd.DataFrame(rows, columns=["zone", "onset", "detected_on", "delay_days"])


def forecast_rows(trace: Trace, method: str) -> pd.DataFrame:
    """One row per origin day, zone and week ahead; `always_zero` and `persistence` also work."""
    origins, horizon = trace.origins, trace.horizon_weeks
    if method == "always_zero":
        mean = alpha = np.zeros((origins.size, len(trace.zones), horizon))
    elif method == "persistence":
        mean = np.repeat(trace.seen["all"][origins, :, :1], horizon, axis=2)
        alpha = np.zeros_like(mean)
    else:
        # A zone the office has never heard from is forecast as zero
        heard = ~trace.never[origins][:, :, None]
        mean = np.where(heard, trace.mean[method][origins], 0.0)
        alpha = np.where(heard, trace.alpha[method][origins], 0.0)
    days, zones, weeks = mean.shape

    def per_week(values: np.ndarray) -> np.ndarray:
        return np.repeat(values[origins].reshape(-1), weeks)

    return pd.DataFrame(
        {
            "date": np.repeat(trace.dates[origins], zones * weeks),
            "zone": np.tile(
                np.repeat(np.array(trace.zones, dtype=object), weeks), days
            ),
            "week": np.tile(np.arange(1, weeks + 1), days * zones),
            "y_pred": mean.reshape(-1),
            "alpha": alpha.reshape(-1),
            "y_true": trace.targets()[origins].reshape(-1).astype(int),
            "true_last7": per_week(rolling7(trace.truth)).astype(int),
            "age": per_week(trace.age["all"]),
            "age_full": per_week(trace.age["full"]),
        }
    )


def error_scores(forecasts: pd.DataFrame) -> dict[str, float]:
    """MAE, WIS and false decline rate over a set of forecast rows."""
    return {
        "mae": mae(forecasts["y_true"], forecasts["y_pred"]),
        "wis": float(wis_scores(forecasts).mean()),
        "false_decline_rate": false_decline_rate(forecasts),
    }


def network_scores(trace: Trace) -> dict[str, float]:
    """Data age, sync counts and rise detection for one run."""
    ages = trace.age["all"][trace.origins]
    return {
        "aoi_mean": float(ages.mean()),
        "aoi_p90": float(np.quantile(ages, 0.9)),
        "aoi_worst_zone": float(ages.mean(axis=0).max()),
        "syncs": trace.syncs,
        "updates": int(trace.updated[trace.origins].sum()),
        "unsent_cases_end": int(trace.held[trace.origins[-1]].sum()),
        **detection_summary(trace.rises),
    }


def zone_scores(trace: Trace) -> pd.DataFrame:
    """Data age, missed rises and detection delay of each health zone in one run."""
    ages = trace.age["all"][trace.origins].mean(axis=0)
    rows = []
    for index, zone in enumerate(trace.zones):
        detection = detection_summary(trace.rises[trace.rises["zone"] == zone])
        row = {"zone": zone, "cases": int(trace.truth[:, index].sum())}
        row["data_age"] = float(ages[index])
        rows.append(row | {name: detection[name] for name in ZONE_DETECTION})
    return pd.DataFrame(rows)


def trace_scores(trace: Trace, methods: Iterable[str]) -> dict[str, float]:
    """One run's network scores plus each method's one-week and last-week error."""
    scores, last_week = network_scores(trace), trace.horizon_weeks
    for method in methods:
        forecasts = forecast_rows(trace, method)
        week1 = error_scores(forecasts[forecasts["week"] == 1])
        scores |= {f"{metric}_{method}": value for metric, value in week1.items()}
        last = error_scores(forecasts[forecasts["week"] == last_week])
        scores[f"wis_week{last_week}_{method}"] = last["wis"]
    return scores


def focus_scores(trace: Trace) -> dict[str, float]:
    """Where a policy keeps data fresh: data age in zones whose cases are moving or not.

    A zone is moving on a day when its true 7-day count changed by at least
    MOVING_CASES in a week. The sync shares are NaN when no policy chose.
    """
    weekly = rolling7(trace.truth)
    week_before = np.vstack([np.zeros((7, weekly.shape[1])), weekly[:-7]])
    moving = np.abs(weekly - week_before) >= MOVING_CASES
    ages = trace.age["all"]
    scores = {
        "age_moving_zones": float(ages[moving].mean()),
        "age_other_zones": float(ages[~moving].mean()),
        "syncs_to_moving_zones": float("nan"),
        "sms_share_of_syncs": float("nan"),
    }
    if trace.actions is not None:
        synced = trace.actions != SKIP
        scores["syncs_to_moving_zones"] = float(moving[synced].mean())
        scores["sms_share_of_syncs"] = float((trace.actions[synced] == SMS).mean())
    return scores

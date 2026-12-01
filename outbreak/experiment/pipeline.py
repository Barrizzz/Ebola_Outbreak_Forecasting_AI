# What this file is for -------------------------------------------------------
# The one day-by-day loop every experiment runs: sync -> forecast -> detect.
#
#   RQ1 runs it with no budget under each setup (direct, sms, relay, relay_sms).
#   RQ2 runs it with several forecasting methods on the same network.
#   RQ3 runs it with a sync budget and a policy (a fixed rule or the DQN) that
#       picks which zones sync each day, and through which channel.
#
# Each simulated day:
#   1. the policy (if any) looks at the office's view and picks zones + channels
#   2. the network moves the data (outbreak/sim/env.py)
#   3. we record what the office now sees, and how old it is (the "vintage")
#   4. every `refit_every` days each forecaster refits on what has ARRIVED
#   5. each forecaster predicts the next 1..4 weeks for every zone
#   6. open outbreak rises are checked against the office's data
#
# The truth is used only to score, and to work out when real rises started.

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from outbreak.forecast.ar import METHODS, ARForecaster, get_method, rolling7
from outbreak.metrics import (
    DETECTION_LIMIT_DAYS,
    RISE_FACTOR,
    RISE_MIN_CASES,
    detection_summary,
    false_decline_rate,
    mae,
    rise_onsets,
    wis_scores,
)
from outbreak.sim.env import Observation, SyncEnv
from outbreak.sim.world import World

VIEWS = ("all", "full")


class Policy(Protocol):
    def act(self, observation: Observation) -> np.ndarray:
        # One channel per zone (SKIP, INTERNET or SMS), at most `budget` non-skips
        ...


@dataclass
class Trace:
    zones: list[str]
    dates: pd.DatetimeIndex
    horizon_weeks: int
    truth: np.ndarray  # days x zones, true new cases (scoring only)
    origins: np.ndarray  # day indices that are forecast and scored
    mean: dict[str, np.ndarray]  # method -> days x zones x weeks
    alpha: dict[str, np.ndarray]  # method -> days x zones x weeks (0 = Poisson)
    seen: dict[str, np.ndarray]  # view -> days x zones x 3: 7-day totals seen that day (this week, 1, 2 weeks back)
    age: np.ndarray  # days x zones: AoI, any data
    age_full: np.ndarray  # days x zones: age of the newest full records
    updated: np.ndarray  # days x zones: data reached the office that day
    held: np.ndarray  # days x zones: cases not at the office in full yet
    never: np.ndarray  # days x zones: the office had never heard from the zone
    rises: pd.DataFrame  # zone, onset, detected_on, delay_days (NaN = missed)
    syncs: int  # sync actions that moved data

    def targets(self) -> np.ndarray:
        # days x zones x weeks: true cases in week h ahead of each day
        totals = rolling7(self.truth)
        days = self.truth.shape[0]
        out = np.full((days, totals.shape[1], self.horizon_weeks), np.nan)
        for week in range(1, self.horizon_weeks + 1):
            out[: days - 7 * week, :, week - 1] = totals[7 * week :]
        return out

    def true_last7(self) -> np.ndarray:
        return rolling7(self.truth)


def simulate(
    world: World,
    setup: str,
    methods: Iterable[str] = ("ar",),
    policy: Policy | None = None,
    budget: int | None = None,
    horizon_weeks: int = 4,
    refit_every: int = 7,
    train_days: int = 112,
) -> Trace:
    methods = list(methods)
    unknown = [name for name in methods if name not in METHODS]
    if unknown:
        raise ValueError(f"Unknown forecasting method(s) {unknown}; expected some of {sorted(METHODS)}")
    if refit_every < 1 or horizon_weeks < 1:
        raise ValueError("refit_every and horizon_weeks must be at least 1")
    env = SyncEnv(world, setup, budget)
    days, zones = env.days, env.n_zones
    last_origin = days - 7 * horizon_weeks - 1
    forecasters = {name: ARForecaster(get_method(name), horizon_weeks, train_days) for name in methods}

    seen = {view: np.zeros((days, zones, 3)) for view in VIEWS}
    age = np.zeros((days, zones), dtype=int)
    age_full = np.zeros((days, zones), dtype=int)
    updated = np.zeros((days, zones), dtype=bool)
    held = np.zeros((days, zones))
    never = np.zeros((days, zones), dtype=bool)
    mean = {name: np.full((days, zones, horizon_weeks), np.nan) for name in methods}
    alpha = {name: np.full((days, zones, horizon_weeks), np.nan) for name in methods}
    ages = {"all": age, "full": age_full}

    zone_index = {zone: index for index, zone in enumerate(env.zones)}
    truth_frame = pd.DataFrame(env.truth, index=world.dates, columns=env.zones)
    open_rises = [
        (zone_index[zone], world.dates.get_loc(onset))
        for zone, onset in rise_onsets(truth_frame)
        if onset <= world.dates[-1] - pd.Timedelta(days=DETECTION_LIMIT_DAYS)
    ]
    rises = []

    for day in range(days):
        env.step(policy.act(env.observe()) if policy is not None else None)
        for view in VIEWS:
            matrix = env.matrix(view)
            seen[view][day] = np.stack([env.window_sum(matrix, day, back) for back in range(3)], axis=1)
        age[day] = day - env.as_of
        age_full[day] = day - env.as_of_full
        updated[day] = env.updated
        held[day] = env.held_cases()
        never[day] = ~env.ever
        open_rises = _check_rises(open_rises, env.known, day, rises)

        if day > last_origin:
            continue
        for name, forecaster in forecasters.items():
            view = forecaster.method.view
            if day % refit_every == 0:
                forecaster.fit(day, env.matrix(view), env.complete_until(view), seen[view], ages[view])
            mean[name][day], alpha[name][day] = forecaster.predict(seen[view][day], ages[view][day])

    rises_table = pd.DataFrame(
        [(env.zones[zone], world.dates[onset], world.dates[found] if found is not None else pd.NaT, delay) for zone, onset, found, delay in rises],
        columns=["zone", "onset", "detected_on", "delay_days"],
    )
    return Trace(
        zones=env.zones,
        dates=world.dates,
        horizon_weeks=horizon_weeks,
        truth=env.truth,
        origins=np.arange(max(last_origin + 1, 0)),
        mean=mean,
        alpha=alpha,
        seen=seen,
        age=age,
        age_full=age_full,
        updated=updated,
        held=held,
        never=never,
        rises=rises_table,
        syncs=env.syncs,
    )


def _check_rises(open_rises: list[tuple[int, int]], known: np.ndarray, day: int, closed: list) -> list[tuple[int, int]]:
    # A rise is detected on the first day the office's own data shows a rise (the
    # same rule as for the truth) on any day from its onset on. Unseen after
    # DETECTION_LIMIT_DAYS it is missed.
    still_open = []
    for zone, onset in open_rises:
        if onset > day:
            still_open.append((zone, onset))
            continue
        totals = rolling7(known[: day + 1, zone : zone + 1])[:, 0]
        previous = np.concatenate([np.zeros(7), totals[:-7]])[: totals.size]
        flags = (totals >= RISE_MIN_CASES) & (totals >= RISE_FACTOR * previous)
        if flags[onset : day + 1].any():
            closed.append((zone, onset, day, float(day - onset)))
        elif day - onset >= DETECTION_LIMIT_DAYS:
            closed.append((zone, onset, None, float("nan")))
        else:
            still_open.append((zone, onset))
    return still_open


def forecast_rows(trace: Trace, method: str) -> pd.DataFrame:
    # One row per origin day, zone and week ahead, in the layout the metrics use:
    # y_true, y_pred, alpha_total, true_last7, seen_last7, staleness_days, ...
    origins = trace.origins
    targets = trace.targets()[origins]
    mean, alpha = trace.mean[method][origins], trace.alpha[method][origins]
    never = trace.never[origins]
    days, zones, weeks = targets.shape
    mean = np.where(never[:, :, None], 0.0, mean)
    alpha = np.where(never[:, :, None], 0.0, alpha)
    family = np.where(never, "never_synced", "ar_negbin")
    frame = pd.DataFrame(
        {
            "date": np.repeat(trace.dates[origins], zones * weeks),
            "zone": np.tile(np.repeat(np.array(trace.zones, dtype=object), weeks), days),
            "week": np.tile(np.arange(1, weeks + 1), days * zones),
            "y_pred": mean.reshape(-1),
            "alpha_total": alpha.reshape(-1),
            "family": np.repeat(family.reshape(-1), weeks),
            "y_true": targets.reshape(-1).astype(int),
            "true_last7": np.repeat(trace.true_last7()[origins].reshape(-1), weeks).astype(int),
            "seen_last7": np.repeat(trace.seen["all"][origins, :, 0].reshape(-1), weeks).astype(int),
            "staleness_days": np.repeat(trace.age[origins].reshape(-1), weeks),
            "unsynced_cases": np.repeat(trace.held[origins].reshape(-1), weeks).astype(int),
            "updated": np.repeat(trace.updated[origins].reshape(-1), weeks),
        }
    )
    return frame


def benchmark_rows(trace: Trace, which: str, view: str = "all") -> pd.DataFrame:
    # The two deliberately simple benchmarks, in the same layout:
    # persistence ("next week looks like the last 7 days we were sent") and always_zero
    rows = forecast_rows(trace, next(iter(trace.mean)))
    if which == "always_zero":
        return rows.assign(y_pred=0.0, alpha_total=0.0, family="always_zero")
    if which == "persistence":
        last7 = trace.seen[view][trace.origins, :, 0]
        return rows.assign(y_pred=np.repeat(last7.reshape(-1), trace.horizon_weeks), alpha_total=0.0, family="persistence")
    raise ValueError(f"Unknown benchmark {which!r}")


def trace_scores(trace: Trace, methods: Iterable[str]) -> dict[str, float]:
    # Headline numbers for one run: data age over the scored days, detection of
    # rises, and each forecaster's 1-week-ahead MAE, WIS and false declines (plus
    # its WIS 4 weeks ahead).
    ages = trace.age[trace.origins]
    scores: dict[str, float] = {
        "aoi_mean": float(ages.mean()),
        "aoi_p90": float(np.quantile(ages, 0.9)),
        "syncs": float(trace.syncs),
        **detection_summary(trace.rises),
    }
    for method in methods:
        rows = forecast_rows(trace, method)
        week1 = rows[rows["week"] == 1]
        last = rows[rows["week"] == trace.horizon_weeks]
        scores[f"mae_{method}"] = mae(week1["y_true"], week1["y_pred"])
        scores[f"wis_{method}"] = float(wis_scores(week1).mean())
        scores[f"wis_week{trace.horizon_weeks}_{method}"] = float(wis_scores(last).mean())
        scores[f"false_decline_rate_{method}"] = false_decline_rate(week1)
    return scores

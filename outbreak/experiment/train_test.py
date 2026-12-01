# What this file is for -------------------------------------------------------
# Split the outbreak in time, train the negative binomial forecaster on the data
# that actually REACHED the central office under one network topology, then test
# it on weeks it has never seen.
#
# Pipeline steps 3-5 (sync -> forecast -> score). A SUPPORTING experiment for
# RQ1 (not RQ2): does the way data travels change how well a forecaster trained
# on one period does on a later period it never saw? RQ2 itself is in
# outbreak/experiment/corrections.py. This experiment still uses the simple
# flat-rate forecaster in outbreak/forecast/negbin.py as a fixed reference.
#
# The important idea: the forecaster never sees the true counts. It only sees
# what arrived. If the network is bad, the forecaster is training on a late and
# patchy picture, and the scores should show that.
#
# Jargon, once:
#   train / test = fit the model on the EARLY part of the outbreak, then score it
#       on the LATER part, which it has never seen. If a model only looks good on
#       the part it was fitted on, it has memorised rather than learned.
#   origin = a day we stand on to make a forecast.
#   horizon = how far ahead we forecast, here 1 to 4 weeks.
#   data age = how old the newest data at the office is, in days (also "AoI").

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from outbreak.forecast.negbin import NegBinForecaster
from outbreak.metrics import crps_scores, mae, wis_scores
from outbreak.scenario import Scenario
from outbreak.sim.network import CentralStore
from outbreak.sim.world import TOPOLOGIES, prepare_run

# The four forecasters we compare. The two benchmarks are deliberately dumb: if
# the negative binomial cannot beat them, it is not earning its keep.
MODELS = (
    "negbin_frozen",  # fitted once at the end of training, then never touched
    "negbin_rolling",  # refitted on the recent window before every forecast
    "persistence",  # "next week looks like the last week we were sent"
    "always_zero",  # "no cases at all"
)

# What a zone the office has never heard from is given: a flat prediction of zero.
NEVER_SYNCED = {"family": "never_synced", "mean": 0.0, "alpha_daily": 0.0, "alpha_total": 0.0}


# Settings for one train/test run: one topology, one scenario, one seed.
@dataclass(frozen=True)
class SplitConfig:
    scenario: Scenario
    topology: str  # one of TOPOLOGIES
    seed: int = 0
    train_fraction: float = 0.7  # share of the calendar used for training
    window_days: int = 28  # how many recent days each zone is fitted on
    horizon_weeks: int = 4  # forecast 1 to this many weeks ahead

    def __post_init__(self) -> None:
        if self.topology not in TOPOLOGIES:
            raise ValueError(f"Unknown topology {self.topology!r}; expected one of {sorted(TOPOLOGIES)}")
        if not 0.0 < self.train_fraction < 1.0:
            raise ValueError("train_fraction must be between 0 and 1")
        if self.window_days < 1 or self.horizon_weeks < 1:
            raise ValueError("window_days and horizon_weeks must be at least 1")


# Everything one train/test run produces.
@dataclass(frozen=True)
class SplitResult:
    train_end: pd.Timestamp  # last day of the training period
    periods: pd.DataFrame  # one row per split: dates, cases, origins, data age
    forecasts: pd.DataFrame  # one row per split, model, origin, zone and week
    scores: pd.DataFrame  # one row per split, model and week


# Pick the last day of the training period by splitting the CALENDAR in time
# order. We split on time, never at random: shuffling days would let the model
# learn from the future, which it would never be able to do in real life.
def train_end_date(dates: pd.DatetimeIndex, train_fraction: float) -> pd.Timestamp:
    return dates[max(int(len(dates) * train_fraction), 1) - 1]


# Run the whole thing for one topology, one scenario and one seed.
def run_split(config: SplitConfig) -> SplitResult:
    world = prepare_run(config.scenario, config.topology, config.seed)
    dates = world.dates
    train_end = train_end_date(dates, config.train_fraction)

    # The true totals we score against: for each origin, the real number of cases
    # in week 1, week 2, ... ahead. Truth is used for SCORING ONLY, never for fitting.
    targets = {
        week: world.truth.rolling(7).sum().shift(-7 * week)
        for week in range(1, config.horizon_weeks + 1)
    }
    # We can only score an origin if all of its weeks fit inside the calendar.
    last_origin_index = len(dates) - 7 * config.horizon_weeks - 1
    if last_origin_index < 1:
        raise ValueError("The data is too short for this many weeks ahead")

    store = CentralStore(world.zones, dates[0])
    rolling = NegBinForecaster(config.window_days)
    frozen = NegBinForecaster(config.window_days)
    frozen_prediction: dict[str, dict] | None = None

    rows = []
    ages = []
    for day, date in enumerate(dates):
        # 1. Clinics hand today's (already late) reports to their zone.
        for node in world.nodes:
            node.receive(date, int(world.reported.at[date, node.zone]))

        # 2. The topology moves whatever it can toward the central office.
        world.design.step(date, world.nodes, store, world.schedule)

        # 3. Freeze a copy of the model on the LAST DAY OF TRAINING. From here on
        #    it is never updated, so anything it gets right on the test period is
        #    real generalisation, not luck from fresh data.
        if date == train_end:
            frozen.fit(store.history())
            frozen_prediction = frozen.predict(7).set_index("zone").to_dict("index")

        split = _which_split(date, train_end, config.horizon_weeks)
        ages.append({
            "split": split,
            "date": date,
            "data_age_days": float(np.mean([store.staleness(zone, date) for zone in world.zones])),
        })
        if split is None or day > last_origin_index:
            continue

        # 4. Refit the rolling model on the recent window of ARRIVED data only.
        history = store.history()
        rolling.fit(history)
        rolling_prediction = rolling.predict(7).set_index("zone").to_dict("index")
        # What the office currently believes the last 7 days looked like.
        seen_last7 = _seen_last7(history, date, world.zones)

        for zone in world.zones:
            shared = {
                "scenario": config.scenario.name,
                "topology": config.topology,
                "seed": config.seed,
                "split": split,
                "date": date,
                "zone": zone,
                "data_age_days": store.staleness(zone, date),
            }
            predictions = {
                "negbin_rolling": _as_columns(rolling_prediction.get(zone, NEVER_SYNCED)),
                "persistence": {"y_pred": float(seen_last7[zone]), "family": "persistence", "alpha_daily": 0.0, "alpha_total": 0.0},
                "always_zero": {"y_pred": 0.0, "family": "always_zero", "alpha_daily": 0.0, "alpha_total": 0.0},
            }
            # The frozen model is fitted AT the end of training, so scoring it on
            # training origins would let it use data from after those origins.
            # It therefore appears in the test split only.
            if split == "test" and frozen_prediction is not None:
                predictions["negbin_frozen"] = _as_columns(frozen_prediction.get(zone, NEVER_SYNCED))

            for week, target in targets.items():
                truth_value = int(target.at[date, zone])
                for model, prediction in predictions.items():
                    rows.append({**shared, "model": model, "week": week, "y_true": truth_value, **prediction})

    forecasts = pd.DataFrame(rows)
    return SplitResult(
        train_end=train_end,
        periods=_describe_periods(forecasts, world.truth, pd.DataFrame(ages), train_end),
        forecasts=forecasts,
        scores=score_forecasts(forecasts),
    )


# Which side of the split does this origin belong to?
# A training origin must have ALL of its weeks finish on or before the last day
# of training, and a test origin must start on or after it. Origins in between
# would straddle the boundary, so we drop them. That gap is what stops any
# training target from containing a day the test period also uses.
def _which_split(date: pd.Timestamp, train_end: pd.Timestamp, horizon_weeks: int) -> str | None:
    if date + pd.Timedelta(days=7 * horizon_weeks) <= train_end:
        return "train"
    if date >= train_end:
        return "test"
    return None


# Turn one zone's fitted distribution into result columns.
def _as_columns(prediction: dict) -> dict:
    return {
        "y_pred": prediction["mean"],
        "family": prediction["family"],
        "alpha_daily": prediction["alpha_daily"],
        "alpha_total": prediction["alpha_total"],
    }


# The last 7 days of cases AS THE OFFICE SEES THEM, per zone. Missing days count
# as zero, which is exactly the mistake stale data causes in real life.
def _seen_last7(history: pd.DataFrame, date: pd.Timestamp, zones: list[str]) -> pd.Series:
    if history.empty:
        return pd.Series(0.0, index=zones)
    recent = history[history["date"] > date - pd.Timedelta(days=7)]
    return recent.groupby("zone")["cases"].sum().reindex(zones, fill_value=0.0)


# A plain-language summary of each half of the split, so the two can be compared.
def _describe_periods(
    forecasts: pd.DataFrame, truth: pd.DataFrame, ages: pd.DataFrame, train_end: pd.Timestamp
) -> pd.DataFrame:
    rows = []
    for split in ("train", "test"):
        in_split = ages[ages["split"] == split]
        # One model, one week: enough to count origins and look at the targets.
        targets = forecasts[
            (forecasts["split"] == split) & (forecasts["model"] == "always_zero") & (forecasts["week"] == 1)
        ]
        if in_split.empty:
            continue
        days = in_split["date"]
        rows.append(
            {
                "split": split,
                "first_day": days.min().date(),
                "last_day": days.max().date(),
                "days": int(days.nunique()),
                "true_cases": int(truth.loc[days.min(): days.max()].to_numpy().sum()),
                "origins": int(targets["date"].nunique()),
                "mean_data_age": float(in_split["data_age_days"].mean()),
                # How many targets are just zero. A high share means "predict zero"
                # is a strong benchmark, so small score gaps are not impressive.
                "zero_target_share": float((targets["y_true"] == 0).mean()) if len(targets) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# Score every split, model and week. Lower is better for all three scores.
#   MAE  = average size of the miss, in cases.
#   WIS  = also punishes a forecast for being over-confident or vague.
#   CRPS = same idea as WIS, worked out exactly rather than from quantiles.
#
# It also adds a SKILL SCORE. Raw scores cannot be compared between the training
# and test periods, because the training period has far more cases in it and is
# simply a harder thing to predict. The skill score fixes that by asking "how
# much better than always predicting zero is this, on the very same days?":
#
#     skill = 1 - (this model's score / the always_zero score)
#
# 0 means no better than predicting zero, 1 would be perfect, below 0 is worse
# than predicting zero. This number IS comparable across the two periods.
def score_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, model, week), group in forecasts.groupby(["split", "model", "week"]):
        rows.append(
            {
                "scenario": group["scenario"].iloc[0],
                "topology": group["topology"].iloc[0],
                "seed": group["seed"].iloc[0],
                "split": split,
                "model": model,
                "week": int(week),
                "mae": mae(group["y_true"], group["y_pred"]),
                "wis": float(wis_scores(group).mean()),
                "crps": float(crps_scores(group).mean()),
                "mean_data_age": float(group["data_age_days"].mean()),
                "rows": int(len(group)),
            }
        )
    scores = pd.DataFrame(rows)
    return add_skill(scores).sort_values(["split", "week", "wis"], ascending=[False, True, True], ignore_index=True)


# Compare every topology against one reference topology, SEED BY SEED.
#
# This is the right way round for comparing topologies. Every topology runs on the same seeds, so
# seed 3 means the same outages whichever topology we look at. Lining the seeds
# up and taking the difference cancels out "seed 3 was simply a bad week", which
# would otherwise swamp the much smaller effect of the topology itself.
#
# `scores` must be the per-run score table, with one row per seed and topology.
# Returns the mean difference, the 95% interval half-width, and whether the
# difference is bigger than that interval (so: bigger than the noise).
def paired_vs(scores: pd.DataFrame, reference: str = "ideal", column: str = "wis") -> pd.DataFrame:
    lined_up = scores.pivot_table(index="seed", columns="topology", values=column)
    if reference not in lined_up.columns:
        raise ValueError(f"Reference topology {reference!r} was not run")
    rows = []
    for topology in lined_up.columns:
        if topology == reference:
            continue
        difference = (lined_up[topology] - lined_up[reference]).dropna().to_numpy()
        half_width = float("nan")
        if difference.size > 1:
            half_width = float(
                stats.t.ppf(0.975, difference.size - 1) * difference.std(ddof=1) / np.sqrt(difference.size)
            )
        mean_difference = float(difference.mean()) if difference.size else float("nan")
        rows.append(
            {
                "topology": topology,
                "vs": reference,
                "seeds": int(difference.size),
                f"{column}_difference": mean_difference,
                "ci95": half_width,
                # True when the gap is larger than the noise around it.
                "beyond_noise": bool(abs(mean_difference) > half_width) if half_width == half_width else False,
            }
        )
    return pd.DataFrame(rows)


# Add wis_skill and mae_skill, measured against always_zero on the same days.
def add_skill(scores: pd.DataFrame) -> pd.DataFrame:
    scores = scores.copy()
    for column in ("wis", "mae"):
        # The always_zero score for each split and week, lined up against every row.
        zero = scores[scores["model"] == "always_zero"].set_index(["split", "week"])[column]
        baseline = pd.MultiIndex.from_frame(scores[["split", "week"]]).map(zero)
        with np.errstate(divide="ignore", invalid="ignore"):
            scores[f"{column}_skill"] = 1.0 - scores[column].to_numpy() / np.asarray(baseline, dtype=float)
    return scores

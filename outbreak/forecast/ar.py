# What this file is for -------------------------------------------------------
# The negative binomial AUTOREGRESSIVE forecaster from the proposal, and the
# ways of correcting stale data that RQ2 compares it with.
#
# Pipeline step 4 (forecast).
#
# The model, one per week ahead (h = 1..4), pooled over all zones:
#
#   cases in week h ahead ~ NegBin(mean mu, extra spread alpha)
#   mu = nu + phi1 x (cases last week) + phi2 x (cases the week before)
#
# with every coefficient >= 0. This is the endemic-epidemic negative binomial
# autoregression used in infectious disease surveillance (Held, Hohle and
# Hofmann 2005; the hhh4 model in the R package "surveillance"): nu is the
# background rate and phi carries cases forward. "Autoregressive" = it predicts
# from the recent weeks, so unlike the old flat rate it can follow an outbreak
# that is growing or shrinking. Because mu is LINEAR in past counts, a surge
# cannot make it explode the way a log-linear model does.
#
# The STALENESS-AWARE version (RQ2) also gets a = log(1 + data age in days):
#   mu = nu + delta a + (phi1 + gamma1 a) x last week + (phi2 + gamma2 a) x week before
# so it can learn "when this zone's data is old, its recent counts are too low,
# so expect more". It is trained on what the office actually saw at each past
# day (the "vintage"), together with how old that data was.
#
# The existing ways of correcting stale data it is compared with (from [7]):
#   no_correction = fit on the series as it stands, use the raw recent counts
#   drop_recent   = leave out the most recent week, forecast from the weeks before
#   nowcast       = scale the recent counts up by how incomplete such counts
#                   turned out to be over the past few weeks
#   sms_fill      = fill the recent counts with SMS estimates until full data arrives
#   vintage       = trained like the staleness-aware model but WITHOUT the age;
#                   it shows whether the age itself is what helps
#
# Jargon, once:
#   view = which data a method may use: "full" (full records only) or "all"
#          (full records + SMS estimates).
#   complete training = features and targets both come from the series as the
#          office knows it now, restricted to days it already has in full.
#   vintage training = features as they looked ON THE DAY (incomplete, stale),
#          targets as known now. Only this lets a model learn what staleness does.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

# Below this alpha the negative binomial is a Poisson for all practical purposes.
MIN_ALPHA = 1e-3


@dataclass(frozen=True)
class Method:
    name: str
    view: str  # "full" or "all"
    training: str  # "complete" or "vintage"
    lag_weeks: int = 0  # 1 = leave out the most recent week
    use_age: bool = False  # give the model the data age
    nowcast: bool = False  # scale recent counts up by their past completeness
    description: str = ""


# Every forecasting method: name -> (view, training, lag_weeks, use_age, nowcast, description)
METHODS = {
    "ar": ("all", "complete", 0, False, False, "AR negative binomial on everything that arrived (RQ1, RQ3)"),
    "no_correction": ("full", "complete", 0, False, False, "raw full records, no correction"),
    "drop_recent": ("full", "complete", 1, False, False, "leave out the most recent week"),
    "nowcast": ("full", "complete", 0, False, True, "rescale recent counts by past completeness"),
    "sms_fill": ("all", "complete", 0, False, False, "fill recent counts with SMS estimates"),
    "vintage": ("full", "vintage", 0, False, False, "trained on data as seen at the time, no age (ablation)"),
    "staleness": ("full", "vintage", 0, True, False, "staleness-aware: knows each zone's data age"),
    "staleness_sms": ("all", "vintage", 0, True, False, "staleness-aware, with SMS estimates"),
}


def get_method(name: str) -> Method:
    if name not in METHODS:
        raise ValueError(f"Unknown forecasting method {name!r}; expected one of {sorted(METHODS)}")
    view, training, lag_weeks, use_age, nowcast, description = METHODS[name]
    return Method(name, view, training, lag_weeks, use_age, nowcast, description)


@dataclass(frozen=True)
class NegBinFit:
    beta: np.ndarray  # all >= 0
    alpha: float  # 0 means Poisson

    def mean(self, design: np.ndarray) -> np.ndarray:
        return np.maximum(design @ self.beta, MIN_MEAN)


# The smallest mean the model predicts; keeps the likelihood finite.
MIN_MEAN = 1e-3


# The model's inputs. w_recent / w_before are 7-day totals; age is in days.
#   columns: 1, w_recent, w_before [, a, a x w_recent, a x w_before], a = log(1 + age)
def design_matrix(w_recent: np.ndarray, w_before: np.ndarray, age: np.ndarray | None = None) -> np.ndarray:
    recent, before = np.asarray(w_recent, float), np.asarray(w_before, float)
    columns = [np.ones_like(recent), recent, before]
    if age is not None:
        a = np.log1p(np.asarray(age, float))
        columns += [a, a * recent, a * before]
    return np.column_stack(columns)


# Fit the negative binomial (NB2: variance = mu + alpha mu^2) autoregression with
# an identity link and coefficients >= 0, by Fisher scoring: each step is a
# weighted non-negative least squares fit (weights 1 / variance), alternated with
# a maximum likelihood step for alpha. Returns None when there is nothing to
# learn (every target is zero).
def fit_negbin(design: np.ndarray, y: np.ndarray) -> NegBinFit | None:
    y = np.asarray(y, float)
    if y.size == 0 or y.sum() == 0:
        return None
    beta = np.zeros(design.shape[1])
    beta[0] = y.mean()
    alpha = 0.0
    for _ in range(4):
        for _ in range(30):
            mu = np.maximum(design @ beta, MIN_MEAN)
            root = np.sqrt(1.0 / (mu + alpha * mu**2))
            new, _ = optimize.nnls(design * root[:, None], y * root, maxiter=50 * design.shape[1])
            done = np.max(np.abs(new - beta)) < 1e-6 * (1.0 + np.max(np.abs(beta)))
            beta = new
            if done:
                break
        alpha = _alpha_ml(y, np.maximum(design @ beta, MIN_MEAN))
    return NegBinFit(beta, alpha if alpha >= MIN_ALPHA else 0.0)


def _alpha_ml(y: np.ndarray, mu: np.ndarray) -> float:
    # Maximum likelihood alpha for fixed means, searched on a log scale
    def negative_loglik(log_alpha: float) -> float:
        size = np.exp(-log_alpha)
        return -float(
            np.sum(
                special.gammaln(y + size)
                - special.gammaln(size)
                + size * np.log(size / (size + mu))
                + y * np.log(mu / (size + mu))
            )
        )

    result = optimize.minimize_scalar(negative_loglik, bounds=(-9.0, 4.0), method="bounded", options={"xatol": 1e-3})
    return float(np.exp(result.x))


# 7-day totals ending on each day: out[d] = sum of matrix[d-6..d].
def rolling7(matrix: np.ndarray) -> np.ndarray:
    cumulative = np.vstack([np.zeros((1, matrix.shape[1])), np.cumsum(matrix, axis=0)])
    days = np.arange(matrix.shape[0])
    return cumulative[days + 1] - cumulative[np.maximum(days - 6, 0)]


def lagged(totals: np.ndarray, days: np.ndarray, weeks_back: int) -> np.ndarray:
    # totals[days - 7 * weeks_back], zero before the data starts
    index = days - 7 * weeks_back
    out = np.zeros((len(days), totals.shape[1]))
    ok = index >= 0
    out[ok] = totals[index[ok]]
    return out


class ARForecaster:
    # One method, fitted to every week ahead. Call fit() on refit days and
    # predict() on every day; until the first successful fit it falls back to
    # persistence ("next week looks like the last week we were sent").

    def __init__(self, method: Method, horizon_weeks: int, train_days: int = 112, min_rows: int = 40) -> None:
        self.method = method
        self.horizon_weeks = horizon_weeks
        self.train_days = train_days
        self.min_rows = min_rows
        self.fits: dict[int, NegBinFit | None] = {}
        self.completeness = (None, None)  # nowcast scale factors for last week and the week before

    # `current` is the office's daily counts in this method's view (days x zones),
    # complete_until the first day each zone has no data for, vintage the 7-day
    # totals as seen on each past day (days x zones x 3: this week, 1 and 2 weeks
    # back) and vintage_age the data age seen on each past day.
    def fit(
        self,
        day: int,
        current: np.ndarray,
        complete_until: np.ndarray,
        vintage: np.ndarray,
        vintage_age: np.ndarray,
    ) -> None:
        method = self.method
        # Never look past today, whatever the caller says is complete
        complete_until = np.minimum(complete_until, day + 1)
        totals = rolling7(current[: day + 1])
        origins = np.arange(max(day - self.train_days, 0), day + 1)
        for week in range(1, self.horizon_weeks + 1):
            target_day = origins + 7 * week
            # A target counts only if every one of its days is already known
            usable = target_day[:, None] <= complete_until[None, :] - 1
            if not usable.any():
                self.fits[week] = None
                continue
            rows, zones = np.nonzero(usable)
            y = totals[target_day[rows], zones]
            if method.training == "vintage":
                seen = vintage[origins[rows], zones]  # (rows, 3)
                w = [seen[:, 0], seen[:, 1], seen[:, 2]]
                age = vintage_age[origins[rows], zones] if method.use_age else None
            else:
                w = [lagged(totals, origins, back)[rows, zones] for back in range(3)]
                age = None
            design = design_matrix(w[method.lag_weeks], w[method.lag_weeks + 1], age)
            self.fits[week] = fit_negbin(design, y) if len(y) >= self.min_rows else None
        if method.nowcast:
            self.completeness = tuple(
                _completeness(totals, complete_until, vintage, day, back) for back in (0, 1)
            )

    # Predict every zone, every week ahead, from today's view. Returns (mean,
    # alpha), each zones x weeks.
    def predict(self, today: np.ndarray, today_age: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # today: 7-day totals as seen now, zones x 3 (this week, 1 and 2 weeks back)
        method = self.method
        w = [today[:, 0].astype(float), today[:, 1].astype(float), today[:, 2].astype(float)]
        if method.nowcast and self.completeness[0] is not None:
            w[0] = w[0] / self.completeness[0]
            w[1] = w[1] / self.completeness[1]
        design = design_matrix(w[method.lag_weeks], w[method.lag_weeks + 1], today_age if method.use_age else None)
        zones = today.shape[0]
        mean = np.empty((zones, self.horizon_weeks))
        alpha = np.zeros((zones, self.horizon_weeks))
        for week in range(1, self.horizon_weeks + 1):
            fit = self.fits.get(week)
            if fit is None:
                mean[:, week - 1] = w[method.lag_weeks]  # persistence until there is something to learn from
            else:
                mean[:, week - 1] = fit.mean(design)
                alpha[:, week - 1] = fit.alpha
        return mean, alpha


def _completeness(
    totals: np.ndarray, complete_until: np.ndarray, vintage: np.ndarray, day: int, back: int, lookback: int = 56, prior: float = 10.0
) -> np.ndarray:
    # How much of a week's cases the office had at the time, per zone: what it saw
    # back then divided by what it knows now, over the past `lookback` days whose
    # weeks are now complete. Zones with few cases lean on the all-zone ratio.
    origins = np.arange(max(day - lookback, 7 * back), day + 1)
    week_end = origins - 7 * back
    complete = week_end[:, None] <= complete_until[None, :] - 1
    seen = np.where(complete, vintage[origins, :, back], 0.0).sum(axis=0)
    known = np.where(complete, totals[week_end], 0.0).sum(axis=0)
    pooled = seen.sum() / known.sum() if known.sum() > 0 else 1.0
    per_zone = (seen + prior * pooled) / (known + prior)
    return np.clip(per_zone, 0.1, 1.0)

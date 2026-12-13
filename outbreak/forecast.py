"""Negative binomial autoregressive forecaster and the stale-data corrections.

For each week ahead, pooled over zones, with every coefficient >= 0:

    mu = nu + phi1 * last_week + phi2 * week_before

This is the endemic-epidemic model of Held et al. (2005). The staleness-aware
version lets nu, phi1 and phi2 vary with a = log(1 + data age in days).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

from outbreak.config import ForecastConfig
from outbreak.data import rolling7

MIN_ALPHA = 1e-3  # below this the negative binomial is a Poisson in practice
MIN_MEAN = 1e-3  # keeps the likelihood finite
NOWCAST_LOOKBACK_DAYS = 56
NOWCAST_PRIOR_CASES = 10.0


@dataclass(frozen=True)
class Method:
    """How a forecaster treats stale data.

    view: "full" uses full records only, "all" adds SMS estimates.
    vintage: train on counts as the office saw them on each past day, not as known now.
    """

    view: str
    vintage: bool = False
    lag_weeks: int = 0  # 1 leaves out the most recent week
    use_age: bool = False
    nowcast: bool = False


METHODS = {
    "ar": Method(view="all"),
    "no_correction": Method(view="full"),
    "drop_recent": Method(view="full", lag_weeks=1),
    "nowcast": Method(view="full", nowcast=True),
    "sms_fill": Method(view="all"),
    "vintage": Method(view="full", vintage=True),
    "staleness": Method(view="full", vintage=True, use_age=True),
    "staleness_sms": Method(view="all", vintage=True, use_age=True),
}


@dataclass(frozen=True)
class NegBinFit:
    beta: np.ndarray
    alpha: float  # 0 means Poisson

    def mean(self, design: np.ndarray) -> np.ndarray:
        return np.maximum(design @ self.beta, MIN_MEAN)


def design_matrix(
    last_week: np.ndarray, week_before: np.ndarray, age: np.ndarray | None = None
) -> np.ndarray:
    """Model inputs; `age` in days adds the staleness terms."""
    recent, before = np.asarray(last_week, float), np.asarray(week_before, float)
    columns = [np.ones_like(recent), recent, before]
    if age is not None:
        a = np.log1p(np.asarray(age, float))
        columns += [a, a * recent, a * before]
    return np.column_stack(columns)


def fit_negbin(design: np.ndarray, y: np.ndarray) -> NegBinFit | None:
    """Fit variance mu + alpha mu^2 with an identity link; None when every target is zero.

    Alternates weighted non-negative least squares for the coefficients with a
    maximum likelihood step for alpha.
    """
    y = np.asarray(y, float)
    if y.sum() == 0:
        return None
    beta = np.zeros(design.shape[1])
    beta[0] = y.mean()
    alpha = 0.0
    for _ in range(4):
        for _ in range(30):
            mu = np.maximum(design @ beta, MIN_MEAN)
            root = np.sqrt(1.0 / (mu + alpha * mu**2))
            new, _ = optimize.nnls(
                design * root[:, None], y * root, maxiter=50 * design.shape[1]
            )
            converged = np.max(np.abs(new - beta)) < 1e-6 * (1.0 + np.max(np.abs(beta)))
            beta = new
            if converged:
                break
        alpha = _fit_alpha(y, np.maximum(design @ beta, MIN_MEAN))
    return NegBinFit(beta, alpha if alpha >= MIN_ALPHA else 0.0)


def _fit_alpha(y: np.ndarray, mu: np.ndarray) -> float:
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

    result = optimize.minimize_scalar(
        negative_loglik, bounds=(-9.0, 4.0), method="bounded", options={"xatol": 1e-3}
    )
    return float(np.exp(result.x))


class ARForecaster:
    """One method fitted to each week ahead in `weeks` (default: every week up to the horizon).

    Until a fit succeeds it predicts that the last week it uses repeats. Weeks left
    out are never fitted and predict NaN; each week's fit is independent of the others.
    """

    def __init__(
        self, method: Method, config: ForecastConfig, weeks: Sequence[int] | None = None
    ) -> None:
        self.method = method
        self.config = config
        self.weeks = list(
            range(1, config.horizon_weeks + 1) if weeks is None else weeks
        )
        if not set(self.weeks) <= set(range(1, config.horizon_weeks + 1)):
            raise ValueError("every week to fit must be within the forecast horizon")
        self.fits: dict[int, NegBinFit | None] = {}
        self.completeness: tuple[np.ndarray, np.ndarray] | None = None

    def fit(
        self,
        day: int,
        current: np.ndarray,
        complete_until: np.ndarray,
        vintage: np.ndarray,
        vintage_age: np.ndarray,
    ) -> None:
        """Refit on what the office holds on `day`.

        current: daily counts as held now, days x zones.
        complete_until: first day without data, per zone.
        vintage: 7-day totals as seen on each past day, days x zones x (this week, 1 and 2 weeks back).
        vintage_age: data age on each past day, days x zones.
        """
        complete_until = np.minimum(complete_until, day + 1)
        totals = rolling7(current[: day + 1])
        origins = np.arange(max(day - self.config.train_days, 0), day + 1)
        for week in self.weeks:
            target_days = origins + 7 * week
            # Train only on weeks whose every day has arrived
            rows, zones = np.nonzero(target_days[:, None] < complete_until[None, :])
            if len(rows) < self.config.min_rows:
                self.fits[week] = None
                continue
            if self.method.vintage:
                weeks = vintage[origins[rows], zones]
            else:
                weeks = np.stack(
                    [_lagged(totals, origins, back)[rows, zones] for back in range(3)],
                    axis=1,
                )
            age = vintage_age[origins[rows], zones]
            self.fits[week] = fit_negbin(
                self._design(weeks, age), totals[target_days[rows], zones]
            )
        if self.method.nowcast:
            self.completeness = (
                _completeness(totals, complete_until, vintage, day, 0),
                _completeness(totals, complete_until, vintage, day, 1),
            )

    def predict(
        self, today: np.ndarray, today_age: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mean and alpha per zone and week ahead, from today's 7-day totals (zones x 3)."""
        weeks = today.astype(float)
        if self.completeness is not None:
            weeks = weeks.copy()
            weeks[:, 0] /= self.completeness[0]
            weeks[:, 1] /= self.completeness[1]
        design = self._design(weeks, today_age)
        shape = (today.shape[0], self.config.horizon_weeks)
        mean, alpha = np.full(shape, np.nan), np.zeros(shape)
        for week in self.weeks:
            fit = self.fits.get(week)
            if fit is None:
                mean[:, week - 1] = weeks[:, self.method.lag_weeks]
            else:
                mean[:, week - 1] = fit.mean(design)
                alpha[:, week - 1] = fit.alpha
        return mean, alpha

    def _design(self, weeks: np.ndarray, age: np.ndarray) -> np.ndarray:
        lag = self.method.lag_weeks
        return design_matrix(
            weeks[:, lag], weeks[:, lag + 1], age if self.method.use_age else None
        )


def _lagged(totals: np.ndarray, days: np.ndarray, weeks_back: int) -> np.ndarray:
    index = days - 7 * weeks_back
    out = np.zeros((len(days), totals.shape[1]))
    out[index >= 0] = totals[index[index >= 0]]
    return out


def _completeness(
    totals: np.ndarray,
    complete_until: np.ndarray,
    vintage: np.ndarray,
    day: int,
    weeks_back: int,
) -> np.ndarray:
    """Share of a week's cases the office had at the time, per zone, over recent complete weeks."""
    origins = np.arange(max(day - NOWCAST_LOOKBACK_DAYS, 7 * weeks_back), day + 1)
    week_end = origins - 7 * weeks_back
    complete = week_end[:, None] < complete_until[None, :]
    seen = np.where(complete, vintage[origins, :, weeks_back], 0.0).sum(axis=0)
    known = np.where(complete, totals[week_end], 0.0).sum(axis=0)
    pooled = seen.sum() / known.sum() if known.sum() > 0 else 1.0
    # Zones with few cases lean on the ratio pooled over all zones
    per_zone = (seen + NOWCAST_PRIOR_CASES * pooled) / (known + NOWCAST_PRIOR_CASES)
    return np.clip(per_zone, 0.1, 1.0)

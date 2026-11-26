# What this file is for -------------------------------------------------------
# The forecaster. For each zone it fits a negative binomial model to the recent
# daily case counts, then predicts how many cases the next few days will bring.
#
# Pipeline step 4 (forecast).
#
# Jargon, once:
#   negative binomial = a count model that allows BURSTY data. A Poisson model
#       says "variance equals the mean". Outbreak counts jump around far more
#       than that, so the negative binomial adds a spare knob, alpha, for the
#       extra spread. Bigger alpha = burstier.
#   alpha = that extra-spread knob. alpha of 0 means "no extra spread", which is
#       just a Poisson.
#   intercept-only = the model has ONE number per zone, a flat daily rate. It
#       does not look at whether cases are climbing or falling. That makes it a
#       simple, honest baseline, and it means every week ahead gets the SAME
#       prediction. An autoregressive version is still to be built.

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

# Below this value the negative binomial is so close to a Poisson that we just
# use a Poisson. It also keeps us out of a range where the scoring library
# returns NaN (the size of the horizon total, horizon / alpha, reaches ~30,000).
MIN_ALPHA = 1e-3


# One zone's fitted daily count distribution.
@dataclass(frozen=True)
class ZoneFit:
    family: str  # "negbin", "poisson" or "all_zero"
    daily_mean: float  # expected new cases per day
    alpha: float  # extra-spread knob; 0 unless family is "negbin"


class NegBinForecaster:
    # Fits one flat daily rate per zone from that zone's recent days.

    # window_days = how many of the most recent days each zone is fitted on.
    def __init__(self, window_days: int) -> None:
        self.window_days = window_days
        self.fits: dict[str, ZoneFit] = {}

    # Fit every zone. `history` is tidy rows with columns zone, date, cases.
    # Each zone's window ends at ITS OWN last date, not at the overall last date,
    # so a zone whose data is stale is fitted on the days it actually sent.
    def fit(self, history: pd.DataFrame) -> None:
        self.fits = {str(zone): self._fit_zone(group) for zone, group in history.groupby("zone")}

    # Predict the total number of cases over the next `horizon` days.
    # Returns one row per zone: zone, family, mean, alpha_daily, alpha_total.
    # Days are treated as independent, so over `horizon` days the total's mean is
    # horizon * daily_mean and its extra spread shrinks to alpha / horizon.
    def predict(self, horizon: int) -> pd.DataFrame:
        rows = [
            {
                "zone": zone,
                "family": fit.family,
                "mean": horizon * fit.daily_mean,
                "alpha_daily": fit.alpha,
                "alpha_total": fit.alpha / horizon,
            }
            for zone, fit in self.fits.items()
        ]
        return pd.DataFrame(rows, columns=["zone", "family", "mean", "alpha_daily", "alpha_total"])

    # Cut one zone down to its own trailing window, then fit it.
    def _fit_zone(self, group: pd.DataFrame) -> ZoneFit:
        days_back = (group["date"] - group["date"].max()).dt.days.to_numpy()
        in_window = days_back > -self.window_days
        return fit_window(group["cases"].to_numpy()[in_window].astype(float))


# Fit one window of daily counts. Tries negative binomial, falls back to Poisson.
# A window of all zeroes has no sensible fit (both statsmodels fits fail), so it
# is recorded as "predict exactly zero".
def fit_window(counts: np.ndarray) -> ZoneFit:
    if counts.sum() == 0:
        return ZoneFit("all_zero", 0.0, 0.0)

    # An intercept-only model: a column of ones, so the fit is just a flat rate.
    design = np.ones(counts.size)
    with warnings.catch_warnings():
        # statsmodels is chatty about convergence; we check convergence ourselves.
        warnings.simplefilter("ignore")
        fit = _fit_negbin(counts, design)
        if fit is None:
            poisson = sm.GLM(counts, design, family=sm.families.Poisson()).fit()
            fit = ZoneFit("poisson", float(poisson.fittedvalues[0]), 0.0)
    return fit


# Try the negative binomial. Returns None if it failed, did not settle on an
# answer, or came out so close to a Poisson that it is not worth the extra knob.
def _fit_negbin(counts: np.ndarray, design: np.ndarray) -> ZoneFit | None:
    try:
        result = sm.NegativeBinomial(counts, design).fit(disp=0)
    except (ValueError, np.linalg.LinAlgError):
        return None

    intercept, alpha = result.params
    settled = result.mle_retvals["converged"] and np.isfinite(intercept) and np.isfinite(alpha)
    if not settled or alpha < MIN_ALPHA:
        return None
    # The model fits log(rate), so undo the log to get the daily rate back.
    return ZoneFit("negbin", float(np.exp(intercept)), float(alpha))

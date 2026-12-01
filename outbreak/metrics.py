# Forecast scores, data staleness metrics, and outbreak detection metrics.

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import scoringrules as sr
from scipy import stats
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

ZERO_BASELINE = "always_zero"

# A rise: a week with at least RISE_MIN_CASES cases and at least RISE_FACTOR times
# the week before. A zone's next rise counts only RISE_GAP_DAYS after its last one.
RISE_MIN_CASES = 3
RISE_FACTOR = 2.0
RISE_GAP_DAYS = 28
# A rise the central office has not seen within this many days counts as missed
DETECTION_LIMIT_DAYS = 28
# The 7-1-7 target: an outbreak should be detected within 7 days of emergence
TARGET_DETECTION_DAYS = 7
# Central interval levels for the weighted interval score (the COVID-19 Forecast Hub set)
WIS_ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(root_mean_squared_error(y_true, y_pred))


def crps_scores(results: pd.DataFrame) -> np.ndarray:
    # Each row's CRPS against its predictive distribution (lower is better).
    # CRPS is always finite here, so infinity means scoringrules left its numerical
    # range (for example crps_poisson at mean and count of 150 or more) and is an error.
    scores = _score_rows(results, sr.crps_poisson, sr.crps_negbinom)
    if np.isinf(scores).any():
        raise ValueError("CRPS is infinite; counts are outside the range scoringrules can handle")
    return scores


def log_scores(results: pd.DataFrame) -> np.ndarray:
    # Each row's negative log likelihood (lower is better). A positive count under
    # a point mass at zero scores infinity.
    return _score_rows(results, _poisson_nll, _negbin_nll)


def predictive_quantiles(results: pd.DataFrame, probs: np.ndarray) -> np.ndarray:
    # Quantiles of each row's predictive distribution, shape (rows, len(probs)).
    # Negative binomial when alpha_total > 0, otherwise Poisson (a zero mean is a point mass).
    mean = results["y_pred"].to_numpy(dtype=float)[:, None]
    alpha = results["alpha_total"].to_numpy(dtype=float)[:, None]
    is_negbin = alpha[:, 0] > 0
    quantiles = np.empty((mean.shape[0], probs.size))
    size = 1.0 / alpha[is_negbin]
    quantiles[is_negbin] = stats.nbinom.ppf(probs, size, size / (size + mean[is_negbin]))
    quantiles[~is_negbin] = stats.poisson.ppf(probs, mean[~is_negbin])
    return quantiles


def wis_scores(results: pd.DataFrame) -> np.ndarray:
    # Each row's weighted interval score (lower is better), from 23 predictive
    # quantiles with the canonical weights of Bracher et al. (2021), so that it
    # approximates CRPS:
    #   WIS = (0.5 |y - median| + sum_k alpha_k / 2 * IS_k) / (K + 0.5)
    #   IS_k = (upper - lower) + 2 / alpha_k * (distance from y to the interval)
    # Computed here because scoringrules 0.11 adds 0.5 * median instead of 0.5 * |y - median|.
    alphas = np.array(WIS_ALPHAS)
    probs = np.concatenate([alphas / 2, [0.5], 1 - alphas / 2])
    quantiles = predictive_quantiles(results, probs)
    k = alphas.size
    y = results["y_true"].to_numpy(dtype=float)[:, None]
    lower, median, upper = quantiles[:, :k], quantiles[:, k], quantiles[:, k + 1 :]
    interval = (upper - lower) + 2 / alphas * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0))
    return (0.5 * np.abs(y[:, 0] - median) + (alphas / 2 * interval).sum(axis=1)) / (k + 0.5)


def false_decline_rate(results: pd.DataFrame) -> float:
    # Share of truly rising zone-weeks where the forecast points down. Rising: next
    # week's true total (y_true) is above this week's (true_last7) and at least
    # RISE_MIN_CASES. Pointing down: the forecast (y_pred) is below this week's true total.
    rising = (results["y_true"] > results["true_last7"]) & (results["y_true"] >= RISE_MIN_CASES)
    if not rising.any():
        return float("nan")
    return float((results.loc[rising, "y_pred"] < results.loc[rising, "true_last7"]).mean())


def rise_flags(weekly: pd.DataFrame) -> pd.DataFrame:
    # True where a 7-day total is at least RISE_MIN_CASES and at least RISE_FACTOR
    # times the 7-day total one week earlier. `weekly` is date x zone on a daily index.
    previous = weekly.shift(7, fill_value=0)
    return (weekly >= RISE_MIN_CASES) & (weekly >= RISE_FACTOR * previous)


def rise_onsets(daily: pd.DataFrame) -> list[tuple[str, pd.Timestamp]]:
    # (zone, onset day) of every distinct rise in daily counts (date x zone)
    flags = rise_flags(daily.rolling(7, min_periods=1).sum())
    gap = pd.Timedelta(days=RISE_GAP_DAYS)
    onsets = []
    for zone in flags.columns:
        last = None
        for date in flags.index[flags[zone].to_numpy()]:
            if last is None or date - last >= gap:
                onsets.append((zone, date))
                last = date
    return onsets


def detection_summary(rises: pd.DataFrame) -> dict[str, float]:
    # Detection metrics over rises with a delay_days column (NaN when missed)
    delays = rises["delay_days"]
    detected = delays.dropna()
    return {
        "rises": int(len(rises)),
        "detection_delay_mean": float(detected.mean()) if len(detected) else float("nan"),
        "detection_delay_median": float(detected.median()) if len(detected) else float("nan"),
        "detected_within_7_days": float((delays <= TARGET_DETECTION_DAYS).mean()) if len(rises) else float("nan"),
        "missed_rises": int(delays.isna().sum()),
    }


def _poisson_nll(y_true: np.ndarray, mean: np.ndarray) -> np.ndarray:
    # A zero mean is a point mass
    return -stats.poisson.logpmf(y_true, mean)


def _negbin_nll(y_true: np.ndarray, size: np.ndarray, mu: np.ndarray) -> np.ndarray:
    # Uses scipy because scoringrules.logs_negbinom returns infinity at small sizes
    return -stats.nbinom.logpmf(y_true, size, size / (size + mu))


def _score_rows(results: pd.DataFrame, poisson: Callable, negbin: Callable) -> np.ndarray:
    # Score negative binomial rows with `negbin` and all others with `poisson`
    y_true = results["y_true"].to_numpy(dtype=float)
    mean = results["y_pred"].to_numpy(dtype=float)
    alpha = results["alpha_total"].to_numpy(dtype=float)
    is_negbin = alpha > 0
    scores = np.empty(y_true.size)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scores[~is_negbin] = poisson(y_true[~is_negbin], mean[~is_negbin])
        scores[is_negbin] = negbin(y_true[is_negbin], 1.0 / alpha[is_negbin], mu=mean[is_negbin])
    if np.isnan(scores).any():
        raise ValueError("Scoring produced NaN; check the predictive parameters")
    return scores


def mean_with_ci(table: pd.DataFrame, by: list[str], columns: list[str]) -> pd.DataFrame:
    # Average each column over the seeds, and add the half-width of a 95%
    # confidence interval so we can see whether a gap between two methods is real
    # or just noise. With only one seed there is no spread, so the interval is NaN.
    if table.empty:
        return pd.DataFrame(columns=[*by, "seeds", *[name for column in columns for name in (column, f"{column}_ci95")]])
    rows = []
    for keys, group in table.groupby(by, sort=False):
        row = dict(zip(by, keys if isinstance(keys, tuple) else (keys,)))
        row["seeds"] = int(group["seed"].nunique()) if "seed" in group else len(group)
        for column in columns:
            values = group[column].dropna()
            row[column] = float(values.mean()) if len(values) else float("nan")
            row[f"{column}_ci95"] = (
                float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
                if len(values) > 1
                else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows)


def forecast_scores(results: pd.DataFrame) -> dict[str, float]:
    # The forecast scores for rows with y_true, y_pred and alpha_total
    logs = log_scores(results)
    return {
        "crps": float(crps_scores(results).mean()),
        "rmse": rmse(results["y_true"], results["y_pred"]),
        "mean_log_score": float(logs.mean()),
        "mean_log_score_finite": float(pd.Series(logs[np.isfinite(logs)]).mean()),
        "infinite_log_score_rows": int(np.isinf(logs).sum()),
        "mae": mae(results["y_true"], results["y_pred"]),
    }


def paired_differences(
    table: pd.DataFrame, by: list[str], key: str, reference: str, value: str, pair: str = "seed"
) -> pd.DataFrame:
    # Compare every `key` (method, policy, ...) with `reference`, lined up on
    # `pair` (the seed). Every option met the same outages on a given seed, so the
    # seed-by-seed difference cancels "that seed was simply a bad network".
    # Returns the mean difference (positive = larger than the reference), its 95%
    # interval half-width, and whether the gap is bigger than that interval.
    rows = []
    for keys, group in table.groupby(by, sort=False):
        lined = group.pivot_table(index=pair, columns=key, values=value)
        if reference not in lined.columns:
            continue
        for other in lined.columns:
            if other == reference:
                continue
            difference = (lined[other] - lined[reference]).dropna().to_numpy()
            mean = float(difference.mean()) if difference.size else float("nan")
            half = (
                float(stats.t.ppf(0.975, difference.size - 1) * difference.std(ddof=1) / np.sqrt(difference.size))
                if difference.size > 1
                else float("nan")
            )
            rows.append(
                {
                    **dict(zip(by, keys if isinstance(keys, tuple) else (keys,))),
                    key: other,
                    "vs": reference,
                    "metric": value,
                    "seeds": int(difference.size),
                    "difference": mean,
                    "ci95": half,
                    "beyond_noise": bool(abs(mean) > half) if half == half else False,
                }
            )
    return pd.DataFrame(rows, columns=[*by, key, "vs", "metric", "seeds", "difference", "ci95", "beyond_noise"])

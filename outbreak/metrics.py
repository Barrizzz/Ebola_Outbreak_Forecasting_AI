"""Forecast error, outbreak detection, and averaging over seeds."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from outbreak.data import rolling7

# A rise is a week with at least RISE_MIN_CASES cases and RISE_FACTOR times the week
# before. A zone's next rise counts only RISE_GAP_DAYS after its last one.
RISE_MIN_CASES = 3
RISE_FACTOR = 2.0
RISE_GAP_DAYS = 28
DETECTION_LIMIT_DAYS = 28  # a rise the office has not seen by then is missed
TARGET_DETECTION_DAYS = 7  # the detection target of 7-1-7
MOVING_CASES = 3  # a zone is moving when its 7-day count changed this much in a week
WIS_ALPHAS = (
    0.02,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
)  # COVID-19 Forecast Hub levels


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    return float(np.mean(np.abs(y_true.to_numpy() - y_pred.to_numpy())))


def predictive_quantiles(forecasts: pd.DataFrame, probs: np.ndarray) -> np.ndarray:
    """Quantiles of each row's forecast: negative binomial, or Poisson when alpha is 0."""
    mean = forecasts["y_pred"].to_numpy(dtype=float)[:, None]
    alpha = forecasts["alpha"].to_numpy(dtype=float)[:, None]
    is_negbin = alpha[:, 0] > 0
    quantiles = np.empty((mean.shape[0], probs.size))
    size = 1.0 / alpha[is_negbin]
    quantiles[is_negbin] = stats.nbinom.ppf(
        probs, size, size / (size + mean[is_negbin])
    )
    quantiles[~is_negbin] = stats.poisson.ppf(probs, mean[~is_negbin])
    return quantiles


def wis_scores(forecasts: pd.DataFrame) -> np.ndarray:
    """Weighted interval score of each row, as defined by Bracher et al. (2021)."""
    alphas = np.array(WIS_ALPHAS)
    quantiles = predictive_quantiles(
        forecasts, np.concatenate([alphas / 2, [0.5], 1 - alphas / 2])
    )
    k = alphas.size
    y = forecasts["y_true"].to_numpy(dtype=float)[:, None]
    lower, median, upper = quantiles[:, :k], quantiles[:, k], quantiles[:, k + 1 :]
    outside = np.maximum(lower - y, 0) + np.maximum(y - upper, 0)
    interval = (upper - lower) + 2 / alphas * outside
    return (0.5 * np.abs(y[:, 0] - median) + (alphas / 2 * interval).sum(axis=1)) / (
        k + 0.5
    )


def false_decline_rate(forecasts: pd.DataFrame) -> float:
    """Share of truly rising zone-weeks whose forecast is below this week's true total."""
    rising = (forecasts["y_true"] > forecasts["true_last7"]) & (
        forecasts["y_true"] >= RISE_MIN_CASES
    )
    if not rising.any():
        return float("nan")
    return float(
        (forecasts.loc[rising, "y_pred"] < forecasts.loc[rising, "true_last7"]).mean()
    )


def rise_flags(daily: np.ndarray) -> np.ndarray:
    """Days (days x zones) whose 7-day total counts as a rise over the week before."""
    weekly = rolling7(daily)
    previous = np.zeros_like(weekly)
    previous[7:] = weekly[:-7]
    return (weekly >= RISE_MIN_CASES) & (weekly >= RISE_FACTOR * previous)


def rise_onsets(daily: np.ndarray) -> list[tuple[int, int]]:
    """(zone, day) indices of every distinct rise in daily counts."""
    flags = rise_flags(daily)
    onsets = []
    for zone in range(daily.shape[1]):
        last = None
        for day in np.flatnonzero(flags[:, zone]):
            if last is None or day - last >= RISE_GAP_DAYS:
                onsets.append((zone, int(day)))
                last = day
    return onsets


def detection_summary(rises: pd.DataFrame) -> dict[str, float]:
    """Detection metrics from a delay_days column that is NaN for missed rises.

    The plain mean covers only the rises that were seen, so a policy can lower it by
    missing the hard ones. The capped mean counts a miss as DETECTION_LIMIT_DAYS.
    """
    delays = rises["delay_days"]
    return {
        "rises": len(rises),
        "detection_delay_mean": float(delays.mean()),
        "detection_delay_capped": float(delays.fillna(DETECTION_LIMIT_DAYS).mean()),
        "detection_delay_median": float(delays.median()),
        "detected_within_7_days": float((delays <= TARGET_DETECTION_DAYS).mean()),
        "missed_rises": int(delays.isna().sum()),
    }


def ci95_half_width(values: np.ndarray) -> float:
    """Half-width of a 95% t interval; NaN with fewer than two values."""
    if len(values) < 2:
        return float("nan")
    return float(
        stats.t.ppf(0.975, len(values) - 1)
        * np.std(values, ddof=1)
        / np.sqrt(len(values))
    )


def mean_with_ci(
    table: pd.DataFrame, by: list[str], columns: list[str]
) -> pd.DataFrame:
    """Mean of each column over seeds, with its 95% half-width in <column>_ci95."""
    rows = []
    for keys, group in table.groupby(by, sort=False):
        row = dict(zip(by, keys))
        row["seeds"] = int(group["seed"].nunique())
        for column in columns:
            values = group[column].dropna().to_numpy()
            row[column] = float(values.mean()) if len(values) else float("nan")
            row[f"{column}_ci95"] = ci95_half_width(values)
        rows.append(row)
    names = [name for column in columns for name in (column, f"{column}_ci95")]
    return pd.DataFrame(rows, columns=[*by, "seeds", *names])


def paired_differences(
    table: pd.DataFrame, by: list[str], key: str, reference: str, metrics: list[str]
) -> pd.DataFrame:
    """Each option's metrics minus the reference's, paired by seed.

    Options met the same outages on each seed, so pairing cancels the luck of the
    draw. `beyond_noise` is True when the gap exceeds its 95% half-width.
    """
    rows = []
    for metric in metrics:
        for keys, group in table.groupby(by, sort=False):
            by_seed = group.pivot_table(index="seed", columns=key, values=metric)
            if reference not in by_seed.columns:
                continue
            for other in by_seed.columns.drop(reference):
                gaps = (by_seed[other] - by_seed[reference]).dropna().to_numpy()
                mean = float(gaps.mean()) if gaps.size else float("nan")
                half = ci95_half_width(gaps)
                rows.append(
                    [
                        *keys,
                        other,
                        reference,
                        metric,
                        gaps.size,
                        mean,
                        half,
                        abs(mean) > half,
                    ]
                )
    names = [*by, key, "vs", "metric", "seeds", "difference", "ci95", "beyond_noise"]
    return pd.DataFrame(rows, columns=names)

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from outbreak.metrics import (
    WIS_ALPHAS,
    detection_summary,
    false_decline_rate,
    mae,
    mean_with_ci,
    paired_differences,
    rise_onsets,
    wis_scores,
)


def _daily(**cases_on_day):
    daily = np.zeros((63, 1))
    for day, cases in cases_on_day.items():
        daily[int(day[1:])] = cases
    return daily


def _interval_score(y, lower, upper, alpha):
    return (
        (upper - lower) + 2 / alpha * max(lower - y, 0) + 2 / alpha * max(y - upper, 0)
    )


def test_mae_by_hand():
    assert mae(pd.Series([1, 2, 3, 4]), pd.Series([1.0, 4.0, 3.0, 0.0])) == 1.5


@pytest.mark.parametrize("y", [0, 3, 40])
@pytest.mark.parametrize("alpha", [0.0, 0.25])
def test_wis_matches_its_published_formula(y, alpha):
    # WIS = (0.5 |y - median| + sum of alpha_k / 2 * interval score) / (K + 0.5)
    mean, size = 7.0, 1 / alpha if alpha else None
    distribution = (
        stats.nbinom(size, size / (size + mean)) if alpha else stats.poisson(mean)
    )
    total = 0.5 * abs(y - distribution.ppf(0.5))
    for level in WIS_ALPHAS:
        total += (
            level
            / 2
            * _interval_score(
                y, distribution.ppf(level / 2), distribution.ppf(1 - level / 2), level
            )
        )
    row = pd.DataFrame({"y_true": [y], "y_pred": [mean], "alpha": [alpha]})
    assert wis_scores(row)[0] == pytest.approx(total / (len(WIS_ALPHAS) + 0.5))


def test_wis_of_a_sure_zero_is_the_absolute_error():
    rows = pd.DataFrame({"y_true": [0, 4], "y_pred": [0.0, 0.0], "alpha": [0.0, 0.0]})
    assert wis_scores(rows) == pytest.approx([0.0, 4.0])


def test_false_decline_rate_counts_only_rising_rows():
    rows = pd.DataFrame(
        {
            "y_true": [10, 10, 1, 2],
            "true_last7": [5, 5, 0, 8],
            "y_pred": [4.0, 6.0, 0.0, 0.0],
        }
    )
    assert (
        false_decline_rate(rows) == 0.5
    )  # the last two rows are too small, or falling


def test_a_rise_needs_three_cases():
    assert rise_onsets(_daily(d10=2)) == []
    assert rise_onsets(_daily(d10=3)) == [(0, 10)]


def test_a_rise_needs_a_doubling():
    assert rise_onsets(_daily(d10=3, d17=5)) == [(0, 10)]


def test_rises_close_together_count_once():
    assert rise_onsets(_daily(d10=3, d37=4)) == [
        (0, 10),
        (0, 38),
    ]  # still a rise on day 38, after the gap
    assert rise_onsets(_daily(d10=3, d25=4)) == [(0, 10)]


def test_detection_summary_separates_delay_from_misses():
    summary = detection_summary(pd.DataFrame({"delay_days": [2.0, 9.0, np.nan]}))
    assert summary["detection_delay_mean"] == 5.5
    assert summary["detection_delay_capped"] == pytest.approx((2 + 9 + 28) / 3)
    assert summary["detected_within_7_days"] == pytest.approx(1 / 3)
    assert summary["missed_rises"] == 1


def test_mean_with_ci_uses_a_t_interval_over_seeds():
    table = pd.DataFrame(
        {"setup": ["direct"] * 3, "seed": [0, 1, 2], "wis": [1.0, 2.0, 3.0]}
    )
    row = mean_with_ci(table, ["setup"], ["wis"]).iloc[0]
    assert (row["seeds"], row["wis"]) == (3, 2.0)
    assert row["wis_ci95"] == pytest.approx(stats.t.ppf(0.975, 2) / np.sqrt(3))


def test_one_seed_has_no_interval():
    table = pd.DataFrame({"setup": ["direct"], "seed": [0], "wis": [1.0]})
    assert np.isnan(mean_with_ci(table, ["setup"], ["wis"]).iloc[0]["wis_ci95"])


def test_pairing_by_seed_finds_a_gap_the_spread_hides():
    wis = [1.0, 5.0, 3.0, 1.1, 5.1, 3.1]
    table = pd.DataFrame(
        {
            "group": "g",
            "seed": [0, 1, 2] * 2,
            "method": ["a"] * 3 + ["b"] * 3,
            "wis": wis,
        }
    )
    row = paired_differences(table, ["group"], "method", "a", ["wis"]).iloc[0]
    assert row["difference"] == pytest.approx(0.1) and row["beyond_noise"]

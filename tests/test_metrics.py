import numpy as np
import pandas as pd
import pytest
from scipy import stats

from outbreak.metrics import crps_scores, log_scores, mae, mean_with_ci, rmse


def _scored(y_true, y_pred, alpha_total):
    return pd.DataFrame({"y_true": [y_true], "y_pred": [y_pred], "alpha_total": [alpha_total]})


def _crps_from_cdf(y_true, distribution):
    """Reference value: the sum over k of (F(k) - 1{y <= k})^2."""
    k = np.arange(0, 5000)
    return float(np.sum((distribution.cdf(k) - (y_true <= k)) ** 2))


@pytest.fixture
def results():
    """Zone A syncs twice. Zone B never syncs and ends holding 7 cases."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-02"] * 2),
            "zone": ["A", "A", "B", "B"],
            "policy": "every_k=1",
            "seed": 0,
            "delay_mean": 3.0,
            "link_multiplier": 1.0,
            "y_true": [1, 2, 3, 4],
            "y_pred": [1.0, 4.0, 3.0, 0.0],
            "alpha_total": [0.5, 0.0, 0.5, 0.0],
            "staleness_days": [0.0, 0.0, 4.0, 5.0],
            "unsynced_cases": [0.0, 0.0, 6.0, 7.0],
            "synced": [True, True, False, False],
        }
    )


def test_mae(results):
    assert mae(results["y_true"], results["y_pred"]) == pytest.approx(1.5)


def test_rmse(results):
    assert rmse(results["y_true"], results["y_pred"]) == pytest.approx(5.0**0.5)


@pytest.mark.parametrize("y_true", [0, 3, 40])
def test_negbin_crps_matches_the_predictive_cdf(y_true):
    size = 1.0 / 0.25
    expected = _crps_from_cdf(y_true, stats.nbinom(size, size / (size + 7.0)))
    assert crps_scores(_scored(y_true, 7.0, 0.25))[0] == pytest.approx(expected)


@pytest.mark.parametrize("y_true", [0, 3, 40])
def test_poisson_crps_matches_the_predictive_cdf(y_true):
    assert crps_scores(_scored(y_true, 7.0, 0.0))[0] == pytest.approx(_crps_from_cdf(y_true, stats.poisson(7.0)))


@pytest.mark.parametrize("y_true", [0, 3])
def test_point_mass_crps_is_the_absolute_error(y_true):
    assert crps_scores(_scored(y_true, 0.0, 0.0))[0] == pytest.approx(y_true)


def test_negbin_log_score_matches_scipy():
    size = 1.0 / 0.25
    expected = -stats.nbinom.logpmf(3, size, size / (size + 7.0))
    assert log_scores(_scored(3, 7.0, 0.25))[0] == pytest.approx(expected)


@pytest.mark.parametrize("y_true", [0, 1, 6])
def test_small_size_scores_stay_finite_and_correct(y_true):
    """Regression: a real Butembo row, where scoringrules.logs_negbinom returned infinity."""
    alpha_total, mean = 2.5382, 0.875
    size = 1.0 / alpha_total
    distribution = stats.nbinom(size, size / (size + mean))
    assert log_scores(_scored(y_true, mean, alpha_total))[0] == pytest.approx(-distribution.logpmf(y_true))
    assert crps_scores(_scored(y_true, mean, alpha_total))[0] == pytest.approx(_crps_from_cdf(y_true, distribution))


def test_poisson_log_score_matches_scipy():
    assert log_scores(_scored(3, 7.0, 0.0))[0] == pytest.approx(-stats.poisson.logpmf(3, 7.0))


def test_point_mass_log_score():
    assert log_scores(_scored(0, 0.0, 0.0))[0] == 0.0
    assert log_scores(_scored(1, 0.0, 0.0))[0] == np.inf


def test_scoring_nan_raises():
    with pytest.raises(ValueError, match="NaN"):
        crps_scores(_scored(3, 7.0, 1e-6))


def test_crps_outside_the_library_range_raises_instead_of_returning_infinity():
    with pytest.raises(ValueError, match="infinite"):
        crps_scores(_scored(150, 150.0, 0.0))


def test_mean_with_ci_averages_over_seeds():
    table = pd.DataFrame({"topology": ["direct"] * 3, "seed": [0, 1, 2], "wis": [1.0, 2.0, 3.0]})
    row = mean_with_ci(table, ["topology"], ["wis"]).iloc[0]
    assert row["seeds"] == 3
    assert row["wis"] == pytest.approx(2.0)
    assert row["wis_ci95"] == pytest.approx(stats.t.ppf(0.975, 2) * 1.0 / np.sqrt(3))


def test_mean_with_ci_has_no_interval_for_one_seed():
    table = pd.DataFrame({"topology": ["direct"], "seed": [0], "wis": [1.0]})
    row = mean_with_ci(table, ["topology"], ["wis"]).iloc[0]
    assert row["wis"] == pytest.approx(1.0)
    assert np.isnan(row["wis_ci95"])


def test_mean_with_ci_on_an_empty_table():
    empty = mean_with_ci(pd.DataFrame(), ["topology"], ["wis"])
    assert list(empty.columns) == ["topology", "seeds", "wis", "wis_ci95"]
    assert len(empty) == 0

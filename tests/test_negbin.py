import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from outbreak.forecast.negbin import NegBinForecaster, fit_window

HORIZON = 7


def _history(zone, counts, start="2020-01-01"):
    dates = pd.date_range(start, periods=len(counts))
    return pd.DataFrame({"zone": zone, "date": dates, "cases": counts})


def _forecast(history, zone="A", window_days=28):
    forecaster = NegBinForecaster(window_days)
    forecaster.fit(history)
    predicted = forecaster.predict(HORIZON)
    return predicted[predicted["zone"] == zone].iloc[0]


@pytest.mark.parametrize(
    "window",
    [
        [0, 1],  # the window behind the 1e66 MAE: Mandima, first days, every_k=1
        [0, 1, 1],
        [5, 0],
        [0] * 27 + [1],
        [1] + [0] * 27,
        [0] * 24 + [9, 0, 0, 3],
    ],
)
def test_sparse_window_gives_a_bounded_forecast(window):
    """Regression: a trend fitted to sparse counts extrapolated to 6.7e70 cases."""
    forecast = _forecast(_history("A", window))
    assert forecast["mean"] == pytest.approx(HORIZON * np.mean(window))
    assert forecast["mean"] <= HORIZON * max(window)


def test_sparse_window_forecast_does_not_grow_with_staleness():
    """Regression: the blow-up came from extrapolating across the stale gap."""
    fresh = _forecast(_history("A", [0, 1]))
    other_zone_30_days_ahead = _history("B", [0] * 32)
    stale = _forecast(pd.concat([_history("A", [0, 1]), other_zone_30_days_ahead]))
    assert stale["mean"] == pytest.approx(fresh["mean"])


def test_only_the_trailing_window_is_used():
    assert _forecast(_history("A", [100] * 5 + [1] * 10), window_days=10)["mean"] == pytest.approx(HORIZON)


def test_stale_zone_window_ends_at_its_own_last_date():
    history = pd.concat([_history("A", [3] * 10), _history("B", [0] * 200)])
    assert _forecast(history, window_days=10)["mean"] == pytest.approx(HORIZON * 3)


def test_overdispersed_window_uses_negbin_with_fitted_alpha():
    forecast = _forecast(_history("A", [0] * 24 + [9, 0, 0, 3]))
    assert forecast["family"] == "negbin"
    assert forecast["alpha_daily"] > 1
    assert forecast["alpha_total"] == pytest.approx(forecast["alpha_daily"] / HORIZON)


@pytest.mark.parametrize("window", [[2] * 28, [1, 2] * 14, [4]])
def test_window_without_overdispersion_uses_poisson(window):
    forecast = _forecast(_history("A", window))
    assert forecast["family"] == "poisson"
    assert forecast["alpha_daily"] == 0.0
    assert forecast["mean"] == pytest.approx(HORIZON * np.mean(window))


@pytest.mark.parametrize("window", [[0], [0] * 28])
def test_all_zero_window_is_a_recorded_point_mass(window):
    forecast = _forecast(_history("A", window))
    assert forecast["family"] == "all_zero"
    assert forecast["mean"] == 0.0
    assert forecast["alpha_total"] == 0.0


def test_negbin_exception_falls_back_to_poisson(monkeypatch):
    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(sm, "NegativeBinomial", fail)
    fit = fit_window(np.array([0.0, 0.0, 9.0, 0.0, 3.0]))
    assert fit.family == "poisson"
    assert fit.daily_mean == pytest.approx(2.4)


def test_unconverged_negbin_falls_back_to_poisson(monkeypatch):
    class Unconverged:
        params = np.array([1.0, 2.0])
        mle_retvals = {"converged": False}

    class Model:
        def __init__(self, *args):
            pass

        def fit(self, **kwargs):
            return Unconverged()

    monkeypatch.setattr(sm, "NegativeBinomial", Model)
    assert fit_window(np.array([0.0, 0.0, 9.0, 0.0, 3.0])).family == "poisson"


def test_empty_history_predicts_nothing():
    forecaster = NegBinForecaster(window_days=28)
    forecaster.fit(pd.DataFrame(columns=["zone", "date", "cases"]))
    assert forecaster.predict(HORIZON).empty

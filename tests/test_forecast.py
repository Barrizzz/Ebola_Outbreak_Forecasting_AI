import numpy as np
import pytest

from outbreak.config import ForecastConfig
from outbreak.data import rolling7
from outbreak.forecast import METHODS, ARForecaster, design_matrix, fit_negbin


def test_fit_recovers_known_coefficients():
    rng = np.random.default_rng(0)
    recent, before = (
        rng.negative_binomial(1, 0.1, 4000),
        rng.negative_binomial(1, 0.1, 4000),
    )
    design = design_matrix(recent, before)
    mean = design @ np.array([0.5, 0.8, 0.15])
    size = 1 / 0.4
    y = rng.negative_binomial(size, size / (size + mean))
    fit = fit_negbin(design, y)
    np.testing.assert_allclose(fit.beta, [0.5, 0.8, 0.15], atol=0.08)
    assert fit.alpha == pytest.approx(0.4, abs=0.08)


def test_coefficients_are_never_negative_so_the_mean_cannot_go_below_zero():
    rng = np.random.default_rng(1)
    recent = rng.poisson(5, 500)
    y = rng.poisson(np.maximum(10 - recent, 0.1))  # cases FALL as last week rises
    fit = fit_negbin(design_matrix(recent, recent), y)
    assert (fit.beta >= 0).all()
    assert (fit.mean(design_matrix(np.arange(50), np.arange(50))) > 0).all()


def test_nothing_to_learn_gives_no_fit():
    assert fit_negbin(design_matrix(np.ones(10), np.ones(10)), np.zeros(10)) is None


def _forecaster(name, horizon_weeks=4, train_days=112, min_rows=10):
    config = ForecastConfig(
        horizon_weeks, refit_every_days=7, train_days=train_days, min_rows=min_rows
    )
    return ARForecaster(METHODS[name], config)


def _toy(days=120, zones=3, seed=0):
    rng = np.random.default_rng(seed)
    current = rng.poisson(2.0, (days, zones)).astype(float)
    vintage = np.stack([rolling7(current)] * 3, axis=2)
    return current, vintage, np.zeros((days, zones))


def test_every_method_predicts_every_zone_and_week():
    current, vintage, age = _toy()
    for name in METHODS:
        forecaster = _forecaster(name, horizon_weeks=4, min_rows=10)
        forecaster.fit(100, current, np.full(3, 101), vintage, age)
        mean, alpha = forecaster.predict(vintage[100], age[100])
        assert mean.shape == alpha.shape == (3, 4)
        assert np.isfinite(mean).all() and (mean >= 0).all()


def test_until_it_can_fit_it_falls_back_to_persistence():
    current, vintage, age = _toy()
    forecaster = _forecaster("ar", horizon_weeks=2, min_rows=40)
    forecaster.fit(3, current, np.full(3, 4), vintage, age)  # far too few days
    mean, alpha = forecaster.predict(vintage[3], age[3])
    np.testing.assert_array_equal(mean[:, 0], vintage[3, :, 0])
    assert (alpha == 0).all()


def test_data_the_office_does_not_have_yet_never_reaches_the_fit():
    current, vintage, age = _toy()
    complete_until = np.array([60, 70, 80])
    fits = []
    for later in (0.0, 99.0):
        changed = current.copy()
        for zone, until in enumerate(complete_until):
            changed[until:, zone] = later  # rewrite every day the office lacks
        forecaster = _forecaster("no_correction", horizon_weeks=1, min_rows=10)
        forecaster.fit(100, changed, complete_until, vintage, age)
        fits.append(forecaster.fits[1].beta)
    np.testing.assert_allclose(fits[0], fits[1])


def test_the_staleness_model_learns_to_scale_up_stale_counts():
    # When data is old the office has seen only part of the week; the model must
    # learn that a stale low count means more cases than it shows
    rng = np.random.default_rng(3)
    days, zones = 300, 6
    current = rng.poisson(4.0, (days, zones)).astype(float)
    totals = rolling7(current)
    age = rng.integers(0, 7, (days, zones)).astype(float)
    seen_share = 1 - age / 7
    vintage = np.stack(
        [totals * seen_share, np.roll(totals, 7, axis=0), np.roll(totals, 14, axis=0)],
        axis=2,
    )
    stale, plain = (
        _forecaster(name, horizon_weeks=1, train_days=280, min_rows=10)
        for name in ("staleness", "vintage")
    )
    for forecaster in (stale, plain):
        forecaster.fit(days - 8, current, np.full(zones, days), vintage, age)
    today = np.array([[28.0 * (1 / 7), 28.0, 28.0]] * zones)  # one day of seven seen
    old = np.full(zones, 6.0)
    assert stale.predict(today, old)[0].mean() > plain.predict(today, old)[0].mean()


def test_drop_recent_leaves_out_the_recent_week_before_its_first_fit():
    forecaster = _forecaster("drop_recent", horizon_weeks=1)
    mean, _ = forecaster.predict(np.array([[9.0, 4.0, 1.0]]), np.zeros(1))
    assert mean[0, 0] == 4.0

import numpy as np
import pandas as pd

from outbreak.config import ForecastConfig
from outbreak.network import prepare_world
from outbreak.policies import MaxAge
from outbreak.scenarios import Event, LinkSpec, Scenario
from outbreak.simulate import focus_scores, forecast_rows, network_scores, simulate
from scripts.run_rq2 import run_corrections

CONFIG = ForecastConfig(
    horizon_weeks=2, refit_every_days=7, train_days=112, min_rows=40
)


def _scenario(path, **values):
    link = LinkSpec((0.3, 0.8), (0.3, 0.9))
    return Scenario(
        **{"name": "test", "default_link": link, "data_path": path, **values}
    )


def _simulate(scenario, setup, methods=("ar",), seed=0, **options):
    return simulate(
        prepare_world(scenario, setup, seed), setup, methods, CONFIG, **options
    )


def test_a_run_repeats_exactly(outbreak_csv):
    first, second = (
        _simulate(_scenario(outbreak_csv), "sms", ["ar", "staleness_sms"], seed=4)
        for _ in range(2)
    )
    for method in first.mean:
        np.testing.assert_array_equal(first.mean[method], second.mean[method])
    pd.testing.assert_frame_equal(first.rises, second.rises)


def test_methods_agree_when_data_is_never_stale(outbreak_csv):
    methods = ["ar", "no_correction", "nowcast", "staleness"]
    trace = _simulate(_scenario(outbreak_csv), "ideal", methods)
    for method in methods[1:]:
        np.testing.assert_allclose(trace.mean[method], trace.mean["ar"])
    assert (trace.age["all"] == 0).all()


def test_forecast_rows_line_up_with_the_truth(outbreak_csv):
    trace = _simulate(_scenario(outbreak_csv), "direct")
    rows = forecast_rows(trace, "ar")
    assert len(rows) == len(trace.origins) * len(trace.zones) * 2
    truth = pd.DataFrame(trace.truth, index=trace.dates, columns=trace.zones)
    row = rows[rows["week"] == 2].iloc[5]
    start = row["date"] + pd.Timedelta(days=8)
    assert (
        row["y_true"]
        == truth.loc[start : start + pd.Timedelta(days=6), row["zone"]].sum()
    )
    assert (forecast_rows(trace, "always_zero")["y_pred"] == 0).all()


def test_a_dead_zone_is_never_heard_from(outbreak_csv):
    dead = LinkSpec((0.0, 0.0), (0.0, 0.0))
    trace = _simulate(_scenario(outbreak_csv, overrides=(("Alpha", dead),)), "sms")
    alpha = trace.zones.index("Alpha")
    assert trace.never[:, alpha].all() and not trace.updated[:, alpha].any()
    rows = forecast_rows(trace, "ar")
    assert (rows.loc[rows["zone"] == "Alpha", "y_pred"] == 0).all()


def test_a_blackout_cuts_only_its_targets(outbreak_csv):
    event = Event("blackout", "2020-01-01", 70, ("Ituri",), "ituri_blackout")
    online = LinkSpec((1.0, 1.0), (0.0, 0.0))
    trace = _simulate(
        _scenario(outbreak_csv, default_link=online, events=(event,)), "direct"
    )
    updated = pd.DataFrame(trace.updated, columns=trace.zones).any()
    assert updated.to_dict() == {
        "Alpha": True,
        "Bravo": True,
        "Charlie": False,
        "Delta": False,
    }


def test_texting_never_makes_data_older(outbreak_csv):
    direct, sms = (
        _simulate(_scenario(outbreak_csv), setup) for setup in ("direct", "sms")
    )
    assert (sms.age["all"] <= direct.age["all"]).all()


def test_a_daily_capacity_makes_data_older(outbreak_csv):
    unlimited = _simulate(_scenario(outbreak_csv), "direct")
    limited = _simulate(
        _scenario(outbreak_csv), "direct", policy=MaxAge(), daily_capacity=1
    )
    assert limited.updated.sum(axis=1).max() == 1
    assert network_scores(limited)["aoi_mean"] > network_scores(unlimited)["aoi_mean"]


def test_corrections_are_scored_on_all_and_on_stale_forecasts(outbreak_csv):
    for setup, has_sms in (("sms", True), ("direct", False)):
        scores = run_corrections(_scenario(outbreak_csv), setup, 0, CONFIG)
        assert ("sms_fill" in set(scores["method"])) == has_sms
        rows = scores.groupby("subset")["rows"].sum()
        assert 0 < rows["stale"] <= rows["all"]


def test_a_policys_choices_are_recorded_and_split_by_moving_zones(outbreak_csv):
    scenario = _scenario(outbreak_csv)
    free = _simulate(scenario, "sms")
    limited = _simulate(scenario, "sms", policy=MaxAge(), daily_capacity=1)
    assert free.actions is None
    assert ((limited.actions != 0).sum(axis=1) <= 1).all()
    shares = focus_scores(limited)
    assert 0 <= shares["syncs_to_moving_zones"] <= 1
    assert 0 <= shares["sms_share_of_syncs"] <= 1
    assert np.isnan(focus_scores(free)["sms_share_of_syncs"])
    assert focus_scores(free)["age_moving_zones"] <= shares["age_moving_zones"]

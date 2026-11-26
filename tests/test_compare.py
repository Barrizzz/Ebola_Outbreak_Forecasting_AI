import json

import numpy as np
import pandas as pd
import pytest

from outbreak.config import DESIGNS, DesignConfig
from outbreak.experiment.compare import mean_with_ci, run_design, run_scores
from outbreak.metrics import (
    crps_scores,
    detection_summary,
    false_decline_rate,
    rise_onsets,
    wis_scores,
)
from outbreak.scenario import Event, LinkSpec, Scenario
from scripts.compare_designs import main as compare_designs


def _config(path, design="direct", seed=0, **scenario_values):
    # Alpha is in North Kivu and Bravo in Ituri; no events
    scenario = Scenario(**{"name": "test", "default_link": LinkSpec((0.3, 0.6), (0.4, 0.8)), "data_path": path, **scenario_values})
    return DesignConfig(design=design, scenario=scenario, seed=seed, horizon_weeks=1)


def test_wis_approximates_crps():
    rows = pd.DataFrame({"y_true": [0, 3, 10, 2], "y_pred": [5.0, 5.0, 5.0, 2.0], "alpha_total": [0.5, 0.5, 0.5, 0.0]})
    assert wis_scores(rows) == pytest.approx(crps_scores(rows), rel=0.15, abs=0.1)


def test_wis_of_a_point_mass_at_zero_is_the_absolute_error():
    rows = pd.DataFrame({"y_true": [0, 4], "y_pred": [0.0, 0.0], "alpha_total": [0.0, 0.0]})
    assert wis_scores(rows) == pytest.approx([0.0, 4.0])


def test_false_decline_rate_counts_only_rising_rows():
    rows = pd.DataFrame(
        {
            "y_true": [10, 10, 1, 2],  # last two are not rises (too small, or falling)
            "true_last7": [5, 5, 0, 8],
            "y_pred": [4.0, 6.0, 0.0, 0.0],
        }
    )
    assert false_decline_rate(rows) == 0.5


def test_rise_onsets_need_a_doubling_and_a_gap():
    daily = pd.DataFrame({"A": [0] * 10 + [3] + [0] * 10 + [5] + [0] * 40 + [4]}, index=pd.date_range("2020-01-01", periods=63))
    # The jump on Jan 22 is not a doubling and its later flags fall inside the 28-day gap
    assert [date for _, date in rise_onsets(daily)] == [pd.Timestamp("2020-01-11"), pd.Timestamp("2020-03-03")]


def test_detection_summary():
    rises = pd.DataFrame({"delay_days": [2.0, 9.0, np.nan]})
    summary = detection_summary(rises)
    assert summary["detection_delay_mean"] == 5.5
    assert summary["detected_within_7_days"] == pytest.approx(1 / 3)
    assert summary["missed_rises"] == 1


@pytest.mark.parametrize("design", DESIGNS)
def test_every_design_runs_and_is_reproducible(simulation_csv, design):
    first, second = run_design(_config(simulation_csv, design)), run_design(_config(simulation_csv, design))
    pd.testing.assert_frame_equal(first.forecasts, second.forecasts)
    assert len(first.forecasts) == 2 * (30 - 7)
    assert set(first.forecasts["design"]) == {design}
    assert set(first.forecasts["scenario"]) == {"test"}


def test_seed_draws_each_zones_connectivity(simulation_csv):
    links = [run_design(_config(simulation_csv, seed=seed)).links.set_index("zone") for seed in (0, 0, 1)]
    pd.testing.assert_frame_equal(links[0], links[1])
    assert not np.allclose(links[0]["internet"], links[2]["internet"])
    assert links[0]["internet"].between(0.3, 0.6).all()


def test_a_dead_zone_never_reaches_the_server(simulation_csv):
    run = run_design(_config(simulation_csv, overrides=(("Alpha", LinkSpec((0.0, 0.0), (0.0, 0.0))),)))
    alpha = run.forecasts[run.forecasts["zone"] == "Alpha"]
    assert alpha["family"].eq("never_synced").all()
    assert not alpha["updated"].any()
    assert run.forecasts.loc[run.forecasts["zone"] == "Bravo", "updated"].any()


def test_blackout_event_cuts_its_targets(simulation_csv):
    event = Event("blackout", "2020-01-01", 30, ("Ituri",), "ituri_blackout")
    run = run_design(_config(simulation_csv, default_link=LinkSpec((1.0, 1.0), (0.0, 0.0)), events=(event,)))
    assert not run.forecasts.loc[run.forecasts["zone"] == "Bravo", "updated"].any()
    assert run.forecasts.loc[run.forecasts["zone"] == "Alpha", "updated"].all()
    assert run.events[0][3] == ["Bravo"]


def test_ideal_reference_is_never_stale(simulation_csv):
    run = run_design(_config(simulation_csv, "ideal", delay_mean=0.0))
    assert run.forecasts["staleness_days"].eq(0).all()
    assert run.forecasts["seen_last7"].eq(run.forecasts["true_last7"]).all()


def test_designs_share_targets_and_outages_differ_only_by_design(simulation_csv):
    direct = run_design(_config(simulation_csv, "direct")).forecasts
    sms = run_design(_config(simulation_csv, "sms")).forecasts
    pd.testing.assert_series_equal(direct["y_true"], sms["y_true"])
    # SMS can only add updates on phone-signal days, so it is never staler than direct
    assert (sms["staleness_days"] <= direct["staleness_days"]).all()


def test_run_scores_has_the_headline_metrics(simulation_csv):
    scores = run_scores(run_design(_config(simulation_csv)))
    assert {"aoi_mean", "mae", "wis", "false_decline_rate", "detection_delay_mean", "detected_within_7_days"} <= set(scores)


def test_mean_with_ci():
    table = pd.DataFrame({"design": ["a"] * 3, "seed": [0, 1, 2], "x": [1.0, 2.0, 3.0]})
    row = mean_with_ci(table, ["design"], ["x"]).iloc[0]
    assert row["x"] == 2.0
    assert row["x_ci95"] == pytest.approx(2.4842, abs=1e-3)


def test_unknown_design_and_bad_ranges_are_rejected(simulation_csv):
    with pytest.raises(ValueError):
        _config(simulation_csv, "carrier_pigeon")
    with pytest.raises(ValueError):
        _config(simulation_csv, default_link=LinkSpec((0.8, 0.5), (0.0, 0.0)))


def test_compare_cli_writes_every_table(simulation_csv, tmp_path):
    scenario = tmp_path / "scenario.json"
    scenario.write_text(json.dumps({"name": "two_zones", "data": {"path": str(simulation_csv)}}), encoding="utf-8")
    output = tmp_path / "designs"
    compare_designs(["--scenario", str(scenario), "--seed", "0", "1", "--workers", "1", "--output-dir", str(output)])
    summary = pd.read_csv(output / "summary.csv")
    assert summary["design"].tolist() == [*DESIGNS, "always_zero"]
    for name in ["per_run", "by_week", "events", "rises", "zone_links", "outbreak_daily"]:
        assert (output / f"{name}.csv").exists()


def test_compare_cli_can_cut_off_a_province(simulation_csv, tmp_path):
    scenario = tmp_path / "scenario.json"
    scenario.write_text(json.dumps({"name": "two_zones", "data": {"path": str(simulation_csv)}}), encoding="utf-8")
    output = tmp_path / "designs"
    compare_designs(["--scenario", str(scenario), "--dead", "North Kivu", "--designs", "direct", "--seed", "0", "--workers", "1", "--output-dir", str(output)])
    links = pd.read_csv(output / "zone_links.csv").set_index("zone")
    assert links.at["Alpha", "internet"] == 0.0 and links.at["Alpha", "phone_only"] == 0.0
    assert links.at["Bravo", "internet"] > 0.0
    assert links["scenario"].eq("two_zones+dead:North Kivu").all()

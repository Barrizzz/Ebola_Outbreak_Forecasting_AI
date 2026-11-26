import numpy as np
import pandas as pd
import pytest

from outbreak.experiment.train_test import (
    MODELS,
    SplitConfig,
    add_skill,
    run_split,
    train_end_date,
)
from outbreak.scenario import LinkSpec, Scenario
from outbreak.sim.world import TOPOLOGIES
from scripts.evaluate_forecaster import main as evaluate_forecaster


def _config(path, topology="direct", seed=0, train_fraction=0.6, **values):
    # Alpha is in North Kivu and Bravo in Ituri; no events.
    scenario = Scenario(
        **{"name": "test", "default_link": LinkSpec((0.3, 0.6), (0.4, 0.8)), "data_path": path, **values}
    )
    return SplitConfig(
        scenario=scenario, topology=topology, seed=seed, horizon_weeks=1, train_fraction=train_fraction
    )


def test_train_end_splits_the_calendar_in_time_order():
    dates = pd.date_range("2020-01-01", periods=10)
    assert train_end_date(dates, 0.7) == pd.Timestamp("2020-01-07")
    # Even a tiny fraction keeps at least one training day.
    assert train_end_date(dates, 0.01) == pd.Timestamp("2020-01-01")


def test_bad_settings_are_rejected(simulation_csv):
    with pytest.raises(ValueError, match="Unknown topology"):
        _config(simulation_csv, topology="carrier_pigeon")
    with pytest.raises(ValueError, match="train_fraction"):
        _config(simulation_csv, train_fraction=1.0)


def test_every_topology_runs_and_repeats_exactly(simulation_csv):
    for topology in TOPOLOGIES:
        once = run_split(_config(simulation_csv, topology=topology))
        twice = run_split(_config(simulation_csv, topology=topology))
        pd.testing.assert_frame_equal(once.scores, twice.scores)
        assert not once.forecasts.empty


def test_no_training_target_reaches_past_the_end_of_training(simulation_csv):
    result = run_split(_config(simulation_csv))
    train = result.forecasts[result.forecasts["split"] == "train"]
    # A training origin's week-1 target covers the seven days after it, and all
    # of those days must still be inside the training period.
    assert (train["date"] + pd.Timedelta(days=7) <= result.train_end).all()


def test_test_origins_start_at_or_after_the_end_of_training(simulation_csv):
    result = run_split(_config(simulation_csv))
    test = result.forecasts[result.forecasts["split"] == "test"]
    assert (test["date"] >= result.train_end).all()


def test_the_frozen_model_is_scored_on_the_test_split_only(simulation_csv):
    result = run_split(_config(simulation_csv))
    frozen = result.forecasts[result.forecasts["model"] == "negbin_frozen"]
    assert not frozen.empty
    assert set(frozen["split"]) == {"test"}


def test_the_frozen_model_never_changes_within_a_run(simulation_csv):
    result = run_split(_config(simulation_csv))
    frozen = result.forecasts[result.forecasts["model"] == "negbin_frozen"]
    # One fixed prediction per zone, no matter which day it is used on.
    assert (frozen.groupby("zone")["y_pred"].nunique() == 1).all()


def test_changing_data_after_the_split_leaves_training_forecasts_alone(simulation_csv, tmp_path):
    from tests.conftest import write_moh_csv

    result = run_split(_config(simulation_csv))
    rows = pd.read_csv(simulation_csv, skiprows=[1], dtype=str).values.tolist()
    # Raise the last five days of the file, which all sit in the test period.
    # A moderate bump, because a wild one pushes the scoring library out of range.
    changed = [
        row if i < len(rows) - 5 else [row[0], row[1], row[2], str(int(row[3]) + 15), row[4]]
        for i, row in enumerate(rows)
    ]
    other = run_split(_config(write_moh_csv(tmp_path / "changed.csv", changed)))

    train_before = result.forecasts[result.forecasts["split"] == "train"]
    train_after = other.forecasts[other.forecasts["split"] == "train"]
    pd.testing.assert_series_equal(
        train_before["y_pred"].reset_index(drop=True), train_after["y_pred"].reset_index(drop=True)
    )


def test_every_topology_sees_the_same_targets(simulation_csv):
    targets = {}
    for topology in TOPOLOGIES:
        forecasts = run_split(_config(simulation_csv, topology=topology)).forecasts
        week1 = forecasts[(forecasts["week"] == 1) & (forecasts["model"] == "always_zero")]
        targets[topology] = week1.set_index(["date", "zone"])["y_true"].sort_index()
    reference = targets["direct"]
    for topology, values in targets.items():
        pd.testing.assert_series_equal(values, reference, check_names=False)


def test_the_ideal_topology_is_never_stale(simulation_csv):
    result = run_split(_config(simulation_csv, topology="ideal"))
    assert (result.forecasts["data_age_days"] == 0).all()


def test_a_worse_topology_is_not_fresher_than_a_better_one(simulation_csv):
    ages = {}
    for topology in TOPOLOGIES:
        result = run_split(_config(simulation_csv, topology=topology))
        ages[topology] = result.forecasts["data_age_days"].mean()
    assert ages["ideal"] <= ages["sms"]
    assert ages["sms"] <= ages["direct"]


def test_scores_cover_every_model_split_and_week(simulation_csv):
    result = run_split(_config(simulation_csv))
    assert set(result.scores["model"]) == set(MODELS)
    assert set(result.scores["split"]) == {"train", "test"}
    # negbin_frozen is test-only, the other three appear in both splits.
    assert len(result.scores[result.scores["split"] == "train"]) == len(MODELS) - 1


def test_periods_describe_both_halves(simulation_csv):
    result = run_split(_config(simulation_csv))
    assert list(result.periods["split"]) == ["train", "test"]
    assert (result.periods["origins"] > 0).all()
    assert result.periods.loc[0, "last_day"] < result.periods.loc[1, "first_day"]


def test_skill_is_zero_for_the_zero_baseline_and_positive_when_better():
    scores = pd.DataFrame(
        {
            "split": ["test", "test"],
            "week": [1, 1],
            "model": ["always_zero", "negbin_rolling"],
            "wis": [2.0, 1.0],
            "mae": [2.0, 0.5],
        }
    )
    skilled = add_skill(scores).set_index("model")
    assert skilled.loc["always_zero", "wis_skill"] == pytest.approx(0.0)
    assert skilled.loc["negbin_rolling", "wis_skill"] == pytest.approx(0.5)
    assert skilled.loc["negbin_rolling", "mae_skill"] == pytest.approx(0.75)


def test_skill_is_negative_when_worse_than_predicting_zero():
    scores = pd.DataFrame(
        {
            "split": ["test", "test"],
            "week": [1, 1],
            "model": ["always_zero", "persistence"],
            "wis": [1.0, 4.0],
            "mae": [1.0, 4.0],
        }
    )
    skilled = add_skill(scores).set_index("model")
    assert skilled.loc["persistence", "wis_skill"] == pytest.approx(-3.0)


def test_script_writes_its_tables(simulation_csv, tmp_path):
    scenario = tmp_path / "scenario.json"
    scenario.write_text('{"name": "tiny", "events": []}', encoding="utf-8")
    output = tmp_path / "out"
    evaluate_forecaster(
        [
            "--scenario", str(scenario),
            "--data", str(simulation_csv),
            "--topology", "direct", "sms",
            "--seed", "0",
            "--train-fraction", "0.6",
            "--horizon-weeks", "1",
            "--workers", "1",
            "--output-dir", str(output),
        ]
    )
    for name in ("scores.csv", "summary.csv", "periods.csv"):
        assert (output / name).exists()
    # Forecast rows are large, so they are only written when asked for.
    assert not (output / "forecasts.csv").exists()
    summary = pd.read_csv(output / "summary.csv")
    assert set(summary["topology"]) == {"direct", "sms"}
    assert "wis_ci95" in summary.columns


def test_script_can_save_the_forecast_rows(simulation_csv, tmp_path):
    scenario = tmp_path / "scenario.json"
    scenario.write_text('{"name": "tiny", "events": []}', encoding="utf-8")
    output = tmp_path / "out"
    evaluate_forecaster(
        [
            "--scenario", str(scenario),
            "--data", str(simulation_csv),
            "--topology", "direct",
            "--seed", "0",
            "--train-fraction", "0.6",
            "--horizon-weeks", "1",
            "--workers", "1",
            "--save-forecasts",
            "--output-dir", str(output),
        ]
    )
    assert (output / "forecasts.csv").exists()
    assert len(pd.read_csv(output / "forecasts.csv")) > 0


def test_paired_vs_lines_the_seeds_up():
    from outbreak.experiment.train_test import paired_vs

    scores = pd.DataFrame(
        {
            "seed": [0, 1, 2, 0, 1, 2],
            "topology": ["ideal"] * 3 + ["relay"] * 3,
            # Each seed differs a lot, but relay is consistently 0.01 worse.
            "wis": [1.0, 5.0, 9.0, 1.01, 5.01, 9.01],
        }
    )
    row = paired_vs(scores, reference="ideal").iloc[0]
    assert row["topology"] == "relay"
    assert row["seeds"] == 3
    assert row["wis_difference"] == pytest.approx(0.01)
    # The seeds vary wildly but the PAIRED gap is rock steady, so it beats the noise.
    assert row["beyond_noise"]


def test_paired_vs_sees_noise_as_noise():
    from outbreak.experiment.train_test import paired_vs

    scores = pd.DataFrame(
        {
            "seed": [0, 1, 2, 0, 1, 2],
            "topology": ["ideal"] * 3 + ["relay"] * 3,
            "wis": [1.0, 1.0, 1.0, 2.0, 0.0, 1.0],  # relay differs, but in no steady direction
        }
    )
    row = paired_vs(scores, reference="ideal").iloc[0]
    assert row["wis_difference"] == pytest.approx(0.0)
    assert not row["beyond_noise"]


def test_paired_vs_needs_the_reference_to_have_been_run():
    from outbreak.experiment.train_test import paired_vs

    scores = pd.DataFrame({"seed": [0], "topology": ["relay"], "wis": [1.0]})
    with pytest.raises(ValueError, match="was not run"):
        paired_vs(scores, reference="ideal")

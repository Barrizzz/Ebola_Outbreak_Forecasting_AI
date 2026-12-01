import json

import numpy as np
import pandas as pd
import pytest

from outbreak.experiment.corrections import methods_for, run_corrections
from outbreak.experiment.pipeline import benchmark_rows, forecast_rows, simulate, trace_scores
from outbreak.metrics import paired_differences
from outbreak.policy.rules import MaxAge
from outbreak.scenario import LinkSpec, Scenario
from outbreak.sim.world import prepare_run
from scripts.evaluate_corrections import main as evaluate_corrections
from scripts.evaluate_policies import main as evaluate_policies
from scripts.train_dqn import main as train_dqn_script


def _scenario(path, **values):
    return Scenario(**{"name": "test", "default_link": LinkSpec((0.3, 0.8), (0.3, 0.9)), "data_path": path, **values})


def test_a_run_repeats_exactly(outbreak_csv):
    scenario = _scenario(outbreak_csv)
    first, second = (simulate(prepare_run(scenario, "sms", 4), "sms", methods=["ar", "staleness_sms"], horizon_weeks=2) for _ in range(2))
    for method in first.mean:
        np.testing.assert_array_equal(first.mean[method], second.mean[method])
    pd.testing.assert_frame_equal(first.rises, second.rises)


def test_with_no_outages_every_method_sees_the_same_data(outbreak_csv):
    # Under the ideal network data is never stale and there is no SMS, so every
    # method except leaving out the last week must give the same forecasts
    trace = simulate(prepare_run(_scenario(outbreak_csv), "ideal", 0), "ideal", methods=["ar", "no_correction", "nowcast", "staleness"], horizon_weeks=2)
    for method in ("no_correction", "nowcast", "staleness"):
        np.testing.assert_allclose(trace.mean[method], trace.mean["ar"])
    assert (trace.age == 0).all()


def test_forecast_rows_line_up_with_the_truth(outbreak_csv):
    trace = simulate(prepare_run(_scenario(outbreak_csv), "direct", 0), "direct", horizon_weeks=2)
    rows = forecast_rows(trace, "ar")
    assert len(rows) == len(trace.origins) * len(trace.zones) * 2
    truth = pd.DataFrame(trace.truth, index=trace.dates, columns=trace.zones)
    row = rows[(rows["week"] == 2)].iloc[5]
    start = row["date"] + pd.Timedelta(days=8)
    assert row["y_true"] == truth.loc[start : start + pd.Timedelta(days=6), row["zone"]].sum()
    zero = benchmark_rows(trace, "always_zero")
    assert (zero["y_pred"] == 0).all() and (zero["y_true"] == rows["y_true"]).all()


def test_a_policy_under_a_budget_is_scored_like_any_run(outbreak_csv):
    trace = simulate(prepare_run(_scenario(outbreak_csv), "relay_sms", 0), "relay_sms", policy=MaxAge(), budget=1, horizon_weeks=2)
    assert trace.updated.sum(axis=1).max() <= 4  # one zone per day, plus hub batches arriving
    scores = trace_scores(trace, ["ar"])
    assert {"aoi_mean", "mae_ar", "wis_ar", "wis_week2_ar", "false_decline_rate_ar", "detection_delay_mean"} <= set(scores)


def test_the_sms_methods_only_run_where_there_is_sms():
    assert "sms_fill" not in methods_for("direct") and "staleness_sms" not in methods_for("relay")
    assert {"sms_fill", "staleness_sms"} <= set(methods_for("relay_sms"))


def test_corrections_score_all_and_stale_forecasts(outbreak_csv):
    table = run_corrections(_scenario(outbreak_csv), "sms", 0, horizon_weeks=2)
    assert set(table["subset"]) == {"all", "stale"}
    assert {"staleness", "no_correction", "persistence", "always_zero"} <= set(table["method"])
    stale, everything = (table[(table["subset"] == subset) & (table["method"] == "staleness") & (table["week"] == 1)]["rows"].iloc[0] for subset in ("stale", "all"))
    assert stale <= everything


def test_paired_differences_line_the_seeds_up():
    table = pd.DataFrame({"seed": [0, 1, 2] * 2, "method": ["a"] * 3 + ["b"] * 3, "wis": [1.0, 5.0, 3.0, 1.1, 5.1, 3.1]})
    row = paired_differences(table.assign(group="g"), ["group"], "method", "a", "wis").iloc[0]
    assert row["difference"] == pytest.approx(0.1) and row["beyond_noise"]


def test_the_rq2_and_rq3_scripts_write_their_tables(outbreak_csv, tmp_path):
    scenario = tmp_path / "scenario.json"
    scenario.write_text(json.dumps({"name": "four_zones", "data": {"path": str(outbreak_csv), "provinces": ["North Kivu", "Ituri"]}}), encoding="utf-8")
    evaluate_corrections(["--scenario", str(scenario), "--setup", "sms", "--seed", "0", "1", "--workers", "1", "--output-dir", str(tmp_path / "corrections")])
    for name in ("scores", "summary", "paired"):
        assert (tmp_path / "corrections" / f"{name}.csv").exists()

    dqn = tmp_path / "dqn"
    train_dqn_script(["--scenario", str(scenario), "--reward", "A", "--runs", "1", "--episodes", "2", "--budget", "1", "--train-seeds", "100", "--workers", "1", "--output-dir", str(dqn)])
    assert (dqn / "models" / "dqn_A_run0.npz").exists()
    evaluate_policies(["--scenario", str(scenario), "--setup", "direct", "--seed", "0", "1", "--budget", "1", "--rules", "max_age", "random", "--models", str(dqn / "models"), "--workers", "1", "--output-dir", str(tmp_path / "policies")])
    summary = pd.read_csv(tmp_path / "policies" / "summary.csv")
    assert set(summary["policy"]) == {"unlimited", "max_age", "random", "dqn_A"}
    assert (tmp_path / "policies" / "paired.csv").exists()

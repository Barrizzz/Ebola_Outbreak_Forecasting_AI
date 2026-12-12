import json

import pandas as pd
import pytest

from outbreak.config import DEFAULT_CONFIG
from outbreak.metrics import ci95_half_width
from scripts import (
    explain_policies,
    run_capacity_sweep,
    run_rq1,
    run_rq2,
    run_rq3,
    train_dqn,
)


@pytest.fixture
def small_config(outbreak_csv, tmp_path):
    """The real config, cut down to four zones and two episodes."""
    scenario = tmp_path / "scenario.json"
    data = {"path": str(outbreak_csv), "provinces": ["North Kivu", "Ituri"]}
    scenario.write_text(
        json.dumps({"name": "four_zones", "data": data}), encoding="utf-8"
    )
    raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw |= {
        "scenarios": [str(scenario)],
        "policy_scenario": str(scenario),
        "setups": ["direct", "sms"],
        "daily_capacity": 1,
    }
    raw["dqn"] |= {"runs": 1, "episodes": 2, "train_seeds": [100]}
    path = tmp_path / "experiments.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _main(script, config, out, *options):
    script.main(
        [
            "--config",
            str(config),
            "--seeds",
            "0",
            "1",
            "--workers",
            "1",
            "--out",
            str(out),
            *options,
        ]
    )
    return {path.stem: pd.read_csv(path) for path in out.glob("*.csv")}


def test_rq1_tables(small_config, tmp_path):
    tables = _main(run_rq1, small_config, tmp_path / "rq1")
    assert {"per_run", "summary", "paired", "by_week", "rises"} <= set(tables)
    assert tables["summary"]["setup"].tolist() == [
        "ideal",
        "direct",
        "sms",
        "always_zero",
    ]
    direct = tables["per_run"].query("setup == 'direct'")["wis"].to_numpy()
    row = tables["summary"].set_index("setup").loc["direct"]
    assert row["wis"] == pytest.approx(direct.mean())
    assert row["wis_ci95"] == pytest.approx(ci95_half_width(direct))


def test_every_summary_has_intervals_and_paired_differences(small_config, tmp_path):
    tables = _main(run_rq1, small_config, tmp_path / "rq1")
    for summary, paired in (("summary", "paired"), ("by_week", "by_week_paired")):
        assert tables[summary]["wis_ci95"].notna().any()
        assert set(tables[paired]["vs"]) == {"direct"}
        assert {"difference", "ci95", "beyond_noise"} <= set(tables[paired])


def test_zone_tables_add_up_to_the_overall_scores(small_config, tmp_path):
    tables = _main(run_rq1, small_config, tmp_path / "rq1")
    zones = tables["zones"].query("setup == 'sms'")
    overall = tables["summary"].set_index("setup").loc["sms"]
    assert len(zones) == 4
    assert zones["data_age"].mean() == pytest.approx(overall["aoi_mean"])
    assert zones["missed_rises"].sum() == pytest.approx(overall["missed_rises"])


def test_rq2_tables(small_config, tmp_path):
    tables = _main(run_rq2, small_config, tmp_path / "rq2")
    assert set(tables) == {"scores", "summary", "paired", "by_week_paired"}
    assert set(tables["summary"].query("subset == 'all'")["seeds"]) == {2}


def test_the_sweep_compares_every_capacity_with_max_age(small_config, tmp_path):
    options = ["--models", str(tmp_path / "none"), "--capacities", "1", "4"]
    tables = _main(run_capacity_sweep, small_config, tmp_path / "sweep", *options)
    sweep = tables["capacity_sweep"]
    assert not sweep.duplicated(["setup", "daily_capacity", "policy", "metric"]).any()
    assert sweep.query("policy == 'unlimited'")["daily_capacity"].isna().all()
    ages = sweep.query("metric == 'aoi_mean' and setup == 'direct'")
    ages = ages.set_index(["policy", "daily_capacity"])["mean"]
    # Four slots for four zones is the same as no limit
    assert ages["max_age", 4] == pytest.approx(ages["unlimited"].iloc[0])
    assert ages["max_age", 1] > ages["max_age", 4]
    gaps = sweep.query("policy == 'max_weight'")
    assert gaps["vs_max_age"].notna().any() and gaps["vs_max_age_ci95"].notna().any()


def test_rq3_trains_then_compares(small_config, tmp_path):
    models = ["--models", str(tmp_path / "models")]
    _main(train_dqn, small_config, tmp_path / "dqn", *models)
    tables = _main(run_rq3, small_config, tmp_path / "rq3", *models)
    assert {"unlimited", "max_age", "random", "dqn_A", "dqn_B"} <= set(
        tables["summary"]["policy"]
    )
    assert set(tables["paired"]["vs"]) == {"max_age", "dqn_A", "dqn_B"}
    with pytest.raises(ValueError, match="used to train"):
        _main(run_rq3, small_config, tmp_path / "rq3", *models, "--seeds", "100")


def test_the_focus_table_splits_age_by_moving_zones(small_config, tmp_path):
    models = ["--models", str(tmp_path / "none")]
    tables = _main(explain_policies, small_config, tmp_path / "focus", *models)
    summary = tables["summary"].set_index(["setup", "policy"])
    assert (summary.loc["direct", "sms_share_of_syncs"] == 0).all()
    assert summary.loc[("sms", "max_age_sms"), "sms_share_of_syncs"] > 0
    ages = summary[["age_moving_zones", "age_other_zones"]]
    assert ages.notna().all(axis=None) and (ages >= 0).all(axis=None)

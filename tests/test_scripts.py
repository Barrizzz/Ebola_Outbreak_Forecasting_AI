import json

import pandas as pd
import pytest

from outbreak.config import DEFAULT_CONFIG
from outbreak.metrics import ci95_half_width
from scripts import make_paper, run_rq1, run_rq2, run_rq3, train_dqn


@pytest.fixture
def small_config(outbreak_csv, tmp_path):
    """The real config, cut down to four zones, two setups and two episodes."""
    data = {"path": str(outbreak_csv), "provinces": ["North Kivu", "Ituri"]}
    base = tmp_path / "four_zones.json"
    base.write_text(
        json.dumps({"name": "baseline", "description": "test", "data": data}), "utf-8"
    )
    lost = tmp_path / "four_zones_sms_loss.json"
    lost.write_text(
        json.dumps({"extends": base.name, "network": {"sms_loss_prob": 0.5}}), "utf-8"
    )
    raw = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw |= {
        "rq1_scenarios": [str(base), str(lost)],
        "rq2_scenarios": [str(base)],
        "rq3_scenarios": {str(base): ["direct", "sms"]},
        "sweep_setups": ["direct", "sms"],
        "train_scenario": str(base),
        "setups": ["direct", "sms"],
        "daily_capacity": 1,
        "capacities": [1, 4],
    }
    raw["dqn"] |= {"runs": 1, "episodes": 2, "train_seeds": [100]}
    path = tmp_path / "experiments.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def _main(script, config, out, *options):
    common = ["--config", str(config), "--seeds", "0", "1", "--workers", "1"]
    script.main([*common, "--out", str(out), *options])
    return {path.stem: pd.read_csv(path) for path in out.glob("*.csv")}


def test_rq1_tables(small_config, tmp_path):
    tables = _main(run_rq1, small_config, tmp_path / "rq1")
    assert set(tables) == {"runs", "summary", "paired", "zones"}
    setups = tables["summary"].groupby("scenario", sort=False)["setup"].agg(list)
    # A variant that only loses texts runs only the setups that text
    assert setups.to_dict() == {
        "baseline": ["ideal", "direct", "sms"],
        "four_zones_sms_loss": ["sms"],
    }
    direct = tables["runs"].query("scenario == 'baseline' and setup == 'direct'")
    row = tables["summary"].set_index(["scenario", "setup"]).loc["baseline", "direct"]
    assert row["wis"] == pytest.approx(direct["wis"].mean())
    assert row["wis_ci95"] == pytest.approx(ci95_half_width(direct["wis"].to_numpy()))
    assert set(tables["paired"]["vs"]) == {"direct"}
    assert {"difference", "ci95", "beyond_noise"} <= set(tables["paired"])


def test_zone_tables_add_up_to_the_overall_scores(small_config, tmp_path):
    tables = _main(run_rq1, small_config, tmp_path / "rq1")
    zones = tables["zones"].query("scenario == 'baseline' and setup == 'sms'")
    overall = tables["summary"].set_index(["scenario", "setup"]).loc["baseline", "sms"]
    assert len(zones) == 4 and set(zones["province"]) == {"North Kivu", "Ituri"}
    assert zones["data_age"].mean() == pytest.approx(overall["aoi_mean"])
    assert zones["missed_rises"].sum() == pytest.approx(overall["missed_rises"])


def test_rq2_tables(small_config, tmp_path):
    tables = _main(run_rq2, small_config, tmp_path / "rq2")
    assert set(tables) == {"runs", "summary", "paired"}
    assert set(tables["summary"].query("subset == 'all'")["seeds"]) == {2}
    paired = tables["paired"]
    assert set(paired["vs"]) == {"staleness", "staleness_sms"}
    assert set(paired.query("vs == 'staleness_sms'")["setup"]) == {"sms"}


def test_rq3_trains_then_compares_at_every_capacity(small_config, tmp_path):
    models = ["--models", str(tmp_path / "models")]
    train_dqn.main(["--config", str(small_config), "--workers", "1", *models])
    assert (tmp_path / "models" / "capacity_4" / "training_log.csv").exists()
    tables = _main(run_rq3, small_config, tmp_path / "rq3", *models)
    summary = tables["summary"].set_index(["setup", "daily_capacity", "policy"])
    main, other = (
        set(summary.loc["direct", 1].index),
        set(summary.loc["direct", 4].index),
    )
    assert {"unlimited", "max_age", "random", "dqn_A", "dqn_B"} <= main
    # Away from the main capacity, the strongest rules and Reward A only; and
    # without SMS, SMS-first is max-age again, so it is not run
    assert "max_age_sms" not in main
    assert other == {"unlimited", "max_age", "max_weight", "dqn_A"}
    texting = set(summary.loc["sms", 4].index)
    assert texting == {"unlimited", "max_age", "max_age_sms", "max_weight", "dqn_A"}
    # Four slots for four zones is the same as no limit
    ages = summary["aoi_mean"]
    assert ages["direct", 4, "max_age"] == pytest.approx(ages["direct", 4, "unlimited"])
    assert ages["direct", 1, "max_age"] > ages["direct", 4, "max_age"]
    assert set(tables["paired"]["vs"]) == {"max_age", "dqn_A"}
    zones = tables["zones"]
    assert {"dqn_A", "dqn_A_run0", "unlimited"} <= set(zones["policy"])
    with pytest.raises(ValueError, match="used to train"):
        _main(run_rq3, small_config, tmp_path / "rq3", *models, "--seeds", "100")


def test_rq3_splits_data_age_by_moving_zones(small_config, tmp_path):
    options = ["--models", str(tmp_path / "none"), "--capacities", "1"]
    summary = _main(run_rq3, small_config, tmp_path / "rq3", *options)["summary"]
    summary = summary.set_index(["setup", "policy"])
    assert (summary.loc["direct", "sms_share_of_syncs"].drop("unlimited") == 0).all()
    assert summary.loc[("sms", "max_age_sms"), "sms_share_of_syncs"] > 0
    ages = summary[["age_moving_zones", "age_other_zones"]]
    assert ages.notna().all(axis=None) and (ages >= 0).all(axis=None)


def test_the_paper_is_drawn_from_the_tables(small_config, tmp_path):
    _main(run_rq1, small_config, tmp_path / "rq1")
    _main(run_rq2, small_config, tmp_path / "rq2")
    _main(run_rq3, small_config, tmp_path / "rq3", "--models", str(tmp_path / "none"))
    make_paper.main(["--results", str(tmp_path), "--config", str(small_config)])
    assert (tmp_path / "fig2_moving_zone_age.png").exists()
    assert (tmp_path / "fig3_detection_delay.png").exists()
    tables = (tmp_path / "paper_tables.md").read_text(encoding="utf-8")
    assert "Table IV" in tables and "max-age" in tables

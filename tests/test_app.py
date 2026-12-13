"""The Streamlit tool: its helpers (app/runner.py) and the app itself, run headless."""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import runner


def _settings(**changes):
    settings = {
        "provinces": ["North Kivu", "Ituri"],
        "setup": "sms",
        "seed": 0,
        "internet": [0.3, 0.8],
        "phone": [0.3, 0.9],
        "spells": True,
        "delay_mean": 1.0,
        "dead": [],
        "phone_only": [],
        "full": [],
        "events": [],
        "policy": runner.NO_LIMIT,
        "daily_capacity": 2,
    }
    return {**settings, **changes}


def test_zones_and_provinces_are_read_from_the_file(outbreak_csv):
    assert runner.provinces_in(outbreak_csv) == ["Ituri", "North Kivu"]
    assert runner.zones_in(outbreak_csv, ["Ituri"]) == {
        "Charlie": "Ituri",
        "Delta": "Ituri",
    }


def test_sidebar_choices_become_a_scenario(outbreak_csv):
    settings = _settings(
        dead=["Alpha"],
        phone_only=["Ituri"],
        events=[
            {
                "type": "Blackout",
                "targets": "Bravo, Delta",
                "start": "2020-01-10",
                "days": 3,
            },
            {
                "type": "Server failure",
                "targets": None,
                "start": "2020-02-01",
                "days": 2,
            },
        ],
        spells=False,
    )
    scenario = runner.build_scenario(settings, outbreak_csv)
    assert [target for target, _ in scenario.overrides] == ["Alpha", "Ituri"]
    assert [event.kind for event in scenario.events] == ["blackout", "server_down"]
    assert scenario.events[0].targets == ("Bravo", "Delta")
    assert scenario.outage_spells == ()


def test_a_cut_zone_never_reaches_the_office(outbreak_csv):
    result = runner.run(_settings(dead=["Alpha"]), outbreak_csv)
    alpha = result.trace.zones.index("Alpha")
    assert not result.trace.updated[:, alpha].any()
    assert (result.levels["Alpha"] == 0).all()


def test_a_connectivity_file_cuts_a_zone_on_the_days_given(outbreak_csv):
    days = pd.date_range("2020-01-05", "2020-01-20").date
    table = pd.DataFrame({"date": days, "zone": "Bravo", "level": "none"})
    result = runner.run(_settings(), outbreak_csv, table)
    assert (
        result.levels.loc[
            pd.Timestamp("2020-01-05") : pd.Timestamp("2020-01-20"), "Bravo"
        ]
        == 0
    ).all()


def test_the_downloaded_connectivity_file_reproduces_the_run(outbreak_csv):
    first = runner.run(_settings(), outbreak_csv)
    table = pd.read_csv(io.StringIO(runner.connectivity_csv(first)))
    again = runner.run(
        _settings(seed=5), outbreak_csv, table
    )  # a different seed, forced to the same links
    pd.testing.assert_frame_equal(first.levels, again.levels, check_names=False)


def test_the_snapshot_has_one_row_per_zone(outbreak_csv):
    result = runner.run(_settings(), outbreak_csv)
    snapshot = runner.zone_snapshot(result, result.trace.dates[30], "staleness_sms")
    assert len(snapshot) == 4 and set(snapshot["connection"]) <= {
        "cut",
        "phone only",
        "internet",
    }
    assert (snapshot["data age (days)"] >= 0).all()


@pytest.mark.parametrize("tree", [False, True])
def test_the_network_picture_links_every_zone(tree):
    zone_hubs = {"A": "P", "B": "P", "C": "Q"}
    nodes, lines = runner.network_layout(list(zone_hubs), zone_hubs, tree)
    assert len(nodes) == 1 + 3 + (2 if tree else 0)
    assert len(lines) == 3 + (2 if tree else 0)
    zones = nodes[nodes["kind"] == "zone"]
    np.testing.assert_allclose(
        np.hypot(zones["x"], zones["y"]), 1.0
    )  # zones on the outer circle


def test_a_zones_history_lines_the_forecast_up_with_its_target(outbreak_csv):
    result = runner.run(_settings(), outbreak_csv)
    history = runner.zone_history(result, "Alpha", "ar")
    assert set(history["line"]) == {
        "true cases",
        "office's view",
        "forecast (made 7 days earlier)",
    }
    first_forecast = history[history["line"] == "forecast (made 7 days earlier)"][
        "date"
    ].min()
    assert first_forecast == result.trace.dates[7]


def test_rules_and_trained_models_are_offered():
    choices = runner.policy_choices()
    assert choices[0] == runner.NO_LIMIT and "Rule: max_age" in choices
    if runner.trained_capacities():
        assert any(choice.startswith("DQN: ") for choice in choices)


def test_the_dqn_follows_the_daily_capacity(monkeypatch, tmp_path):
    for capacity in [2, 8]:
        (tmp_path / f"capacity_{capacity}").mkdir()
        (tmp_path / f"capacity_{capacity}" / "dqn_A_run0.pt").touch()
    (tmp_path / "capacity_4").mkdir()  # no agents in it
    monkeypatch.setattr(runner, "MODELS", tmp_path)
    assert runner.trained_capacities() == [2, 8]
    assert [runner.agents_capacity(k) for k in [1, 2, 5, 6, 29]] == [2, 2, 2, 8, 8]
    assert "DQN: dqn_A_run0" in runner.policy_choices(6)


def test_a_policy_runs_under_the_daily_capacity(outbreak_csv):
    result = runner.run(
        _settings(policy="Rule: max_age", daily_capacity=1), outbreak_csv
    )
    assert result.scores["syncs"] <= len(result.trace.dates)


@pytest.mark.slow
def test_the_app_opens_and_reacts_to_the_sidebar():
    # Opens the real app headless on the built-in data, then changes the sync
    # policy to the trained DQN and the setup to the tree with SMS
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(APP / "main.py"), default_timeout=300)
    app.run()
    assert not app.exception
    assert [metric.label for metric in app.metric][:2] == [
        "Data age (average)",
        "Forecast error (WIS)",
    ]
    dqn = next(
        (choice for choice in runner.policy_choices() if choice.startswith("DQN: ")),
        "Rule: max_age",
    )
    app.sidebar.selectbox[1].set_value(dqn)
    app.sidebar.selectbox[0].set_value("relay_sms")
    app.run()
    assert not app.exception
    assert "capacity 4/day" in app.subheader[0].value
    capacity = next(s for s in app.sidebar.slider if s.label.startswith("Daily capacity"))
    capacity.set_value(8)
    app.run()
    assert not app.exception
    assert "capacity 8/day" in app.subheader[0].value


@pytest.mark.slow
def test_the_compare_tab_lists_every_setup():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(APP / "main.py"), default_timeout=300)
    app.run()
    next(
        button
        for button in app.button
        if button.label.startswith("Compare the four setups")
    ).click()
    app.run()
    assert not app.exception
    tables = [frame.value for frame in app.dataframe if "run" in frame.value.columns]
    assert len(tables) == 1
    table = tables[0]
    assert table["run"].tolist() == [
        runner.SETUPS[name] for name in ["ideal", "direct", "sms", "relay", "relay_sms"]
    ]

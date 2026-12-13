import json

import pytest

from outbreak.config import load_config
from outbreak.scenarios import Event, LinkSpec, Scenario, load_scenario

PROVINCES = {"A1": "North", "A2": "North", "B1": "South", "B2": "South"}


def _scenario(**values):
    return Scenario(**{"name": "test", **values})


def test_same_seed_gives_the_same_connectivity():
    scenario = _scenario()
    assert scenario.link_probs(PROVINCES, 3) == scenario.link_probs(PROVINCES, 3)
    assert scenario.link_probs(PROVINCES, 3) != scenario.link_probs(PROVINCES, 4)


def test_values_stay_inside_the_ranges():
    internet, phone_only = _scenario(
        default_link=LinkSpec((0.3, 0.9), (0.5, 0.5))
    ).link_probs(PROVINCES, 0)
    for zone in PROVINCES:
        assert 0.3 <= internet[zone] <= 0.9
        # phone signal on half the days without internet
        assert phone_only[zone] == pytest.approx(0.5 * (1 - internet[zone]))


def test_overriding_one_zone_leaves_the_others_unchanged():
    plain = _scenario().link_probs(PROVINCES, 0)
    changed = _scenario(
        overrides=(("A1", LinkSpec((0.0, 0.0), (0.0, 0.0))),)
    ).link_probs(PROVINCES, 0)
    assert changed[0]["A1"] == 0.0 and changed[1]["A1"] == 0.0
    for zone in ["A2", "B1", "B2"]:
        assert changed[0][zone] == plain[0][zone] and changed[1][zone] == plain[1][zone]


def test_presets_by_province_and_area(tmp_path):
    path = tmp_path / "presets.json"
    overrides = {"South": "phone_only", "pair": "full"}
    path.write_text(
        json.dumps(
            {"connectivity": {"areas": {"pair": ["A2", "B2"]}, "overrides": overrides}}
        ),
        encoding="utf-8",
    )
    internet, phone_only = load_scenario(path).link_probs(PROVINCES, 0)
    assert (internet["B1"], phone_only["B1"]) == (0.0, 1.0)
    assert (internet["B2"], phone_only["B2"]) == (1.0, 0.0)  # later override wins
    assert (internet["A2"], phone_only["A2"]) == (1.0, 0.0)


def test_unknown_targets_are_reported():
    with pytest.raises(ValueError, match="Nowhere"):
        _scenario(
            overrides=(("Nowhere", LinkSpec((0.0, 0.0), (0.0, 0.0))),)
        ).link_probs(PROVINCES, 0)
    with pytest.raises(ValueError, match="Ghost"):
        _scenario(areas={"bad": ("A1", "Ghost")}).zones_in("bad", PROVINCES)


@pytest.mark.parametrize(
    "values",
    [
        {"default_link": LinkSpec((0.9, 0.3), (0.0, 0.0))},
        {"events": (Event("earthquake", "2020-01-01", 3),)},
        {"events": (Event("blackout", "2020-01-01", 3),)},
        {"events": (Event("server_down", "not a date", 3),)},
        {"short_session_days": 0},
    ],
)
def test_invalid_scenarios_are_rejected(values):
    with pytest.raises(ValueError):
        _scenario(**values)


def test_load_fills_missing_fields_with_defaults(tmp_path):
    path = tmp_path / "small.json"
    path.write_text(
        json.dumps(
            {"connectivity": {"overrides": {"A1": "dead", "B1": {"internet": 0.5}}}}
        ),
        encoding="utf-8",
    )
    scenario = load_scenario(path)
    assert scenario.name == "small"
    assert scenario.overrides[0] == ("A1", LinkSpec((0.0, 0.0), (0.0, 0.0)))
    assert scenario.overrides[1] == (
        "B1",
        LinkSpec((0.5, 0.5), (0.4, 0.8)),
    )  # phone signal keeps the default range
    assert scenario.events == ()


def test_unknown_preset_is_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"connectivity": {"overrides": {"A1": "sleepy"}}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="sleepy"):
        load_scenario(path)


SHIPPED = sorted(load_config().train_scenario.parent.glob("*.json"))


@pytest.mark.parametrize("path", SHIPPED, ids=lambda path: path.stem)
def test_shipped_scenarios_load(path):
    scenario = load_scenario(path)
    assert scenario.name == path.stem
    assert scenario.description


def test_a_variant_changes_only_what_it_lists(tmp_path):
    base = {
        "name": "base",
        "connectivity": {"overrides": {"A1": "dead"}},
        "network": {"hub_lag_days": 2},
        "events": [{"type": "server_down", "start": "2020-01-02", "days": 1}],
    }
    (tmp_path / "base.json").write_text(json.dumps(base), encoding="utf-8")
    variant = {"extends": "base.json", "network": {"sms_loss_prob": 0.3}, "events": []}
    (tmp_path / "variant.json").write_text(json.dumps(variant), encoding="utf-8")
    scenario = load_scenario(tmp_path / "variant.json")
    assert scenario.name == "variant"  # never the parent's name
    assert scenario.sms_loss_prob == 0.3 and scenario.hub_lag_days == 2
    assert scenario.overrides == load_scenario(tmp_path / "base.json").overrides
    assert scenario.events == ()  # lists replace, they do not merge

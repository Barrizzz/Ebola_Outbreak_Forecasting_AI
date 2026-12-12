import pandas as pd
import pytest

from outbreak.network import (
    Level,
    ResolvedEvent,
    always_connected,
    draw_schedule,
    prepare_world,
    with_events,
    with_levels,
    with_spells,
)
from outbreak.scenarios import LinkSpec, Scenario, Spell

DATES = pd.date_range("2020-01-01", periods=200)
ZONES = {"A": 0.6, "B": 0.3}
SMS = {"A": 0.25, "B": 0.4}


def _schedule(seed=0, short=0.3):
    return draw_schedule(DATES, ZONES, SMS, ["hub1", "hub2"], 0.9, short, seed)


def _server_failure(start, days):
    return ResolvedEvent("server", pd.Timestamp(start), days, None)


def test_same_seed_gives_the_same_schedule():
    first, second = _schedule(1), _schedule(1)
    pd.testing.assert_frame_equal(first.levels, second.levels)
    pd.testing.assert_frame_equal(first.short_session, second.short_session)
    pd.testing.assert_frame_equal(first.hub_up, second.hub_up)


def test_level_shares_follow_the_probabilities():
    levels = draw_schedule(
        pd.date_range("2020-01-01", periods=20000), ZONES, SMS, ["hub"], 0.9, 0.3, 0
    ).levels
    for zone, internet in ZONES.items():
        shares = levels[zone].value_counts(normalize=True)
        assert shares[Level.INTERNET] == pytest.approx(internet, abs=0.02)
        assert shares[Level.SMS] == pytest.approx(SMS[zone], abs=0.02)


def test_probabilities_above_one_are_rejected():
    with pytest.raises(ValueError):
        draw_schedule(DATES, {"A": 0.8}, {"A": 0.5}, ["hub"], 0.9, 0.3, 0)


def test_blackout_cuts_only_the_named_zones_for_the_given_days():
    schedule = with_events(
        _schedule(), [ResolvedEvent("cut", pd.Timestamp("2020-01-10"), 4, ["A"])]
    )
    window = (DATES >= "2020-01-10") & (DATES < "2020-01-14")
    assert schedule.levels.loc[window, "A"].eq(Level.NONE).all()
    pd.testing.assert_series_equal(
        schedule.levels.loc[~window, "A"], _schedule().levels.loc[~window, "A"]
    )
    pd.testing.assert_series_equal(schedule.levels["B"], _schedule().levels["B"])


def test_server_failure_and_events_outside_the_calendar():
    schedule = with_events(_schedule(), [_server_failure("2020-02-01", 7)])
    assert (~schedule.server_up).sum() == 7
    outside = with_events(_schedule(), [_server_failure("2030-01-01", 7)])
    assert outside.server_up.all()


def test_always_connected_has_no_outages():
    schedule = always_connected(
        with_events(_schedule(), [_server_failure("2020-01-01", 10)])
    )
    assert schedule.levels.eq(Level.INTERNET).all().all()
    assert not schedule.short_session.any().any()
    assert schedule.hub_up.all().all() and schedule.server_up.all()


def test_a_connectivity_file_overrides_the_drawn_levels():
    dates = pd.date_range("2020-01-01", periods=5)
    schedule = draw_schedule(
        dates, {"A": 1.0, "B": 1.0}, {"A": 0.0, "B": 0.0}, ["H"], 1.0, 0.0, seed=0
    )
    table = pd.DataFrame(
        {
            "date": [
                "2020-01-02",
                "2020-01-03",
                "2021-01-01",
            ],  # the last day is outside the data: ignored
            "zone": ["A", "A", "A"],
            "level": ["none", "Phone", "internet"],
        }
    )
    levels = with_levels(schedule, table).levels
    assert levels["A"].tolist() == [
        Level.INTERNET,
        Level.NONE,
        Level.SMS,
        Level.INTERNET,
        Level.INTERNET,
    ]
    assert (
        levels["B"] == Level.INTERNET
    ).all()  # zones not in the file keep their draw
    with pytest.raises(ValueError, match="not in the data"):
        with_levels(schedule, table.assign(zone="Typo"))
    with pytest.raises(ValueError, match="Unknown connection level"):
        with_levels(schedule, table.assign(level="carrier pigeon"))
    with pytest.raises(ValueError, match="needs the columns"):
        with_levels(schedule, table.drop(columns="level"))


def test_spells_cut_every_connection_for_their_length():
    schedule = draw_schedule(
        DATES, {"A": 1.0, "B": 1.0}, {"A": 0.0, "B": 0.0}, ["H"], 1.0, 0.0, seed=0
    )
    cut = (
        with_spells(schedule, [Spell("long", 30.0, 5, 5)], seed=1).levels == Level.NONE
    )
    assert cut.any().all()
    for zone in cut:
        stretches = cut[zone].groupby((~cut[zone]).cumsum()).sum()
        unfinished = cut[zone].iloc[-1]
        assert (stretches[stretches > 0].iloc[: -1 if unfinished else None] >= 5).all()


def test_every_setup_faces_the_same_network(outbreak_csv):
    scenario = Scenario(
        name="test",
        default_link=LinkSpec((0.3, 0.7), (0.3, 0.9)),
        data_path=outbreak_csv,
    )
    direct, relay = (
        prepare_world(scenario, setup, 3) for setup in ("direct", "relay_sms")
    )
    pd.testing.assert_frame_equal(direct.schedule.levels, relay.schedule.levels)
    pd.testing.assert_frame_equal(direct.reported, relay.reported)
    other = prepare_world(scenario, "direct", 4)
    assert not direct.schedule.levels.equals(other.schedule.levels)


def test_sms_loss_leaves_every_other_draw_alone(outbreak_csv):
    safe, lossy = (
        prepare_world(
            Scenario(name="test", data_path=outbreak_csv, sms_loss_prob=chance),
            "sms",
            3,
        )
        for chance in (0.0, 0.3)
    )
    assert not safe.schedule.sms_lost.any(axis=None)
    assert 0.2 < lossy.schedule.sms_lost.to_numpy().mean() < 0.4
    pd.testing.assert_frame_equal(safe.schedule.levels, lossy.schedule.levels)
    pd.testing.assert_frame_equal(safe.reported, lossy.reported)

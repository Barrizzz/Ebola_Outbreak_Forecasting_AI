import pandas as pd
import pytest

from outbreak.sim.outages import Level, always_connected, draw_schedule, with_blackout, with_server_failure

DATES = pd.date_range("2020-01-01", periods=200)
ZONES = {"A": 0.6, "B": 0.3}
SMS = {"A": 0.25, "B": 0.4}


def _schedule(seed=0, short=0.3):
    return draw_schedule(DATES, ZONES, SMS, ["hub1", "hub2"], 0.9, short, seed)


def test_same_seed_gives_the_same_schedule():
    first, second = _schedule(1), _schedule(1)
    pd.testing.assert_frame_equal(first.levels, second.levels)
    pd.testing.assert_frame_equal(first.short_session, second.short_session)
    pd.testing.assert_frame_equal(first.hub_up, second.hub_up)


def test_level_shares_follow_the_probabilities():
    levels = draw_schedule(pd.date_range("2020-01-01", periods=20000), ZONES, SMS, ["hub"], 0.9, 0.3, 0).levels
    for zone in ZONES:
        shares = levels[zone].value_counts(normalize=True)
        assert shares[Level.INTERNET] == pytest.approx(ZONES[zone], abs=0.02)
        assert shares[Level.SMS] == pytest.approx(SMS[zone], abs=0.02)


def test_probabilities_above_one_are_rejected():
    with pytest.raises(ValueError):
        draw_schedule(DATES, {"A": 0.8}, {"A": 0.5}, ["hub"], 0.9, 0.3, 0)


def test_blackout_cuts_only_the_named_zones_for_the_given_days():
    schedule = with_blackout(_schedule(), ["A", "Unknown"], pd.Timestamp("2020-01-10"), 4)
    window = (DATES >= "2020-01-10") & (DATES < "2020-01-14")
    assert schedule.levels.loc[window, "A"].eq(Level.NONE).all()
    pd.testing.assert_series_equal(schedule.levels.loc[~window, "A"], _schedule().levels.loc[~window, "A"])
    pd.testing.assert_series_equal(schedule.levels["B"], _schedule().levels["B"])


def test_server_failure_and_events_outside_the_calendar():
    schedule = with_server_failure(_schedule(), pd.Timestamp("2020-02-01"), 7)
    assert (~schedule.server_up).sum() == 7
    outside = with_server_failure(_schedule(), pd.Timestamp("2030-01-01"), 7)
    assert outside.server_up.all()


def test_always_connected_has_no_outages():
    schedule = always_connected(with_server_failure(_schedule(), DATES[0], 10))
    assert schedule.levels.eq(Level.INTERNET).all().all()
    assert not schedule.short_session.any().any()
    assert schedule.hub_up.all().all() and schedule.server_up.all()

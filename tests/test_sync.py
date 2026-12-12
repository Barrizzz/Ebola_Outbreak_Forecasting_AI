import numpy as np
import pandas as pd
import pytest

from outbreak.network import Level, Schedule, World, prepare_world
from outbreak.scenarios import Event, LinkSpec, Scenario, Spell
from outbreak.sync import INTERNET, SKIP, SMS, SyncSimulator
from tests.reference_sync import ReferenceSync

NONE, PHONE, NET = Level.NONE, Level.SMS, Level.INTERNET


def _one_zone(
    setup,
    levels,
    cases,
    hub_up=True,
    server_up=True,
    short=False,
    lost=False,
    **scenario,
):
    """Run one zone through a hand-written schedule; returns the simulator and its daily data age."""
    dates = pd.date_range("2020-01-01", periods=len(levels))
    counts = pd.DataFrame({"A": cases}, index=dates)
    world = World(
        scenario=Scenario("test", LinkSpec((1.0, 1.0), (0.0, 0.0)), **scenario),
        truth=counts,
        reported=counts,
        zones=["A"],
        zone_hubs={"A": "H"},
        schedule=Schedule(
            levels=pd.DataFrame({"A": [int(level) for level in levels]}, index=dates),
            short_session=pd.DataFrame({"A": short}, index=dates),
            hub_up=pd.DataFrame({"H": hub_up}, index=dates),
            server_up=pd.Series(server_up, index=dates),
            sms_lost=pd.DataFrame({"A": lost}, index=dates),
        ),
        events=[],
    )
    sim, ages = SyncSimulator(world, setup), []
    while not sim.done:
        sim.step()
        ages.append(int(sim.day - sim.as_of[0]))
    return sim, ages


def _scenario(path, **values):
    return Scenario(
        **{
            "name": "test",
            "default_link": LinkSpec((0.3, 0.7), (0.3, 0.9)),
            "data_path": path,
            "events": (Event("server_down", "2020-02-01", 3, (), "server"),),
            "outage_spells": (Spell("medium", 20.0, 2, 4),),
            "short_session_prob": 0.4,
            "short_session_days": 2,
            "hub_link_prob": 0.7,
            "hub_lag_days": 1,
            **values,
        }
    )


def _always_online(path, **values):
    return _scenario(
        path,
        default_link=LinkSpec((1.0, 1.0), (0.0, 0.0)),
        events=(),
        outage_spells=(),
        **values,
    )


def test_direct_sends_everything_on_internet_days_only():
    sim, ages = _one_zone("direct", [NONE, PHONE, NET, NONE], [1, 2, 3, 4])
    assert sim.known[:, 0].tolist() == [1, 2, 3, 0]
    assert sim.held_cases().tolist() == [4]
    assert ages == [0, 1, 0, 1]


def test_a_short_session_sends_only_the_oldest_days():
    sim, ages = _one_zone(
        "direct", [NONE] * 4 + [NET], [1] * 5, short=True, short_session_days=3
    )
    assert sim.known[:, 0].tolist() == [1, 1, 1, 0, 0]
    assert ages[-1] == 2


def test_a_server_outage_blocks_every_sync():
    sim, _ = _one_zone("sms", [NET, PHONE, NET], [1, 1, 1], server_up=False)
    assert sim.known.sum() == 0 and sim.held_cases().tolist() == [3]


def test_a_text_is_spread_over_its_days_until_full_records_replace_it():
    sim, ages = _one_zone("sms", [NONE, NONE, PHONE], [0, 5, 2])
    assert sim.known[:, 0].tolist() == [2, 3, 2]
    assert ages[-1] == 0 and sim.held_cases().tolist() == [7]
    sim, _ = _one_zone("sms", [NONE, NONE, PHONE, NET], [0, 5, 2, 1])
    assert sim.known[:, 0].tolist() == [0, 5, 2, 1]


def test_each_text_reports_only_the_cases_since_the_previous_one():
    sim, _ = _one_zone("sms", [PHONE, NONE, PHONE, PHONE], [4, 1, 3, 0])
    assert sim.known[:, 0].tolist() == [4, 2, 2, 0]


def test_the_text_after_a_lost_one_covers_its_days_too():
    sim, ages = _one_zone("sms", [PHONE] * 3, [4, 2, 0], lost=[False, True, False])
    assert sim.known[:, 0].tolist() == [4, 1, 1]
    assert ages == [0, 1, 0]


def test_losing_every_text_is_the_same_as_having_no_sms(outbreak_csv):
    world = prepare_world(_scenario(outbreak_csv, sms_loss_prob=1.0), "sms", 0)
    sms, direct = SyncSimulator(world, "sms"), SyncSimulator(world, "direct")
    while not sms.done:
        sms.step()
        direct.step()
    np.testing.assert_array_equal(sms.known, direct.known)


def test_a_text_with_daily_counts_keeps_the_day_of_each_case():
    levels, cases = [NONE, NONE, PHONE], [0, 1, 5]
    total, _ = _one_zone("sms", levels, cases)
    daily, _ = _one_zone("sms", levels, cases, sms_daily_counts=True)
    assert total.known[:, 0].tolist() == [2, 2, 2]
    assert daily.known[:, 0].tolist() == cases


def test_the_hub_takes_internet_only_and_forwards_after_the_lag():
    sim, ages = _one_zone("relay", [PHONE, NET, NONE], [4, 1, 0], hub_lag_days=1)
    assert sim.known[:, 0].tolist() == [4, 1, 0]
    assert ages == [0, 1, 1]


def test_a_hub_keeps_data_while_its_own_link_is_down():
    sim, _ = _one_zone("relay", [NET] * 3, [1, 2, 3], hub_up=False)
    assert sim.known.sum() == 0 and sim.held_cases().tolist() == [6]


def test_texts_skip_the_hub():
    sim, ages = _one_zone("relay_sms", [NET, PHONE, NONE], [2, 3, 0], hub_lag_days=5)
    assert sim.known[:, 0].tolist() == [0, 3, 0]
    assert ages == [0, 0, 1]


def test_days_waiting_at_a_hub_are_not_reported_as_held():
    sim, _ = _one_zone("relay_sms", [NET, PHONE], [2, 3], hub_lag_days=5)
    assert sim.complete_until("all").tolist() == [0]


@pytest.mark.parametrize("setup", ["ideal", "direct", "sms", "relay", "relay_sms"])
@pytest.mark.parametrize("seed", [0, 1])
def test_the_array_simulator_matches_the_reference_every_day(outbreak_csv, setup, seed):
    scenario = _scenario(outbreak_csv)
    world = prepare_world(scenario, setup, seed)
    sim = SyncSimulator(world, setup)
    reference = ReferenceSync(
        setup,
        world.zone_hubs,
        world.schedule,
        scenario.short_session_days,
        scenario.hub_lag_days,
    )
    for day, date in enumerate(world.reported.index):
        sim.step()
        reference.step(date, world.reported.loc[date].astype(int).to_dict())
        np.testing.assert_array_equal(
            [(date - reference.office.newest[zone]).days for zone in world.zones],
            day - sim.as_of,
        )
        np.testing.assert_array_equal(
            reference.office.counts(world.reported.index)[world.zones].to_numpy(),
            sim.known,
        )
        np.testing.assert_array_equal(
            [reference.held_cases(zone) for zone in world.zones], sim.held_cases()
        )


def test_going_over_the_daily_capacity_is_an_error(outbreak_csv):
    sim = SyncSimulator(
        prepare_world(_scenario(outbreak_csv), "direct", 0), "direct", daily_capacity=1
    )
    with pytest.raises(ValueError, match="daily_capacity is 1"):
        sim.step(np.full(sim.n_zones, INTERNET))


def test_a_channel_the_connection_cannot_carry_moves_nothing(outbreak_csv):
    sim = SyncSimulator(
        prepare_world(_scenario(outbreak_csv), "sms", 0), "sms", daily_capacity=4
    )
    while not sim.done:
        level, before = sim.observe().level, sim.full_until.copy()
        sim.step(np.where(level == Level.SMS, INTERNET, SMS))
        assert (sim.full_until == before).all()


def test_feasible_channels_follow_the_connection_and_the_setup(outbreak_csv):
    world = prepare_world(_scenario(outbreak_csv), "direct", 0)
    for setup, has_sms in [("direct", False), ("relay_sms", True)]:
        seen = SyncSimulator(world, setup, daily_capacity=2).observe()
        assert seen.feasible[:, SKIP].all()
        np.testing.assert_array_equal(
            seen.feasible[:, INTERNET], seen.level == Level.INTERNET
        )
        np.testing.assert_array_equal(
            seen.feasible[:, SMS], has_sms & (seen.level >= Level.SMS)
        )


def test_a_policy_may_text_on_an_internet_day_to_skip_the_hub(outbreak_csv):
    world = prepare_world(_always_online(outbreak_csv), "relay_sms", 0)
    by_internet, by_text = (
        SyncSimulator(world, "relay_sms", daily_capacity=4) for _ in range(2)
    )
    by_internet.step(np.full(4, INTERNET))
    by_text.step(np.full(4, SMS))
    assert not by_internet.updated.any() and by_text.updated.all()

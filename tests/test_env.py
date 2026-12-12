import numpy as np
import pandas as pd
import pytest

from outbreak.scenario import Event, LinkSpec, Scenario
from outbreak.sim.env import INTERNET, SKIP, SMS, SyncEnv
from outbreak.sim.network import CentralStore
from outbreak.sim.outages import Level, Spell
from outbreak.sim.world import prepare_run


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


@pytest.mark.parametrize("setup", ["ideal", "direct", "sms", "relay", "relay_sms"])
@pytest.mark.parametrize("seed", [0, 1])
def test_without_a_budget_the_env_moves_data_exactly_like_the_designs(outbreak_csv, setup, seed):
    # The fast env must match the readable objects in designs.py on every day
    scenario = _scenario(outbreak_csv)
    world = prepare_run(scenario, setup, seed)
    env = SyncEnv(prepare_run(scenario, setup, seed), setup)
    store = CentralStore(world.zones, world.dates[0])
    for day, date in enumerate(world.dates):
        for node in world.nodes:
            node.receive(date, int(world.reported.at[date, node.zone]))
        world.design.step(date, world.nodes, store, world.schedule)
        env.step()
        ages = np.array([store.staleness(zone, date) for zone in world.zones])
        np.testing.assert_array_equal(ages, day - env.as_of)
        history = store.history()
        counts = (
            history.groupby(["date", "zone"])["cases"].sum().unstack(fill_value=0).reindex(index=world.dates, columns=world.zones, fill_value=0)
            if not history.empty
            else pd.DataFrame(0, index=world.dates, columns=world.zones)
        )
        np.testing.assert_array_equal(counts.to_numpy(), env.known)
        np.testing.assert_array_equal([world.design.held_cases(node) for node in world.nodes], env.held_cases())


def test_the_budget_is_enforced(outbreak_csv):
    env = SyncEnv(prepare_run(_scenario(outbreak_csv), "direct", 0), "direct", budget=1)
    with pytest.raises(ValueError):
        env.step(np.full(env.n_zones, INTERNET))


def test_an_action_the_connection_cannot_carry_fails(outbreak_csv):
    world = prepare_run(_scenario(outbreak_csv), "sms", 0)
    env = SyncEnv(world, "sms", budget=4)
    for day in range(env.days):
        observation = env.observe()
        # Ask for the channel the connection CANNOT carry, every day
        actions = np.where(observation.level == Level.INTERNET, SMS, INTERNET)
        actions = np.where(observation.level == Level.NONE, SMS, actions)
        before = env.full_until.copy()
        env.step(actions)
        cannot = env.levels[day] != Level.INTERNET
        assert (env.full_until[cannot] == before[cannot]).all()  # no full records by phone signal


def test_feasible_channels_follow_the_connection_and_the_setup(outbreak_csv):
    world = prepare_run(_scenario(outbreak_csv), "direct", 0)
    for setup, has_sms in [("direct", False), ("relay_sms", True)]:
        env = SyncEnv(world, setup, budget=2)
        observation = env.observe()
        assert observation.feasible[:, SKIP].all()
        np.testing.assert_array_equal(observation.feasible[:, INTERNET], observation.level == Level.INTERNET)
        assert observation.feasible[:, SMS].any() == (has_sms and (observation.level >= Level.SMS).any())


def test_sms_in_the_tree_setup_skips_the_hub(outbreak_csv):
    # On an internet day the DQN may text instead: the count reaches the office
    # today, while full records through the hub would wait out the lag
    world = prepare_run(_scenario(outbreak_csv, default_link=LinkSpec((1.0, 1.0), (0.0, 0.0)), events=(), outage_spells=()), "relay_sms", 0)
    by_internet = SyncEnv(world, "relay_sms", budget=4)
    by_sms = SyncEnv(world, "relay_sms", budget=4)
    by_internet.step(np.full(by_internet.n_zones, INTERNET))
    by_sms.step(np.full(by_sms.n_zones, SMS))
    assert not by_internet.updated.any()  # still at the hub
    assert by_sms.updated.all() and (by_sms.as_of == 0).all()


def test_spells_cut_every_connection_for_their_length():
    from outbreak.sim.outages import draw_schedule, with_spells

    dates = pd.date_range("2020-01-01", periods=200)
    schedule = draw_schedule(dates, {"A": 1.0, "B": 1.0}, {"A": 0.0, "B": 0.0}, ["H"], 1.0, 0.0, seed=0)
    cut = with_spells(schedule, [Spell("long", 30.0, 5, 5)], seed=1).levels
    assert (cut.to_numpy() == Level.NONE).any()
    # Every stretch without connection lasts at least one whole spell, unless the data ends first
    for zone in cut.columns:
        dead = (cut[zone] == Level.NONE).to_numpy()
        day = 0
        while day < dead.size:
            if dead[day]:
                end = day
                while end < dead.size and dead[end]:
                    end += 1
                assert end - day >= 5 or end == dead.size
                day = end
            day += 1


def test_days_waiting_at_a_hub_are_not_reported_as_held(outbreak_csv):
    scenario = _scenario(outbreak_csv, default_link=LinkSpec((1.0, 1.0), (0.0, 0.0)), events=(), outage_spells=(), short_session_prob=0.0, hub_lag_days=5)
    env = SyncEnv(prepare_run(scenario, "relay_sms", 0), "relay_sms", budget=4)
    env.step(np.full(env.n_zones, INTERNET))  # day 0 now waits at the hub
    env.step(np.full(env.n_zones, SMS))  # day 1 reaches the office by text
    assert (env.complete_until("all") == 0).all()

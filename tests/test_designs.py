import pandas as pd

from outbreak.sim.designs import DirectSync, RelayHub, RelaySms, SmsFallback
from outbreak.sim.network import CentralStore, Node
from outbreak.sim.outages import Level, Schedule

DATES = pd.date_range("2020-01-01", periods=6)


def _schedule(levels, short=False, hub_up=True, server_up=True):
    # One zone "A" in hub "H"; `levels` gives A's level on each day
    return Schedule(
        levels=pd.DataFrame({"A": [int(level) for level in levels]}, index=DATES[: len(levels)]),
        short_session=pd.DataFrame({"A": short}, index=DATES[: len(levels)]),
        hub_up=pd.DataFrame({"H": hub_up}, index=DATES[: len(levels)]),
        server_up=pd.Series(server_up, index=DATES[: len(levels)]),
    )


def _simulate(design, schedule, cases):
    node, store = Node("A"), CentralStore(["A"], DATES[0])
    staleness = []
    for date, count in zip(schedule.levels.index, cases):
        node.receive(date, count)
        design.step(date, [node], store, schedule)
        staleness.append(store.staleness("A", date))
    return node, store, staleness


def test_direct_sends_everything_on_internet_days_only():
    levels = [Level.NONE, Level.SMS, Level.INTERNET, Level.NONE]
    node, store, staleness = _simulate(DirectSync(3), _schedule(levels), [1, 2, 3, 4])
    assert store.history()["cases"].sum() == 6
    assert node.unsynced_cases == 4
    assert staleness == [0, 1, 0, 1]


def test_direct_short_session_sends_only_the_oldest_days():
    levels = [Level.NONE, Level.NONE, Level.NONE, Level.NONE, Level.INTERNET]
    node, store, staleness = _simulate(DirectSync(3), _schedule(levels, short=True), [1, 1, 1, 1, 1])
    assert store.history()["date"].tolist() == list(DATES[:3])
    assert node.unsynced_cases == 2
    assert staleness[-1] == 2  # newest data held is from day 2


def test_server_down_blocks_direct_sync():
    node, store, _ = _simulate(DirectSync(3), _schedule([Level.INTERNET] * 3, server_up=False), [1, 1, 1])
    assert store.history().empty
    assert node.unsynced_cases == 3


def test_sms_sends_a_spread_estimate_then_full_records_replace_it():
    levels = [Level.NONE, Level.NONE, Level.SMS, Level.INTERNET]
    design, schedule = SmsFallback(3), _schedule(levels)
    node, store = Node("A"), CentralStore(["A"], DATES[0])
    for date, count in zip(DATES[:3], [0, 5, 2]):
        node.receive(date, count)
        design.step(date, [node], store, schedule)
    assert store.history()["cases"].tolist() == [2, 3, 2]  # total 7 spread over three unsent days
    assert store.staleness("A", DATES[2]) == 0
    assert node.unsynced_cases == 7  # the full records are still waiting
    node.receive(DATES[3], 1)
    design.step(DATES[3], [node], store, schedule)
    assert store.history().set_index("date")["cases"].tolist() == [0, 5, 2, 1]


def test_each_sms_reports_only_the_cases_since_the_previous_one():
    levels = [Level.SMS, Level.NONE, Level.SMS, Level.SMS]
    design, schedule = SmsFallback(3), _schedule(levels)
    node, store = Node("A"), CentralStore(["A"], DATES[0])
    for date, count in zip(DATES[:4], [4, 1, 3, 0]):
        node.receive(date, count)
        design.step(date, [node], store, schedule)
    history = store.history().set_index("date")["cases"]
    assert history.sum() == 8  # every case counted once, never re-sent
    assert history.loc[DATES[0]] == 4  # the first SMS's estimate is kept
    assert history.loc[DATES[3]] == 0
    assert node.unsynced_cases == 8


def test_relay_reaches_the_hub_only_by_internet_and_forwards_after_the_lag():
    design = RelayHub({"A": "H"}, lag_days=1, short_session_days=3)
    schedule = _schedule([Level.SMS, Level.INTERNET, Level.NONE])
    node, store = Node("A"), CentralStore(["A"], DATES[0])
    node.receive(DATES[0], 4)
    design.step(DATES[0], [node], store, schedule)
    assert node.unsynced_cases == 4  # phone signal cannot carry full records to the hub
    node.receive(DATES[1], 1)
    design.step(DATES[1], [node], store, schedule)
    assert store.history().empty  # at the hub, waiting out the lag
    assert design.held_cases(node) == 5
    node.receive(DATES[2], 0)
    design.step(DATES[2], [node], store, schedule)
    assert store.history()["cases"].sum() == 5
    assert store.staleness("A", DATES[2]) == 1  # the newest data is from day 1


def test_relay_short_session_hands_over_only_the_oldest_days():
    design = RelayHub({"A": "H"}, lag_days=0, short_session_days=2)
    schedule = _schedule([Level.NONE, Level.NONE, Level.NONE, Level.INTERNET], short=True)
    node, store, staleness = _simulate(design, schedule, [1, 1, 1, 1])
    assert store.history()["date"].tolist() == list(DATES[:2])
    assert node.unsynced_cases == 2
    assert staleness[-1] == 2  # newest data held is from day 1


def test_relay_hub_holds_data_while_its_link_is_down():
    design = RelayHub({"A": "H"}, lag_days=1, short_session_days=3)
    node, store, _ = _simulate(design, _schedule([Level.INTERNET] * 3, hub_up=False), [1, 2, 3])
    assert store.history().empty
    assert node.unsynced_cases == 0
    assert design.held_cases(node) == 6


def test_relay_sms_texts_the_office_directly_while_full_records_go_through_the_hub():
    design = RelaySms({"A": "H"}, lag_days=1, short_session_days=3)
    schedule = _schedule([Level.INTERNET, Level.SMS, Level.NONE])
    node, store = Node("A"), CentralStore(["A"], DATES[0])
    node.receive(DATES[0], 2)
    design.step(DATES[0], [node], store, schedule)  # day 0 handed to the hub
    node.receive(DATES[1], 3)
    design.step(DATES[1], [node], store, schedule)  # hub forwards day 0; day 1 goes by SMS
    history = store.history().set_index("date")["cases"]
    assert history.to_dict() == {DATES[0]: 2, DATES[1]: 3}
    assert store.staleness("A", DATES[1]) == 0  # the SMS is from today
    assert node.unsynced_cases == 3  # day 1's full record still waits for internet

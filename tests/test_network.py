import pandas as pd

from outbreak.sim.network import CentralStore, Node

DAY_0 = pd.Timestamp("2020-01-01")
DAY_3 = pd.Timestamp("2020-01-04")


def test_link_draws_are_reproducible():
    first = Node("A", 0.5, seed=7)
    second = Node("A", 0.5, seed=7)
    assert [first.draw_link() for _ in range(50)] == [second.draw_link() for _ in range(50)]


def test_link_probability_extremes():
    assert not any(Node("A", 0.0, seed=1).draw_link() for _ in range(50))
    assert all(Node("A", 1.0, seed=1).draw_link() for _ in range(50))


def test_flush_returns_and_clears_pending():
    node = Node("A", 1.0, seed=1)
    node.receive(DAY_0, 2)
    node.receive(DAY_3, 3)
    assert node.unsynced_cases == 5
    assert node.flush() == [(DAY_0, 2), (DAY_3, 3)]
    assert node.unsynced_cases == 0


def test_staleness_counts_days_since_last_sync():
    store = CentralStore(["A", "B"], DAY_0)
    assert store.staleness("A", DAY_3) == 3
    store.ingest("A", [(DAY_3, 1)], DAY_3)
    assert store.staleness("A", DAY_3) == 0
    assert store.staleness("B", DAY_3) == 3


def test_history_holds_only_ingested_records():
    store = CentralStore(["A", "B"], DAY_0)
    assert store.history().empty
    store.ingest("A", [(DAY_0, 2)], DAY_0)
    assert store.history().to_dict("records") == [{"zone": "A", "date": DAY_0, "cases": 2}]

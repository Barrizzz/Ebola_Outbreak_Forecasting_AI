import pandas as pd
import pytest

from outbreak.sim.delay import inject_delays


@pytest.fixture
def final():
    dates = pd.date_range("2020-01-01", periods=200)
    cases = [20] * 50 + [0] * 150
    return pd.DataFrame({"zone": "A", "date": dates, "cases": cases, "deaths": 0})


def test_same_seed_is_reproducible(final):
    first = inject_delays(final, 3.0, 2.0, seed=1)
    pd.testing.assert_frame_equal(first, inject_delays(final, 3.0, 2.0, seed=1))


def test_different_seed_differs(final):
    first = inject_delays(final, 3.0, 2.0, seed=1)
    assert not first.equals(inject_delays(final, 3.0, 2.0, seed=2))


def test_zero_mean_leaves_counts_unchanged(final):
    delayed = inject_delays(final, 0.0, 2.0, seed=1)
    assert delayed["reported_cases"].tolist() == final["cases"].tolist()


def test_cases_are_conserved_when_delays_fit_the_calendar(final):
    assert inject_delays(final, 3.0, 2.0, seed=1)["reported_cases"].sum() == final["cases"].sum()


def test_mean_delay_matches_parameter(final):
    delayed = inject_delays(final, 3.0, 2.0, seed=1)
    days = range(len(final))
    reported_day = sum(day * count for day, count in zip(days, delayed["reported_cases"])) / 1000
    onset_day = sum(day * count for day, count in zip(days, final["cases"])) / 1000
    assert reported_day - onset_day == pytest.approx(3.0, abs=0.3)


def test_late_cases_fall_off_the_calendar():
    final = pd.DataFrame({"zone": "A", "date": pd.date_range("2020-01-01", periods=2), "cases": [0, 500], "deaths": 0})
    assert inject_delays(final, 5.0, 2.0, seed=1)["reported_cases"].sum() < 500

import numpy as np
import pandas as pd
import pytest

from outbreak.config import DEFAULT_DATA
from outbreak.data import inject_delays, load_cases, rolling7

PROVINCES = ("North Kivu", "Ituri", "South Kivu")


def _column(tidy, zone, name):
    return tidy.loc[tidy["zone"] == zone, name].tolist()


def test_output_is_tidy_and_daily(messy_csv):
    tidy = load_cases(messy_csv, PROVINCES)
    assert list(tidy.columns) == ["zone", "date", "cases", "deaths"]
    assert tidy.groupby("zone").size().tolist() == [5, 5, 5]


def test_filters_placeholder_zero_case_and_other_province_zones(messy_csv):
    assert sorted(load_cases(messy_csv, PROVINCES)["zone"].unique()) == [
        "Alpha",
        "Bravo",
        "Kayna",
    ]


def test_province_filter_narrows_zones(messy_csv):
    assert sorted(load_cases(messy_csv, ("Ituri",))["zone"].unique()) == ["Bravo"]


def test_revision_is_held_and_catch_up_lands_after_gap(messy_csv):
    tidy = load_cases(messy_csv, PROVINCES)
    assert _column(tidy, "Alpha", "cases") == [2, 3, 0, 0, 1]
    assert _column(tidy, "Alpha", "deaths") == [1, 0, 0, 0, 0]


def test_late_entrant_is_zero_before_first_report(messy_csv):
    tidy = load_cases(messy_csv, PROVINCES)
    assert _column(tidy, "Bravo", "cases") == [0, 0, 4, 0, 0]


def test_renamed_zone_is_one_series(messy_csv):
    assert _column(load_cases(messy_csv, PROVINCES), "Kayna", "cases") == [
        1,
        2,
        0,
        0,
        0,
    ]


def test_real_dataset_zone_counts():
    tidy = load_cases(DEFAULT_DATA, PROVINCES)
    assert tidy["zone"].nunique() == 29
    assert tidy["cases"].sum() == 3466
    assert tidy["cases"].min() >= 0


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
    assert (
        inject_delays(final, 3.0, 2.0, seed=1)["reported_cases"].sum()
        == final["cases"].sum()
    )


def test_mean_delay_matches_parameter(final):
    delayed = inject_delays(final, 3.0, 2.0, seed=1)
    days = range(len(final))
    reported_day = (
        sum(day * count for day, count in zip(days, delayed["reported_cases"])) / 1000
    )
    onset_day = sum(day * count for day, count in zip(days, final["cases"])) / 1000
    assert reported_day - onset_day == pytest.approx(3.0, abs=0.3)


def test_late_cases_fall_off_the_calendar():
    final = pd.DataFrame(
        {
            "zone": "A",
            "date": pd.date_range("2020-01-01", periods=2),
            "cases": [0, 500],
            "deaths": 0,
        }
    )
    assert inject_delays(final, 5.0, 2.0, seed=1)["reported_cases"].sum() < 500


def test_rolling7_sums_the_last_seven_days():
    daily = np.arange(10, dtype=float)[:, None]
    np.testing.assert_array_equal(
        rolling7(daily)[:, 0], [0, 1, 3, 6, 10, 15, 21, 28, 35, 42]
    )

import pytest

from outbreak.config import default_data_path
from outbreak.data.loader import load_cases

PROVINCES = ("North Kivu", "Ituri", "South Kivu")


def _column(tidy, zone, name):
    return tidy.loc[tidy["zone"] == zone, name].tolist()


def test_output_is_tidy_and_daily(messy_csv):
    tidy = load_cases(messy_csv, PROVINCES)
    assert list(tidy.columns) == ["zone", "date", "cases", "deaths"]
    assert tidy.groupby("zone").size().tolist() == [5, 5, 5]


def test_filters_placeholder_zero_case_and_other_province_zones(messy_csv):
    assert sorted(load_cases(messy_csv, PROVINCES)["zone"].unique()) == ["Alpha", "Bravo", "Kayna"]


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
    assert _column(load_cases(messy_csv, PROVINCES), "Kayna", "cases") == [1, 2, 0, 0, 0]


def test_real_dataset_zone_counts():
    path = default_data_path()
    if not path.exists():
        pytest.skip("raw dataset not present")
    tidy = load_cases(path, PROVINCES)
    assert tidy["zone"].nunique() == 29
    assert load_cases(path, ("North Kivu",))["zone"].nunique() == 19
    assert tidy["cases"].min() >= 0
    assert tidy["deaths"].min() >= 0

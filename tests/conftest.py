"""Small test fixtures. Nothing here reads the real dataset or the network."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


def write_moh_csv(path: Path, rows: list[tuple[str, str, str, str, str]]) -> Path:
    """Write rows of (report_date, province, zone, total_cases, total_deaths) in the HDX layout."""
    columns = ["report_date", "province", "health_zone", "total_cases", "total_deaths"]
    hxl_tags = ["#date +report", "#adm1", "#adm2", "#affected", "#killed"]
    pd.DataFrame([hxl_tags, *rows], columns=columns).to_csv(path, index=False)
    return path


@pytest.fixture
def messy_csv(tmp_path: Path) -> Path:
    """A file with each data problem seen in the real dataset."""
    rows = [
        ("2020-01-01", "North Kivu", "Alpha", "2", "1"),
        ("2020-01-02", "North Kivu", "Alpha", "5", "1"),
        ("2020-01-03", "North Kivu", "Alpha", "4", "1"),  # downward revision
        ("2020-01-05", "North Kivu", "Alpha", "6", ""),  # missing day and blank deaths
        ("2020-01-03", "Ituri", "Bravo", "4", "2"),  # late entrant
        ("2020-01-01", "North Kivu", "Kayina", "1", "0"),  # renamed zone
        ("2020-01-02", "North Kivu", "Kayna", "3", "0"),
        ("2020-01-02", "North Kivu", "N/A", "1", "0"),  # placeholder zone
        ("2020-01-02", "South Kivu", "Quiet", "0", "0"),  # no cases
        ("2020-01-02", "#N/A", "Mbandaka", "9", "1"),  # other outbreak
    ]
    return write_moh_csv(tmp_path / "messy.csv", rows)


@pytest.fixture
def simulation_csv(tmp_path: Path) -> Path:
    """Two zones with 30 days of steadily growing cumulative counts."""
    dates = pd.date_range("2020-01-01", periods=30).strftime("%Y-%m-%d")
    rows = [
        (date, "North Kivu", "Alpha", str(2 * i), "0")
        for i, date in enumerate(dates, start=1)
    ]
    rows += [
        (date, "Ituri", "Bravo", str(i), "0") for i, date in enumerate(dates, start=1)
    ]
    return write_moh_csv(tmp_path / "simulation.csv", rows)


@pytest.fixture
def outbreak_csv(tmp_path: Path) -> Path:
    """Four zones in two provinces over 70 days, with bursts, so capacity and hubs matter."""
    dates = pd.date_range("2020-01-01", periods=70).strftime("%Y-%m-%d")
    daily = {
        ("North Kivu", "Alpha"): lambda day: (
            3 if 20 <= day < 40 else (1 if day % 3 == 0 else 0)
        ),
        ("North Kivu", "Bravo"): lambda day: 5 if day >= 45 else 0,
        ("Ituri", "Charlie"): lambda day: 2 if day % 2 == 0 else 1,
        ("Ituri", "Delta"): lambda day: 4 if 10 <= day < 25 else 0,
    }
    rows = []
    for (province, zone), new_cases in daily.items():
        total = 0
        for day, date in enumerate(dates):
            total += new_cases(day)
            rows.append((date, province, zone, str(total), "0"))
    return write_moh_csv(tmp_path / "outbreak.csv", rows)

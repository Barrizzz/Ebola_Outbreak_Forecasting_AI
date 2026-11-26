# Load the HDX health-zone CSV into tidy daily counts.

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

_ZONE_ALIASES = {"Kayina": "Kayna", "Rwampara (Bunia)": "Rwampara"}
_MISSING_ZONE = "N/A"


def load_cases(path: Path, provinces: Iterable[str]) -> pd.DataFrame:
    # Daily new counts with columns zone, date, cases, deaths.
    # Zones with no reported case are dropped. Each zone covers the full calendar
    # range: counts are zero before its first report, cumulative totals carry
    # across missing days, and totals are held at their running maximum so that
    # downward revisions never produce negative daily counts.
    raw = _read_raw(path, provinces)
    tidy = pd.DataFrame(
        {
            "zone": raw["health_zone"].replace(_ZONE_ALIASES),
            "date": pd.to_datetime(raw["report_date"]),
            "cases": pd.to_numeric(raw["total_cases"], errors="coerce"),
            "deaths": pd.to_numeric(raw["total_deaths"], errors="coerce"),
        }
    )
    tidy = tidy.groupby(["zone", "date"], as_index=False).max()
    calendar = pd.date_range(tidy["date"].min(), tidy["date"].max(), freq="D", name="date")

    zones = []
    for zone, group in tidy.groupby("zone"):
        if group["cases"].max() > 0:
            cumulative = group.set_index("date")[["cases", "deaths"]].reindex(calendar)
            zones.append(_to_daily(cumulative).assign(zone=zone).reset_index())
    columns = ["zone", "date", "cases", "deaths"]
    return pd.concat(zones, ignore_index=True)[columns].astype({"cases": int, "deaths": int})


def load_zone_provinces(path: Path, provinces: Iterable[str]) -> dict[str, str]:
    # The province of every zone in the file, used to give each zone its relay hub
    raw = _read_raw(path, provinces)
    zones = raw["health_zone"].replace(_ZONE_ALIASES)
    return dict(zip(zones, raw["province"]))


def _read_raw(path: Path, provinces: Iterable[str]) -> pd.DataFrame:
    # The CSV rows for the study provinces, without placeholder zones
    raw = pd.read_csv(
        path,
        skiprows=[1],  # HXL tag row
        usecols=["report_date", "province", "health_zone", "total_cases", "total_deaths"],
        dtype=str,
        keep_default_na=False,
    )
    return raw[raw["province"].isin(list(provinces)) & (raw["health_zone"] != _MISSING_ZONE)]


def _to_daily(cumulative: pd.DataFrame) -> pd.DataFrame:
    # Convert sparse cumulative totals into non-negative daily counts
    filled = cumulative.ffill().fillna(0).cummax()
    return filled.diff().fillna(filled)

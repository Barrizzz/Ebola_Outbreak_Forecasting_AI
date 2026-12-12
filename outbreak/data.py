"""Load the HDX case file as daily counts and simulate clinic reporting delays."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

_ZONE_ALIASES = {"Kayina": "Kayna", "Rwampara (Bunia)": "Rwampara"}
_MISSING_ZONE = "N/A"


def load_cases(path: Path, provinces: Iterable[str]) -> pd.DataFrame:
    """Daily new counts with columns zone, date, cases, deaths.

    Zones that never report a case are dropped. Cumulative totals carry across
    missing days and never fall, so downward revisions cannot become negative counts.
    """
    raw = _read_raw(path, tuple(provinces))
    tidy = pd.DataFrame(
        {
            "zone": raw["health_zone"].replace(_ZONE_ALIASES),
            "date": pd.to_datetime(raw["report_date"]),
            "cases": pd.to_numeric(raw["total_cases"], errors="coerce"),
            "deaths": pd.to_numeric(raw["total_deaths"], errors="coerce"),
        }
    )
    tidy = tidy.groupby(["zone", "date"], as_index=False).max()
    calendar = pd.date_range(
        tidy["date"].min(), tidy["date"].max(), freq="D", name="date"
    )

    zones = []
    for zone, group in tidy.groupby("zone"):
        if group["cases"].max() > 0:
            cumulative = group.set_index("date")[["cases", "deaths"]].reindex(calendar)
            zones.append(_to_daily(cumulative).assign(zone=zone).reset_index())
    columns = ["zone", "date", "cases", "deaths"]
    return pd.concat(zones, ignore_index=True)[columns].astype(
        {"cases": int, "deaths": int}
    )


def load_zone_provinces(path: Path, provinces: Iterable[str]) -> dict[str, str]:
    """The province of every zone in the file."""
    raw = _read_raw(path, tuple(provinces))
    return dict(zip(raw["health_zone"].replace(_ZONE_ALIASES), raw["province"]))


def inject_delays(
    final: pd.DataFrame,
    mean: float,
    dispersion: float,
    seed: int | np.random.SeedSequence,
) -> pd.DataFrame:
    """Delay each case by a negative binomial number of days.

    `final` needs one row per zone per calendar day. Cases that would be reported
    after the last day are lost.
    """
    rng = np.random.default_rng(seed)
    success_prob = dispersion / (dispersion + mean)
    zones = []
    for zone, group in final.sort_values(["zone", "date"]).groupby("zone"):
        counts = group["cases"].to_numpy()
        onset_days = np.repeat(np.arange(counts.size), counts)
        report_days = onset_days + rng.negative_binomial(
            dispersion, success_prob, onset_days.size
        )
        reported = np.bincount(
            report_days[report_days < counts.size], minlength=counts.size
        )
        zones.append(
            pd.DataFrame(
                {
                    "zone": zone,
                    "date": group["date"].to_numpy(),
                    "reported_cases": reported,
                }
            )
        )
    return pd.concat(zones, ignore_index=True)


def rolling7(daily: np.ndarray) -> np.ndarray:
    """7-day totals ending on each day, for a days x zones array."""
    cumulative = np.vstack([np.zeros((1, daily.shape[1])), np.cumsum(daily, axis=0)])
    days = np.arange(daily.shape[0])
    return cumulative[days + 1] - cumulative[np.maximum(days - 6, 0)]


@lru_cache(maxsize=8)
def _read_raw(path: Path, provinces: tuple[str, ...]) -> pd.DataFrame:
    raw = pd.read_csv(
        path,
        skiprows=[1],  # HXL tag row
        usecols=[
            "report_date",
            "province",
            "health_zone",
            "total_cases",
            "total_deaths",
        ],
        dtype=str,
        keep_default_na=False,
    )
    return raw[raw["province"].isin(provinces) & (raw["health_zone"] != _MISSING_ZONE)]


def _to_daily(cumulative: pd.DataFrame) -> pd.DataFrame:
    filled = cumulative.ffill().fillna(0).cummax()
    return filled.diff().fillna(filled)

"""Reporting delays layered on top of final counts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def inject_delays(
    final: pd.DataFrame,
    mean: float,
    dispersion: float,
    seed: int | np.random.SeedSequence,
) -> pd.DataFrame:
    """Return zone, date, reported_cases after delaying each case independently.

    Delays in days follow a negative binomial with the given mean and size
    `dispersion`. `final` must hold one row per zone per calendar day. Cases
    whose report date falls after the last day are not reported.
    """
    rng = np.random.default_rng(seed)
    success_prob = dispersion / (dispersion + mean)
    zones = []
    for zone, group in final.sort_values(["zone", "date"]).groupby("zone"):
        counts = group["cases"].to_numpy()
        onset_days = np.repeat(np.arange(counts.size), counts)
        report_days = onset_days + rng.negative_binomial(dispersion, success_prob, onset_days.size)
        reported = np.bincount(report_days[report_days < counts.size], minlength=counts.size)
        zones.append(pd.DataFrame({"zone": zone, "date": group["date"].to_numpy(), "reported_cases": reported}))
    return pd.concat(zones, ignore_index=True)

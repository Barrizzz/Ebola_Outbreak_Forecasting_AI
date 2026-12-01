# Experiment configuration.

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from outbreak.scenario import Scenario

DESIGNS = ("ideal", "direct", "sms", "relay", "relay_sms")


def default_data_path() -> Path:
    # The raw dataset path inside this repository
    return Path(__file__).resolve().parents[1] / "data" / "raw" / "MOH-By-Health-Zone.csv"


@dataclass(frozen=True)
class DesignConfig:
    # One sync-design run (RQ1): one design, under one scenario, with one seed.
    # The seed drives every random draw (each zone's connectivity, the daily
    # connection levels and the reporting delays), so designs run with the same
    # scenario and seed face exactly the same network.

    design: str  # one of DESIGNS
    scenario: Scenario
    seed: int = 0
    horizon_weeks: int = 4
    forecaster: str = "ar"  # a method in outbreak.forecast.ar.METHODS
    train_days: int = 112  # days of forecast origins each refit learns from
    refit_every: int = 7  # refit the forecaster every this many days

    def __post_init__(self) -> None:
        from outbreak.forecast.ar import METHODS

        if self.design not in DESIGNS:
            raise ValueError(f"Unknown design: {self.design!r}; expected one of {DESIGNS}")
        if self.forecaster not in METHODS:
            raise ValueError(f"Unknown forecaster: {self.forecaster!r}; expected one of {sorted(METHODS)}")
        if self.train_days < 1 or self.horizon_weeks < 1 or self.refit_every < 1:
            raise ValueError("train_days, horizon_weeks and refit_every must be at least 1")

"""Experiment settings, read from config/experiments.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "experiments.json"
DEFAULT_DATA = ROOT / "data" / "raw" / "MOH-By-Health-Zone.csv"


@dataclass(frozen=True)
class ForecastConfig:
    horizon_weeks: int
    refit_every_days: int
    train_days: int
    min_rows: int

    def __post_init__(self) -> None:
        if (
            min(
                self.horizon_weeks,
                self.refit_every_days,
                self.train_days,
                self.min_rows,
            )
            < 1
        ):
            raise ValueError("every forecast setting must be at least 1")


@dataclass(frozen=True)
class DqnConfig:
    train_seeds: tuple[int, ...]
    runs: int
    episodes: int
    lr: float
    gamma: float
    batch_days: int
    warmup_days: int
    buffer_days: int
    epsilon_start: float
    epsilon_end: float
    epsilon_fraction: float
    error_weight: float
    reward_scale: float


@dataclass(frozen=True)
class ExperimentConfig:
    rq1_scenarios: tuple[Path, ...]
    rq2_scenarios: tuple[Path, ...]
    rq3_scenarios: tuple[tuple[Path, tuple[str, ...]], ...]  # each with its setups
    train_scenario: Path  # the DQN is trained on this one only
    setups: tuple[str, ...]
    test_seeds: tuple[int, ...]
    daily_capacity: int  # zone reports the office can fully process per day (main case)
    capacities: tuple[int, ...]  # every capacity the DQN is trained and tested at
    sweep_setups: tuple[
        str, ...
    ]  # setups tested at the capacities other than the main one
    forecast: ForecastConfig
    dqn: DqnConfig


def load_config(path: Path = DEFAULT_CONFIG) -> ExperimentConfig:
    """Read an experiment file; scenario paths in it are relative to the repo root."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    dqn = raw["dqn"]

    def paths(key: str) -> tuple[Path, ...]:
        return tuple(ROOT / scenario for scenario in raw[key])

    return ExperimentConfig(
        rq1_scenarios=paths("rq1_scenarios"),
        rq2_scenarios=paths("rq2_scenarios"),
        rq3_scenarios=tuple(
            (ROOT / scenario, tuple(setups))
            for scenario, setups in raw["rq3_scenarios"].items()
        ),
        train_scenario=ROOT / raw["train_scenario"],
        setups=tuple(raw["setups"]),
        test_seeds=tuple(raw["test_seeds"]),
        daily_capacity=raw["daily_capacity"],
        capacities=tuple(raw["capacities"]),
        sweep_setups=tuple(raw["sweep_setups"]),
        forecast=ForecastConfig(**raw["forecast"]),
        dqn=DqnConfig(**{**dqn, "train_seeds": tuple(dqn["train_seeds"])}),
    )


def check_unseen(test_seeds: list[int], train_seeds: tuple[int, ...]) -> None:
    """Raise when a policy would be tested on outages it was trained on."""
    shared = sorted(set(test_seeds) & set(train_seeds))
    if shared:
        raise ValueError(f"Test seeds {shared} were used to train the DQN")

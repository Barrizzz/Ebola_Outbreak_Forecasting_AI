"""Command line options and job running shared by the experiment scripts."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from outbreak.config import DEFAULT_CONFIG, ExperimentConfig, load_config
from outbreak.metrics import mean_with_ci, paired_differences
from outbreak.scenarios import Scenario
from outbreak.sync import SETUPS

log = logging.getLogger("outbreak")
RESULTS = Path("results")
WEEKS = [1]  # the paper scores forecasts one week ahead, so only that week is fitted


def parse_args(
    description: str,
    out: str | None,
    argv: Sequence[str] | None,
    add_options: Callable[[argparse.ArgumentParser], None] | None = None,
) -> tuple[argparse.Namespace, ExperimentConfig]:
    """Parse the options every script has; `add_options` adds a script's own."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--seeds", type=int, nargs="+", help="default: the config's test seeds"
    )
    if out is not None:
        parser.add_argument("--out", type=Path, default=RESULTS / out)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    if add_options is not None:
        add_options(parser)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.seeds is None:
        args.seeds = list(config.test_seeds)
    return args, config


def setups_for(scenario: Scenario, setups: Sequence[str]) -> list[str]:
    """The setups worth running on a scenario.

    A variant that only changes the texts (lost texts, daily counts) gives the
    setups without SMS exactly the same run as the scenario it varies, so only the
    setups that text are run on it.
    """
    if scenario.sms_loss_prob > 0 or scenario.sms_daily_counts:
        return [setup for setup in setups if SETUPS[setup].sms]
    return list(setups)


def run_jobs(run: Callable, jobs: list[tuple], workers: int) -> list:
    """Call run(*job) for every job, in order, over several processes."""
    log.info("Running %d jobs", len(jobs))
    if workers == 1 or len(jobs) == 1:
        return [run(*job) for job in jobs]
    with ProcessPoolExecutor(
        max_workers=min(workers, len(jobs)),
        initializer=_one_torch_thread,
    ) as pool:
        return list(pool.map(run, *zip(*jobs)))


def _one_torch_thread() -> None:
    """Every core has a worker, so a worker's PyTorch gets one thread.

    Only scripts that use the DQN load PyTorch; the others save its memory in every worker.
    """
    if "torch" in sys.modules:
        sys.modules["torch"].set_num_threads(1)


def compare(
    table: pd.DataFrame,
    by: list[str],
    key: str,
    references: list[str],
    metrics: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Means with 95% CIs over seeds, and seed-paired differences against each reference."""
    paired = [paired_differences(table, by, key, name, metrics) for name in references]
    summary = mean_with_ci(table, [*by, key], metrics)
    return summary, pd.concat(paired, ignore_index=True) if paired else pd.DataFrame()


def zone_means(table: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    """Each zone's metrics averaged over seeds."""
    return table.groupby([*by, "zone"], sort=False, as_index=False)[metrics].mean()


def models_for(folder: Path, daily_capacity: int) -> Path:
    """Where checkpoints trained for one daily capacity live."""
    return folder / f"capacity_{daily_capacity}"


def write_tables(tables: dict[str, pd.DataFrame], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    log.info("Saved %s to %s", ", ".join(tables), out)

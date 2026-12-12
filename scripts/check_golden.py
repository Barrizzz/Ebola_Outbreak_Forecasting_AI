"""Compare fresh result tables with the stored ones in tests/golden."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from outbreak.config import ROOT
from scripts.common import log

GOLDEN = ROOT / "tests" / "golden"
TOLERANCE = 1e-9
KEYS = (
    "scenario",
    "setup",
    "subset",
    "event",
    "policy",
    "method",
    "vs",
    "metric",
    "week",
    "seed",
    "zone",
)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--golden", type=Path, default=GOLDEN)
    args = parser.parse_args(argv)
    problems = 0
    for path in sorted(args.golden.glob("*/*.csv")):
        name = path.relative_to(args.golden)
        fresh = args.results / name
        if not fresh.exists():
            changes = ["missing"]
        else:
            changes = compare_tables(pd.read_csv(path), pd.read_csv(fresh))
        for change in changes:
            log.error("%s: %s", name, change)
        problems += len(changes)
    log.info("%s", f"{problems} differences" if problems else "All golden checks pass")
    return int(problems > 0)


def compare_tables(golden: pd.DataFrame, fresh: pd.DataFrame) -> list[str]:
    """Describe every stored value the fresh table lacks or changes; extra rows are fine."""
    keys = [key for key in KEYS if key in golden.columns]
    missing = [column for column in golden.columns if column not in fresh.columns]
    if missing:
        return [f"columns {missing} are missing"]
    golden, fresh = golden.set_index(keys), fresh.set_index(keys)
    lost = golden.index.difference(fresh.index)
    if len(lost):
        return [f"{len(lost)} rows are missing, first {lost[0]}"]
    fresh = fresh.loc[golden.index]
    changes = []
    for column in golden.columns:
        old, new = golden[column].to_numpy(float), fresh[column].to_numpy(float)
        wrong = ~np.isclose(old, new, rtol=0, atol=TOLERANCE, equal_nan=True)
        if wrong.any():
            worst = int(np.nanargmax(np.where(wrong, np.abs(new - old), np.nan)))
            where = golden.index[worst]
            changes.append(
                f"{column} changed in {wrong.sum()} of {wrong.size} rows, "
                f"most at {where}: {old[worst]:.6g} -> {new[worst]:.6g}"
            )
    return changes


if __name__ == "__main__":
    raise SystemExit(main())

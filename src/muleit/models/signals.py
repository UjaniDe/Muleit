"""Which single inputs separate mules, inside and outside part_0396, on training accounts only.

    uv run python -m muleit.models.signals --data ~/muleit-data/rbih --derived ~/muleit-data/derived

A signal that works outside the file can't come from the file. One that only works inside, or that
changes when the file's rows are ignored, may be a mark left by how the data was made.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from muleit.eval.detection import area
from muleit.eval.runs import save_run, start_run
from muleit.models.dataset import VERSIONS, Rows, load


def strength(rows: Rows, name: str) -> dict:
    """AUC for one input. Below 0.5 means mules have lower values than others."""
    column = np.nan_to_num(rows.column(name).astype(float), nan=-1.0)  # "nothing there" goes lowest
    return {
        group: area(column[chosen], rows.labels[chosen])
        for group, chosen in [("in part_0396", rows.in_file), ("not in part_0396", ~rows.in_file)]
    }


def medians(rows: Rows, name: str) -> dict:
    column = rows.column(name).astype(float)
    return {
        f"{'in' if inside else 'not in'} file, {'mules' if label else 'others'}": round(
            float(np.nanmedian(column[(rows.in_file == inside) & (rows.labels == label)])), 3
        )
        for inside in (True, False)
        for label in (1, 0)
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    data, derived = args.data.expanduser(), args.derived.expanduser()
    run = start_run("signals")
    rows = {version: load(data, derived, "train", version)[-1] for version in VERSIONS}
    full, cut = rows.values()
    changed = full.column("transactions_180d") != cut.column("transactions_180d")
    result = {
        "accounts_whose_180_days_include_added_rows": {
            f"in file, {'mules' if label else 'others'}": round(
                100 * float(changed[full.in_file & (full.labels == label)].mean()), 1
            )
            for label in (1, 0)
        },
        "signals": {
            name: {v: strength(r, name) | {"medians": medians(r, name)} for v, r in rows.items()}
            for name in full.names
        },
    }
    record = {"data_source": "RBIH-NFPC-Phase-2", "scored_on": "training", "result": result}
    print(save_run(args.runs, run | record))
    return 0


if __name__ == "__main__":
    sys.exit(main())

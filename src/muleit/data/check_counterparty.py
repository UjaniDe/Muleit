"""Checks whether `counterparty_id` holds personal details, without showing any value.

    uv run python -m muleit.data.check_counterparty --data ~/muleit-data/rbih

Each value is reduced to its shape: digits become 9 and letters become A. Only shapes are counted.
"""

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from muleit.data import rbih
from muleit.data.inspect_rbih import groups, shown
from muleit.eval.runs import save_run, start_run

COLUMN = "counterparty_id"
# Checked on whole values. An Indian mobile number is ten digits starting with 6 to 9.
PERSONAL = {
    "phone number": r"^(\+?91|0)?[6-9][0-9]{9}$",
    "UPI ID or email": r"@",
    "contains a space, like a name": r"\s",
    "letters only, like a name": r"^[A-Za-z.]+$",
    "PAN": r"^[A-Za-z]{5}[0-9]{4}[A-Za-z]$",
}


def shape(value: str) -> str:
    # Runs are shortened so that unusual lengths don't each become a separate group.
    letters = re.sub(r"[^\W\d_]+", "A", value)
    return re.sub(r"\d+", lambda run: f"9x{len(run[0])}", letters)


def check(paths: list[Path]) -> dict:
    """Totals only. This is the one place that reads the column before it is approved."""
    shapes: Counter = Counter()
    seen: set[str] = set()
    rows = missing = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=250_000, columns=[COLUMN]):
            column = pc.cast(batch[COLUMN], pa.string())
            rows += len(column)
            blank = pc.or_kleene(pc.is_null(column), pc.equal(column, ""))
            missing += pc.sum(blank).as_py() or 0
            seen.update(pc.unique(column.filter(pc.invert(blank))).to_pylist())
    values = pa.array(sorted(seen), pa.string())
    shapes.update(shape(value) for value in seen)
    return {
        "files": len(paths),
        "rows": rows,
        "missing": shown(missing),
        "distinct_values": shown(len(seen)),
        "shapes_of_distinct_values": groups(shapes),
        "looks_personal": {
            name: shown(pc.sum(pc.match_substring_regex(values, pattern)).as_py() or 0)
            for name, pattern in PERSONAL.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("counterparty-check")
    result = check(rbih.files(args.data.expanduser(), "transactions"))
    path = save_run(args.runs, run | {"data_source": "RBIH-NFPC-Phase-2", "result": result})
    print(path.read_text())
    return 1 if any(result["looks_personal"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())

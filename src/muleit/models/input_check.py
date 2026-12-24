"""Do the inputs for the test date look like the ones the models know? Reads no labels.

    uv run python -m muleit.models.input_check --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived

Compares every account at `--day` with every account at 31 December 2024, and doesn't say which
set an account is in. The limits were fixed before the inputs were built.
"""

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from muleit.data import rbih
from muleit.data.inspect_rbih import as_time
from muleit.eval.runs import save_run, start_run
from muleit.eval.snapshots import TEST, TRAIN
from muleit.models import features
from muleit.models.dataset import VERSIONS, fill

WEEKS = 26
# All three limits are an ASSUMPTION.
LOWEST_WEEK = 0.8  # any of the last five weeks, against the average of the weeks before them
MOST_QUIETER = 5.0  # percentage points more accounts with no transactions
MOST_MISSING = 5.0  # percentage points of change in an input's missing values


def per_day(path: Path) -> Counter:
    found: Counter = Counter()
    for batch in rbih.batches(path, "transactions", ["transaction_timestamp"]):
        days = as_time(pa.chunked_array([batch["transaction_timestamp"]])).cast(
            pa.date32(), safe=False
        )
        for item in pc.value_counts(days).to_pylist():
            found[item["values"]] += item["counts"]
    return found


def by_week(counts: Counter, day: date) -> list[int]:
    """Transactions in each of the last 26 seven-day weeks. The last one ends on `day`."""
    return [
        sum(counts[day - timedelta(days=7 * week + n)] for n in range(7))
        for week in reversed(range(WEEKS))
    ]


def by_day(counts: Counter, day: date) -> dict[str, int]:
    """The last three weeks, so that a slow fade can be seen as well as a sudden stop."""
    days = [day - timedelta(days=n) for n in reversed(range(21))]
    return {f"{d} {d:%a}": counts[d] for d in days}


def describe(accounts: list[str], table: pa.Table) -> dict:
    """Every account that was open, including those with no recent transactions."""
    names, values = fill(accounts, table)
    column = {name: values[:, i] for i, name in enumerate(names)}
    quiet = {days: column[f"transactions_{days}d"] == 0 for days in (30, 180)}
    return {
        "open_accounts": len(accounts),
        "no_transactions": {
            f"{days}d": {"accounts": int(q.sum()), "percent": round(100 * float(q.mean()), 2)}
            for days, q in quiet.items()
        },
        "last_transaction_more_than_a_day_ago_percent": round(
            100 * float((column["days_since_last"] > 1).mean()), 2
        ),
        "missing_percent": {
            name: round(100 * float(np.isnan(found).mean()), 2) for name, found in column.items()
        },
        "median": {name: round(float(np.nanmedian(found)), 4) for name, found in column.items()},
    }


def problems(day: date, last: date, weeks: list[int], before: dict, after: dict) -> list[str]:
    """Anything that looks cut off or broken. An empty list means the test may go ahead."""
    found = []
    if last < day:
        found.append(f"the last transaction is on {last}, before {day}")
    usual = float(np.mean(weeks[:-5]))
    for number, count in enumerate(weeks[-5:], start=len(weeks) - 4):
        if count < LOWEST_WEEK * usual:
            found.append(f"week {number} of {len(weeks)} has only {count / usual:.0%} of normal")
    for window, now in after["no_transactions"].items():
        rise = now["percent"] - before["no_transactions"][window]["percent"]
        if rise > MOST_QUIETER:
            found.append(f"{rise:.1f} points more accounts have nothing in {window}")
    for name, now in after["missing_percent"].items():
        change = now - before["missing_percent"][name]
        if abs(change) > MOST_MISSING:
            found.append(f"missing values in {name} changed by {change:+.1f} points")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--day", type=date.fromisoformat, default=TEST.day)
    parser.add_argument("--built", type=Path, help="inputs already built by an earlier check")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    data, derived = args.data.expanduser(), args.derived.expanduser()
    run = start_run("input-check")
    days = {"known": TRAIN[-1].day, "test": args.day}
    paths = rbih.all_transactions(data)
    folder = (args.built or derived / "input-check" / run["run_id"]).expanduser()
    if not args.built:
        for version, used in zip(VERSIONS, (paths, paths[:-1]), strict=True):
            features.build(used, (days["test"],), folder / VERSIONS[version], 4)
    with ProcessPoolExecutor(4, initializer=pa.set_cpu_count, initargs=(2,)) as pool:
        each = list(pool.map(per_day, paths))

    opened = rbih.read(data, "accounts", ["account_id", "account_opening_date"]).to_pylist()
    open_by = {
        name: sorted(
            a["account_id"] for a in opened if date.fromisoformat(a["account_opening_date"]) <= day
        )
        for name, day in days.items()
    }
    result = {}
    for version, used in zip(VERSIONS, (each, each[:-1]), strict=True):
        counts = sum(used, Counter())
        found = {}
        for name, day in days.items():
            source = (folder if name == "test" else derived) / VERSIONS[version]
            table = pq.read_table(source / f"features-{day}.parquet")
            found[name] = describe(open_by[name], table) | {
                "day": str(day),
                "last_transaction": str(max(d for d in counts if d <= day)),
                "transactions_per_week": by_week(counts, day),
                "transactions_per_day": by_day(counts, day),
            }
        wrong = problems(
            days["test"],
            max(d for d in counts if d <= days["test"]),
            found["test"]["transactions_per_week"],
            found["known"],
            found["test"],
        )
        result[version] = found | {"last_transaction_anywhere": str(max(counts)), "problems": wrong}
    limits = {
        "lowest_week_share": LOWEST_WEEK,
        "most_points_quieter": MOST_QUIETER,
        "most_points_missing": MOST_MISSING,
    }
    record = {
        "data_source": "RBIH-NFPC-Phase-2",
        "labels_used": False,
        "inputs_from": folder.name,
        "limits": limits,
    }
    print(save_run(args.runs, run | record | {"result": result}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

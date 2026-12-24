"""Turns an account's recent transactions into model inputs, as of one snapshot date.

    uv run python -m muleit.models.features --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived --workers 4

Only the 180 days up to the snapshot are used, for every account. Dates, account IDs and the length
of an account's history are never inputs, because they could give the answer away.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from functools import partial
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from muleit.data import rbih
from muleit.data.inspect_rbih import as_time
from muleit.eval.snapshots import TRAIN

WINDOWS = (30, 90, 180)  # days
CASH_OUT = ["ATW", "SCW"]
CASH_IN = ["CSD", "OCD"]
UPI = ["UPC", "UPD"]
DAY = 86_400_000_000  # microseconds
# Just under the Rs 50,000 level at which Indian banks ask for a PAN. ASSUMPTION: 10% below it.
NEAR_LIMIT = (4_500_000, 5_000_000)  # paise

READ = [
    "account_id",
    "transaction_timestamp",
    "mcc_code",
    "channel",
    "amount",
    "txn_type",
    "counterparty_id",
]


ZERO_WHEN_QUIET = (
    "transactions_",
    "money_in_",
    "money_out_",
    "counterparties_",
    "merchant_types_",
    "same_day_through_",
    "in_and_out_days_",
    "active_days_",
)


def prepare(moves: pa.Table, day: date) -> pa.Table:
    """Keep the last 180 days up to and including `day`, with the columns the sums need."""
    end = datetime.combine(day + timedelta(days=1), datetime.min.time())
    times = as_time(moves["transaction_timestamp"])
    moves = moves.set_column(1, "transaction_timestamp", times)
    start = end - timedelta(days=max(WINDOWS))
    moves = moves.filter(pc.and_(pc.greater_equal(times, start), pc.less(times, end)))

    times = moves["transaction_timestamp"]
    before_end = pc.subtract(pa.scalar(end, pa.timestamp("us")), times).cast(pa.int64())
    # One microsecond back, so midnight belongs to the day it starts.
    age = pc.divide(pc.subtract(before_end, 1), DAY)
    paise = pc.round(pc.multiply(moves["amount"], 100.0)).cast(pa.int64())
    credit = pc.equal(moves["txn_type"], "C")
    size = pc.abs(paise)
    thousands = pc.multiply(pc.divide(size, 100_000), 100_000)  # rounded down to Rs 1,000
    hour = pc.hour(times)

    def flag(condition) -> pa.ChunkedArray:
        return condition.cast(pa.int64())

    return pa.table(
        {
            "account_id": moves["account_id"],
            "counterparty_id": moves["counterparty_id"],
            "mcc": moves["mcc_code"],
            "age": age,
            "size": size,
            "in": pc.if_else(credit, paise, 0),
            "out": pc.if_else(credit, 0, paise),
            "credits": flag(credit),
            "reversals": flag(pc.less(paise, 0)),
            "night": flag(pc.less(hour, 6)),
            "round": flag(pc.equal(size, thousands)),
            "near_limit": flag(
                pc.and_(pc.greater_equal(size, NEAR_LIMIT[0]), pc.less(size, NEAR_LIMIT[1]))
            ),
            "upi": flag(pc.is_in(moves["channel"], pa.array(UPI))),
            "cash_out": flag(pc.is_in(moves["channel"], pa.array(CASH_OUT))),
            "cash_in": flag(pc.is_in(moves["channel"], pa.array(CASH_IN))),
        }
    )


SHARES = ["credits", "reversals", "night", "round", "near_limit", "upi", "cash_out", "cash_in"]


def window_features(moves: pa.Table, days: int) -> pa.Table:
    moves = moves.filter(pc.less(moves["age"], days))
    total = moves.group_by("account_id").aggregate(
        [
            ("size", "count"),
            ("size", "mean"),
            ("size", "max"),
            ("size", "stddev"),
            ("in", "sum"),
            ("out", "sum"),
            ("counterparty_id", "count_distinct"),
            ("mcc", "count_distinct"),
            *((name, "mean") for name in SHARES),
        ]
    )
    daily = moves.group_by(["account_id", "age"]).aggregate([("in", "sum"), ("out", "sum")])
    # Money that arrives and leaves on the same day is a common mule pattern.
    through = pc.max_element_wise(pc.min_element_wise(daily["in_sum"], daily["out_sum"]), 0)
    both = pc.greater(through, 0).cast(pa.int64())
    daily = pa.table({"account_id": daily["account_id"], "through": through, "both": both})
    daily = daily.group_by("account_id").aggregate(
        [("through", "sum"), ("both", "sum"), ("both", "count")]
    )
    joined = total.join(daily, "account_id")
    renamed = {
        "size_count": "transactions",
        "size_mean": "mean_size",
        "size_max": "largest",
        "size_stddev": "size_spread",
        "in_sum": "money_in",
        "out_sum": "money_out",
        "counterparty_id_count_distinct": "counterparties",
        "mcc_count_distinct": "merchant_types",
        "through_sum": "same_day_through",
        "both_sum": "in_and_out_days",
        "both_count": "active_days",
    } | {f"{name}_mean": f"{name}_share" for name in SHARES}
    return joined.rename_columns(
        {name: f"{new}_{days}d" for name, new in renamed.items()} | {"account_id": "account_id"}
    )


def features(moves: pa.Table, day: date) -> pa.Table:
    """One row for each account with a transaction in the last 180 days."""
    ready = prepare(moves, day)
    result = ready.group_by("account_id").aggregate([("age", "min")])
    result = result.rename_columns({"account_id": "account_id", "age_min": "days_since_last"})
    for days in WINDOWS:
        result = result.join(window_features(ready, days), "account_id")
    # No transactions in a window means none, not unknown. Averages stay missing.
    for index, name in enumerate(result.schema.names):
        if name.startswith(ZERO_WHEN_QUIET):
            result = result.set_column(index, name, pc.fill_null(result[name], 0))
    return result.sort_by("account_id")


def file_features(days: tuple[date, ...], path: Path) -> list[pa.Table]:
    moves = pa.Table.from_batches(rbih.batches(path, "transactions", READ))
    return [features(moves, day) for day in days]


def build(paths: list[Path], days: tuple[date, ...], folder: Path, workers: int) -> dict[str, int]:
    """Save one file of features for each day. Returns how many accounts each one has."""
    # Two threads each, so four workers fill the machine's eight cores without fighting.
    with ProcessPoolExecutor(workers, initializer=pa.set_cpu_count, initargs=(2,)) as pool:
        parts = list(pool.map(partial(file_features, days), paths))
    folder.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for day, tables in zip(days, zip(*parts, strict=True), strict=True):
        table = pa.concat_tables(tables)
        if pc.count_distinct(table["account_id"]).as_py() != len(table):
            raise ValueError("An account's history is spread over several files")
        pq.write_table(table, folder / f"features-{day}.parquet")
        sizes[str(day)] = len(table)
    return sizes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    paths = rbih.all_transactions(args.data.expanduser())
    clock = time.perf_counter()
    # The test date is left out on purpose, until the test set is opened.
    days = tuple(snapshot.day for snapshot in TRAIN)
    sizes = build(paths, days, args.derived.expanduser(), args.workers)
    print(f"{len(paths)} files in {time.perf_counter() - clock:.0f}s: {sizes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

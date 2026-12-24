"""Checks `counterparty_id` for personal details and for matching account IDs, showing no value.

    uv run python -m muleit.data.check_counterparty --data ~/muleit-data/rbih

Each value is reduced to its shape: digits become 9 and letters become A. Only shapes are counted.

If counterparties were accounts, money could be followed from one account to the next.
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
from muleit.data.inspect_rbih import groups, shown, tally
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


def percent(part: int, whole: int) -> float:
    return round(100 * part / whole, 2) if whole else 0.0


def match_accounts(counterparties: Counter, accounts: set[str]) -> dict:
    """How often a counterparty is an account, exactly and by its digits alone.

    Six-digit numbers often coincide, so the digit rate means nothing by itself. It is compared with
    the rate after adding 1 to 5 to every number, which breaks any real link.
    """
    direct = [value for value in counterparties if value in accounts]

    def number(value: str) -> int | None:
        # Only the plain form, such as CP_123456.
        found = re.fullmatch(r"[^\W\d_]+_(\d+)", value)
        return int(found[1]) if found else None

    account_numbers = {number(value) for value in accounts} - {None}
    numbers = {number(value) for value in counterparties} - {None}
    moved = [len({n + step for n in numbers} & account_numbers) for step in range(1, 6)]
    return {
        "distinct_values_matching": shown(len(direct)),
        "distinct_match_percent": percent(len(direct), len(counterparties)),
        "transactions_matching": shown(sum(counterparties[value] for value in direct)),
        "transaction_match_percent": percent(
            sum(counterparties[value] for value in direct), counterparties.total()
        ),
        "digits_only_match_percent": percent(len(numbers & account_numbers), len(numbers)),
        "digits_only_by_chance_percent": percent(sum(moved) // len(moved), len(numbers)),
    }


def check(paths: list[Path], accounts: set[str]) -> dict:
    """Totals only. Small groups are hidden."""
    shapes: Counter = Counter()
    seen: Counter = Counter()
    rows = missing = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=250_000, columns=[COLUMN]):
            column = pc.cast(batch[COLUMN], pa.string())
            rows += len(column)
            blank = pc.or_kleene(pc.is_null(column), pc.equal(column, ""))
            missing += pc.sum(blank).as_py() or 0
            seen.update(tally(column.filter(pc.invert(blank))))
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
        "matches_account_id": match_accounts(seen, accounts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("counterparty-check")
    data = args.data.expanduser()
    accounts = set(rbih.read(data, "accounts", ["account_id"])["account_id"].to_pylist())
    result = check(rbih.all_transactions(data), accounts)
    path = save_run(args.runs, run | {"data_source": "RBIH-NFPC-Phase-2", "result": result})
    print(path.read_text())
    return 1 if any(result["looks_personal"].values()) else 0


if __name__ == "__main__":
    sys.exit(main())

"""Which AMLworld days are cut off or incomplete? Reads no labels.

    uv run python -m muleit.data.amlworld_days --data ~/muleit-data/amlworld

Each day is compared with the median of 1-6 September, weekdays and weekends separately. The limits
come from docs/amlworld-plan.md, committed before the file was downloaded.
"""

import argparse
import hashlib
import sys
from datetime import date
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from muleit.data import amlworld
from muleit.eval.runs import save_run, start_run

REFERENCE = [f"2022-09-{n:02}" for n in range(1, 7)]
LOWEST, HIGHEST = 0.5, 2.0
MEASURES = ("payments", "active_accounts")


def is_weekend(day: str) -> bool:
    return date.fromisoformat(day).weekday() >= 5


def check_days(days: dict[str, dict]) -> dict[str, dict]:
    """Add each day's ratio to normal, and whether it is complete."""
    result = {}
    for day, counts in days.items():
        alike = [d for d in REFERENCE if d in days and is_weekend(d) == is_weekend(day)]
        ratios = {m: counts[m] / median(days[d][m] for d in alike) for m in MEASURES}
        result[day] = counts | {
            "ratio_to_normal": {m: round(r, 4) for m, r in ratios.items()},
            "complete": min(ratios.values()) >= LOWEST and counts["hours"] == 24,
            "unusually_busy": max(ratios.values()) > HIGHEST,
        }
    return result


def account_numbers(table: pa.Table) -> tuple[np.ndarray, np.ndarray]:
    """Whole numbers for sender and receiver. An account is its bank and its account number."""
    ends = [
        pc.binary_join_element_wise(
            table[f"{end}_bank"].cast(pa.string()), table[f"{end}_account"].cast(pa.string()), "|"
        )
        for end in ("from", "to")
    ]
    both = pa.chunked_array(ends[0].chunks + ends[1].chunks).combine_chunks()
    numbers = both.dictionary_encode().indices.to_numpy()
    return numbers[: len(table)], numbers[len(table) :]


def minutes_of(table: pa.Table) -> np.ndarray:
    return table["time"].cast(pa.int64()).to_numpy() // 60


def shared_minutes(table: pa.Table) -> dict:
    """Payments whose sender or receiver has another payment in the same minute."""
    sender, receiver = account_numbers(table)
    minutes = minutes_of(table)
    size = int(max(sender.max(), receiver.max())) + 1
    minutes = minutes - minutes.min()
    sent, received = minutes * size + sender, minutes * size + receiver
    different = sender != receiver
    keys, counts = np.unique(np.concatenate([sent, received[different]]), return_counts=True)
    crowded = keys[counts > 1]
    shares = np.isin(sent, crowded) | np.isin(received, crowded)
    straight_on = np.isin(sent[different], received[different])
    return {"payments": int(shares.sum()), "in_and_out": int(straight_on.sum())}


def daily(table: pa.Table) -> dict[str, dict]:
    sender, receiver = account_numbers(table)
    days = table["time"].cast(pa.date32(), False).cast(pa.string()).to_numpy()
    hours = pc.hour(table["time"]).to_numpy()
    names = table["payment_type"].cast(pa.string()).to_numpy()
    found = {}
    for day in np.unique(days.astype(str)):
        chosen = days == day
        types, counts = np.unique(names[chosen].astype(str), return_counts=True)
        found[str(day)] = {
            "payments": int(chosen.sum()),
            "active_accounts": len(np.union1d(sender[chosen], receiver[chosen])),
            "hours": len(np.unique(hours[chosen])),
            "payment_type_percent": {
                str(t): round(100 * int(c) / int(chosen.sum()), 2)
                for t, c in zip(types, counts, strict=True)
            },
        }
    return found


def blanks(table: pa.Table) -> dict[str, int]:
    counts = {}
    for name in table.column_names:
        column = table[name]
        empty = column.null_count
        if name != "time":
            empty += pc.sum(pc.equal(column.cast(pa.string()), "")).as_py() or 0
        if empty:
            counts[name] = empty
    return counts


def summarise(table: pa.Table) -> dict:
    sender, receiver = account_numbers(table)
    minutes = minutes_of(table)
    plain = pa.table(
        {
            n: table[n].cast(pa.string()) if pa.types.is_dictionary(table[n].type) else table[n]
            for n in table.column_names
        }
    )
    different = plain.group_by(plain.column_names).aggregate([]).num_rows
    return {
        "payments": len(table),
        "accounts": len(np.union1d(sender, receiver)),
        "first": str(pc.min(table["time"])),
        "last": str(pc.max(table["time"])),
        "in_time_order": bool(np.all(np.diff(minutes) >= 0)),
        "extra_copies": len(table) - different,
        "blank_values": blanks(table),
        "to_oneself": int((sender == receiver).sum()),
        "share_a_minute": shared_minutes(table),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("amlworld-days")
    path = args.data.expanduser() / amlworld.FILE
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    table = amlworld.load(path)
    record = {
        "data_source": "IBM AMLworld HI-Small (synthetic)",
        "file": {"name": path.name, "bytes": path.stat().st_size, "sha256": digest},
        "labels_used": False,
        "limits": {"lowest": LOWEST, "highest": HIGHEST, "compared_with": REFERENCE},
        "whole_file": summarise(table),
        "days": check_days(daily(table)),
    }
    print(save_run(args.runs, run | record))
    return 0


if __name__ == "__main__":
    sys.exit(main())

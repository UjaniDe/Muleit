"""Splits AMLworld by day and locks the test days.

    uv run python -m muleit.eval.amlworld_split --data ~/muleit-data/amlworld \\
        --derived ~/muleit-data/derived/amlworld

Payments and labels go into separate files, so code that reads payments can't see a label by
accident. Nothing here prints or saves how many test payments are laundering.
"""

import argparse
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from muleit.data import amlworld
from muleit.eval.runs import start_run

DAYS = {"train": range(1, 7), "validation": range(7, 9), "test": range(9, 11)}
PAYMENTS = "payments.parquet"
LOCK = Path("locked/amlworld-test.json")
LOG = Path("locked/amlworld-test-log.jsonl")
PLAN = Path("docs/amlworld-plan.md")
APPROVED = "Status: approved to open the test days"
LARGEST_WRITE = 500_000_000  # the prepared tables can't be bigger than the raw file


def label_file(name: str) -> str:
    return f"labels-{name}.parquet"


def fingerprint(labels: pa.Table) -> str:
    """Covers which payments are in the set as well as their labels."""
    content = hashlib.sha256()
    for name in ("row", amlworld.LABEL):
        content.update(labels[name].to_numpy().astype("<i8").tobytes())
    return content.hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def prepare(raw: Path, folder: Path, lock: Path = LOCK) -> None:
    if lock.exists():
        raise FileExistsError(f"{lock} exists: the test days are already locked")
    table = amlworld.load(raw)
    day = pc.day(table["time"])
    # `row` is the place in the raw file. It is kept for tracing and leak checks, never as an input.
    table = table.append_column("row", pa.array(np.arange(len(table)))).append_column("day", day)
    table = table.append_column(amlworld.LABEL, amlworld.load_labels(raw))
    table = table.filter(pc.less_equal(table["day"], DAYS["test"][-1]))
    table = table.sort_by([("time", "ascending"), ("row", "ascending")])
    days = table["day"].to_numpy()
    names = np.select([np.isin(days, list(chosen)) for chosen in DAYS.values()], list(DAYS), "")
    table = table.append_column("set", pa.array(names))

    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.drop_columns([amlworld.LABEL]), folder / PAYMENTS)
    for name in DAYS:
        chosen = table.filter(pc.equal(table["set"], name)).select(["row", amlworld.LABEL])
        pq.write_table(chosen, folder / label_file(name))
    record = {
        "days": [f"2022-09-{n:02}" for n in DAYS["test"]],
        "payments": len(chosen),  # the last set written is the test set
        "labels_sha256": fingerprint(chosen),
        "payments_sha256": file_hash(folder / PAYMENTS),
    }
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x") as file:
        json.dump(record, file, indent=2)
        file.write("\n")


def payments(folder: Path, name: str) -> pa.Table:
    """One set's payments in time order, without labels."""
    return pq.read_table(folder / PAYMENTS, filters=[("set", "=", name)])


def labels(folder: Path, name: str) -> np.ndarray:
    """Labels in the same order as `payments`. Never the test days."""
    if name not in ("train", "validation"):
        raise ValueError("The test days can only be opened with open_test")
    return pq.read_table(folder / label_file(name))[amlworld.LABEL].to_numpy()


def check_may_open(plan: Path = PLAN, log: Path = LOG, *, uncommitted: bool) -> None:
    if APPROVED not in plan.read_text().splitlines():
        raise ValueError(f"{plan} is not approved")
    if uncommitted:
        raise ValueError("Commit everything first, so the result can be traced to its code")
    if log.exists():
        raise ValueError("The test days have already been opened")


def open_test(
    folder: Path, lock: Path = LOCK, *, plan: Path = PLAN, log: Path = LOG, uncommitted: bool
) -> np.ndarray:
    """The locked labels, once. The opening is logged before anything is returned."""
    check_may_open(plan, log, uncommitted=uncommitted)
    record = json.loads(lock.read_text())
    table = pq.read_table(folder / label_file("test"))
    if (fingerprint(table), file_hash(folder / PAYMENTS)) != (
        record["labels_sha256"],
        record["payments_sha256"],
    ):
        raise ValueError("The test days have changed since they were locked")
    entry = {"time": datetime.now(UTC).isoformat(), "commit": start_run("open")["commit"]}
    log.write_text(json.dumps(entry) + "\n")
    return table[amlworld.LABEL].to_numpy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    args = parser.parse_args()
    raw = args.data.expanduser() / amlworld.FILE
    amlworld.check_space(needed=LARGEST_WRITE, free=shutil.disk_usage(raw.parent).free)
    prepare(raw, args.derived.expanduser())
    print(f"Locked {LOCK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Download and read AMLworld's HI-Small payments, never loading the label by default.

uv run python -m muleit.data.amlworld --data ~/muleit-data/amlworld
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv

DATASET = "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
FILE = "HI-Small_Trans.csv"
FILE_BYTES = 475_664_283  # Kaggle's listing, version 8
KEEP_FREE = 5 * 10**9

HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering"
)
LABEL = "label"
# Two columns in the file are both called "Account", so they are renamed by position.
NAMES = [
    "time",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "currency_received",
    "amount_paid",
    "currency_paid",
    "payment_type",
    LABEL,
]
INPUTS = NAMES[:-1]


def check_space(needed: int, free: int) -> None:
    """Stop before a write that would leave the disk nearly full."""
    if free - needed < KEEP_FREE:
        raise RuntimeError(
            f"This needs {needed / 1e9:.1f} GB and {free / 1e9:.1f} GB is free. "
            "It would leave less than 5 GB."
        )


def download(folder: Path) -> Path:
    path = folder / FILE
    # Kaggle's tool gives a half-finished download its final name, so check the size too.
    if path.exists() and path.stat().st_size == FILE_BYTES:
        return path
    folder.mkdir(parents=True, exist_ok=True)
    # Kaggle may send a zip, which sits beside the unpacked file for a moment.
    check_space(needed=2 * FILE_BYTES, free=shutil.disk_usage(folder).free)
    command = ["uvx", "kaggle", "datasets", "download", DATASET, "-f", FILE, "-p", str(folder)]
    subprocess.run(command, check=True)
    packed = folder / f"{FILE}.zip"
    if packed.exists():
        shutil.unpack_archive(packed, folder)
        packed.unlink()
    if path.stat().st_size != FILE_BYTES:
        raise RuntimeError(f"{path.name} is {path.stat().st_size} bytes, not {FILE_BYTES}.")
    return path


def check_header(path: Path) -> None:
    with path.open() as file:
        if file.readline().strip() != HEADER:
            raise ValueError("The file's columns are not the ones expected.")


def load_labels(path: Path) -> pa.ChunkedArray:
    """Only the label, in file order. Used once, to split the file and lock the test days."""
    check_header(path)
    return csv.read_csv(
        path,
        read_options=csv.ReadOptions(column_names=NAMES, skip_rows=1),
        convert_options=csv.ConvertOptions(
            include_columns=[LABEL], column_types={LABEL: pa.int8()}
        ),
    )[LABEL]


def load(path: Path) -> pa.Table:
    """Every column except the label, which the reader skips."""
    check_header(path)
    text = pa.dictionary(pa.int32(), pa.string())
    # Amounts stay as text: they are compared here, never added up.
    types = {name: text for name in INPUTS} | {
        "time": pa.timestamp("s"),
        "amount_received": pa.string(),
        "amount_paid": pa.string(),
    }
    return csv.read_csv(
        path,
        read_options=csv.ReadOptions(column_names=NAMES, skip_rows=1),
        convert_options=csv.ConvertOptions(
            include_columns=INPUTS, column_types=types, timestamp_parsers=["%Y/%m/%d %H:%M"]
        ),
    )


def before(times: np.ndarray, asked: np.ndarray) -> np.ndarray:
    """How many of the sorted `times` are strictly before each time asked about.

    Every model's history goes through this, so the same-minute rule can't differ between them.
    """
    return np.searchsorted(times, asked, side="left")


def earlier(minutes: np.ndarray) -> np.ndarray:
    """For payments in time order, how many came in strictly earlier minutes.

    Payment i may use rows [0, earlier[i]) and nothing else. Payments in the same minute can't be
    put in order, so they don't see each other.
    """
    if np.any(np.diff(minutes) < 0):
        raise ValueError("Payments must be in time order.")
    return before(minutes, minutes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    print(download(parser.parse_args().data.expanduser()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

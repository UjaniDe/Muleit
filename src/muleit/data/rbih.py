"""Reads the RBIH fraud challenge files, limited to approved columns.

This is an allowlist: a table or column that isn't in `COLUMNS` is refused before its file is
opened. See docs/datasets.md for the licence and for what is left out and why.
"""

from collections.abc import Iterator, Sequence
from enum import StrEnum
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


class Use(StrEnum):
    ID = "join key only"
    CANDIDATE = "possible model input"
    LABEL = "label"
    BANNED = "never a model input"


TRANSACTION_FILES = 396

COLUMNS: dict[str, dict[str, Use]] = {
    "accounts": {
        "account_id": Use.ID,
        "account_opening_date": Use.CANDIDATE,
        "product_family": Use.CANDIDATE,
        "rural_branch": Use.CANDIDATE,
        "kyc_compliant": Use.CANDIDATE,
        "nomination_flag": Use.CANDIDATE,
        "cheque_allowed": Use.CANDIDATE,
        "cheque_availed": Use.CANDIDATE,
        # Known only after an investigation, or measured after it.
        "account_status": Use.BANNED,
        "freeze_date": Use.BANNED,
        "unfreeze_date": Use.BANNED,
        "avg_balance": Use.BANNED,
        "monthly_avg_balance": Use.BANNED,
        "quarterly_avg_balance": Use.BANNED,
        "daily_avg_balance": Use.BANNED,
    },
    "train_labels": {
        "account_id": Use.ID,
        "is_mule": Use.LABEL,
        # Filled in only for mules, so each one gives the answer away.
        "mule_flag_date": Use.BANNED,
        "alert_reason": Use.BANNED,
        "flagged_by_branch": Use.BANNED,
    },
    "transactions": {
        "account_id": Use.ID,
        "transaction_timestamp": Use.CANDIDATE,
        "mcc_code": Use.CANDIDATE,
        "channel": Use.CANDIDATE,
        "amount": Use.CANDIDATE,
        "txn_type": Use.CANDIDATE,
        # Checked first: coded values only (run counterparty-check-20261224T082753Z-b126f54).
        "counterparty_id": Use.ID,
    },
}


def files(data_dir: Path, table: str) -> list[Path]:
    """The files that make up an approved table, in a fixed order."""
    _approve(table, ())
    pattern = "transactions/batch-*/part_*.parquet" if table == "transactions" else None
    found = sorted(data_dir.glob(pattern or f"{table}.parquet"))
    if not found:
        raise FileNotFoundError(f"No {table} files in {data_dir}")
    return found


def all_transactions(data_dir: Path) -> list[Path]:
    """Every transaction file. Refuses a partial download, which would quietly skew results."""
    found = files(data_dir, "transactions")
    if len(found) != TRANSACTION_FILES:
        raise FileNotFoundError(f"Found {len(found)} of {TRANSACTION_FILES} transaction files")
    for path in found:
        pq.read_schema(path)  # fails if the file is cut short, because the schema is at the end
    return found


def read(data_dir: Path, table: str, columns: Sequence[str]) -> pa.Table:
    """Load approved columns of a small table."""
    _approve(table, columns)
    # ParquetFile, unlike read_table, can't add columns based on folder names.
    return pa.concat_tables(
        pq.ParquetFile(path).read(columns=list(columns)) for path in files(data_dir, table)
    )


def batches(path: Path, table: str, columns: Sequence[str]) -> Iterator[pa.RecordBatch]:
    """Stream approved columns of one file, so a large table never has to fit in memory."""
    _approve(table, columns)
    yield from pq.ParquetFile(path).iter_batches(batch_size=250_000, columns=list(columns))


def _approve(table: str, columns: Sequence[str]) -> None:
    if table not in COLUMNS:
        raise ValueError(f"Table is not approved: {table}")
    refused = [column for column in columns if column not in COLUMNS[table]]
    if refused:
        raise ValueError(f"Columns are not approved in {table}: {refused}")

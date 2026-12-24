"""Describes the RBIH files using totals only.

    uv run python -m muleit.data.inspect_rbih --data ~/muleit-data/rbih \\
        --out docs/reports/rbih-inspection.md

No account ID is ever written out, and groups smaller than `MIN_GROUP` are hidden.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from muleit.data import rbih
from muleit.eval.runs import save_run, start_run

MIN_GROUP = 10
HIDDEN = f"<{MIN_GROUP}"
SOURCE = {
    "name": "RBIH-NFPC-Phase-2, released by RBIH",
    "url": "https://www.kaggle.com/datasets/abhyudayrbih/rbih-nfpc-phase-2",
    "kaggle_subtitle": "Labeled Mule Account Synthetic Dataset Based on Real-world Mule patterns",
    "licence": "CC BY-NC-SA 4.0 (non-commercial)",
}
AMOUNT_LIMITS = [0, 100, 1_000, 10_000, 100_000, 1_000_000]  # rupees


def shown(count: int) -> int | str:
    """A count that is safe to publish."""
    return HIDDEN if 0 < count < MIN_GROUP else count


def groups(counts: Counter) -> dict[str, int | str]:
    """Largest first, with small groups combined so their names aren't published either."""
    large = {
        "(not recorded)" if key in (None, "") else str(key): n
        for key, n in counts.most_common()
        if n >= MIN_GROUP
    }
    small = sum(n for n in counts.values() if n < MIN_GROUP)
    return large | ({"(groups under 10)": shown(small)} if small else {})


def blanks_to_null(column: pa.ChunkedArray | pa.Array) -> pa.ChunkedArray | pa.Array:
    """The files may use empty text for a missing value."""
    if pa.types.is_string(column.type) or pa.types.is_large_string(column.type):
        return pc.if_else(pc.equal(column, ""), None, column)
    return column


def as_time(column: pa.ChunkedArray | pa.Array) -> pa.ChunkedArray | pa.Array:
    return pc.cast(blanks_to_null(column), pa.timestamp("us"))


def tally(column: pa.ChunkedArray | pa.Array) -> Counter:
    return Counter({row["values"]: row["counts"] for row in pc.value_counts(column).to_pylist()})


def month_range(times: list) -> list[str] | None:
    """Months, not exact times, because the first and last rows each belong to one person."""
    times = [time for time in times if time is not None]
    return [f"{min(times):%Y-%m}", f"{max(times):%Y-%m}"] if times else None


def describe_columns(table: pa.Table, name: str) -> dict[str, dict]:
    return {
        column: {
            "type": str(table[column].type),
            "missing": shown(blanks_to_null(table[column]).null_count),
            "use": str(rbih.COLUMNS[name][column]),
        }
        for column in table.column_names
    }


def columns_not_read(path: Path, name: str) -> list[str]:
    """Names only. This reads the file's description, not its rows."""
    return [column for column in pq.read_schema(path).names if column not in rbih.COLUMNS[name]]


def inspect_accounts(data_dir: Path) -> dict:
    accounts = rbih.read(data_dir, "accounts", list(rbih.COLUMNS["accounts"]))
    labels = rbih.read(data_dir, "train_labels", list(rbih.COLUMNS["train_labels"]))
    is_mule = pc.cast(labels["is_mule"], pa.int64())
    if set(pc.unique(is_mule).to_pylist()) - {0, 1}:
        raise ValueError("is_mule has values other than 0 and 1")
    mule_ids = pc.filter(labels["account_id"], pc.equal(is_mule, 1))
    other_ids = pc.filter(labels["account_id"], pc.equal(is_mule, 0))

    after_the_fact = {}
    for group, ids in [("mules", mule_ids), ("not flagged", other_ids)]:
        rows = accounts.filter(pc.is_in(accounts["account_id"], ids.combine_chunks()))
        after_the_fact[group] = {
            "accounts": shown(len(rows)),
            "account_status": groups(tally(rows["account_status"])),
            "has freeze_date": shown(
                len(rows) - blanks_to_null(rows["freeze_date"]).null_count,
            ),
        }

    opened = pc.min_max(as_time(accounts["account_opening_date"])).as_py()
    flagged = pc.min_max(as_time(labels["mule_flag_date"])).as_py()
    known = pc.is_in(labels["account_id"], accounts["account_id"].combine_chunks())
    return {
        "accounts": {
            "rows": len(accounts),
            "repeated_account_ids": shown(len(accounts) - pc.count_distinct(accounts[0]).as_py()),
            "opened": month_range(list(opened.values())),
            "columns": describe_columns(accounts, "accounts"),
            "not_read": columns_not_read(rbih.files(data_dir, "accounts")[0], "accounts"),
        },
        "train_labels": {
            "rows": len(labels),
            "repeated_account_ids": shown(len(labels) - pc.count_distinct(labels[0]).as_py()),
            "not_in_accounts": shown(len(labels) - pc.sum(known).as_py()),
            "mules": shown(len(mule_ids)),
            "mule_rate_percent": round(100 * len(mule_ids) / len(labels), 2)
            if len(mule_ids) >= MIN_GROUP
            else None,
            "flagged": month_range(list(flagged.values())),
            "alert_reasons": groups(tally(labels["alert_reason"].filter(pc.equal(is_mule, 1)))),
            "columns": describe_columns(labels, "train_labels"),
            "not_read": columns_not_read(rbih.files(data_dir, "train_labels")[0], "train_labels"),
        },
        "after_the_fact_columns": after_the_fact,
    }


def inspect_transactions(data_dir: Path) -> dict:
    labels = rbih.read(data_dir, "train_labels", ["account_id", "is_mule", "mule_flag_date"])
    mules = labels.filter(pc.equal(pc.cast(labels["is_mule"], pa.int64()), 1))
    mule_ids = mules["account_id"].combine_chunks()
    mule_names = set(mule_ids.to_pylist())
    flag_dates = as_time(mules["mule_flag_date"]).combine_chunks()

    names = list(rbih.COLUMNS["transactions"])
    paths = rbih.files(data_dir, "transactions")
    count: Counter = Counter()
    missing: Counter = Counter()
    channels: Counter = Counter()
    directions: Counter = Counter()
    years: Counter = Counter()
    sizes: Counter = Counter()
    files_per_account: Counter = Counter()
    ends = []
    months_per_file = []
    types = {}
    for path in paths:
        in_file: set = set()
        file_ends = []
        for batch in rbih.batches(path, "transactions", names):
            count["rows"] += len(batch)
            types = {name: str(batch[name].type) for name in names}
            for name in names:
                missing[name] += blanks_to_null(batch[name]).null_count
            in_file.update(pc.unique(batch["account_id"]).to_pylist())
            channels.update(tally(batch["channel"]))
            directions.update(tally(batch["txn_type"]))

            times = as_time(batch["transaction_timestamp"])
            years.update(tally(pc.year(times)))
            file_ends += pc.min_max(times).as_py().values()

            amount = pc.cast(batch["amount"], pa.float64())
            paise = pc.multiply(amount, 100.0)
            uneven = pc.greater(pc.abs(pc.subtract(paise, pc.round(paise))), 1e-3)
            count["not_whole_paise"] += pc.sum(uneven).as_py() or 0
            count["negative"] += pc.sum(pc.less(amount, 0.0)).as_py() or 0
            for low, high in zip(AMOUNT_LIMITS, [*AMOUNT_LIMITS[1:], None], strict=True):
                inside = pc.greater_equal(amount, float(low))
                if high is not None:
                    inside = pc.and_(inside, pc.less(amount, float(high)))
                label = f"{low:,} to under {high:,}" if high is not None else f"{low:,} or more"
                sizes[label] += pc.sum(inside).as_py() or 0

            position = pc.index_in(batch["account_id"], value_set=mule_ids)
            count["by_mules"] += len(position) - position.null_count
            # Flag dates have no time of day, so the flag day itself is included.
            since = pc.greater_equal(times, pc.take(flag_dates, position))
            count["by_mules_since_flag"] += pc.sum(since).as_py() or 0
        files_per_account.update(in_file)
        ends += file_ends
        months_per_file.append(month_range(file_ends))

    return {
        "files": [str(path.relative_to(data_dir)) for path in paths],
        "rows": count["rows"],
        "accounts_seen": shown(len(files_per_account)),
        "mules_seen": shown(len(mule_names & files_per_account.keys())),
        "accounts_in_more_than_one_file": shown(sum(n > 1 for n in files_per_account.values())),
        "period": month_range(ends),
        "different_periods_across_files": len({tuple(m) for m in months_per_file if m}),
        "years": dict(sorted(groups(years).items())),
        "channels": groups(channels),
        "directions": groups(directions),
        "negative_amounts": shown(count["negative"]),
        "amounts_not_whole_paise": shown(count["not_whole_paise"]),
        "amounts_in_rupees": {label: shown(n) for label, n in sizes.items()},
        "by_mules": shown(count["by_mules"]),
        "by_mules_since_flag_date": shown(count["by_mules_since_flag"]),
        "columns": {
            name: {
                "type": types[name],
                "missing": shown(missing[name]),
                "use": str(rbih.COLUMNS["transactions"][name]),
            }
            for name in names
        },
        "not_read": columns_not_read(paths[0], "transactions"),
    }


def inspect(data_dir: Path) -> dict:
    """Everything the report says, already safe to publish."""
    return inspect_accounts(data_dir) | {"transactions": inspect_transactions(data_dir)}


def number(value: int | str | None) -> str:
    return f"{value:,}" if isinstance(value, int) else str(value)


def table(headings: list[str], rows: list[list]) -> str:
    lines = [headings, ["---"] * len(headings), *rows]
    # A stray "|" in a data value would break the table.
    cells = [[number(cell).replace("|", "\\|") for cell in line] for line in lines]
    return "\n".join(f"| {' | '.join(line)} |" for line in cells) + "\n"


def pairs(first: str, second: str, values: dict) -> str:
    return table([first, second], [[key, value] for key, value in values.items()])


def column_section(part: dict) -> str:
    rows = [[f"`{n}`", c["type"], c["missing"], c["use"]] for n, c in part["columns"].items()]
    skipped = ", ".join(f"`{name}`" for name in part["not_read"]) or "none"
    return table(["Column", "Type", "Missing", "Use"], rows) + f"\nColumns not read: {skipped}\n"


def render(run: dict, result: dict) -> str:
    accounts, labels = result["accounts"], result["train_labels"]
    moves, after = result["transactions"], result["after_the_fact_columns"]
    return f"""# RBIH dataset inspection

Generated by `muleit.data.inspect_rbih`. Don't edit by hand.

- **Run ID:** `{run["run_id"]}`
- **Source:** [{SOURCE["name"]}]({SOURCE["url"]}). Kaggle's subtitle: "{SOURCE["kaggle_subtitle"]}"
- **Licence:** {SOURCE["licence"]}. Used only in the `portfolio` build.
- **Sample:** transaction figures cover {len(moves["files"])} of 396 files, not the whole dataset.
- **Privacy:** totals only. Groups under {MIN_GROUP} are hidden.

## Labels

{pairs("Measure", "Value", {
    "Labelled accounts": labels["rows"],
    "Mules": labels["mules"],
    "Mule rate, %": labels["mule_rate_percent"],
    "Mules flagged between": labels["flagged"] and " and ".join(labels["flagged"]),
    "Labelled accounts missing from `accounts`": labels["not_in_accounts"],
    "Repeated account IDs": labels["repeated_account_ids"],
})}
{pairs("Alert reason", "Mules", labels["alert_reasons"])}
## Columns that give the answer away

These are known only after an investigation, so models never see them.

{table(["Group", "Accounts", "Status", "Has a freeze date"], [
    [group, part["accounts"],
     ", ".join(f"{key}: {number(n)}" for key, n in part["account_status"].items()),
     part["has freeze_date"]]
    for group, part in after.items()
])}
## Accounts

{pairs("Measure", "Value", {
    "Accounts": accounts["rows"],
    "Repeated account IDs": accounts["repeated_account_ids"],
    "Opened between": accounts["opened"] and " and ".join(accounts["opened"]),
})}
## Transactions (sample)

{pairs("Measure", "Value", {
    "Transactions": moves["rows"],
    "Accounts seen": moves["accounts_seen"],
    "Mules seen": moves["mules_seen"],
    "Accounts in more than one sampled file": moves["accounts_in_more_than_one_file"],
    "Between": moves["period"] and " and ".join(moves["period"]),
    "Different date ranges across files": moves["different_periods_across_files"],
    "By mules": moves["by_mules"],
    "By mules, on or after their flag date": moves["by_mules_since_flag_date"],
    "Negative amounts (reversals)": moves["negative_amounts"],
    "Amounts that aren't whole paise": moves["amounts_not_whole_paise"],
})}
{pairs("Year", "Transactions", moves["years"])}
{pairs("Amount, rupees", "Transactions", moves["amounts_in_rupees"])}
{pairs("Direction", "Transactions", moves["directions"])}
{pairs("Channel", "Transactions", moves["channels"])}
## Columns

### accounts

{column_section(accounts)}
### train_labels

{column_section(labels)}
### transactions (sample)

{column_section(moves)}"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()

    run = start_run("rbih-inspection")
    result = inspect(args.data.expanduser())
    path = save_run(args.runs, run | {"data_source": SOURCE, "result": result})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(run, result))
    print(f"Saved {path} and {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

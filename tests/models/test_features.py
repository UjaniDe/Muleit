import random
from datetime import date, datetime, timedelta

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from muleit.models.features import READ, build, features

DAY = date(2024, 6, 30)


def moves(rows):
    """Rows of (account, time, rupees, C or D, channel, counterparty)."""
    columns = [[row[i] for row in rows] for i in range(6)]
    account, when, rupees, direction, channel, counterparty = columns
    return pa.table(
        {
            "account_id": pa.array(account, pa.string()),
            "transaction_timestamp": pa.array(when, pa.string()),
            "mcc_code": pa.array([1] * len(rows), pa.int64()),
            "channel": pa.array(channel, pa.string()),
            "amount": pa.array(rupees, pa.float64()),
            "txn_type": pa.array(direction, pa.string()),
            "counterparty_id": pa.array(counterparty, pa.string()),
        }
    ).select(READ)


HISTORY = [
    ("a", "2024-06-30T23:59:59", 1_000.0, "C", "UPC", "x"),
    ("a", "2024-06-30T01:00:00", 600.0, "D", "ATW", "y"),
    ("a", "2024-06-01T12:00:00", 49_999.0, "C", "CSD", "x"),
    ("a", "2024-05-31T12:00:00", 0.29, "D", "UPD", "z"),
    ("b", "2024-01-05T12:00:00", 10.0, "D", "UPD", "x"),
]


def row(table, account):
    return next(r for r in table.to_pylist() if r["account_id"] == account)


def test_values_worked_out_by_hand():
    a = row(features(moves(HISTORY), DAY), "a")
    assert (a["transactions_30d"], a["transactions_90d"]) == (3, 4)
    assert (a["money_in_30d"], a["money_out_30d"]) == (5_099_900, 60_000)
    assert a["money_out_90d"] == 60_029
    assert a["largest_30d"] == 4_999_900
    assert (a["counterparties_30d"], a["counterparties_90d"]) == (2, 3)
    assert (a["active_days_30d"], a["in_and_out_days_30d"]) == (2, 1)
    assert a["same_day_through_30d"] == 60_000
    assert a["days_since_last"] == 0
    third = pytest.approx(1 / 3)
    shares = ["round", "near_limit", "night", "cash_out", "cash_in", "upi"]
    assert [a[f"{name}_share_30d"] for name in shares] == [third] * 6
    assert a["credits_share_30d"] == pytest.approx(2 / 3)


def test_quiet_window_has_no_money_and_unknown_averages():
    b = row(features(moves(HISTORY), DAY), "b")
    assert (b["transactions_30d"], b["money_out_30d"], b["active_days_30d"]) == (0, 0, 0)
    assert b["mean_size_30d"] is None
    assert b["transactions_180d"] == 1


@pytest.mark.parametrize(
    ("when", "days"),
    [
        ("2024-07-01T00:00:00", None),
        ("2024-06-30T00:00:00", 0),
        ("2024-06-29T23:59:59", 1),
        ("2024-01-03T00:00:00", 179),
        ("2024-01-02T23:59:59", None),
    ],
)
def test_only_the_180_days_up_to_the_snapshot_count(when, days):
    table = features(moves([("a", when, 1.0, "C", "UPC", "x")]), DAY)
    assert [r["days_since_last"] for r in table.to_pylist()] == ([] if days is None else [days])


def test_the_future_changes_nothing():
    rng = random.Random(1)
    start = datetime(2024, 7, 1)
    future = [
        (rng.choice("ab"), (start + timedelta(hours=n)).isoformat(), 9e6, "D", "ATW", f"f{n}")
        for n in range(50)
    ]
    assert features(moves(future + HISTORY), DAY).equals(features(moves(HISTORY), DAY))


def test_a_reversal_reduces_the_money_out():
    history = [
        ("a", "2024-06-30T10:00:00", 500.0, "D", "UPD", "x"),
        ("a", "2024-06-30T11:00:00", -500.0, "D", "UPD", "x"),
    ]
    a = row(features(moves(history), DAY), "a")
    assert (a["money_out_30d"], a["reversals_share_30d"]) == (0, 0.5)


def test_no_date_or_history_length_among_the_inputs():
    names = set(features(moves(HISTORY), DAY).schema.names) - {"account_id", "days_since_last"}
    assert all(name.endswith(("_30d", "_90d", "_180d")) for name in names)


def write(folder, name, rows):
    path = folder / name
    pq.write_table(moves(rows), path)
    return path


def built(folder, *parts):
    folder.mkdir()
    paths = [write(folder, f"{n}.parquet", rows) for n, rows in enumerate(parts)]
    build(paths, (DAY,), folder, 2)
    return pq.read_table(folder / "features-2024-06-30.parquet").sort_by("account_id")


def test_a_history_spread_over_files_gives_the_same_features(tmp_path):
    expected = features(moves(HISTORY), DAY)
    a, b = [r for r in HISTORY if r[0] == "a"], [r for r in HISTORY if r[0] == "b"]
    assert built(tmp_path / "one", HISTORY).equals(expected)
    assert built(tmp_path / "separate", a, b).equals(expected)
    assert built(tmp_path / "spread", a[:1], b + a[1:3], a[3:]).equals(expected)

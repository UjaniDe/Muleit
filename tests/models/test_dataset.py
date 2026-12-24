from datetime import date

import numpy as np
import pyarrow as pa
import pytest

from muleit.models.dataset import Rows, apply, balance, fill
from muleit.models.features import WINDOWS, features
from muleit.models.last_file import file_alone, reveals_file
from tests.models.test_features import DAY, HISTORY, moves


def test_an_account_with_no_history_is_kept():
    names, values = fill(["a", "nobody"], features(moves(HISTORY), DAY))
    row = dict(zip(names, values[1], strict=True))
    assert (row["transactions_180d"], row["money_in_30d"]) == (0, 0)
    assert row["days_since_last"] == 180
    assert np.isnan(row["mean_size_30d"]) and np.isnan(row["through_ratio_30d"])
    assert dict(zip(names, values[0], strict=True))["transactions_30d"] == 3


def test_ratios():
    names, values = fill(["a"], features(moves(HISTORY), DAY))
    row = dict(zip(names, values[0], strict=True))
    assert row["through_ratio_30d"] == pytest.approx(60_000 / 5_099_900)
    assert row["transactions_change"] == pytest.approx(3 / (4 / 6))


def test_marks_of_the_added_file_cannot_reach_the_features():
    """Seconds, and the kind of counterparty code, show that a row was added afterwards."""
    history = moves(HISTORY)
    disguised = history.set_column(
        history.schema.get_field_index("transaction_timestamp"),
        "transaction_timestamp",
        pa.array([time[:17] + "07" for time in history["transaction_timestamp"].to_pylist()]),
    )
    codes = [f"ACCT_{ord(code)}" for code in history["counterparty_id"].to_pylist()]
    disguised = disguised.set_column(
        history.schema.get_field_index("counterparty_id"), "counterparty_id", pa.array(codes)
    )
    assert features(disguised, DAY).equals(features(history, DAY))


def test_no_input_names_the_file():
    names, _ = fill(["a"], features(moves(HISTORY), DAY))
    assert not [n for n in names if any(word in n for word in ("file", "second", "position"))]
    assert len(names) == len(set(names)) and len(WINDOWS) == 3


def world(seed, count=6_000):
    """Mules are ten times as common in the file, and `size` reveals the file."""
    rng = np.random.default_rng(seed)
    in_file = rng.random(count) < 0.1
    labels = (rng.random(count) < np.where(in_file, 0.2, 0.02)).astype(int)
    values = np.column_stack([rng.normal(size=count) + 2 * in_file, rng.normal(size=count)])
    names = np.array([f"{seed}-{n}" for n in range(count)])
    return Rows(date(2024, 1, 1), names, ("size", "noise"), values, labels, in_file, {})


def test_reweighting_makes_mules_equally_common_and_keeps_totals():
    rows = world(1)
    weight = apply(balance(rows.in_file, rows.labels), rows.in_file, rows.labels)
    inside, outside = (
        np.average(rows.labels[rows.in_file == group], weights=weight[rows.in_file == group])
        for group in (True, False)
    )
    assert inside == pytest.approx(outside) == pytest.approx(rows.labels.mean())
    assert weight.sum() == pytest.approx(len(weight))
    assert weight[rows.in_file].sum() == pytest.approx(rows.in_file.sum())


def test_file_membership_is_worth_nothing_after_reweighting():
    result = file_alone([world(1)], world(2))
    assert result["before_reweighting"]["low"] > 0.6
    assert result["after_reweighting"]["auc"] == 0.5
    assert result["no_better_than_guessing"]


def test_weights_that_do_not_suit_validation_fail_the_check():
    # In validation the file is a far stronger sign than it was in training.
    other = world(2)
    labels = np.where(other.in_file, np.arange(len(other.labels)) % 2, other.labels)
    changed = Rows(*(getattr(other, n) if n != "labels" else labels for n in other.__annotations__))
    assert not file_alone([world(1)], changed)["no_better_than_guessing"]


def test_a_feature_that_reveals_the_file_is_named():
    result = reveals_file(world(1), world(2))
    assert result["low"] > 0.85
    assert next(iter(result["features"])) == "size"
    assert result["features"]["noise"]["auc_alone"] == pytest.approx(0.5, abs=0.05)

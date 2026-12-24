import inspect
import random
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from muleit.models import crossval, graph_data
from muleit.models.features import READ, features
from muleit.models.graph_data import (
    AVERAGED,
    NEIGHBOUR_INPUTS,
    build_links,
    day_links,
    neighbour_features,
)

DAY = date(2024, 6, 30)
RING = [f"ring{n}" for n in range(6)]


def payment(account, counterparty, day="2024-06-01", amount=100.0, kind="D"):
    return (account, f"{day}T10:00:00", "", "UPC", amount, kind, counterparty)


def moves(rows):
    columns = zip(*rows, strict=True)
    return pa.table(dict(zip(READ, map(list, columns), strict=True)))


def crowd(seed=1, accounts=1_000, counterparties=900, each=4):
    """People who pay random counterparties, so nobody shares many by design.

    A shop used by more than 1% of people is ignored as a hub, so there are plenty of shops.
    """
    rng = random.Random(seed)
    return [
        payment(f"person{n}", f"shop{shop}")
        for n in range(accounts)
        for shop in rng.sample(range(counterparties), each)
    ]


def ring(day="2024-06-01"):
    return [payment(member, f"boss{n}", day) for member in RING for n in range(6)]


def graph(rows, day=DAY):
    table = moves(rows)
    found = neighbour_features(day_links(table, day), features(table, day), random.Random(1))
    return {row["account_id"]: row for row in found.to_pylist()}


def test_a_planted_group_is_found():
    found = graph(crowd() + ring() + [payment(member, "corner") for member in RING])
    assert {found[member]["group_size"] for member in RING} == {6}
    assert {found[member]["close_accounts"] for member in RING} == {5}
    assert found["ring0"]["most_shared"] == 7
    assert np.mean([found[f"person{n}"]["group_size"] > 1 for n in range(1_000)]) < 0.05


def test_future_links_change_nothing():
    """A group that only starts dealing together tomorrow must be invisible today."""
    today = crowd() + [payment(member, f"shop{n}") for n, member in enumerate(RING)]
    planted = today + ring(day="2024-07-01")
    seen, expected = graph(planted), graph(today)
    assert seen.keys() == expected.keys()
    for account, row in expected.items():
        assert seen[account].pop("group") == row.pop("group")
        assert seen[account] == pytest.approx(row, nan_ok=True)
    assert {graph(planted)[member]["group_size"] for member in RING} == {1}
    assert day_links(moves(planted), DAY).equals(day_links(moves(today), DAY))
    # The day after, the same payments show the group.
    later = graph(planted, date(2024, 7, 1))
    assert {later[member]["group_size"] for member in RING} == {6}


def test_payments_older_than_180_days_are_not_links():
    old = crowd() + [payment(member, "corner") for member in RING] + ring(day="2023-12-01")
    assert graph(old)["ring0"]["group_size"] == 1


def test_links_add_up_money_and_payments():
    rows = [
        payment("a", "x", "2024-06-01", 10.0, "C"),
        payment("a", "x", "2024-06-29", 4.5, "D"),
        payment("a", "y", "2024-06-30", 1.0, "D"),
    ]
    found = {r["counterparty_id"]: r for r in day_links(moves(rows), DAY).to_pylist()}
    assert found["x"] == {
        "account_id": "a",
        "counterparty_id": "x",
        "money_in": 1_000,
        "money_out": 450,
        "payments": 2,
        "days_ago": 1,
    }


def test_averages_leave_out_the_account_itself():
    # Each ring member makes a different number of payments: 6, 7, 8, 9, 10, 11.
    extra = [payment(m, "boss0") for n, m in enumerate(RING) for _ in range(n)]
    found = graph(crowd() + ring() + extra)
    assert found["ring0"]["group_transactions_30d"] == pytest.approx((7 + 8 + 9 + 10 + 11) / 5)
    # Ring members only reach each other, so both averages see the same people.
    assert found["ring5"]["nearby_transactions_30d"] == pytest.approx((6 + 7 + 8 + 9 + 10) / 5)


def test_an_account_reached_by_nobody_has_missing_averages():
    found = graph(crowd() + ring() + [payment("alone", "nobody else")])["alone"]
    assert found["group_size"] == 1 and found["close_accounts"] == 0
    assert np.isnan(found["group_money_in_30d"]) and np.isnan(found["nearby_money_in_30d"])


def test_files_are_joined_and_the_last_one_can_be_left_out(tmp_path):
    parts = [[payment("a", "x")], [payment("a", "x"), payment("b", "x")], [payment("a", "x")]]
    paths = [tmp_path / f"{n}.parquet" for n in range(3)]
    for path, rows in zip(paths, parts, strict=True):
        pq.write_table(moves(rows), path)
    build_links(paths, (DAY,), tmp_path, 2)
    counts = []
    for folder in ("", "without-last-file"):
        table = pq.read_table(tmp_path / folder / f"links-{DAY}.parquet").sort_by("account_id")
        counts.append(table["payments"].to_pylist())
    assert counts == [[3, 1], [2, 1]]


def test_the_graph_never_sees_labels_or_sets():
    source = inspect.getsource(graph_data)
    for name in ("load_labelled", "train_labels", "is_mule", "mule_flag_date", "load_split"):
        assert name not in source
    assert set(READ) == {
        "account_id",
        "transaction_timestamp",
        "mcc_code",
        "channel",
        "amount",
        "txn_type",
        "counterparty_id",
    }


def test_inputs_match_their_defaults():
    table = moves(crowd())
    found = neighbour_features(day_links(table, DAY), features(table, DAY), random.Random(1))
    assert found.column_names == ["account_id", "group", *NEIGHBOUR_INPUTS]
    assert len(NEIGHBOUR_INPUTS) == 3 + 2 * len(AVERAGED)


def test_a_group_is_never_split_over_folds():
    first = {"a": "a", "b": "a", "c": "c", "d": "d"}
    second = {"a": "a", "b": "b", "c": "b", "d": "d"}  # b joins c at a later date
    groups = crossval.together([first, second])
    assert groups["a"] == groups["b"] == groups["c"] != groups["d"]
    many = np.array([f"m{n}" for n in range(200)])
    assert len(set(crossval.fold(many, dict.fromkeys(many.tolist(), "one")))) == 1
    assert len(set(crossval.fold(many))) == crossval.FOLDS

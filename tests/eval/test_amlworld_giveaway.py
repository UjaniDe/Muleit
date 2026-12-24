from datetime import datetime

import numpy as np
import pyarrow as pa
import pytest

from muleit.eval import amlworld_giveaway as give


def fake(size: int = 24_000, seed: int = 1) -> tuple[pa.Table, np.ndarray]:
    """Six ordinary days in which nothing predicts the label."""
    rng = np.random.default_rng(seed)
    day = np.sort(rng.integers(1, 7, size))
    hour = rng.integers(0, 24, size)

    def pick(options: list[str]) -> pa.Array:
        return pa.array(rng.choice(options, size)).dictionary_encode()

    table = pa.table(
        {
            "time": pa.array([datetime(2022, 9, d, h) for d, h in zip(day, hour, strict=True)]),
            "from_bank": pick(["1", "2", "3"]),
            "from_account": pick(["8000A", "8000B", "8000C"]),
            "to_bank": pick(["1", "2", "3"]),
            "to_account": pick(["8000A", "8000B", "8000C"]),
            "amount_received": pa.array([f"{v:.2f}" for v in rng.lognormal(5, 1, size)]),
            "currency_received": pick(["Euro", "Rupee", "Yen"]),
            "amount_paid": pa.array([f"{v:.2f}" for v in rng.lognormal(5, 1, size)]),
            "currency_paid": pick(["Euro", "Rupee", "Yen"]),
            "payment_type": pick(["ACH", "Cash", "Wire"]),
            "row": pa.array(rng.permutation(size)),
            "day": pa.array(day),
        }
    ).sort_by([("time", "ascending"), ("row", "ascending")])
    return table, (rng.random(size) < 0.05).astype(int)


def test_inputs_never_include_ids_dates_or_row_numbers() -> None:
    assert list(give.inputs(fake()[0])) == [
        "amount_received",
        "amount_paid",
        "currency_received",
        "currency_paid",
        "payment_type",
        "hour",
        "same_bank",
    ]


def test_nothing_is_flagged_when_nothing_predicts_the_label() -> None:
    result = give.check(*fake())
    assert result["flagged"]["days"] == []
    assert result["flagged"]["values"] == []
    assert result["flagged"]["shortcut"] is False


def test_a_column_that_gives_the_answer_away_is_flagged() -> None:
    table, labels = fake()
    ach = np.array(table["payment_type"].to_pylist()) == "ACH"
    result = give.check(table, (labels & ach) | (ach & (table["row"].to_numpy() % 5 == 0)))
    assert "payment_type" in result["flagged"]["columns"]
    assert "payment_type: ACH" in result["flagged"]["values"]
    assert "payment_type: Cash" in result["flagged"]["values"]  # 1,000+ payments, no laundering


def test_row_order_that_gives_the_answer_away_is_flagged() -> None:
    table, _ = fake()
    result = give.check(table, (table["row"].to_numpy() < 1200).astype(int))
    assert result["flagged"]["shortcut"] is True


@pytest.mark.parametrize("day", [1, 6])
def test_a_day_with_an_unusual_rate_is_flagged(day: int) -> None:
    table, labels = fake()
    labels = labels.copy()
    labels[table["day"].to_numpy() == day] = 0
    assert give.check(table, labels)["flagged"]["days"] == [day]


def test_a_day_from_another_set_is_refused() -> None:
    table, labels = fake()
    table = table.set_column(table.column_names.index("day"), "day", pa.array([7] * len(table)))
    with pytest.raises(ValueError, match="training days"):
        give.check(table, labels)


def test_place_in_the_minute_restarts_each_minute() -> None:
    minutes = np.array([5, 5, 5, 8, 9, 9])
    assert give.place_in_minute(minutes).tolist() == [0, 1, 2, 0, 0, 1]

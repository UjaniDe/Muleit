"""Do any days or columns give AMLworld's answers away? Uses training days only.

    uv run python -m muleit.eval.amlworld_giveaway --derived ~/muleit-data/derived/amlworld

Models learn from 1-4 September and are scored on 5-6 September. The limits come from
docs/amlworld-plan.md. A flag means "stop and ask", not "remove".
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import xgboost as xgb
from sklearn.metrics import average_precision_score

from muleit.eval import amlworld_split as split
from muleit.eval.runs import save_run, start_run

LAST_FIT_DAY = 4
DAY_FACTOR = 3  # a day's laundering rate this many times above or below the average
COLUMN_SHARE = 0.5  # one column reaching this share of what all columns reach together
SHORTCUT_FACTOR = 5  # times better than random
MANY_PAYMENTS = 1_000
MOST_LAUNDERING = 0.5
START_UP_TYPE = "Reinvestment"  # seen only on 1 September
# One small fixed model for every question. It uses no random choices.
SETTINGS = {
    "objective": "binary:logistic",
    "tree_method": "hist",
    "max_depth": 4,
    "learning_rate": 0.1,
    "seed": 0,
}
ROUNDS = 100
Columns = dict[str, np.ndarray]


def codes(column: pa.ChunkedArray) -> np.ndarray:
    """Whole numbers in alphabetical order, so the numbering says nothing about the label."""
    _, numbers = np.unique(column.cast(pa.string()).to_numpy().astype(str), return_inverse=True)
    return numbers


def inputs(table: pa.Table) -> Columns:
    """What the plan lets every model see about the payment itself."""
    number = pa.float64()
    same = pc.equal(table["from_bank"].cast(pa.string()), table["to_bank"].cast(pa.string()))
    return {
        "amount_received": table["amount_received"].cast(number).to_numpy(),
        "amount_paid": table["amount_paid"].cast(number).to_numpy(),
        "currency_received": codes(table["currency_received"]),
        "currency_paid": codes(table["currency_paid"]),
        "payment_type": codes(table["payment_type"]),
        "hour": pc.hour(table["time"]).to_numpy(),
        "same_bank": same.to_numpy().astype(int),
    }


def place_in_minute(minutes: np.ndarray) -> np.ndarray:
    """0, 1, 2... within each minute, in the file's own order."""
    return np.arange(len(minutes)) - np.searchsorted(minutes, minutes, side="left")


def shortcuts(table: pa.Table) -> Columns:
    """Things that should say nothing about laundering."""

    def as_number(name: str, base: int) -> np.ndarray:
        values = table[name].combine_chunks()
        lookup = np.array([int(v, base) for v in values.dictionary.to_pylist()], dtype=float)
        return lookup[values.indices.to_numpy()]

    minutes = table["time"].cast(pa.timestamp("s")).cast(pa.int64()).to_numpy() // 60
    return {
        "from_account": as_number("from_account", 16),
        "to_account": as_number("to_account", 16),
        "from_bank": as_number("from_bank", 10),
        "to_bank": as_number("to_bank", 10),
        "row": table["row"].to_numpy(),
        "place_in_minute": place_in_minute(minutes),
        "day": table["day"].to_numpy(),
        "minute_of_day": minutes % 1440,
    }


def score(columns: Columns, labels: np.ndarray, fit: np.ndarray, held: np.ndarray) -> float:
    """PR-AUC on the held days of a small model that learned from the others."""
    values = np.column_stack(list(columns.values())).astype(np.float32)
    model = xgb.train(SETTINGS, xgb.DMatrix(values[fit], labels[fit]), ROUNDS)
    return float(average_precision_score(labels[held], model.predict(xgb.DMatrix(values[held]))))


def rates(values: np.ndarray, labels: np.ndarray) -> dict[str, dict]:
    result = {}
    for value in np.unique(values):
        chosen = labels[values == value]
        result[str(value)] = {
            "payments": len(chosen),
            "laundering": int(chosen.sum()),
            "percent_laundering": round(100 * float(chosen.mean()), 4),
            "percent_of_all_laundering": round(100 * float(chosen.sum() / labels.sum()), 2),
        }
    return result


def suspicious(found: dict) -> bool:
    never = found["payments"] >= MANY_PAYMENTS and found["laundering"] == 0
    return never or found["percent_of_all_laundering"] > 100 * MOST_LAUNDERING


def check(table: pa.Table, labels: np.ndarray) -> dict:
    days = table["day"].to_numpy()
    if not set(days) <= set(split.DAYS["train"]):
        raise ValueError("Only training days may be used here")
    fit, held = days <= LAST_FIT_DAY, days > LAST_FIT_DAY
    columns, hidden = inputs(table), shortcuts(table)
    types = table["payment_type"].cast(pa.string()).to_numpy().astype(str)
    named = {
        "payment_type": types,
        "currency_received": table["currency_received"].cast(pa.string()).to_numpy().astype(str),
        "currency_paid": table["currency_paid"].cast(pa.string()).to_numpy().astype(str),
    }

    average = float(labels.mean())
    by_day = rates(days, labels)
    by_value = {name: rates(values, labels) for name, values in named.items()}
    chance = float(labels[held].mean())
    together = score(columns, labels, fit, held)
    alone = {name: score({name: c}, labels, fit, held) for name, c in columns.items()}
    shortcut = score(hidden, labels, fit, held)

    def without(name: str) -> Columns:
        return {other: c for other, c in columns.items() if other != name}

    return {
        "payments": len(table),
        "laundering": int(labels.sum()),
        "percent_laundering": round(100 * average, 4),
        "scored_on": {"payments": int(held.sum()), "laundering": int(labels[held].sum())},
        "by_day": by_day,
        "by_hour": rates(columns["hour"], labels),
        "by_value": by_value,
        "pr_auc": {
            "chance": chance,
            "all_columns": together,
            "one_column_alone": alone,
            "shortcut": shortcut,
            "one_shortcut_alone": {n: score({n: c}, labels, fit, held) for n, c in hidden.items()},
        },
        # These help the decision. They flag nothing.
        "extra_pr_auc": {
            "all_columns_except": {n: score(without(n), labels, fit, held) for n in columns},
            f"trained_without_{START_UP_TYPE}": score(
                columns, labels, fit & (types != START_UP_TYPE), held
            ),
        },
        "flagged": {
            "days": [
                int(day)
                for day, found in by_day.items()
                if not 1 / DAY_FACTOR <= found["percent_laundering"] / (100 * average) <= DAY_FACTOR
            ],
            "columns": [n for n, found in alone.items() if found >= COLUMN_SHARE * together],
            "shortcut": shortcut > SHORTCUT_FACTOR * chance,
            "values": [
                f"{name}: {value}"
                for name, values in by_value.items()
                for value, found in values.items()
                if suspicious(found)
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("amlworld-giveaway")
    folder = args.derived.expanduser()
    record = {
        "data_source": "IBM AMLworld HI-Small (synthetic), 1-6 September only",
        "model": SETTINGS | {"rounds": ROUNDS},
        "result": check(split.payments(folder, "train"), split.labels(folder, "train")),
    }
    print(save_run(args.runs, run | record))
    return 0


if __name__ == "__main__":
    sys.exit(main())

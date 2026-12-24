"""Why does file order give AMLworld's answers away, and does shuffling fix it? Training days only.

    uv run python -m muleit.eval.amlworld_row_order --derived ~/muleit-data/derived/amlworld

Written after `amlworld_giveaway` flagged the shortcut model, to explain that flag.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from muleit.eval import amlworld_split as split
from muleit.eval.amlworld_giveaway import (
    LAST_FIT_DAY,
    SHORTCUT_FACTOR,
    Columns,
    score,
    shortcuts,
)
from muleit.eval.runs import save_run, start_run

ORDER = ("row", "place_in_minute")
IDS = ("from_account", "to_account", "from_bank", "to_bank")


def neighbours(rows: np.ndarray, labels: np.ndarray) -> dict:
    """How often the next line of the raw file is laundering, after laundering and otherwise."""
    order = np.argsort(rows)
    rows, labels = rows[order], labels[order]
    touching = np.diff(rows) == 1  # skips lines that belong to other days
    this, following = labels[:-1][touching], labels[1:][touching]
    return {
        "after_laundering_percent": round(100 * float(following[this == 1].mean()), 3),
        "after_normal_percent": round(100 * float(following[this == 0].mean()), 3),
    }


def shuffle_minutes(minutes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """An order that keeps minutes in sequence but mixes the payments inside each one."""
    return np.lexsort((rng.random(len(minutes)), minutes))


def renumbered(ids: Columns, rng: np.random.Generator) -> Columns:
    """Swap every ID for a random number, the same one each time it appears.

    A model can still remember an account, but any pattern in how IDs were handed out is gone.
    """
    result = {}
    for kind in ("account", "bank"):
        ends = [ids[f"from_{kind}"], ids[f"to_{kind}"]]
        known, places = np.unique(np.concatenate(ends), return_inverse=True)
        numbers = rng.permutation(len(known))[places]
        result[f"from_{kind}"], result[f"to_{kind}"] = np.split(numbers, 2)
    return result


def laundered_before(ids: Columns, labels: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """Payments where either account was in a laundering payment on the days learned from."""
    whole = {name: column.astype(np.int64) for name, column in ids.items()}  # floats would round
    ends = [(whole[f"{end}_bank"] << 40) + whole[f"{end}_account"] for end in ("from", "to")]
    seen = np.concatenate([end[fit & (labels == 1)] for end in ends])
    return np.isin(ends[0], seen) | np.isin(ends[1], seen)


def explain(table, labels: np.ndarray, rng: np.random.Generator) -> dict:
    days = table["day"].to_numpy()
    fit, held = days <= LAST_FIT_DAY, days > LAST_FIT_DAY
    hidden = shortcuts(table)
    rest = {name: column for name, column in hidden.items() if name not in ORDER}
    order = shuffle_minutes(days * 1440 + hidden["minute_of_day"], rng)
    mixed = rest | {"place": np.argsort(order)}
    ids = {name: hidden[name] for name in IDS}
    time = {name: hidden[name] for name in ("day", "minute_of_day")}
    before = laundered_before(ids, labels, fit)
    new = held & ~before
    found = {
        "all_shortcuts": score(hidden, labels, fit, held),
        "file_order_only": score({name: hidden[name] for name in ORDER}, labels, fit, held),
        "ids_and_time_only": score(rest, labels, fit, held),
        "ids_time_and_shuffled_order": score(mixed, labels, fit, held),
        "ids_only": score(ids, labels, fit, held),
        "time_only": score(time, labels, fit, held),
        "random_ids_and_time": score(renumbered(ids, rng) | time, labels, fit, held),
    }
    chance = float(labels[held].mean())
    return {
        "chance": chance,
        "pr_auc": found,
        "times_better_than_chance": {n: round(v / chance, 1) for n, v in found.items()},
        "limit": SHORTCUT_FACTOR,
        "accounts_seen_laundering_on_days_1_to_4": {
            "percent_of_laundering_on_days_5_and_6": round(
                100 * float(before[held & (labels == 1)].mean()), 1
            ),
            "ids_and_time_on_other_payments": {
                "chance": float(labels[new].mean()),
                "pr_auc": score(rest, labels, fit, new),
            },
        },
        "next_line_is_laundering": neighbours(hidden["row"], labels),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("amlworld-row-order")
    folder = args.derived.expanduser()
    table, labels = split.payments(folder, "train"), split.labels(folder, "train")
    record = {
        "data_source": "IBM AMLworld HI-Small (synthetic), 1-6 September only",
        "seed": args.seed,
        "result": explain(table, labels, np.random.default_rng(args.seed)),
    }
    print(save_run(args.runs, run | record).read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())

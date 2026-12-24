"""Why does file order give AMLworld's answers away, and does shuffling fix it? Training days only.

    uv run python -m muleit.eval.amlworld_row_order --derived ~/muleit-data/derived/amlworld

Written after `amlworld_giveaway` flagged the shortcut model, to explain that flag.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from muleit.eval import amlworld_split as split
from muleit.eval.amlworld_giveaway import LAST_FIT_DAY, SHORTCUT_FACTOR, score, shortcuts
from muleit.eval.runs import save_run, start_run

ORDER = ("row", "place_in_minute")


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


def explain(table, labels: np.ndarray, rng: np.random.Generator) -> dict:
    days = table["day"].to_numpy()
    fit, held = days <= LAST_FIT_DAY, days > LAST_FIT_DAY
    hidden = shortcuts(table)
    rest = {name: column for name, column in hidden.items() if name not in ORDER}
    order = shuffle_minutes(days * 1440 + hidden["minute_of_day"], rng)
    mixed = rest | {"place": np.argsort(order)}
    found = {
        "all_shortcuts": score(hidden, labels, fit, held),
        "file_order_only": score({name: hidden[name] for name in ORDER}, labels, fit, held),
        "ids_and_time_only": score(rest, labels, fit, held),
        "ids_time_and_shuffled_order": score(mixed, labels, fit, held),
    }
    chance = float(labels[held].mean())
    return {
        "chance": chance,
        "pr_auc": found,
        "times_better_than_chance": {n: round(v / chance, 1) for n, v in found.items()},
        "limit": SHORTCUT_FACTOR,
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

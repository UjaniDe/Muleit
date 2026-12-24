"""Tries to find mules from things that should say nothing about them. It should fail.

    uv run python -m muleit.models.shortcut --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived

If account numbers or file order predict mules, the dataset leaks the answer and every later result
is suspect. Account age and recent activity are measured too, but may be genuine signals.
"""

import argparse
import math
import sys
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq

from muleit.data import rbih
from muleit.eval.runs import save_run, start_run
from muleit.eval.snapshots import TRAIN, VALIDATION
from muleit.eval.splits import development_examples
from muleit.models.features import WINDOWS

BINS = 20


def auc(mules: Sequence[float], others: Sequence[float]) -> tuple[float, float, float]:
    """Chance that a random mule scores above a random other account, with a 95% interval.

    0.5 is guessing. The interval is DeLong's, which allows for how few mules there are.
    """
    m, n = len(mules), len(others)
    sorted_mules, sorted_others = sorted(mules), sorted(others)

    def below(value: float, ranked: list[float]) -> float:
        return (bisect_left(ranked, value) + bisect_right(ranked, value)) / 2 / len(ranked)

    wins = [below(value, sorted_others) for value in mules]
    losses = [1 - below(value, sorted_mules) for value in others]
    middle = sum(wins) / m
    spread = sum((x - middle) ** 2 for x in wins) / (m - 1) / m
    spread += sum((x - middle) ** 2 for x in losses) / (n - 1) / n
    margin = 1.96 * math.sqrt(spread)
    return middle, middle - margin, middle + margin


class BinnedModel:
    """Learns how common mules are in each twentieth of each input, then adds up the evidence.

    Unlike a straight line, this can find patterns such as "mules sit in the middle of the file".
    """

    def fit(self, rows: list[Sequence[float]], labels: list[int]) -> "BinnedModel":
        base = sum(labels) / len(labels)
        self.edges, self.weights = [], []
        for column in zip(*rows, strict=True):
            ranked = sorted(column)
            edges = sorted({ranked[len(ranked) * i // BINS] for i in range(1, BINS)})
            mules, total = [0] * (len(edges) + 1), [0] * (len(edges) + 1)
            for value, label in zip(column, labels, strict=True):
                mules[bisect_right(edges, value)] += label
                total[bisect_right(edges, value)] += 1
            # Pulled towards the average, so a nearly empty bin can't look certain.
            rates = [(k + 20 * base) / (n + 20) for k, n in zip(mules, total, strict=True)]
            self.edges.append(edges)
            average = math.log(base / (1 - base))
            self.weights.append([math.log(r / (1 - r)) - average for r in rates])
        return self

    def score(self, row: Sequence[float]) -> float:
        return sum(
            weights[bisect_right(edges, value)]
            for value, edges, weights in zip(row, self.edges, self.weights, strict=True)
        )


def file_positions(data_dir: Path) -> dict[str, tuple[int, int, int, int]]:
    """Each account's first file, its place there, how many files it is in, and its last file.

    The last file of the dataset was added separately, so being in it could give a mule away.
    """
    positions: dict[str, tuple[int, int, int, int]] = {}
    for number, path in enumerate(rbih.files(data_dir, "transactions")):
        order = []
        for batch in rbih.batches(path, "transactions", ["account_id"]):
            order += pc.unique(batch["account_id"]).to_pylist()
        for place, account in enumerate(dict.fromkeys(order)):
            first, start, count, _ = positions.get(account, (number, place, 0, number))
            positions[account] = (first, start, count + 1, number)
    return positions


def build_inputs(data_dir: Path, derived: Path) -> dict[str, dict]:
    """For each kind of input, a function from (account, snapshot day) to a row of numbers."""
    positions = file_positions(data_dir)
    accounts = rbih.read(data_dir, "accounts", ["account_id", "account_opening_date"]).to_pylist()
    row_order = {row["account_id"]: n for n, row in enumerate(accounts)}
    opened = {
        row["account_id"]: date.fromisoformat(row["account_opening_date"]) for row in accounts
    }
    quiet = {}
    for snapshot in TRAIN:
        table = pq.read_table(
            derived / f"features-{snapshot.day}.parquet",
            columns=["account_id", "days_since_last"],
        )
        quiet[snapshot.day] = dict(zip(*(c.to_pylist() for c in table.columns), strict=True))

    def order(account: str, day: date) -> tuple:
        number = int(account.rsplit("_", 1)[1])
        return number, row_order[account], *positions.get(account, (-1, -1, 0, -1))

    return {
        "order": order,
        "account_age": lambda account, day: ((day - opened[account]).days,),
        # 180 stands for "nothing in the last 180 days", the most a feature can see.
        "days_since_last": lambda account, day: (quiet[day].get(account, max(WINDOWS)),),
    }


def measure(inputs: Callable, train: list[dict[str, int]], validation: dict[str, int]) -> dict:
    """Fit on the training accounts, then score the validation accounts."""
    rows, labels = [], []
    for snapshot, chosen in zip(TRAIN, train, strict=True):
        rows += [inputs(account, snapshot.day) for account in chosen]
        labels += chosen.values()
    model = BinnedModel().fit(rows, labels)
    scores: dict[int, list[float]] = {0: [], 1: []}
    for account, label in validation.items():
        scores[label].append(model.score(inputs(account, VALIDATION.day)))
    middle, low, high = auc(scores[1], scores[0])
    return {"auc": round(middle, 3), "low": round(low, 3), "high": round(high, 3)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    data, derived = args.data.expanduser(), args.derived.expanduser()
    run = start_run("shortcut-test")
    train = [found.labels for found in development_examples(data, derived, "train")]
    validation = development_examples(data, derived, "validation")[0].labels
    results = {
        name: measure(inputs, train, validation)
        for name, inputs in build_inputs(data, derived).items()
    }
    result = {
        "validation_accounts": len(validation),
        "validation_mules": sum(validation.values()),
        "results": results,
        # Account age and quiet days can be genuine signals, so they don't decide this.
        "clean": results["order"]["low"] <= 0.5,
    }
    path = save_run(args.runs, run | {"data_source": "RBIH-NFPC-Phase-2", "result": result})
    print(path.read_text())
    return 0 if result["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())

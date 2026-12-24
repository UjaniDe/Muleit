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
from muleit.data.inspect_rbih import shown
from muleit.eval.detection import share_interval, top_alerts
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


def build_inputs(data_dir: Path, derived: Path) -> dict[str, tuple[Callable, Callable]]:
    """For each kind of input: which accounts to use, and their numbers at a snapshot."""
    positions = file_positions(data_dir)
    last_file = len(rbih.files(data_dir, "transactions")) - 1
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

    def in_last_file(account: str) -> bool:
        return positions[account][3] == last_file

    def order(account: str, day: date) -> tuple:
        number = int(account.rsplit("_", 1)[1])
        return number, row_order[account], *positions[account][:3]

    def everyone(account: str) -> bool:
        return True

    return {
        # Accounts in the last file are left out here, so that file can't hide inside this result.
        "order": (lambda account: not in_last_file(account), order),
        "last_file": (everyone, lambda account, day: (int(in_last_file(account)),)),
        "account_age": (everyone, lambda account, day: ((day - opened[account]).days,)),
        # 180 stands for "nothing in the last 180 days", the most a feature can see.
        "days_since_last": (
            everyone,
            lambda account, day: (quiet[day].get(account, max(WINDOWS)),),
        ),
    }


def measure(
    uses: Callable, inputs: Callable, train: list[dict[str, int]], validation: dict[str, int]
) -> dict:
    """Fit on the training accounts, then score the validation accounts."""
    rows, labels = [], []
    for snapshot, chosen in zip(TRAIN, train, strict=True):
        for account, label in chosen.items():
            if uses(account):
                rows.append(inputs(account, snapshot.day))
                labels.append(label)
    model = BinnedModel().fit(rows, labels)
    chosen = {account: label for account, label in validation.items() if uses(account)}
    scores = {account: model.score(inputs(account, VALIDATION.day)) for account in chosen}
    middle, low, high = auc(
        [scores[a] for a, label in chosen.items() if label],
        [scores[a] for a, label in chosen.items() if not label],
    )
    return {
        "auc": round(middle, 3),
        "low": round(low, 3),
        "high": round(high, 3),
        "top_100": top_alerts(scores, chosen),
    }


def rates(uses: Callable, labels: dict[str, int]) -> dict:
    """The mule rate among accounts that pass `uses`, and among those that don't."""
    result = {}
    for name, wanted in [("in", True), ("not in", False)]:
        chosen = [label for account, label in labels.items() if uses(account) == wanted]
        low, high = share_interval(sum(chosen), len(chosen))
        result[name] = {
            "scored": len(chosen),
            "mules": shown(sum(chosen)),
            "rate_percent": round(100 * sum(chosen) / len(chosen), 2),
            "low": round(100 * low, 2),
            "high": round(100 * high, 2),
        }
    return result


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
    inputs = build_inputs(data, derived)
    results = {name: measure(*parts, train, validation) for name, parts in inputs.items()}
    last_file = inputs["last_file"][1]

    def in_last_file(account: str) -> bool:
        return bool(last_file(account, VALIDATION.day)[0])

    result = {
        "validation_accounts": len(validation),
        "validation_mules": sum(validation.values()),
        "results": results,
        "last_file_mule_rates": {
            "train": rates(in_last_file, train[-1]),
            "validation": rates(in_last_file, validation),
        },
        # Account age and quiet days can be genuine signals, so they don't decide this.
        "order_clean": results["order"]["low"] <= 0.5,
        "last_file_clean": results["last_file"]["low"] <= 0.5,
    }
    path = save_run(args.runs, run | {"data_source": "RBIH-NFPC-Phase-2", "result": result})
    print(path.read_text())
    return 0 if result["order_clean"] and result["last_file_clean"] else 1


if __name__ == "__main__":
    sys.exit(main())

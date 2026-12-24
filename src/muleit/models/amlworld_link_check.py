"""Is the strong score of the link inputs a leak? Training days only.

    uv run python -m muleit.models.amlworld_link_check --derived ~/muleit-data/derived/amlworld

1. Works out the link inputs again for a few hundred real payments, one at a time, straight from the
   split's payments and without the fast code. Any use of the same minute or later would differ.
2. Shows which link inputs matter, by leaving groups out. Learns from 1-4 September, scores 5-6.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import xgboost as xgb

from muleit.eval import amlworld_split as split
from muleit.eval.runs import save_run, start_run
from muleit.models import amlworld_inputs as inputs
from muleit.models.amlworld_simple import DiskGuard, pr_auc, weights

SETTING = {
    "objective": "binary:logistic",
    "max_depth": 6,
    "eta": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": 1,
}
ROUNDS = 200
LONGEST = 400  # skip accounts with more history than this, which are slow to do by hand
GROUPS = {
    "ACH counts": ("ach_",),
    "time since last payment": ("since_",),
    "two steps away": ("payers_", "payees_"),
    "amounts": ("mean_", "money_in"),
    "counts and partners": ("_sent", "_received", "partners_"),
    "the pair": ("pair_",),
}


class ByHand:
    """The same inputs, one payment at a time, with plain loops and no shared code."""

    def __init__(self, table: pa.Table):
        text = {n: table[n].cast(pa.string()).to_pylist() for n in ("payment_type",)}
        ends = {
            end: list(
                zip(
                    table[f"{end}_bank"].cast(pa.string()).to_pylist(),
                    table[f"{end}_account"].cast(pa.string()).to_pylist(),
                    strict=True,
                )
            )
            for end in ("from", "to")
        }
        self.sender, self.receiver = ends["from"], ends["to"]
        self.type = text["payment_type"]
        self.minute = (
            table["time"].cast(pa.timestamp("s")).cast(pa.int64()).to_numpy() // 60
        ).tolist()
        self.paid = [float(v) for v in table["amount_paid"].to_pylist()]
        self.got = [float(v) for v in table["amount_received"].to_pylist()]
        self.out, self.into = defaultdict(list), defaultdict(list)
        for i, kind in enumerate(self.type):
            if kind != inputs.START_UP_TYPE:
                self.out[self.sender[i]].append(i)
                self.into[self.receiver[i]].append(i)

    def past(self, rows: list[int], minute: int) -> list[int]:
        return [i for i in rows if self.minute[i] < minute]

    def links(self, i: int) -> dict[str, float] | None:
        now, found = self.minute[i], {}

        def mean(values: list[float]) -> float:
            return sum(values) / max(len(values), 1)

        def since(rows: list[int]) -> float:
            return now - max(self.minute[j] for j in rows) if rows else float("nan")

        for end, account in (("sender", self.sender[i]), ("receiver", self.receiver[i])):
            sent, got = self.past(self.out[account], now), self.past(self.into[account], now)
            if len(sent) + len(got) > LONGEST:
                return None
            payers = [(self.sender[j], self.minute[j]) for j in got]
            found |= {
                f"{end}_sent": len(sent),
                f"{end}_received": len(got),
                f"{end}_sent_24h": sum(self.minute[j] >= now - 1440 for j in sent),
                f"{end}_received_24h": sum(self.minute[j] >= now - 1440 for j in got),
                f"{end}_partners_paid": len({self.receiver[j] for j in sent}),
                f"{end}_partners_paying": len({self.sender[j] for j in got}),
                f"{end}_mean_sent": mean([self.paid[j] for j in sent]),
                f"{end}_mean_received": mean([self.got[j] for j in got]),
                f"{end}_since_sent": since(sent),
                f"{end}_since_received": since(got),
                f"{end}_ach_sent": sum(self.type[j] == "ACH" for j in sent),
                f"{end}_ach_received": sum(self.type[j] == "ACH" for j in got),
                f"{end}_payers_sent": mean([len(self.past(self.out[a], m)) for a, m in payers]),
                f"{end}_payers_received": mean(
                    [len(self.past(self.into[a], m)) for a, m in payers]
                ),
                f"{end}_payees_received": mean(
                    [len(self.past(self.into[self.receiver[j]], self.minute[j])) for j in sent]
                ),
            }
        mine, theirs = self.sender[i], self.receiver[i]
        same = [j for j in self.past(self.out[mine], now) if self.receiver[j] == theirs]
        back = [j for j in self.past(self.out[theirs], now) if self.receiver[j] == mine]
        arrived = [j for j in self.past(self.into[mine], now) if self.minute[j] >= now - 1440]
        return found | {
            "pair_before": len(same),
            "pair_returned": len(back),
            "since_pair": since(same),
            "money_in_24h_over_amount": sum(self.got[j] for j in arrived) / self.paid[i],
        }


def compare(table: pa.Table, payments: inputs.Payments, places: np.ndarray) -> dict:
    """Checks the fast inputs against the slow ones. Raises if any differ."""
    fast, slow = inputs.links(payments), ByHand(table)
    checked = with_past = 0
    for place in places:
        found = slow.links(int(payments.kept[place]))
        if found is None:
            continue
        for name in inputs.LINKS:
            np.testing.assert_allclose(
                fast[name][place], found[name], rtol=1e-4, atol=1e-6, err_msg=name
            )
        checked += 1
        with_past += found["sender_received"] > 0 or found["receiver_sent"] > 0
    return {"payments_checked": checked, "with_earlier_links": with_past, "differences": 0}


def fits_in(payments: inputs.Payments, size: int = 15) -> dict[str, float]:
    """How often the network's first step would see an account's whole past. Uses no labels."""
    links = inputs.links(payments)
    names = [f"{end}_{way}" for end in ("sender", "receiver") for way in ("sent", "received")]
    whole = {name: links[name] <= size for name in names}
    whole["all four"] = np.logical_and.reduce(list(whole.values()))
    return {name: round(100 * float(found.mean()), 1) for name, found in whole.items()}


def group_of(name: str) -> str:
    return next(group for group, marks in GROUPS.items() if any(m in name for m in marks))


def matter(payments: inputs.Payments, labels: np.ndarray) -> dict:
    columns = payments.own | inputs.links(payments)
    stop = int(np.searchsorted(payments.day, 4, side="right"))

    def score(names: list[str]) -> tuple[float, dict]:
        values = np.column_stack([columns[n].astype(np.float32) for n in names])
        learn = xgb.QuantileDMatrix(
            values[:stop], labels[:stop], weight=weights(labels[:stop]), feature_names=names
        )
        model = xgb.train(SETTING, learn, ROUNDS, callbacks=[DiskGuard()])
        held = model.inplace_predict(values[stop:], validate_features=False)
        return pr_auc(held, labels[stop:]), model.get_score(importance_type="total_gain")

    everything, gain = score(list(columns))
    total = sum(gain.values())
    groups = {g: [n for n in inputs.LINKS if group_of(n) == g] for g in GROUPS}
    return {
        "chance": float(labels[stop:].mean()),
        "all_inputs": everything,
        "payment_only": score(inputs.OWN)[0],
        "without": {g: score([n for n in columns if n not in m])[0] for g, m in groups.items()},
        "payment_and_only": {g: score(inputs.OWN + m)[0] for g, m in groups.items()},
        "percent_of_gain": {
            name: round(100 * value / total, 1)
            for name, value in sorted(gain.items(), key=lambda pair: -pair[1])[:12]
        },
        "groups": groups,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("amlworld-link-check")
    folder = args.derived.expanduser()
    payments = inputs.load(folder, ["train"], args.seed)
    labels = split.labels(folder, "train")[payments.kept].astype(np.int64)
    rng = np.random.default_rng(args.seed)
    places = np.concatenate(
        [rng.choice(np.flatnonzero(labels == label), 300, replace=False) for label in (0, 1)]
    )
    record = {
        "data_source": "IBM AMLworld HI-Small (synthetic), 1-6 September only",
        "seed": args.seed,
        "by_hand": compare(split.payments(folder, "train"), payments, places),
        "percent_with_at_most_15_earlier_payments": fits_in(payments),
        "what_matters": matter(payments, labels),
    }
    print(save_run(args.runs, run | record).read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())

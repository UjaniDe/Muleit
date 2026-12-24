"""How part_0396, the file added to the dataset afterwards, could give mules away.

    uv run python -m muleit.models.last_file --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived

Uses training and validation labels only. Training may go ahead only if being in the file is worth
nothing once the training rows are reweighted.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from muleit.data import rbih
from muleit.data.inspect_rbih import shown
from muleit.eval.detection import auc, share_interval
from muleit.eval.runs import save_run, start_run
from muleit.models.dataset import VERSIONS, Rows, apply, balance, load
from muleit.models.features import accounts_in
from muleit.models.shortcut import BinnedModel

COMPARE_WITH = 200  # an ordinary file, to compare with the last one
FORMS = {
    "another account": "^ACCT_",
    "an employer": "^CP_EMPL_",
    "a foreign party": "^CP_FOREIGN_",
    "an ordinary counterparty": "^CP_[0-9]+$",
}


def rate(labels: np.ndarray) -> dict:
    """Mules in a group. Fewer than ten are hidden, and so is the rate they would reveal."""
    mules, total = int(labels.sum()), len(labels)
    low, high = share_interval(mules, total) if total else (0.0, 1.0)
    small = 0 < mules < 10
    return {
        "accounts": shown(total),
        "mules": shown(mules),
        "rate_percent": None if small or not total else round(100 * mules / total, 2),
        "at_most_percent": round(100 * high, 2),
    }


def interval(mules: np.ndarray, others: np.ndarray) -> dict:
    middle, low, high = auc(mules.tolist(), others.tolist())
    return {"auc": round(middle, 3), "low": round(low, 3), "high": round(high, 3)}


def added_rows(data_dir: Path, train: Rows) -> dict:
    """What is unusual about the rows, and which kinds of account they belong to."""
    paths = rbih.all_transactions(data_dir)
    names = ["account_id", "transaction_timestamp", "counterparty_id"]
    whole_minute = {}
    for name, path in [("ordinary file", paths[COMPARE_WITH]), ("part_0396", paths[-1])]:
        table = pa.Table.from_batches(rbih.batches(path, "transactions", names))
        ordinary = table.filter(pc.match_substring_regex(table["counterparty_id"], "^CP_[0-9]+$"))
        ends = pc.ends_with(ordinary["transaction_timestamp"], ":00")
        whole_minute[name] = round(100 * pc.mean(ends.cast(pa.float64())).as_py(), 1)
    kinds = {}
    for name, pattern in FORMS.items():
        rows = table.filter(pc.match_substring_regex(table["counterparty_id"], pattern))
        accounts = pc.unique(rows["account_id"]).to_pylist()
        kinds[name] = rate(train.labels[np.isin(train.accounts, accounts)])
    return {
        "percent_of_ordinary_payments_on_a_whole_minute": whole_minute,
        "training_mules_in_file": rate(train.labels[train.in_file]),
        "training_mules_not_in_file": rate(train.labels[~train.in_file]),
        "training_mules_by_who_the_added_payments_are_with": kinds,
    }


def history_left(data_dir: Path, rows: dict[str, Rows]) -> dict:
    """Accounts that lose their history when the file is ignored. They are still scored."""
    elsewhere: set[str] = set()
    for path in rbih.all_transactions(data_dir)[:-1]:
        elsewhere.update(accounts_in(path))
    full, cut = (rows[version] for version in VERSIONS)
    nothing = ~np.isin(full.accounts, sorted(elsewhere))
    quiet = {name: r.column("transactions_180d") == 0 for name, r in [("full", full), ("cut", cut)]}
    return {
        "accounts_scored": len(full.accounts),
        "no_transactions_in_any_other_file": rate(full.labels[nothing]),
        "nothing_in_180_days_with_all_rows": rate(full.labels[quiet["full"]]),
        "nothing_in_180_days_without_the_file": rate(full.labels[quiet["cut"]]),
    }


def quiet_days(train: list[Rows], validation: Rows) -> dict:
    """Whether days since the last transaction works inside and outside the file separately."""
    result = {}
    everyone = {"everyone": None, "in the file": True, "not in the file": False}
    for name, wanted in everyone.items():
        parts = [r if wanted is None else r.only(r.in_file == wanted) for r in [*train, validation]]
        days = [part.column("days_since_last").tolist() for part in parts]
        rows = [(value,) for part in days[:-1] for value in part]
        model = BinnedModel().fit(rows, np.concatenate([p.labels for p in parts[:-1]]).tolist())
        scores = np.array([model.score((value,)) for value in days[-1]])
        labels = parts[-1].labels
        result[name] = interval(scores[labels == 1], scores[labels == 0])
    return result


def reveals_file(train: Rows, validation: Rows) -> dict:
    """How well the allowed features predict being in the file, among accounts that aren't mules.

    Mules are left out, because features that find mules would also seem to find the file.
    """
    train, validation = (rows.only(rows.labels == 0) for rows in (train, validation))
    settings = {"max_depth": 5, "eta": 0.1, "objective": "binary:logistic", "seed": 1}
    data = xgb.DMatrix(train.values, train.in_file, feature_names=list(train.names))
    model = xgb.train(settings, data, 200)
    scores = model.predict(xgb.DMatrix(validation.values, feature_names=list(train.names)))
    gain = model.get_score(importance_type="total_gain")
    ranked = sorted(gain, key=gain.get, reverse=True)
    return {
        **interval(scores[validation.in_file], scores[~validation.in_file]),
        "features": {
            name: {
                "share_of_gain_percent": round(100 * gain[name] / sum(gain.values()), 1),
                "auc_alone": alone(validation, name),
            }
            for name in ranked[:15]
        },
    }


def alone(rows: Rows, name: str) -> float:
    # Missing averages go lowest, as "nothing there".
    column = np.nan_to_num(rows.column(name), nan=-1.0)
    return round(float(roc_auc_score(rows.in_file, column)), 3)


def file_alone(train: list[Rows], validation: Rows, seed: int = 1) -> dict:
    """What a model learns from file membership by itself, before and after reweighting."""
    in_file = np.concatenate([rows.in_file for rows in train])
    labels = np.concatenate([rows.labels for rows in train])
    weights = balance(in_file, labels)

    def learned(weight: np.ndarray) -> dict:
        data = xgb.DMatrix(in_file[:, None].astype(float), labels, weight=weight)
        rate = float(np.average(labels, weights=weight))
        settings = {"max_depth": 1, "objective": "binary:logistic", "base_score": rate}
        model = xgb.train(settings, data, 50)
        scores = model.predict(xgb.DMatrix(validation.in_file[:, None].astype(float)))
        scores = np.round(scores.astype(float), 6)  # ignore differences from rounding error
        return interval(scores[validation.labels == 1], scores[validation.labels == 0])

    # A stricter question: do weights worked out on training also balance the validation accounts?
    rng = np.random.default_rng(seed)
    mules, others = (np.flatnonzero(validation.labels == label) for label in (1, 0))
    share = {}
    for label, chosen in [(1, mules), (0, others)]:
        weight = apply(weights, validation.in_file[chosen], validation.labels[chosen])
        inside = validation.in_file[chosen]
        draws = rng.integers(0, len(chosen), (2_000, len(chosen))) if label else None
        if draws is None:  # thousands of accounts, so one estimate barely moves
            share[label] = np.full(2_001, np.average(inside, weights=weight))
        else:
            again = (inside * weight)[draws].sum(1) / weight[draws].sum(1)
            share[label] = np.concatenate([[np.average(inside, weights=weight)], again])
    balanced = 0.5 + (share[1] - share[0]) / 2
    low, high = np.quantile(balanced[1:], [0.025, 0.975])
    after = learned(apply(weights, in_file, labels))
    carried = {
        "auc": round(float(balanced[0]), 3),
        "low": round(float(low), 3),
        "high": round(float(high), 3),
    }
    return {
        "before_reweighting": learned(np.ones(len(labels))),
        "after_reweighting": after,
        "weights_carried_to_validation": carried,
        "weights": {
            f"{'in' if group else 'not in'} file, {'mule' if label else 'not a mule'}": round(w, 3)
            for (group, label), w in weights.items()
        },
        "no_better_than_guessing": after["low"] <= 0.5 and carried["low"] <= 0.5,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    data, derived = args.data.expanduser(), args.derived.expanduser()
    run = start_run("last-file-checks")
    train = {version: load(data, derived, "train", version) for version in VERSIONS}
    validation = {version: load(data, derived, "validation", version)[0] for version in VERSIONS}
    first = next(iter(VERSIONS))
    result = {
        "added_rows": added_rows(data, train[first][-1]),
        "history_left": {
            "last training snapshot": history_left(data, {v: train[v][-1] for v in VERSIONS}),
            "validation": history_left(data, validation),
        },
        "features_reveal_file": {
            v: reveals_file(train[v][-1], validation[v]) for v in VERSIONS
        },
        "days_since_last": {v: quiet_days(train[v], validation[v]) for v in VERSIONS},
        "file_alone": file_alone(train[first], validation[first]),
    }
    # The same features measured without the file's rows show where each clue comes from.
    for name, found in result["features_reveal_file"][first]["features"].items():
        found["auc_alone_without_the_rows"] = alone(
            validation["without part_0396"].only(validation[first].labels == 0), name
        )
    path = save_run(args.runs, run | {"data_source": "RBIH-NFPC-Phase-2", "result": result})
    print(path.read_text())
    return 0 if result["file_alone"]["no_better_than_guessing"] else 1


if __name__ == "__main__":
    sys.exit(main())

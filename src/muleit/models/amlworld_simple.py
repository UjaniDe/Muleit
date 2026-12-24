"""Trains AMLworld's three simpler models on 1-6 September and scores them on 7-8 September.

    uv run python -m muleit.models.amlworld_simple --derived ~/muleit-data/derived/amlworld \\
        --models ~/muleit-data/models/amlworld

Settings, seeds and inputs are fixed in docs/amlworld-plan.md. The test days are never loaded.
"""

import argparse
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from muleit.data import amlworld
from muleit.eval import amlworld_scores as scoring
from muleit.eval import amlworld_split as split
from muleit.eval.runs import save_run, start_run
from muleit.models import amlworld_inputs as inputs

LOGISTIC, TREES, LINKED = "logistic regression", "boosted trees", "boosted trees with links"
SEEDS = [1, 2, 3, 4, 5]
STRENGTHS = [{"C": c} for c in (0.001, 0.01, 0.1, 1, 10, 100)]
SHAPES = [{"max_depth": d, "eta": rate} for d in (4, 6, 8) for rate in (0.05, 0.1)]
ROUNDS, PATIENCE = 1_000, 50
LAUNDERING_WEIGHT = 7
NORMAL_SAMPLE = 100_000
EARLY_DAYS = 4  # for the label-delay check
LARGEST_GROUP = 0.20
SIZES = {"currency_received": 15, "currency_paid": 15, "payment_type": 6, "hour": 24}


@dataclass(frozen=True)
class Data:
    values: np.ndarray  # the payment's own inputs, then the link inputs
    labels: np.ndarray
    payments: inputs.Payments

    # Payments are in time order, so days are slices. A slice is a view and needs no second copy.
    def until(self, day: int) -> slice:
        return slice(0, int(np.searchsorted(self.payments.day, day, side="right")))

    @property
    def training(self) -> slice:
        return self.until(split.DAYS["train"][-1])

    @property
    def held(self) -> slice:
        return slice(self.training.stop, len(self.labels))


def load(folder: Path, seed: int) -> Data:
    names = ["train", "validation"]
    payments = inputs.load(folder, names, seed)
    labels = np.concatenate([split.labels(folder, name) for name in names])[payments.kept]
    columns = payments.own | inputs.links(payments)
    values = np.empty((len(labels), len(columns)), np.float32)
    for place, name in enumerate(list(columns)):
        values[:, place] = columns.pop(name)  # frees each column once it is copied
    return Data(values, labels.astype(np.int64), payments)


def weights(labels: np.ndarray) -> np.ndarray:
    return np.where(labels == 1, LAUNDERING_WEIGHT, 1.0)


def spread_out(own: np.ndarray, scale: tuple[np.ndarray, np.ndarray]) -> sparse.csr_array:
    """Logistic regression adds up weights, so each currency, type and hour gets its own."""
    amounts = (np.log1p(own[:, :2].astype(np.float64)) - scale[0]) / scale[1]
    parts = [sparse.csr_array(amounts), sparse.csr_array(own[:, 6:7].astype(np.float64))]
    rows = np.arange(len(own))
    for place, size in enumerate(SIZES.values(), start=2):
        codes = own[:, place].astype(int)
        parts.append(sparse.csr_array((np.ones(len(own)), (rows, codes)), (len(own), size)))
    return sparse.hstack(parts, format="csr")


class Logistic:
    def __init__(self, data: Data, fit: slice, setting: dict, seed: int):
        own = data.values[fit, : len(inputs.OWN)]
        logs = np.log1p(own[:, :2].astype(np.float64))
        self.scale = logs.mean(axis=0), logs.std(axis=0)
        # Laundering is so rare that a looser tolerance could stop far from finished.
        self.model = LogisticRegression(alpha=1 / setting["C"], max_iter=2_000, tol=1e-6)
        labels = data.labels[fit]
        self.model.fit(spread_out(own, self.scale), labels, sample_weight=weights(labels))
        self.steps = int(self.model.n_iter_[0])

    def score(self, values: np.ndarray) -> np.ndarray:
        return self.model.decision_function(spread_out(values[:, : len(inputs.OWN)], self.scale))


class DiskGuard(xgb.callback.TrainingCallback):
    """Stops training if the disk is nearly full. macOS writes to disk when memory runs out."""

    def after_iteration(self, model, epoch, evals_log) -> bool:
        amlworld.check_space(needed=0, free=shutil.disk_usage(Path.home()).free)
        return False


class Trees:
    width = len(inputs.OWN)

    def __init__(self, data: Data, fit: slice, setting: dict, seed: int):
        names = (inputs.OWN + inputs.LINKS)[: self.width]
        labels = data.labels[fit]
        learn = xgb.QuantileDMatrix(
            data.values[fit, : self.width], labels, weight=weights(labels), feature_names=names
        )
        sample, share = stopping_sample(data)
        stop = xgb.QuantileDMatrix(
            data.values[sample, : self.width],
            data.labels[sample],
            weight=share,
            feature_names=names,
            ref=learn,
        )
        options = {
            "objective": "binary:logistic",
            "eval_metric": "aucpr",
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "seed": seed,
            **setting,
        }
        self.model = xgb.train(
            options,
            learn,
            ROUNDS,
            evals=[(stop, "stop")],
            early_stopping_rounds=PATIENCE,
            verbose_eval=False,
            callbacks=[DiskGuard()],
        )
        self.steps = self.model.best_iteration + 1

    def score(self, values: np.ndarray) -> np.ndarray:
        return self.model.inplace_predict(
            values[:, : self.width],
            iteration_range=(0, self.steps),
            predict_type="margin",
            validate_features=False,
        )


class LinkedTrees(Trees):
    width = len(inputs.OWN) + len(inputs.LINKS)


MODELS = {
    LOGISTIC: (Logistic, STRENGTHS, SEEDS[:1]),
    TREES: (Trees, SHAPES, SEEDS),
    LINKED: (LinkedTrees, SHAPES, SEEDS),
}


def stopping_sample(data: Data) -> tuple[np.ndarray, np.ndarray]:
    """Every laundering payment in validation and some normal ones, weighted to their real share."""
    start = data.held.start
    dirty = start + np.flatnonzero(data.labels[data.held] == 1)
    normal = start + np.flatnonzero(data.labels[data.held] == 0)
    size = min(NORMAL_SAMPLE, len(normal))
    chosen = np.random.default_rng(0).choice(normal, size, replace=False)
    share = np.concatenate([np.ones(len(dirty)), np.full(size, len(normal) / size)])
    return np.concatenate([dirty, chosen]), share


def pr_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    each = np.arange(len(labels))
    return scoring.Ranked.of(scores, labels, each).area(np.ones(len(labels), np.int64))


def train(name: str, data: Data) -> tuple[list, list[np.ndarray], dict]:
    """Try each setting once, then repeat the best with every seed."""
    kind, settings, seeds = MODELS[name]
    held, tried, models = data.held, [], []
    for setting in settings:
        start = time.perf_counter()
        model = kind(data, data.training, setting, seeds[0])
        found = pr_auc(model.score(data.values[held]), data.labels[held])
        seconds = round(time.perf_counter() - start, 1)
        tried.append(setting | {"pr_auc": found, "steps": model.steps, "seconds": seconds})
        print(name, tried[-1], flush=True)
        models.append(model)
    best = int(np.argmax([t["pr_auc"] for t in tried]))
    start = time.perf_counter()
    chosen = [models[best]] + [
        kind(data, data.training, settings[best], seed) for seed in seeds[1:]
    ]
    scores = [model.score(data.values[held]) for model in chosen]
    record = {
        "tried": tried,
        "chosen": settings[best],
        "steps": [model.steps for model in chosen],
        "other_seeds_seconds": round(time.perf_counter() - start, 1),
    }
    return chosen, scores, record


def new_accounts(data: Data) -> np.ndarray:
    """Validation payments where neither account was in a laundering payment in training."""
    sender, receiver = data.payments.sender, data.payments.receiver
    dirty = np.flatnonzero(data.labels[data.training] == 1)
    seen = np.concatenate([sender[dirty], receiver[dirty]])
    return ~(np.isin(sender[data.held], seen) | np.isin(receiver[data.held], seen))


def describe(scores: list[np.ndarray], labels: np.ndarray, parts: dict[str, np.ndarray]) -> dict:
    """Averages over the training seeds."""
    result = {}
    for name, part in parts.items():
        found = [pr_auc(s[part], labels[part]) for s in scores]
        result[name] = {
            "payments": int(part.sum()),
            "laundering": int(labels[part].sum()),
            "chance": float(labels[part].mean()),
            "pr_auc": float(np.mean(found)),
            "pr_auc_by_seed": found,
        }
    for size in (100, 1_000):
        tops = [int(labels[np.argsort(-s, kind="stable")[:size]].sum()) for s in scores]
        result[f"laundering_in_top_{size}"] = float(np.mean(tops))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("amlworld-simple")
    data = load(args.derived.expanduser(), args.seed)
    held, labels = data.held, data.labels[data.held]
    folder = args.models.expanduser() / run["run_id"]
    folder.mkdir(parents=True)

    scores, records = {}, {}
    for name in MODELS:
        models, scores[name], records[name] = train(name, data)
        joblib.dump(models, folder / f"{name.replace(' ', '-')}.joblib")
    np.savez_compressed(
        folder / "validation-scores.npz",
        place=data.payments.kept[held],
        **{name: np.array(found, np.float32) for name, found in scores.items()},
    )
    days = data.payments.day[held]
    parts = {
        "all": np.ones(len(labels), bool),
        "ACH only": data.payments.own["payment_type"][held] == inputs.TYPES.index("ACH"),
        "accounts not seen laundering in training": new_accounts(data),
        **{f"{day} September": days == day for day in split.DAYS["validation"]},
    }
    report = {name: describe(found, labels, parts) for name, found in scores.items()}
    best = max(report, key=lambda name: report[name]["all"]["pr_auc"])

    groups = scoring.schemes(data.payments.sender[held], data.payments.receiver[held], labels)
    rng = np.random.default_rng(args.seed)
    areas = scoring.precision_recall_areas(scores, labels, groups, rng)
    share = scoring.largest_share(groups, labels)

    kind, _, seeds = MODELS[best]
    early = data.until(EARLY_DAYS)
    late_labels = [
        kind(data, early, records[best]["chosen"], seed).score(data.values[held]) for seed in seeds
    ]
    record = {
        "data_source": "IBM AMLworld HI-Small (synthetic). Trained 1-6 September, scored 7-8",
        "test_days_used": False,
        "seed": args.seed,
        "training": {
            "payments": data.training.stop,
            "laundering": int(data.labels[data.training].sum()),
        },
        "models": {name: records[name] | {"validation": report[name]} for name in MODELS},
        "best_simpler_model": best,
        "intervals": {
            "pr_auc": {
                name: scoring.interval(scoring.with_seeds(areas[name], rng)) for name in MODELS
            },
            "best_minus": {
                name: scoring.differences(areas, best, name, rng) for name in MODELS if name != best
            },
            "draws": scoring.DRAWS,
            "groups": int(groups.max()) + 1,
            "laundering_groups": len(np.unique(groups[labels == 1])),
            "largest_group_share_of_laundering": share,
            "largest_group_is_too_big": share > LARGEST_GROUP,
        },
        "label_delay": {
            "trained_on_days": f"1-{EARLY_DAYS}",
            "validation": describe(late_labels, labels, {"all": parts["all"]}),
        },
    }
    print(save_run(args.runs, run | record))
    return 0


if __name__ == "__main__":
    sys.exit(main())

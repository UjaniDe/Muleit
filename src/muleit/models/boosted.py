"""Boosted trees with file-neutral weights, honest probabilities, and reasons for each alert."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

from muleit.eval.detection import group_score
from muleit.models.crossval import FOLDS, fold
from muleit.models.dataset import Rows, apply, balance

SETTINGS = tuple(
    {"max_depth": depth, "min_child_weight": child} for depth, child in product((3, 5), (5, 20))
)
ROUNDS = (150, 400)  # the shorter model is the start of the longer one, so both cost one training


def matrix(rows: Rows, **extra) -> xgb.DMatrix:
    return xgb.DMatrix(rows.values, feature_names=list(rows.names), **extra)


def train(
    parts: list[Rows], settings: dict, rounds: int, seed: int, threads: int = 0
) -> xgb.Booster:
    in_file = np.concatenate([rows.in_file for rows in parts])
    labels = np.concatenate([rows.labels for rows in parts])
    data = xgb.DMatrix(
        np.concatenate([rows.values for rows in parts]),
        labels,
        weight=apply(balance(in_file, labels), in_file, labels),
        feature_names=list(parts[0].names),
    )
    options = {
        "objective": "binary:logistic",
        "eta": 0.05,
        "subsample": 0.7,
        "colsample_bytree": 0.5,
        "seed": seed,
        "nthread": threads,
        **settings,
    }
    return xgb.train(options, data, rounds)


def held_out_scores(
    parts: list[Rows],
    settings: dict,
    rounds: tuple[int, ...],
    seeds: list[int],
    threads: int = 0,
    groups: dict[str, str] | None = None,
) -> dict[int, np.ndarray]:
    """For each number of rounds, scores for the last snapshot.

    Each score comes from models that never saw that account.
    """
    last = parts[-1]
    scores = {number: np.zeros(len(last.labels)) for number in rounds}
    where = [fold(rows.accounts, groups) for rows in parts]
    for part in range(FOLDS):
        kept = [rows.only(w != part) for rows, w in zip(parts, where, strict=True)]
        chosen = where[-1] == part
        data = matrix(last.only(chosen))
        for seed in seeds:
            model = train(kept, settings, max(rounds), seed, threads)
            for number in rounds:
                found = model.predict(data, iteration_range=(0, number))
                scores[number][chosen] += found / len(seeds)
    return scores


def tune(
    parts: list[Rows], seed: int, threads: int = 0, groups: dict[str, str] | None = None
) -> list[dict]:
    """The held-out score of every setting, best first."""
    tried = []
    for setting in SETTINGS:
        found = held_out_scores(parts, setting, ROUNDS, [seed], threads, groups)
        for rounds, scores in found.items():
            tried.append({**setting, "rounds": rounds, "score": group_score(scores, parts[-1])})
    return sorted(tried, key=lambda t: -t["score"])


def log_odds(scores: np.ndarray) -> np.ndarray:
    scores = np.clip(scores.astype(float), 1e-6, 1 - 1e-6)
    return np.log(scores / (1 - scores))


@dataclass(frozen=True)
class Calibration:
    """Turns scores into probabilities, using training accounts at their real mule rate.

    Reweighting trains the model on a changed world. This is fitted without weights, on held-out
    scores, so the probabilities describe the real one.
    """

    slope: float
    shift: float

    @classmethod
    def fit(cls, scores: np.ndarray, labels: np.ndarray) -> "Calibration":
        # Almost no penalty, so the average probability equals the real mule rate.
        model = LogisticRegression(alpha=1e-6).fit(log_odds(scores)[:, None], labels)
        return cls(float(model.coef_[0, 0]), float(model.intercept_[0]))

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.slope * log_odds(scores) + self.shift)))


def reasons(models: list[xgb.Booster], rows: Rows, most: int = 3) -> list[list[tuple[str, float]]]:
    """The inputs that pushed each account's score up most, averaged over the models."""
    pushes = np.mean([m.predict(matrix(rows), pred_contribs=True) for m in models], axis=0)
    found = []
    for row in pushes[:, :-1]:  # the last column is the starting score, not an input
        order = np.argsort(-row)[:most]
        found.append([(rows.names[i], round(float(row[i]), 2)) for i in order if row[i] > 0])
    return found

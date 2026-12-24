"""Cross-validation inside the training accounts, used for every choice about every model."""

import hashlib
from collections.abc import Callable

import numpy as np

from muleit.eval.detection import group_score
from muleit.models.dataset import Rows

FOLDS = 5


def fold(accounts: np.ndarray) -> np.ndarray:
    """Every snapshot of an account goes in the same fold."""
    return np.array(
        [int(hashlib.sha256(f"fold-{a}".encode()).hexdigest(), 16) % FOLDS for a in accounts]
    )


def held_out(parts: list[Rows], fit: Callable) -> np.ndarray:
    """Scores for the last snapshot, each from a model that never saw that account.

    `fit` takes the training rows and returns something with a `score` method.
    """
    last = parts[-1]
    scores = np.zeros(len(last.labels))
    where = [fold(rows.accounts) for rows in parts]
    for part in range(FOLDS):
        kept = [rows.only(w != part) for rows, w in zip(parts, where, strict=True)]
        chosen = where[-1] == part
        scores[chosen] = fit(kept).score(last.only(chosen))
    return scores


def tune(parts: list[Rows], model, settings: tuple[dict, ...]) -> list[dict]:
    """The held-out score of every setting, best first."""
    tried = []
    for setting in settings:
        scores = held_out(parts, lambda kept, setting=setting: model.fit(kept, **setting))
        tried.append({**setting, "score": group_score(scores, parts[-1])})
    return sorted(tried, key=lambda t: -t["score"])

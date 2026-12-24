"""Cross-validation inside the training accounts, used for every choice about every model."""

import hashlib
from collections.abc import Callable

import numpy as np

from muleit.eval.detection import group_score
from muleit.models.dataset import Rows

FOLDS = 5


def fold(accounts: np.ndarray, groups: dict[str, str] | None = None) -> np.ndarray:
    """Every snapshot of an account goes in the same fold, and so does everyone in its group."""
    names = [(groups or {}).get(str(account), account) for account in accounts]
    return np.array(
        [int(hashlib.sha256(f"fold-{n}".encode()).hexdigest(), 16) % FOLDS for n in names]
    )


def together(groupings: list[dict[str, str]]) -> dict[str, str]:
    """One group for accounts that were grouped at any date, so no group is split over folds."""
    parent: dict[str, str] = {}

    def root(name: str) -> str:
        while parent.setdefault(name, name) != name:
            name = parent[name]
        return name

    for number, grouping in enumerate(groupings):
        for account, group in grouping.items():
            # A group's name may mean something else at another date, so the date is part of it.
            a, b = root(account), root(f"{number}:{group}")
            parent[max(a, b)] = min(a, b)
    accounts = {account for grouping in groupings for account in grouping}
    return {account: root(account) for account in accounts}


def held_out(
    parts: list[Rows], fit: Callable, groups: dict[str, str] | None = None
) -> np.ndarray:
    """Scores for the last snapshot, each from a model that never saw that account.

    `fit` takes the training rows and returns something with a `score` method.
    """
    last = parts[-1]
    scores = np.zeros(len(last.labels))
    where = [fold(rows.accounts, groups) for rows in parts]
    for part in range(FOLDS):
        kept = [rows.only(w != part) for rows, w in zip(parts, where, strict=True)]
        chosen = where[-1] == part
        scores[chosen] = fit(kept).score(last.only(chosen))
    return scores


def tune(
    parts: list[Rows],
    model,
    settings: tuple[dict, ...],
    groups: dict[str, str] | None = None,
) -> list[dict]:
    """The held-out score of every setting, best first."""
    tried = []
    for setting in settings:
        scores = held_out(
            parts, lambda kept, setting=setting: model.fit(kept, **setting), groups
        )
        tried.append({**setting, "score": group_score(scores, parts[-1])})
    return sorted(tried, key=lambda t: -t["score"])

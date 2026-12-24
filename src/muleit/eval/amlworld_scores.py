"""Scores AMLworld models, with intervals that keep each laundering scheme together."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

DRAWS = 2_000
Scores = dict[str, list[np.ndarray]]  # for each model, one set of scores per training seed


def schemes(sender: np.ndarray, receiver: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The group each payment is resampled with.

    Accounts joined by laundering payments, directly or through others, share a group. A payment
    belongs to its sender's group, so a normal sender's payments form a group of their own.
    """
    size = int(max(sender.max(), receiver.max())) + 1
    dirty = labels == 1
    joined = coo_array((np.ones(dirty.sum()), (sender[dirty], receiver[dirty])), shape=(size, size))
    _, group = connected_components(joined, directed=False)
    return np.unique(group[sender], return_inverse=True)[1]


def largest_share(groups: np.ndarray, labels: np.ndarray) -> float:
    laundering = np.bincount(groups, labels)
    return float(laundering.max() / laundering.sum())


@dataclass(frozen=True)
class Ranked:
    """One set of scores, sorted once so that thousands of resamples are quick."""

    groups: np.ndarray  # of every payment, highest score first
    found: np.ndarray  # groups of the laundering payments, highest score first
    ends: np.ndarray  # for each of those, how many payments score at least as high

    @classmethod
    def of(cls, scores: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> "Ranked":
        order = np.argsort(-scores, kind="stable")
        ranked, laundering = -scores[order], labels[order] == 1
        ends = np.searchsorted(ranked, ranked[laundering], side="right")
        return cls(groups[order], groups[order][laundering], ends)

    def area(self, counts: np.ndarray) -> float:
        """PR-AUC when each group is taken `counts` times. Tied scores are taken together."""
        alerts = np.cumsum(counts[self.groups])[self.ends - 1]
        weight = counts[self.found]
        last = np.searchsorted(self.ends, self.ends, side="right") - 1
        hits = np.cumsum(weight)[last]
        share = np.divide(hits, alerts, out=np.zeros(len(hits)), where=alerts > 0)
        return float((weight * share).sum() / weight.sum())


def precision_recall_areas(
    scores: Scores,
    labels: np.ndarray,
    groups: np.ndarray,
    rng: np.random.Generator,
    draws: int = DRAWS,
) -> dict[str, np.ndarray]:
    """For each model, PR-AUC by draw and seed. The first row is the data as it is."""
    ranked = {name: [Ranked.of(s, labels, groups) for s in found] for name, found in scores.items()}
    size = int(groups.max()) + 1
    seeds = rng.integers(0, 2**63, draws)

    def one(draw: int) -> dict[str, list[float]]:
        if draw == 0:
            counts = np.ones(size, np.int64)
        else:
            chosen = np.random.default_rng(seeds[draw - 1]).integers(0, size, size)
            counts = np.bincount(chosen, minlength=size)
        return {name: [r.area(counts) for r in each] for name, each in ranked.items()}

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, range(draws + 1)))
    return {name: np.array([row[name] for row in rows]) for name in scores}


def with_seeds(areas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Average over training seeds, drawing the seeds again too, except in the first row."""
    picks = rng.integers(0, areas.shape[1], areas.shape)
    picks[0] = np.arange(areas.shape[1])
    return np.take_along_axis(areas, picks, axis=1).mean(axis=1)


def interval(values: np.ndarray) -> dict[str, float]:
    low, high = np.quantile(values[1:], [0.025, 0.975])
    return {"value": float(values[0]), "low": float(low), "high": float(high)}


def differences(
    areas: dict[str, np.ndarray], first: str, second: str, rng: np.random.Generator
) -> dict[str, float]:
    gap = with_seeds(areas[first], rng) - with_seeds(areas[second], rng)
    found = interval(gap)
    return {"difference": found["value"], "low": found["low"], "high": found["high"]}

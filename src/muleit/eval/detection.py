"""Scores for mule detection.

Accuracy is never reported: with mules this rare, calling everyone innocent scores about 99%.
"""

import hashlib
import math
from bisect import bisect_left, bisect_right
from collections.abc import Sequence

import numpy as np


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


def share_interval(found: int, total: int) -> tuple[float, float]:
    """A 95% interval for a share (Wilson's), which still works when nothing was found."""
    z = 1.96
    share = found / total
    scale = 1 + z * z / total
    middle = (share + z * z / (2 * total)) / scale
    margin = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / scale
    return max(0.0, middle - margin), min(1.0, middle + margin)


def top_alerts(scores: dict[str, float], labels: dict[str, int], alerts: int = 100) -> dict:
    """Mules among the highest-scored accounts, and how many times better than picking at random.

    The comparison is with this set's own mule rate, because the sets differ.
    """
    if len(labels) < alerts:
        raise ValueError("Fewer accounts than alerts")

    def place(account: str) -> tuple[float, str]:
        # Ties are settled by a hash, so neither file order nor account number can help.
        return -scores[account], hashlib.sha256(account.encode()).hexdigest()

    chosen = sorted(labels, key=place)[:alerts]
    found = sum(labels[account] for account in chosen)
    rate = sum(labels.values()) / len(labels)
    low, high = share_interval(found, alerts)
    return {
        "alerts": alerts,
        "mules": found,
        "set_rate_percent": round(100 * rate, 2),
        "times_better": round(found / alerts / rate, 2),
        "times_better_low": round(low / rate, 2),
        "times_better_high": round(high / rate, 2),
    }


def ranking(scores: np.ndarray, accounts: np.ndarray) -> np.ndarray:
    """Positions from the highest score down, with ties settled by the same hash as the alerts."""
    ties = [hashlib.sha256(str(account).encode()).hexdigest() for account in accounts]
    return np.lexsort((ties, -scores))


def area(scores: np.ndarray, labels: np.ndarray) -> dict:
    middle, low, high = auc(scores[labels == 1].tolist(), scores[labels == 0].tolist())
    return {"auc": round(middle, 3), "low": round(low, 3), "high": round(high, 3)}


def group_score(scores: np.ndarray, rows) -> float:
    """What models are chosen on: the average of the AUC inside part_0396 and the AUC outside it.

    Within either group, recognising the file is worth nothing.
    """
    return float(
        np.mean(
            [
                area(scores[rows.in_file == inside], rows.labels[rows.in_file == inside])["auc"]
                for inside in (True, False)
            ]
        )
    )


def evaluate(scores: np.ndarray, rows) -> dict:
    """Everything reported about one model. Strict scoring comes first and is the headline."""
    late = np.isin(rows.accounts, list(rows.late))
    groups = {
        "strict": np.ones(len(late), bool),
        "late mules left out": ~late,
        "in part_0396": rows.in_file,
        "not in part_0396": ~rows.in_file,
    }
    result = {}
    for name, chosen in groups.items():
        labels = dict(zip(rows.accounts[chosen], rows.labels[chosen].tolist(), strict=True))
        points = dict(zip(rows.accounts[chosen], scores[chosen].tolist(), strict=True))
        result[name] = area(scores[chosen], rows.labels[chosen]) | {
            "top_100": top_alerts(points, labels)
        }
    result["average_of_both_file_groups"] = round(group_score(scores, rows), 3)
    others = rows.labels == 0
    # Whether the finished score still recognises the file, among accounts that aren't mules.
    result["score_reveals_file"] = area(scores[others], rows.in_file[others].astype(int))
    alerts = ranking(scores, rows.accounts)[:100]
    result["alerts_in_part_0396"] = int(rows.in_file[alerts].sum())
    waits = [(rows.late[a] - rows.day).days for a in rows.accounts[alerts] if a in rows.late]
    # Never used to choose a model: nobody knew about these mules by the end of the window.
    result["early_catches"] = {
        "mules": len(waits),
        "median_days_before_flag": float(np.median(waits)) if waits else None,
    }
    return result


def compare(
    first: np.ndarray, second: np.ndarray, rows, rng: np.random.Generator, draws: int = 500
) -> dict:
    """How much better the first set of scores is, on the same accounts, with 95% intervals.

    When every account is on the same side of part_0396, the average AUC is just their AUC.
    """
    size = len(rows.labels)
    sides = [side for side in (rows.in_file, ~rows.in_file) if side.any()]
    ranked = [ranking(scores, rows.accounts) for scores in (first, second)]
    differences = {"mules_in_top_100": [], "average_of_both_file_groups": [], "pr_auc": []}
    for draw in range(draws + 1):  # the first draw is the data as it is
        counts = np.ones(size) if draw == 0 else rng.multinomial(size, np.full(size, 1 / size))
        found, areas, precisions = [], [], []
        for scores, order in zip((first, second), ranked, strict=True):
            taken = np.cumsum(counts[order])
            use = np.clip(100 - (taken - counts[order]), 0, counts[order])
            precisions.append(average_precision(scores, rows.labels, counts))
            found.append(float((use * rows.labels[order]).sum()))
            areas.append(
                np.mean(
                    [
                        weighted_auc(scores[g], rows.labels[g], counts[g])
                        for g in sides
                    ]
                )
            )
        differences["pr_auc"].append(precisions[0] - precisions[1])
        differences["mules_in_top_100"].append(found[0] - found[1])
        differences["average_of_both_file_groups"].append(areas[0] - areas[1])
    return {
        name: {
            "difference": round(float(values[0]), 3),
            "low": round(float(np.quantile(values[1:], 0.025)), 3),
            "high": round(float(np.quantile(values[1:], 0.975)), 3),
        }
        for name, values in differences.items()
    }


def weighted_auc(scores: np.ndarray, labels: np.ndarray, counts: np.ndarray) -> float:
    _, place = np.unique(scores, return_inverse=True)
    mules = np.bincount(place, counts * labels)
    others = np.bincount(place, counts * (1 - labels))
    below = np.cumsum(others) - others
    return float((mules * (below + others / 2)).sum() / (mules.sum() * others.sum()))


def average_precision(scores: np.ndarray, labels: np.ndarray, counts: np.ndarray) -> float:
    """PR-AUC: the share of alerts that are mules, averaged over the mules as they are found.

    Guessing scores the mule rate, not 0.5. Tied accounts are taken together.
    """
    _, place = np.unique(-scores, return_inverse=True)
    mules = np.bincount(place, counts * labels)
    alerts = np.cumsum(np.bincount(place, counts))
    share = np.divide(np.cumsum(mules), alerts, out=np.zeros(len(alerts)), where=alerts > 0)
    return float((mules * share).sum() / mules.sum())


ALERTS = (50, 100, 200, 500)


def curve(scores: np.ndarray, rows, rng: np.random.Generator) -> dict:
    """PR-AUC, and mules found at several numbers of alerts, with 95% intervals."""
    size, mules = len(rows.labels), int(rows.labels.sum())
    again = [
        average_precision(scores, rows.labels, rng.multinomial(size, np.full(size, 1 / size)))
        for _ in range(500)
    ]
    order = ranking(scores, rows.accounts)
    found = {}
    for alerts in ALERTS:
        count = int(rows.labels[order[:alerts]].sum())
        low, high = share_interval(count, alerts)
        found[str(alerts)] = {
            "mules": count,
            "low": round(low * alerts, 1),
            "high": round(min(high * alerts, mules), 1),
        }
    return {
        "mules": mules,
        "pr_auc": round(average_precision(scores, rows.labels, np.ones(size)), 3),
        "pr_auc_low": round(float(np.quantile(again, 0.025)), 3),
        "pr_auc_high": round(float(np.quantile(again, 0.975)), 3),
        "pr_auc_guessing": round(mules / size, 4),
        "found": found,
    }


def probability_check(probabilities: np.ndarray, rows) -> dict:
    """Mules expected from the probabilities, against mules found."""

    def line(chosen: np.ndarray) -> dict:
        found, total = int(rows.labels[chosen].sum()), int(chosen.sum())
        low, high = share_interval(found, total)
        return {
            "accounts": total,
            "expected_percent": round(100 * float(probabilities[chosen].mean()), 2),
            "actual_percent": round(100 * found / total, 2),
            "actual_low": round(100 * low, 2),
            "actual_high": round(100 * high, 2),
        }

    order = np.argsort(np.argsort(probabilities, kind="stable"))
    share = order / len(order)
    bands = {
        "lowest half": (0, 0.5),
        "50-90%": (0.5, 0.9),
        "90-99%": (0.9, 0.99),
        "top 1%": (0.99, 1),
    }
    return {
        "everyone": line(np.ones(len(order), bool)),
        "in part_0396": line(rows.in_file),
        "not in part_0396": line(~rows.in_file),
        **{name: line((share >= low) & (share < high)) for name, (low, high) in bands.items()},
    }

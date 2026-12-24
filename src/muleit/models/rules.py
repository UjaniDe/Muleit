"""Bank warning signs, the baseline that the trained models have to beat.

An account gets points for each sign it shows strongly. How strong is "strongly" comes from the
training accounts, and so does which signs are worth keeping. Every sign is written so that higher
means more suspicious; the labels can drop a sign but never turn it round.

The list follows common published mule warning signs. It is an ASSUMPTION, not any bank's own list.
"""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np

from muleit.eval.detection import weighted_auc
from muleit.models.dataset import Rows

FEW = 5  # transactions in the five months before the last one. ASSUMPTION
NEW = 365  # days. ASSUMPTION


def dormant_then_active(rows: Rows, days: int) -> np.ndarray:
    recent = rows.column("transactions_30d")
    before = rows.column("transactions_180d") - recent
    return np.where((before <= FEW) & (rows.column("account_age") > NEW), recent, 0)


def new_with_large_sums(rows: Rows, days: int) -> np.ndarray:
    return np.where(rows.column("account_age") <= NEW, rows.column(f"money_in_{days}d"), 0)


def one_very_large_payment(rows: Rows, days: int) -> np.ndarray:
    return rows.column(f"largest_{days}d") / rows.column(f"mean_size_{days}d")


def many_strangers(rows: Rows, days: int) -> np.ndarray:
    """Close to 1 when almost every payment is with someone new."""
    payments = rows.column(f"transactions_{days}d")
    share = rows.column(f"counterparties_{days}d") / np.maximum(payments, 1)
    return np.where(payments >= FEW, share, 0)


def plain(name: str) -> Callable:
    return lambda rows, days: rows.column(name.format(days=days))


SIGNS: dict[str, Callable] = {
    "quiet account suddenly active": dormant_then_active,
    "new account receiving large sums": new_with_large_sums,
    "money leaves the day it arrives": plain("through_ratio_{days}d"),
    "sudden rise in money received": plain("money_in_change"),
    "sudden rise in payments": plain("transactions_change"),
    "one very large payment": one_very_large_payment,
    "many counterparties": plain("counterparties_{days}d"),
    "payments mostly to or from strangers": many_strangers,
    "payments just under the PAN limit": plain("near_limit_share_{days}d"),
    "round amounts": plain("round_share_{days}d"),
    "payments at night": plain("night_share_{days}d"),
    "cash withdrawals": plain("cash_out_share_{days}d"),
    "account gone quiet": plain("days_since_last"),
    "in a tight group": plain("group_size"),  # only when neighbour features are given
}

SETTINGS = tuple(
    {"days": days, "levels": levels, "most": most}
    for days, levels, most in product((30, 90), ((0.95,), (0.9, 0.99)), (4, len(SIGNS)))
)


def usefulness(points: np.ndarray, rows: Rows) -> float:
    """The average of the AUC inside part_0396 and outside it, as for every other model."""
    ones = np.ones(len(points))
    return float(
        np.mean(
            [
                weighted_auc(points[group], rows.labels[group], ones[group])
                for group in (rows.in_file, ~rows.in_file)
            ]
        )
    )


@dataclass(frozen=True)
class Rules:
    days: int
    levels: dict[str, tuple[float, ...]]

    @classmethod
    def fit(cls, parts: list[Rows], days: int, levels: tuple[float, ...], most: int) -> "Rules":
        """Add the most helpful sign, one at a time, until none helps or there are `most`."""
        rows = parts[-1]  # the latest period, which has most of the mules
        signs = {
            name: sign
            for name, sign in SIGNS.items()
            if name != "in a tight group" or "group_size" in rows.names
        }
        limits, points = {}, {}
        for name, sign in signs.items():
            strength = sign(rows, days)
            limits[name] = tuple(float(v) for v in np.nanquantile(strength, levels))
            points[name] = cls._points(strength, limits[name])
        kept: list[str] = []
        total, best = np.zeros(len(rows.labels)), 0.5
        while len(kept) < most:
            tried = {
                name: usefulness(total + points[name], rows) for name in signs if name not in kept
            }
            name = max(tried, key=tried.get, default=None)
            if name is None or tried[name] <= best + 0.001:
                break
            kept.append(name)
            total, best = total + points[name], tried[name]
        return cls(days, {name: limits[name] for name in kept})

    @staticmethod
    def _points(strength: np.ndarray, limits: tuple[float, ...]) -> np.ndarray:
        # A missing number is never above a limit, so it never counts against anyone.
        return np.sum([strength > limit for limit in limits], axis=0).astype(float)

    def score(self, rows: Rows) -> np.ndarray:
        total = np.zeros(len(rows.labels))
        for name, limits in self.levels.items():
            total += self._points(SIGNS[name](rows, self.days), limits)
        return total

    def reasons(self, rows: Rows, place: int) -> list[str]:
        return [
            name
            for name, limits in self.levels.items()
            if SIGNS[name](rows, self.days)[place] > limits[0]
        ]

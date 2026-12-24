"""Simple rules, the baseline that the trained models have to beat.

One point for each warning sign. A sign counts when an account is among the highest few percent of
the training accounts, so the levels come from the data but never from who was a mule.
"""

from dataclasses import dataclass
from itertools import product

import numpy as np

from muleit.models.dataset import Rows

# Signs from the SPEC's mule patterns. The choice of signs is an ASSUMPTION, not a bank's own list.
SIGNS = (
    "through_ratio_{days}d",
    "same_day_through_{days}d",
    "money_in_{days}d",
    "counterparties_{days}d",
    "near_limit_share_{days}d",
    "night_share_{days}d",
    "cash_out_share_{days}d",
    "money_in_change",
)
SETTINGS = tuple(
    {"days": days, "level": level} for days, level in product((30, 90), (0.8, 0.9, 0.95, 0.99))
)


@dataclass(frozen=True)
class Rules:
    levels: dict[str, float]

    @classmethod
    def fit(cls, rows: Rows, days: int, level: float) -> "Rules":
        names = [sign.format(days=days) for sign in SIGNS]
        return cls({name: float(np.nanquantile(rows.column(name), level)) for name in names})

    def score(self, rows: Rows) -> np.ndarray:
        """How many signs each account shows. A missing number never counts as a sign."""
        points = [rows.column(name) > level for name, level in self.levels.items()]
        return np.sum(points, axis=0).astype(float)

    def reasons(self, rows: Rows, place: int) -> list[str]:
        return [name for name, level in self.levels.items() if rows.column(name)[place] > level]

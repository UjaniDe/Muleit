"""Which payments to stop for a check, before anyone complains: three simple rules.

`describe` turns what the bank sees into numbers. The rules and the trained model get exactly these,
so neither has better information.
"""

from dataclasses import dataclass
from itertools import product
from math import nan

import numpy as np

from muleit.sim.bank_view import PaymentObservation
from muleit.sim.mule_scores import score_that_flags
from muleit.sim.payments import MINUTE

WINDOWS = 30, 60, 180, 720
"""Minutes."""
COLUMNS = (
    "amount",
    "share_of_balance",
    "minutes_since_money_in",
    "new_payee",
    "mule_score",
    *(f"in_{minutes}" for minutes in WINDOWS),
    *(f"out_{minutes}" for minutes in WINDOWS),
)
PLACE = {name: n for n, name in enumerate(COLUMNS)}


def describe(seen: PaymentObservation) -> list[float]:
    """Amounts are in rupees, because they are only compared here, never added to a balance."""

    def total(money: tuple[tuple[int, int], ...], minutes: int) -> float:
        return sum(amount for time, amount in money if time >= seen.time - minutes * MINUTE) / 100

    return [
        seen.amount / 100,
        seen.amount / seen.balance,
        nan if seen.last_in is None else (seen.time - seen.last_in) / MINUTE,
        nan if seen.paid_before is None else float(not seen.paid_before),
        seen.mule_score,
        *(total(seen.money_in, minutes) for minutes in WINDOWS),
        *(total(seen.money_out, minutes) for minutes in WINDOWS),
    ]


@dataclass(frozen=True)
class HighScore:
    """Stop payments from accounts with a high mule score."""

    flags: float
    """The share of ordinary people who reach that score by bad luck."""

    def stops(self, payments: np.ndarray) -> np.ndarray:
        return payments[:, PLACE["mule_score"]] >= score_that_flags(self.flags)


@dataclass(frozen=True)
class QuickExit:
    """Stop a payment if, with it, most of the money that just arrived has left again."""

    share: float
    minutes: int
    least_arrived: float
    """Rupees."""

    def stops(self, payments: np.ndarray) -> np.ndarray:
        arrived = payments[:, PLACE[f"in_{self.minutes}"]]
        leaving = payments[:, PLACE[f"out_{self.minutes}"]] + payments[:, PLACE["amount"]]
        return (arrived > 0) & (arrived >= self.least_arrived) & (leaving >= self.share * arrived)


@dataclass(frozen=True)
class Both:
    score: HighScore
    exit: QuickExit

    def stops(self, payments: np.ndarray) -> np.ndarray:
        return self.score.stops(payments) & self.exit.stops(payments)


EarlyRule = HighScore | QuickExit | Both


def early_rules() -> dict[str, list[EarlyRule]]:
    """36 settings for each kind, as docs/early-action-plan.md fixes."""
    return {
        "high score": [HighScore(float(f)) for f in np.geomspace(0.5, 0.0001, 36)],
        "quick exit": [
            QuickExit(*choice) for choice in product((0.5, 0.7, 0.9), WINDOWS, (0, 2_000, 10_000))
        ],
        "both": [
            Both(HighScore(flags), QuickExit(share, minutes, 0))
            for flags, share, minutes in product(
                (0.5, 0.3, 0.2, 0.1, 0.05, 0.02), (0.5, 0.8), (60, 180, 720)
            )
        ],
    }

"""The simple rules a better method has to beat. They see only an `Observation`."""

from collections.abc import Callable, Mapping

from muleit.ledger.tracing import Tracer
from muleit.policies.base import HoldRequest
from muleit.policies.estimate import MoneyEstimate
from muleit.sim.observation import Observation

ALL_THE_MONEY = 10**15
"""More than any account has. The bank holds what is there."""


class DoNothing:
    def decide(self, observation: Observation) -> list[HoldRequest]:
        return []


class FirstAccount:
    """Holds money only in the account the victim says they paid."""

    def __init__(self, percent: int) -> None:
        self._percent = percent
        self._acted_on: set[tuple[str, str, int]] = set()

    def decide(self, observation: Observation) -> list[HoldRequest]:
        requests = []
        for complaint in observation.complaints:
            details = complaint.account, complaint.paid_to, complaint.amount
            amount = complaint.amount * self._percent // 100
            if details not in self._acted_on and amount:
                self._acted_on.add(details)  # a repeated complaint has the same details
                requests.append(HoldRequest(complaint.paid_to, amount))
        return requests[: observation.requests_left]


class FollowTheMoney:
    """Traces the stolen money and holds the traced amount wherever it is. Largest first."""

    def __init__(
        self,
        new_tracer: Callable[[], Tracer],
        least_share: float = 0,
        least_amount: int = 0,
        scores: Mapping[str, float] | None = None,
        least_score: float = 0,
        openings: Mapping[str, int] | None = None,
    ) -> None:
        """Skips accounts below any of the three limits. `scores` say how much each account looks
        like a mule; without them, `least_score` is ignored. `openings` are for a separate check:
        what if banks shared balances?"""
        self._money = MoneyEstimate(new_tracer, openings)
        self._least_share = least_share
        self._least_amount = least_amount
        self._scores = scores
        self._least_score = least_score

    def decide(self, observation: Observation) -> list[HoldRequest]:
        self._money.update(observation)
        amounts = {a: self._not_asked_for(a, observation) for a in self._money.accounts}
        wanted = [a for a, amount in amounts.items() if amount > 0 and self._passes(a, amount)]
        wanted.sort(key=lambda account: (-amounts[account], account))
        return [
            HoldRequest(account, self._how_much(amounts[account]))
            for account in wanted[: observation.requests_left]
        ]

    def _how_much(self, traced: int) -> int:
        return traced

    def _passes(self, account: str, amount: int) -> bool:
        if self._scores is not None and self._scores[account] < self._least_score:
            return False
        share = self._money.stolen(account) / self._money.balance(account)
        return share >= self._least_share and amount >= self._least_amount

    def _not_asked_for(self, account: str, observation: Observation) -> int:
        amount = self._money.not_held(account)
        for hold in observation.holds:
            if hold.account != account or self._money.has_counted(hold):
                continue
            if hold.landed is not None and hold.applied < hold.requested:
                return 0  # the rest has left, but the reports don't say where yet
            amount -= hold.requested if hold.landed is None else hold.applied
        return amount


class FreezeEverything(FollowTheMoney):
    """Blocks all the money in every traced account. A comparison only: SPEC forbids holding more
    than the traced amount, so this can never be the best rule."""

    def _how_much(self, traced: int) -> int:
        return ALL_THE_MONEY

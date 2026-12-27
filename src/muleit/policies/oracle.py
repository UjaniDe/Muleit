"""A player that is given the answers, to show how much better than the rules anyone could do.

It knows who the mules are, exactly where the stolen money is, and how long mules usually keep it.
It doesn't know what will happen next, and it waits for the bank like everyone else. Nothing in it
can be adjusted.
"""

from dataclasses import dataclass
from math import log
from statistics import NormalDist, mean

from muleit.policies.base import HoldRequest
from muleit.sim.case import Case
from muleit.sim.observation import SeenHold
from muleit.sim.payments import MINUTE
from muleit.sim.settings import Settings
from muleit.sim.truth import Truth


def chance_still_there(age: int, wait: int, settings: Settings) -> float:
    """The chance that money a mule has kept for `age` is still there after `wait` more."""
    middle, width = settings.mule_delay_minutes

    def stays(time: int) -> float:
        return NormalDist().cdf(-log(time / (middle * MINUTE)) / width) if time > 0 else 1.0

    still_here = stays(age)
    return stays(age + wait) / still_here if still_here else 1.0


def worth_keeping_back(
    others: list[float], on_the_move: float, usual_chance: float, requests_left: int
) -> float:
    """What the last of the remaining requests would save if it were kept for something else.

    `others` is what a request would save in each other place now. Money that gets away stops
    somewhere new, where a request works with the usual chance; if it fails, the money moves again.
    """
    later = [on_the_move * usual_chance * (1 - usual_chance) ** hop for hop in range(requests_left)]
    return sorted([*others, *later], reverse=True)[requests_left - 1]


@dataclass
class _Place:
    """A mule account with stolen money in it."""

    account: str
    amount: int
    """Not held, and not asked for yet."""
    chance: float

    @property
    def worth(self) -> float:
        return self.amount * self.chance


class Oracle:
    def __init__(
        self,
        case: Case,
        truth: Truth,
        left: int,
        settings: Settings,
        room: float,
        follows_payments: bool = False,
    ) -> None:
        """`left` is the stolen money in the system at the complaint. `room` is the most harm it may
        do in this case, in the same units as the harm budget. `follows_payments` also lets it ask
        for stolen money that is on its way to a mule, as the rules do. Off, and only for finding
        out what that is worth, until the plan says otherwise."""
        self._follows_payments = follows_payments
        self._case = case
        self._truth = truth
        self._settings = settings
        self._kinds = {account.name: account.kind for account in case.world.accounts}
        # As if held for the whole case. Otherwise it could wait for the last hour, when holding
        # anyone's money costs almost nothing, which no real bank could do.
        self._harm_of_a_paisa = settings.hours_after_complaint / 24 / left if left else 0.0
        self._room = room
        self.charged = 0.0
        """The harm it has allowed for so far, at that price. The real harm is never more."""

    def requests(self, holds: tuple[SeenHold, ...], requests_left: int) -> list[HoldRequest]:
        """Called each time the stolen money moves or a bank answers."""
        waiting = [hold for hold in holds if hold.landed is None]
        asked = {a: sum(h.requested for h in waiting if h.account == a) for a in self._kinds}
        with_money = sorted(a for a in self._truth.accounts if self._truth.stolen(a))
        amounts = {
            a: self._truth.stolen(a) - self._truth.held_stolen(a) - asked[a] for a in with_money
        }
        if self._follows_payments:
            for account, amount in self._truth.on_the_way.items():
                if amount and self._kinds[account].is_mule:
                    already = self._truth.stolen(account) - self._truth.held_stolen(account)
                    amounts[account] = already - asked[account] + amount
            with_money = sorted(amounts)
        places = [
            _Place(a, amounts[a], self._chance(a, self._delay(a)))
            for a in with_money
            if self._kinds[a].is_mule and amounts[a] > 0
        ]
        usual = chance_still_there(0, round(mean(self._case.bank_delays)), self._settings)
        # What is on its way is either a place of its own, above, or money to keep a request for.
        arriving = 0 if self._follows_payments else self._truth.totals().in_transit
        on_the_move = arriving * (1 - usual) + sum(p.amount * (1 - p.chance) for p in places)
        on_the_move += sum(
            hold.requested * (1 - self._chance(hold.account, self._still_to_wait(hold)))
            for hold in waiting
            if self._kinds[hold.account].is_mule
        )

        chosen: list[HoldRequest] = []
        while places and requests_left:
            best = max(places, key=lambda place: (place.worth, place.account))
            places.remove(best)
            others = [place.worth for place in places] + [arriving * usual]
            if best.worth < worth_keeping_back(others, on_the_move, usual, requests_left):
                return chosen
            chosen.append(HoldRequest(best.account, best.amount))
            requests_left -= 1
        if chosen or not requests_left:
            return chosen
        return self._innocent(amounts, on_the_move, arriving * usual, usual, requests_left)

    def _innocent(
        self,
        amounts: dict[str, int],
        on_the_move: float,
        arriving: float,
        usual: float,
        requests_left: int,
    ) -> list[HoldRequest]:
        """Stolen money in innocent accounts, largest first, as far as the harm budget allows."""
        innocent = [a for a in amounts if not self._kinds[a].is_mule and amounts[a] > 0]
        innocent.sort(key=lambda account: (-amounts[account], account))
        chosen: list[HoldRequest] = []
        for account in innocent[:requests_left]:
            affordable = (self._room - self.charged) / self._harm_of_a_paisa
            amount = amounts[account] if amounts[account] <= affordable else int(affordable)
            keep = worth_keeping_back([arriving], on_the_move, usual, requests_left - len(chosen))
            if amount < 1 or amount < keep:
                break
            self.charged += amount * self._harm_of_a_paisa
            chosen.append(HoldRequest(account, amount))
        return chosen

    def _delay(self, account: str) -> int:
        return self._case.bank_delays[self._case.simulation.banks[account]]

    def _still_to_wait(self, hold: SeenHold) -> int:
        return hold.asked + self._delay(hold.account) - self._case.simulation.now

    def _chance(self, account: str, wait: int) -> float:
        now = self._case.simulation.now
        age = now - self._truth.last_arrival.get(account, now)
        return chance_still_there(age, wait, self._settings)

"""The victim, the payment they were tricked into, and the complaints that follow."""

from dataclasses import dataclass

import numpy as np

from muleit.ledger import Ledger
from muleit.sim.actors import Actor, Own, Wake
from muleit.sim.events import Event, Phase
from muleit.sim.payments import HOUR, Payment, arrival_time, choose_channel, new_id
from muleit.sim.settings import Settings
from muleit.sim.world import draw_paise


@dataclass(frozen=True)
class Complaint(Event):
    """What someone told the fraud desk. It may be wrong. It moves no money."""

    phase = Phase.TRANSFER
    account: str
    """Whose money they say was taken."""
    paid_to: str
    amount: int

    def apply(self, ledger: Ledger) -> None:
        pass


def draw_complaint_delay(rng: np.random.Generator, settings: Settings) -> int:
    """Follows the published curve. Between its points, time is stretched evenly on a log scale."""
    hours, shares = zip(*settings.complaint_curve, strict=True)
    # Draws above the last share get the last time.
    return round(HOUR * np.exp(np.interp(rng.random(), shares, np.log(hours))))


class Victim(Actor):
    """Pays the criminal once, then complains. Decides everything in advance except the channel."""

    def __init__(
        self,
        account: str,
        paid_to: str,
        time: int,
        others: list[str],
        rng: np.random.Generator,
        settings: Settings,
    ) -> None:
        """`others` are the accounts that a wrong complaint could name by mistake."""
        super().__init__("victim", frozenset({account}))
        self.account = account
        self.paid_to = paid_to
        self.time = time
        self.amount = draw_paise(rng, settings.scam_amount)
        self.payment: Payment | None = None
        self._rng = rng
        self._settings = settings
        self.complaints = self._plan_complaints(others)

    def start(self) -> Wake:
        # Paid one microsecond after waking, because nothing can be added to the past.
        return Wake(self.time - 1, "wake-victim", self.name)

    def woke(self, wake: Wake, now: int, own: Own) -> list[Event]:
        left = own[self.account].instant_left
        channel = choose_channel(self._rng, self.amount, left, self._settings)
        arrives = arrival_time(self._rng, channel, self.time, self._settings)
        name = new_id(self._rng)
        self.payment = Payment(
            self.time, name, name, self.account, self.paid_to, self.amount, channel, arrives
        )
        return [self.payment, *self.complaints]

    def _plan_complaints(self, others: list[str]) -> list[Complaint]:
        rng, settings = self._rng, self._settings
        paid_to, amount = self.paid_to, self.amount
        if rng.random() < settings.wrong_complaint_chance:
            if rng.random() < 0.5:
                paid_to = others[rng.integers(len(others))]
            else:
                amount = max(1, round(amount * rng.uniform(*settings.wrong_amount_factor)))
                amount += amount == self.amount
        times = [self.time + draw_complaint_delay(rng, settings)]
        if rng.random() < settings.repeat_complaint_chance:
            low, high = settings.repeat_after_hours
            times.append(times[0] + int(rng.integers(low * HOUR, high * HOUR + 1)))
        return [Complaint(time, new_id(rng), self.account, paid_to, amount) for time in times]


class MistakenCustomer(Actor):
    """Disputes one real payment that was not a scam: the first they make after `start`."""

    def __init__(
        self, account: str, start: int, rng: np.random.Generator, settings: Settings
    ) -> None:
        super().__init__("mistaken customer", frozenset({account}))
        self._start = start
        self._delay = draw_complaint_delay(rng, settings)
        self._complaint_id = new_id(rng)
        self._done = False

    def sent(self, payment: Payment, now: int, own: Own) -> list[Event]:
        if self._done or now < self._start:
            return []
        self._done = True
        return [
            Complaint(
                now + self._delay,
                self._complaint_id,
                payment.source,
                payment.dest,
                payment.amount,
            )
        ]

"""The scripted criminals. Each moves one victim's money through invented mule accounts.

A criminal knows its own mules and sees their balances. It is never told about a hold. If a payment
fails, it tries the same money once more, to another mule. If that fails too, it gives the account
up and carries on with the rest.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from muleit.sim.actors import Actor, Own, Wake
from muleit.sim.events import Event, Withdraw
from muleit.sim.payments import (
    HOUR,
    MINUTE,
    NOTE,
    SECOND,
    Outside,
    Payment,
    arrival_time,
    choose_channel,
    new_id,
)
from muleit.sim.settings import Settings, Spread
from muleit.sim.world import draw_paise


class Tactic(Enum):
    FAN_OUT = "fan-out"
    CHAIN = "chain"
    SMALL_AMOUNTS = "many small amounts"
    SHOP = "mix with a shop"
    WAIT = "wait, then move"

    @property
    def kept_back(self) -> bool:
        """Never used for tuning rules or for training, to show how they cope with something new."""
        return self in (Tactic.SHOP, Tactic.WAIT)


TUNING_TACTICS = tuple(tactic for tactic in Tactic if not tactic.kept_back)


class Route(Enum):
    MULE = "to another mule"
    SHOP = "to an innocent shop"
    OUT = "out of the system"


@dataclass(frozen=True)
class Job:
    """One planned payment."""

    account: str
    amount: int
    step: int
    """How many mules the money has passed through before this one."""
    route: Route
    failed_dest: str | None = None
    failed: bool = False


class Criminal(Actor):
    """What all tactics share. A tactic decides only what to do when money arrives."""

    def __init__(
        self,
        mules: list[str],
        shops: list[str],
        victim: str,
        first_mule: str,
        amount: int,
        rng: np.random.Generator,
        settings: Settings,
    ) -> None:
        super().__init__("criminal", frozenset(mules))
        self.attempted: list[Event] = []
        """Everything it tried, for tests and scoring. No rule ever sees this."""
        self._expected = victim, first_mule, amount
        self._shops = shops
        self._rng = rng
        self._settings = settings
        others = [mule for mule in mules if mule != first_mule]
        self._unused = [others[n] for n in rng.permutation(len(others))]
        self._used = [first_mule]
        self._given_up: set[str] = set()
        self._jobs: dict[str, Job] = {}

    def receive(self, account: str, amount: int, step: int, now: int) -> list[Event]:
        """Stolen money has reached `account`. Plan what happens to it, using `plan`."""
        raise NotImplementedError

    def still_to_move(self) -> int:
        """Money it has plans for but hasn't sent yet. For measuring; no rule ever sees this."""
        return sum(job.amount for name, job in self._jobs.items() if name.startswith("wake-"))

    # What happens to the criminal's accounts

    def arrived(self, payment: Payment, now: int, own: Own) -> list[Event]:
        if (payment.source, payment.dest, payment.amount) == self._expected:
            self._expected = None  # only once: the victim may know this account
            step = 0
        elif payment.event_id in self._jobs:
            step = self._jobs[payment.event_id].step + 1
        else:
            return []  # the mule's own money
        kept = round(payment.amount * self._rng.uniform(*self._settings.mule_cut))
        return self.receive(payment.dest, payment.amount - kept, step, now)

    def woke(self, wake: Wake, now: int, own: Own) -> list[Event]:
        job = self._jobs.pop(wake.event_id)
        account = own[job.account]
        # The mule may have spent some of it since.
        amount = min(job.amount, account.balance)
        if job.account in self._given_up or amount < 1:
            return []
        job = replace(job, amount=amount)
        # One microsecond later, because nothing can be added to the past.
        if job.route is Route.OUT:
            event = self._take_out(job, now + 1, account.instant_left, account.cash_left)
        else:
            event = self._pass_on(job, now + 1, account.instant_left)
        self._jobs[event.event_id] = job
        self.attempted.append(event)
        return [event]

    def refused(self, event: Event, now: int, own: Own) -> list[Event]:
        if event.event_id not in self._jobs:
            return []  # the mule's own payment
        job = self._jobs.pop(event.event_id)
        if job.failed:
            self._given_up.add(job.account)
            return []
        dest = event.dest if isinstance(event, Payment) else None
        retry = replace(job, route=Route.MULE, failed=True, failed_dest=dest)
        return [self.plan(retry, now + self._draw_minutes(self._settings.retry_minutes))]

    # Tools for the tactics

    def plan(self, job: Job, time: int) -> Wake:
        wake = Wake(time, f"wake-{new_id(self._rng)}", self.name)
        self._jobs[wake.event_id] = job
        return wake

    def draw_delay(self) -> int:
        """How long money stays with a mule."""
        return self._draw_minutes(self._settings.mule_delay_minutes)

    def _draw_minutes(self, spread: Spread) -> int:
        middle, width = spread
        return max(1, round(middle * MINUTE * self._rng.lognormal(0, width)))

    def leave(self, account: str, amount: int, step: int, now: int) -> list[Event]:
        return [self.plan(Job(account, amount, step, Route.OUT), now + self.draw_delay())]

    def send_all(self, account: str, amounts: list[int], step: int, start: int) -> list[Event]:
        """One payment to a mule for each amount, a few seconds apart."""
        low, high = self._settings.seconds_between
        gaps = self._rng.integers(low * SECOND, high * SECOND + 1, size=len(amounts))
        return [
            self.plan(Job(account, amount, step, Route.MULE), start + int(gap))
            for amount, gap in zip(amounts, np.cumsum(gaps), strict=True)
        ]

    def split_unevenly(self, amount: int, pieces: int) -> list[int]:
        """Exact to the paisa. Fewer pieces if there isn't enough money for them all."""
        weights = self._rng.uniform(0.5, 1.5, size=pieces)
        ends = [round(amount * share) for share in np.cumsum(weights) / weights.sum()]
        ends[-1] = amount
        sizes = [end - start for start, end in zip([0, *ends], ends, strict=False)]
        return [size for size in sizes if size > 0]

    def split_by_size(self, amount: int, draw_size: Callable[[], int]) -> list[int]:
        """Pieces of the sizes drawn; the last is what remains. Very large amounts get larger pieces
        instead of more of them, so that no case takes forever."""
        most, sizes = self._settings.most_payments, []
        left = amount
        while left > 0:
            if len(sizes) == most:
                return self.split_unevenly(amount, most)
            sizes.append(min(draw_size(), left))
            left -= sizes[-1]
        return sizes

    def _pass_on(self, job: Job, time: int, instant_left: int) -> Payment:
        if job.route is Route.SHOP:
            dest = self._shops[self._rng.integers(len(self._shops))]
        else:
            dest = self._next_mule(job.account, job.failed_dest)
        channel = choose_channel(self._rng, job.amount, instant_left, self._settings)
        arrives = arrival_time(self._rng, channel, time, self._settings)
        name = new_id(self._rng)
        return Payment(time, name, name, job.account, dest, job.amount, channel, arrives)

    def _take_out(self, job: Job, time: int, instant_left: int, cash_left: int) -> Withdraw:
        name, cash = new_id(self._rng), job.amount // NOTE * NOTE
        by_cash = self._rng.random() < self._settings.cash_out_share
        # Too much for one day at the machine leaves by transfer instead of waiting.
        if by_cash and 0 < cash <= cash_left:
            return Withdraw(time, name, job.account, cash)
        channel = choose_channel(self._rng, job.amount, instant_left, self._settings)
        return Outside(time, name, job.account, job.amount, channel)

    def _next_mule(self, source: str, failed_dest: str | None) -> str:
        """An unused mule if there is one, otherwise any that still seems to work."""
        if self._unused:
            self._used.append(self._unused.pop())
            return self._used[-1]
        working = [m for m in self._used if m not in self._given_up | {source, failed_dest}]
        choices = working or [m for m in self._used if m != source]
        return choices[self._rng.integers(len(choices))]


class FanOut(Criminal):
    """Splits the money across many mules at once. Each then takes its part out."""

    def receive(self, account: str, amount: int, step: int, now: int) -> list[Event]:
        if step > 0:
            return self.leave(account, amount, step, now)
        return self.fan_out(account, amount, step, now + self.draw_delay())

    def fan_out(self, account: str, amount: int, step: int, start: int) -> list[Event]:
        low, high = self._settings.fan_out
        pieces = min(int(self._rng.integers(low, high + 1)), len(self._unused))
        return self.send_all(account, self.split_unevenly(amount, pieces), step, start)


class Chain(Criminal):
    """Passes the money from mule to mule. The last one takes it out."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        low, high = self._settings.layers
        self._layers = int(self._rng.integers(low, high + 1))

    def receive(self, account: str, amount: int, step: int, now: int) -> list[Event]:
        if step + 1 >= self._layers:
            return self.leave(account, amount, step, now)
        return [self.plan(Job(account, amount, step, Route.MULE), now + self.draw_delay())]


class SmallAmounts(Criminal):
    """Breaks the money into many small payments. Each mule takes out what it gets."""

    def receive(self, account: str, amount: int, step: int, now: int) -> list[Event]:
        if step > 0:
            return self.leave(account, amount, step, now)
        low, high = self._settings.small_payment
        amounts = self.split_by_size(amount, lambda: int(self._rng.integers(low, high + 1)))
        return self.send_all(account, amounts, step, now + self.draw_delay())


class ShopMix(FanOut):
    """Spreads the money over a few mules, who spend it at innocent shops.

    They walk away with goods, or with cash from the till. Neither shows in any account, so the
    trail ends with the shop, which did nothing wrong.
    """

    def receive(self, account: str, amount: int, step: int, now: int) -> list[Event]:
        if step == 0:
            return super().receive(account, amount, step, now)
        purchases = self.split_by_size(
            amount, lambda: draw_paise(self._rng, self._settings.shop_purchase)
        )
        events: list[Event] = []
        for purchase in purchases:
            time = now + self.draw_delay()
            events.append(self.plan(Job(account, purchase, step, Route.SHOP), time))
        return events


class WaitThenMove(FanOut):
    """Leaves the money alone for hours or days, then moves it quickly."""

    def receive(self, account: str, amount: int, step: int, now: int) -> list[Event]:
        if step > 0:
            return self.leave(account, amount, step, now)
        middle, width = self._settings.wait_hours
        wait = round(middle * HOUR * self._rng.lognormal(0, width))
        return self.fan_out(account, amount, step, now + wait)


CRIMINALS = {
    Tactic.FAN_OUT: FanOut,
    Tactic.CHAIN: Chain,
    Tactic.SMALL_AMOUNTS: SmallAmounts,
    Tactic.SHOP: ShopMix,
    Tactic.WAIT: WaitThenMove,
}

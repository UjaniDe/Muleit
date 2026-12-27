"""Innocent people who pass money on soon after it arrives (E16), and one-off large transfers.

Without them, money leaving soon after it arrives would almost prove a mule, and a large amount
would almost prove a scam. Only the early-action cases have them, so the M2 cases stay as they were.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from muleit.sim.actors import Actor, Own, Wake
from muleit.sim.events import Deposit, Event, Withdraw
from muleit.sim.payments import (
    HOUR,
    MINUTE,
    NOTE,
    SECOND,
    Channel,
    Outside,
    Payment,
    arrival_time,
    choose_channel,
    draw_time,
    new_id,
)
from muleit.sim.settings import Settings
from muleit.sim.world import Kind, World, draw_paise


@dataclass
class _Plan:
    """Money someone expects, and will pass on."""

    account: str
    received: int = 0
    waits_for_all: bool = False
    """A collector pays when the group has paid. Others start counting when the money arrives."""


class QuickMovers(Actor):
    """All of them together, because an actor may have many accounts."""

    def __init__(
        self,
        world: World,
        people: list[str],
        normal: list[Event],
        days: int,
        rng: np.random.Generator,
        settings: Settings,
    ) -> None:
        """`people` are the innocent people who may take part. `normal` is what everyone already
        does, which gives the salaries and who has paid whom."""
        super().__init__("quick movers", frozenset(people))
        self._people = people
        self._others = [a.name for a in world.accounts if a.kind is not Kind.SHOP]
        self._inside = [a.name for a in world.accounts]
        self._rng = rng
        self._settings = settings
        self._plans: dict[str, _Plan] = {}
        """By the ID of a payment that is expected, or of a reminder."""
        self.large: list[Payment] = []
        """The one-off large transfers. Whoever pays one needs the savings for it."""
        self.start: list[Event] = []
        """What to schedule before the case starts."""
        self._add_paydays(normal)
        self._add_large_transfers(normal, days)
        self._add_collections(days)

    @property
    def expected(self) -> frozenset[str]:
        """Payments that will be passed on. For checking the overlap; no rule ever sees this."""
        return frozenset(name for name in self._plans if not name.startswith("wake-"))

    def arrived(self, payment: Payment, now: int, own: Own) -> list[Event]:
        plan = self._plans.get(payment.event_id)
        if plan is None:
            return []
        plan.received += payment.amount
        return [] if plan.waits_for_all else [self._remind(plan, now)]

    def woke(self, wake: Wake, now: int, own: Own) -> list[Event]:
        plan = self._plans.pop(wake.event_id)
        account, rng, settings = own[plan.account], self._rng, self._settings
        total = min(
            round(plan.received * rng.uniform(*settings.pass_on_share)), max(account.balance, 0)
        )
        low, high = settings.pass_on_pieces
        weights = rng.uniform(0.5, 1.5, size=int(rng.integers(low, high + 1)))
        ends = [round(total * share) for share in np.cumsum(weights) / weights.sum()]
        events: list[Event] = []
        time, instant_left, cash_left = now + 1, account.instant_left, account.cash_left
        for amount in np.diff([0, *ends]).tolist():
            if amount < 1:
                continue
            event = self._pay(plan.account, amount, time, instant_left, cash_left)
            if isinstance(event, Withdraw) and not isinstance(event, Outside):
                cash_left -= event.amount
            elif event.channel is Channel.INSTANT:
                instant_left -= amount
            events.append(event)
            first, last = settings.seconds_between
            time += int(rng.integers(first * SECOND, last * SECOND + 1))
        return events

    def _pay(
        self, account: str, amount: int, time: int, instant_left: int, cash_left: int
    ) -> Payment | Withdraw:
        rng, settings = self._rng, self._settings
        outside, cash = settings.pass_on_outside_or_cash
        route, notes = rng.random(), amount // NOTE * NOTE
        name = new_id(rng)
        if outside <= route < outside + cash and 0 < notes <= cash_left:
            return Withdraw(time, name, account, notes)
        channel = choose_channel(rng, amount, instant_left, settings)
        if route < outside + cash:
            return Outside(time, name, account, amount, channel)
        dest = self._someone(self._inside, account)
        arrives = arrival_time(rng, channel, time, settings)
        return Payment(time, name, name, account, dest, amount, channel, arrives)

    def _someone(self, choices: list[str], other_than: str) -> str:
        choices = [name for name in choices if name != other_than]
        return choices[self._rng.integers(len(choices))]

    def _remind(self, plan: _Plan, now: int) -> Wake:
        middle, width = self._settings.pass_on_minutes
        wait = max(1, round(middle * MINUTE * self._rng.lognormal(0, width)))
        wake = Wake(now + wait, f"wake-{new_id(self._rng)}", self.name)
        self._plans[wake.event_id] = plan
        return wake

    def _send(self, time: int, source: str, dest: str, amount: int) -> Payment:
        limit = self._settings.instant_day_limit
        channel = choose_channel(self._rng, amount, limit, self._settings)
        arrives = arrival_time(self._rng, channel, time, self._settings)
        name = new_id(self._rng)
        return Payment(time, name, name, source, dest, amount, channel, arrives)

    def _add_paydays(self, normal: list[Event]) -> None:
        for event in normal:
            if (
                isinstance(event, Deposit)
                and event.account in self.accounts
                and self._rng.random() < self._settings.bills_on_payday
            ):
                plan = _Plan(event.account, received=event.amount)
                self._plans[event.event_id] = plan
                self.start.append(self._remind(plan, event.time))

    def _add_large_transfers(self, normal: list[Event], days: int) -> None:
        rng, settings = self._rng, self._settings
        paid = defaultdict(list)
        for event in normal:
            if isinstance(event, Payment) and event.dest in self.accounts:
                paid[event.source].append((event.time, event.dest))
        for day in range(days):
            for _ in range(rng.poisson(settings.large_transfers_a_day * len(self._people))):
                source = self._people[rng.integers(len(self._people))]
                time = draw_time(rng, day, settings)
                known = sorted({dest for when, dest in paid[source] if when < time})
                by_choice = rng.random() < settings.large_transfer_known_payee
                dest = self._someone(known if known and by_choice else self._people, source)
                payment = self._send(time, source, dest, draw_paise(rng, settings.scam_amount))
                self.large.append(payment)
                self.start.append(payment)
                if rng.random() < settings.large_transfer_passed_on:
                    self._plans[payment.event_id] = _Plan(dest)

    def _add_collections(self, days: int) -> None:
        rng, settings = self._rng, self._settings
        low, high = settings.collection_payers
        for collector in self._people:
            if rng.random() >= settings.collector_share:
                continue
            for day in range(days):
                if rng.random() >= settings.collections_a_day:
                    continue
                start, each = (
                    draw_time(rng, day, settings),
                    draw_paise(rng, settings.collection_payment),
                )
                others = [name for name in self._others if name != collector]
                group = rng.choice(len(others), int(rng.integers(low, high + 1)), replace=False)
                times = start + rng.integers(settings.collection_hours * HOUR, size=len(group))
                plan = _Plan(collector, waits_for_all=True)
                for member, time in zip(group, times.tolist(), strict=True):
                    payment = self._send(time, others[member], collector, each)
                    self._plans[payment.event_id] = plan
                    self.start.append(payment)
                self.start.append(self._remind(plan, int(times.max())))

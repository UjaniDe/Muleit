"""What everyone does on normal days, before any scam.

Each account decides everything from its own random numbers, before the week starts. So nothing that
happens to one account, such as a hold, can change what another one tries to do. A payment the
sender can't afford is refused by the ledger, as it would be in a bank.

Scam payments are built with the same functions, so nothing about how they are made can give them
away. Only what the criminal chooses to do can.
"""

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from muleit.sim.events import Deposit, Event, StartTransfer, Withdraw
from muleit.sim.settings import Settings, Spread
from muleit.sim.world import Kind, World, draw_paise

SECOND = 1_000_000  # event times are in microseconds
MINUTE = 60 * SECOND
HOUR = 60 * MINUTE
DAY = 24 * HOUR
NOTE = 10_000  # cash comes in whole Rs 100 notes


class Channel(Enum):
    INSTANT = "instant"
    BATCH = "batch"


@dataclass(frozen=True)
class Payment(StartTransfer):
    """A transfer that also knows how it travels and when it will arrive."""

    channel: Channel
    arrives: int


@dataclass(frozen=True)
class Outside(Withdraw):
    """A transfer to an account outside the 5 banks. It can't be followed further.

    A bill paid at another bank and a crypto exchange look the same from here.
    """

    channel: Channel


def payer_of(event: Event) -> str | None:
    """The account the money leaves, or None if none does."""
    if isinstance(event, StartTransfer):
        return event.source
    return event.account if isinstance(event, Withdraw) else None


def new_id(rng: np.random.Generator) -> str:
    """A random ID. Counting up would show which payments were added after the others."""
    return rng.bytes(8).hex()


def draw_time(rng: np.random.Generator, day: int, settings: Settings) -> int:
    """A moment on this day: mostly in waking hours, sometimes at night."""
    first, last = settings.waking_hours
    if rng.random() < settings.night_share:
        first, last = last, first + 24
    return day * DAY + int(rng.integers(first * HOUR, last * HOUR)) % DAY


def choose_channel(
    rng: np.random.Generator, amount: int, instant_left: int, settings: Settings
) -> Channel:
    by_choice = rng.random() < settings.batch_share
    return Channel.BATCH if by_choice or amount > instant_left else Channel.INSTANT


def arrival_time(rng: np.random.Generator, channel: Channel, sent: int, settings: Settings) -> int:
    if channel is Channel.INSTANT:
        low, high = settings.instant_seconds
        return sent + int(rng.integers(low * SECOND, high * SECOND + 1))
    every = settings.batch_every_minutes * MINUTE
    # A payment made exactly on the half hour has missed that batch.
    batch = (sent // every + 1) * every
    return batch + int(rng.integers(settings.batch_credit_minutes * MINUTE + 1))


def normal_events(
    world: World, rng: np.random.Generator, settings: Settings, days: int
) -> list[Event]:
    """Everything the accounts try to do by themselves, account by account.

    Asking for more days only adds to the end.
    """
    shops = [account.name for account in world.accounts if account.kind is Kind.SHOP]
    people = [account.name for account in world.accounts if account.kind is not Kind.SHOP]
    events: list[Event] = []
    for account, own_rng in zip(world.accounts, rng.spawn(len(world.accounts)), strict=True):
        customer = _Customer(account.name, account.kind is Kind.SHOP, shops, people, own_rng)
        for day in range(days):
            events += customer.live(day, settings)
    return events


class _Customer:
    def __init__(
        self,
        name: str,
        is_shop: bool,
        shops: list[str],
        people: list[str],
        rng: np.random.Generator,
    ) -> None:
        self.name = name
        self.is_shop = is_shop
        self.rng = rng
        self.shops = [shop for shop in shops if shop != name]
        self.people = [person for person in people if person != name]
        self.contacts: list[str] = []

    def live(self, day: int, settings: Settings) -> list[Event]:
        if not self.contacts:
            chosen = self.rng.choice(len(self.people), settings.contacts, replace=False)
            self.contacts = [self.people[n] for n in chosen]
        events = [*self._pay(day, settings), *self._withdraw(day, settings)]
        if not self.is_shop and self.rng.random() < settings.salary_chance_a_day:
            time = draw_time(self.rng, day, settings)
            amount = draw_paise(self.rng, settings.salary)
            events.append(Deposit(time, new_id(self.rng), self.name, amount))
        return events

    def _pay(self, day: int, settings: Settings) -> list[Event]:
        rate = settings.shop_payments_a_day if self.is_shop else settings.person_payments_a_day
        average, width = settings.shop_payment if self.is_shop else settings.person_payment
        # The average of a log-normal curve is above its middle by this much.
        size: Spread = (average / math.exp(width**2 / 2), width)
        instant_left = settings.instant_day_limit
        events: list[Event] = []
        for time in self._times(day, self.rng.poisson(rate), settings):
            amount = draw_paise(self.rng, size)
            channel = choose_channel(self.rng, amount, instant_left, settings)
            if channel is Channel.INSTANT:
                instant_left -= amount
            name = new_id(self.rng)
            if self.rng.random() < settings.outside_share:
                events.append(Outside(time, name, self.name, amount, channel))
                continue
            dest = self._choose_payee(settings)
            arrives = arrival_time(self.rng, channel, time, settings)
            events.append(Payment(time, name, name, self.name, dest, amount, channel, arrives))
        return events

    def _choose_payee(self, settings: Settings) -> str:
        if self.rng.random() < settings.paid_to_shops_share:
            choices = self.shops
        elif self.rng.random() < settings.stranger_share:
            choices = self.people
        else:
            choices = self.contacts
        return choices[self.rng.integers(len(choices))]

    def _withdraw(self, day: int, settings: Settings) -> list[Event]:
        cash_left = settings.cash_day_limit
        events: list[Event] = []
        for time in self._times(day, self.rng.poisson(settings.withdrawals_a_day), settings):
            notes = max(1, draw_paise(self.rng, settings.withdrawal) // NOTE)
            amount = min(notes * NOTE, cash_left)
            if amount:
                cash_left -= amount
                events.append(Withdraw(time, new_id(self.rng), self.name, amount))
        return events

    def _times(self, day: int, count: int, settings: Settings) -> list[int]:
        return sorted(draw_time(self.rng, day, settings) for _ in range(count))

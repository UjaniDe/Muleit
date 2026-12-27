"""Runs one case: takes events in order, applies them to the ledger, and keeps what happened."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from muleit.ledger import Ledger, LedgerError
from muleit.sim.actors import Actor, Own, OwnAccount, Wake
from muleit.sim.events import Event, EventQueue, PlaceHold, SettleTransfer, Withdraw
from muleit.sim.payments import DAY, Channel, Outside, Payment, payer_of
from muleit.sim.settings import Settings
from muleit.sim.world import World


@dataclass(frozen=True)
class LandedHold:
    """A hold the bank has carried out."""

    time: int
    account: str
    requested: int
    applied: int
    """Less than `requested` if some of the money had gone (E4)."""
    balance: int
    """What was in the account at that moment."""


class Simulation:
    def __init__(self, world: World, settings: Settings) -> None:
        self.now = 0
        self.banks = {account.name: account.bank for account in world.accounts}
        self.openings = {account.name: account.opening for account in world.accounts}
        self.ledger = Ledger()
        for account in world.accounts:
            self.ledger.open_account(account.name, account.opening)
        self.done: list[Event] = []
        """What was accepted, in order."""
        self.refused: list[Event] = []
        self.holds: dict[str, LandedHold] = {}
        """By request ID."""
        self.listeners: list[Callable[[Event, Simulation], None]] = []
        """Told about every accepted event, right after it. For the truth, never for a rule."""
        self._settings = settings
        self._queue = EventQueue()
        self._actors: dict[str, Actor] = {}
        self._owner: dict[str, Actor] = {}
        self._in_transit: dict[str, Payment] = {}
        self._instant_used: defaultdict[tuple[str, int], int] = defaultdict(int)
        self._cash_used: defaultdict[tuple[str, int], int] = defaultdict(int)

    def schedule(self, event: Event) -> None:
        self._queue.push(event)

    def add_actor(self, actor: Actor) -> None:
        if self._owner.keys() & actor.accounts:
            raise ValueError("An account can have only one actor.")
        self._actors[actor.name] = actor
        self._owner |= dict.fromkeys(actor.accounts, actor)

    @property
    def next_time(self) -> int | None:
        return self._queue.next_time

    def run_until(self, time: int) -> None:
        """Apply everything up to and including `time`."""
        while self._queue.next_time is not None and self._queue.next_time <= time:
            event = self._queue.pop()
            self.now = event.time
            for reaction in self._apply(event):
                self.schedule(reaction)
        self.now = max(self.now, time)

    def _apply(self, event: Event) -> list[Event]:
        """Returns what the actors do next."""
        if isinstance(event, Wake):
            actor = self._actors[event.actor]
            return actor.woke(event, event.time, self._seen_by(actor))
        payer = payer_of(event)
        actor = self._owner.get(payer) if payer else None
        held_before = self.ledger.held(event.account) if isinstance(event, PlaceHold) else 0
        try:
            self._check_limits(event)
            event.apply(self.ledger)
        except LedgerError:
            self.refused.append(event)
            return actor.refused(event, event.time, self._seen_by(actor)) if actor else []
        self.done.append(event)
        if isinstance(event, PlaceHold):
            self.holds[event.request_id] = LandedHold(
                time=event.time,
                account=event.account,
                requested=event.amount,
                applied=self.ledger.held(event.account) - held_before,
                balance=self.ledger.balance(event.account),
            )
        for listener in self.listeners:
            listener(event, self)
        if isinstance(event, Payment):
            self._in_transit[event.transfer_id] = event
            # Only a payment that was really made can arrive.
            arrival = SettleTransfer(event.arrives, f"{event.event_id}-arrives", event.transfer_id)
            more = actor.sent(event, event.time, self._seen_by(actor)) if actor else []
            return [arrival, *more]
        if isinstance(event, SettleTransfer) and event.transfer_id in self._in_transit:
            payment = self._in_transit.pop(event.transfer_id)
            if receiver := self._owner.get(payment.dest):
                return receiver.arrived(payment, event.time, self._seen_by(receiver))
        return []

    def _check_limits(self, event: Event) -> None:
        """The bank's daily limits, which count everything the account does."""
        if isinstance(event, Payment | Outside):
            if event.channel is not Channel.INSTANT:
                return
            used, limit = self._instant_used, self._settings.instant_day_limit
        elif isinstance(event, Withdraw):
            used, limit = self._cash_used, self._settings.cash_day_limit
        else:
            return
        account = payer_of(event)
        if used[account, event.time // DAY] + event.amount > limit:
            raise LedgerError("Over the daily limit.")
        if event.amount <= self.ledger.available(account):  # otherwise the ledger refuses it
            used[account, event.time // DAY] += event.amount

    def _seen_by(self, actor: Actor) -> Own:
        return _BankApp(actor.accounts, self._show)

    def _show(self, account: str) -> OwnAccount:
        today = self.now // DAY
        return OwnAccount(
            balance=self.ledger.balance(account),
            instant_left=self._settings.instant_day_limit - self._instant_used[account, today],
            cash_left=self._settings.cash_day_limit - self._cash_used[account, today],
        )


class _BankApp(dict[str, OwnAccount]):
    """An actor's own accounts, each looked up only when asked for. Some actors have hundreds."""

    def __init__(self, accounts: frozenset[str], show: Callable[[str], OwnAccount]) -> None:
        super().__init__()
        self._accounts = accounts
        self._show = show

    def __missing__(self, account: str) -> OwnAccount:
        if account not in self._accounts:
            raise KeyError(f"Not this actor's account: {account}")
        self[account] = self._show(account)
        return self[account]

"""Events and the queue that decides what happens first.

Order: time, then phase (settlement, hold, transfer), then event ID. No two events can tie, so the
same events always give the same result, whatever order they arrive in.
"""

import heapq
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import ClassVar

from muleit.ledger import Ledger, LedgerError


class Phase(IntEnum):
    """Which events go first when timestamps are equal. Lower goes first."""

    SETTLEMENT = 0
    HOLD = 1
    TRANSFER = 2


@dataclass(frozen=True)
class Event(ABC):
    """Something that happens at `time`, in whole microseconds."""

    phase: ClassVar[Phase]

    time: int
    event_id: str

    def __post_init__(self) -> None:
        # Two different instants can round to the same float, which would change the order.
        if type(self.time) is not int:
            raise TypeError("Event time must be a whole number of microseconds.")

    @property
    def order(self) -> tuple[int, Phase, str]:
        return self.time, self.phase, self.event_id

    @abstractmethod
    def apply(self, ledger: Ledger) -> None:
        """Make the change, or raise `LedgerError` if the ledger refuses it."""


@dataclass(frozen=True)
class Deposit(Event):
    # Money arriving from outside is a settlement: a hold at the same instant can reach it.
    phase = Phase.SETTLEMENT
    account: str
    amount: int

    def apply(self, ledger: Ledger) -> None:
        ledger.deposit(self.account, self.amount)


@dataclass(frozen=True)
class SettleTransfer(Event):
    phase = Phase.SETTLEMENT
    transfer_id: str

    def apply(self, ledger: Ledger) -> None:
        ledger.settle_transfer(self.transfer_id)


@dataclass(frozen=True)
class FailTransfer(Event):
    phase = Phase.SETTLEMENT
    transfer_id: str

    def apply(self, ledger: Ledger) -> None:
        ledger.fail_transfer(self.transfer_id)


@dataclass(frozen=True)
class PlaceHold(Event):
    phase = Phase.HOLD
    request_id: str
    account: str
    amount: int

    def apply(self, ledger: Ledger) -> None:
        ledger.place_hold(self.request_id, self.account, self.amount)


@dataclass(frozen=True)
class ReleaseHold(Event):
    phase = Phase.HOLD
    request_id: str
    amount: int

    def apply(self, ledger: Ledger) -> None:
        ledger.release_hold(self.request_id, self.amount)


@dataclass(frozen=True)
class StartTransfer(Event):
    phase = Phase.TRANSFER
    transfer_id: str
    source: str
    dest: str
    amount: int

    def apply(self, ledger: Ledger) -> None:
        ledger.start_transfer(self.transfer_id, self.source, self.dest, self.amount)


@dataclass(frozen=True)
class Withdraw(Event):
    phase = Phase.TRANSFER
    account: str
    amount: int

    def apply(self, ledger: Ledger) -> None:
        ledger.withdraw(self.account, self.amount)


class EventQueue:
    """Hands out events in order, each one once."""

    def __init__(self) -> None:
        self._heap: list[tuple[tuple[int, Phase, str], Event]] = []
        self._seen: dict[str, Event] = {}
        self._last: tuple[int, Phase, str] | None = None

    def __len__(self) -> int:
        return len(self._heap)

    @property
    def next_time(self) -> int | None:
        """When the next event happens, or None if there is none."""
        return self._heap[0][0][0] if self._heap else None

    def push(self, event: Event) -> bool:
        """Add an event. Returns False, changing nothing, if this exact event was already added.

        Raises `ValueError` if the ID belongs to a different event, or if the event should have
        come before one already handed out. For events that arrive late, use `replay`.
        """
        if event.event_id in self._seen:
            if self._seen[event.event_id] != event:
                raise ValueError(f"Event ID reused with different details: {event.event_id}")
            return False
        if self._last is not None and event.order < self._last:
            raise ValueError(f"Event is too late for this queue: {event.event_id}")
        self._seen[event.event_id] = event
        heapq.heappush(self._heap, (event.order, event))
        return True

    def pop(self) -> Event:
        """Remove and return the next event. Raises `IndexError` if there is none."""
        self._last, event = heapq.heappop(self._heap)
        return event


@dataclass(frozen=True)
class Replay:
    ledger: Ledger
    refused: tuple[str, ...]
    """IDs of events the ledger refused, in order."""


def replay(openings: Mapping[str, int], events: Iterable[Event]) -> Replay:
    """Build the ledger from scratch, so arrival order can't affect the result."""
    ledger = Ledger()
    for account, opening in openings.items():
        ledger.open_account(account, opening)
    queue = EventQueue()
    for event in events:
        queue.push(event)
    refused = []
    while queue:
        event = queue.pop()
        try:
            event.apply(ledger)
        except LedgerError:
            refused.append(event.event_id)
    return Replay(ledger, tuple(refused))

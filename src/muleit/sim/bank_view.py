"""What the payer's bank knows at the moment a customer asks to pay. If it isn't here, no early
rule or model can use it.

This is the early-action version of `Observation`. One bank sees its own customer's account and
nothing about the other side, and it sees it at once, because it is the one making the payment.
"""

from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

from muleit.sim.events import Deposit, Event, SettleTransfer, Withdraw
from muleit.sim.payments import MINUTE, Payment, payer_of
from muleit.sim.simulation import Simulation

LONGEST = 720
"""Minutes. Earlier money in and out isn't kept, except who was paid and when money last came."""


@dataclass(frozen=True)
class PaymentObservation:
    time: int
    payer: str
    amount: int
    payee: str | None
    """None if the money leaves the 5 banks, such as cash."""
    balance: int
    """Just before this payment."""
    mule_score: float
    """The payer's, from an imperfect model."""
    last_in: int | None
    """When money last came in. None if it never has."""
    paid_before: bool | None
    """None if there is no payee to know."""
    money_in: tuple[tuple[int, int], ...]
    """Time and amount, for the last 12 hours."""
    money_out: tuple[tuple[int, int], ...]


Listener = Callable[[PaymentObservation, Event], None]


class BankView:
    """Add it to `simulation.listeners`. It passes on each payment, with what its bank knew."""

    def __init__(self, scores: dict[str, float], tell: Listener) -> None:
        self._scores = scores
        self._tell = tell
        self._in: defaultdict[str, deque[tuple[int, int]]] = defaultdict(deque)
        self._out: defaultdict[str, deque[tuple[int, int]]] = defaultdict(deque)
        self._last_in: dict[str, int] = {}
        self._paid: defaultdict[str, set[str]] = defaultdict(set)
        self._on_the_way: dict[str, Payment] = {}

    def __call__(self, event: Event, simulation: Simulation) -> None:
        if payer := payer_of(event):
            self._ask(event, payer, simulation)
        elif isinstance(event, Deposit):
            self._arrive(event.account, event.time, event.amount)
        elif isinstance(event, SettleTransfer):
            payment = self._on_the_way.pop(event.transfer_id)
            self._arrive(payment.dest, event.time, payment.amount)

    def _arrive(self, account: str, time: int, amount: int) -> None:
        self._in[account].append((time, amount))
        self._last_in[account] = time

    def _ask(self, event: Payment | Withdraw, payer: str, simulation: Simulation) -> None:
        payee = None
        if isinstance(event, Payment):
            payee = event.dest
            self._on_the_way[event.transfer_id] = event
        for recent in (self._in[payer], self._out[payer]):
            while recent and recent[0][0] < event.time - LONGEST * MINUTE:
                recent.popleft()
        seen = PaymentObservation(
            time=event.time,
            payer=payer,
            amount=event.amount,
            payee=payee,
            # The ledger has already taken the payment out.
            balance=simulation.ledger.balance(payer) + event.amount,
            mule_score=self._scores[payer],
            last_in=self._last_in.get(payer),
            paid_before=None if payee is None else payee in self._paid[payer],
            money_in=tuple(self._in[payer]),
            money_out=tuple(self._out[payer]),
        )
        self._out[payer].append((event.time, event.amount))
        if payee:
            self._paid[payer].add(payee)
        self._tell(seen, event)

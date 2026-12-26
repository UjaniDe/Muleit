"""Everything a rule is allowed to know. If it isn't here, a rule can't use it.

Values are copied out one by one, so an observation has no way back to the world.
"""

from dataclasses import dataclass

from muleit.sim.events import Deposit, Event, Withdraw
from muleit.sim.payments import MINUTE, Channel, Outside, Payment
from muleit.sim.scam import Complaint
from muleit.sim.settings import Settings
from muleit.sim.simulation import Simulation


@dataclass(frozen=True)
class SeenPayment:
    payment_id: str
    time: int
    """When it was sent, not when it was reported."""
    source: str | None
    """None if the money came from outside the 5 banks, such as a salary."""
    dest: str | None
    """None if the money left them, such as cash. It can't be followed further."""
    source_bank: int | None
    dest_bank: int | None
    amount: int
    channel: Channel | None
    """None for salaries and cash."""


@dataclass(frozen=True)
class SeenComplaint:
    """What the caller said. It may be late, wrong, a repeat or false, and nothing here says so."""

    complaint_id: str
    time: int
    account: str
    """Whose money it was."""
    paid_to: str
    amount: int


@dataclass(frozen=True)
class SeenHold:
    """A hold this rule asked for."""

    request_id: str
    account: str
    requested: int
    asked: int
    """When it was asked for."""
    landed: int | None
    """When the bank did it. None while the bank is still working on it."""
    applied: int | None
    """Less than `requested` if some of the money had already gone."""


@dataclass(frozen=True)
class Observation:
    now: int
    payments: tuple[SeenPayment, ...]
    """Payments reported so far, oldest first. Refused payments are not reported."""
    complaints: tuple[SeenComplaint, ...]
    """Oldest first. The desk takes these itself, so there is no delay."""
    holds: tuple[SeenHold, ...] = ()
    """In the order asked. The bank answers as soon as a hold is in place."""
    requests_left: int = 0
    openings: tuple[tuple[str, int], ...] = ()
    """Each account's balance before the first reported payment. With the payments, this gives any
    later balance. Empty if the banks don't share balances."""


class Observer:
    """Keeps up with a running case, so that looking again only reads what is new."""

    def __init__(
        self, simulation: Simulation, settings: Settings, show_balances: bool = True
    ) -> None:
        self._simulation = simulation
        self._openings = tuple(simulation.openings.items()) if show_balances else ()
        self._delay = settings.reporting_delay_minutes * MINUTE
        self._payments: list[SeenPayment] = []
        self._complaints: list[SeenComplaint] = []
        self._next_payment = 0
        self._next_complaint = 0

    def look(
        self, now: int, holds: tuple[SeenHold, ...] = (), requests_left: int = 0
    ) -> Observation:
        """What the fraud desk knows at `now`. Banks report each payment after a delay."""
        if now > self._simulation.now:
            raise ValueError("The simulation has not run that far yet.")
        done = self._simulation.done
        while self._next_payment < len(done):
            event = done[self._next_payment]
            if event.time + self._delay > now:
                break
            if seen := _as_seen(event, self._simulation.banks):
                self._payments.append(seen)
            self._next_payment += 1
        while self._next_complaint < len(done) and done[self._next_complaint].time <= now:
            c = done[self._next_complaint]
            if isinstance(c, Complaint):
                self._complaints.append(
                    SeenComplaint(c.event_id, c.time, c.account, c.paid_to, c.amount)
                )
            self._next_complaint += 1
        return Observation(
            now,
            tuple(self._payments),
            tuple(self._complaints),
            holds,
            requests_left,
            self._openings,
        )

    @property
    def next_report(self) -> int | None:
        """When the next payment already made will be reported. None if there is none."""
        done = self._simulation.done
        for n in range(self._next_payment, len(done)):
            if isinstance(done[n], REPORTED):
                return done[n].time + self._delay
        return None


def observe(simulation: Simulation, now: int, settings: Settings) -> Observation:
    return Observer(simulation, settings).look(now)


REPORTED = Payment | Outside | Withdraw | Deposit


def _as_seen(event: Event, bank: dict[str, int]) -> SeenPayment | None:
    # Copied field by field: new kinds of event stay hidden until someone decides otherwise.
    match event:
        case Payment(source=source, dest=dest, amount=amount, channel=channel):
            pass
        case Outside(account=source, amount=amount, channel=channel):
            dest = None
        case Withdraw(account=source, amount=amount):
            dest = channel = None
        case Deposit(account=dest, amount=amount):
            source = channel = None
        case _:
            return None
    return SeenPayment(
        payment_id=event.event_id,
        time=event.time,
        source=source,
        dest=dest,
        source_bank=None if source is None else bank[source],
        dest_bank=None if dest is None else bank[dest],
        amount=amount,
        channel=channel,
    )

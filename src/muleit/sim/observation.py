"""Everything a rule is allowed to know. If it isn't here, a rule can't use it.

Values are copied out one by one, so an observation has no way back to the world. The rule's own
holds will be added when they are built.
"""

from dataclasses import dataclass

from muleit.sim.events import Deposit, Withdraw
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
class Observation:
    now: int
    payments: tuple[SeenPayment, ...]
    """Payments reported so far, oldest first. Refused payments are not reported."""
    complaints: tuple[SeenComplaint, ...]
    """Oldest first. The desk takes these itself, so there is no delay."""


def observe(simulation: Simulation, now: int, settings: Settings) -> Observation:
    """What the fraud desk knows at `now`. Banks report each payment after a delay."""
    if now > simulation.now:
        raise ValueError("The simulation has not run that far yet.")
    latest = now - settings.reporting_delay_minutes * MINUTE
    bank = simulation.banks
    seen = []
    for event in simulation.done:
        if event.time > latest:
            break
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
                continue
        seen.append(
            SeenPayment(
                payment_id=event.event_id,
                time=event.time,
                source=source,
                dest=dest,
                source_bank=None if source is None else bank[source],
                dest_bank=None if dest is None else bank[dest],
                amount=amount,
                channel=channel,
            )
        )
    complaints = tuple(
        SeenComplaint(c.event_id, c.time, c.account, c.paid_to, c.amount)
        for c in simulation.done
        if isinstance(c, Complaint) and c.time <= now
    )
    return Observation(now, tuple(seen), complaints)

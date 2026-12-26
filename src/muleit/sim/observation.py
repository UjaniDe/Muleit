"""Everything a rule is allowed to know. If it isn't here, a rule can't use it.

Values are copied out one by one, so an observation has no way back to the world. Complaints and the
rule's own holds will be added when they are built.
"""

from dataclasses import dataclass

from muleit.sim.events import Deposit, Withdraw
from muleit.sim.payments import MINUTE, Channel, Payment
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
    """None for money coming in from outside, or leaving."""


@dataclass(frozen=True)
class Observation:
    now: int
    payments: tuple[SeenPayment, ...]
    """Payments reported so far, oldest first. Refused payments are not reported."""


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
    return Observation(now, tuple(seen))

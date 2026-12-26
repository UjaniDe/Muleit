"""People who react to what happens, such as a victim or a criminal.

They are told only about their own accounts. Everyone else follows a list made before the case.
"""

from dataclasses import dataclass

from muleit.ledger import Ledger
from muleit.sim.events import Event, Phase
from muleit.sim.payments import Payment


@dataclass(frozen=True)
class OwnAccount:
    """What the owner sees in the bank's app. It never shows a hold."""

    balance: int
    """Includes held money, so the owner can't tell that any of it is blocked."""
    instant_left: int
    """What today's instant transfer limit still allows."""
    cash_left: int


Own = dict[str, OwnAccount]


@dataclass(frozen=True)
class Wake(Event):
    """An actor's own reminder to do something. Moves no money and is never reported."""

    phase = Phase.TRANSFER
    actor: str

    def apply(self, ledger: Ledger) -> None:
        pass


class Actor:
    """Each method returns new events, all later than `now`. By default, an actor does nothing."""

    def __init__(self, name: str, accounts: frozenset[str]) -> None:
        self.name = name
        self.accounts = accounts

    def woke(self, wake: Wake, now: int, own: Own) -> list[Event]:
        """A reminder this actor set earlier."""
        return []

    def sent(self, payment: Payment, now: int, own: Own) -> list[Event]:
        """A transfer out of one of the actor's accounts was accepted."""
        return []

    def arrived(self, payment: Payment, now: int, own: Own) -> list[Event]:
        """A transfer reached one of the actor's accounts."""
        return []

    def refused(self, event: Event, now: int, own: Own) -> list[Event]:
        """Something one of the actor's accounts tried has failed. No reason is given."""
        return []

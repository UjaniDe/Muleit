"""Where the stolen money really is at every moment. For scoring and the oracle, never a rule."""

from collections import Counter

from muleit.ledger.tracing import StolenTotals, Tracer
from muleit.ledger.trail import MoneyTrail
from muleit.sim.events import Deposit, Event, PlaceHold, SettleTransfer, Withdraw
from muleit.sim.payments import Payment
from muleit.sim.scam import Victim
from muleit.sim.simulation import Simulation


class Truth:
    """Add it to `simulation.listeners` before the scam happens."""

    def __init__(self, victim: Victim, tracer: Tracer) -> None:
        self._victim = victim
        self._trail = MoneyTrail(tracer)
        self._payments: dict[str, Payment] = {}
        self.last_arrival: dict[str, int] = {}
        """When stolen money last reached each account."""
        self._stolen_part: dict[str, int] = {}
        self.on_the_way: Counter[str] = Counter()
        """Stolen money that has been sent to each account but has not arrived."""
        self.touched: list[tuple[int, str]] = []
        """Each time anything happened in an account the stolen money may have reached."""

    @property
    def accounts(self) -> set[str]:
        """Every account the stolen money may have reached."""
        return self._trail.accounts

    def stolen(self, account: str) -> int:
        """Held or not."""
        return sum(self._trail.stolen(account).values())

    def held_stolen(self, account: str) -> int:
        return sum(self._trail.held_stolen(account).values())

    def totals(self) -> StolenTotals:
        return self._trail.totals()

    def __call__(self, event: Event, simulation: Simulation) -> None:
        account = None
        match event:
            case Payment(source=account):
                self._pay(event, simulation)
            case SettleTransfer():
                if payment := self._payments.pop(event.transfer_id, None):
                    account = payment.dest
                    before = self.stolen(account)
                    self._trail.arrive(payment.transfer_id, account, payment.amount)
                    self.on_the_way[account] -= self._stolen_part.pop(payment.transfer_id, 0)
                    if self.stolen(account) > before:
                        self.last_arrival[account] = event.time
            case Withdraw(account=account):
                self._trail.leave(event.account, event.amount)
            case Deposit(account=account):
                self._trail.come_in(event.account, event.amount)
            case PlaceHold(account=account):
                self._trail.hold(event.account, simulation.holds[event.request_id].applied)
        if account in self._trail.accounts:
            self.touched.append((event.time, account))

    def _pay(self, payment: Payment, simulation: Simulation) -> None:
        def balance_of(account: str) -> tuple[int, int]:
            # The ledger has already taken the payment out of the source.
            paid = payment.amount if account == payment.source else 0
            return simulation.ledger.balance(account) + paid, simulation.ledger.held(account)

        scam = self._victim.payment
        claim = "scam" if scam and payment.event_id == scam.event_id else None
        self._payments[payment.transfer_id] = payment
        before = self._trail.totals().in_transit
        self._trail.pay(
            payment.transfer_id, payment.source, payment.dest, payment.amount, balance_of, claim
        )
        if part := self._trail.totals().in_transit - before:
            self._stolen_part[payment.transfer_id] = part
            self.on_the_way[payment.dest] += part

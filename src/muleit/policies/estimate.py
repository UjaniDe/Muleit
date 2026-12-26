"""Where a rule thinks the stolen money is, worked out only from what it has been told.

Three things are missing from the reports, so they are filled in the simplest way:

- Opening balances. If an account pays out more than we saw arrive, the rest was there already.
- When a payment arrives. Money is treated as arriving when it is sent.
- Which payment a complaint is about, if the details don't match exactly.
"""

from collections import defaultdict
from collections.abc import Callable, Mapping

from muleit.ledger.tracing import Tracer
from muleit.ledger.trail import MoneyTrail
from muleit.sim.observation import Observation, SeenComplaint, SeenHold, SeenPayment


class MoneyEstimate:
    def __init__(
        self, new_tracer: Callable[[], Tracer], openings: Mapping[str, int] | None = None
    ) -> None:
        """`openings` are the balances before the first report, if someone knows them. No rule in
        the main comparison does."""
        self._new_tracer = new_tracer
        self._openings = openings or {}
        self._sent: defaultdict[str, list[SeenPayment]] = defaultdict(list)
        self._sorted_payments = 0
        self._claimed: set[str] = set()
        self._start_again()

    def _start_again(self) -> None:
        self._trail = MoneyTrail(self._new_tracer())
        self._balance: defaultdict[str, int] = defaultdict(int, self._openings)
        self._held: defaultdict[str, int] = defaultdict(int)
        self._followed = 0
        self._counted: set[str] = set()

    @property
    def accounts(self) -> list[str]:
        return sorted(self._trail.accounts)

    def stolen(self, account: str) -> int:
        return sum(self._trail.stolen(account).values())

    def not_held(self, account: str) -> int:
        """The part of `stolen` that no counted hold covers."""
        return self.stolen(account) - sum(self._trail.held_stolen(account).values())

    def balance(self, account: str) -> int:
        return self._balance[account]

    def has_counted(self, hold: SeenHold) -> bool:
        """False until the reports have caught up with the moment the bank placed it."""
        return hold.request_id in self._counted

    def update(self, observation: Observation) -> None:
        for payment in observation.payments[self._sorted_payments :]:
            if payment.source and payment.dest:
                self._sent[payment.source].append(payment)
        self._sorted_payments = len(observation.payments)
        found = {self._find(complaint) for complaint in observation.complaints} - {None}
        if not found <= self._claimed:
            # The money has moved since, so follow it again from the beginning.
            self._claimed |= found
            self._start_again()
        landed = sorted(
            (h for h in observation.holds if h.landed is not None and not self.has_counted(h)),
            key=lambda hold: hold.landed,
        )
        for payment in observation.payments[self._followed :]:
            while landed and landed[0].landed <= payment.time:
                self._count_hold(landed.pop(0))
            self._follow(payment)
        self._followed = len(observation.payments)

    def _find(self, complaint: SeenComplaint) -> str | None:
        """The payment a complaint is most likely about, or None. The latest wins a tie."""
        sent = [p for p in self._sent[complaint.account] if p.time <= complaint.time]
        same_amount = [p for p in sent if p.amount == complaint.amount]
        same_dest = [p for p in sent if p.dest == complaint.paid_to]
        if exact := [p for p in same_amount if p.dest == complaint.paid_to]:
            return exact[-1].payment_id
        if same_dest:
            closest = min(same_dest[::-1], key=lambda p: abs(p.amount - complaint.amount))
            return closest.payment_id
        return same_amount[-1].payment_id if same_amount else None

    def _follow(self, payment: SeenPayment) -> None:
        source, dest, amount = payment.source, payment.dest, payment.amount
        if source:
            self._make_sure_of(source, amount)
        if source and dest:
            claim = payment.payment_id if payment.payment_id in self._claimed else None
            self._trail.pay(payment.payment_id, source, dest, amount, self._before, claim)
            self._trail.arrive(payment.payment_id, dest, amount)
        elif source:
            self._trail.leave(source, amount)
        else:
            self._trail.come_in(dest, amount)
        if source:
            self._balance[source] -= amount
        if dest:
            self._balance[dest] += amount

    def _count_hold(self, hold: SeenHold) -> None:
        self._counted.add(hold.request_id)
        account = hold.account
        self._make_sure_of(account, hold.applied)
        self._trail.hold(account, hold.applied)
        self._held[account] += hold.applied
        extra = self._balance[account] - self._held[account]
        if hold.applied < hold.requested and extra:
            # The bank took all there was, so anything else we believed was there had gone.
            self._trail.leave(account, extra)
            self._balance[account] -= extra

    def _make_sure_of(self, account: str, amount: int) -> None:
        """If the account must have had more money than we knew of, add it as clean money."""
        missing = amount - (self._balance[account] - self._held[account])
        if missing > 0:
            self._trail.come_in(account, missing)
            self._balance[account] += missing

    def _before(self, account: str) -> tuple[int, int]:
        return self._balance[account], self._held[account]

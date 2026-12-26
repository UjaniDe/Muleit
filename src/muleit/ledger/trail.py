"""Follows stolen money without following everyone.

A tracer needs every payment of every account it knows. Until stolen money reaches an account, all
of its money is clean, so there is nothing to learn from following it. A trail opens an account in
the tracer only when stolen money is about to arrive, with the balance it has at that moment. The
answer is the same as following everything, which a test checks.
"""

from collections.abc import Callable

from muleit.ledger.tracing import StolenTotals, Tracer

BalanceOf = Callable[[str], tuple[int, int]]
"""An account's balance, and how much of it is held, just before the payment."""


class MoneyTrail:
    def __init__(self, tracer: Tracer) -> None:
        self._tracer = tracer
        self._known: set[str] = set()
        self._on_the_way: set[str] = set()

    @property
    def accounts(self) -> set[str]:
        """Every account the money has been sent to or from. Some may have none left."""
        return self._known

    def pay(
        self,
        transfer_id: str,
        source: str,
        dest: str,
        amount: int,
        balance_of: BalanceOf,
        claim: str | None = None,
    ) -> None:
        if claim is None and not self.stolen(source):
            self.leave(source, amount)  # clean money, which `arrive` treats as a deposit
            return
        for account in (source, dest):
            if account not in self._known:
                balance, held = balance_of(account)
                self._tracer.open_account(account, balance)
                self._known.add(account)
                if held:
                    self._tracer.hold(account, held)
        self._tracer.start_transfer(transfer_id, source, dest, amount, claim)
        self._on_the_way.add(transfer_id)

    def arrive(self, transfer_id: str, dest: str, amount: int) -> None:
        if transfer_id in self._on_the_way:
            self._on_the_way.remove(transfer_id)
            self._tracer.settle_transfer(transfer_id)
        else:
            self.come_in(dest, amount)

    def come_in(self, account: str, amount: int) -> None:
        """Clean money arrives."""
        if account in self._known:
            self._tracer.deposit(account, amount)

    def leave(self, account: str, amount: int) -> None:
        """Money leaves the system, or goes on to another account without any stolen money in it."""
        if account in self._known:
            self._tracer.withdraw(account, amount)

    def hold(self, account: str, applied: int) -> None:
        if account in self._known and applied:
            self._tracer.hold(account, applied)

    def stolen(self, account: str) -> dict[str, int]:
        return self._tracer.stolen(account) if account in self._known else {}

    def held_stolen(self, account: str) -> dict[str, int]:
        return self._tracer.held_stolen(account) if account in self._known else {}

    def totals(self) -> StolenTotals:
        return self._tracer.totals()

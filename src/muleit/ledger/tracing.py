"""Tracing: how much of each balance is stolen, and whose money it was.

Money is interchangeable, so "which rupee was stolen" is a choice. There are two methods:

- Proportional: if 30% of an account is stolen, 30% of each payment out of it is.
- First in, first out: the money that arrived first leaves first.

A tracer doesn't move money. It is told about each change after the ledger accepts it, in the same
order. If a complaint arrives after the money has moved on, build a new tracer and replay the
payments, this time with the claim.

Rules for both methods:

- Amounts are `int` paise, checked as the ledger checks them: `TypeError` for anything else,
  including `bool`, and `ValueError` for zero or less. An opening balance may be zero.
- Unknown accounts or transfers, reused IDs, and amounts larger than the money there raise
  `LedgerError`. A call that raises changes nothing.
- Every paisa is counted once. Stolen money is always in an account, in transit, gone or returned.
- Held money can't be paid out. Payments and withdrawals use only the money that isn't held.
"""

from collections.abc import Mapping
from dataclasses import dataclass

CLEAN = ""  # the key in `split` for money nobody has claimed


@dataclass(frozen=True)
class StolenTotals:
    """All stolen money, in paise: accounts + in_transit + left + returned == amount claimed."""

    accounts: int
    in_transit: int
    left: int
    """Withdrawn, so it can't be traced further."""
    returned: int
    """Back in the account it was first taken from."""


def split(amount: int, parts: Mapping[str, int]) -> dict[str, int]:
    """Divide `amount` between `parts` in proportion to their size, exact to the paisa.

    Round every share down first. Then give the paise left over, one each, to the shares that lost
    the most by rounding. Ties go to the key that comes first as text.

    Returns every key, including those that get 0. The shares add up to `amount`, and no share is
    larger than its part. Raises `ValueError` if `amount` is below zero or more than all the parts.
    """
    raise NotImplementedError


class Tracer:
    """What both methods share. Use one of the two classes below."""

    def open_account(self, account: str, opening: int) -> None:
        """Add an account. Its opening balance is clean, and is its oldest money."""
        raise NotImplementedError

    def deposit(self, account: str, amount: int) -> None:
        """Clean money arrives from outside the system."""
        raise NotImplementedError

    def withdraw(self, account: str, amount: int) -> None:
        """Money leaves the system. Its stolen part counts as `left`."""
        raise NotImplementedError

    def start_transfer(
        self, transfer_id: str, source: str, dest: str, amount: int, claim: str | None = None
    ) -> None:
        """Take money from `source` and put it in transit.

        With a `claim`, a victim says this payment was stolen. The clean money in it then counts as
        stolen under that claim. Money already stolen keeps its older claim, so nothing is counted
        twice. One claim can cover several payments, but only from the same account.
        """
        raise NotImplementedError

    def settle_transfer(self, transfer_id: str) -> None:
        """Deliver the money in transit. It becomes the newest money in the account.

        Stolen money that reaches the account it was claimed from is a refund: it is clean again
        and counts as `returned`.
        """
        raise NotImplementedError

    def fail_transfer(self, transfer_id: str) -> None:
        """Undo a transfer. The money goes back as it was, in the same place in the order.

        If the payment had a claim, that money was never stolen after all, so it is clean again and
        is no longer counted anywhere in `totals`.
        """
        raise NotImplementedError

    def hold(self, account: str, amount: int) -> None:
        """The bank blocks this much, the `applied` part of the ledger's `HoldResult`.

        Stolen money is held first, then clean money. Proportional: claims share the hold by size.
        First in, first out: the oldest money is held first.
        """
        raise NotImplementedError

    def release(self, account: str, amount: int) -> None:
        """Unblock this much of the held money, clean money first.

        Then proportional: claims share the release by size. First in, first out: the newest money
        is released first. Released money keeps its place in the order.
        """
        raise NotImplementedError

    def stolen(self, account: str) -> dict[str, int]:
        """Stolen money in the account by claim, held or not. Claims with nothing are left out."""
        raise NotImplementedError

    def held_stolen(self, account: str) -> dict[str, int]:
        """The held part of `stolen`. Claims with nothing are left out."""
        raise NotImplementedError

    def totals(self) -> StolenTotals:
        """Where all the stolen money is now."""
        raise NotImplementedError


class ProportionalTracer(Tracer):
    """Every payment carries the same mix as the money it comes from, divided with `split`."""


class FirstInFirstOutTracer(Tracer):
    """Every payment takes the oldest money first, and its parts arrive in that order."""

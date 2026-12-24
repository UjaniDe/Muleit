"""The ledger: who has how much money, and how much of it is held.

Rules that apply to every method:

- Amounts are `int` paise. Anything else, including `bool`, raises `TypeError`.
- Amounts must be above zero, except an opening balance, which may be zero. Otherwise `ValueError`.
- Unknown accounts or IDs, and IDs reused where that isn't allowed, raise `LedgerError`.
- A call that raises leaves the ledger exactly as it was.
"""

from dataclasses import dataclass


class LedgerError(Exception):
    """The request doesn't fit the ledger's current state."""


class InsufficientFunds(LedgerError):
    """The account's available balance is too small."""


@dataclass(frozen=True)
class HoldResult:
    """`applied + shortfall` equals the amount requested."""

    applied: int
    shortfall: int


@dataclass(frozen=True)
class Totals:
    """Conservation rule: `accounts + in_transit + left == start + added`."""

    accounts: int
    in_transit: int
    left: int
    start: int
    added: int


class Ledger:
    def __init__(self) -> None:
        raise NotImplementedError

    def open_account(self, account: str, opening: int) -> None:
        """Add an account. Its opening balance counts towards `Totals.start`."""
        raise NotImplementedError

    def deposit(self, account: str, amount: int) -> None:
        """Bring in money from outside the system. Counts towards `Totals.added`."""
        raise NotImplementedError

    def withdraw(self, account: str, amount: int) -> None:
        """Send available money out of the system. Counts towards `Totals.left`."""
        raise NotImplementedError

    def start_transfer(self, transfer_id: str, source: str, dest: str, amount: int) -> None:
        """Take available money from `source` and put it in transit.

        Both accounts must exist. A transfer ID can never be used twice.
        """
        raise NotImplementedError

    def settle_transfer(self, transfer_id: str) -> None:
        """Deliver money in transit to its destination. Works once per transfer."""
        raise NotImplementedError

    def fail_transfer(self, transfer_id: str) -> None:
        """Return money in transit to its source. Works once per transfer."""
        raise NotImplementedError

    def place_hold(self, request_id: str, account: str, amount: int) -> HoldResult:
        """Hold up to `amount`, limited to what is available now.

        Repeating a request with the same details changes nothing and returns the first result.
        Reusing its ID with different details raises `LedgerError`.
        """
        raise NotImplementedError

    def release_hold(self, request_id: str, amount: int) -> None:
        """Release part or all of one hold, never more than remains of it."""
        raise NotImplementedError

    def balance(self, account: str) -> int:
        """All money in the account, including held money."""
        raise NotImplementedError

    def held(self, account: str) -> int:
        """The part of the balance that can't be spent."""
        raise NotImplementedError

    def available(self, account: str) -> int:
        """`balance - held`."""
        raise NotImplementedError

    def totals(self) -> Totals:
        """System-wide sums, used to check that no money appears or vanishes."""
        raise NotImplementedError

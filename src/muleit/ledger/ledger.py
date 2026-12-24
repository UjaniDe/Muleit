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
    """Applied amount plus shortfall equals the requested amount."""

    applied: int
    shortfall: int


@dataclass(frozen=True)
class Totals:
    """Conservation: accounts + in_transit + left == start + added."""

    accounts: int
    in_transit: int
    left: int
    start: int
    added: int


@dataclass
class _Hold:
    account: str
    requested: int
    applied: int
    remaining: int


@dataclass
class _Transfer:
    source: str
    dest: str
    amount: int
    status: str = "pending"


class Ledger:
    def __init__(self) -> None:
        self._accounts: dict[str, int] = {}
        self._holds: dict[str, _Hold] = {}
        self._transfers: dict[str, _Transfer] = {}

        self._start = 0
        self._added = 0
        self._left = 0

    @staticmethod
    def _validate_amount(amount: int, *, allow_zero: bool = False) -> None:
        if type(amount) is not int:
            raise TypeError("Amount must be an integer number of paise.")

        if amount < 0 or (amount == 0 and not allow_zero):
            raise ValueError("Amount must be positive.")

    def _require_account(self, account: str) -> None:
        if account not in self._accounts:
            raise LedgerError(f"Unknown account: {account}")

    def open_account(self, account: str, opening: int) -> None:
        """Add an account. Its opening balance counts towards `Totals.start`."""
        self._validate_amount(opening, allow_zero=True)

        if account in self._accounts:
            raise LedgerError(f"Account already exists: {account}")

        self._accounts[account] = opening
        self._start += opening

    def deposit(self, account: str, amount: int) -> None:
        """Bring in money from outside the system. Counts towards `Totals.added`."""
        self._validate_amount(amount)
        self._require_account(account)

        self._accounts[account] += amount
        self._added += amount

    def withdraw(self, account: str, amount: int) -> None:
        """Send available money out of the system. Counts towards `Totals.left`."""
        self._validate_amount(amount)
        self._require_account(account)

        if amount > self.available(account):
            raise InsufficientFunds("Insufficient available balance.")

        self._accounts[account] -= amount
        self._left += amount

    def start_transfer(
        self,
        transfer_id: str,
        source: str,
        dest: str,
        amount: int,
    ) -> None:
        """Take available money from `source` and put it in transit.

        Both accounts must exist. A transfer ID can never be used twice.
        """
        self._validate_amount(amount)

        if transfer_id in self._transfers:
            raise LedgerError(f"Transfer ID already used: {transfer_id}")

        self._require_account(source)
        self._require_account(dest)

        if amount > self.available(source):
            raise InsufficientFunds("Insufficient available balance.")

        self._accounts[source] -= amount

        self._transfers[transfer_id] = _Transfer(
            source=source,
            dest=dest,
            amount=amount,
        )

    def settle_transfer(self, transfer_id: str) -> None:
        """Deliver money in transit to its destination. Works once per transfer."""
        if transfer_id not in self._transfers:
            raise LedgerError(f"Unknown transfer: {transfer_id}")

        transfer = self._transfers[transfer_id]

        if transfer.status != "pending":
            raise LedgerError("Transfer has already been completed.")

        self._accounts[transfer.dest] += transfer.amount
        transfer.status = "settled"

    def fail_transfer(self, transfer_id: str) -> None:
        """Return money in transit to its source. Works once per transfer."""
        if transfer_id not in self._transfers:
            raise LedgerError(f"Unknown transfer: {transfer_id}")

        transfer = self._transfers[transfer_id]

        if transfer.status != "pending":
            raise LedgerError("Transfer has already been completed.")

        self._accounts[transfer.source] += transfer.amount
        transfer.status = "failed"

    def place_hold(
        self,
        request_id: str,
        account: str,
        amount: int,
    ) -> HoldResult:
        """Hold up to `amount`, limited to what is available now.

        Repeating a request with the same details changes nothing and returns the first result.
        Reusing its ID with different details raises `LedgerError`.
        """
        self._validate_amount(amount)

        if request_id in self._holds:
            existing = self._holds[request_id]

            if existing.account != account or existing.requested != amount:
                raise LedgerError("Hold request ID reused with different details.")

            return HoldResult(
                applied=existing.applied,
                shortfall=existing.requested - existing.applied,
            )

        self._require_account(account)

        applied = min(amount, self.available(account))
        shortfall = amount - applied

        self._holds[request_id] = _Hold(
            account=account,
            requested=amount,
            applied=applied,
            remaining=applied,
        )

        return HoldResult(
            applied=applied,
            shortfall=shortfall,
        )

    def release_hold(self, request_id: str, amount: int) -> None:
        """Release part or all of one hold, never more than remains of it."""
        self._validate_amount(amount)

        if request_id not in self._holds:
            raise LedgerError(f"Unknown hold request: {request_id}")

        hold = self._holds[request_id]

        if amount > hold.remaining:
            raise LedgerError("Cannot release more than the remaining hold.")

        hold.remaining -= amount

    def balance(self, account: str) -> int:
        """All money in the account, including held money."""
        self._require_account(account)
        return self._accounts[account]

    def held(self, account: str) -> int:
        """The part of the balance that can't be spent."""
        self._require_account(account)

        return sum(
            hold.remaining
            for hold in self._holds.values()
            if hold.account == account
        )

    def available(self, account: str) -> int:
        """`balance - held`."""
        return self.balance(account) - self.held(account)

    def totals(self) -> Totals:
        """System-wide sums, used to check that no money appears or vanishes."""
        accounts_total = sum(self._accounts.values())

        transit_total = sum(
            transfer.amount
            for transfer in self._transfers.values()
            if transfer.status == "pending"
        )

        return Totals(
            accounts=accounts_total,
            in_transit=transit_total,
            left=self._left,
            start=self._start,
            added=self._added,
        )

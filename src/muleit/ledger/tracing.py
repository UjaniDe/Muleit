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

from muleit.ledger.ledger import InsufficientFunds, Ledger, LedgerError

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
    total = sum(parts.values())
    if not 0 <= amount <= total:
        raise ValueError("The amount must be between zero and the sum of the parts.")
    if total == 0:
        return dict.fromkeys(parts, 0)

    shares = {key: amount * part // total for key, part in parts.items()}
    spare = amount - sum(shares.values())
    # The remainder says how much each share lost by rounding down.
    most_lost_first = sorted(parts, key=lambda key: (-(amount * parts[key] % total), key))
    for key in most_lost_first[:spare]:
        shares[key] += 1
    return shares


@dataclass
class _Lot:
    """Money in one account with the same place in the order and the same claim."""

    order: int
    claim: str
    free: int = 0
    held: int = 0


@dataclass(frozen=True)
class _Piece:
    """Part of a payment in transit. It remembers what it was, in case the payment fails."""

    order: int
    old_claim: str
    claim: str
    amount: int


@dataclass(frozen=True)
class _Transfer:
    source: str
    dest: str
    pieces: list[_Piece]


class Tracer:
    """What both methods share. Use one of the two classes below.

    Each account is a list of lots, oldest first. The methods differ in only two ways: where new
    money goes in the list (`_next_order`), and which lots an amount is taken from (`_choose`).
    """

    def __init__(self) -> None:
        self._accounts: dict[str, list[_Lot]] = {}
        self._pending: dict[str, _Transfer] = {}
        self._used_ids: set[str] = set()
        self._victims: dict[str, str] = {}  # the account each claim was taken from
        self._left = 0
        self._returned = 0

    def _next_order(self) -> int:
        """The place in the order for money that has just arrived."""
        raise NotImplementedError

    def _choose(self, amount: int, sizes: list[int], claims: list[str]) -> list[int]:
        """How much of `amount` to take from each lot. `sizes` is what each one can give."""
        raise NotImplementedError

    def _lots(self, account: str) -> list[_Lot]:
        if account not in self._accounts:
            raise LedgerError(f"Unknown account: {account}")
        return self._accounts[account]

    def _add(self, account: str, order: int, claim: str, amount: int) -> None:
        lots = self._accounts[account]
        for lot in lots:
            if (lot.order, lot.claim) == (order, claim):
                lot.free += amount
                return
        lots.append(_Lot(order, claim, free=amount))
        lots.sort(key=lambda lot: lot.order)

    def _spend(self, account: str, amount: int) -> list[_Lot]:
        """Take money that isn't held out of an account. Returns what was taken, oldest first."""
        lots = self._lots(account)
        if amount > sum(lot.free for lot in lots):
            raise InsufficientFunds("Insufficient available balance.")
        chosen = self._choose(amount, [lot.free for lot in lots], [lot.claim for lot in lots])
        taken = []
        for lot, part in zip(lots, chosen, strict=True):
            if part:
                lot.free -= part
                taken.append(_Lot(lot.order, lot.claim, free=part))
        self._accounts[account] = [lot for lot in lots if lot.free or lot.held]
        return taken

    def _finish(self, transfer_id: str) -> _Transfer:
        if transfer_id not in self._pending:
            raise LedgerError(f"Not a transfer in transit: {transfer_id}")
        return self._pending.pop(transfer_id)

    def _by_claim(self, account: str, *, only_held: bool) -> dict[str, int]:
        found: dict[str, int] = {}
        for lot in self._lots(account):
            amount = lot.held if only_held else lot.free + lot.held
            if lot.claim != CLEAN and amount:
                found[lot.claim] = found.get(lot.claim, 0) + amount
        return found

    def open_account(self, account: str, opening: int) -> None:
        """Add an account. Its opening balance is clean, and is its oldest money."""
        Ledger._validate_amount(opening, allow_zero=True)
        if account in self._accounts:
            raise LedgerError(f"Account already exists: {account}")
        self._accounts[account] = []
        if opening:
            self._add(account, self._next_order(), CLEAN, opening)

    def deposit(self, account: str, amount: int) -> None:
        """Clean money arrives from outside the system."""
        Ledger._validate_amount(amount)
        self._lots(account)
        self._add(account, self._next_order(), CLEAN, amount)

    def withdraw(self, account: str, amount: int) -> None:
        """Money leaves the system. Its stolen part counts as `left`."""
        Ledger._validate_amount(amount)
        taken = self._spend(account, amount)
        self._left += sum(lot.free for lot in taken if lot.claim != CLEAN)

    def start_transfer(
        self, transfer_id: str, source: str, dest: str, amount: int, claim: str | None = None
    ) -> None:
        """Take money from `source` and put it in transit.

        With a `claim`, a victim says this payment was stolen. The clean money in it then counts as
        stolen under that claim. Money already stolen keeps its older claim, so nothing is counted
        twice. One claim can cover several payments, but only from the same account.
        """
        Ledger._validate_amount(amount)
        if transfer_id in self._used_ids:
            raise LedgerError(f"Transfer ID already used: {transfer_id}")
        self._lots(source)
        self._lots(dest)
        if claim == CLEAN:
            raise LedgerError("A claim needs a name.")
        if claim is not None and self._victims.get(claim, source) != source:
            raise LedgerError(f"Claim {claim} is about another account.")

        taken = self._spend(source, amount)  # nothing has changed if this raises
        pieces = [
            _Piece(lot.order, lot.claim, lot.claim or claim or CLEAN, lot.free) for lot in taken
        ]
        if claim is not None:
            self._victims[claim] = source
        self._used_ids.add(transfer_id)
        self._pending[transfer_id] = _Transfer(source, dest, pieces)

    def settle_transfer(self, transfer_id: str) -> None:
        """Deliver the money in transit. It becomes the newest money in the account.

        Stolen money that reaches the account it was claimed from is a refund: it is clean again
        and counts as `returned`.
        """
        transfer = self._finish(transfer_id)
        for piece in transfer.pieces:
            claim = piece.claim
            if claim != CLEAN and self._victims[claim] == transfer.dest:
                self._returned += piece.amount
                claim = CLEAN
            self._add(transfer.dest, self._next_order(), claim, piece.amount)

    def fail_transfer(self, transfer_id: str) -> None:
        """Undo a transfer. The money goes back as it was, in the same place in the order.

        If the payment had a claim, that money was never stolen after all, so it is clean again and
        is no longer counted anywhere in `totals`.
        """
        transfer = self._finish(transfer_id)
        for piece in transfer.pieces:
            self._add(transfer.source, piece.order, piece.old_claim, piece.amount)

    def hold(self, account: str, amount: int) -> None:
        """The bank blocks this much, the `applied` part of the ledger's `HoldResult`.

        Stolen money is held first, then clean money. Proportional: claims share the hold by size.
        First in, first out: the oldest money is held first.
        """
        Ledger._validate_amount(amount)
        lots = self._lots(account)
        if amount > sum(lot.free for lot in lots):
            raise InsufficientFunds("Insufficient available balance.")
        stolen = [lot for lot in lots if lot.claim != CLEAN]
        clean = [lot for lot in lots if lot.claim == CLEAN]
        for group in (stolen, clean):  # stolen first, and the oldest first in each
            sizes = [lot.free for lot in group]
            part = min(amount, sum(sizes))
            chosen = self._choose(part, sizes, [lot.claim for lot in group])
            for lot, share in zip(group, chosen, strict=True):
                lot.free -= share
                lot.held += share
            amount -= part

    def release(self, account: str, amount: int) -> None:
        """Unblock this much of the held money, clean money first.

        Then proportional: claims share the release by size. First in, first out: the newest money
        is released first. Released money keeps its place in the order.
        """
        Ledger._validate_amount(amount)
        lots = self._lots(account)
        if amount > sum(lot.held for lot in lots):
            raise LedgerError("Cannot release more than is held.")
        newest_first = lots[::-1]
        clean = [lot for lot in newest_first if lot.claim == CLEAN]
        stolen = [lot for lot in newest_first if lot.claim != CLEAN]
        for group in (clean, stolen):  # clean first, and the newest first in each
            sizes = [lot.held for lot in group]
            part = min(amount, sum(sizes))
            chosen = self._choose(part, sizes, [lot.claim for lot in group])
            for lot, share in zip(group, chosen, strict=True):
                lot.held -= share
                lot.free += share
            amount -= part

    def stolen(self, account: str) -> dict[str, int]:
        """Stolen money in the account by claim, held or not. Claims with nothing are left out."""
        return self._by_claim(account, only_held=False)

    def held_stolen(self, account: str) -> dict[str, int]:
        """The held part of `stolen`. Claims with nothing are left out."""
        return self._by_claim(account, only_held=True)

    def totals(self) -> StolenTotals:
        """Where all the stolen money is now."""
        in_accounts = sum(
            sum(self._by_claim(account, only_held=False).values()) for account in self._accounts
        )
        in_transit = sum(
            piece.amount
            for transfer in self._pending.values()
            for piece in transfer.pieces
            if piece.claim != CLEAN
        )
        return StolenTotals(in_accounts, in_transit, self._left, self._returned)


class ProportionalTracer(Tracer):
    """Every payment carries the same mix as the money it comes from, divided with `split`."""

    def _next_order(self) -> int:
        return 0  # age doesn't matter, so each claim has a single lot

    def _choose(self, amount: int, sizes: list[int], claims: list[str]) -> list[int]:
        shares = split(amount, dict(zip(claims, sizes, strict=True)))
        return [shares[claim] for claim in claims]


class FirstInFirstOutTracer(Tracer):
    """Every payment takes the oldest money first, and its parts arrive in that order."""

    def __init__(self) -> None:
        super().__init__()
        self._arrivals = 0

    def _next_order(self) -> int:
        self._arrivals += 1
        return self._arrivals

    def _choose(self, amount: int, sizes: list[int], claims: list[str]) -> list[int]:
        chosen = []
        for size in sizes:
            part = min(amount, size)
            chosen.append(part)
            amount -= part
        return chosen

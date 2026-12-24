"""Random operations, compared with a much simpler model after every step.

The money total alone can't catch a payment credited to the wrong account, so this also compares
every account. The model never updates a balance: it keeps a list of entries and adds them up.
"""

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from muleit.ledger import HoldResult, InsufficientFunds, Ledger, LedgerError

OPENING = {"a": 1_000, "b": 50, "c": 0}
accounts = st.sampled_from(sorted(OPENING))
amounts = st.integers(min_value=1, max_value=1_500)


class LedgerMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.ledger = Ledger()
        for account, opening in OPENING.items():
            self.ledger.open_account(account, opening)
        self.money = list(OPENING.items())
        self.added = []
        self.left = []
        self.transit = {}
        self.holds = {}
        self.next_id = 0

    def new_id(self):
        self.next_id += 1
        return f"id{self.next_id}"

    def balance(self, account):
        return sum(amount for name, amount in self.money if name == account)

    def held(self, account):
        return sum(hold["left"] for hold in self.holds.values() if hold["account"] == account)

    def available(self, account):
        return self.balance(account) - self.held(account)

    @rule(account=accounts, amount=amounts)
    def deposit(self, account, amount):
        self.ledger.deposit(account, amount)
        self.money.append((account, amount))
        self.added.append(amount)

    @rule(account=accounts, amount=amounts)
    def withdraw(self, account, amount):
        if amount > self.available(account):
            with pytest.raises(InsufficientFunds):
                self.ledger.withdraw(account, amount)
            return
        self.ledger.withdraw(account, amount)
        self.money.append((account, -amount))
        self.left.append(amount)

    @rule(source=accounts, dest=accounts, amount=amounts)
    def start_transfer(self, source, dest, amount):
        transfer_id = self.new_id()
        if amount > self.available(source):
            with pytest.raises(InsufficientFunds):
                self.ledger.start_transfer(transfer_id, source, dest, amount)
            return
        self.ledger.start_transfer(transfer_id, source, dest, amount)
        self.money.append((source, -amount))
        self.transit[transfer_id] = (source, dest, amount)

    @precondition(lambda self: self.transit)
    @rule(data=st.data(), settles=st.booleans())
    def finish_transfer(self, data, settles):
        transfer_id = data.draw(st.sampled_from(sorted(self.transit)))
        source, dest, amount = self.transit.pop(transfer_id)
        if settles:
            self.ledger.settle_transfer(transfer_id)
        else:
            self.ledger.fail_transfer(transfer_id)
        self.money.append((dest if settles else source, amount))

    @rule(account=accounts, amount=amounts)
    def place_hold(self, account, amount):
        request_id = self.new_id()
        applied = min(amount, self.available(account))
        expected = HoldResult(applied=applied, shortfall=amount - applied)
        assert self.ledger.place_hold(request_id, account, amount) == expected
        self.holds[request_id] = {
            "account": account,
            "amount": amount,
            "left": applied,
            "result": expected,
        }

    @precondition(lambda self: self.holds)
    @rule(data=st.data())
    def retry_hold(self, data):
        request_id = data.draw(st.sampled_from(sorted(self.holds)))
        hold = self.holds[request_id]
        result = self.ledger.place_hold(request_id, hold["account"], hold["amount"])
        assert result == hold["result"]

    @precondition(lambda self: self.holds)
    @rule(data=st.data(), amount=amounts)
    def release_hold(self, data, amount):
        request_id = data.draw(st.sampled_from(sorted(self.holds)))
        if amount > self.holds[request_id]["left"]:
            with pytest.raises(LedgerError):
                self.ledger.release_hold(request_id, amount)
            return
        self.ledger.release_hold(request_id, amount)
        self.holds[request_id]["left"] -= amount

    @invariant()
    def every_account_matches(self):
        for account in OPENING:
            assert self.ledger.balance(account) == self.balance(account)
            assert self.ledger.held(account) == self.held(account)
            assert self.ledger.available(account) == self.available(account)
            assert 0 <= self.ledger.held(account) <= self.ledger.balance(account)

    @invariant()
    def money_is_conserved(self):
        totals = self.ledger.totals()
        assert totals.accounts == sum(self.balance(account) for account in OPENING)
        assert totals.in_transit == sum(amount for _, _, amount in self.transit.values())
        assert totals.left == sum(self.left)
        assert totals.start == sum(OPENING.values())
        assert totals.added == sum(self.added)
        assert totals.accounts + totals.in_transit + totals.left == totals.start + totals.added


TestLedgerMatchesModel = LedgerMachine.TestCase

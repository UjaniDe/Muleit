"""Random operations sent to the real ledger and to a tracer, checked against each other.

This can't say which money is stolen. It checks what must be true for any method: no paisa is
created, lost or counted twice, and nothing traced is larger than the money really there.
"""

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from muleit.ledger import Ledger, LedgerError
from muleit.ledger.tracing import FirstInFirstOutTracer, ProportionalTracer

OPENING = {"a": 1_000, "b": 50, "c": 0}
accounts = st.sampled_from(sorted(OPENING))
amounts = st.integers(min_value=1, max_value=600)


class TracerMachine(RuleBasedStateMachine):
    method = None

    def __init__(self):
        super().__init__()
        self.ledger, self.tracer = Ledger(), self.method()
        for account, opening in OPENING.items():
            self.ledger.open_account(account, opening)
            self.tracer.open_account(account, opening)
        self.claimed = 0
        self.transit = {}  # how much each transfer newly claimed
        self.holds = {}
        self.next_id = 0

    def new_id(self):
        self.next_id += 1
        return f"id{self.next_id}"

    def everywhere(self):
        found = self.tracer.totals()
        return found.accounts + found.in_transit + found.left + found.returned

    def both(self, on_ledger, on_tracer):
        """Returns whether the ledger agreed. If it refuses, the tracer must refuse too."""
        try:
            on_ledger()
        except LedgerError:
            with pytest.raises(LedgerError):
                on_tracer()
            return False
        on_tracer()
        return True

    @rule(account=accounts, amount=amounts)
    def deposit(self, account, amount):
        self.ledger.deposit(account, amount)
        self.tracer.deposit(account, amount)

    @rule(account=accounts, amount=amounts)
    def withdraw(self, account, amount):
        self.both(
            lambda: self.ledger.withdraw(account, amount),
            lambda: self.tracer.withdraw(account, amount),
        )

    @rule(source=accounts, dest=accounts, amount=amounts, reported=st.booleans())
    def start_transfer(self, source, dest, amount, reported):
        transfer_id, before = self.new_id(), self.everywhere()
        claim = f"claim-{source}" if reported else None
        if self.both(
            lambda: self.ledger.start_transfer(transfer_id, source, dest, amount),
            lambda: self.tracer.start_transfer(transfer_id, source, dest, amount, claim),
        ):
            new = self.everywhere() - before
            assert 0 <= new <= (amount if reported else 0)
            self.claimed += new
            self.transit[transfer_id] = new

    @precondition(lambda self: self.transit)
    @rule(data=st.data(), settles=st.booleans())
    def finish_transfer(self, data, settles):
        transfer_id = data.draw(st.sampled_from(sorted(self.transit)))
        new = self.transit.pop(transfer_id)
        for book in (self.ledger, self.tracer):
            (book.settle_transfer if settles else book.fail_transfer)(transfer_id)
        if not settles:
            self.claimed -= new

    @rule(account=accounts, amount=amounts)
    def place_hold(self, account, amount):
        request_id = self.new_id()
        applied = self.ledger.place_hold(request_id, account, amount).applied
        if applied:
            self.tracer.hold(account, applied)
            self.holds[request_id] = [account, applied]

    @precondition(lambda self: self.holds)
    @rule(data=st.data())
    def release_hold(self, data):
        request_id = data.draw(st.sampled_from(sorted(self.holds)))
        account, remaining = self.holds[request_id]
        amount = data.draw(st.integers(1, remaining))
        self.ledger.release_hold(request_id, amount)
        self.tracer.release(account, amount)
        self.holds[request_id][1] -= amount
        if amount == remaining:
            del self.holds[request_id]

    @invariant()
    def no_paisa_is_lost_or_counted_twice(self):
        assert self.everywhere() == self.claimed
        assert min(vars(self.tracer.totals()).values()) >= 0
        in_accounts = sum(sum(self.tracer.stolen(account).values()) for account in OPENING)
        assert in_accounts == self.tracer.totals().accounts

    @invariant()
    def nothing_traced_is_larger_than_the_money_there(self):
        for account in OPENING:
            stolen, held = self.tracer.stolen(account), self.tracer.held_stolen(account)
            assert all(amount > 0 for amount in [*stolen.values(), *held.values()])
            assert all(amount <= stolen[claim] for claim, amount in held.items())
            free = sum(stolen.values()) - sum(held.values())
            assert sum(held.values()) <= self.ledger.held(account)
            assert 0 <= free <= self.ledger.available(account)


class ProportionalMachine(TracerMachine):
    method = ProportionalTracer


class FirstInFirstOutMachine(TracerMachine):
    method = FirstInFirstOutTracer


TestProportionalTracer = ProportionalMachine.TestCase
TestFirstInFirstOutTracer = FirstInFirstOutMachine.TestCase

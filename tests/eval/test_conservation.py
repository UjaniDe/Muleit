import random

import pytest

from muleit.eval.conservation import run_all, run_case
from muleit.ledger import Ledger


class LosesFailedTransfers(Ledger):
    def fail_transfer(self, transfer_id):
        super().fail_transfer(transfer_id)
        self._accounts[self._transfers[transfer_id].source] -= 1


class CreditsDepositsTwice(Ledger):
    """Still balances overall, because both sides are wrong by the same amount."""

    def deposit(self, account, amount):
        super().deposit(account, 2 * amount)


class HoldsTooMuch(Ledger):
    def place_hold(self, request_id, account, amount):
        result = super().place_hold(request_id, account, amount)
        self._holds[request_id].remaining = amount
        return result


class Crashes(Ledger):
    def settle_transfer(self, transfer_id):
        raise RuntimeError("boom")


def errors(new_ledger):
    outcomes = [run_case(random.Random(seed), new_ledger) for seed in range(20)]
    return [outcome.error for outcome in outcomes if outcome.error]


def test_correct_ledger_passes():
    assert errors(Ledger) == []


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        (LosesFailedTransfers, "money not conserved"),
        (CreditsDepositsTwice, "expected added="),
        (HoldsTooMuch, "impossible hold"),
        (Crashes, "RuntimeError: boom"),
    ],
)
def test_broken_ledgers_are_caught(broken, message):
    assert any(message in error for error in errors(broken))


def test_result_does_not_depend_on_worker_count():
    one = run_all(runs=250, seed=1, workers=1)
    assert one == run_all(runs=250, seed=1, workers=3)
    assert one["passed"]
    assert one["final_states_sha256"] != run_all(250, 2, 3)["final_states_sha256"]


def test_runs_exercise_every_kind_of_event():
    # A gate where the ledger refused everything would pass while proving nothing.
    counts = run_all(runs=100, seed=1, workers=2)["counts"]
    for name in [
        "Deposit applied",
        "Withdraw applied",
        "Withdraw refused",
        "StartTransfer applied",
        "StartTransfer refused",
        "SettleTransfer applied",
        "FailTransfer applied",
        "PlaceHold applied",
        "ReleaseHold applied",
        "repeats ignored",
    ]:
        assert counts[name] >= 50, name


def test_zero_runs_do_not_pass():
    assert not run_all(runs=0, seed=1, workers=1)["passed"]

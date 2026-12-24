import pytest

from muleit.ledger import HoldResult, InsufficientFunds, Ledger, LedgerError, Totals


@pytest.fixture
def ledger():
    ledger = Ledger()
    ledger.open_account("a", 1_000)
    ledger.open_account("b", 0)
    return ledger


def snapshot(ledger):
    return [(ledger.balance(x), ledger.held(x)) for x in ("a", "b")], ledger.totals()


def test_deposit_and_withdraw(ledger):
    ledger.deposit("a", 500)
    ledger.withdraw("a", 200)
    assert ledger.balance("a") == 1_300
    assert ledger.totals() == Totals(accounts=1_300, in_transit=0, left=200, start=1_000, added=500)


def test_transfer_is_in_transit_until_it_settles(ledger):
    ledger.start_transfer("t1", "a", "b", 300)
    assert (ledger.balance("a"), ledger.balance("b")) == (700, 0)
    assert ledger.totals().in_transit == 300

    ledger.settle_transfer("t1")
    assert (ledger.balance("a"), ledger.balance("b")) == (700, 300)
    assert ledger.totals().in_transit == 0


def test_failed_transfer_returns_to_source(ledger):
    ledger.start_transfer("t1", "a", "b", 300)
    ledger.fail_transfer("t1")
    assert (ledger.balance("a"), ledger.balance("b")) == (1_000, 0)
    assert ledger.totals().in_transit == 0


def test_held_money_stays_in_the_account_but_cannot_be_spent(ledger):
    assert ledger.place_hold("h1", "a", 600) == HoldResult(applied=600, shortfall=0)
    assert (ledger.balance("a"), ledger.held("a"), ledger.available("a")) == (1_000, 600, 400)
    with pytest.raises(InsufficientFunds):
        ledger.withdraw("a", 401)
    with pytest.raises(InsufficientFunds):
        ledger.start_transfer("t1", "a", "b", 401)
    ledger.withdraw("a", 400)
    assert ledger.available("a") == 0


def test_hold_is_limited_to_what_is_available(ledger):
    ledger.place_hold("h1", "a", 700)
    assert ledger.place_hold("h2", "a", 500) == HoldResult(applied=300, shortfall=200)
    assert ledger.place_hold("h3", "a", 50) == HoldResult(applied=0, shortfall=50)
    assert ledger.held("a") == 1_000


def test_release_affects_only_its_own_hold(ledger):
    ledger.place_hold("h1", "a", 300)
    ledger.place_hold("h2", "a", 200)
    ledger.release_hold("h1", 100)
    assert ledger.held("a") == 400
    with pytest.raises(LedgerError):
        ledger.release_hold("h1", 201)
    ledger.release_hold("h1", 200)
    assert ledger.held("a") == 200


def test_e07_salary_in_a_held_account_stays_usable(ledger):
    ledger.place_hold("h1", "a", 1_500)
    ledger.deposit("a", 5_000)
    # The 500 shortfall must not grab money that arrives later.
    assert (ledger.held("a"), ledger.available("a")) == (1_000, 5_000)


def test_e19_retried_hold_is_applied_once(ledger):
    first = ledger.place_hold("h1", "a", 1_500)
    ledger.deposit("a", 5_000)
    assert ledger.place_hold("h1", "a", 1_500) == first
    assert ledger.held("a") == 1_000


def test_e19_retry_after_release_does_not_hold_again(ledger):
    first = ledger.place_hold("h1", "a", 400)
    ledger.release_hold("h1", 400)
    assert ledger.place_hold("h1", "a", 400) == first
    assert ledger.held("a") == 0


@pytest.mark.parametrize(("account", "amount"), [("a", 401), ("b", 400)])
def test_hold_id_with_different_details_is_refused(ledger, account, amount):
    ledger.place_hold("h1", "a", 400)
    before = snapshot(ledger)
    with pytest.raises(LedgerError):
        ledger.place_hold("h1", account, amount)
    assert snapshot(ledger) == before


@pytest.mark.parametrize("finish", ["settle_transfer", "fail_transfer"])
def test_transfer_finishes_only_once(ledger, finish):
    ledger.start_transfer("t1", "a", "b", 300)
    getattr(ledger, finish)("t1")
    before = snapshot(ledger)
    with pytest.raises(LedgerError):
        ledger.settle_transfer("t1")
    with pytest.raises(LedgerError):
        ledger.fail_transfer("t1")
    with pytest.raises(LedgerError):
        ledger.start_transfer("t1", "a", "b", 300)
    assert snapshot(ledger) == before


AMOUNT_CALLS = {
    "open_account": lambda ledger, x: ledger.open_account("c", x),
    "deposit": lambda ledger, x: ledger.deposit("a", x),
    "withdraw": lambda ledger, x: ledger.withdraw("a", x),
    "start_transfer": lambda ledger, x: ledger.start_transfer("t1", "a", "b", x),
    "place_hold": lambda ledger, x: ledger.place_hold("h1", "a", x),
    "release_hold": lambda ledger, x: ledger.release_hold("h0", x),
}


@pytest.mark.parametrize("name", AMOUNT_CALLS)
@pytest.mark.parametrize(
    ("amount", "error"),
    [(1.0, TypeError), ("1", TypeError), (True, TypeError), (-1, ValueError)],
)
def test_bad_amounts_are_refused(ledger, name, amount, error):
    ledger.place_hold("h0", "a", 100)
    before = snapshot(ledger)
    with pytest.raises(error):
        AMOUNT_CALLS[name](ledger, amount)
    assert snapshot(ledger) == before


@pytest.mark.parametrize("name", [name for name in AMOUNT_CALLS if name != "open_account"])
def test_zero_is_refused_except_as_an_opening_balance(ledger, name):
    ledger.place_hold("h0", "a", 100)
    before = snapshot(ledger)
    with pytest.raises(ValueError):
        AMOUNT_CALLS[name](ledger, 0)
    assert snapshot(ledger) == before


UNKNOWN_CALLS = {
    "deposit": lambda ledger: ledger.deposit("x", 1),
    "withdraw": lambda ledger: ledger.withdraw("x", 1),
    "transfer from": lambda ledger: ledger.start_transfer("t1", "x", "a", 1),
    "transfer to": lambda ledger: ledger.start_transfer("t1", "a", "x", 1),
    "settle": lambda ledger: ledger.settle_transfer("x"),
    "fail": lambda ledger: ledger.fail_transfer("x"),
    "hold": lambda ledger: ledger.place_hold("h1", "x", 1),
    "release": lambda ledger: ledger.release_hold("x", 1),
    "balance": lambda ledger: ledger.balance("x"),
    "held": lambda ledger: ledger.held("x"),
    "available": lambda ledger: ledger.available("x"),
    "open again": lambda ledger: ledger.open_account("a", 1),
}


@pytest.mark.parametrize("name", UNKNOWN_CALLS)
def test_unknown_or_reused_names_are_refused(ledger, name):
    before = snapshot(ledger)
    with pytest.raises(LedgerError):
        UNKNOWN_CALLS[name](ledger)
    assert snapshot(ledger) == before

"""Every expected number here was worked out by hand. The comments show the sums."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from muleit.ledger import LedgerError
from muleit.ledger.tracing import (
    CLEAN,
    FirstInFirstOutTracer,
    ProportionalTracer,
    StolenTotals,
    split,
)

METHODS = [ProportionalTracer, FirstInFirstOutTracer]
ACCOUNTS = ("victim", "victim2", "mule", "other")


def start(method, mule=700):
    """Two victims with 1,000 each, a mule with some clean money, and an empty account."""
    tracer = method()
    for account, opening in zip(ACCOUNTS, (1_000, 1_000, mule, 0), strict=True):
        tracer.open_account(account, opening)
    return tracer


def pay(tracer, transfer_id, source, dest, amount, claim=None):
    tracer.start_transfer(transfer_id, source, dest, amount, claim)
    tracer.settle_transfer(transfer_id)


def mixed(method):
    """The mule holds 700 clean, then 300 stolen."""
    tracer = start(method)
    pay(tracer, "scam", "victim", "mule", 300, claim="c1")
    return tracer


def snapshot(tracer):
    return [(tracer.stolen(a), tracer.held_stolen(a)) for a in ACCOUNTS], tracer.totals()


# Splitting an amount


def test_split_gives_leftover_paise_to_the_shares_that_lost_most():
    # 10 x 5/30 = 1.67 and 10 x 25/30 = 8.33, so the spare paisa goes to a.
    assert split(10, {"a": 5, "b": 25}) == {"a": 2, "b": 8}


def test_split_breaks_ties_by_name():
    # 33.33 each. The order the parts are given in must not matter.
    assert split(100, {"c": 100, "a": 100, "b": 100}) == {"a": 34, "b": 33, "c": 33}
    assert split(1, {"c1": 1, CLEAN: 1}) == {CLEAN: 1, "c1": 0}


def test_split_everything_or_nothing():
    assert split(30, {"a": 5, "b": 25}) == {"a": 5, "b": 25}
    assert split(0, {"a": 5, "b": 25}) == {"a": 0, "b": 0}
    assert split(0, {"a": 0}) == {"a": 0}


@pytest.mark.parametrize("amount", [-1, 31])
def test_split_refuses_an_impossible_amount(amount):
    with pytest.raises(ValueError):
        split(amount, {"a": 5, "b": 25})


@given(st.data())
def test_e22_split_is_exact_to_the_paisa(data):
    names = st.text("abc", max_size=3)
    parts = data.draw(st.dictionaries(names, st.integers(1, 10**9), min_size=1, max_size=6))
    total = sum(parts.values())
    amount = data.draw(st.integers(0, total))
    shares = split(amount, parts)
    assert shares.keys() == parts.keys()
    assert sum(shares.values()) == amount
    for name, part in parts.items():
        assert 0 <= shares[name] <= part
        # Less than one paisa away from the exact share, checked without floats.
        assert abs(shares[name] * total - amount * part) < total


# Following a payment


@pytest.mark.parametrize("method", METHODS)
def test_stolen_money_is_in_transit_until_it_settles(method):
    tracer = start(method)
    tracer.start_transfer("scam", "victim", "mule", 300, claim="c1")
    assert tracer.stolen("mule") == {}
    assert tracer.totals() == StolenTotals(accounts=0, in_transit=300, left=0, returned=0)

    tracer.settle_transfer("scam")
    assert tracer.stolen("mule") == {"c1": 300}
    assert tracer.totals() == StolenTotals(accounts=300, in_transit=0, left=0, returned=0)


def test_proportional_payment_carries_the_same_mix():
    tracer = mixed(ProportionalTracer)
    pay(tracer, "t1", "mule", "other", 500)  # half of the account, so half of the 300
    assert tracer.stolen("other") == {"c1": 150}
    assert tracer.stolen("mule") == {"c1": 150}


def test_first_in_first_out_spends_the_oldest_money_first():
    tracer = mixed(FirstInFirstOutTracer)
    pay(tracer, "t1", "mule", "other", 500)  # all from the 700 clean
    assert tracer.stolen("other") == {}
    assert tracer.stolen("mule") == {"c1": 300}

    pay(tracer, "t2", "mule", "other", 300)  # the last 200 clean, then 100 stolen
    assert tracer.stolen("other") == {"c1": 100}
    assert tracer.stolen("mule") == {"c1": 200}


def test_first_in_first_out_keeps_the_order_inside_a_payment():
    tracer = mixed(FirstInFirstOutTracer)
    pay(tracer, "t1", "mule", "other", 1_000)  # 700 clean, then 300 stolen
    tracer.withdraw("other", 800)
    assert tracer.stolen("other") == {"c1": 200}
    assert tracer.totals().left == 100


@pytest.mark.parametrize(
    ("method", "expected"),
    [(ProportionalTracer, {"c1": 150, "c2": 350}), (FirstInFirstOutTracer, {"c2": 500})],
)
def test_money_already_stolen_keeps_its_older_claim(method, expected):
    tracer = mixed(method)
    pay(tracer, "t1", "mule", "other", 500, claim="c2")
    assert tracer.stolen("other") == expected


@pytest.mark.parametrize("method", METHODS)
def test_one_claim_covers_several_payments_from_one_account_only(method):
    tracer = mixed(method)
    pay(tracer, "scam2", "victim", "mule", 200, claim="c1")
    assert tracer.stolen("mule") == {"c1": 500}

    before = snapshot(tracer)
    with pytest.raises(LedgerError):
        tracer.start_transfer("scam3", "victim2", "mule", 100, claim="c1")
    assert snapshot(tracer) == before


# Holds


@pytest.mark.parametrize("method", METHODS)
def test_a_hold_takes_stolen_money_first_and_a_release_frees_clean_money_first(method):
    tracer = mixed(method)
    tracer.hold("mule", 400)  # 300 stolen, 100 clean
    assert tracer.held_stolen("mule") == {"c1": 300}

    tracer.release("mule", 100)  # the clean 100
    assert tracer.held_stolen("mule") == {"c1": 300}

    tracer.release("mule", 50)
    assert tracer.held_stolen("mule") == {"c1": 250}
    assert tracer.stolen("mule") == {"c1": 300}


@pytest.mark.parametrize("method", METHODS)
def test_released_money_can_be_spent_again(method):
    tracer = mixed(method)
    tracer.hold("mule", 300)
    with pytest.raises(LedgerError):
        tracer.withdraw("mule", 701)
    tracer.release("mule", 300)
    pay(tracer, "t1", "mule", "other", 1_000)
    assert tracer.stolen("other") == {"c1": 300}
    assert tracer.held_stolen("mule") == {}


def test_released_money_keeps_its_place_in_the_order():
    tracer = mixed(FirstInFirstOutTracer)
    tracer.deposit("mule", 500)  # 700 clean, 300 stolen, 500 clean
    tracer.hold("mule", 300)
    tracer.release("mule", 300)
    pay(tracer, "t1", "mule", "other", 800)
    assert tracer.stolen("other") == {"c1": 100}


def test_first_in_first_out_releases_the_newest_stolen_money_first():
    tracer = start(FirstInFirstOutTracer, mule=0)
    pay(tracer, "scam1", "victim", "mule", 100, claim="c1")
    pay(tracer, "scam2", "victim2", "mule", 100, claim="c2")
    tracer.hold("mule", 200)
    tracer.release("mule", 100)  # c2's money arrived last, so it is freed first
    assert tracer.held_stolen("mule") == {"c1": 100}
    assert tracer.stolen("mule") == {"c1": 100, "c2": 100}


# Edge cases from SPEC section 6


@pytest.mark.parametrize(
    ("method", "kept", "held"),
    [
        # Withdrawing half takes half of each claim. The hold of 100 is then shared 300 to 200.
        (ProportionalTracer, {"c1": 300, "c2": 200}, {"c1": 60, "c2": 40}),
        # Withdrawing 500 takes the first claim's money. The hold starts with its last 100.
        (FirstInFirstOutTracer, {"c1": 100, "c2": 400}, {"c1": 100}),
    ],
)
def test_e05_two_victims_money_in_one_account(method, kept, held):
    tracer = start(method, mule=0)
    pay(tracer, "scam1", "victim", "mule", 600, claim="c1")
    pay(tracer, "scam2", "victim2", "mule", 400, claim="c2")
    tracer.withdraw("mule", 500)
    assert tracer.stolen("mule") == kept
    tracer.hold("mule", 100)
    assert tracer.held_stolen("mule") == held


@pytest.mark.parametrize("method", METHODS)
def test_e06_an_innocent_shop_can_spend_its_own_money(method):
    tracer = mixed(method)  # think of the mule's account as a shop with 700 of its own
    tracer.hold("mule", 300)
    pay(tracer, "rent", "mule", "other", 700)
    assert tracer.stolen("other") == {}
    assert tracer.stolen("mule") == tracer.held_stolen("mule") == {"c1": 300}


@pytest.mark.parametrize("method", METHODS)
def test_e07_salary_in_a_held_account_stays_usable(method):
    tracer = start(method, mule=0)
    pay(tracer, "scam", "victim", "mule", 300, claim="c1")
    tracer.hold("mule", 300)
    tracer.deposit("mule", 5_000)
    tracer.withdraw("mule", 5_000)
    assert tracer.held_stolen("mule") == {"c1": 300}
    assert tracer.totals() == StolenTotals(accounts=300, in_transit=0, left=0, returned=0)


@pytest.mark.parametrize("method", METHODS)
def test_e08_money_going_round_in_a_circle_is_counted_once(method):
    tracer = mixed(method)
    for turn in range(5):
        pay(tracer, f"out{turn}", "mule", "other", 500)
        pay(tracer, f"back{turn}", "other", "mule", 500)
        assert tracer.stolen("mule") == {"c1": 300}
        assert tracer.totals() == StolenTotals(accounts=300, in_transit=0, left=0, returned=0)


@pytest.mark.parametrize("method", METHODS)
def test_e09_one_payment_split_into_hundreds(method):
    tracer = mixed(method)
    pieces = [f"piece{n}" for n in range(300)]
    for name in pieces:
        tracer.open_account(name, 0)
        pay(tracer, f"to-{name}", "mule", name, 3)
    # 900 of the 1,000 has gone.
    found = [sum(tracer.stolen(name).values()) for name in [*pieces, "mule"]]
    assert sum(found) == tracer.totals().accounts == 300
    assert all(0 <= amount <= 3 for amount in found[:-1])


@pytest.mark.parametrize("method", METHODS)
def test_e14_a_failed_payment_leaves_no_trace(method):
    tracer = mixed(method)
    before = snapshot(tracer)
    tracer.start_transfer("t1", "mule", "other", 800)
    tracer.fail_transfer("t1")
    assert snapshot(tracer) == before


def test_e14_failed_money_goes_back_to_the_front():
    tracer = mixed(FirstInFirstOutTracer)
    tracer.start_transfer("t1", "mule", "other", 800)  # 700 clean, 100 stolen
    tracer.fail_transfer("t1")
    pay(tracer, "t2", "mule", "other", 700)  # the same 700 clean as before
    assert tracer.stolen("other") == {}


@pytest.mark.parametrize("method", METHODS)
def test_e14_a_scam_payment_that_fails_was_never_stolen(method):
    tracer = start(method)
    tracer.start_transfer("scam", "victim", "mule", 300, claim="c1")
    tracer.fail_transfer("scam")
    assert tracer.stolen("victim") == {}
    assert tracer.totals() == StolenTotals(accounts=0, in_transit=0, left=0, returned=0)


@pytest.mark.parametrize("method", METHODS)
def test_e14_a_refund_to_the_victim_is_clean_again(method):
    tracer = mixed(method)
    pay(tracer, "refund", "mule", "victim", 1_000)
    assert tracer.stolen("victim") == {}
    assert tracer.totals() == StolenTotals(accounts=0, in_transit=0, left=0, returned=300)


@pytest.mark.parametrize("method", METHODS)
def test_e20_withdrawn_money_has_left_and_is_not_guessed_at(method):
    tracer = start(method, mule=0)
    pay(tracer, "scam", "victim", "mule", 300, claim="c1")
    tracer.withdraw("mule", 200)
    assert tracer.stolen("mule") == {"c1": 100}
    assert tracer.totals() == StolenTotals(accounts=100, in_transit=0, left=200, returned=0)


def test_e22_rounding_never_loses_a_paisa():
    tracer = start(ProportionalTracer, mule=0)
    tracer.open_account("victim3", 100)
    for number, victim in enumerate(("victim", "victim2", "victim3"), start=1):
        pay(tracer, f"scam{number}", victim, "mule", 100, claim=f"c{number}")
    pay(tracer, "t1", "mule", "other", 100)
    assert tracer.stolen("other") == {"c1": 34, "c2": 33, "c3": 33}
    assert tracer.stolen("mule") == {"c1": 66, "c2": 67, "c3": 67}
    for paid in range(1, 201):
        tracer.withdraw("mule", 1)
        assert tracer.totals() == StolenTotals(300 - paid, 0, paid, 0)
    assert tracer.stolen("mule") == {}


# Refused calls


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "call",
    [
        lambda t: t.open_account("mule", 5),
        lambda t: t.deposit("nobody", 5),
        lambda t: t.withdraw("nobody", 5),
        lambda t: t.withdraw("mule", 901),
        lambda t: t.start_transfer("t9", "mule", "other", 901),
        lambda t: t.start_transfer("t9", "mule", "nobody", 5),
        lambda t: t.start_transfer("t9", "nobody", "mule", 5),
        lambda t: t.start_transfer("scam", "mule", "other", 5),
        lambda t: t.settle_transfer("scam"),
        lambda t: t.fail_transfer("scam"),
        lambda t: t.settle_transfer("nothing"),
        lambda t: t.hold("mule", 901),
        lambda t: t.release("mule", 101),
        lambda t: t.stolen("nobody"),
        lambda t: t.held_stolen("nobody"),
    ],
)
def test_a_refused_call_changes_nothing(method, call):
    tracer = mixed(method)
    tracer.hold("mule", 100)  # so 900 can still be spent
    before = snapshot(tracer)
    with pytest.raises(LedgerError):
        call(tracer)
    assert snapshot(tracer) == before


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("amount", "error"), [(0, ValueError), (-5, ValueError), (1.5, TypeError), (True, TypeError)]
)
def test_amounts_follow_the_ledgers_rules(method, amount, error):
    tracer = mixed(method)
    tracer.hold("mule", 100)
    before = snapshot(tracer)
    for call in (
        lambda: tracer.deposit("mule", amount),
        lambda: tracer.withdraw("mule", amount),
        lambda: tracer.start_transfer("t9", "mule", "other", amount),
        lambda: tracer.hold("mule", amount),
        lambda: tracer.release("mule", amount),
    ):
        with pytest.raises(error):
            call()
    assert snapshot(tracer) == before

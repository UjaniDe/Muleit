from dataclasses import fields

import numpy as np

from muleit.policies.early import COLUMNS, HighScore, QuickExit, describe, early_rules
from muleit.sim.bank_view import BankView, PaymentObservation
from muleit.sim.case import create_case
from muleit.sim.criminals import Tactic
from muleit.sim.payments import HOUR, MINUTE, payer_of
from muleit.sim.settings import load


def seen(**changes) -> PaymentObservation:
    normal = dict(
        time=100 * HOUR,
        payer="a1",
        amount=90_000,
        payee="a2",
        balance=300_000,
        mule_score=0.0,
        last_in=99 * HOUR,
        paid_before=False,
        money_in=((99 * HOUR, 100_000),),
        money_out=(),
    )
    return PaymentObservation(**{**normal, **changes})


def row(**changes) -> np.ndarray:
    return np.array([describe(seen(**changes))])


def test_what_the_bank_sees_becomes_numbers() -> None:
    found = dict(zip(COLUMNS, describe(seen()), strict=True))
    assert found["amount"] == 900
    assert found["share_of_balance"] == 0.3
    assert found["minutes_since_money_in"] == 60
    assert found["new_payee"] == 1
    assert (found["in_30"], found["in_60"], found["in_720"]) == (0, 1000, 1000)


def test_unknown_things_are_not_guessed() -> None:
    found = dict(zip(COLUMNS, describe(seen(last_in=None, paid_before=None)), strict=True))
    assert np.isnan(found["minutes_since_money_in"]) and np.isnan(found["new_payee"])


def test_quick_exit_counts_money_that_already_left() -> None:
    rule = QuickExit(share=0.9, minutes=60, least_arrived=0)
    assert rule.stops(row())[0]
    assert not rule.stops(row(amount=80_000))[0]
    assert rule.stops(row(amount=10_000, money_out=((100 * HOUR - MINUTE, 80_000),)))[0]
    assert not rule.stops(row(money_in=()))[0]
    assert not QuickExit(0.9, 60, least_arrived=2_000).stops(row())[0]


def test_high_score_looks_only_at_the_score() -> None:
    assert HighScore(0.01).stops(row(mule_score=2.4))[0]
    assert not HighScore(0.01).stops(row(mule_score=2.2))[0]


def test_every_kind_of_rule_gets_the_36_settings_in_the_plan() -> None:
    assert {kind: len(set(tried)) for kind, tried in early_rules().items()} == {
        "high score": 36,
        "quick exit": 36,
        "both": 36,
    }


def test_a_bank_sees_only_plain_values_about_its_own_customer() -> None:
    allowed = {"int", "str", "float", "str | None", "int | None", "bool | None"}
    allowed.add("tuple[tuple[int, int], ...]")
    assert {
        (f.type.__name__ if type(f.type) is type else str(f.type))
        for f in fields(PaymentObservation)
    } <= allowed


def test_the_bank_never_sees_ahead_and_never_misses_a_payment() -> None:
    case = create_case(np.random.default_rng(7), Tactic.CHAIN, load(), 14)
    found = []
    scores = {account.name: 0.0 for account in case.world.accounts}
    case.simulation.listeners.append(BankView(scores, lambda s, event: found.append((s, event))))
    case.simulation.run_until(3 * 24 * HOUR)
    paid = [event for event in case.simulation.done if payer_of(event)]
    assert [event for _, event in found] == paid and len(paid) > 500
    for s, _ in found:
        assert s.amount <= s.balance
        assert all(when <= s.time for when, _ in s.money_in + s.money_out)
        assert s.last_in is None or s.last_in <= s.time

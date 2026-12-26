"""Small stories with sums done by hand. A rule is given only what it would really see."""

import ast
from dataclasses import replace
from pathlib import Path

import pytest

import muleit.policies
from muleit.ledger.tracing import FirstInFirstOutTracer, ProportionalTracer
from muleit.policies.base import HoldRequest
from muleit.policies.rules import DoNothing, FirstAccount, FollowTheMoney, FreezeEverything
from muleit.sim.observation import Observation, SeenComplaint, SeenHold, SeenPayment
from muleit.sim.payments import Channel

METHODS = [ProportionalTracer, FirstInFirstOutTracer]
COMPLAINT = SeenComplaint("c1", 100, "victim", "m1", 1_000)
SCAM = ("scam", 10, "victim", "m1", 1_000)


def pay(name, time, source, dest, amount) -> SeenPayment:
    return SeenPayment(name, time, source, dest, 0, 0, amount, Channel.INSTANT)


def seen(payments, complaints=(COMPLAINT,), holds=(), left=10, now=200) -> Observation:
    payments = tuple(pay(*payment) for payment in payments)
    return Observation(now, payments, tuple(complaints), tuple(holds), left)


def asked(rule, observation) -> dict[str, int]:
    requests = rule.decide(observation)
    assert len({request.account for request in requests}) == len(requests)
    return {request.account: request.amount for request in requests}


def test_do_nothing_does_nothing() -> None:
    assert DoNothing().decide(seen([SCAM])) == []


def test_first_account_holds_a_share_of_the_reported_amount() -> None:
    rule = FirstAccount(percent=25)
    assert rule.decide(seen([SCAM])) == [HoldRequest("m1", 250)]


def test_e11_a_repeated_complaint_is_acted_on_once() -> None:
    again = SeenComplaint("c2", 150, "victim", "m1", 1_000)
    first, follow = FirstAccount(percent=100), FollowTheMoney(ProportionalTracer)
    assert asked(first, seen([SCAM], [COMPLAINT, again])) == {"m1": 1_000}
    assert asked(first, seen([SCAM], [COMPLAINT, again])) == {}
    assert asked(follow, seen([SCAM], [COMPLAINT, again])) == {"m1": 1_000}


@pytest.mark.parametrize("method", METHODS)
def test_following_the_money_through_two_mules(method) -> None:
    payments = [SCAM, ("p1", 20, "m1", "m2", 600), ("p2", 30, "m2", "m3", 150)]
    rule = FollowTheMoney(method)
    assert asked(rule, seen(payments)) == {"m1": 400, "m2": 450, "m3": 150}


def test_money_mixed_with_clean_money_is_shared_out() -> None:
    # m1 had 1,000 of its own, so half of what it has and half of what it sends is stolen.
    payments = [("in", 5, None, "m1", 1_000), SCAM, ("p1", 20, "m1", "m2", 500)]
    assert asked(FollowTheMoney(ProportionalTracer), seen(payments)) == {"m1": 750, "m2": 250}
    assert asked(FollowTheMoney(FirstInFirstOutTracer), seen(payments)) == {"m1": 1_000}


def test_money_never_reported_must_have_been_there_already() -> None:
    # m1 pays out 1,500 after receiving 1,000, so it had at least 500 that nobody reported.
    payments = [SCAM, ("p1", 20, "m1", "m2", 1_500)]
    assert asked(FollowTheMoney(ProportionalTracer), seen(payments)) == {"m2": 1_000}


def test_small_shares_and_small_amounts_can_be_skipped() -> None:
    payments = [("in", 5, None, "shop", 9_700), SCAM, ("p1", 20, "m1", "shop", 300)]
    everyone = {"m1": 700, "shop": 300}
    assert asked(FollowTheMoney(ProportionalTracer), seen(payments)) == everyone
    for skip in ({"least_share": 0.1}, {"least_amount": 500}):
        assert asked(FollowTheMoney(ProportionalTracer, **skip), seen(payments)) == {"m1": 700}


def test_only_accounts_that_look_like_mules_when_there_are_scores() -> None:
    payments = [SCAM, ("p1", 20, "m1", "friend", 300)]
    scores = {"m1": 2.0, "friend": 0.4}
    rule = FollowTheMoney(ProportionalTracer, scores=scores, least_score=1.0)
    assert asked(rule, seen(payments)) == {"m1": 700}


def test_the_largest_amounts_come_first_when_requests_run_out() -> None:
    payments = [SCAM, ("p1", 20, "m1", "m2", 600), ("p2", 30, "m1", "m3", 300)]
    assert asked(FollowTheMoney(ProportionalTracer), seen(payments, left=2)) == {
        "m2": 600,
        "m3": 300,
    }
    assert asked(FollowTheMoney(ProportionalTracer), seen(payments, left=0)) == {}


def test_the_same_money_is_not_asked_for_twice() -> None:
    waiting = SeenHold("h1", "m1", 1_000, 200, None, None)
    landed = SeenHold("h1", "m1", 1_000, 200, 210, 1_000)
    for hold in (waiting, landed):
        assert asked(FollowTheMoney(ProportionalTracer), seen([SCAM], holds=[hold], now=220)) == {}


def test_more_stolen_money_in_the_same_account_is_asked_for() -> None:
    second = ("p2", 230, "m2", "m1", 100)
    payments = [SCAM, ("p1", 20, "m1", "m2", 400), second]
    holds = [
        SeenHold("h1", "m1", 600, 200, 210, 600),
        SeenHold("h2", "m2", 400, 200, None, None),
    ]
    assert asked(FollowTheMoney(ProportionalTracer), seen(payments, holds=holds, now=250)) == {
        "m1": 100
    }


def test_after_a_short_answer_it_waits_for_the_reports_to_catch_up() -> None:
    # The bank found only 200. The other 800 left, but that payment has not been reported yet.
    short = SeenHold("h1", "m1", 1_000, 200, 210, 200)
    rule = FollowTheMoney(ProportionalTracer)
    assert asked(rule, seen([SCAM], holds=[short], now=211)) == {}
    later = [SCAM, ("p1", 205, "m1", "m2", 800), ("other", 215, "x", "y", 5)]
    assert asked(rule, seen(later, holds=[short], now=230)) == {"m2": 800}


def test_e12_a_complaint_with_the_wrong_amount_still_finds_the_payment() -> None:
    wrong = SeenComplaint("c1", 100, "victim", "m1", 1_400)
    payments = [("old", 5, "victim", "m1", 20), SCAM]
    assert asked(FollowTheMoney(ProportionalTracer), seen(payments, [wrong])) == {"m1": 1_000}


def test_e12_a_complaint_naming_the_wrong_account_is_matched_by_amount() -> None:
    wrong = SeenComplaint("c1", 100, "victim", "someone", 1_000)
    assert asked(FollowTheMoney(ProportionalTracer), seen([SCAM], [wrong])) == {"m1": 1_000}


def test_a_complaint_that_matches_nothing_is_not_guessed_at() -> None:
    wrong = SeenComplaint("c1", 100, "victim", "someone", 77)
    assert asked(FollowTheMoney(ProportionalTracer), seen([SCAM], [wrong])) == {}


def test_a_late_complaint_and_news_in_pieces_give_the_same_answer_as_all_at_once() -> None:
    payments = [SCAM, ("p1", 20, "m1", "m2", 600), ("p2", 150, "m2", "m3", 150)]
    step_by_step = FollowTheMoney(ProportionalTracer)
    assert asked(step_by_step, seen(payments[:1], complaints=[], now=30)) == {}
    assert asked(step_by_step, seen(payments[:2], left=0, now=110)) == {}
    at_once = asked(FollowTheMoney(ProportionalTracer), seen(payments))
    assert asked(step_by_step, seen(payments)) == at_once


def test_freezing_everything_asks_for_all_the_money_in_every_traced_account() -> None:
    payments = [("in", 5, None, "shop", 9_700), SCAM, ("p1", 20, "m1", "shop", 300)]
    requests = asked(FreezeEverything(ProportionalTracer), seen(payments))
    assert requests.keys() == {"m1", "shop"}
    assert min(requests.values()) > 10**12


def test_rules_cannot_even_import_the_truth() -> None:
    folder = Path(muleit.policies.__file__).parent
    allowed = {
        "base": {"muleit.sim.observation"},
        "estimate": {"muleit.ledger.trail", "muleit.ledger.tracing", "muleit.sim.observation"},
        "rules": {
            "muleit.ledger.tracing",
            "muleit.policies.base",
            "muleit.policies.estimate",
            "muleit.sim.observation",
        },
    }
    for name, modules in allowed.items():
        tree = ast.parse((folder / f"{name}.py").read_text())
        found = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        found |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert {module for module in found if module.startswith("muleit")} <= modules


@pytest.mark.parametrize("method", METHODS)
def test_e06_a_shop_is_never_asked_for_more_than_the_traced_share(method) -> None:
    payments = [("in", 5, None, "shop", 9_700), SCAM, ("p1", 20, "m1", "shop", 300)]
    assert asked(FollowTheMoney(method), seen(payments))["shop"] == 300


@pytest.mark.parametrize("method", METHODS)
def test_e13_no_pointless_holds_when_all_the_money_has_gone(method) -> None:
    payments = [SCAM, ("cash", 20, "m1", None, 1_000)]
    for rule in (FollowTheMoney(method), FreezeEverything(method)):
        assert asked(rule, seen(payments)) == {}


def test_knowing_the_opening_balance_changes_where_the_money_seems_to_be() -> None:
    # The mule had 9,000 of its own, so only a tenth of the 1,000 it sends on is stolen.
    payments = [SCAM, ("p1", 20, "m1", "m2", 1_000)]
    hidden = seen(payments)
    shown = replace(hidden, openings=(("m1", 9_000), ("m2", 0), ("victim", 1_000)))
    assert asked(FollowTheMoney(ProportionalTracer), hidden) == {"m2": 1_000}
    assert asked(FollowTheMoney(ProportionalTracer), shown) == {"m1": 900, "m2": 100}


def test_with_balances_the_estimate_is_the_same_before_and_after_a_late_complaint() -> None:
    payments = [SCAM, ("p1", 20, "m1", "m2", 1_000)]
    openings = (("m1", 9_000), ("m2", 0), ("victim", 1_000))
    rule = FollowTheMoney(ProportionalTracer)
    assert asked(rule, replace(seen(payments, complaints=[]), openings=openings)) == {}
    assert asked(rule, replace(seen(payments), openings=openings)) == {"m1": 900, "m2": 100}

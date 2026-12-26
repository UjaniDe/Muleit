"""The sums here are done by hand, from the definitions in docs/m2-plan.md section 5."""

import numpy as np
import pytest

from muleit.eval.scoring import HeldPerson, Score, score_case, summarise
from muleit.ledger.tracing import FirstInFirstOutTracer, ProportionalTracer
from muleit.sim import settings
from muleit.sim.case import create_case
from muleit.sim.criminals import Tactic
from muleit.sim.events import PlaceHold
from muleit.sim.payments import HOUR
from muleit.sim.truth import Truth
from muleit.sim.world import Kind

SETTINGS = settings.load()
RUPEE = 100


def score(saved=0, left=100_000, stolen=200_000, paise_hours=0.0, held=()) -> Score:
    return Score(saved, left, stolen, paise_hours, tuple(held))


def test_money_saved_is_a_share_of_what_was_left_at_the_complaint() -> None:
    # The plan's example: 1,00,000 stolen, 60,000 left, 30,000 held, so 50%.
    assert score(30_000 * RUPEE, 60_000 * RUPEE, 100_000 * RUPEE).saved_share == 0.5


def test_the_headline_counts_every_case_equally_and_the_rupee_total_does_not() -> None:
    small, large = score(100, 100, 100), score(0, 900, 900)
    summary = summarise([small, large])
    assert summary["money_saved"] == 0.5
    assert summary["rupee_share_saved"] == 0.1


def test_harm_is_rupee_hours_against_the_money_left_for_a_day() -> None:
    # Rs 1,000 held for 24 hours is 24,000 rupee-hours. Rs 10,000 left x 24 is 2,40,000.
    one = score(left=10_000 * RUPEE, paise_hours=1_000 * RUPEE * 24)
    assert one.harm == pytest.approx(0.10)
    assert summarise([one])["harm"] == pytest.approx(0.10)


def test_harm_counts_every_case_equally_like_money_saved() -> None:
    small = score(left=100, paise_hours=100 * 24.0)
    large = score(left=9_900, paise_hours=0.0)
    summary = summarise([small, large])
    assert summary["harm"] == pytest.approx(0.5)
    assert summary["harm_in_rupees"] == pytest.approx(0.01)


def test_people_are_counted_per_hundred_cases_and_shops_apart() -> None:
    held = [
        HeldPerson("a", is_shop=False, hours=10, paise=500 * RUPEE, share_of_balance=0.5),
        HeldPerson("b", is_shop=True, hours=30, paise=100 * RUPEE, share_of_balance=0.1),
        HeldPerson("c", is_shop=False, hours=70, paise=900 * RUPEE, share_of_balance=1.0),
    ]
    summary = summarise([score(held=held), score()])
    assert summary["people_held_per_100_cases"] == 100
    assert summary["shops_held_per_100_cases"] == 50
    assert summary["hours_held_middle"] == 30
    assert summary["hours_held_longest"] == 70
    assert summary["held_over_24_hours_per_100_cases"] == 100
    assert summary["rupees_held_middle"] == 500
    assert summary["share_of_balance_held_middle"] == 0.5


def test_nobody_held_gives_no_middle_values() -> None:
    summary = summarise([score()])
    assert summary["people_held_per_100_cases"] == 0
    assert summary["hours_held_middle"] is None


def played(method, hold_on, amount=10**12, seed=90001, tactic=Tactic.WAIT, after=1):
    """One case with a single hold, `after` hours after the first complaint."""
    case = create_case(np.random.default_rng(seed), tactic, SETTINGS)
    truth = Truth(case.victim, method())
    case.simulation.listeners.append(truth)
    case.simulation.run_until(case.first_complaint)
    left = truth.totals().accounts + truth.totals().in_transit
    account = hold_on(case)
    time = case.first_complaint + after * HOUR
    case.simulation.schedule(PlaceHold(time, "h", "r", account, amount))
    case.simulation.run_until(case.end)
    return case, truth, score_case(case, truth, left), account


@pytest.mark.parametrize("method", [ProportionalTracer, FirstInFirstOutTracer])
def test_holding_a_mule_saves_money_and_harms_nobody(method) -> None:
    for seed in range(90001, 90030):
        case, truth, result, mule = played(method, lambda case: case.victim.paid_to, seed=seed)
        assert result.saved_paise == truth.held_stolen(mule)
        assert result.paise_hours == 0
        assert result.held == ()
        if result.saved_paise:
            assert 0 < result.saved_share <= 1
            break
    else:
        pytest.fail("No case had money left to hold.")


@pytest.mark.parametrize("kind", [Kind.PERSON, Kind.SHOP])
def test_holding_an_innocent_person_is_harm_until_the_case_ends(kind: Kind) -> None:
    def someone(case) -> str:
        return next(a.name for a in case.world.accounts if a.kind is kind and a.opening > 10**6)

    case, _, result, account = played(ProportionalTracer, someone, amount=50_000)
    hours = SETTINGS.hours_after_complaint - 1
    assert case.simulation.ledger.held(account) == 50_000
    assert result.paise_hours == pytest.approx(50_000 * hours)
    [person] = result.held
    assert (person.account, person.is_shop) == (account, kind is Kind.SHOP)
    assert (person.hours, person.paise) == (pytest.approx(hours), 50_000)
    assert 0 < person.share_of_balance <= 1


def test_e04_money_leaves_during_bank_delay() -> None:
    # The hold asks for far more than is there. What remains is held, and the rest is reported.
    case, _, _, account = played(ProportionalTracer, lambda case: case.victim.paid_to)
    landed = case.simulation.holds["r"]
    assert landed.applied < landed.requested == 10**12
    assert landed.applied == case.simulation.ledger.held(account)


def test_a_case_with_nothing_left_to_save_is_counted_but_not_averaged() -> None:
    # First in, first out can say so when the mule's own spending came after the stolen money.
    nothing = score(saved=0, left=0, paise_hours=2_400.0)
    summary = summarise([nothing, score(500, 1_000)])
    assert (summary["cases"], summary["cases_with_nothing_left"]) == (2, 1)
    assert summary["money_saved"] == 0.5
    assert summary["harm"] == 0  # it has no share to average, but its harm isn't lost
    assert summary["harm_in_rupees"] == pytest.approx(0.1)

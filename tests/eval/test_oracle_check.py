import pytest

from muleit.eval.oracle_check import best_with_hindsight, tiny_settings
from muleit.eval.play import play_oracle, prepare
from muleit.ledger.tracing import ProportionalTracer
from muleit.sim import settings
from muleit.sim.criminals import Tactic
from muleit.sim.events import PlaceHold
from muleit.sim.payments import MINUTE

TINY = tiny_settings(settings.load())
METHOD = ProportionalTracer


@pytest.fixture(scope="module")
def cases():
    seeds = (Tactic.FAN_OUT, 90007), (Tactic.SMALL_AMOUNTS, 90006)
    return [prepare(seed, tactic, TINY) for tactic, seed in seeds]


@pytest.fixture(scope="module")
def best(cases):
    """For each case, with no holds, one and two."""
    return [[best_with_hindsight(case, METHOD, holds) for holds in range(3)] for case in cases]


def test_tiny_cases_are_as_small_as_the_plan_says(cases) -> None:
    assert TINY.hold_requests == 2
    for prepared in cases:
        case, _ = prepared.copy(METHOD)
        assert prepared.is_scored
        assert 1 <= sum(account.kind.is_mule for account in case.world.accounts) <= 5


def test_the_oracle_never_beats_trying_everything_with_hindsight(cases, best) -> None:
    for case, (_, _, two) in zip(cases, best, strict=True):
        assert play_oracle(case, METHOD).saved_paise <= two.saved_paise


def test_more_holds_are_never_worse_and_none_saves_nothing(best) -> None:
    for none, one, two in best:
        assert (none.from_mules_paise, none.tried) == (0, 1)
        assert 0 < one.from_mules_paise <= two.from_mules_paise <= two.saved_paise
        assert 1 < one.tried < two.tried


def test_the_best_single_hold_is_at_least_as_good_as_any_moment_picked_by_hand(cases, best) -> None:
    # Asking for the first mule's money every half hour, without using the search's own moments.
    for prepared, (_, one, _) in zip(cases, best, strict=True):
        for half_hours in range(24):
            case, truth = prepared.copy(METHOD)
            simulation = case.simulation
            simulation.run_until(case.first_complaint + half_hours * 30 * MINUTE)
            for mule in sorted(truth.accounts):
                if amount := truth.stolen(mule) * (mule == case.victim.paid_to):
                    delay = case.bank_delays[simulation.banks[mule]]
                    simulation.schedule(PlaceHold(simulation.now + delay, "h", "h", mule, amount))
            simulation.run_until(case.end)
            assert sum(map(truth.held_stolen, truth.accounts)) <= one.from_mules_paise

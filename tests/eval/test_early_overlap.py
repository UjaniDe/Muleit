import pytest

from muleit.eval.early import EARLY_DAYS, PARTS, case_names
from muleit.eval.early_overlap import add_up, quick_exits
from muleit.eval.practice import LOCKED_FOR_THE_TEST
from muleit.sim import settings
from muleit.sim.criminals import TUNING_TACTICS, Tactic
from muleit.sim.payments import DAY


def test_no_two_cases_share_a_seed_and_sealed_tactics_are_never_used() -> None:
    names = [
        name for part in PARTS for tactic in TUNING_TACTICS for name in case_names(part, tactic)
    ]
    seeds = {seed for seed, _ in names}
    assert len(names) == len(seeds) == 2_700
    assert 50_000 <= min(seeds) and max(seeds) < 56_000 < LOCKED_FOR_THE_TEST
    with pytest.raises(ValueError):
        case_names("answer", Tactic.SHOP)


def test_quick_exits_are_counted_for_each_group() -> None:
    found = quick_exits(
        case_names("training", Tactic.FAN_OUT)[0], settings.load(), 7 * DAY, EARLY_DAYS
    )
    assert found["innocent people"][0] > found["innocent quick movers"][0] > 0
    assert all(0 <= quick <= arrived for arrived, quick in found.values())


def test_adding_up_the_cases() -> None:
    cases = [
        {"innocent people": (10, 2), "mules, stolen money": (2, 1)},
        {"innocent people": (10, 1), "shops": (5, 0), "mules, stolen money": (2, 0)},
    ]
    result = add_up(cases)
    assert result["groups"]["innocent people"]["share_passed_on_within_an_hour"] == 0.15
    assert result["share_of_quick_exits_that_are_innocent"] == 0.75

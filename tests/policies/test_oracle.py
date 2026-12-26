from dataclasses import replace

import pytest

from muleit.policies.oracle import Oracle, chance_still_there, worth_keeping_back
from muleit.sim import settings
from muleit.sim.payments import HOUR, MINUTE

SETTINGS = settings.load()


def test_the_usual_middle_time_gives_an_even_chance() -> None:
    middle, _ = SETTINGS.mule_delay_minutes
    chance = chance_still_there(0, round(middle * MINUTE), SETTINGS)
    assert chance == pytest.approx(0.5, abs=0.001)


def test_the_chance_matches_what_the_bank_data_says() -> None:
    # 28% gone in 15 minutes, 53% in an hour. See docs/decisions/0006-timing-sources.md
    assert 1 - chance_still_there(0, 15 * MINUTE, SETTINGS) == pytest.approx(0.28, abs=0.01)
    assert 1 - chance_still_there(0, HOUR, SETTINGS) == pytest.approx(0.53, abs=0.01)


def test_money_that_has_stayed_long_is_likely_to_stay_longer() -> None:
    fresh, old = (chance_still_there(age, HOUR, SETTINGS) for age in (0, 24 * HOUR))
    assert fresh < old < 1


def test_the_plans_example_prefers_the_slow_account() -> None:
    # A has 50,000 and usually empties in 10 minutes. B has 20,000 and usually empties in a day.
    width = 1.0
    quick = replace(SETTINGS, mule_delay_minutes=(10, width))
    slow = replace(SETTINGS, mule_delay_minutes=(24 * 60, width))
    a = 50_000 * chance_still_there(0, HOUR, quick)
    b = 20_000 * chance_still_there(0, HOUR, slow)
    assert b > a


def test_nothing_is_kept_back_when_there_are_requests_to_spare() -> None:
    # Two other places are worth a request, and nothing is on the move, so a third is spare.
    assert worth_keeping_back([500, 300], on_the_move=0, usual_chance=0.3, requests_left=3) == 0


def test_the_last_request_waits_for_something_better() -> None:
    assert worth_keeping_back([500, 300], on_the_move=0, usual_chance=0.3, requests_left=1) == 500


def test_money_on_the_move_will_need_requests_later() -> None:
    # It stops somewhere, and a request there works 3 times in 10. If not, it moves again.
    keep = [
        worth_keeping_back([], on_the_move=1_000, usual_chance=0.3, requests_left=left)
        for left in (1, 2, 3)
    ]
    assert keep == pytest.approx([300, 210, 147])


def test_the_oracle_is_not_a_rule() -> None:
    # It takes the truth, so it can't be passed where a rule is expected by accident.
    assert not hasattr(Oracle, "decide")

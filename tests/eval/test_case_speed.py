import numpy as np
import pytest

from muleit.eval.case_speed import measure, story, where_the_money_is
from muleit.sim import settings
from muleit.sim.case import create_case
from muleit.sim.criminals import Tactic
from muleit.sim.events import Withdraw
from muleit.sim.payments import DAY

SETTINGS = settings.load()


def test_every_tactic_is_measured_on_the_same_seeds() -> None:
    result = measure(cases=2, first_seed=5, settings=SETTINGS)
    assert set(result) == {tactic.value for tactic in Tactic}
    for numbers in result.values():
        assert numbers["cases"] == 2
        assert 0 < numbers["seconds_middle"] <= numbers["seconds_slowest"]
    assert len({numbers["scam_rupees_middle"] for numbers in result.values()}) == 1


@pytest.mark.parametrize("tactic", Tactic)
def test_every_rupee_is_in_exactly_one_place_at_the_complaint(tactic: Tactic) -> None:
    for seed in range(8):
        case = create_case(np.random.default_rng(seed), tactic, SETTINGS)
        case.simulation.run_until(case.first_complaint)
        places = where_the_money_is(case)
        assert set(places) == {"out", "at_shops", "still_to_move", "kept_by_mules"}
        assert sum(places.values()) == pytest.approx(1)
        assert min(places.values()) >= 0
        out = sum(
            e.amount
            for e in case.simulation.done
            if isinstance(e, Withdraw) and e in case.criminal.attempted
        )
        assert places["out"] == out / case.victim.amount


def test_nothing_has_moved_when_the_scam_payment_is_made() -> None:
    case = create_case(np.random.default_rng(3), Tactic.CHAIN, SETTINGS)
    case.simulation.run_until(case.victim.time)
    assert where_the_money_is(case)["still_to_move"] == 1


def test_nothing_is_left_to_move_once_the_criminal_is_finished() -> None:
    for tactic in Tactic:
        case = create_case(np.random.default_rng(3), tactic, SETTINGS)
        case.simulation.run_until(case.end + 365 * DAY)
        places = where_the_money_is(case)
        assert places["still_to_move"] == 0
        # What each mule kept, up to 5% at each step, and notes too small for the cash machine.
        assert 0 < places["kept_by_mules"] < 0.3


def test_a_story_starts_with_the_scam_and_is_in_order() -> None:
    case = create_case(np.random.default_rng(3), Tactic.FAN_OUT, SETTINGS)
    case.simulation.run_until(case.end)
    lines = story(case)
    assert lines[0]["what"] == "victim pays"
    assert lines[0]["rupees"] == case.victim.amount / 100
    minutes = [line["minutes_after_scam"] for line in lines]
    assert minutes == sorted(minutes)
    assert "complaint" in {line["what"] for line in lines}

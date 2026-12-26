import numpy as np

from muleit.eval.case_speed import describe, measure, story
from muleit.sim import settings
from muleit.sim.case import create_case
from muleit.sim.criminals import Tactic
from muleit.sim.events import Withdraw

SETTINGS = settings.load()


def test_every_tactic_is_measured_on_the_same_seeds() -> None:
    result = measure(cases=2, first_seed=5, settings=SETTINGS)
    assert set(result) == {tactic.value for tactic in Tactic}
    for numbers in result.values():
        assert numbers["cases"] == 2
        assert 0 < numbers["seconds_middle"] <= numbers["seconds_slowest"]
    assert len({numbers["scam_rupees_middle"] for numbers in result.values()}) == 1


def test_money_already_out_is_counted_only_up_to_the_complaint() -> None:
    case = create_case(np.random.default_rng(3), Tactic.CHAIN, SETTINGS)
    case.simulation.run_until(case.end)
    done = {event.event_id for event in case.simulation.done}
    out = sum(
        e.amount
        for e in case.criminal.attempted
        if isinstance(e, Withdraw) and e.event_id in done and e.time <= case.first_complaint
    )
    assert describe(case)["out_before_complaint"] == out / case.victim.amount


def test_a_story_starts_with_the_scam_and_is_in_order() -> None:
    case = create_case(np.random.default_rng(3), Tactic.FAN_OUT, SETTINGS)
    case.simulation.run_until(case.end)
    lines = story(case)
    assert lines[0]["what"] == "victim pays"
    assert lines[0]["rupees"] == case.victim.amount / 100
    minutes = [line["minutes_after_scam"] for line in lines]
    assert minutes == sorted(minutes)
    assert "complaint" in {line["what"] for line in lines}

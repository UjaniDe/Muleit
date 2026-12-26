from dataclasses import replace

import pytest

from muleit.eval.play import finish_oracle, play_oracle, play_rule, prepare
from muleit.ledger.tracing import ProportionalTracer
from muleit.policies.base import HoldRequest
from muleit.policies.rules import DoNothing, FirstAccount, FollowTheMoney
from muleit.sim import settings
from muleit.sim.criminals import Tactic
from muleit.sim.payments import MINUTE
from muleit.sim.scam import Complaint

SETTINGS = settings.load()
SEEDS = range(90001, 90011)


class Recorder:
    """Asks for one hold on the first account named, and keeps everything it is shown."""

    def __init__(self, requests: int = 1) -> None:
        self.shown = []
        self.requests = requests

    def decide(self, observation):
        self.shown.append(observation)
        if len(self.shown) > 1:
            return []
        return [HoldRequest(observation.complaints[0].paid_to, 100)] * self.requests


@pytest.fixture(scope="module")
def cases():
    return [prepare(seed, Tactic.WAIT, SETTINGS) for seed in SEEDS]


def test_the_same_case_and_rule_give_the_same_score(cases) -> None:
    for case in cases[:3]:
        first, second = (
            play_rule(case, lambda _: FollowTheMoney(ProportionalTracer), ProportionalTracer)
            for _ in range(2)
        )
        assert first == second


def test_doing_nothing_saves_nothing_and_harms_nobody(cases) -> None:
    for case in cases:
        score = play_rule(case, lambda _: DoNothing(), ProportionalTracer)
        assert (score.saved_paise, score.paise_hours, score.held) == (0, 0, ())


def test_a_rule_first_acts_at_a_complaint_and_only_hears_news_after(cases) -> None:
    for case in cases[:3]:
        rule = Recorder()
        play_rule(case, lambda _, rule=rule: rule, ProportionalTracer)
        times = [seen.now for seen in rule.shown]
        assert times[0] == rule.shown[0].complaints[0].time
        assert times == sorted(set(times))
        delay = SETTINGS.reporting_delay_minutes * MINUTE
        assert all(seen.payments[-1].time + delay <= seen.now for seen in rule.shown)
        # Nothing is skipped: each payment is seen the moment it is reported.
        reports = {p.time + delay for p in rule.shown[-1].payments}
        assert {t for t in reports if t > times[0]} <= set(times)


def test_a_hold_takes_the_banks_time_and_is_then_reported(cases) -> None:
    low, high = SETTINGS.bank_delay_minutes
    delays = set()
    for case in cases[:4]:
        rule = Recorder()
        play_rule(case, lambda _, rule=rule: rule, ProportionalTracer)
        [hold] = rule.shown[-1].holds
        assert low * MINUTE <= hold.landed - hold.asked <= high * MINUTE
        assert hold.applied <= hold.requested == 100
        waiting = [seen for seen in rule.shown[1:] if seen.now < hold.landed]
        assert all(seen.holds[0].applied is None for seen in waiting)
        assert rule.shown[-1].requests_left == SETTINGS.hold_requests - 1
        delays.add(hold.landed - hold.asked)
    assert len(delays) > 1


def test_nobody_can_ask_for_more_than_the_limit(cases) -> None:
    with pytest.raises(ValueError, match="requests"):
        play_rule(cases[0], lambda _: Recorder(requests=11), ProportionalTracer)


def test_whether_a_case_counts_is_decided_before_anyone_acts() -> None:
    found = [prepare(seed, Tactic.FAN_OUT, SETTINGS) for seed in SEEDS]
    assert {case.is_scored for case in found} == {True, False}
    assert all(case.left[ProportionalTracer] > 0 for case in found if case.is_scored)


def test_new_random_streams_did_not_change_the_old_cases(cases) -> None:
    # Different bank delays must not change what the criminal does.
    slow = replace(SETTINGS, bank_delay_minutes=(400, 500))
    other = prepare(SEEDS[0], Tactic.WAIT, slow)
    assert other.left == cases[0].left


def test_the_oracle_holds_only_stolen_money_and_waits_for_the_victim(cases) -> None:
    for case in cases[:5]:
        finished = finish_oracle(case, ProportionalTracer)
        assert all(ask.time >= finished.case.first_complaint for ask in finished.asked)
        assert len(finished.asked) <= SETTINGS.hold_requests
        assert all(0 < ask.amount <= ask.stolen_there for ask in finished.asked)


def test_the_oracle_stays_inside_the_harm_budget_in_every_case() -> None:
    for tactic in (Tactic.SHOP, Tactic.WAIT):
        for seed in SEEDS:
            case = prepare(seed, tactic, SETTINGS)
            if case.is_scored:
                assert play_oracle(case, ProportionalTracer).harm <= SETTINGS.harm_budget


def test_the_oracle_saves_more_than_nothing_and_gives_the_same_score_twice(cases) -> None:
    scores = [play_oracle(case, ProportionalTracer) for case in cases]
    assert sum(score.saved_paise for score in scores) > 0
    assert play_oracle(cases[0], ProportionalTracer) == scores[0]


def test_e10_a_hold_after_a_false_complaint_counts_as_harm() -> None:
    always = replace(SETTINGS, false_complaint_chance=1.0)
    harmed = 0
    for seed in SEEDS:
        prepared = prepare(seed, Tactic.WAIT, always)
        case, _ = prepared.copy(ProportionalTracer)
        case.simulation.run_until(case.end)
        people = {a.name for a in case.world.accounts if not a.kind.is_mule}
        falsely_named = {
            event.paid_to
            for event in case.simulation.done
            if isinstance(event, Complaint) and event.account != case.victim.account
        }
        score = play_rule(prepared, lambda _: FirstAccount(percent=100), ProportionalTracer)
        held = {person.account for person in score.held}
        if held & falsely_named & people:
            harmed += 1
            assert score.paise_hours > 0
    assert harmed > 0

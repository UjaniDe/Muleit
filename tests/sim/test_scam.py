"""The scam payment and what the victim reports. Criminals are tested in test_criminals.py."""

from dataclasses import replace

import numpy as np
import pytest

from muleit.sim import settings
from muleit.sim.case import Case, create_case
from muleit.sim.criminals import Tactic
from muleit.sim.events import Deposit, SettleTransfer, StartTransfer
from muleit.sim.observation import observe
from muleit.sim.payments import DAY, HOUR, Payment
from muleit.sim.scam import Complaint, Victim, draw_complaint_delay
from muleit.sim.world import Kind

SETTINGS = settings.load()
HONEST = replace(
    SETTINGS, wrong_complaint_chance=0.0, repeat_complaint_chance=0.0, false_complaint_chance=0.0
)


def play(seed: int, chosen: settings.Settings = HONEST) -> Case:
    case = create_case(np.random.default_rng(seed), Tactic.FAN_OUT, chosen)
    case.simulation.run_until(case.end)
    return case


def complaints(case: Case) -> list[Complaint]:
    return [event for event in case.simulation.done if isinstance(event, Complaint)]


def scam_payment(case: Case) -> Payment:
    [payment] = [e for e in case.simulation.done if e.event_id == case.victim.payment.event_id]
    return payment


def test_the_same_seed_gives_the_same_case() -> None:
    first, second = play(1, SETTINGS), play(1, SETTINGS)
    assert first.world == second.world
    assert first.simulation.done == second.simulation.done
    assert first.simulation.done != play(2, SETTINGS).simulation.done


@pytest.mark.parametrize("seed", range(20))
def test_an_innocent_person_pays_a_mule_the_full_amount(seed: int) -> None:
    case = play(seed)
    kinds = {account.name: account.kind for account in case.world.accounts}
    payment = scam_payment(case)
    assert kinds[payment.source] is Kind.PERSON
    assert kinds[payment.dest].is_mule
    assert payment.amount == case.victim.amount
    assert payment.time // DAY == SETTINGS.normal_days


def test_scam_sizes_follow_the_published_figures() -> None:
    # RBI: 45% of frauds were above Rs 10,000.
    rng = np.random.default_rng(1)
    amounts = np.array(
        [Victim("a", "b", DAY, ["c"], own, HONEST).amount for own in rng.spawn(5_000)]
    )
    assert np.mean(amounts > 1_000_000) == pytest.approx(0.45, abs=0.02)


def test_a_true_complaint_matches_the_payment_and_comes_after_it() -> None:
    delays = []
    for seed in range(60):
        case = play(seed)
        [complaint], payment = complaints(case), scam_payment(case)
        assert (complaint.account, complaint.paid_to, complaint.amount) == (
            payment.source,
            payment.dest,
            payment.amount,
        )
        assert complaint.time == case.first_complaint
        assert case.end == complaint.time + SETTINGS.hours_after_complaint * HOUR
        delays.append((complaint.time - payment.time) / HOUR)
    assert min(delays) > 0
    # Late ones happen too, sometimes after days.
    assert max(delays) > 24


def test_complaint_times_follow_the_published_curve() -> None:
    rng = np.random.default_rng(1)
    hours = np.array([draw_complaint_delay(rng, SETTINGS) / HOUR for _ in range(20_000)])
    for time, share in SETTINGS.complaint_curve[:-1]:
        assert np.mean(hours <= time) == pytest.approx(share, abs=0.01)
    # The chart stops at two weeks, before everyone has complained.
    last, share = SETTINGS.complaint_curve[-1]
    assert max(hours) == last
    assert np.mean(hours < last) == pytest.approx(share, abs=0.01)


def test_e10_a_false_complaint_names_a_real_payment_that_was_not_a_scam() -> None:
    found = 0
    for seed in range(20):
        case = play(seed, replace(HONEST, false_complaint_chance=1.0))
        false = [c for c in complaints(case) if c.account != case.victim.account]
        made = {
            (e.source, e.dest, e.amount)
            for e in case.simulation.done
            if isinstance(e, Payment) and e.event_id != case.victim.payment.event_id
        }
        kinds = {account.name: account.kind for account in case.world.accounts}
        for complaint in false:
            assert (complaint.account, complaint.paid_to, complaint.amount) in made
            assert kinds[complaint.account] is Kind.PERSON
        assert len(false) <= 1
        found += len(false)
    assert found >= 15


def test_e11_a_repeated_complaint_has_the_same_details_and_a_new_id() -> None:
    for seed in range(20):
        first, second = complaints(play(seed, replace(HONEST, repeat_complaint_chance=1.0)))
        assert second.time > first.time
        assert second.event_id != first.event_id
        assert replace(second, time=first.time, event_id=first.event_id) == first


def test_e12_a_wrong_complaint_names_the_wrong_account_or_amount() -> None:
    wrong_accounts = wrong_amounts = 0
    for seed in range(40):
        case = play(seed, replace(HONEST, wrong_complaint_chance=1.0))
        [complaint], payment = complaints(case), scam_payment(case)
        wrong_account = complaint.paid_to != payment.dest
        wrong_amount = complaint.amount != payment.amount
        assert wrong_account != wrong_amount
        assert complaint.paid_to in case.simulation.banks
        assert complaint.paid_to != payment.source
        assert complaint.amount > 0
        wrong_accounts += wrong_account
        wrong_amounts += wrong_amount
    assert min(wrong_accounts, wrong_amounts) >= 10


def test_a_rule_sees_a_complaint_at_once_and_nothing_that_says_it_is_wrong() -> None:
    case = play(1)
    [complaint] = complaints(case)
    assert not observe(case.simulation, complaint.time - 1, SETTINGS).complaints
    [seen] = observe(case.simulation, complaint.time, SETTINGS).complaints
    assert vars(seen) == {
        "complaint_id": complaint.event_id,
        "time": complaint.time,
        "account": complaint.account,
        "paid_to": complaint.paid_to,
        "amount": complaint.amount,
    }


def test_the_scam_does_not_change_what_anyone_else_tries_to_do() -> None:
    small, large = (
        play(3, replace(HONEST, scam_amount=(amount, 0.1))) for amount in (10_000, 90_000_000)
    )

    def tried_by_others(case: Case):
        events = [*case.simulation.done, *case.simulation.refused]
        criminal = [event.event_id for event in case.criminal.attempted]
        skip = {scam_payment(case).event_id, *(c.event_id for c in complaints(case)), *criminal}
        return {
            e.event_id: e
            for e in events
            if not isinstance(e, SettleTransfer) and e.event_id not in skip
        }

    assert tried_by_others(small) == tried_by_others(large)


def test_a_case_never_creates_or_loses_money() -> None:
    case = play(4, SETTINGS)
    totals = case.simulation.ledger.totals()
    assert totals.accounts + totals.in_transit + totals.left == totals.start + totals.added
    assert totals.added == sum(e.amount for e in case.simulation.done if isinstance(e, Deposit))
    assert any(isinstance(e, StartTransfer) for e in case.simulation.done)

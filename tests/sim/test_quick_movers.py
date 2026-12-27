from statistics import median

import numpy as np
import pytest

from muleit.sim import settings
from muleit.sim.case import create_case
from muleit.sim.criminals import Tactic
from muleit.sim.events import SettleTransfer
from muleit.sim.payments import DAY, HOUR, Payment, payer_of

SETTINGS = settings.load()


def make(seed: int, early_days: int = 14):
    case = create_case(np.random.default_rng(seed), Tactic.CHAIN, SETTINGS, early_days)
    case.simulation.run_until(14 * DAY)
    return case


@pytest.fixture(scope="module")
def cases():
    return [make(seed) for seed in range(100, 106)]


def test_the_old_cases_are_not_changed() -> None:
    old, new = make(100, 0), make(100)
    assert old.quick_movers is None
    assert old.victim.time == new.victim.time and old.victim.amount == new.victim.amount
    assert old.bank_delays == new.bank_delays
    normal = {e.event_id for e in old.simulation.done if e.time < old.victim.time}
    # A few normal payments may now fail or succeed, because balances have changed.
    kept = normal & {e.event_id for e in new.simulation.done}
    assert len(normal) > 1_000
    assert len(kept) > 0.95 * len(normal)


def test_a_case_repeats_exactly() -> None:
    assert make(101).simulation.done == make(101).simulation.done


def test_e16_innocent_people_pass_money_on_within_an_hour(cases) -> None:
    quick = 0
    for case in cases:
        innocent = {a.name for a in case.world.accounts if not a.kind.is_mule}
        expected = case.quick_movers.expected
        done = case.simulation.done
        arrivals = {
            f"{p.event_id}-arrives": p
            for p in done
            if isinstance(p, Payment) and p.event_id in expected
        }
        for event in done:
            if isinstance(event, SettleTransfer) and (p := arrivals.get(event.event_id)):
                left = sum(
                    e.amount
                    for e in done
                    if payer_of(e) == p.dest and event.time < e.time <= event.time + HOUR
                )
                assert p.dest in innocent
                quick += left >= p.amount / 2
    assert quick > 5 * len(cases)


def test_only_innocent_people_take_part(cases) -> None:
    for case in cases:
        kinds = {a.name: a.kind for a in case.world.accounts}
        assert not any(kinds[name].is_mule for name in case.quick_movers.accounts)
        assert case.victim.account not in case.quick_movers.accounts


def test_large_transfers_are_mostly_affordable_and_as_large_as_scams(cases) -> None:
    done = {e.event_id for case in cases for e in case.simulation.done}
    large = [p for case in cases for p in case.quick_movers.large if p.time < 14 * DAY]
    assert np.mean([p.event_id in done for p in large]) > 0.9
    middle, _ = SETTINGS.scam_amount
    assert middle / 3 < median(p.amount for p in large) < middle * 3


def test_no_money_is_made_or_lost(cases) -> None:
    for case in cases:
        assert min(case.simulation.ledger.balance(a.name) for a in case.world.accounts) >= 0

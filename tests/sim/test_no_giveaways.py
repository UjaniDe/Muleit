"""Scam payments may be found by what the criminal does, never by how the simulator made them.

This is the lesson of M1, where the way the data was built gave some answers away.
"""

import re
from collections import defaultdict

import numpy as np
import pytest

from muleit.sim import settings
from muleit.sim.case import create_case
from muleit.sim.criminals import Tactic
from muleit.sim.observation import SeenPayment, observe
from muleit.sim.payments import DAY, HOUR, MINUTE, SECOND, Channel

SETTINGS = settings.load()


@pytest.fixture(scope="module")
def cases():
    return [
        (create_case(np.random.default_rng(seed), tactic, SETTINGS), tactic)
        for tactic in Tactic
        for seed in range(100, 145)
    ]


@pytest.fixture(scope="module")
def seen(cases) -> dict[str, list[SeenPayment]]:
    """Everything a rule sees by the end of each case, split by the truth it can't see."""
    groups = defaultdict(list)
    for case, _ in cases:
        case.simulation.run_until(case.end)
        scam = {case.victim.payment.event_id, *(e.event_id for e in case.criminal.attempted)}
        payments = observe(case.simulation, case.end, SETTINGS).payments
        assert list(payments) == sorted(payments, key=lambda p: p.time)
        for payment in payments:
            groups["scam" if payment.payment_id in scam else "normal"].append(payment)
    assert len(groups["scam"]) > 1_000
    return groups


def compare(seen, share_of, tolerance: float = 0.02) -> None:
    """The share of payments with some property must be the same for scam and normal ones."""
    scam, normal = (np.mean([share_of(p) for p in seen[group]]) for group in ("scam", "normal"))
    assert scam == pytest.approx(normal, abs=tolerance)


def test_ids_look_the_same(seen) -> None:
    for group in seen.values():
        assert all(re.fullmatch(r"[0-9a-f]{16}", payment.payment_id) for payment in group)
        # Evenly spread, so neither sorting by ID nor breaking a tie by ID tells them apart.
        places = [int(payment.payment_id, 16) / 2**64 for payment in group]
        assert np.mean(places) == pytest.approx(0.5, abs=0.03)
        assert np.std(places) == pytest.approx(12**-0.5, abs=0.02)


def test_ids_do_not_follow_the_order_of_payments(seen) -> None:
    for group in seen.values():
        times = [payment.time for payment in group]
        places = [int(payment.payment_id, 16) / 2**64 for payment in group]
        assert abs(np.corrcoef(times, places)[0, 1]) < 0.08


def test_account_names_look_the_same(cases) -> None:
    mules, others = [], []
    for case, _ in cases:
        for n, account in enumerate(case.world.accounts):
            assert account.name == f"a{n:04}"
            (mules if account.kind.is_mule else others).append(n)
    assert np.mean(mules) == pytest.approx(np.mean(others), rel=0.05)


@pytest.mark.parametrize("unit", [100, 1_000, 10_000])
def test_transfers_are_rounded_the_same_way(seen, unit: int) -> None:
    transfers = {
        # An amount below Rs 100 is always in the lower part of its hundred, which is about its size
        # and not its rounding. Tiny scams split many ways have more of those.
        name: [p for p in group if p.channel and p.amount >= 100_000]
        for name, group in seen.items()
    }
    compare(transfers, lambda payment: payment.amount % unit == 0)
    compare(transfers, lambda payment: payment.amount % unit < unit / 2, tolerance=0.05)


def test_cash_always_comes_in_whole_notes(seen) -> None:
    for group in seen.values():
        cash = [p for p in group if p.dest is None and p.channel is None]
        assert cash
        assert all(payment.amount % 10_000 == 0 for payment in cash)


def test_clock_times_look_the_same(seen) -> None:
    for unit in (SECOND, MINUTE):
        compare(seen, lambda payment, unit=unit: payment.time % unit < unit / 2, tolerance=0.05)
        assert not [p for p in seen["scam"] if p.time % unit == 0]


def test_every_kind_of_scam_payment_is_also_made_by_ordinary_people(seen) -> None:
    def shape(payment: SeenPayment):
        return payment.source is None, payment.dest is None, payment.channel

    normal = {shape(payment) for payment in seen["normal"]}
    scam = {shape(payment) for payment in seen["scam"]}
    assert scam <= normal
    assert (False, True, Channel.INSTANT) in scam  # out of the 5 banks by transfer


def test_every_hour_of_the_day_has_ordinary_payments(seen) -> None:
    assert {payment.time % DAY // HOUR for payment in seen["normal"]} == set(range(24))


def test_nobody_goes_over_a_daily_limit(cases, seen) -> None:
    for case, _ in cases:
        instant, cash = defaultdict(int), defaultdict(int)
        for payment in observe(case.simulation, case.end, SETTINGS).payments:
            key = payment.source, payment.time // DAY
            if payment.channel is Channel.INSTANT:
                instant[key] += payment.amount
            elif payment.channel is None and payment.source:
                cash[key] += payment.amount
        assert max(instant.values()) <= SETTINGS.instant_day_limit
        assert max(cash.values()) <= SETTINGS.cash_day_limit


def test_new_payees_and_payments_after_the_first_week_are_common_anyway(cases, seen) -> None:
    # In the days when the scam happens, ordinary people pay new accounts too.
    new = total = 0
    for case, _ in cases:
        scam = {case.victim.payment.event_id, *(e.event_id for e in case.criminal.attempted)}
        known = set()
        for payment in observe(case.simulation, case.end, SETTINGS).payments:
            if payment.source and payment.dest and payment.payment_id not in scam:
                pair = payment.source, payment.dest
                if payment.time >= SETTINGS.normal_days * DAY:
                    total += 1
                    new += pair not in known
                known.add(pair)
    assert new / total > 0.2

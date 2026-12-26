from dataclasses import fields, replace

import numpy as np
import pytest

from muleit.ledger import Ledger
from muleit.sim import settings
from muleit.sim.actors import OwnAccount
from muleit.sim.case import Case, create_case
from muleit.sim.criminals import TUNING_TACTICS, Tactic
from muleit.sim.events import EventQueue, PlaceHold, SettleTransfer, Withdraw
from muleit.sim.payments import DAY, HOUR, SECOND, Outside, Payment, payer_of
from muleit.sim.simulation import Simulation
from muleit.sim.world import Account, Kind, World

SETTINGS = settings.load()
SEEDS = range(6)
EVERYTHING = 10**12


def make(seed: int, tactic: Tactic) -> Case:
    return create_case(np.random.default_rng(seed), tactic, SETTINGS)


def play(seed: int, tactic: Tactic) -> Case:
    case = make(seed, tactic)
    case.simulation.run_until(case.end)
    return case


def play_out(seed: int, tactic: Tactic) -> Case:
    """Run past the end of the case, for tests about a tactic's shape. Some mules move slowly."""
    case = make(seed, tactic)
    case.simulation.run_until(case.end + 365 * DAY)
    return case


def moves(case: Case) -> list[Payment]:
    """Transfers between accounts that the criminal got through."""
    done = {event.event_id for event in case.simulation.done}
    return [e for e in case.criminal.attempted if isinstance(e, Payment) and e.event_id in done]


def exits(case: Case) -> list[Withdraw]:
    done = {event.event_id for event in case.simulation.done}
    return [e for e in case.criminal.attempted if isinstance(e, Withdraw) and e.event_id in done]


# What each tactic does


@pytest.mark.parametrize("seed", SEEDS)
def test_fan_out_splits_the_money_at_once_and_each_mule_takes_it_out(seed: int) -> None:
    case = play_out(seed, Tactic.FAN_OUT)
    first = case.victim.paid_to
    sent = moves(case)
    low, high = SETTINGS.fan_out
    assert {payment.source for payment in sent} == {first}
    assert low <= len(sent) == len({payment.dest for payment in sent}) <= high
    assert sent[-1].time - sent[0].time <= len(sent) * SETTINGS.seconds_between[1] * SECOND
    assert sum(p.amount for p in sent) >= case.victim.amount * (1 - SETTINGS.mule_cut[1]) - 1
    assert {payer_of(e) for e in exits(case)} <= {payment.dest for payment in sent}


@pytest.mark.parametrize("seed", SEEDS)
def test_chain_passes_it_from_mule_to_mule_and_each_keeps_a_cut(seed: int) -> None:
    case = play_out(seed, Tactic.CHAIN)
    sent = moves(case)
    path = [case.victim.paid_to, *(payment.dest for payment in sent)]
    assert [payment.source for payment in sent] == path[:-1]
    assert SETTINGS.layers[0] <= len(path) == len(set(path)) <= SETTINGS.layers[1]
    amounts = [case.victim.amount, *(payment.amount for payment in sent)]
    for before, after in zip(amounts, amounts[1:], strict=False):
        assert before * (1 - SETTINGS.mule_cut[1]) - 1 <= after <= before
    assert {payer_of(e) for e in exits(case)} <= {path[-1]}


@pytest.mark.parametrize("seed", SEEDS)
def test_small_amounts_go_to_many_mules_in_small_payments(seed: int) -> None:
    case = play(seed, Tactic.SMALL_AMOUNTS)
    sent = moves(case)
    low, high = SETTINGS.small_payment
    assert {payment.source for payment in sent} == {case.victim.paid_to}
    assert len(sent) <= SETTINGS.most_payments
    if len(sent) < SETTINGS.most_payments:
        # The last one is whatever is left over.
        assert all(low <= payment.amount <= high for payment in sent[:-1])
        assert sent[-1].amount <= high
    assert len(sent) == 1 or len({payment.dest for payment in sent}) > 1


def test_a_huge_scam_does_not_become_thousands_of_payments() -> None:
    huge = replace(SETTINGS, scam_amount=(500_000_000, 0.1))
    case = create_case(np.random.default_rng(1), Tactic.SMALL_AMOUNTS, huge)
    case.simulation.run_until(case.end)
    assert len(moves(case)) == SETTINGS.most_payments


@pytest.mark.parametrize("seed", SEEDS)
def test_shop_mix_spends_the_money_at_innocent_shops(seed: int) -> None:
    case = play(seed, Tactic.SHOP)
    kinds = {account.name: account.kind for account in case.world.accounts}
    sent = moves(case)
    first = case.victim.paid_to
    assert all(kinds[p.dest].is_mule for p in sent if p.source == first)
    assert all(kinds[p.dest] is Kind.SHOP for p in sent if p.source != first)
    assert not exits(case)


def test_wait_leaves_the_money_alone_then_fans_out() -> None:
    waits = []
    for seed in range(15):
        case = play(seed, Tactic.WAIT)
        if sent := moves(case):
            waits.append((sent[0].time - case.victim.payment.arrives) / HOUR)
            assert {payment.source for payment in sent} == {case.victim.paid_to}
            assert sent[-1].time - sent[0].time < HOUR
    assert len(waits) > 10
    assert min(waits) > 2
    assert np.median(waits) == pytest.approx(SETTINGS.wait_hours[0], rel=0.5)


def test_mules_move_money_as_fast_as_rusi_measured() -> None:
    criminal = make(1, Tactic.CHAIN).criminal
    minutes = np.array([criminal.draw_delay() / (60 * SECOND) for _ in range(20_000)])
    assert np.mean(minutes <= 15) == pytest.approx(0.28, abs=0.01)
    assert np.mean(minutes <= 60) == pytest.approx(0.53, abs=0.01)
    assert np.mean(minutes > 24 * 60) < 0.15


def test_thai_speed_changes_only_how_long_a_mule_keeps_the_money() -> None:
    fast = settings.with_thai_speed(SETTINGS)
    assert fast.mule_delay_minutes == SETTINGS.thai_mule_delay_minutes
    assert replace(fast, mule_delay_minutes=SETTINGS.mule_delay_minutes) == SETTINGS


def test_two_tactics_are_never_used_for_tuning() -> None:
    assert {tactic for tactic in Tactic if tactic.kept_back} == {Tactic.SHOP, Tactic.WAIT}
    assert set(TUNING_TACTICS) == {Tactic.FAN_OUT, Tactic.CHAIN, Tactic.SMALL_AMOUNTS}


# What every tactic must obey


@pytest.mark.parametrize("tactic", Tactic)
def test_the_same_seed_gives_the_same_case_and_only_the_tactic_differs(tactic: Tactic) -> None:
    first, second = play(1, tactic), play(1, tactic)
    assert first.simulation.done == second.simulation.done

    def tried_by_others(case: Case):
        own = {event.event_id for event in case.criminal.attempted}
        events = [*case.simulation.done, *case.simulation.refused]
        return {
            e.event_id: e
            for e in events
            if e.event_id not in own and not isinstance(e, SettleTransfer)
        }

    assert first.world == play(1, Tactic.FAN_OUT).world
    assert tried_by_others(first) == tried_by_others(play(1, Tactic.FAN_OUT))


@pytest.mark.parametrize("tactic", Tactic)
def test_only_mules_move_the_money_and_never_more_than_was_taken(tactic: Tactic) -> None:
    taken_out = 0
    for seed in SEEDS:
        case = play(seed, tactic)
        mules = {account.name for account in case.world.accounts if account.kind.is_mule}
        assert {payer_of(event) for event in case.criminal.attempted} <= mules
        assert sum(event.amount for event in exits(case)) <= case.victim.amount
        taken_out += bool(exits(case))
        # Without holds, nothing the criminal tries should fail.
        assert not {e.event_id for e in case.simulation.refused} & {
            e.event_id for e in case.criminal.attempted
        }
    # The shop tactic ends in the shops' accounts instead.
    assert bool(taken_out) is (tactic is not Tactic.SHOP)


@pytest.mark.parametrize("tactic", Tactic)
def test_a_hold_changes_nothing_until_a_payment_fails(tactic: Tactic) -> None:
    free = play(1, tactic)
    first = free.victim.paid_to
    held = make(1, tactic)
    hold = PlaceHold(free.victim.payment.arrives, "hold", "request", first, EVERYTHING)
    held.simulation.schedule(hold)
    held.simulation.run_until(held.end)

    tried = held.criminal.attempted
    assert tried[0] == free.criminal.attempted[0]
    refused = {event.event_id for event in held.simulation.refused}
    assert all(event.event_id in refused for event in tried)
    # Several payments may fail before the first second try. That one is some earlier payment's
    # money going to another mule. When it fails too, the account is given up.
    *failed, second_try = tried
    [original] = [event for event in failed if event.amount == second_try.amount]
    assert second_try.dest != original.dest
    assert {payer_of(event) for event in tried} == {first}


def test_when_one_mule_is_blocked_the_others_carry_on_without_it() -> None:
    free = play(2, Tactic.FAN_OUT)
    blocked = moves(free)[0]
    held = make(2, Tactic.FAN_OUT)
    hold = PlaceHold(blocked.arrives, "hold", "request", blocked.dest, EVERYTHING)
    held.simulation.schedule(hold)
    held.simulation.run_until(held.end)

    from_blocked = [e for e in held.criminal.attempted if payer_of(e) == blocked.dest]
    assert len(from_blocked) == 2  # take it out, then try another mule
    assert isinstance(from_blocked[1], Payment)
    # Every other mule that was paid still takes its money out.
    paid = {payment.dest for payment in moves(held)}
    assert {payer_of(e) for e in exits(held)} == paid - {blocked.dest}
    last_try = from_blocked[1].time
    assert blocked.dest not in {p.dest for p in moves(held) if p.time > last_try}


def test_a_criminal_is_never_told_about_holds() -> None:
    assert [field.name for field in fields(OwnAccount)] == ["balance", "instant_left", "cash_left"]
    case = make(1, Tactic.CHAIN)
    heard: list[dict[str, OwnAccount]] = []
    listen = case.criminal.arrived
    case.criminal.arrived = lambda payment, now, own: heard.append(own) or listen(payment, now, own)
    arrives = play(1, Tactic.CHAIN).victim.payment.arrives
    first = case.victim.paid_to
    case.simulation.schedule(PlaceHold(arrives - HOUR // 60, "hold", "request", first, EVERYTHING))
    case.simulation.run_until(arrives)
    assert case.simulation.ledger.held(first) > 0
    assert heard[-1][first].balance == case.simulation.ledger.balance(first)


@pytest.mark.parametrize("tactic", Tactic)
def test_a_criminal_has_no_way_to_reach_the_world(tactic: Tactic) -> None:
    def inside(thing, seen: set[int]):
        if id(thing) in seen:
            return
        seen.add(id(thing))
        yield thing
        children = []
        if isinstance(thing, dict):
            children = [*thing.keys(), *thing.values()]
        elif isinstance(thing, list | tuple | set | frozenset):
            children = list(thing)
        elif type(thing).__module__.startswith("muleit"):
            children = list(vars(thing).values()) if hasattr(thing, "__dict__") else []
        for child in children:
            yield from inside(child, seen)

    criminal = play(1, tactic).criminal
    hidden = (Simulation, Ledger, World, Account, EventQueue)
    assert not [thing for thing in inside(criminal, set()) if isinstance(thing, hidden)]


def test_e13_a_complaint_can_arrive_after_everything_has_left() -> None:
    gone = 0
    for seed in range(20):
        case = play(seed, Tactic.CHAIN)
        out = exits(case)
        gone += bool(out) and max(event.time for event in out) < case.first_complaint
    assert gone


def test_money_leaves_both_as_cash_and_by_transfer() -> None:
    kinds = {type(event) for seed in range(20) for event in exits(play(seed, Tactic.CHAIN))}
    assert kinds == {Withdraw, Outside}

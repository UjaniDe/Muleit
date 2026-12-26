from dataclasses import replace

import numpy as np
import pytest

from muleit.sim import settings
from muleit.sim.events import Deposit, PlaceHold, SettleTransfer, Withdraw
from muleit.sim.payments import DAY, HOUR, MINUTE, SECOND, Channel, Payment, normal_events
from muleit.sim.simulation import Simulation
from muleit.sim.world import Kind, World, create_world

SETTINGS = settings.load()
WEEK = SETTINGS.normal_days * DAY


def make(seed: int = 1, chosen: settings.Settings = SETTINGS):
    world_rng, payments_rng = np.random.default_rng(seed).spawn(2)
    world = create_world(world_rng, chosen)
    return world, normal_events(world, payments_rng, chosen)


def run(world: World, events) -> Simulation:
    simulation = Simulation(world)
    for event in events:
        simulation.schedule(event)
    simulation.run_until(WEEK + DAY)
    return simulation


def payments(events, channel: Channel) -> list[Payment]:
    return [e for e in events if isinstance(e, Payment) and e.channel is channel]


def daily_totals(events) -> dict[tuple[str, int], int]:
    totals: dict[tuple[str, int], int] = {}
    for event in events:
        key = (event.source if isinstance(event, Payment) else event.account, event.time // DAY)
        totals[key] = totals.get(key, 0) + event.amount
    return totals


def test_the_same_seed_gives_the_same_week_and_another_seed_does_not() -> None:
    assert make(1) == make(1)
    assert make(1)[1] != make(2)[1]
    first, second = run(*make(1)), run(*make(1))
    assert first.done == second.done
    assert first.refused == second.refused


def test_every_event_is_inside_the_week_and_in_waking_hours() -> None:
    first, last = SETTINGS.waking_hours
    for event in make()[1]:
        assert 0 <= event.time < WEEK
        assert first * HOUR <= event.time % DAY < last * HOUR


def test_instant_payments_arrive_within_seconds() -> None:
    low, high = SETTINGS.instant_seconds
    sent = payments(make()[1], Channel.INSTANT)
    assert sent
    assert all(low * SECOND <= p.arrives - p.time <= high * SECOND for p in sent)


def test_batch_payments_wait_for_the_next_half_hour() -> None:
    sent = payments(make()[1], Channel.BATCH)
    assert sent
    for payment in sent:
        batch = (payment.time // (30 * MINUTE) + 1) * 30 * MINUTE
        assert batch <= payment.arrives <= batch + 2 * HOUR


def test_daily_limits_hold_for_instant_transfers_and_cash() -> None:
    # Big payments, so that both limits really matter.
    big = replace(SETTINGS, person_payment=(6e6, 1.0), withdrawal=(1.5e6, 0.7), withdrawals_a_day=2)
    events = make(1, big)[1]
    instant = daily_totals(payments(events, Channel.INSTANT))
    cash = daily_totals([e for e in events if isinstance(e, Withdraw)])
    assert big.instant_day_limit * 0.9 < max(instant.values()) <= big.instant_day_limit
    assert big.cash_day_limit * 0.9 < max(cash.values()) <= big.cash_day_limit


def test_the_average_payment_matches_its_source() -> None:
    amounts = []
    for seed in range(10):
        world, events = make(seed)
        shops = {account.name for account in world.accounts if account.kind is Kind.SHOP}
        amounts += [e.amount for e in events if isinstance(e, Payment) and e.source not in shops]
    # Large payments are rare and swing the average, so allow 10%.
    assert np.mean(amounts) == pytest.approx(SETTINGS.person_payment[0], rel=0.1)


def test_no_money_appears_or_vanishes() -> None:
    world, events = make()
    simulation = run(world, events)
    assert all(type(event.amount) is int for event in events)
    totals = simulation.ledger.totals()
    assert totals.start == sum(account.opening for account in world.accounts)
    assert totals.accounts + totals.in_transit + totals.left == totals.start + totals.added
    assert totals.in_transit == 0  # every batch has arrived a day later
    done = simulation.done
    assert totals.added == sum(e.amount for e in done if isinstance(e, Deposit)) > 0
    assert totals.left == sum(e.amount for e in done if isinstance(e, Withdraw)) > 0


def test_people_can_afford_most_of_what_they_try() -> None:
    # Real people rarely try to pay money they don't have. 10% is a loose limit, not a target.
    for seed in range(5):
        world, events = make(seed)
        assert len(run(world, events).refused) < 0.1 * len(events)


def test_only_payments_that_were_made_arrive() -> None:
    simulation = run(*make())
    made = {e.transfer_id for e in simulation.done if isinstance(e, Payment)}
    arrived = [e.transfer_id for e in simulation.done if isinstance(e, SettleTransfer)]
    assert sorted(arrived) == sorted(made)
    assert not [e for e in simulation.refused if isinstance(e, SettleTransfer)]


def test_stopping_halfway_changes_nothing() -> None:
    world, events = make()
    straight, paused = run(world, events), Simulation(world)
    for event in events:
        paused.schedule(event)
    for day in range(SETTINGS.normal_days + 1):
        paused.run_until(day * DAY)
        assert all(event.time <= day * DAY for event in paused.done)
    paused.run_until(WEEK + DAY)
    assert paused.done == straight.done


def test_a_hold_does_not_change_what_anyone_tries_to_do() -> None:
    world, events = make()
    blocked = next(e.source for e in events if isinstance(e, Payment) and e.time > DAY)
    hold = PlaceHold(DAY, "hold", "request", blocked, 10**12)
    before, after = run(world, events), run(world, [*events, hold])

    def tried(simulation: Simulation):
        everything = [*simulation.done, *simulation.refused]
        own = [e for e in everything if not isinstance(e, SettleTransfer | PlaceHold)]
        return sorted(own, key=lambda event: event.order)

    assert tried(before) == tried(after) == sorted(events, key=lambda event: event.order)
    assert before.done != after.done  # the hold did stop something


def test_busier_shops_do_not_change_what_people_do() -> None:
    world, events = make()
    busy = make(1, replace(SETTINGS, shop_payments_a_day=9.0))[1]
    shops = {account.name for account in world.accounts if account.kind is Kind.SHOP}

    def by_shops(some, wanted: bool):
        # Event IDs start with the name of the account that acts.
        return [e for e in some if (e.event_id.split("-")[0] in shops) is wanted]

    assert by_shops(events, False) == by_shops(busy, False)
    assert len(by_shops(busy, True)) > 2 * len(by_shops(events, True))


def test_mules_look_like_ordinary_people_before_the_scam() -> None:
    world, events = make()
    innocent = World(
        tuple(replace(a, kind=Kind.PERSON) if a.kind.is_mule else a for a in world.accounts)
    )
    assert normal_events(innocent, np.random.default_rng(1).spawn(2)[1], SETTINGS) == events

from dataclasses import FrozenInstanceError, astuple, fields, is_dataclass, replace

import numpy as np
import pytest

from muleit.sim import settings
from muleit.sim.events import Deposit, SettleTransfer, Withdraw
from muleit.sim.observation import Observation, Observer, SeenComplaint, SeenPayment, observe
from muleit.sim.payments import DAY, MINUTE, Channel, Outside, Payment, normal_events
from muleit.sim.simulation import Simulation
from muleit.sim.world import Kind, World, create_world

SETTINGS = settings.load()
DELAY = SETTINGS.reporting_delay_minutes * MINUTE
NOW = 3 * DAY + DAY // 2


def world_from(seed: int) -> World:
    return create_world(np.random.default_rng(seed).spawn(2)[0], SETTINGS)


def run(world: World, seed: int) -> Simulation:
    simulation = Simulation(world, SETTINGS)
    for event in normal_events(world, np.random.default_rng(seed).spawn(2)[1], SETTINGS, 7):
        simulation.schedule(event)
    simulation.run_until(NOW)
    return simulation


def everything_inside(thing):
    """Every value that can be reached from `thing`, however deep."""
    yield thing
    if is_dataclass(thing):
        for field in fields(thing):
            yield from everything_inside(getattr(thing, field.name))
    elif isinstance(thing, tuple):
        for item in thing:
            yield from everything_inside(item)


@pytest.mark.parametrize("seed", range(3))
def test_a_rule_can_never_see_who_is_a_mule(seed: int) -> None:
    # Clear every mule's name, change nothing else, and a rule must see exactly the same thing.
    world = world_from(seed)
    cleared = World(
        tuple(replace(a, kind=Kind.PERSON) if a.kind.is_mule else a for a in world.accounts)
    )
    assert cleared != world
    seen = observe(run(world, seed), NOW, SETTINGS)
    assert seen.payments
    assert seen == observe(run(cleared, seed), NOW, SETTINGS)


def test_an_observation_holds_only_plain_values() -> None:
    # So there is no path from it back to the world, the ledger or a random generator.
    seen = observe(run(world_from(1), 1), NOW, SETTINGS)
    allowed = {Observation, SeenPayment, SeenComplaint, Channel, tuple, str, int, type(None)}
    assert {type(thing) for thing in everything_inside(seen)} <= allowed


def test_an_observation_cannot_be_changed() -> None:
    seen = observe(run(world_from(1), 1), NOW, SETTINGS)
    with pytest.raises(FrozenInstanceError):
        seen.now = 0
    with pytest.raises(FrozenInstanceError):
        seen.payments[0].amount = 0


def test_payments_are_seen_only_after_the_reporting_delay() -> None:
    simulation = run(world_from(1), 1)
    made = [e for e in simulation.done if not isinstance(e, SettleTransfer)]
    payment = next(e for e in made if e.time > DAY)

    def ids(now: int) -> set[str]:
        return {seen.payment_id for seen in observe(simulation, now, SETTINGS).payments}

    assert payment.event_id not in ids(payment.time + DELAY - 1)
    assert payment.event_id in ids(payment.time + DELAY)
    assert ids(NOW) == {e.event_id for e in made if e.time + DELAY <= NOW}


def test_refused_payments_are_not_seen() -> None:
    simulation = run(world_from(1), 1)
    refused = {event.event_id for event in simulation.refused}
    assert refused
    assert not refused & {p.payment_id for p in observe(simulation, NOW, SETTINGS).payments}


def test_what_is_seen_matches_what_happened() -> None:
    world = world_from(1)
    simulation = run(world, 1)
    bank = {account.name: account.bank for account in world.accounts}
    seen = {p.payment_id: astuple(p) for p in observe(simulation, NOW, SETTINGS).payments}
    checked = set()
    for e in simulation.done:
        if e.event_id not in seen:
            continue
        if isinstance(e, Payment):
            sides = (e.source, e.dest, bank[e.source], bank[e.dest], e.amount, e.channel)
        elif isinstance(e, Outside):
            sides = (e.account, None, bank[e.account], None, e.amount, e.channel)
        elif isinstance(e, Withdraw):
            sides = (e.account, None, bank[e.account], None, e.amount, None)
        else:
            sides = (None, e.account, None, bank[e.account], e.amount, None)
        assert seen[e.event_id] == (e.event_id, e.time, *sides)
        checked.add(type(e))
    assert checked == {Payment, Outside, Withdraw, Deposit}


def test_looking_changes_nothing() -> None:
    simulation = run(world_from(1), 1)
    before = list(simulation.done), simulation.ledger.totals()
    assert observe(simulation, NOW, SETTINGS) == observe(simulation, NOW, SETTINGS)
    assert (simulation.done, simulation.ledger.totals()) == before


def test_the_future_cannot_be_asked_for() -> None:
    with pytest.raises(ValueError, match="run"):
        observe(run(world_from(1), 1), NOW + 1, SETTINGS)


def test_balances_before_the_first_report_are_shown_unless_hidden() -> None:
    world = world_from(1)
    simulation = run(world, 1)
    shown = Observer(simulation, SETTINGS).look(NOW)
    hidden = Observer(simulation, SETTINGS, show_balances=False).look(NOW)
    assert dict(shown.openings) == {a.name: a.opening for a in world.accounts}
    assert hidden == replace(shown, openings=())

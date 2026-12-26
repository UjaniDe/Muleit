"""Puts one case together: the world, a week of normal life, one scam and what follows."""

from dataclasses import dataclass, replace

import numpy as np

from muleit.sim.criminals import CRIMINALS, Criminal, Tactic
from muleit.sim.events import Event
from muleit.sim.payments import DAY, HOUR, MINUTE, draw_time, normal_events, payer_of
from muleit.sim.scam import MistakenCustomer, Victim
from muleit.sim.settings import Settings
from muleit.sim.simulation import Simulation
from muleit.sim.world import Kind, World, create_world


@dataclass(frozen=True)
class Case:
    """The whole truth about one case. Rules must never be given this, only `observe`."""

    world: World
    simulation: Simulation
    tactic: Tactic
    victim: Victim
    criminal: Criminal
    first_complaint: int
    """When the victim first complains."""
    end: int
    bank_delays: tuple[int, ...]
    """How long each bank takes to carry out a hold."""
    score_rng: np.random.Generator
    """For the made-up mule scores, so that every rule gets the same ones."""


def create_case(rng: np.random.Generator, tactic: Tactic, settings: Settings) -> Case:
    """Everything is ready but nothing has run. Use `case.simulation.run_until`.

    Each part gets its own random stream. The order here must not change, or old seeds would give
    different cases. A new stream goes at the end, which leaves the others as they were.
    """
    streams = rng.spawn(8)
    world_rng, normal_rng, choice_rng, victim_rng, mistaken_rng, criminal_rng = streams[:6]
    bank_rng, score_rng = streams[6:]
    world = create_world(world_rng, settings)
    names = [account.name for account in world.accounts]
    people = [account.name for account in world.accounts if account.kind is Kind.PERSON]
    shops = [account.name for account in world.accounts if account.kind is Kind.SHOP]
    mules = [account.name for account in world.accounts if account.kind.is_mule]

    payer, mistaken = (people[n] for n in choice_rng.choice(len(people), 2, replace=False))
    first_mule = mules[choice_rng.integers(len(mules))]
    others = [name for name in names if name not in (payer, first_mule)]
    scam_time = draw_time(choice_rng, settings.normal_days, settings) + 1
    victim = Victim(payer, first_mule, scam_time, others, victim_rng, settings)
    first_complaint = victim.complaints[0].time
    end = first_complaint + settings.hours_after_complaint * HOUR

    normal = normal_events(world, normal_rng, settings, end // DAY + 1)
    world = _give_savings(world, victim, normal)
    simulation = Simulation(world, settings)
    for event in normal:
        simulation.schedule(event)
    simulation.add_actor(victim)
    simulation.schedule(victim.start())
    criminal = CRIMINALS[tactic](
        mules, shops, payer, first_mule, victim.amount, criminal_rng, settings
    )
    simulation.add_actor(criminal)
    if mistaken_rng.random() < settings.false_complaint_chance:
        start = int(mistaken_rng.integers(scam_time))
        simulation.add_actor(MistakenCustomer(mistaken, start, mistaken_rng, settings))
    low, high = settings.bank_delay_minutes
    delays = bank_rng.integers(low * MINUTE, high * MINUTE + 1, size=settings.banks)
    return Case(
        world=world,
        simulation=simulation,
        tactic=tactic,
        victim=victim,
        criminal=criminal,
        first_complaint=first_complaint,
        end=end,
        bank_delays=tuple(int(delay) for delay in delays),
        score_rng=score_rng,
    )


def _give_savings(world: World, victim: Victim, normal: list[Event]) -> World:
    """The victim must have the money that is taken, after everything they spend before it.

    Added to the opening balance. A deposit just before the scam would be a clue. A rule may see the
    balance, but it says nothing about who the mules are.
    """
    spent = sum(
        event.amount
        for event in normal
        if event.time <= victim.time and payer_of(event) == victim.account
    )
    return World(
        tuple(
            replace(a, opening=a.opening + spent + victim.amount) if a.name == victim.account else a
            for a in world.accounts
        )
    )

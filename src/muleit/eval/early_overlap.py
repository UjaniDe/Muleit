"""Do innocent people pass money on as quickly as mules? Run before any rule or model.

    uv run python -m muleit.eval.early overlap --out runs/

If only mules did, "money leaving soon" would give them away in our world but not in a real one.
"""

from collections import Counter, defaultdict

import numpy as np

from muleit.ledger.tracing import ProportionalTracer
from muleit.sim.case import create_case
from muleit.sim.criminals import Tactic
from muleit.sim.events import Deposit, Event, SettleTransfer
from muleit.sim.payments import DAY, HOUR, Payment, payer_of
from muleit.sim.settings import Settings
from muleit.sim.simulation import Simulation
from muleit.sim.truth import Truth
from muleit.sim.world import Kind

SMALLEST = 50_000
"""Rs 500. Below this, one coffee can look like passing money on."""


def quick_exits(
    name: tuple[int, Tactic], settings: Settings, normal_from: int, early_days: int
) -> dict[str, tuple[int, int]]:
    """For each group: how many times money arrived, and after how many of those at least half as
    much left the account within the next hour."""
    seed, tactic = name
    case = create_case(np.random.default_rng(seed), tactic, settings, early_days)
    simulation = case.simulation
    truth = Truth(case.victim, ProportionalTracer())
    kinds = {account.name: account.kind for account in case.world.accounts}
    expected = case.quick_movers.expected
    payments: dict[str, Payment] = {}
    arrivals: list[tuple[str, str, int, int]] = []
    out: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)

    def listen(event: Event, simulation: Simulation) -> None:
        truth(event, simulation)
        if payer := payer_of(event):
            out[payer].append((event.time, event.amount))
        if isinstance(event, Payment):
            payments[event.transfer_id] = event
        elif isinstance(event, Deposit):
            add(event.account, event.time, event.amount, event.event_id)
        elif isinstance(event, SettleTransfer):
            payment = payments.pop(event.transfer_id)
            add(payment.dest, event.time, payment.amount, payment.event_id)

    def add(account: str, time: int, amount: int, event_id: str) -> None:
        if amount < SMALLEST:
            return
        if kinds[account].is_mule:
            if truth.last_arrival.get(account) == time and time < case.first_complaint:
                arrivals.append(("mules, stolen money", account, time, amount))
        elif normal_from <= time < early_days * DAY:
            shop = kinds[account] is Kind.SHOP
            arrivals.append(("shops" if shop else "innocent people", account, time, amount))
            if event_id in expected:
                arrivals.append(("innocent quick movers", account, time, amount))

    simulation.listeners.append(listen)
    simulation.run_until(max(case.first_complaint, early_days * DAY) + HOUR)
    came, left = Counter(), Counter()
    for group, account, time, amount in arrivals:
        gone = sum(paid for when, paid in out[account] if time < when <= time + HOUR)
        came[group] += 1
        left[group] += gone >= amount / 2
    return {group: (came[group], left[group]) for group in came}


def add_up(found: list[dict[str, tuple[int, int]]]) -> dict:
    came, left = Counter(), Counter()
    for case in found:
        for group, (arrived, quick) in case.items():
            came[group] += arrived
            left[group] += quick
    innocent = left["innocent people"] + left["shops"]
    return {
        "groups": {
            group: {
                "arrivals_per_case": came[group] / len(found),
                "quick_exits_per_case": left[group] / len(found),
                "share_passed_on_within_an_hour": left[group] / came[group],
            }
            for group in sorted(came)
        },
        "share_of_quick_exits_that_are_innocent": innocent
        / (innocent + left["mules, stolen money"]),
    }

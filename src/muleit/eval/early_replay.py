"""Plays a case once with nobody acting, then works out what stopping some payments would save.

Assumes that every check is right: a stopped scam payment stays stopped, and a stopped innocent
payment goes an hour later. Nothing else in the case changes, so criminals don't react.
"""

from dataclasses import dataclass

import numpy as np

from muleit.ledger.tracing import ProportionalTracer
from muleit.ledger.trail import MoneyTrail
from muleit.policies.early import COLUMNS, describe
from muleit.sim.bank_view import BankView, PaymentObservation
from muleit.sim.case import create_case
from muleit.sim.criminals import Tactic
from muleit.sim.events import Deposit, Event, SettleTransfer, Withdraw
from muleit.sim.mule_scores import draw_scores
from muleit.sim.payments import DAY, HOUR, Payment
from muleit.sim.settings import Settings
from muleit.sim.simulation import Simulation
from muleit.sim.truth import Truth


@dataclass(frozen=True)
class _Step:
    """One movement in an account that stolen money may have reached."""

    kind: type
    name: str
    source: str
    dest: str
    amount: int
    balances: tuple[tuple[str, int], ...] = ()
    """Of both accounts just before."""
    row: int = -1
    """Its place in `payments`, if stopping it could save anything."""


@dataclass(frozen=True)
class EarlyCase:
    payments: np.ndarray
    """What the bank saw of each payment, one row each, with `COLUMNS`."""
    hour: np.ndarray
    """Hour of the day. Only for the shortcut test, never a model input."""
    innocent: np.ndarray
    """Paid by an innocent account in the 7 days where harm is counted. The others carry stolen
    money, from the victim or a mule, before the complaint."""
    stolen_share: np.ndarray
    """How much of each payment was stolen, from 0 to 1. For training and scoring only."""
    stolen_paise: int
    steps: tuple[_Step, ...]


def record(
    name: tuple[int, Tactic], settings: Settings, early_days: int, keep_innocent: float = 1.0
) -> EarlyCase:
    """`keep_innocent` keeps only that share of innocent payments, to train on less."""
    seed, tactic = name
    case = create_case(np.random.default_rng(seed), tactic, settings, early_days)
    scores = draw_scores(case.score_rng, case.world, settings.mule_score_auc, settings)
    mules = {account.name for account in case.world.accounts if account.kind.is_mule}
    first_day = settings.normal_days * DAY
    pick = np.random.default_rng([seed, 1])
    truth = Truth(case.victim, ProportionalTracer())
    rows: list[list[float]] = []
    hours: list[int] = []
    innocent: list[bool] = []
    shares: list[float] = []
    steps: list[_Step] = []
    on_the_way: dict[str, Payment] = {}

    def asked(seen: PaymentObservation, event: Event) -> None:
        simulation = case.simulation
        scam = case.victim.payment is not None and event.event_id == case.victim.payment.event_id
        before = truth.stolen(seen.payer)
        truth(event, simulation)
        stolen = event.amount if scam else before - truth.stolen(seen.payer)
        carries = scam or (seen.payer in mules and stolen > 0)
        in_time = event.time < case.first_complaint
        is_innocent = not scam and seen.payer not in mules
        row = -1
        if (carries and in_time) or (
            is_innocent
            and first_day <= event.time < early_days * DAY
            and pick.random() < keep_innocent
        ):
            row = len(rows)
            rows.append(describe(seen))
            hours.append(event.time % DAY // HOUR)
            innocent.append(is_innocent)
            shares.append(stolen / event.amount)
        if seen.payee:
            on_the_way[event.transfer_id] = event
        if event.time >= case.victim.time and in_time:
            useful = row if carries else -1
            balances = [(seen.payer, seen.balance)]
            if seen.payee:
                balances.append((seen.payee, simulation.ledger.balance(seen.payee)))
            steps.append(
                _Step(
                    Payment if seen.payee else Withdraw,
                    "scam" if scam else event.event_id,
                    seen.payer,
                    seen.payee or "",
                    event.amount,
                    tuple(balances),
                    useful,
                )
            )

    view = BankView(scores, asked)

    def listen(event: Event, simulation: Simulation) -> None:
        view(event, simulation)  # passes payments on to `asked`, which tells the truth
        if isinstance(event, Deposit | SettleTransfer):
            truth(event, simulation)
            if isinstance(event, Deposit):
                step = _Step(Deposit, event.event_id, "", event.account, event.amount)
            else:
                payment = on_the_way.pop(event.transfer_id)
                scam = case.victim.payment and payment.event_id == case.victim.payment.event_id
                name = "scam" if scam else payment.event_id
                step = _Step(SettleTransfer, name, "", payment.dest, payment.amount)
            if case.victim.time <= event.time < case.first_complaint:
                steps.append(step)

    case.simulation.listeners.append(listen)
    case.simulation.run_until(max(case.first_complaint, early_days * DAY))
    reached = truth.accounts
    return EarlyCase(
        payments=np.array(rows, dtype=np.float32).reshape(-1, len(COLUMNS)),
        hour=np.array(hours, dtype=np.float32),
        innocent=np.array(innocent, dtype=bool),
        stolen_share=np.array(shares, dtype=np.float32),
        stolen_paise=case.victim.amount,
        steps=tuple(s for s in steps if {s.source, s.dest} & reached),
    )


def replay(case: EarlyCase, stopped: np.ndarray) -> tuple[int, int]:
    """Stolen paise kept from the criminal, and how many right alerts it took.

    The stolen part of a stopped payment is taken out of the tracing at once, so the same rupee
    can't be saved again further on.
    """
    if not stopped[~case.innocent].any():
        return 0, 0
    trail = MoneyTrail(ProportionalTracer())
    saved = alerts = 0
    for step in case.steps:
        if step.kind is SettleTransfer:
            trail.arrive(step.name, step.dest, step.amount)
        elif step.kind is Deposit:
            trail.come_in(step.dest, step.amount)
        elif step.row >= 0 and stopped[step.row]:
            if step.name == "scam":
                return step.amount, 1
            before = sum(trail.stolen(step.source).values())
            trail.leave(step.source, step.amount)
            found = before - sum(trail.stolen(step.source).values())
            saved += found
            alerts += found > 0
        elif step.kind is Withdraw:
            trail.leave(step.source, step.amount)
        else:
            balances = dict(step.balances)
            trail.pay(
                step.name,
                step.source,
                step.dest,
                step.amount,
                lambda account, balances=balances: (balances[account], 0),
                "scam" if step.name == "scam" else None,
            )
    return saved, alerts

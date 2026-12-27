"""Plays one player through one case.

Each case is run once up to the first complaint and copied from there, so every player starts from
exactly the same moment, and that part isn't worked out again for each of them.
"""

import pickle
from collections.abc import Callable
from dataclasses import dataclass
from math import inf

import numpy as np

from muleit.eval.case_speed import where_the_money_is
from muleit.eval.scoring import Score, score_case
from muleit.ledger.tracing import FirstInFirstOutTracer, ProportionalTracer, Tracer
from muleit.policies.base import HoldRequest, Rule
from muleit.policies.oracle import Oracle
from muleit.sim.case import Case, create_case
from muleit.sim.criminals import Tactic
from muleit.sim.events import PlaceHold
from muleit.sim.observation import Observer, SeenHold
from muleit.sim.scam import Complaint
from muleit.sim.settings import Settings
from muleit.sim.truth import Truth

METHODS = ProportionalTracer, FirstInFirstOutTracer
RuleMaker = Callable[[Case], Rule]
"""Takes the case because some rules need its made-up mule scores. The rule itself must be given
nothing else from it."""


@dataclass(frozen=True)
class PreparedCase:
    seed: int
    tactic: Tactic
    settings: Settings
    is_scored: bool
    """The criminal still had stolen money to move at the victim's first complaint. Found with no
    player in the case, so it is the same for everyone. Otherwise the case is too late."""
    left: dict[type[Tracer], int]
    """Stolen money still in the system at that moment."""
    saved: bytes

    def copy(self, method: type[Tracer]) -> tuple[Case, Truth]:
        case, truths = pickle.loads(self.saved)  # only ever our own bytes, made in this process
        case.simulation.listeners.append(truths[method])
        return case, truths[method]


def prepare(seed: int, tactic: Tactic, settings: Settings) -> PreparedCase:
    case = create_case(np.random.default_rng(seed), tactic, settings)
    truths = {method: Truth(case.victim, method()) for method in METHODS}
    simulation = case.simulation
    simulation.listeners += truths.values()
    first = _first_complaint_from_anyone(case)
    simulation.listeners.clear()
    saved = pickle.dumps((case, truths), pickle.HIGHEST_PROTOCOL)
    simulation.listeners += truths.values()
    simulation.run_until(max(first, case.first_complaint))
    totals = {method: truth.totals() for method, truth in truths.items()}
    return PreparedCase(
        seed=seed,
        tactic=tactic,
        settings=settings,
        is_scored=where_the_money_is(case)["still_to_move"] > 0,
        left={method: total.accounts + total.in_transit for method, total in totals.items()},
        saved=saved,
    )


def _first_complaint_from_anyone(case: Case) -> int:
    """Runs the case up to it. A rule can't act before this, because it has nothing to act on."""
    simulation, looked_at = case.simulation, 0
    while True:
        simulation.run_until(simulation.next_time)
        for event in simulation.done[looked_at:]:
            if isinstance(event, Complaint):
                return simulation.now
        looked_at = len(simulation.done)


class Desk:
    """Passes hold requests to the banks, which take time, and counts them."""

    def __init__(self, case: Case, settings: Settings) -> None:
        self._case = case
        self._limit = settings.hold_requests
        self._asked: list[PlaceHold] = []
        self._asked_at: list[int] = []

    @property
    def requests_left(self) -> int:
        return self._limit - len(self._asked)

    def ask(self, requests: list[HoldRequest]) -> None:
        if len(requests) > self.requests_left:
            raise ValueError("More hold requests than the limit allows.")
        simulation = self._case.simulation
        for request in requests:
            name = f"hold-{len(self._asked)}"
            delay = self._case.bank_delays[simulation.banks[request.account]]
            event = PlaceHold(simulation.now + delay, name, name, request.account, request.amount)
            simulation.schedule(event)
            self._asked.append(event)
            self._asked_at.append(simulation.now)

    def holds(self) -> tuple[SeenHold, ...]:
        landed = self._case.simulation.holds
        return tuple(
            SeenHold(
                request_id=event.request_id,
                account=event.account,
                requested=event.amount,
                asked=asked,
                landed=landed[event.request_id].time if event.request_id in landed else None,
                applied=landed[event.request_id].applied if event.request_id in landed else None,
            )
            for event, asked in zip(self._asked, self._asked_at, strict=True)
        )


def play_rule(
    prepared: PreparedCase,
    make_rule: RuleMaker,
    method: type[Tracer],
    show_balances: bool = True,
) -> Score:
    """`method` decides which money counts as stolen when the case is scored."""
    case, truth = prepared.copy(method)
    simulation, settings = case.simulation, prepared.settings
    rule = make_rule(case)
    desk, observer = Desk(case, settings), Observer(simulation, settings, show_balances)
    news = True
    while desk.requests_left:  # with none left, there is nothing more to decide
        if news:
            seen = observer.look(simulation.now, desk.holds(), desk.requests_left)
            desk.ask(rule.decide(seen))
        report = observer.next_report
        moment = min(t for t in (report, simulation.next_time, case.end) if t is not None)
        if moment >= case.end:
            break
        before = len(simulation.done)
        simulation.run_until(moment)
        news = moment == report or any(
            isinstance(event, Complaint | PlaceHold) for event in simulation.done[before:]
        )
    simulation.run_until(case.end)
    return score_case(case, truth, prepared.left[method])


@dataclass(frozen=True)
class Asked:
    """One request by the oracle, for checking it."""

    time: int
    amount: int
    stolen_there: int
    is_mule: bool


@dataclass(frozen=True)
class FinishedOracle:
    case: Case
    score: Score
    asked: list[Asked]
    charged: float
    """The harm the oracle allowed for. Never less than the harm it did."""


def play_oracle(prepared: PreparedCase, method: type[Tracer], room: float = inf) -> Score:
    return finish_oracle(prepared, method, room).score


def finish_oracle(
    prepared: PreparedCase,
    method: type[Tracer],
    room: float = inf,
    follows_payments: bool = False,
) -> FinishedOracle:
    """Like a rule, it may not act before the victim complains. `room` is the most harm it may do
    in this case."""
    case, truth = prepared.copy(method)
    simulation, settings = case.simulation, prepared.settings
    simulation.run_until(case.first_complaint)
    oracle = Oracle(case, truth, prepared.left[method], settings, room, follows_payments)
    mules = {account.name for account in case.world.accounts if account.kind.is_mule}
    desk = Desk(case, settings)
    asked: list[Asked] = []
    looked_at = -1
    while True:
        if len(truth.touched) != looked_at:
            looked_at = len(truth.touched)
            requests = oracle.requests(desk.holds(), desk.requests_left)
            desk.ask(requests)
            asked += [
                Asked(simulation.now, r.amount, truth.stolen(r.account), r.account in mules)
                for r in requests
            ]
        moment = min(t for t in (simulation.next_time, case.end) if t is not None)
        simulation.run_until(moment)
        if moment >= case.end:
            score = score_case(case, truth, prepared.left[method])
            return FinishedOracle(case, score, asked, oracle.charged)

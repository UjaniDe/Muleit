"""Following only the accounts stolen money has reached must match following every account."""

import numpy as np
import pytest

from muleit.ledger.tracing import FirstInFirstOutTracer, ProportionalTracer
from muleit.ledger.trail import MoneyTrail
from muleit.sim import settings
from muleit.sim.case import create_case
from muleit.sim.criminals import Tactic
from muleit.sim.events import Deposit, PlaceHold, SettleTransfer, Withdraw
from muleit.sim.payments import HOUR, Payment
from muleit.sim.truth import Truth

SETTINGS = settings.load()
METHODS = [ProportionalTracer, FirstInFirstOutTracer]


class FollowEverything:
    """The slow, obvious way: every account and every payment from the first day."""

    def __init__(self, tracer, case) -> None:
        self.tracer, self.case = tracer, case
        for account in case.world.accounts:
            tracer.open_account(account.name, account.opening)

    def __call__(self, event, simulation) -> None:
        match event:
            case Payment():
                claim = "scam" if event == self.case.victim.payment else None
                self.tracer.start_transfer(
                    event.transfer_id, event.source, event.dest, event.amount, claim
                )
            case SettleTransfer():
                self.tracer.settle_transfer(event.transfer_id)
            case Withdraw():
                self.tracer.withdraw(event.account, event.amount)
            case Deposit():
                self.tracer.deposit(event.account, event.amount)
            case PlaceHold():
                if applied := simulation.holds[event.request_id].applied:
                    self.tracer.hold(event.account, applied)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("tactic", [Tactic.FAN_OUT, Tactic.SHOP])
@pytest.mark.parametrize("seed", [90001, 90002, 90003])
def test_the_short_way_matches_following_everything(method, tactic, seed) -> None:
    case = create_case(np.random.default_rng(seed), tactic, SETTINGS)
    everything = FollowEverything(method(), case)
    truth = Truth(case.victim, method())
    case.simulation.listeners += [everything, truth]
    # Holds on a mule, a shop and an ordinary person, before and after the money reaches them.
    names = [account.name for account in case.world.accounts]
    for n, account in enumerate([case.victim.paid_to, *names[:30]]):
        time = case.victim.time + n * HOUR // 4
        case.simulation.schedule(PlaceHold(time, f"hold{n}", f"r{n}", account, 200_000 + n))
    case.simulation.run_until(case.first_complaint + 24 * HOUR)
    for name in names:
        assert truth.stolen(name) == sum(everything.tracer.stolen(name).values())
        assert truth.held_stolen(name) == sum(everything.tracer.held_stolen(name).values())
    assert truth.totals() == everything.tracer.totals()
    assert truth.totals().accounts > 0


def test_an_account_is_opened_with_the_money_it_already_has() -> None:
    trail = MoneyTrail(ProportionalTracer())
    balances = {"victim": (1_000, 0), "mule": (700, 0), "other": (0, 0)}
    trail.pay("scam", "victim", "mule", 300, balances.get, claim="c1")
    trail.arrive("scam", "mule", 300)
    assert trail.stolen("mule") == {"c1": 300}
    trail.pay("next", "mule", "other", 500, balances.get)
    trail.arrive("next", "other", 500)
    assert trail.stolen("other") == {"c1": 150}


def test_money_held_before_the_stolen_money_arrives_stays_held() -> None:
    trail = MoneyTrail(ProportionalTracer())
    balances = {"victim": (1_000, 0), "shop": (700, 200)}
    trail.pay("scam", "victim", "shop", 300, balances.get, claim="c1")
    trail.arrive("scam", "shop", 300)
    trail.leave("shop", 400)  # half of the 800 that could be spent, so half of the 300
    assert trail.stolen("shop") == {"c1": 150}
    assert trail.held_stolen("shop") == {}


def test_accounts_the_money_never_reached_have_none() -> None:
    trail = MoneyTrail(FirstInFirstOutTracer())
    trail.arrive("unknown", "a", 5)
    trail.leave("a", 5)
    trail.hold("a", 5)
    assert trail.stolen("a") == trail.held_stolen("a") == {}


@pytest.mark.parametrize("method", METHODS)
def test_stolen_money_on_its_way_is_known_by_where_it_is_going(method) -> None:
    case = create_case(np.random.default_rng(90001), Tactic.FAN_OUT, SETTINGS)
    truth = Truth(case.victim, method())
    case.simulation.listeners.append(truth)
    travelling = 0
    case.simulation.run_until(case.victim.time - 1)
    while case.simulation.next_time is not None and case.simulation.next_time <= case.end:
        case.simulation.run_until(case.simulation.next_time)
        assert sum(truth.on_the_way.values()) == truth.totals().in_transit
        assert min(truth.on_the_way.values(), default=0) >= 0
        travelling += truth.on_the_way[case.victim.paid_to] > 0
    assert travelling > 0

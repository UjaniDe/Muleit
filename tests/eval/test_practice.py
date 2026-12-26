from dataclasses import replace

import pytest

from muleit.eval.practice import (
    LOCKED_FOR_THE_TEST,
    Player,
    choose_best,
    find_cases,
    first_seeds,
    gap_interval,
    oracle_scores,
    rule_settings,
    take_turns,
)
from muleit.ledger.tracing import ProportionalTracer
from muleit.sim import settings
from muleit.sim.criminals import TUNING_TACTICS, Tactic

SETTINGS = settings.load()


def test_only_the_settings_in_the_plan_are_tried() -> None:
    players = rule_settings()
    counts = {rule: sum(p.rule == rule for p in players) for rule in {p.rule for p in players}}
    assert counts == {
        "do nothing": 1,
        "first account": 4,
        "follow the money": 12,
        "with mule scores": 12,
        "freeze everything": 1,
    }
    assert len(set(players)) == len(players)
    tried = {name: set() for name in ("percent", "least_share", "least_amount", "flags")}
    for player in players:
        for name, value in player.choices:
            tried[name].add(value)
    assert tried == {
        "percent": {25, 50, 75, 100},
        "least_share": {0, 0.10, 0.25, 0.50},
        "least_amount": {0, 50_000, 500_000},
        "flags": {0.50, 0.20, 0.05, 0.01},
    }


def test_the_best_setting_must_stay_inside_the_budget() -> None:
    a, b, c = (Player("first account", (("percent", n),)) for n in (25, 50, 75))
    results = {
        a: {"money_saved": 0.2, "harm": 0.01},
        b: {"money_saved": 0.4, "harm": 0.10},
        c: {"money_saved": 0.9, "harm": 0.11},
    }
    assert choose_best(results, "first account", budget=0.10) == b
    assert choose_best(results, "first account", budget=0.05) == a
    assert choose_best(results, "first account", budget=0.001) is None


def test_a_tie_goes_to_the_setting_that_does_less_harm() -> None:
    a, b = (Player("first account", (("percent", n),)) for n in (25, 50))
    results = {a: {"money_saved": 0.4, "harm": 0.09}, b: {"money_saved": 0.4, "harm": 0.02}}
    assert choose_best(results, "first account", budget=0.10) == b


def test_practice_uses_only_the_tuning_tactics_and_its_own_seeds() -> None:
    for start in (30_000, 40_000):
        seeds = first_seeds(start)
        assert tuple(seeds) == TUNING_TACTICS
        assert len(set(seeds.values())) == len(seeds)
        assert all(seed + 2_000 <= LOCKED_FOR_THE_TEST for seed in seeds.values())


def test_seeds_are_tried_in_order_and_all_of_them_are_kept() -> None:
    tactic = TUNING_TACTICS[0]
    scored, too_late = find_cases({tactic: 90001}, {tactic: 3}, SETTINGS, map)
    assert len(scored) == 3
    seeds = sorted(seed for seed, _ in scored + too_late)
    assert seeds == list(range(90001, 90001 + len(seeds)))
    assert max(seed for seed, _ in scored) == seeds[-1]  # it stops at the last one it needs


def test_the_interval_of_a_steady_gap_is_the_gap() -> None:
    assert gap_interval([0.2] * 50) == pytest.approx((0.2, 0.2))
    low, high = gap_interval([0.0, 0.4] * 50)
    assert 0.1 < low < 0.2 < high < 0.3


def test_tactics_take_turns() -> None:
    chain, wait = Tactic.CHAIN, Tactic.WAIT
    cases = [(1, chain), (2, chain), (3, chain), (8, wait), (9, wait)]
    assert take_turns(cases) == [(1, chain), (8, wait), (2, chain), (9, wait), (3, chain)]


@pytest.mark.parametrize("budget", [0.02, 0.10])
def test_the_oracle_gets_the_same_average_budget_as_the_rules(budget) -> None:
    # At shops, so that it wants far more than the budget.
    tight = replace(SETTINGS, harm_budget=budget)
    cases, _ = find_cases({Tactic.SHOP: 90001}, {Tactic.SHOP: 12}, tight, map)
    scores = oracle_scores(cases, ProportionalTracer, tight, map)
    harms = [score.harm for score in scores]
    for played in range(1, len(harms) + 1):
        assert sum(harms[:played]) / played <= budget
    assert max(harms) > budget  # room that one case doesn't use is there for another

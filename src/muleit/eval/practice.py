"""Checks the oracle and tunes the rules, on practice cases only.

    uv run python -m muleit.eval.practice oracle-check --out runs/
    uv run python -m muleit.eval.practice tune --out runs/
    uv run python -m muleit.eval.practice oracle-weakness --out runs/

The test cases are not made or run here. Seeds from `LOCKED_FOR_THE_TEST` up are kept for them.
"""

import argparse
import hashlib
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from math import inf
from pathlib import Path
from statistics import mean

import numpy as np

from muleit.eval.oracle_check import Best, best_with_hindsight, tiny_settings
from muleit.eval.play import METHODS, finish_oracle, play_rule, prepare
from muleit.eval.runs import save_run, start_run
from muleit.eval.scoring import Score, summarise
from muleit.ledger.tracing import FirstInFirstOutTracer, ProportionalTracer, Tracer
from muleit.policies.base import Rule
from muleit.policies.rules import DoNothing, FirstAccount, FollowTheMoney, FreezeEverything
from muleit.sim import settings as sim_settings
from muleit.sim.case import Case
from muleit.sim.criminals import TUNING_TACTICS, Tactic
from muleit.sim.mule_scores import draw_scores, score_that_flags
from muleit.sim.settings import Settings

LOCKED_FOR_THE_TEST = 1_000_000
PRACTICE_START, TINY_START = 30_000, 40_000
SEEDS_FOR_EACH_TACTIC = 2_000
PRACTICE_CASES, TINY_CASES = 200, 100
ORACLE = "oracle"
FEWEST_POINTS = 0.05
"""The oracle passes its check within 5 points of the best possible. See docs/m2-plan.md."""

CaseName = tuple[int, Tactic]


@dataclass(frozen=True)
class Player:
    rule: str
    choices: tuple[tuple[str, float], ...] = ()

    @property
    def name(self) -> str:
        return ", ".join([self.rule, *(f"{name} {value}" for name, value in self.choices)])

    def make(self, case: Case, method: type[Tracer], auc: float, settings: Settings) -> Rule:
        choices = dict(self.choices)
        if self.rule == "do nothing":
            return DoNothing()
        if self.rule == "first account":
            return FirstAccount(**choices)
        if self.rule == "freeze everything":
            return FreezeEverything(method)
        if self.rule == "with mule scores":
            least_score = score_that_flags(choices.pop("flags"))
            scores = draw_scores(case.score_rng, case.world, auc, settings)
            return FollowTheMoney(method, scores=scores, least_score=least_score, **choices)
        return FollowTheMoney(method, **choices)


FREEZE = Player("freeze everything")


def rule_settings() -> list[Player]:
    """Every setting in docs/m2-plan.md section 3, and no others."""
    amounts = 0, 50_000, 500_000
    return [
        Player("do nothing"),
        *(Player("first account", (("percent", n),)) for n in (25, 50, 75, 100)),
        *(
            Player("follow the money", (("least_share", share), ("least_amount", amount)))
            for share, amount in product((0, 0.10, 0.25, 0.50), amounts)
        ),
        *(
            Player("with mule scores", (("flags", flags), ("least_amount", amount)))
            for flags, amount in product((0.50, 0.20, 0.05, 0.01), amounts)
        ),
        FREEZE,
    ]


def choose_best(
    results: Mapping[Player, Mapping[str, float]], rule: str, budget: float
) -> Player | None:
    """The setting that saves most inside the budget. A tie goes to the one that harms less."""
    allowed = [p for p in results if p.rule == rule and results[p]["harm"] <= budget]
    return max(
        allowed, key=lambda p: (results[p]["money_saved"], -results[p]["harm"]), default=None
    )


def first_seeds(start: int) -> dict[Tactic, int]:
    """Each tactic has its own seeds, because the same seed gives the same victim."""
    return {t: start + n * SEEDS_FOR_EACH_TACTIC for n, t in enumerate(TUNING_TACTICS)}


def find_cases(
    starts: Mapping[Tactic, int], wanted: Mapping[Tactic, int], settings: Settings, run: Callable
) -> tuple[list[CaseName], list[CaseName]]:
    """Tries seeds in order until each tactic has enough scored cases. Returns the scored cases and
    the too-late ones. `run` works like the built-in `map`."""
    scored: list[CaseName] = []
    too_late: list[CaseName] = []
    for tactic, seed in starts.items():
        found = 0
        while found < wanted[tactic]:
            names = [(seed + n, tactic) for n in range(40)]
            for name, counts in zip(names, run(_is_scored, names, [settings] * 40), strict=True):
                if found < wanted[tactic]:
                    (scored if counts else too_late).append(name)
                    found += counts
            seed += 40
            if seed > starts[tactic] + SEEDS_FOR_EACH_TACTIC:
                raise ValueError("Ran out of seeds for this tactic.")
    return scored, too_late


def share_out(total: int) -> dict[Tactic, int]:
    """As equally as possible."""
    each, extra = divmod(total, len(TUNING_TACTICS))
    return {tactic: each + (n < extra) for n, tactic in enumerate(TUNING_TACTICS)}


def gap_interval(gaps: list[float]) -> tuple[float, float]:
    """95%, from drawing whole cases again and again."""
    rng = np.random.default_rng(0)
    values = np.array(gaps)
    means = values[rng.integers(len(values), size=(10_000, len(values)))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _is_scored(name: CaseName, settings: Settings) -> bool:
    return prepare(*name, settings).is_scored


Results = dict[tuple[str, str], Score]
"""By the method's name and the player's name."""


def _play_rules(
    name: CaseName, players: list[Player], auc: float, show_balances: bool, settings: Settings
) -> Results:
    prepared = prepare(*name, settings)
    return {
        (method.__name__, player.name): play_rule(
            prepared,
            lambda case, player=player, method=method: player.make(case, method, auc, settings),
            method,
            show_balances,
        )
        for method in METHODS
        for player in players
    }


def _play_oracle(
    name: CaseName,
    method: type[Tracer],
    settings: Settings,
    room: float,
    follows_payments: bool = False,
) -> tuple[Score, float]:
    finished = finish_oracle(prepare(*name, settings), method, room, follows_payments)
    return finished.score, finished.charged


def take_turns(cases: list[CaseName]) -> list[CaseName]:
    """One case from each tactic, then the next from each, so that no tactic goes first."""
    seen: Counter[Tactic] = Counter()
    turns = {}
    for case in cases:
        turns[case] = seen[case[1]]
        seen[case[1]] += 1
    return sorted(cases, key=lambda case: turns[case])


def oracle_scores(
    cases: list[CaseName],
    method: type[Tracer],
    settings: Settings,
    run: Callable,
    follows_payments: bool = False,
) -> list[Score]:
    """The oracle has the same budget as the rules: its average harm over the cases. It plays them
    in turn, and that average may not pass the budget after any of them.

    What it did only depends on its room when it wanted more, so every case is first played with no
    limit, at the same time, and only the ones that need it are played again.
    """
    n = len(cases)
    free = list(
        run(_play_oracle, cases, [method] * n, [settings] * n, [inf] * n, [follows_payments] * n)
    )
    scores = dict(zip(cases, free, strict=True))
    spent, played = 0.0, 0
    for case in take_turns(cases):
        score, charged = scores[case]
        if not score.left_paise:
            continue  # nothing to save, so it never asked, and the case has no harm to average
        played += 1
        # A hair less than the budget, so that rounding can't take it over.
        room = max(0.0, settings.harm_budget * played - spent) * (1 - 1e-9)
        if charged > room:
            scores[case] = score, _ = _play_oracle(case, method, settings, room, follows_payments)
        spent += score.harm
    return [scores[case][0] for case in cases]


def _find_best(name: CaseName, settings: Settings) -> Best:
    return best_with_hindsight(prepare(*name, settings), ProportionalTracer)


def oracle_check(settings: Settings, run: Callable) -> dict:
    tiny = tiny_settings(settings)
    cases, too_late = find_cases(first_seeds(TINY_START), share_out(TINY_CASES), tiny, run)
    best = list(run(_find_best, cases, [tiny] * len(cases)))
    oracle = oracle_scores(cases, ProportionalTracer, tiny, run)
    rows = [
        {
            "seed": seed,
            "tactic": tactic.value,
            "left_paise": score.left_paise,
            "oracle": score.saved_share,
            "best": found.saved_paise / score.left_paise,
            "best_from_mules": found.from_mules_paise / score.left_paise,
            "tried": found.tried,
        }
        for (seed, tactic), found, score in zip(cases, best, oracle, strict=True)
    ]
    gaps = [row["best"] - row["oracle"] for row in rows]
    return {
        "cases": len(rows),
        "seeds_tried": len(cases) + len(too_late),
        "oracle": mean(row["oracle"] for row in rows),
        "oracle_harm": summarise(oracle)["harm"],
        "best": mean(row["best"] for row in rows),
        "best_from_mules": mean(row["best_from_mules"] for row in rows),
        "gap": mean(gaps),
        "gap_interval": gap_interval(gaps),
        "largest_gap": max(gaps),
        "passes": mean(gaps) <= FEWEST_POINTS,
        "choices_tried": sum(row["tried"] for row in rows),
        "each_case": rows,
    }


def compare(
    cases: list[CaseName],
    scores: list[Results],
    oracle: Mapping[str, list[Score]],
    budget: float,
) -> dict:
    """The best setting of each rule, and the oracle against the best rule."""
    players = rule_settings()
    main = ProportionalTracer.__name__

    def table(names: Iterable[str], method: str, rows: list[int]) -> dict[str, dict]:
        """`rows` are the places of the cases to include."""
        found = {name: summarise([scores[n][method, name] for n in rows]) for name in names}
        return found | {ORACLE: summarise([oracle[method][n] for n in rows])}

    names = [player.name for player in players]
    every_case = list(range(len(cases)))
    every_setting = {m.__name__: table(names, m.__name__, every_case) for m in METHODS}
    results = {player: every_setting[main][player.name] for player in players}
    # "Freeze everything" may not be the best rule, because it holds more than the traced amount.
    rules = list(dict.fromkeys(p.rule for p in players if p.rule != FREEZE.rule))
    chosen = {rule: choose_best(results, rule, budget) for rule in rules}
    best = max(filter(None, chosen.values()), key=lambda player: results[player]["money_saved"])
    gaps = [
        oracle[main][n].saved_share - scores[n][main, best.name].saved_share for n in every_case
    ]
    gaps_fifo = [
        oracle[m][n].saved_share - scores[n][m, best.name].saved_share
        for m in [FirstInFirstOutTracer.__name__]
        for n in every_case
        if oracle[m][n].left_paise
    ]
    oracle_saved = every_setting[main][ORACLE]["money_saved"]
    beaten_by = [
        player.name
        for player, result in results.items()
        if result["harm"] <= budget and result["money_saved"] > oracle_saved
    ]
    final = [p.name for p in [*filter(None, chosen.values()), FREEZE]]
    return {
        "chosen": {rule: player.name if player else None for rule, player in chosen.items()},
        "best_rule": best.name,
        "gap": mean(gaps),
        "gap_interval": gap_interval(gaps),
        "gap_in_rupees": every_setting[main][ORACLE]["rupee_share_saved"]
        - results[best]["rupee_share_saved"],
        "gap_first_in_first_out": mean(gaps_fifo),
        "rules_that_beat_the_oracle": beaten_by,
        "oracle_loses_to_no_rule": not beaten_by,
        "by_tactic": {
            t.value: table(final, main, [n for n in every_case if cases[n][1] is t])
            for t in dict.fromkeys(tactic for _, tactic in cases)
        },
        "chosen_at_other_budgets": {
            str(other): {
                rule: found.name if (found := choose_best(results, rule, other)) else None
                for rule in rules
            }
            for other in (0.02, 0.50)
        },
        "every_setting": every_setting,
    }


def tune(settings: Settings, run: Callable) -> dict:
    """With balances shown, which is the main comparison, and hidden, which is reported beside it.
    The oracle knows the balances anyway, so it plays once."""
    clock = time.perf_counter()
    scored, too_late = find_cases(
        first_seeds(PRACTICE_START), share_out(PRACTICE_CASES), settings, run
    )
    finding = time.perf_counter() - clock
    strong, weak = settings.mule_score_auc, settings.weak_mule_score_auc

    def play(cases: list[CaseName], who: list[Player], auc: float, balances: bool) -> list[Results]:
        n = len(cases)
        return list(run(_play_rules, cases, [who] * n, [auc] * n, [balances] * n, [settings] * n))

    clock = time.perf_counter()
    oracle = {m.__name__: oracle_scores(scored, m, settings, run) for m in METHODS}
    oracle_seconds = time.perf_counter() - clock
    clock = time.perf_counter()
    scores = play(scored, rule_settings(), strong, True)
    playing = time.perf_counter() - clock
    shown = compare(scored, scores, oracle, settings.harm_budget)
    hidden = compare(
        scored, play(scored, rule_settings(), strong, False), oracle, settings.harm_budget
    )

    players = {player.name: player for player in rule_settings()}
    final = [players[name] for name in shown["chosen"].values() if name] + [FREEZE]
    scorer = [player for player in final if player.rule == "with mule scores"]
    weaker = play(scored, scorer, weak, True)
    main = ProportionalTracer
    clock = time.perf_counter()
    late = play(too_late, final, strong, True)
    late_seconds = time.perf_counter() - clock
    n = len(too_late)
    late_oracle = [
        score
        for score, _ in run(
            _play_oracle, too_late, [main] * n, [settings] * n, [settings.harm_budget] * n
        )
    ]
    all_cases = {
        player.name: [row[main.__name__, player.name] for row in [*scores, *late]]
        for player in final
    } | {ORACLE: [*oracle[main.__name__], *late_oracle]}
    return {
        "scored_cases": len(scored),
        "too_late_cases": len(too_late),
        "seeds": {
            t.value: {
                "scored": [seed for seed, tactic in scored if tactic is t],
                "too_late": [seed for seed, tactic in too_late if tactic is t],
            }
            for t in TUNING_TACTICS
        },
        "balances_shown": shown,
        "balances_hidden": hidden,
        "weaker_mule_scores": {
            m.__name__: {
                p.name: summarise([row[m.__name__, p.name] for row in weaker]) for p in scorer
            }
            for m in METHODS
        },
        "share_of_all_stolen_money_saved": {
            name: sum(score.saved_paise for score in found)
            / sum(score.stolen_paise for score in found)
            for name, found in all_cases.items()
        },
        "harm_in_too_late_cases": {
            name: {
                "rupee_hours_per_case": mean(s.paise_hours / 100 for s in found[len(scored) :]),
                "people_and_shops_held_per_100_cases": 100
                * mean(len(s.held) for s in found[len(scored) :]),
            }
            for name, found in all_cases.items()
        },
        "seconds": {
            "finding_cases": round(finding, 1),
            "oracle_on_scored": round(oracle_seconds, 1),
            "rules_on_scored": round(playing, 1),
            "chosen_rules_on_too_late": round(late_seconds, 1),
        },
    }


def _rules_and_payments(name: CaseName, players: list[Player], settings: Settings) -> dict:
    prepared = prepare(*name, settings)
    method = ProportionalTracer
    case, truth = prepared.copy(method)
    case.simulation.run_until(case.first_complaint)
    auc = settings.mule_score_auc
    return {
        "on_the_way_paise": truth.totals().in_transit,
        "scores": {
            player.name: play_rule(
                prepared,
                lambda case, player=player: player.make(case, method, auc, settings),
                method,
            )
            for player in players
        },
    }


def oracle_weakness(settings: Settings, run: Callable) -> dict:
    """Why does the oracle lose to simple rules in rupees? Changes nothing in the comparison.

    The suspect: rules ask for a hold as soon as a payment is reported, and the oracle only when it
    has arrived.
    """
    cases, _ = find_cases(first_seeds(PRACTICE_START), share_out(PRACTICE_CASES), settings, run)
    n = len(cases)
    limits = (0, 50_000), (0.10, 0)
    rules = [
        Player("follow the money", (("least_share", share), ("least_amount", amount)))
        for share, amount in limits
    ]
    found = list(run(_rules_and_payments, cases, [rules] * n, [settings] * n))
    players = {rule.name: [row["scores"][rule.name] for row in found] for rule in rules}
    for name, follows in ((ORACLE, False), ("oracle that follows payments", True)):
        players[name] = oracle_scores(cases, ProportionalTracer, settings, run, follows)

    def table(rows: list[int]) -> dict:
        wanted = "money_saved", "rupee_share_saved", "harm"
        return {"cases": len(rows)} | {
            name: {k: v for k, v in summarise([s[i] for i in rows]).items() if k in wanted}
            for name, s in players.items()
        }

    def lost(i: int) -> int:
        return players[rules[0].name][i].saved_paise - players[ORACLE][i].saved_paise

    everything = list(range(n))
    travelling = [i for i in everything if found[i]["on_the_way_paise"]]
    worst = max(everything, key=lost)
    return {
        "all": table(everything),
        "money_on_the_way_at_the_complaint": table(travelling),
        "no_money_on_the_way": table([i for i in everything if i not in travelling]),
        "without_the_worst_case": table([i for i in everything if i != worst]),
        "worst_case_seed": cases[worst][0],
        "each_case": [
            {
                "seed": cases[i][0],
                "tactic": cases[i][1].value,
                "rupees_left": players[ORACLE][i].left_paise / 100,
                "rupees_on_the_way": found[i]["on_the_way_paise"] / 100,
            }
            | {name: s[i].saved_paise / 100 for name, s in players.items()}
            for i in everything
        ],
    }


WORK = {"oracle-weakness": oracle_weakness, "oracle-check": oracle_check, "tune": tune}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=list(WORK))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run = start_run(f"m2-{args.what}")
    settings = sim_settings.load()
    clock = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        result = WORK[args.what](settings, pool.map)
    path = save_run(
        args.out,
        run
        | {
            "data_source": "invented world; no real customers",
            "cases": "practice only; no test case was made or run",
            "settings_sha256": hashlib.sha256(sim_settings.FILE.read_bytes()).hexdigest(),
            "workers": args.workers,
            "cores": os.cpu_count(),
            "total_seconds": round(time.perf_counter() - clock, 1),
            "result": result,
        },
    )
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

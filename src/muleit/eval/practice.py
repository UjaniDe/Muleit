"""Checks the oracle and tunes the rules, on practice cases only.

    uv run python -m muleit.eval.practice oracle-check --out runs/
    uv run python -m muleit.eval.practice tune --out runs/
    uv run python -m muleit.eval.practice why-the-gap --out runs/

The test cases are not made or run here. Seeds from `LOCKED_FOR_THE_TEST` up are kept for them.
"""

import argparse
import hashlib
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from muleit.eval.oracle_check import best_with_hindsight, tiny_settings
from muleit.eval.play import METHODS, PreparedCase, play_oracle, play_rule, prepare
from muleit.eval.runs import save_run, start_run
from muleit.eval.scoring import Score, summarise
from muleit.ledger.tracing import ProportionalTracer, Tracer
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
        Player("freeze everything"),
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


def _play_all(name: CaseName, players: list[Player], auc: float, settings: Settings) -> Results:
    prepared = prepare(*name, settings)
    scores: Results = {}
    for method in METHODS:
        for player in players:
            scores[method.__name__, player.name] = play_rule(
                prepared,
                lambda case, player=player, method=method: player.make(case, method, auc, settings),
                method,
            )
        scores[method.__name__, ORACLE] = play_oracle(prepared, method)
    return scores


def _check_oracle(name: CaseName, settings: Settings) -> dict:
    method = ProportionalTracer
    prepared = prepare(*name, settings)
    left = prepared.left[method]
    best = best_with_hindsight(prepared, method)
    return {
        "seed": name[0],
        "tactic": name[1].value,
        "left_paise": left,
        "oracle": play_oracle(prepared, method).saved_share,
        "best": best.saved_paise / left,
        "best_from_mules": best.from_mules_paise / left,
        "tried": best.tried,
    }


def oracle_check(settings: Settings, run: Callable) -> dict:
    tiny = tiny_settings(settings)
    cases, too_late = find_cases(first_seeds(TINY_START), share_out(TINY_CASES), tiny, run)
    rows = list(run(_check_oracle, cases, [tiny] * len(cases)))
    gaps = [row["best"] - row["oracle"] for row in rows]
    return {
        "cases": len(rows),
        "seeds_tried": len(cases) + len(too_late),
        "oracle": mean(row["oracle"] for row in rows),
        "best": mean(row["best"] for row in rows),
        "best_from_mules": mean(row["best_from_mules"] for row in rows),
        "gap": mean(gaps),
        "gap_interval": gap_interval(gaps),
        "largest_gap": max(gaps),
        "passes": mean(gaps) <= FEWEST_POINTS,
        "choices_tried": sum(row["tried"] for row in rows),
        "each_case": rows,
    }


def tune(settings: Settings, run: Callable) -> dict:
    clock = time.perf_counter()
    scored, too_late = find_cases(
        first_seeds(PRACTICE_START), share_out(PRACTICE_CASES), settings, run
    )
    finding = time.perf_counter() - clock
    players = rule_settings()
    strong, weak = settings.mule_score_auc, settings.weak_mule_score_auc

    def play(cases: list[CaseName], who: list[Player], auc: float) -> list[Results]:
        n = len(cases)
        return list(run(_play_all, cases, [who] * n, [auc] * n, [settings] * n))

    clock = time.perf_counter()
    scores = play(scored, players, strong)
    playing = time.perf_counter() - clock

    def table(rows: Iterable[Results], who: Iterable[str], method: str) -> dict[str, dict]:
        rows = list(rows)
        return {name: summarise([row[method, name] for row in rows]) for name in who}

    main = ProportionalTracer.__name__
    names = [player.name for player in players]
    every_setting = {m.__name__: table(scores, [*names, ORACLE], m.__name__) for m in METHODS}
    results = {player: every_setting[main][player.name] for player in players}
    # "Freeze everything" may not be the best rule, because it holds more than the traced amount.
    rules = list(dict.fromkeys(p.rule for p in players if p.rule != "freeze everything"))
    chosen = {rule: choose_best(results, rule, settings.harm_budget) for rule in rules}
    kept = [player for player in chosen.values() if player]
    best = max(kept, key=lambda player: results[player]["money_saved"])
    final = [*kept, Player("freeze everything")]
    final_names = [*(player.name for player in final), ORACLE]
    scorer = [player for player in final if player.rule == "with mule scores"]
    weaker = play(scored, scorer, weak)
    late = play(too_late, final, strong)
    gaps = [row[main, ORACLE].saved_share - row[main, best.name].saved_share for row in scores]
    oracle = every_setting[main][ORACLE]
    beaten_by = [
        player.name
        for player, result in results.items()
        if result["harm"] <= max(settings.harm_budget, oracle["harm"])
        and result["money_saved"] > oracle["money_saved"]
    ]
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
        "chosen": {rule: player.name if player else None for rule, player in chosen.items()},
        "chosen_at_other_budgets": {
            str(budget): {
                rule: found.name if (found := choose_best(results, rule, budget)) else None
                for rule in rules
            }
            for budget in (0.02, 0.50)
        },
        "best_rule": best.name,
        "gap": mean(gaps),
        "gap_interval": gap_interval(gaps),
        "rules_that_beat_the_oracle": beaten_by,
        "by_tactic": {
            t.value: table(
                (row for row, (_, tactic) in zip(scores, scored, strict=True) if tactic is t),
                final_names,
                main,
            )
            for t in TUNING_TACTICS
        },
        "weaker_mule_scores": {
            m.__name__: table(weaker, [p.name for p in scorer], m.__name__) for m in METHODS
        },
        "share_of_all_stolen_money_saved": {
            name: sum(row[main, name].saved_paise for row in [*scores, *late])
            / sum(row[main, name].stolen_paise for row in [*scores, *late])
            for name in final_names
        },
        "harm_in_too_late_cases": {
            name: {
                "rupee_hours_per_case": mean(row[main, name].paise_hours / 100 for row in late),
                "people_and_shops_held_per_100_cases": 100
                * mean(len(row[main, name].held) for row in late),
            }
            for name in final_names
        },
        "every_setting": every_setting,
        "seconds": {"finding_cases": round(finding, 1), "playing_scored": round(playing, 1)},
        "runs": len(scored) * len(METHODS) * (len(players) + 1),
    }


LOOSER = {"5_times_the": 0.5, "no": 1_000.0}
"""The budget only limits the oracle's holds on innocent accounts, in each case separately."""


def _compare(case_name: CaseName, settings: Settings) -> dict:
    """The oracle against "follow the money" at its loosest, then with one obstacle removed."""
    method = ProportionalTracer
    no_limit = replace(settings, hold_requests=1_000)
    no_delay = replace(settings, reporting_delay_minutes=0)

    def rule(prepared: PreparedCase) -> Score:
        return play_rule(prepared, lambda _: FollowTheMoney(method), method)

    def told_balances(case: Case) -> Rule:
        openings = {account.name: account.opening for account in case.world.accounts}
        return FollowTheMoney(method, openings=openings)

    prepared = prepare(*case_name, settings)
    case, _ = prepared.copy(method)
    victim = case.victim
    said = victim.complaints[0]
    return {
        "seed": case_name[0],
        "tactic": case_name[1].value,
        "complaint_was_right": (said.paid_to, said.amount) == (victim.paid_to, victim.amount),
        "scores": {
            "oracle": play_oracle(prepared, method),
            "rule": rule(prepared),
            "rule_without_request_limit": rule(prepare(*case_name, no_limit)),
            "rule_without_reporting_delay": rule(prepare(*case_name, no_delay)),
            "rule_told_balances": play_rule(prepared, told_balances, method),
            **{
                f"oracle_with_{name}_innocent_limit": play_oracle(
                    prepare(*case_name, replace(settings, harm_budget=budget)), method
                )
                for name, budget in LOOSER.items()
            },
        },
    }


def why_the_gap(settings: Settings, run: Callable) -> dict:
    """Uses the same practice cases as `tune`. It explains the result and changes nothing."""
    cases, _ = find_cases(first_seeds(PRACTICE_START), share_out(PRACTICE_CASES), settings, run)
    rows = list(run(_compare, cases, [settings] * len(cases)))

    def table(chosen: list[dict]) -> dict:
        wanted = "money_saved", "rupee_share_saved", "harm", "harm_average_of_cases"
        players = chosen[0]["scores"]
        summaries = {p: summarise([row["scores"][p] for row in chosen]) for p in players}
        return {"cases": len(chosen)} | {
            player: {name: summary[name] for name in wanted}
            for player, summary in summaries.items()
        }

    def rupees_left(row: dict) -> float:
        return row["scores"]["oracle"].left_paise / 100

    gaps = [
        row["scores"]["oracle"].saved_share - row["scores"]["rule_told_balances"].saved_share
        for row in rows
    ]
    sizes = {"under 1,000": (0, 1_000), "1,000 to 10,000": (1_000, 10_000)}
    sizes["10,000 or more"] = 10_000, float("inf")
    return {
        "all": table(rows),
        "gap_if_told_balances": mean(gaps),
        "gap_if_told_balances_interval": gap_interval(gaps),
        "by_rupees_left": {
            size: table([row for row in rows if low <= rupees_left(row) < high])
            for size, (low, high) in sizes.items()
        },
        "by_complaint": {
            word: table([row for row in rows if row["complaint_was_right"] is right])
            for word, right in (("right", True), ("wrong", False))
        },
        "each_case": [
            {key: row[key] for key in ("seed", "tactic", "complaint_was_right")}
            | {"rupees_left": rupees_left(row)}
            | {player: score.saved_share for player, score in row["scores"].items()}
            for row in rows
        ],
    }


WORK = {"oracle-check": oracle_check, "tune": tune, "why-the-gap": why_the_gap}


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

"""Acting before anyone complains: the overlap check, then the quick answer.

    uv run python -m muleit.eval.early overlap --out runs/
    uv run python -m muleit.eval.early quick-answer --out runs/

Everything is fixed in docs/early-action-plan.md. No sealed tactic or M2 test case is used.
"""

import argparse
import hashlib
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from muleit.eval.early_answer import quick_answer
from muleit.eval.early_overlap import add_up, quick_exits
from muleit.eval.runs import save_run, start_run
from muleit.sim import settings as sim_settings
from muleit.sim.criminals import TUNING_TACTICS, Tactic
from muleit.sim.payments import DAY
from muleit.sim.settings import Settings

FIRST_SEED, SEEDS_FOR_EACH_PART = 50_000, 600
PARTS = "training", "tuning", "answer"
CASES_FOR_EACH_TACTIC = 300
EARLY_DAYS = 14
"""Harm is counted from the day of the scam, which follows 7 normal days, for 7 days."""

CaseName = tuple[int, Tactic]


def case_names(part: str, tactic: Tactic, wanted: int = CASES_FOR_EACH_TACTIC) -> list[CaseName]:
    """No seed is shared, because the same seed gives the same victim under every tactic."""
    if not 0 < wanted <= SEEDS_FOR_EACH_PART:
        raise ValueError("Not enough seeds.")
    place = PARTS.index(part) * len(TUNING_TACTICS) + TUNING_TACTICS.index(tactic)
    start = FIRST_SEED + place * SEEDS_FOR_EACH_PART
    return [(start + n, tactic) for n in range(wanted)]


def overlap(settings: Settings, run: Callable) -> dict:
    """On 100 training cases for each tactic. The answer cases stay untouched."""
    names = [name for tactic in TUNING_TACTICS for name in case_names("training", tactic, 100)]
    n = len(names)
    first_day = settings.normal_days * DAY
    found = list(run(quick_exits, names, [settings] * n, [first_day] * n, [EARLY_DAYS] * n))
    return {"cases": n} | add_up(found)


def answer(settings: Settings, run: Callable) -> dict:
    """To be run once."""
    names = {part: {t: case_names(part, t) for t in TUNING_TACTICS} for part in PARTS}
    return quick_answer(names, settings, EARLY_DAYS, run)


WORK = {"overlap": overlap, "quick-answer": answer}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=list(WORK))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run = start_run(f"early-{args.what}")
    settings = sim_settings.load()
    clock = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        result = WORK[args.what](settings, pool.map)
    path = save_run(
        args.out,
        run
        | {
            "data_source": "invented world; no real customers",
            "cases": "practice only; no M2 test case and no sealed tactic was used",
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

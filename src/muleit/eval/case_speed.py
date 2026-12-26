"""How long full cases take, how much money is left, and one example of each tactic.

    uv run python -m muleit.eval.case_speed --cases 100 --first-seed 20000 --story-seed 20000 \
        --out runs/

Nothing here scores a rule. The seeds used are saved with the run, so that the locked test cases can
avoid them.
"""

import argparse
import hashlib
import resource
import sys
import time
from pathlib import Path
from statistics import mean, median

import numpy as np

from muleit.eval.runs import save_run, start_run
from muleit.sim import settings as sim_settings
from muleit.sim.case import Case, create_case
from muleit.sim.criminals import Tactic
from muleit.sim.events import SettleTransfer, Withdraw
from muleit.sim.observation import observe
from muleit.sim.payments import MINUTE, Payment, payer_of
from muleit.sim.scam import Complaint
from muleit.sim.settings import Settings
from muleit.sim.world import Kind

MOMENTS = {"at_complaint": 0, "30_minutes_later": 30, "6_hours_later": 360}
"""Minutes after the complaint. The last two are the fastest and slowest bank in docs/m2-plan.md."""


def where_the_money_is(case: Case) -> dict[str, float]:
    """The stolen money at this moment, as shares of what the victim lost. They add up to 1."""
    now = case.simulation.now
    done = {event.event_id for event in case.simulation.done}
    shops = {account.name for account in case.world.accounts if account.kind is Kind.SHOP}
    made = [event for event in case.criminal.attempted if event.event_id in done]
    out = sum(event.amount for event in made if isinstance(event, Withdraw))
    transfers = [event for event in made if isinstance(event, Payment)]
    at_shops = sum(event.amount for event in transfers if event.dest in shops)
    on_the_way = sum(
        payment.amount
        for payment in [case.victim.payment, *transfers]
        if payment.arrives > now and payment.dest not in shops
    )
    still_to_move = case.criminal.still_to_move() + on_the_way
    total = case.victim.amount
    return {
        "out": out / total,
        "at_shops": at_shops / total,
        "still_to_move": still_to_move / total,
        "kept_by_mules": (total - out - at_shops - still_to_move) / total,
    }


def play(seed: int, tactic: Tactic, settings: Settings) -> Case:
    case = create_case(np.random.default_rng(seed), tactic, settings)
    case.simulation.run_until(case.end)
    return case


def measure(cases: int, first_seed: int, settings: Settings) -> dict[str, dict]:
    results = {}
    for tactic in Tactic:
        seconds, events, amounts = [], [], []
        places: dict[str, list[dict[str, float]]] = {moment: [] for moment in MOMENTS}
        for seed in range(first_seed, first_seed + cases):
            clock = time.perf_counter()
            case = create_case(np.random.default_rng(seed), tactic, settings)
            for moment, minutes in MOMENTS.items():
                case.simulation.run_until(case.first_complaint + minutes * MINUTE)
                places[moment].append(where_the_money_is(case))
            case.simulation.run_until(case.end)
            observe(case.simulation, case.end, settings)
            seconds.append(time.perf_counter() - clock)
            events.append(len(case.simulation.done))
            amounts.append(case.victim.amount / 100)
        results[tactic.value] = {
            "cases": cases,
            "seconds_middle": round(median(seconds), 4),
            "seconds_slowest": round(max(seconds), 4),
            "events_middle": median(events),
            "scam_rupees_middle": round(median(amounts), 2),
            "money": {moment: _summary(found) for moment, found in places.items()},
        }
    return results


def _summary(places: list[dict[str, float]]) -> dict[str, float]:
    return {
        **{f"{name}_average": round(mean(p[name] for p in places), 3) for name in places[0]},
        "cases_with_nothing_still_to_move": sum(p["still_to_move"] == 0 for p in places),
        "cases_with_under_10_percent_in_the_system": sum(1 - p["out"] < 0.1 for p in places),
    }


def story(case: Case) -> list[dict]:
    """The scam and what follows, in order."""
    scam = case.victim.payment
    ours = {scam.event_id, *(event.event_id for event in case.criminal.attempted)}
    shops = {account.name for account in case.world.accounts if account.kind is Kind.SHOP}
    lines = []
    for event in case.simulation.done:
        if isinstance(event, Complaint):
            what, dest = "complaint", event.paid_to
        elif event.event_id not in ours or isinstance(event, SettleTransfer):
            continue
        elif event == scam:
            what, dest = "victim pays", event.dest
        elif isinstance(event, Payment):
            what, dest = "pays a shop" if event.dest in shops else "pays a mule", event.dest
        else:
            what, dest = "cash" if type(event) is Withdraw else "sent outside", None
        lines.append(
            {
                "minutes_after_scam": round((event.time - scam.time) / MINUTE, 1),
                "what": what,
                "from": event.account if isinstance(event, Complaint) else payer_of(event),
                "to": dest,
                "rupees": event.amount / 100,
            }
        )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cases", type=int, default=100, help="for each tactic")
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--story-seed", type=int, required=True)
    parser.add_argument(
        "--thai-speed", action="store_true", help="the separate check, not the main result"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    run = start_run("m2-case-speed-thai-check" if args.thai_speed else "m2-case-speed")
    settings = sim_settings.load()
    if args.thai_speed:
        settings = sim_settings.with_thai_speed(settings)
    clock = time.perf_counter()
    result = measure(args.cases, args.first_seed, settings)
    seconds = round(time.perf_counter() - clock, 1)
    # macOS reports bytes, Linux reports kilobytes.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = round(peak / (1e6 if sys.platform == "darwin" else 1e3), 1)
    path = save_run(
        args.out,
        run
        | {
            "data_source": "invented world; no real customers",
            "settings_sha256": hashlib.sha256(sim_settings.FILE.read_bytes()).hexdigest(),
            "mule_delay_minutes": settings.mule_delay_minutes,
            "first_seed": args.first_seed,
            "story_seed": args.story_seed,
            "seconds": seconds,
            "peak_memory_mb": peak_mb,
            "result": result,
            "stories": {t.value: story(play(args.story_seed, t, settings)) for t in Tactic},
        },
    )
    print(f"{seconds}s, {peak_mb} MB, saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

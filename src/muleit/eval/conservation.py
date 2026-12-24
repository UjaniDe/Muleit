"""The M0 gate: money never appears or vanishes, checked after every event of many random runs.

    uv run python -m muleit.eval.conservation --runs 10000 --seed 20261224 --workers 4 --out runs/
"""

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from muleit.ledger import Ledger, LedgerError
from muleit.sim.events import (
    Deposit,
    Event,
    EventQueue,
    FailTransfer,
    PlaceHold,
    ReleaseHold,
    SettleTransfer,
    StartTransfer,
    Withdraw,
)

ACCOUNTS = ("a", "b", "c", "d", "e")
ACTIONS = 40  # per run; transfers and holds usually add a follow-up event
LAST_TIME = 60  # few distinct times, so ties are common


@dataclass(frozen=True)
class Outcome:
    counts: dict[str, int]
    final: str
    error: str | None = None


def random_events(rng: random.Random) -> list[Event]:
    """A shuffled list of events, some of them repeated."""
    events: list[Event] = []

    def new_id() -> str:
        return f"e{len(events)}"

    for n in range(ACTIONS):
        now = rng.randint(0, LAST_TIME)
        later = now + rng.randint(1, 10)
        account = rng.choice(ACCOUNTS)
        amount = rng.randint(1, 2_000)
        action = rng.choices(["deposit", "withdraw", "hold", "transfer"], [1, 2, 2, 5])[0]
        if action == "deposit":
            events.append(Deposit(now, new_id(), account, amount))
        elif action == "withdraw":
            events.append(Withdraw(now, new_id(), account, amount))
        elif action == "hold":
            events.append(PlaceHold(now, new_id(), f"h{n}", account, amount))
            if rng.random() < 0.5:
                events.append(ReleaseHold(later, new_id(), f"h{n}", rng.randint(1, amount)))
        else:
            dest = rng.choice(ACCOUNTS)
            events.append(StartTransfer(now, new_id(), f"t{n}", account, dest, amount))
            # The rest never finish, so some runs end with money still in transit.
            finish = rng.choices([SettleTransfer, FailTransfer, None], [7, 2, 1])[0]
            if finish:
                events.append(finish(later, new_id(), f"t{n}"))
    events += rng.sample(events, k=3)
    rng.shuffle(events)
    return events


def check(ledger: Ledger, deposited: int, withdrawn: int) -> None:
    """Raise `AssertionError` if money is missing, extra or wrongly held."""
    totals = ledger.totals()
    # Plain `assert` would be switched off by `python -O`.
    if totals.accounts + totals.in_transit + totals.left != totals.start + totals.added:
        raise AssertionError(f"money not conserved: {totals}")
    # Counted separately: crediting a deposit twice in both places would still balance above.
    if (totals.added, totals.left) != (deposited, withdrawn):
        raise AssertionError(f"expected added={deposited}, left={withdrawn}: {totals}")
    for account in ACCOUNTS:
        if not 0 <= ledger.held(account) <= ledger.balance(account):
            raise AssertionError(f"impossible hold or balance in account {account}")


def run_case(rng: random.Random, new_ledger: Callable[[], Ledger] = Ledger) -> Outcome:
    """Run one random case, checking the ledger after every event."""
    counts: Counter[str] = Counter()
    ledger = new_ledger()
    try:
        for account in ACCOUNTS:
            ledger.open_account(account, rng.randint(0, 5_000))
        queue = EventQueue()
        for event in random_events(rng):
            if not queue.push(event):
                counts["repeats ignored"] += 1
        deposited = withdrawn = 0
        check(ledger, deposited, withdrawn)
        while queue:
            event = queue.pop()
            name = type(event).__name__
            try:
                event.apply(ledger)
            except LedgerError:
                counts[f"{name} refused"] += 1
            else:
                counts[f"{name} applied"] += 1
                if isinstance(event, Deposit):
                    deposited += event.amount
                elif isinstance(event, Withdraw):
                    withdrawn += event.amount
            check(ledger, deposited, withdrawn)
            counts["checks after an event"] += 1
    except Exception as error:  # a crash is a failed run, and must not stop the others
        return Outcome(dict(counts), "", f"{type(error).__name__}: {error}")
    balances = [(name, ledger.balance(name), ledger.held(name)) for name in ACCOUNTS]
    return Outcome(dict(counts), repr((balances, asdict(ledger.totals()))))


def run_index(seed: int, index: int) -> Outcome:
    # Seeding each run by its own number makes the result independent of the worker count.
    return run_case(random.Random(f"{seed}:{index}"))


def run_all(runs: int, seed: int, workers: int) -> dict:
    """Run every case and return a summary that depends only on `runs`, `seed` and the code."""
    counts: Counter[str] = Counter()
    digest = hashlib.sha256()
    failures = []
    with ProcessPoolExecutor(workers) as pool:
        outcomes = pool.map(partial(run_index, seed), range(runs), chunksize=100)
        for index, outcome in enumerate(outcomes):
            counts.update(outcome.counts)
            digest.update(outcome.final.encode())
            if outcome.error:
                failures.append({"run": index, "error": outcome.error})
    return {
        "passed": runs > 0 and not failures,
        "runs": runs,
        "seed": seed,
        "failed_runs": len(failures),
        "first_failures": failures[:20],
        "counts": dict(sorted(counts.items())),
        "final_states_sha256": digest.hexdigest(),
    }


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=10_000)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    commit = git("rev-parse", "HEAD")
    uncommitted = bool(git("status", "--porcelain"))
    started = datetime.now(UTC)
    clock = time.perf_counter()
    result = run_all(args.runs, args.seed, args.workers)
    seconds = round(time.perf_counter() - clock, 1)

    run_id = f"m0-conservation-{started:%Y%m%dT%H%M%SZ}-{commit[:7]}"
    record = {
        "run_id": run_id,
        "data_source": "random ledger operations; no real or simulated customers",
        "commit": commit,
        "uncommitted_changes": uncommitted,
        "python": platform.python_version(),
        "workers": args.workers,
        "seconds": seconds,
        "result": result,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{run_id}.json"
    with path.open("x") as file:  # never overwrite a saved run
        json.dump(record, file, indent=2)
        file.write("\n")
    status = "PASSED" if result["passed"] else "FAILED"
    print(f"{status}: {args.runs} runs, {result['failed_runs']} failed, {seconds}s, saved {path}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

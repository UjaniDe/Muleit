"""When mules were flagged, using training and validation labels only.

    uv run python -m muleit.eval.flag_dates --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived

If many mules share one flag date, that date may be a clean-up or a data export, not the day anyone
noticed something. Predicting it would then mean little.
"""

import argparse
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from muleit.data.inspect_rbih import groups, shown
from muleit.eval.runs import save_run, start_run
from muleit.eval.snapshots import TRAIN, Account, Snapshot, load_labelled
from muleit.eval.splits import choose, load_split

MAX_ONE_DAY = 0.10


def busiest_day(flags: list[date]) -> dict:
    day, count = Counter(flags).most_common(1)[0]
    return {
        "day": str(day),
        "mules": shown(count),
        "share_percent": round(100 * count / len(flags), 1),
    }


def window_mules(accounts: list[Account], snapshot: Snapshot) -> list[Account]:
    """The mules a model is asked to find at this snapshot."""
    return [
        a
        for a in accounts
        if a.flagged
        and a.opened <= snapshot.day < a.flagged <= snapshot.window_end
        and a.flagged >= a.opened
    ]


def within_limit(*sets: list[Account]) -> bool:
    """Whether no day has too many of the flags in the last window, in any of the sets."""
    for accounts in sets:
        days = Counter(a.flagged for a in window_mules(accounts, TRAIN[-1]))
        if days and max(days.values()) > MAX_ONE_DAY * days.total():
            return False
    return True


def describe(accounts: list[Account]) -> dict:
    flagged = [a for a in accounts if a.flagged]
    windows = {}
    for snapshot in TRAIN:
        found = window_mules(accounts, snapshot)
        if len(found) >= 10:
            windows[f"{snapshot.day} to {snapshot.window_end}"] = {
                "mules": len(found),
                "days_with_a_flag": len({a.flagged for a in found}),
                "busiest_day": busiest_day([a.flagged for a in found]),
            }
    by_month = Counter(f"{a.flagged:%Y-%m}" for a in flagged)
    return {
        "mules": len(flagged),
        "by_month": {month: shown(n) for month, n in sorted(by_month.items())},
        "weekday": groups(Counter(f"{a.flagged:%A}" for a in flagged)),
        "windows": windows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("flag-dates")
    accounts = load_labelled(args.data.expanduser())
    split = load_split(args.derived.expanduser())
    train, validation = (choose(accounts, split, name) for name in ("train", "validation"))
    result = {
        "train": describe(train),
        "validation": describe(validation),
        "both": describe(train + validation),
    }
    result["one_day_limit_percent"] = 100 * MAX_ONE_DAY
    result["last_window_within_limit"] = within_limit(train, validation)
    path = save_run(args.runs, run | {"data_source": "RBIH-NFPC-Phase-2", "result": result})
    print(path.read_text())
    return 0 if result["last_window_within_limit"] else 1


if __name__ == "__main__":
    sys.exit(main())

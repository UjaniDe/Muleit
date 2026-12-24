"""Where do complete payments end, and did the same happen at earlier snapshots? Reads no labels.

    uv run python -m muleit.models.cutoff_check --data ~/muleit-data/rbih

Each of the last 15 days before a snapshot is compared with the same weekday in the four weeks
before them. A day is normal if payments, and accounts active, are both at least the lowest ever
seen for that weekday in ordinary weeks, for all accounts and for those outside part_0396.

A snapshot fails if its own last day isn't normal, or if its last week has under 80% of the
payments of the weeks before. One odd day earlier in the window is reported but doesn't fail it: a
cut-off runs to the end.
"""

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from muleit.data import rbih
from muleit.data.inspect_rbih import as_time
from muleit.eval.runs import save_run, start_run
from muleit.eval.snapshots import TEST, TRAIN
from muleit.models.dataset import last_file_accounts
from muleit.models.input_check import LOWEST_WEEK, WEEKS, by_week

WINDOW = 15  # days before a snapshot that are checked
STEADY = 18  # an account active on this many of 21 days would normally be active almost daily
ENDS = [snapshot.day for snapshot in TRAIN] + [TEST.day]
GROUPS = ("everyone", "outside the file")
Daily = dict[str, dict[str, Counter]]


def account_days(path: Path) -> pa.Table:
    """Payments for each account on each day. No other column is read."""
    parts = []
    for batch in rbih.batches(path, "transactions", ["account_id", "transaction_timestamp"]):
        times = as_time(pa.chunked_array([batch["transaction_timestamp"]]))
        table = pa.table({"account": batch["account_id"], "day": times.cast(pa.date32(), False)})
        parts.append(table.group_by(["account", "day"]).aggregate([([], "count_all")]))
    whole = pa.concat_tables(parts).group_by(["account", "day"])
    return whole.aggregate([("count_all", "sum")]).rename_columns(["account", "day", "payments"])


def steady_accounts(table: pa.Table, end: date) -> dict:
    """What accounts with near-daily payments did in the last week before `end`."""
    first = end - timedelta(days=27)
    chosen = pc.and_(pc.greater_equal(table["day"], first), pc.less_equal(table["day"], end))
    table = table.filter(chosen)
    active = np.zeros((0, 28), bool)
    if len(table):
        names = table["account"].combine_chunks().dictionary_encode()
        active = np.zeros((len(names.dictionary), 28), bool)
        place = table["day"].cast(pa.int32()).to_numpy() - (first - date(1970, 1, 1)).days
        active[names.indices.to_numpy(), place] = True
    active = active[active[:, :21].sum(axis=1) >= STEADY]
    last = 27 - np.argmax(active[:, ::-1], axis=1)
    stopped = ~active[:, 22:24]  # silent on the sixth or fifth day before the end
    return {
        "accounts": len(active),
        "active": active.sum(axis=0),
        "last": np.bincount(last, minlength=28),
        "silent": stopped.sum(axis=0),
        "silent_then_back": (stopped & active[:, 23:25]).sum(axis=0),
    }


def one_file(inside: set[str], path: Path) -> tuple[Daily, list[dict], pa.Table]:
    """Daily totals, steady accounts outside part_0396, and the rows of accounts inside it."""
    table = account_days(path)
    mark = pc.is_in(table["account"], pa.array(sorted(inside), pa.string()))
    parts = {"everyone": table, "outside the file": table.filter(pc.invert(mark))}
    daily: Daily = {}
    for group, part in parts.items():
        days = part.group_by("day").aggregate([("payments", "sum"), ([], "count_all")]).to_pylist()
        daily[group] = {
            "payments": Counter({d["day"]: d["payments_sum"] for d in days}),
            "active": Counter({d["day"]: d["count_all"] for d in days}),
        }
    outside = [steady_accounts(parts["outside the file"], end) for end in ENDS]
    recent = pc.greater_equal(table["day"], min(ENDS) - timedelta(days=27))
    return daily, outside, table.filter(pc.and_(mark, recent))


def ratio(counts: Counter, day: date, start: date) -> float:
    """A day against the same weekday in the four weeks before the window that began on `start`."""
    back = (day - start).days // 7 + 1
    usual = [counts[day - timedelta(days=7 * (back + week))] for week in range(4)]
    return counts[day] / float(np.mean(usual)) if any(usual) else 0.0


def ordinary_lowest(counts: Counter, first: date) -> dict[int, float]:
    """The lowest ratio seen for each weekday, never using the days being checked."""
    checked = {end - timedelta(days=n) for end in ENDS for n in range(WINDOW)}
    lowest = dict.fromkeys(range(7), np.inf)
    start = first
    while start + timedelta(days=WINDOW) <= ENDS[-1] - timedelta(days=WINDOW):
        for n in range(WINDOW):
            day = start + timedelta(days=n)
            if day not in checked:
                found = ratio(counts, day, start)
                lowest[day.weekday()] = min(lowest[day.weekday()], found)
        start += timedelta(days=7)
    return lowest


def check(daily: Daily, end: date, lowest: dict) -> dict:
    start = end - timedelta(days=WINDOW - 1)
    days, last_normal = {}, None
    for n in range(WINDOW):
        day = start + timedelta(days=n)
        ratios, normal = {}, True
        for group in GROUPS:
            for name, counts in daily[group].items():
                found = ratio(counts, day, start)
                ratios[f"{name}, {group}"] = round(found, 3)
                normal &= found >= lowest[group][name][day.weekday()]
        days[f"{day} {day:%a}"] = ratios | {"normal": bool(normal)}
        last_normal = day if normal else last_normal
    weeks = by_week(daily["everyone"]["payments"], end)
    known = [week for week in weeks[:-1] if week]
    share = weeks[-1] / float(np.mean(known))
    return {
        "days": days,
        "last_normal_day": str(last_normal),
        "last_week_share_of_normal": round(share, 3),
        "passes": last_normal == end and share >= LOWEST_WEEK,
    }


def add(parts: list[dict], end: date) -> dict:
    total = {name: sum(part[name] for part in parts) for name in parts[0]}
    days = [str(end - timedelta(days=27 - n)) for n in range(28)]
    size = max(total["accounts"], 1)

    def percent(counts: np.ndarray) -> dict:
        return {
            day: round(100 * float(count) / size, 1)
            for day, count in list(zip(days, counts, strict=True))[-10:]
        }

    return {
        "steady_accounts": int(total["accounts"]),
        "percent_active": percent(total["active"]),
        "percent_with_last_payment_on": percent(total["last"]),
        "percent_of_silent_accounts_back_next_day": {
            days[22 + n]: round(100 * float(back) / max(int(silent), 1), 1)
            for n, (silent, back) in enumerate(
                zip(total["silent"], total["silent_then_back"], strict=True)
            )
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("cutoff-check")
    data = args.data.expanduser()
    paths = rbih.all_transactions(data)
    daily: Daily = {g: {"payments": Counter(), "active": Counter()} for g in GROUPS}
    outside: list[list[dict]] = [[] for _ in ENDS]
    rows = []
    with ProcessPoolExecutor(4, initializer=pa.set_cpu_count, initargs=(2,)) as pool:
        for found, steady, inside in pool.map(partial(one_file, last_file_accounts(data)), paths):
            for group in GROUPS:
                for name in daily[group]:
                    daily[group][name].update(found[group][name])
            for place, part in enumerate(steady):
                outside[place].append(part)
            rows.append(inside)
    first = min(daily["everyone"]["payments"]) + timedelta(days=90)
    lowest = {
        g: {name: ordinary_lowest(counts, first) for name, counts in daily[g].items()}
        for g in GROUPS
    }
    inside_rows = pa.concat_tables(rows)
    result = {
        str(end): check(daily, end, lowest)
        | {
            "outside the file": add(outside[place], end),
            "in the file": add([steady_accounts(inside_rows, end)], end),
        }
        for place, end in enumerate(ENDS)
    }
    record = {
        "data_source": "RBIH-NFPC-Phase-2",
        "labels_used": False,
        "weeks_compared": WEEKS,
        "lowest_ordinary_ratio_monday_to_sunday": {
            g: {n: [round(v, 3) for v in low.values()] for n, low in found.items()}
            for g, found in lowest.items()
        },
    }
    print(save_run(args.runs, run | record | {"result": result}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

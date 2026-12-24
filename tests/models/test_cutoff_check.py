from collections import Counter
from datetime import date, timedelta

import numpy as np
import pyarrow as pa

from muleit.models.cutoff_check import ENDS, GROUPS, check, ordinary_lowest, steady_accounts

END, FIRST = ENDS[-1], date(2022, 1, 1)


def daily(fade=0, end=END):
    """Steady payments with a weekly pattern. The last `fade` days before `end` lose most."""
    rng = np.random.default_rng(1)
    counts = Counter()
    for n in range((END - FIRST).days + 1):
        day = FIRST + timedelta(days=n)
        usual = 1_000 if day.weekday() < 5 else 400
        faded = 0 <= (end - day).days < fade
        counts[day] = int(usual * (0.4 if faded else rng.uniform(0.97, 1.03)))
    return {group: {"payments": counts, "active": counts} for group in GROUPS}


def result(found, end=END):
    lowest = {
        group: {n: ordinary_lowest(c, FIRST + timedelta(days=40)) for n, c in counts.items()}
        for group, counts in found.items()
    }
    return check(found, end, lowest)


def test_the_last_normal_day_is_the_one_before_a_fade():
    found = result(daily(fade=7))
    assert found["last_normal_day"] == "2025-06-23"
    assert not found["passes"]


def test_a_fade_at_a_known_snapshot_fails_even_though_it_is_in_the_history():
    """The days being checked must never help to decide what is ordinary."""
    assert not result(daily(fade=5, end=ENDS[2]), ENDS[2])["passes"]


def test_a_fade_only_outside_the_file_is_noticed():
    found = daily()
    found["outside the file"] = daily(fade=3)["everyone"]
    assert result(found)["last_normal_day"] == "2025-06-27"


def test_complete_payments_pass():
    # The last day is judged against the lowest ordinary ratio, so it is set to a usual value.
    found = daily()
    found["everyone"]["payments"][END] = 1_000
    assert result(found)["passes"]


def test_accounts_that_stop_are_told_apart_from_quiet_days():
    rows = []
    for n in range(28):
        day = END - timedelta(days=27 - n)
        rows += [("steady", day)] + [("stops", day)] * (n < 22) + [("pauses", day)] * (n != 22)
        rows += [("rare", day)] * (n % 9 == 0)
    accounts, days = zip(*rows, strict=True)
    found = steady_accounts(pa.table({"account": accounts, "day": days}), END)
    assert found["accounts"] == 3
    assert found["last"][[21, 27]].tolist() == [1, 2]
    assert (found["silent"][0], found["silent_then_back"][0]) == (2, 1)

from datetime import date, timedelta

import pytest

from muleit.eval.flag_dates import describe, within_limit
from muleit.eval.snapshots import Account

OPENED = date(2020, 1, 1)


def flagged(days):
    return [Account(f"a{n}", OPENED, day) for n, day in enumerate(days)]


def spread(count):
    return [date(2025, 1, 1) + timedelta(days=n) for n in range(count)]


@pytest.mark.parametrize(("on_one_day", "allowed"), [(10, True), (11, False)])
def test_more_than_ten_percent_on_one_day_is_too_many(on_one_day, allowed):
    accounts = flagged([date(2025, 6, 22)] * on_one_day + spread(100 - on_one_day))
    assert within_limit(accounts) == allowed
    assert not within_limit(accounts, flagged([date(2025, 6, 1)] * 5))


def test_only_mules_a_model_could_find_are_counted():
    accounts = flagged(spread(20)) + [
        Account("opened later", date(2025, 2, 1), date(2025, 6, 22)),
        Account("impossible", date(2024, 6, 1), date(2024, 5, 1)),
        Account("innocent", OPENED, None),
    ]
    report = describe(accounts)
    assert report["windows"]["2024-12-31 to 2025-06-30"]["mules"] == 20
    assert report["mules"] == 22
    assert report["by_month"] == {"2024-05": "<10", "2025-01": 20, "2025-06": "<10"}

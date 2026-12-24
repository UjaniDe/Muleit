from collections import Counter
from datetime import date, timedelta

import pyarrow as pa
import pyarrow.parquet as pq

from muleit.models.features import features
from muleit.models.input_check import by_week, describe, per_day, problems
from tests.models.test_features import DAY as FEATURE_DAY
from tests.models.test_features import HISTORY, moves

DAY = date(2025, 6, 30)
STEADY = [100] * 26
FINE = {
    "no_transactions": {"30d": {"percent": 10.0}, "180d": {"percent": 2.0}},
    "missing_percent": {"mean_size_30d": 10.0},
}


def test_nothing_is_reported_when_both_dates_look_alike():
    assert problems(DAY, DAY, STEADY, FINE, FINE) == []


def test_payments_that_stop_early_are_noticed():
    assert len(problems(DAY, date(2025, 6, 20), STEADY, FINE, FINE)) == 1
    assert problems(DAY, DAY, STEADY[:-1] + [79], FINE, FINE) == [
        "week 26 of 26 has only 79% of normal"
    ]


def test_quiet_accounts_and_missing_values_are_noticed():
    worse = {
        "no_transactions": {"30d": {"percent": 15.1}, "180d": {"percent": 2.0}},
        "missing_percent": {"mean_size_30d": 4.0},
    }
    assert len(problems(DAY, DAY, STEADY, FINE, worse)) == 2


def test_weeks_end_on_the_snapshot_date():
    counts = Counter({DAY: 1, DAY - timedelta(days=6): 1, DAY - timedelta(days=7): 1})
    counts[DAY + timedelta(days=1)] = 50
    assert by_week(counts, DAY)[-3:] == [0, 1, 2]


def test_days_are_counted_from_a_file(tmp_path):
    path = tmp_path / "part.parquet"
    times = ["2025-06-30T23:59:59", "2025-06-30T00:00:00", "2025-06-29T12:00:00"]
    pq.write_table(pa.table({"transaction_timestamp": times}), path)
    assert per_day(path) == {DAY: 2, date(2025, 6, 29): 1}


def test_an_account_with_no_transactions_counts_as_quiet():
    found = describe(["a", "nobody"], features(moves(HISTORY), FEATURE_DAY))
    assert found["no_transactions"]["180d"] == {"accounts": 1, "percent": 50.0}
    assert found["missing_percent"]["mean_size_30d"] == 50.0

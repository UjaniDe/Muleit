import random

import pytest

from muleit.eval.detection import share_interval, top_alerts


def test_improvement_is_measured_against_the_sets_own_rate():
    labels = {f"a{n}": int(n < 20) for n in range(1_000)}
    scores = {name: float(int(name[1:]) < 10) for name in labels}
    result = top_alerts(scores, labels, alerts=10)
    assert (result["mules"], result["set_rate_percent"], result["times_better"]) == (10, 2.0, 50.0)
    assert result["times_better_low"] < 50 == result["times_better_high"]


def test_ties_do_not_favour_the_order_accounts_come_in():
    labels = {f"a{n}": int(n < 200) for n in range(2_000)}
    result = top_alerts(dict.fromkeys(labels, 0.0), labels, alerts=500)
    assert 0.7 < result["times_better"] < 1.3


def test_finding_nothing_still_has_an_interval():
    low, high = share_interval(0, 100)
    assert low == 0 and 0.03 < high < 0.04


def test_interval_covers_the_truth_about_95_percent_of_the_time():
    rng = random.Random(1)
    covered = 0
    for _ in range(2_000):
        low, high = share_interval(sum(rng.random() < 0.1 for _ in range(100)), 100)
        covered += low <= 0.1 <= high
    assert 0.92 < covered / 2_000 < 0.98


def test_too_few_accounts_is_an_error():
    with pytest.raises(ValueError):
        top_alerts({"a": 1.0}, {"a": 1})

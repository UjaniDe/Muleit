import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from muleit.eval.detection import auc
from muleit.eval.snapshots import TRAIN
from muleit.models.shortcut import BinnedModel, file_positions, measure, rates


def test_auc_at_its_extremes():
    assert auc([3, 4], [1, 2])[0] == 1
    assert auc([1, 2], [3, 4])[0] == 0
    assert auc([1, 1], [1, 1])[0] == 0.5
    assert auc([2, 4], [1, 3])[0] == 0.75


def test_auc_interval_covers_guessing_about_95_percent_of_the_time():
    rng = random.Random(1)
    covered = 0
    for _ in range(400):
        _, low, high = auc([rng.random() for _ in range(60)], [rng.random() for _ in range(300)])
        covered += low <= 0.5 <= high
    assert 0.92 <= covered / 400 <= 0.98


def test_model_finds_a_pattern_in_the_middle():
    rows = [(n,) for n in range(1_000)]
    model = BinnedModel().fit(rows, [int(400 <= n < 600) for n in range(1_000)])
    assert model.score((500,)) > model.score((10,))
    assert model.score((500,)) > model.score((990,))


@pytest.mark.parametrize("leaks", [True, False])
def test_a_planted_leak_is_found_and_no_leak_is_not(leaks):
    rng = random.Random(3)

    def people(prefix, count):
        chosen = {}
        for n in range(count):
            # With the leak, account numbers in the middle are usually mules.
            chance = 0.2 if leaks and 0.4 < n / count < 0.6 else 0.02
            chosen[f"{prefix}_{n * 10_000 // count}"] = int(rng.random() < chance)
        return chosen

    train = [people("t", 3_000) for _ in TRAIN]
    everyone, number = lambda a: True, lambda a, day: (int(a.split("_")[1]),)
    result = measure(everyone, number, train, people("v", 3_000))
    assert (result["low"] > 0.5) == leaks
    assert (result["top_100"]["times_better_low"] > 1) == leaks


def test_accounts_that_are_not_used_cannot_affect_the_result():
    rng = random.Random(4)
    people = {f"x_{n}": int(rng.random() < 0.1) for n in range(2_000)}
    extra = {f"skip_{n}": 1 for n in range(500)}

    def result(chosen):
        uses, number = lambda a: a.startswith("x"), lambda a, day: (int(a.split("_")[1]),)
        return measure(uses, number, [chosen for _ in TRAIN], chosen)

    assert result(people | extra) == result(people)


def test_rates_inside_and_outside_a_group():
    labels = {f"a{n}": int(n < 30) for n in range(200)}
    found = rates(lambda a: int(a[1:]) < 100, labels)
    assert (found["in"]["rate_percent"], found["not in"]["rate_percent"]) == (30.0, 0.0)
    assert found["in"]["low"] < 30 < found["in"]["high"]


def test_file_positions_notice_the_last_file(tmp_path):
    (tmp_path / "transactions/batch-1").mkdir(parents=True)
    for number, accounts in enumerate([["a", "a", "b"], ["c"], ["d", "b"]], 1):
        path = tmp_path / f"transactions/batch-1/part_000{number}.parquet"
        pq.write_table(pa.table({"account_id": accounts}), path)
    assert file_positions(tmp_path) == {
        "a": (0, 0, 1, 0),
        "b": (0, 1, 2, 2),
        "c": (1, 0, 1, 1),
        "d": (2, 0, 1, 2),
    }

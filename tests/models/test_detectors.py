from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from muleit.eval.detection import (
    area,
    compare,
    evaluate,
    group_score,
    probability_check,
    weighted_auc,
)
from muleit.models import boosted
from muleit.models.boosted import Calibration, fold, held_out_scores, reasons, train
from muleit.models.dataset import Rows
from muleit.models.rules import Rules

SMALL = {"max_depth": 2, "min_child_weight": 1}


def people(seed, count=3_000, signal=1.5):
    """`through` finds mules. `mark` only shows who is in the file, where mules are common."""
    rng = np.random.default_rng(seed)
    in_file = rng.random(count) < 0.2
    labels = (rng.random(count) < np.where(in_file, 0.2, 0.02)).astype(int)
    values = np.column_stack(
        [rng.normal(size=count) + signal * labels, rng.normal(size=count) + 5 * in_file]
    )
    accounts = np.array([f"{seed}-{n}" for n in range(count)])
    return Rows(date(2024, 12, 31), accounts, ("through", "mark"), values, labels, in_file, {})


def test_trees_ignore_a_mark_that_only_shows_the_file():
    scores = train([people(1, signal=0)], SMALL, 30, 1).predict(boosted.matrix(people(2, signal=0)))
    rows = people(2, signal=0)
    assert area(scores, rows.labels)["auc"] < 0.6  # the mark alone would give about 0.75
    assert area(rows.column("mark"), rows.labels)["auc"] > 0.7


def test_an_account_is_never_scored_by_a_model_that_saw_it():
    accounts = np.array([f"a{n}" for n in range(500)])
    assert set(fold(accounts)) == set(range(boosted.FOLDS))
    assert (fold(accounts) == fold(accounts[::-1])[::-1]).all()
    # The inputs are noise, so scoring above chance would mean accounts were seen in training.
    # That gives about 0.73. Averaging eight datasets keeps luck out of the answer.
    deep = {"max_depth": 8, "min_child_weight": 0}
    results = []
    for seed in range(8):
        rows = people(100 + seed, signal=0)
        rows = replace(rows, values=np.random.default_rng(seed).normal(size=(3_000, 2)))
        scores = held_out_scores([rows, rows], deep, (50,), [1])[50]
        results.append(area(scores, rows.labels)["auc"])
    assert np.mean(results) == pytest.approx(0.5, abs=0.03)


def test_shorter_training_is_the_start_of_the_longer_one():
    rows = people(4)
    both = held_out_scores([rows], SMALL, (5, 20), [1])
    assert np.allclose(both[5], held_out_scores([rows], SMALL, (5,), [1])[5])


def test_calibration_restores_the_real_mule_rate_and_keeps_the_order():
    rows = people(5)
    scores = held_out_scores([rows], SMALL, (30,), [1])[30]
    fixed = Calibration.fit(scores, rows.labels)(scores)
    assert fixed.mean() == pytest.approx(rows.labels.mean(), rel=0.01)
    assert (np.argsort(fixed, kind="stable") == np.argsort(scores, kind="stable")).all()
    check = probability_check(fixed, rows)
    assert check["everyone"]["expected_percent"] == check["everyone"]["actual_percent"]


def test_reasons_name_what_raised_the_score():
    rows = people(6)
    models = [train([rows], SMALL, 30, seed) for seed in (1, 2)]
    highest = int(np.argmax(rows.column("through")))
    found = reasons(models, rows)[highest]
    assert found[0][0] == "through" and found[0][1] > 0


def test_rules_give_a_point_for_each_sign_and_none_for_missing_numbers():
    rows = replace(people(7, count=4), names=("a", "b"))
    rows = replace(rows, values=np.array([[1, 1], [9, 1], [9, 9], [np.nan, 9]], float))
    rules = Rules({"a": 5.0, "b": 5.0})
    assert rules.score(rows).tolist() == [0, 1, 2, 1]
    assert rules.reasons(rows, 1) == ["a"]


def test_rule_levels_do_not_depend_on_labels():
    names = ("through_ratio_30d", "same_day_through_30d", "money_in_30d", "counterparties_30d")
    names += ("near_limit_share_30d", "night_share_30d", "cash_out_share_30d", "money_in_change")
    values = np.random.default_rng(1).random((1_000, 8))
    rows = replace(people(8, count=1_000), names=names, values=values)
    rules = Rules.fit(rows, 30, 0.9)
    assert rules == Rules.fit(replace(rows, labels=1 - rows.labels), 30, 0.9)
    assert rules.score(rows).mean() == pytest.approx(0.8, abs=0.01)


def test_recognising_the_file_is_worth_nothing_when_choosing_models():
    rows = people(9)
    assert area(rows.in_file.astype(float), rows.labels)["auc"] > 0.7
    assert group_score(rows.in_file.astype(float), rows) == 0.5


def test_late_mules_are_false_alarms_and_early_catches():
    rows = people(10)
    first = [str(a) for a in rows.accounts[rows.labels == 0][:3]]
    late = {name: date(2025, 7, 1 + 10 * n) for n, name in enumerate(first)}
    scores = np.isin(rows.accounts, first) * 10.0 + rows.labels
    result = evaluate(scores, replace(rows, late=late))
    assert result["early_catches"] == {"mules": 3, "median_days_before_flag": 192.0}
    assert result["strict"]["top_100"]["mules"] == 97
    assert result["late mules left out"]["top_100"]["mules"] == 100


def test_comparison_is_zero_for_the_same_scores_and_clear_for_better_ones():
    rows = people(11)
    rng = np.random.default_rng(1)
    noise = np.random.default_rng(2).random(3_000)
    same = compare(noise, noise, rows, rng)["mules_in_top_100"]
    assert (same["difference"], same["low"], same["high"]) == (0, 0, 0)
    better = compare(rows.column("through"), noise, rows, rng)
    assert better["mules_in_top_100"]["low"] > 0
    assert better["average_of_both_file_groups"]["low"] > 0


def test_weighted_auc_matches_repeating_the_rows():
    rng = np.random.default_rng(1)
    scores, labels = rng.integers(0, 5, 200).astype(float), rng.integers(0, 2, 200)
    counts = rng.integers(0, 3, 200)
    repeated = area(np.repeat(scores, counts), np.repeat(labels, counts))["auc"]
    assert weighted_auc(scores, labels, counts) == pytest.approx(repeated, abs=0.0006)

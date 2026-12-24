from dataclasses import replace

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from muleit.eval.detection import area, average_precision, compare, curve
from muleit.models import crossval
from muleit.models.dataset import ARTEFACTS, apply, balance
from muleit.models.features import WINDOWS
from muleit.models.logistic import Logistic
from muleit.models.rules import SIGNS, Rules
from tests.models.test_detectors import people

COLUMNS = ("account_age", "days_since_last", "money_in_change", "transactions_change") + tuple(
    f"{name}_{days}d"
    for days in WINDOWS
    for name in (
        "transactions money_in largest mean_size counterparties near_limit_share round_share "
        "night_share cash_out_share through_ratio"
    ).split()
)


def bank(seed, sign="night_share_30d", count=3_000):
    """Random accounts where one input is higher for mules."""
    rows = people(seed, count)
    rng = np.random.default_rng(seed)
    values = rng.random((count, len(COLUMNS)))
    values[:, COLUMNS.index(sign)] += rows.labels
    values[:, COLUMNS.index("account_age")] = 1_000
    return replace(rows, names=COLUMNS, values=values)


def test_rules_keep_the_sign_that_helps_and_say_why():
    rules = Rules.fit([bank(1)], 30, (0.9, 0.99), 1)
    assert list(rules.levels) == ["payments at night"]
    rows = bank(2)
    scores = rules.score(rows)
    assert area(scores, rows.labels)["low"] > 0.7
    assert rules.reasons(rows, int(np.argmax(scores))) == ["payments at night"]


def test_a_sign_is_never_turned_round():
    """Mules with fewer night payments must not make night payments look safe."""
    rows = bank(3)
    opposite = replace(rows, labels=1 - rows.labels)
    assert "payments at night" not in Rules.fit([opposite], 30, (0.9,), len(SIGNS)).levels


def test_missing_numbers_never_count_against_anyone():
    rows = bank(4, count=1_000)
    rules = Rules(30, {"payments at night": (0.5,)})
    values = rows.values.copy()
    values[:, COLUMNS.index("night_share_30d")] = np.nan
    assert rules.score(replace(rows, values=values)).sum() == 0


def test_quiet_then_active_needs_an_old_account_and_little_history():
    rows = bank(5, count=4)
    values = rows.values.copy()
    for name, column in {
        "transactions_30d": [40, 40, 40, 0],
        "transactions_180d": [42, 90, 42, 3],
        "account_age": [900, 900, 100, 900],
    }.items():
        values[:, COLUMNS.index(name)] = column
    found = SIGNS["quiet account suddenly active"](replace(rows, values=values), 30)
    assert found.tolist() == [40, 0, 0, 0]


@pytest.mark.parametrize("scale", ["log", "rank"])
def test_logistic_finds_the_signal_and_ignores_the_mark_of_the_file(scale):
    rows = people(12)
    model = Logistic.fit([people(13)], scale, 10.0)
    assert area(model.score(rows), rows.labels)["low"] > 0.75
    blind = people(14, signal=0)
    scores = Logistic.fit([people(15, signal=0)], scale, 10.0).score(blind)
    assert area(scores, blind.labels)["auc"] < 0.6  # the mark alone would give about 0.75


def test_logistic_accepts_missing_numbers():
    rows = people(16)
    values = rows.values.copy()
    values[::3, 0] = np.nan
    scores = Logistic.fit([replace(rows, values=values)], "log", 10.0).score(rows)
    assert np.isfinite(scores).all()


def test_choices_are_made_on_accounts_the_model_never_saw():
    class Spy:
        seen = []

        @classmethod
        def fit(cls, parts, size):
            spy = cls()
            spy.accounts = {a for rows in parts for a in rows.accounts}
            return spy

        def score(self, rows):
            assert not self.accounts & set(rows.accounts)
            Spy.seen += list(rows.accounts)
            return rows.column("through")

    rows = people(17)
    tried = crossval.tune([rows.only(rows.labels == 0), rows], Spy, ({"size": 1},))
    assert sorted(Spy.seen) == sorted(rows.accounts)  # everyone is scored exactly once
    assert tried[0]["score"] > 0.7


def test_pr_auc_matches_scikit_learn_with_ties_and_repeats():
    rng = np.random.default_rng(1)
    scores, labels = rng.integers(0, 8, 400).astype(float), rng.integers(0, 2, 400)
    counts = rng.integers(0, 3, 400)
    expected = average_precision_score(labels, scores, sample_weight=counts)
    assert average_precision(scores, labels, counts) == pytest.approx(expected)


def test_curve_counts_mules_and_has_sensible_intervals():
    rows = people(18)
    mules = int(rows.labels.sum())
    perfect = curve(rows.labels.astype(float), rows, np.random.default_rng(1))
    assert perfect["pr_auc"] == 1
    assert perfect["found"]["50"]["mules"] == 50
    assert perfect["found"]["500"]["mules"] == perfect["found"]["500"]["high"] == mules
    guess = curve(np.random.default_rng(2).random(3_000), rows, np.random.default_rng(1))
    assert guess["pr_auc_low"] < guess["pr_auc_guessing"] * 1.3
    assert guess["pr_auc_low"] < guess["pr_auc"] < guess["pr_auc_high"]


def test_comparison_covers_pr_auc():
    rows = people(19)
    noise = np.random.default_rng(1).random(3_000)
    better = compare(rows.column("through"), noise, rows, np.random.default_rng(1))
    assert better["pr_auc"]["low"] > 0


def test_artefact_inputs_can_be_left_out_by_name():
    rows = bank(20)
    assert set(ARTEFACTS) == {
        "counterparties_180d",
        "near_limit_share_30d",
        "near_limit_share_90d",
        "near_limit_share_180d",
    }
    fewer = rows.without(ARTEFACTS)
    assert not set(ARTEFACTS) & set(fewer.names)
    assert (fewer.column("night_share_30d") == rows.column("night_share_30d")).all()
    with pytest.raises(ValueError, match="No such inputs"):
        rows.without(("typo",))


def test_logistic_is_fully_trained_even_when_mules_are_rare():
    rows = people(21, count=20_000)
    keep = (rows.labels == 0) | (np.arange(20_000) % 8 == 0)  # about 0.7% mules
    rows = rows.only(keep)
    steps = Logistic.fit([rows], "log", 1.0).steps
    weight = apply(balance(rows.in_file, rows.labels), rows.in_file, rows.labels)
    expected = np.average(steps.predict_proba(rows.values)[:, 1], weights=weight)
    # When training has finished, the average probability equals the mule rate.
    assert expected == pytest.approx(np.average(rows.labels, weights=weight), rel=0.005)

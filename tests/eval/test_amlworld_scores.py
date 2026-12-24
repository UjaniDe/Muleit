import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from muleit.eval.amlworld_scores import (
    Ranked,
    differences,
    largest_share,
    precision_recall_areas,
    schemes,
)


def test_laundering_payments_that_share_accounts_form_one_group() -> None:
    #                  A>B  B>C  D>E  A>F  G>H  B>B
    sender = np.array([0, 1, 3, 0, 6, 1])
    receiver = np.array([1, 2, 4, 5, 7, 1])
    labels = np.array([1, 1, 1, 0, 0, 0])
    groups = schemes(sender, receiver, labels)
    assert groups[0] == groups[1]  # they share B
    assert groups[2] != groups[0]
    assert groups[3] == groups[0]  # a normal payment goes with its sender, A
    assert groups[4] not in groups[:4]
    assert groups[5] == groups[0]


def test_normal_payments_do_not_join_groups() -> None:
    groups = schemes(np.array([0, 1]), np.array([1, 2]), np.array([0, 0]))
    assert groups[0] != groups[1]


def test_largest_share_counts_laundering_only() -> None:
    assert largest_share(np.array([0, 0, 1, 1, 1, 2]), np.array([1, 1, 1, 0, 0, 0])) == 2 / 3


def test_pr_auc_matches_scikit_learn_with_ties_and_repeats() -> None:
    rng = np.random.default_rng(1)
    labels = (rng.random(2000) < 0.05).astype(int)
    scores = np.round(rng.random(2000) + 0.3 * labels, 2)  # many ties
    groups = rng.integers(0, 300, 2000)
    counts = np.bincount(rng.integers(0, 300, 300), minlength=300)
    found = Ranked.of(scores, labels, groups).area(counts)
    expected = average_precision_score(labels, scores, sample_weight=counts[groups])
    assert found == pytest.approx(expected)


def example(boost: float, seeds: int = 3) -> tuple[dict, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    labels = (rng.random(3000) < 0.1).astype(int)
    groups = np.arange(3000) // 5
    base = [rng.normal(labels, 1) for _ in range(seeds)]
    better = [found + boost * labels for found in base]
    return {"better": better, "base": base, "one": base[:1]}, labels, groups


def test_a_model_is_level_with_itself() -> None:
    scores, labels, groups = example(boost=0)
    areas = precision_recall_areas(scores, labels, groups, np.random.default_rng(1), draws=50)
    found = differences(areas, "better", "base", np.random.default_rng(1))
    assert found["difference"] == 0
    assert found["low"] <= 0 <= found["high"]


def test_a_clear_gain_has_an_interval_above_zero() -> None:
    scores, labels, groups = example(boost=1)
    areas = precision_recall_areas(scores, labels, groups, np.random.default_rng(1), draws=100)
    found = differences(areas, "better", "one", np.random.default_rng(1))
    assert 0 < found["low"] < found["difference"] < found["high"]


def test_groups_give_a_wider_interval_than_single_payments() -> None:
    """Each group is found or missed together, so there is less evidence than payments."""
    rng = np.random.default_rng(5)
    groups = np.arange(4000) // 20
    labels = (groups < 60).astype(int)
    scores = {"a": [labels + rng.normal(0, 1, 200)[groups]], "b": [rng.random(4000)]}

    def width(blocks: np.ndarray) -> float:
        areas = precision_recall_areas(scores, labels, blocks, np.random.default_rng(1), draws=200)
        found = differences(areas, "a", "b", np.random.default_rng(1))
        return found["high"] - found["low"]

    assert width(groups) > 2 * width(np.arange(4000))

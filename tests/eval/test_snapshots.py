from datetime import date

import pytest

from muleit.eval.snapshots import TEST, TRAIN, VALIDATION, Account, Snapshot, examples

SNAPSHOT = Snapshot(date(2024, 6, 30), date(2024, 12, 31))


def judge(opened, flagged):
    found = examples([Account("a", opened, flagged)], SNAPSHOT)
    return found.labels.get("a", next(iter(found.left_out), None))


@pytest.mark.parametrize(
    ("opened", "flagged", "expected"),
    [
        (date(2020, 1, 1), None, 0),
        (date(2024, 6, 30), None, 0),
        (date(2024, 7, 1), None, "others not open yet"),
        (date(2024, 7, 1), date(2024, 8, 1), "mules not open yet"),
        (date(2020, 1, 1), date(2024, 6, 30), "already flagged"),
        (date(2020, 1, 1), date(2024, 7, 1), 1),
        (date(2020, 1, 1), date(2024, 12, 31), 1),
        (date(2020, 1, 1), date(2025, 1, 1), 0),
        (date(2024, 5, 1), date(2024, 4, 1), "flagged before opening"),
    ],
)
def test_who_counts_at_a_snapshot(opened, flagged, expected):
    assert judge(opened, flagged) == expected


def test_strict_scoring_keeps_late_mules_and_the_other_leaves_them_out():
    opened = date(2020, 1, 1)
    found = examples(
        [
            Account("late", opened, date(2025, 1, 1)),
            Account("mule", opened, date(2024, 12, 31)),
            Account("innocent", opened, None),
        ],
        SNAPSHOT,
    )
    assert found.labels == {"late": 0, "mule": 1, "innocent": 0}
    assert found.without_late() == {"mule": 1, "innocent": 0}
    assert found.late == {"late": date(2025, 1, 1)}


def test_training_answers_are_all_known_before_the_test_begins():
    assert all(snapshot.window_end <= TEST.day for snapshot in (*TRAIN, VALIDATION))

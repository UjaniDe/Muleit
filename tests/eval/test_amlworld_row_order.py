import numpy as np

from muleit.eval.amlworld_row_order import neighbours, shuffle_minutes


def test_neighbours_follow_the_raw_file_and_skip_gaps() -> None:
    rows = np.array([3, 1, 2, 10, 11])  # lines 4-9 belong to other days
    labels = np.array([0, 1, 1, 0, 0])
    found = neighbours(rows, labels)
    assert found == {"after_laundering_percent": 50.0, "after_normal_percent": 0.0}


def test_shuffling_mixes_payments_only_inside_their_minute() -> None:
    minutes = np.repeat([4, 5, 9], 50)
    order = shuffle_minutes(minutes, np.random.default_rng(1))
    assert minutes[order].tolist() == minutes.tolist()
    assert sorted(order) == list(range(150))
    assert order.tolist() != list(range(150))
    again = shuffle_minutes(minutes, np.random.default_rng(1))
    assert order.tolist() == again.tolist()

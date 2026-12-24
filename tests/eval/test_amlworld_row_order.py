import numpy as np

from muleit.eval.amlworld_row_order import (
    laundered_before,
    neighbours,
    renumbered,
    shuffle_minutes,
)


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


def ids() -> dict[str, np.ndarray]:
    return {
        "from_account": np.array([1.0, 2.0, 3.0, 1.0]),
        "to_account": np.array([2.0, 3.0, 4.0, 9.0]),
        "from_bank": np.array([1.0, 1.0, 1.0, 2.0]),
        "to_bank": np.array([1.0, 1.0, 1.0, 2.0]),
    }


def test_an_account_keeps_one_random_number_on_both_ends() -> None:
    found = renumbered(ids(), np.random.default_rng(1))
    assert found["to_account"][0] == found["from_account"][1]
    assert found["from_account"][0] == found["from_account"][3]
    assert len(set(found["from_account"]) | set(found["to_account"])) == 5


def test_laundered_before_uses_only_the_days_learned_from() -> None:
    fit = np.array([True, False, False, False])
    labels = np.array([1, 0, 1, 0])
    # The last payment has the same account number at another bank, so it is another account.
    assert laundered_before(ids(), labels, fit).tolist() == [True, True, False, False]


def test_accounts_with_close_numbers_at_a_large_bank_stay_apart() -> None:
    first = float(0x8000EBD30)
    found = laundered_before(
        {
            "from_account": np.array([first, first + 16]),
            "to_account": np.array([first, first + 16]),
            "from_bank": np.array([356_000.0, 356_000.0]),
            "to_bank": np.array([356_000.0, 356_000.0]),
        },
        np.array([1, 0]),
        np.array([True, False]),
    )
    assert found.tolist() == [True, False]

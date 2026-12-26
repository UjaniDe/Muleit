from pathlib import Path

import numpy as np

from muleit.data import amlworld
from muleit.models import amlworld_after_test as after


def test_a_payment_sent_to_another_account_is_out_of_balance_once() -> None:
    sender = np.array([0, 0, 1, 2])
    receiver = np.array([3, 3, 4, 2])  # the last one pays itself, so it is left out
    found = after.balance(sender, receiver, np.array([3, 4, 4, 2]))
    assert found["payments"] == 3
    assert found["share_of_payments_out_of_balance"] == 1 / 3
    assert (found["accounts_paid"], found["accounts_paid_a_different_number"]) == (2, 2)
    assert found["largest_change"] == 1


def test_swapping_receivers_evenly_stays_in_balance() -> None:
    found = after.balance(np.array([0, 1]), np.array([2, 3]), np.array([3, 2]))
    assert found["share_of_payments_out_of_balance"] == 0
    assert found["accounts_paid_a_different_number"] == 0


def test_only_days_after_the_test_are_described(tmp_path: Path) -> None:
    days = [(9, 1), (10, 1), (11, 1), (11, 0), (18, 1)]
    lines = [f"2022/09/{d:02} 00:05,1,A,2,B,5.00,Euro,5.00,Euro,ACH,{label}\n" for d, label in days]
    (tmp_path / "raw.csv").write_text(amlworld.HEADER + "\n" + "".join(lines))
    found = after.left_out_days(tmp_path / "raw.csv")
    assert (found["payments"], found["laundering"]) == (3, 2)
    assert found["by_day"]["11 September"] == {"payments": 2, "laundering": 1}
    assert list(found["by_day"]) == ["11 September", "18 September"]

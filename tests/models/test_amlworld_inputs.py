from pathlib import Path

import numpy as np
import pytest

from muleit.data import amlworld
from muleit.eval import amlworld_split as split
from muleit.models import amlworld_inputs as inputs
from muleit.models import amlworld_link_check as check


def line(minute: int, sender: str, receiver: str, amount: float = 10, kind: str = "ACH", label=0):
    time = f"2022/09/{1 + minute // 1440:02} {minute % 1440 // 60:02}:{minute % 60:02}"
    return f"{time},1,{sender},1,{receiver},{amount:.2f},Euro,{amount:.2f},Euro,{kind},{label}\n"


def loaded(folder: Path, lines: list[str], seed: int = 1) -> inputs.Payments:
    folder.mkdir(exist_ok=True)
    raw = folder / "raw.csv"
    raw.write_text(amlworld.HEADER + "\n" + "".join(lines))
    (folder / "lock.json").unlink(missing_ok=True)
    split.prepare(raw, folder / "derived", folder / "lock.json")
    return inputs.load(folder / "derived", ["train"], seed)


def in_file_order(payments: inputs.Payments, columns: dict) -> dict[str, np.ndarray]:
    back = np.argsort(payments.kept)
    return {name: column[back] for name, column in columns.items()}


def busy(seed: int, label: int = 0, size: int = 3000) -> list[str]:
    rng = np.random.default_rng(seed)
    minutes = np.sort(rng.integers(0, 4000, size))
    names = np.array(list("ABCDEFGH"))
    return [
        line(m, *rng.choice(names, 2), float(a), str(k), label)
        for m, a, k in zip(
            minutes,
            rng.integers(1, 10**6, size) / 100,
            rng.choice(["ACH", "Cheque"], size),
            strict=True,
        )
    ]


def everything(payments: inputs.Payments) -> dict[str, np.ndarray]:
    return payments.own | inputs.links(payments)


def test_link_inputs_by_hand(tmp_path: Path) -> None:
    payments = loaded(
        tmp_path,
        [
            line(0, "A", "B", 40),
            line(10, "C", "B", 60, "Cheque"),
            line(20, "B", "D", 50),
            line(30, "D", "B", 5),
            line(2000, "B", "D", 80),
        ],
    )
    found = in_file_order(payments, inputs.links(payments))
    third, last = ({name: float(c[i]) for name, c in found.items()} for i in (2, 4))
    assert (third["sender_sent"], third["sender_received"]) == (0, 2)
    assert (third["sender_partners_paying"], third["sender_ach_received"]) == (2, 1)
    assert third["sender_mean_received"] == 50
    assert third["sender_since_received"] == 10
    assert np.isnan(third["sender_since_sent"])
    assert third["money_in_24h_over_amount"] == 2  # 100 came in, 50 goes out
    assert (last["pair_before"], last["pair_returned"], last["since_pair"]) == (1, 1, 1980)
    assert (last["sender_received"], last["sender_received_24h"]) == (3, 0)
    assert last["sender_partners_paid"] == 1
    # B was paid by A, C and D. Only D had received a payment by then.
    assert last["sender_payers_received"] == pytest.approx(1 / 3)


def test_payments_in_the_same_minute_do_not_see_each_other(tmp_path: Path) -> None:
    payments = loaded(tmp_path, [line(5, "A", "B"), line(5, "B", "C"), line(5, "A", "B")])
    found = inputs.links(payments)
    for name, column in found.items():
        assert np.all((column == 0) | np.isnan(column)), name


def test_changing_a_later_payment_changes_nothing_earlier(tmp_path: Path) -> None:
    cut = "2022/09/02 12:00"
    early = [text for text in busy(1) if text < cut]
    first = loaded(tmp_path / "a", early + [text for text in busy(1) if text >= cut])
    second = loaded(tmp_path / "b", early + [text for text in busy(2) if text >= cut])
    one, two = (in_file_order(p, everything(p)) for p in (first, second))
    assert 1000 < len(early) < 2500
    for name in one:
        same = one[name][: len(early)], two[name][: len(early)]
        np.testing.assert_array_equal(*same, err_msg=name)
    assert not np.array_equal(one["sender_sent"][-100:], two["sender_sent"][-100:])


def test_changing_every_label_changes_no_input(tmp_path: Path) -> None:
    first, second = (loaded(tmp_path / str(n), busy(1, label=n)) for n in (0, 1))
    for one, two in zip(everything(first).values(), everything(second).values(), strict=True):
        np.testing.assert_array_equal(one, two)


def test_another_seed_changes_account_numbers_and_order_but_no_input(tmp_path: Path) -> None:
    first, second = (loaded(tmp_path / str(n), busy(1), seed=n) for n in (1, 2))
    assert not np.array_equal(first.kept, second.kept)
    assert not np.array_equal(
        first.sender[np.argsort(first.kept)], second.sender[np.argsort(second.kept)]
    )
    one, two = (in_file_order(p, everything(p)) for p in (first, second))
    for name in one:
        np.testing.assert_array_equal(one[name], two[name], err_msg=name)


def test_reinvestment_is_gone_from_payments_and_history(tmp_path: Path) -> None:
    payments = loaded(
        tmp_path, [line(0, "A", "A", kind="Reinvestment"), line(9, "A", "B"), line(12, "A", "B")]
    )
    assert payments.kept.tolist() == [1, 2]
    assert inputs.links(payments)["sender_sent"].tolist() == [0, 1]


def test_no_input_is_an_id_a_date_or_a_row_number(tmp_path: Path) -> None:
    payments = loaded(tmp_path, busy(1))
    assert list(payments.own) == inputs.OWN
    assert list(inputs.links(payments)) == inputs.LINKS
    assert not {"row", "day", "sender", "receiver"} & set(inputs.OWN + inputs.LINKS)


def test_an_unknown_payment_type_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Barter"):
        loaded(tmp_path, [line(0, "A", "B", kind="Barter")])


def test_fast_and_slow_inputs_agree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check, "LONGEST", 10_000)
    payments = loaded(tmp_path, busy(4, size=600))
    table = split.payments(tmp_path / "derived", "train")
    places = np.arange(0, 600, 5)
    assert check.compare(table, payments, places)["payments_checked"] == 120


def test_seeing_the_same_minute_would_be_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payments = loaded(tmp_path, busy(4, size=600))
    table = split.payments(tmp_path / "derived", "train")
    monkeypatch.setattr(check, "LONGEST", 10_000)
    monkeypatch.setattr(
        inputs.amlworld, "before", lambda times, asked: np.searchsorted(times, asked, "right")
    )
    with pytest.raises(AssertionError):
        check.compare(table, payments, np.arange(600))


def test_every_link_input_is_in_one_group() -> None:
    assert {check.group_of(name) for name in inputs.LINKS} == set(check.GROUPS)

from pathlib import Path

import numpy as np
import pytest

from muleit.data import amlworld
from muleit.data.amlworld_days import check_days, shared_minutes, summarise

HEADER = (
    "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
    "Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
)


def row(time: str, sender: str = "A", receiver: str = "B", label: str = "0") -> str:
    return f"{time},001,{sender},002,{receiver},10.50,Euro,10.50,Euro,ACH,{label}\n"


def write(folder: Path, *rows: str, header: str = HEADER) -> Path:
    path = folder / "payments.csv"
    path.write_text(header + "".join(rows))
    return path


def test_payments_in_the_same_minute_do_not_see_each_other() -> None:
    minutes = np.array([5, 7, 7, 7, 9])
    assert amlworld.earlier(minutes).tolist() == [0, 1, 1, 1, 4]


def test_changing_a_later_payment_changes_nothing_earlier() -> None:
    before = amlworld.earlier(np.array([5, 7, 7, 9, 12]))
    after = amlworld.earlier(np.array([5, 7, 7, 30, 31]))
    assert before[:3].tolist() == after[:3].tolist()


def test_history_needs_payments_in_time_order() -> None:
    with pytest.raises(ValueError, match="time order"):
        amlworld.earlier(np.array([7, 5]))


def test_the_label_is_never_loaded(tmp_path: Path) -> None:
    table = amlworld.load(write(tmp_path, row("2022/09/01 00:20", label="1")))
    assert "Is Laundering" not in table.column_names
    assert len(table.column_names) == 10


def test_changing_every_label_changes_nothing(tmp_path: Path) -> None:
    times = ["2022/09/01 00:20", "2022/09/01 00:21"]
    first = amlworld.load(write(tmp_path, *[row(t, label="0") for t in times]))
    second = amlworld.load(write(tmp_path, *[row(t, label="1") for t in times]))
    assert first.equals(second)
    assert summarise(first) == summarise(second)


def test_an_unexpected_header_is_refused(tmp_path: Path) -> None:
    header = HEADER.replace("Payment Format,Is Laundering", "Is Laundering,Payment Format")
    with pytest.raises(ValueError, match="columns"):
        amlworld.load(write(tmp_path, row("2022/09/01 00:20"), header=header))


def test_a_download_that_would_leave_under_5_gb_is_refused() -> None:
    amlworld.check_space(needed=10**9, free=6 * 10**9)
    with pytest.raises(RuntimeError, match="5 GB"):
        amlworld.check_space(needed=10**9 + 1, free=6 * 10**9)


def test_a_half_finished_download_is_not_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / amlworld.FILE
    path.write_text("half")
    monkeypatch.setattr(amlworld, "FILE_BYTES", 8)
    monkeypatch.setattr(amlworld, "check_space", lambda **_: None)
    monkeypatch.setattr(amlworld.subprocess, "run", lambda *_, **__: path.write_text("finished"))
    assert amlworld.download(tmp_path).read_text() == "finished"


def day(payments: int = 100, accounts: int = 50, hours: int = 24) -> dict:
    return {"payments": payments, "active_accounts": accounts, "hours": hours}


def normal_days() -> dict[str, dict]:
    return {f"2022-09-{n:02}": day() for n in range(1, 11)}


def test_ordinary_days_pass() -> None:
    assert all(d["complete"] for d in check_days(normal_days()).values())


def test_a_day_with_under_half_the_payments_or_accounts_is_incomplete() -> None:
    days = normal_days()
    days["2022-09-08"] = day(payments=49)
    days["2022-09-09"] = day(accounts=24)
    days["2022-09-07"] = day(payments=50, accounts=25)
    found = check_days(days)
    assert not found["2022-09-08"]["complete"]
    assert not found["2022-09-09"]["complete"]
    assert found["2022-09-07"]["complete"]


def test_a_day_with_a_missing_hour_is_incomplete() -> None:
    days = normal_days() | {"2022-09-10": day(hours=23)}
    assert not check_days(days)["2022-09-10"]["complete"]


def test_a_very_busy_day_is_reported_but_not_removed() -> None:
    found = check_days(normal_days() | {"2022-09-01": day(payments=201)})
    assert found["2022-09-01"]["unusually_busy"]
    assert found["2022-09-01"]["complete"]


def test_weekends_are_compared_with_weekends() -> None:
    days = normal_days()
    for weekend in ("2022-09-03", "2022-09-04", "2022-09-10"):
        days[weekend] = day(payments=30, accounts=20)
    assert check_days(days)["2022-09-10"]["complete"]


def test_shared_minutes_counts_the_other_payments_of_either_account(tmp_path: Path) -> None:
    table = amlworld.load(
        write(
            tmp_path,
            row("2022/09/01 00:20", "A", "B"),
            row("2022/09/01 00:20", "B", "C"),  # B's bank differs here, so it is another account
            row("2022/09/01 00:20", "A", "D"),  # shares its sender with the first
            row("2022/09/01 00:21", "A", "B"),
            row("2022/09/01 00:22", "E", "F"),
        )
    )
    assert shared_minutes(table)["payments"] == 2


def test_a_payment_to_oneself_does_not_share_a_minute_with_itself(tmp_path: Path) -> None:
    line = "2022/09/01 00:20,001,A,001,A,1.00,Euro,1.00,Euro,ACH,0\n"
    table = amlworld.load(write(tmp_path, line))
    assert shared_minutes(table)["payments"] == 0
    assert summarise(table)["to_oneself"] == 1


def test_money_arriving_and_leaving_in_one_minute_is_counted(tmp_path: Path) -> None:
    lines = [
        "2022/09/01 00:20,001,A,002,B,1.00,Euro,1.00,Euro,ACH,0\n",
        "2022/09/01 00:20,002,B,003,C,1.00,Euro,1.00,Euro,ACH,0\n",
    ]
    assert shared_minutes(amlworld.load(write(tmp_path, *lines)))["in_and_out"] == 1


def test_duplicates_and_blanks_are_counted(tmp_path: Path) -> None:
    same = row("2022/09/01 00:20")
    blank = row("2022/09/01 00:21").replace("ACH", "")
    found = summarise(amlworld.load(write(tmp_path, same, same, blank)))
    assert found["extra_copies"] == 1
    assert found["blank_values"] == {"payment_type": 1}

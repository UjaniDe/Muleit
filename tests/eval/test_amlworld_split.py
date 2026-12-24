import json
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from muleit.data import amlworld
from muleit.eval import amlworld_split as split


def raw_file(folder: Path, test_label: str = "1") -> Path:
    lines = [
        f"2022/09/{day:02} 0{hour}:00,1,A,2,B,1.00,Euro,1.00,Euro,ACH,"
        f"{test_label if day in (9, 10) else day % 2}\n"
        for day in range(1, 13)
        for hour in (5, 3)  # out of time order, like the real file
    ]
    path = folder / "raw.csv"
    path.write_text(amlworld.HEADER + "\n" + "".join(lines))
    return path


@pytest.fixture
def place(tmp_path: Path) -> dict[str, Path]:
    paths = {"folder": tmp_path / "derived", "lock": tmp_path / "locked" / "lock.json"}
    split.prepare(raw_file(tmp_path), **paths)
    return paths


def approved_plan(folder: Path, status: str = split.APPROVED) -> Path:
    path = folder / "plan.md"
    path.write_text(f"# Plan\n\n{status}\n")
    return path


def test_days_go_to_the_planned_sets(place: dict[str, Path]) -> None:
    table = pq.read_table(place["folder"] / split.PAYMENTS)
    found = {
        name: sorted(set(table.filter(pc.equal(table["set"], name))["day"].to_pylist()))
        for name in set(table["set"].to_pylist())
    }
    assert found == {"train": [1, 2, 3, 4, 5, 6], "validation": [7, 8], "test": [9, 10]}


def test_payments_hold_no_label_and_are_in_time_order(place: dict[str, Path]) -> None:
    table = pq.read_table(place["folder"] / split.PAYMENTS)
    assert amlworld.LABEL not in table.column_names
    times = table["time"].to_pylist()
    assert times == sorted(times)


def test_labels_stay_with_their_payments(place: dict[str, Path]) -> None:
    payments = split.payments(place["folder"], "train")
    labels = split.labels(place["folder"], "train")
    assert labels.tolist() == [day % 2 for day in payments["day"].to_pylist()]


def test_test_days_are_refused(place: dict[str, Path]) -> None:
    with pytest.raises(ValueError, match="open_test"):
        split.labels(place["folder"], "test")


def test_preparing_prints_and_records_no_test_label_count(
    tmp_path: Path, place: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    record = json.loads(place["lock"].read_text())
    assert set(record) == {"days", "payments", "labels_sha256", "payments_sha256"}
    assert capsys.readouterr().out == ""


def test_a_lock_is_never_replaced(tmp_path: Path, place: dict[str, Path]) -> None:
    with pytest.raises(FileExistsError):
        split.prepare(raw_file(tmp_path, test_label="0"), **place)
    assert split.open_test(
        **place, plan=approved_plan(tmp_path), log=tmp_path / "log", uncommitted=False
    ).tolist() == [1, 1, 1, 1]


def test_opening_needs_an_approved_plan_and_a_clean_commit(
    tmp_path: Path, place: dict[str, Path]
) -> None:
    log = tmp_path / "log"
    waiting = approved_plan(tmp_path, "Status: waiting")
    with pytest.raises(ValueError, match="not approved"):
        split.open_test(**place, plan=waiting, log=log, uncommitted=False)
    with pytest.raises(ValueError, match="Commit"):
        split.open_test(**place, plan=approved_plan(tmp_path), log=log, uncommitted=True)
    assert not log.exists()


def test_the_test_days_open_only_once(tmp_path: Path, place: dict[str, Path]) -> None:
    rest = {"plan": approved_plan(tmp_path), "log": tmp_path / "log", "uncommitted": False}
    split.open_test(**place, **rest)
    with pytest.raises(ValueError, match="already"):
        split.open_test(**place, **rest)


def test_changed_test_labels_are_noticed(tmp_path: Path, place: dict[str, Path]) -> None:
    path = place["folder"] / split.label_file("test")
    table = pq.read_table(path)
    changed = pa.array([0] * len(table), table[amlworld.LABEL].type)
    pq.write_table(table.set_column(1, amlworld.LABEL, changed), path)
    log = tmp_path / "log"
    with pytest.raises(ValueError, match="changed"):
        split.open_test(**place, plan=approved_plan(tmp_path), log=log, uncommitted=False)

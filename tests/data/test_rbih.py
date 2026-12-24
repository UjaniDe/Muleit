"""All data here is invented. The tests never need the Kaggle files."""

import json
from datetime import datetime

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from muleit.data import rbih
from muleit.data.inspect_rbih import inspect, render

PERSONAL = ["PRIVATE", "9876543210", "someone@upi"]
RUN = {"run_id": "test-run"}
MULES, OTHERS = 20, 60


def write(path, **columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)


@pytest.fixture
def data(tmp_path):
    n = MULES + OTHERS
    ids = [f"PRIVATE-{i}" for i in range(n)]
    yes = ["Y"] * n
    write(
        tmp_path / "accounts.parquet",
        account_id=ids,
        account_opening_date=["2019-03-01"] * n,
        product_family=["S"] * n,
        rural_branch=yes,
        kyc_compliant=yes,
        nomination_flag=yes,
        cheque_allowed=yes,
        cheque_availed=yes,
        account_status=["frozen"] * 15 + ["active"] * (n - 15),
        freeze_date=["2024-06-02"] * 15 + [""] * (n - 15),
        unfreeze_date=[None] * (n - 1) + ["2024-07-01"],
        avg_balance=[1.5] * n,
        monthly_avg_balance=[1.5] * n,
        quarterly_avg_balance=[1.5] * n,
        daily_avg_balance=[1.5] * n,
        branch_pin=["PRIVATE-PIN"] * n,
    )
    write(
        tmp_path / "train_labels.parquet",
        account_id=ids,
        is_mule=[1] * MULES + [0] * OTHERS,
        mule_flag_date=["2024-06-01"] * MULES + [""] * OTHERS,
        alert_reason=["Fan-out"] * (MULES - 1) + ["PRIVATE reason"] + [""] * OTHERS,
        flagged_by_branch=["B1"] * MULES + [""] * OTHERS,
    )
    for part, day in [("batch-1/part_0001", "2023-01-05"), ("batch-2/part_0101", "2024-06-05")]:
        write(
            tmp_path / f"transactions/{part}.parquet",
            transaction_id=[f"PRIVATE-T{i}" for i in range(n)],
            account_id=ids,
            transaction_timestamp=[f"{day}T10:00:00"] * n,
            mcc_code=["5411"] * n,
            channel=["UPD"] * (n - 1) + ["RARE"],
            amount=[-50.0] * 10 + [99.99] * 20 + [1_000.0] * (n - 31) + [0.123],
            txn_type=["D"] * n,
            counterparty_id=["9876543210", "someone@upi"] * (n // 2),
        )
    # Not Parquet, so any attempt to open one of these fails the test.
    for name in ["customers", "demographics", "customer_account_linkage"]:
        (tmp_path / f"{name}.parquet").write_text("PRIVATE")
    return tmp_path


def test_totals_are_right(data):
    result = inspect(data)
    assert result["accounts"]["rows"] == 80
    assert result["accounts"]["opened"] == ["2019-03", "2019-03"]
    labels = result["train_labels"]
    assert (labels["rows"], labels["mules"], labels["mule_rate_percent"]) == (80, 20, 25.0)
    assert (labels["not_in_accounts"], labels["repeated_account_ids"]) == (0, 0)
    assert result["after_the_fact_columns"] == {
        "mules": {
            "accounts": 20,
            "account_status": {"frozen": 15, "(groups under 10)": "<10"},
            "has freeze_date": 15,
        },
        "not flagged": {"accounts": 60, "account_status": {"active": 60}, "has freeze_date": 0},
    }
    moves = result["transactions"]
    assert moves["rows"] == 160
    assert (moves["accounts_seen"], moves["accounts_in_more_than_one_file"]) == (80, 80)
    assert moves["period"] == ["2023-01", "2024-06"]
    assert moves["different_periods_across_files"] == 2
    assert moves["years"] == {"2023": 80, "2024": 80}
    assert moves["mules_seen"] == 20
    # Only the second file is after the flag date.
    assert (moves["by_mules"], moves["by_mules_since_flag_date"]) == (40, 20)
    assert (moves["negative_amounts"], moves["amounts_not_whole_paise"]) == (20, "<10")
    assert moves["amounts_in_rupees"]["0 to under 100"] == 42
    assert moves["amounts_in_rupees"]["1,000 to under 10,000"] == 98


@pytest.mark.parametrize(("removed", "after_flag"), [("batch-1", 20), ("batch-2", 0)])
def test_mule_payments_since_the_flag_date(data, removed, after_flag):
    # One file at a time: with both, a reversed comparison gives the same count.
    for path in (data / "transactions" / removed).iterdir():
        path.unlink()
    moves = inspect(data)["transactions"]
    assert (moves["by_mules"], moves["by_mules_since_flag_date"]) == (20, after_flag)


def test_the_flag_day_itself_counts(data):
    (data / "transactions/batch-2/part_0101.parquet").unlink()
    path = data / "transactions/batch-1/part_0001.parquet"
    moves = pq.read_table(path)
    midnight = pa.array(["2024-06-01T00:00:00"] * len(moves))
    pq.write_table(moves.set_column(2, "transaction_timestamp", midnight), path)
    assert inspect(data)["transactions"]["by_mules_since_flag_date"] == 20


def test_unrecorded_reasons_are_labelled(data):
    path = data / "train_labels.parquet"
    labels = pq.read_table(path)
    reasons = pa.array([None] * MULES + [""] * OTHERS, pa.string())
    pq.write_table(labels.set_column(3, "alert_reason", reasons), path)
    assert inspect(data)["train_labels"]["alert_reasons"] == {"(not recorded)": 20}


def test_blank_text_counts_as_missing(data):
    result = inspect(data)
    assert result["accounts"]["columns"]["freeze_date"]["missing"] == 65
    assert result["train_labels"]["columns"]["mule_flag_date"]["missing"] == 60


def test_no_personal_value_reaches_the_output(data):
    result = inspect(data)
    output = json.dumps(result) + render(RUN, result)
    for value in PERSONAL:
        assert value not in output


def test_small_groups_are_hidden(data):
    channels = inspect(data)["transactions"]["channels"]
    assert channels == {"UPD": 158, "(groups under 10)": "<10"}


def test_report_names_its_run_source_and_licence(data):
    report = render(RUN, inspect(data))
    for text in ["test-run", "Synthetic Dataset", "CC BY-NC-SA 4.0", "2 of 396 files"]:
        assert text in report


def test_unapproved_tables_and_columns_are_refused(data):
    for table in ["customers", "demographics", "transactions_additional", "../accounts"]:
        with pytest.raises(ValueError):
            rbih.read(data, table, [])
        with pytest.raises(ValueError):
            rbih.files(data, table)
    with pytest.raises(ValueError):
        rbih.read(data, "accounts", ["account_id", "branch_pin"])
    path = rbih.files(data, "transactions")[0]
    with pytest.raises(ValueError):
        list(rbih.batches(path, "transactions", ["transaction_id"]))


def test_no_personal_column_is_approved():
    personal = {
        "name", "address", "phone_number", "gender", "date_of_birth", "customer_id",
        "customer_pin", "permanent_pin", "branch_pin", "ip_address", "latitude", "longitude",
    }  # fmt: skip
    for table, columns in rbih.COLUMNS.items():
        assert not personal & set(columns), table


@pytest.mark.parametrize("as_dates", [False, True])
def test_dates_can_be_text_or_real_dates(data, as_dates):
    path = data / "train_labels.parquet"
    labels = pq.read_table(path)
    if as_dates:
        dates = [datetime(2024, 6, 1)] * MULES + [None] * OTHERS
        labels = labels.set_column(2, "mule_flag_date", pa.array(dates, pa.timestamp("ns")))
        pq.write_table(labels, path)
    assert inspect(data)["train_labels"]["flagged"] == ["2024-06", "2024-06"]


def test_missing_files_are_reported_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="accounts"):
        inspect(tmp_path)


def test_a_partial_download_is_refused(data, monkeypatch):
    with pytest.raises(FileNotFoundError, match="2 of 396"):
        rbih.all_transactions(data)
    monkeypatch.setattr(rbih, "TRANSACTION_FILES", 2)
    assert len(rbih.all_transactions(data)) == 2
    cut_short = data / "transactions/batch-2/part_0101.parquet"
    cut_short.write_bytes(cut_short.read_bytes()[:-100])
    with pytest.raises(pa.ArrowInvalid):
        rbih.all_transactions(data)

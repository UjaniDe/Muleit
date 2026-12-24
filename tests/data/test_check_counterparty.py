import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from muleit.data.check_counterparty import check, shape


def run(tmp_path, values, accounts=()):
    path = tmp_path / "part.parquet"
    pq.write_table(pa.table({"counterparty_id": pa.array(values, pa.string())}), path)
    return check([path], set(accounts))


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        ("9876543210", "phone number"),
        ("+919876543210", "phone number"),
        ("someone@upi", "UPI ID or email"),
        ("Asha Rao", "contains a space, like a name"),
        ("ASHA", "letters only, like a name"),
        ("ABCDE1234F", "PAN"),
    ],
)
def test_personal_looking_values_are_found_but_not_shown(tmp_path, value, kind):
    result = run(tmp_path, [value, "CP_000001"])
    assert result["looks_personal"][kind] == "<10"
    assert value not in json.dumps(result)


def test_coded_ids_are_not_flagged(tmp_path):
    result = run(tmp_path, [f"CP_{n:06}" for n in range(50)] + ["", None])
    assert not any(result["looks_personal"].values())
    assert result["shapes_of_distinct_values"] == {"A_9x6": 50}
    assert (result["rows"], result["missing"], result["distinct_values"]) == (52, "<10", 50)


def test_shape_hides_letters_and_digits():
    assert shape("Ab-12_345") == "A-9x2_9x3"


def test_direct_matches_are_counted_by_value_and_by_transaction(tmp_path):
    values = ["ACCT_1"] * 3 + ["CP_7", "CP_8", "CP_9"] * 3
    match = run(tmp_path, values, ["ACCT_1", "ACCT_2"])["matches_account_id"]
    assert match["distinct_values_matching"] == "<10"
    assert (match["distinct_match_percent"], match["transaction_match_percent"]) == (25.0, 25.0)


def test_real_digit_links_stand_out_from_chance(tmp_path):
    values = [f"CP_{n}" for n in range(1_000, 9_000, 80)]
    linked = run(tmp_path, values, [f"ACCT_{n}" for n in range(1_000, 9_000, 80)])
    assert linked["matches_account_id"]["digits_only_match_percent"] == 100.0
    assert linked["matches_account_id"]["digits_only_by_chance_percent"] == 0.0
    assert linked["matches_account_id"]["distinct_match_percent"] == 0.0


def test_dense_numbers_match_by_chance(tmp_path):
    match = run(tmp_path, ["CP_500", "CP_600"], [f"ACCT_{n}" for n in range(1_000)])
    assert match["matches_account_id"]["digits_only_by_chance_percent"] == 100.0

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from muleit.data.check_counterparty import check, shape


def run(tmp_path, values):
    path = tmp_path / "part.parquet"
    pq.write_table(pa.table({"counterparty_id": pa.array(values, pa.string())}), path)
    return check([path])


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

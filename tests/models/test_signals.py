from dataclasses import replace

import numpy as np

from muleit.models.signals import medians, strength
from tests.models.test_detectors import people


def test_signals_are_measured_apart_from_the_file():
    rows = people(1)
    found = strength(rows, "through")
    assert min(group["low"] for group in found.values()) > 0.7
    # The mark recognises the file, but says nothing within either group.
    assert all(abs(group["auc"] - 0.5) < 0.08 for group in strength(rows, "mark").values())


def test_missing_numbers_do_not_break_the_middle_value():
    rows = people(2)
    values = rows.values.copy()
    values[::2, 0] = np.nan
    result = medians(replace(rows, values=values), "through")
    assert len(result) == 4 and not any(np.isnan(v) for v in result.values())

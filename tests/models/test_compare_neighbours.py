from dataclasses import replace
from datetime import date

import numpy as np
import pyarrow as pa
import pytest

from muleit.eval.snapshots import Account
from muleit.models import crossval
from muleit.models.compare_neighbours import by_group
from muleit.models.graph_checks import link_strength, mules_in
from tests.models.test_detectors import people


def test_mules_are_counted_inside_and_outside_groups():
    rows = replace(people(1, count=600), labels=np.arange(600) % 2)
    tight = np.arange(600) < 100
    found = by_group(-np.arange(600.0), rows, tight)  # alerts go to the first accounts
    assert (found["mules_in_groups"], found["mules_elsewhere"]) == (50, 250)
    assert found["found"]["50"] == {
        "mules_in_groups": 25,
        "mules_elsewhere": 0,
        "alerts_in_groups": 50,
    }
    assert found["found"]["200"] == {
        "mules_in_groups": 50,
        "mules_elsewhere": 50,
        "alerts_in_groups": 100,
    }


def test_added_inputs_match_accounts_and_fill_the_rest():
    rows = people(2, count=3)
    table = pa.table({"account_id": ["2-2", "2-0"], "group_size": [7.0, 5.0]})
    assert rows.adding(table, {"group_size": 1.0}).column("group_size").tolist() == [5, 1, 7]


def test_held_out_models_never_see_the_rest_of_a_group():
    rows = people(3, count=400)
    groups = {account: f"g{n // 10}" for n, account in enumerate(rows.accounts.tolist())}

    class Spy:
        def __init__(self, parts):
            self.groups = {groups[a] for part in parts for a in part.accounts}

        def score(self, chosen):
            assert not self.groups & {groups[a] for a in chosen.accounts}
            return np.ones(len(chosen.labels))

    assert crossval.held_out([rows], Spy, groups).sum() == 400


def test_group_summary_separates_known_from_unfound_mules():
    old, found, late = date(2024, 1, 1), date(2025, 3, 1), date(2025, 9, 1)
    train = [Account(f"a{n}", date(2020, 1, 1), old) for n in range(12)]
    train += [Account(f"b{n}", date(2020, 1, 1), found) for n in range(11)]
    train += [Account(f"c{n}", date(2020, 1, 1), late) for n in range(10)]
    labels = {f"b{n}": 1 for n in range(11)} | {f"c{n}": 0 for n in range(10)}
    result = mules_in({a.account_id for a in train}, train, labels)
    assert list(result.values()) == [33, 33, 12, 21, 11]


def test_links_to_known_mules_are_noticed():
    rng = np.random.default_rng(1)
    rows, labels = [], {}
    known = {f"known{n}" for n in range(50)}
    for n, name in enumerate(sorted(known)):
        rows.append((name, f"boss{n % 25}"))
    for n in range(2_000):
        labels[f"p{n}"] = int(n % 20 == 0)
        # Half of the unfound mules share a counterparty with a known one.
        shop = f"boss{n % 25}" if labels[f"p{n}"] and rng.random() < 0.5 else f"shop{n % 700}"
        rows.append((f"p{n}", shop))
    accounts, counterparties = zip(*rows, strict=True)
    links = pa.table({"account_id": accounts, "counterparty_id": counterparties})
    result = link_strength(links, known, known | set(labels), labels)
    assert result["auc"] == pytest.approx(0.75, abs=0.05)

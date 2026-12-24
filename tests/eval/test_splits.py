import json
import random
from collections import Counter
from datetime import date

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from muleit.eval import splits
from muleit.eval.snapshots import Account


def pairs_with_a_ring():
    """200 ordinary accounts with random counterparties, plus four that share five of them."""
    rng = random.Random(1)
    rows = [(f"n{n}", f"c{rng.randrange(1_500)}") for n in range(200) for _ in range(8)]
    rows += [(f"ring{n}", f"secret{c}") for n in range(4) for c in range(5)]
    rows += [(name, "BANK") for name in {name for name, _ in rows}]
    accounts, counterparties = zip(*set(rows), strict=True)
    return pa.table({"account_id": accounts, "counterparty_id": counterparties})


@pytest.fixture
def grouped(monkeypatch):
    monkeypatch.setattr(splits, "HUB_SHARE", 0.05)  # 1% of 204 accounts is too few to be a hub
    return splits.possible_rings(pairs_with_a_ring(), random.Random(2))


def test_a_ring_is_one_group_and_others_stay_apart(grouped):
    groups, report = grouped
    assert len({groups[f"ring{n}"] for n in range(4)}) == 1
    assert Counter(groups.values()).most_common(2)[1][1] <= 2
    assert report["shared_counterparties_needed"] >= 2


def test_no_shared_counterparties_means_no_threshold():
    pairs = pa.table({"account_id": ["a", "b"], "counterparty_id": ["x", "y"]})
    groups, report = splits.possible_rings(pairs, random.Random(1))
    assert groups == {"a": "a", "b": "b"}
    assert report["shared_counterparties_needed"] is None


def test_a_shared_hub_links_nobody():
    pairs = pa.table({"account_id": ["a", "b", "c"], "counterparty_id": ["BANK"] * 3})
    assert len(splits.without_hubs(pairs)) == 0


@pytest.mark.parametrize("chunks", [1, 3, 16])
def test_shared_counts_are_right(chunks):
    accounts = pa.array([0, 0, 0, 1, 1, 1, 2, 2], pa.int32())
    counterparties = pa.array([7, 8, 9, 7, 8, 5, 9, 5], pa.int32())
    found = splits.shared(accounts, counterparties, chunks).to_pylist()
    assert found == [{"a": 0, "b": 1, "counterparty_count": 2}]


def test_sets_have_roughly_the_right_sizes_and_never_change():
    names = [f"a{n}" for n in range(20_000)]
    chosen = Counter(splits.choose_set(name, 1) for name in names)
    for name, share in splits.SHARES.items():
        assert abs(chosen[name] / len(names) - share) < 0.02
    assert splits.choose_set("a1", 1) == splits.choose_set("a1", 1)
    assert any(splits.choose_set(n, 1) != splits.choose_set(n, 2) for n in names[:50])


@pytest.fixture
def locked(tmp_path, monkeypatch):
    accounts = [
        Account("innocent", date(2020, 1, 1), None),
        Account("mule", date(2020, 1, 1), date(2025, 8, 1)),
        Account("training", date(2020, 1, 1), date(2025, 8, 1)),
    ]
    monkeypatch.setattr(splits, "load_labelled", lambda _: accounts)
    names = [account.account_id for account in accounts]
    table = pa.table({"account_id": names, "set": ["test", "test", "train"]})
    pq.write_table(table, tmp_path / "split.parquet")
    lock, log = tmp_path / "lock.json", tmp_path / "log.jsonl"
    lock.write_text(json.dumps({"sha256": splits.fingerprint({"innocent": 0, "mule": 1})}))
    return tmp_path, lock, log


def test_opening_the_test_set_is_logged(locked):
    folder, lock, log = locked
    for reason in ["first", "second"]:
        labels = splits.open_test(folder, folder, reason, lock, log)
        assert labels == {"innocent": 0, "mule": 1}
    assert [json.loads(line)["reason"] for line in log.read_text().splitlines()] == [
        "first",
        "second",
    ]


def test_a_changed_test_set_is_refused(locked):
    folder, lock, log = locked
    changed = pa.table({"account_id": ["innocent", "mule", "training"], "set": ["test"] * 3})
    pq.write_table(changed, folder / "split.parquet")
    with pytest.raises(ValueError, match="changed"):
        splits.open_test(folder, folder, "x", lock, log)
    assert not log.exists()


def test_development_code_cannot_ask_for_the_test_set(locked):
    folder, _, _ = locked
    with pytest.raises(ValueError):
        splits.development_examples(folder, folder, "test")
    assert splits.development_examples(folder, folder, "train")[0] == {"training": 0}

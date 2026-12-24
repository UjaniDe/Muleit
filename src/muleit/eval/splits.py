"""Divides accounts into training, validation and a locked test set.

    uv run python -m muleit.eval.splits --data ~/muleit-data/rbih --derived ~/muleit-data/derived

There are no scam-ring labels, so accounts that share unusually many counterparties are treated as a
possible ring and kept in one set. No labels are used to form the groups.
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from muleit.data import rbih
from muleit.eval.runs import save_run, start_run
from muleit.eval.snapshots import TEST, TRAIN, VALIDATION, examples, load_labelled

SHARES = {"train": 0.60, "validation": 0.15, "test": 0.25}
HUB_SHARE = 0.01  # a counterparty used by more than 1% of accounts says nothing about a ring
MAX_BY_CHANCE = 0.05
LOCK = Path("locked/detection-test.json")
LOG = Path("locked/detection-test-log.jsonl")


def counterparty_pairs(paths: list[Path]) -> pa.Table:
    """Each account and counterparty that ever dealt with each other, once."""
    names = ["account_id", "counterparty_id"]
    parts = []
    for path in paths:
        batches = pa.Table.from_batches(rbih.batches(path, "transactions", names))
        parts.append(batches.group_by(names).aggregate([]))
    return pa.concat_tables(parts).group_by(names).aggregate([])


def without_hubs(pairs: pa.Table) -> pa.Table:
    limit = HUB_SHARE * pc.count_distinct(pairs["account_id"]).as_py()
    sizes = pairs.group_by("counterparty_id").aggregate([("account_id", "count")])
    hubs = sizes.filter(pc.greater(sizes["account_id_count"], max(limit, 1)))["counterparty_id"]
    return pairs.filter(pc.invert(pc.is_in(pairs["counterparty_id"], hubs.combine_chunks())))


def shared(accounts: pa.Array, counterparties: pa.Array, chunks: int = 16) -> pa.Table:
    """Pairs of accounts with two or more counterparties in common.

    Most pairs share just one, so the work is done in chunks and those are dropped each time.
    """
    right = pa.table({"b": accounts, "counterparty": counterparties})
    # Repeats can appear when counterparties are shuffled for the chance estimate.
    right = right.group_by(["b", "counterparty"]).aggregate([])
    left = right.rename_columns(["a", "counterparty"])
    size = pc.max(accounts).as_py() // chunks + 1
    found = []
    for start in range(0, size * chunks, size):
        inside = pc.and_(
            pc.greater_equal(left["a"], start),
            pc.less(left["a"], start + size),
        )
        both = left.filter(inside).join(right, "counterparty", join_type="inner")
        both = both.filter(pc.less(both["a"], both["b"]))
        counts = both.group_by(["a", "b"]).aggregate([("counterparty", "count")])
        found.append(counts.filter(pc.greater(counts["counterparty_count"], 1)))
    return pa.concat_tables(found)


def at_least(pairs: pa.Table, number: int) -> pa.Table:
    return pairs.filter(pc.greater_equal(pairs["counterparty_count"], number))


def possible_rings(pairs: pa.Table, rng: random.Random) -> tuple[dict[str, str], dict]:
    """A group name for every account, and the evidence for where the line was drawn."""
    kept = without_hubs(pairs)
    names = pc.unique(pairs["account_id"]).sort()
    accounts = pc.index_in(kept["account_id"], names).combine_chunks()
    codes = pc.index_in(kept["counterparty_id"], pc.unique(kept["counterparty_id"]))
    codes = codes.combine_chunks()
    real = shared(accounts, codes)
    # Shuffling keeps how busy each account and counterparty is, and destroys any real rings.
    shuffled = codes.to_pylist()
    rng.shuffle(shuffled)
    chance = shared(accounts, pa.array(shuffled, codes.type))

    evidence = {}
    threshold = None
    for number in range(2, 11):
        found, expected = len(at_least(real, number)), len(at_least(chance, number))
        evidence[number] = {"pairs": found, "pairs_by_chance": expected}
        if threshold is None and found and expected <= MAX_BY_CHANCE * found:
            threshold = number
    links = at_least(real, threshold) if threshold else real.slice(0, 0)

    parent = list(range(len(names)))

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in zip(links["a"].to_pylist(), links["b"].to_pylist(), strict=True):
        parent[max(root(a), root(b))] = min(root(a), root(b))
    names = names.to_pylist()
    groups = {name: names[root(node)] for node, name in enumerate(names)}
    sizes = Counter(Counter(groups.values()).values())
    return groups, {
        "shared_counterparties_needed": threshold,
        "evidence": evidence,
        "group_sizes": {str(size): n for size, n in sorted(sizes.items())},
    }


def choose_set(group: str, seed: int) -> str:
    """The same group always gets the same set, whatever else is in the data."""
    digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
    position = int.from_bytes(digest[:8]) / 2**64
    for name, share in SHARES.items():
        if position < share:
            return name
        position -= share
    return name


def fingerprint(labels: dict[str, int]) -> str:
    return hashlib.sha256(json.dumps(sorted(labels.items())).encode()).hexdigest()


def load_split(derived: Path) -> dict[str, str]:
    table = pq.read_table(derived / "split.parquet")
    return dict(zip(*(column.to_pylist() for column in table.columns), strict=True))


def development_examples(data_dir: Path, derived: Path, name: str) -> list[dict[str, int]]:
    """Labels for `train` (one dict per snapshot) or `validation`. Never the test set."""
    if name not in ("train", "validation"):
        raise ValueError("The test set can only be opened with open_test")
    split = load_split(derived)
    accounts = [a for a in load_labelled(data_dir) if split[a.account_id] == name]
    snapshots = TRAIN if name == "train" else (VALIDATION,)
    return [examples(accounts, s, scoring=name == "validation")[0] for s in snapshots]


def open_test(
    data_dir: Path, derived: Path, reason: str, lock: Path = LOCK, log: Path = LOG
) -> dict[str, int]:
    """Labels for the locked test set. Every call is logged before anything is returned."""
    labels = test_labels(load_labelled(data_dir), load_split(derived))
    if fingerprint(labels) != json.loads(lock.read_text())["sha256"]:
        raise ValueError("The test set has changed since it was locked")
    run = start_run("open-test")
    with log.open("a") as file:
        entry = {"time": datetime.now(UTC).isoformat(), "commit": run["commit"], "reason": reason}
        file.write(json.dumps(entry) + "\n")
    return labels


def test_labels(accounts: list, split: dict[str, str]) -> dict[str, int]:
    chosen = [account for account in accounts if split[account.account_id] == "test"]
    return examples(chosen, TEST, scoring=True)[0]


# The name starts with "test", so stop pytest collecting it wherever it is imported.
test_labels.__test__ = False


def summarise(accounts: list, split: dict[str, str]) -> dict:
    result = {}
    for name in SHARES:
        chosen = [account for account in accounts if split[account.account_id] == name]
        snapshots = {"train": TRAIN, "validation": (VALIDATION,), "test": (TEST,)}[name]
        result[name] = {"accounts": len(chosen), "snapshots": {}}
        for snapshot in snapshots:
            labels, left_out = examples(chosen, snapshot, scoring=name != "train")
            result[name]["snapshots"][str(snapshot.day)] = {
                "examples": len(labels),
                "mules": sum(labels.values()),
                "left_out": dict(left_out),
            }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if LOCK.exists():
        print(f"{LOCK} exists: the test set is already locked, so the split can't be rebuilt.")
        return 1

    data, derived = args.data.expanduser(), args.derived.expanduser()
    run = start_run("detection-split")
    paths = rbih.all_transactions(data)
    groups, rings = possible_rings(counterparty_pairs(paths), random.Random(args.seed))
    accounts = load_labelled(data)
    # An account with no transactions can't be in a ring, so it is its own group.
    split = {
        a.account_id: choose_set(groups.get(a.account_id, a.account_id), args.seed)
        for a in accounts
    }
    derived.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"account_id": list(split), "set": list(split.values())}),
        derived / "split.parquet",
    )
    labels = test_labels(accounts, split)
    result = {
        "files": len(paths),
        "seed": args.seed,
        "labelled_accounts_without_transactions": sum(a.account_id not in groups for a in accounts),
        "possible_rings": rings,
        "sets": summarise(accounts, split),
        "test_sha256": fingerprint(labels),
    }
    path = save_run(args.runs, run | {"data_source": "RBIH-NFPC-Phase-2", "result": result})
    LOCK.parent.mkdir(exist_ok=True)
    lock = {
        "sha256": fingerprint(labels),
        "accounts": len(labels),
        "mules": sum(labels.values()),
        "run_id": run["run_id"],
    }
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    print(path.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())

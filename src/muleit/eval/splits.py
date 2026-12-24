"""Divides accounts into training, validation and a locked test set.

    uv run python -m muleit.eval.splits preview --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived
    uv run python -m muleit.eval.splits lock --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived --run <run ID of the approved preview>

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
from muleit.eval.snapshots import (
    TEST,
    TRAIN,
    VALIDATION,
    Account,
    Examples,
    examples,
    load_labelled,
)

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


def tight_links(pairs: pa.Table, rng: random.Random) -> tuple[pa.Array, pa.Table, dict]:
    """Pairs of accounts that share more counterparties than chance explains.

    Returns the account names, the pairs as positions in those names, and the evidence for where
    the line was drawn.
    """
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
    return names, links, {"shared_counterparties_needed": threshold, "evidence": evidence}


def grouped(names: pa.Array, links: pa.Table) -> dict[str, str]:
    """A group name for every account. Accounts joined by any chain of links share a group."""
    parent = list(range(len(names)))

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for a, b in zip(links["a"].to_pylist(), links["b"].to_pylist(), strict=True):
        parent[max(root(a), root(b))] = min(root(a), root(b))
    names = names.to_pylist()
    return {name: names[root(node)] for node, name in enumerate(names)}


def possible_rings(pairs: pa.Table, rng: random.Random) -> tuple[dict[str, str], dict]:
    """A group name for every account, and the evidence for where the line was drawn."""
    names, links, report = tight_links(pairs, rng)
    groups = grouped(names, links)
    sizes = Counter(Counter(groups.values()).values())
    return groups, {
        **report,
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


def fingerprint(chosen: Examples) -> str:
    """Covers the late-flagged accounts too, so neither way of scoring can change unnoticed."""
    late = sorted((name, str(day)) for name, day in chosen.late.items())
    content = json.dumps([sorted(chosen.labels.items()), late])
    return hashlib.sha256(content.encode()).hexdigest()


def load_split(derived: Path) -> dict[str, str]:
    table = pq.read_table(derived / "split.parquet")
    return dict(zip(*(column.to_pylist() for column in table.columns), strict=True))


def choose(accounts: list[Account], split: dict[str, str], name: str) -> list[Account]:
    return [account for account in accounts if split[account.account_id] == name]


def held_out(accounts: list[Account], split: dict[str, str]) -> Examples:
    """The test examples. Only `open_test` may hand these to anything that scores a model."""
    return examples(choose(accounts, split, "test"), TEST)


def development_examples(data_dir: Path, derived: Path, name: str) -> list[Examples]:
    """`train` (one item per snapshot) or `validation`. Never the test set."""
    if name not in ("train", "validation"):
        raise ValueError("The test set can only be opened with open_test")
    chosen = choose(load_labelled(data_dir), load_split(derived), name)
    return [examples(chosen, s) for s in (TRAIN if name == "train" else (VALIDATION,))]


def open_test(
    data_dir: Path, derived: Path, reason: str, lock: Path = LOCK, log: Path = LOG
) -> Examples:
    """The locked test set. Every call is logged before anything is returned."""
    chosen = held_out(load_labelled(data_dir), load_split(derived))
    if fingerprint(chosen) != json.loads(lock.read_text())["sha256"]:
        raise ValueError("The test set has changed since it was locked")
    run = start_run("open-test")
    with log.open("a") as file:
        entry = {"time": datetime.now(UTC).isoformat(), "commit": run["commit"], "reason": reason}
        file.write(json.dumps(entry) + "\n")
    return chosen


def summarise(accounts: list[Account], split: dict[str, str]) -> dict:
    """Counts for every set and snapshot. Says nothing about how any model does."""
    result = {}
    for name, snapshots in [("train", TRAIN), ("validation", (VALIDATION,)), ("test", (TEST,))]:
        chosen = choose(accounts, split, name)
        result[name] = {
            "accounts": len(chosen),
            "mules_flagged_at_any_time": sum(a.flagged is not None for a in chosen),
            "snapshots": [],
        }
        for snapshot in snapshots:
            found = examples(chosen, snapshot)
            result[name]["snapshots"].append(
                {
                    "history_up_to": str(snapshot.day),
                    "mules_flagged_by": str(snapshot.window_end),
                    "scored": len(found.labels),
                    "mules": sum(found.labels.values()),
                    "late_flagged_mules": len(found.late),
                    "left_out": dict(sorted(found.left_out.items())),
                }
            )
    return result


def preview(data: Path, derived: Path, seed: int, runs: Path) -> Path:
    """Build the split and describe it. Locks nothing."""
    run = start_run("detection-split")
    paths = rbih.all_transactions(data)
    groups, rings = possible_rings(counterparty_pairs(paths), random.Random(seed))
    accounts = load_labelled(data)
    # An account with no transactions can't be in a ring, so it is its own group.
    split = {
        a.account_id: choose_set(groups.get(a.account_id, a.account_id), seed) for a in accounts
    }
    derived.mkdir(parents=True, exist_ok=True)
    table = pa.table({"account_id": list(split), "set": list(split.values())})
    pq.write_table(table, derived / "split.parquet")
    result = {
        "files": len(paths),
        "seed": seed,
        "labelled_accounts_without_transactions": sum(a.account_id not in groups for a in accounts),
        "possible_rings": rings,
        "sets": summarise(accounts, split),
        "test_sha256": fingerprint(held_out(accounts, split)),
    }
    return save_run(runs, run | {"data_source": "RBIH-NFPC-Phase-2", "result": result})


def mule_rates(sets: dict) -> dict:
    """How common mules are in the last snapshot of each set, with strict scoring.

    The sets differ, so results are only comparable as improvements over these rates.
    """
    rates = {}
    for name, part in sets.items():
        last = part["snapshots"][-1]
        rates[name] = {
            "scored": last["scored"],
            "mules": last["mules"],
            "rate": last["mules"] / last["scored"],
        }
    return rates


def lock_test(data: Path, derived: Path, approved: Path, lock: Path = LOCK) -> None:
    """Lock exactly the test set that was shown in an approved preview."""
    record = json.loads(approved.read_text())
    if fingerprint(held_out(load_labelled(data), load_split(derived))) != (
        record["result"]["test_sha256"]
    ):
        raise ValueError("The split has changed since that preview")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x") as file:  # a lock is never replaced
        content = {
            "sha256": record["result"]["test_sha256"],
            "run_id": record["run_id"],
            "mule_rates": mule_rates(record["result"]["sets"]),
        }
        json.dump(content, file, indent=2)
        file.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["preview", "lock"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--run", help="for lock: the run ID of the approved preview")
    args = parser.parse_args()
    data, derived = args.data.expanduser(), args.derived.expanduser()
    if LOCK.exists():
        parser.error(f"{LOCK} exists: the test set is already locked")
    if args.action == "preview":
        print(preview(data, derived, args.seed, args.runs).read_text())
    elif not args.run:
        parser.error("lock needs --run")
    else:
        lock_test(data, derived, args.runs / f"{args.run}.json")
        print(f"Locked {LOCK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

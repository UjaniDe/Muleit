"""Whether links say anything about mules, and whose accounts are in the graph.

    uv run python -m muleit.models.graph_checks --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived

Mule counts use training labels only. Other sets are only counted.
"""

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from muleit.data import rbih
from muleit.data.inspect_rbih import shown
from muleit.eval.detection import area
from muleit.eval.runs import save_run, start_run
from muleit.eval.snapshots import TRAIN, Account, load_labelled
from muleit.eval.splits import (
    choose,
    counterparty_pairs,
    development_examples,
    load_split,
    possible_rings,
    without_hubs,
)
from muleit.models.dataset import last_file_accounts
from muleit.models.graph_data import nearby

SPLIT_SEED = 20261224  # as in the locked split
TIGHT = 5  # members. Smaller groups are mostly pairs, and some of those arise by chance


def mules_in(members: set[str], train: list[Account], labels: dict[str, int]) -> dict:
    """What the training labels say about a set of accounts."""
    day = TRAIN[-1].day
    chosen = [account for account in train if account.account_id in members]
    scored = [labels[a.account_id] for a in chosen if a.account_id in labels]
    return {
        "training_accounts": shown(len(chosen)),
        "ever_flagged": shown(sum(a.flagged is not None for a in chosen)),
        "flagged_by_the_snapshot": shown(sum(bool(a.flagged and a.flagged <= day) for a in chosen)),
        "scored_at_the_last_snapshot": shown(len(scored)),
        "mules_to_find": shown(sum(scored)),
    }


def link_strength(links: pa.Table, known: set[str], train: set[str], labels: dict) -> dict:
    """How well being linked to known mules points to a mule nobody has found yet."""
    pairs = without_hubs(links.select(["account_id", "counterparty_id"]))
    names, first = np.unique(pairs["account_id"].to_numpy(), return_inverse=True)
    _, second = np.unique(pairs["counterparty_id"].to_numpy(), return_inverse=True)
    weight = 1 / np.sqrt(np.bincount(second)[second])
    matrix = csr_matrix((weight, (first, second)))
    # Accounts outside training have no usable label here, so they count as missing.
    values = np.array([float(n in known) if n in train else np.nan for n in names])
    share = np.nan_to_num(nearby(matrix, values[:, None])[:, 0])
    chosen = np.array([name in labels for name in names])
    return area(share[chosen], np.array([labels[name] for name in names[chosen]]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    data, derived = args.data.expanduser(), args.derived.expanduser()
    run = start_run("graph-checks")
    snapshot = TRAIN[-1]
    split = load_split(derived)
    train = choose(load_labelled(data), split, "train")
    labels = development_examples(data, derived, "train")[-1].labels
    in_file = last_file_accounts(data)

    history, _ = possible_rings(
        counterparty_pairs(rbih.all_transactions(data)), random.Random(SPLIT_SEED)
    )
    sizes = Counter(history.values())
    whole = {account for account, group in history.items() if sizes[group] >= TIGHT}

    by_date = {}
    for s in TRAIN:
        table = pq.read_table(derived / f"neighbours-real-{s.day}.parquet")
        tight = table.filter(pc.greater_equal(table["group_size"], TIGHT))
        by_date[str(s.day)] = {
            "accounts_in_the_graph": len(table),
            "accounts_in_tight_groups": len(tight),
            "group_sizes": sorted(Counter(tight["group"].to_pylist()).values(), reverse=True),
        }
    now = set(tight["account_id"].to_pylist())
    links = pq.read_table(derived / f"links-{snapshot.day}.parquet")
    sets = Counter(split.get(a, "no label") for a in pc.unique(links["account_id"]).to_pylist())
    known = {a.account_id for a in train if a.flagged and a.opened <= a.flagged <= snapshot.day}
    result = {
        "tight_group_means_at_least": TIGHT,
        "groups_from_the_full_history": mules_in(whole, train, labels)
        | {"in_part_0396": shown(sum(a.account_id in whole & in_file for a in train))},
        "groups_from_payments_up_to_the_last_snapshot": mules_in(now, train, labels)
        | {"in_part_0396": shown(sum(a.account_id in now & in_file for a in train))},
        "groups_by_date": by_date,
        "mules_to_find_in_total": sum(labels.values()),
        "auc_of_links_to_known_mules": link_strength(
            links, known, {a.account_id for a in train}, labels
        ),
        "accounts_in_the_last_graph_by_set": dict(sets),
        "links_in_the_last_graph": len(links),
    }
    record = {"data_source": "RBIH-NFPC-Phase-2", "scored_on": "training", "result": result}
    path = save_run(args.runs, run | record)
    print(path.read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())

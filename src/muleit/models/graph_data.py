"""Who deals with whom, using only the 180 days up to each date.

    uv run python -m muleit.models.graph_data --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived --links real

Every account in the dataset is in the graph, as a bank would see it. That includes validation, test
and unlabelled accounts. Only their payments up to the date are used: who they paid, how much, and
the inputs worked out from those payments. No label, flag date or set name is read here.
"""

import argparse
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from muleit.data import rbih
from muleit.eval.snapshots import TRAIN
from muleit.eval.splits import grouped, tight_links, without_hubs
from muleit.models.dataset import VERSIONS, fill
from muleit.models.features import READ, prepare
from muleit.models.shuffle import shuffle_links

# What to average over an account's neighbours. ASSUMPTION: picked beforehand, never tuned.
AVERAGED = (
    "transactions_30d",
    "transactions_change",
    "money_in_30d",
    "money_in_change",
    "through_ratio_30d",
    "days_since_last",
)
# The values for an account with no links at all.
NEIGHBOUR_INPUTS = {
    "group_size": 1.0,
    "close_accounts": 0.0,
    "most_shared": 0.0,
    **{f"group_{name}": np.nan for name in AVERAGED},
    **{f"nearby_{name}": np.nan for name in AVERAGED},
}


def day_links(moves: pa.Table, day: date) -> pa.Table:
    """One row for each account and counterparty that dealt with each other up to `day`."""
    recent = prepare(moves, day)
    return merged(
        pa.table(
            {
                "account_id": recent["account_id"],
                "counterparty_id": recent["counterparty_id"],
                "money_in": recent["in"],
                "money_out": recent["out"],
                "payments": pa.array(np.ones(len(recent), dtype=np.int64)),
                "days_ago": recent["age"],
            }
        )
    )


def merged(links: pa.Table) -> pa.Table:
    """Joins the parts of a link whose payments are spread over several files."""
    how = {"money_in": "sum", "money_out": "sum", "payments": "sum", "days_ago": "min"}
    table = links.group_by(["account_id", "counterparty_id"]).aggregate(list(how.items()))
    return table.select(
        ["account_id", "counterparty_id", *(f"{n}_{h}" for n, h in how.items())]
    ).rename_columns(["account_id", "counterparty_id", *how])


def file_links(days: tuple[date, ...], path: Path) -> list[pa.Table]:
    moves = pa.Table.from_batches(rbih.batches(path, "transactions", READ))
    return [day_links(moves, day) for day in days]


def average(weights: csr_matrix, values: np.ndarray) -> np.ndarray:
    """The weighted average over neighbours, ignoring missing numbers. No neighbours: missing."""
    known = np.isfinite(values)
    total = weights @ np.where(known, values, 0.0)
    size = weights @ known.astype(float)
    return np.divide(total, size, out=np.full(total.shape, np.nan), where=size > 1e-9)


def nearby(links: csr_matrix, values: np.ndarray) -> np.ndarray:
    """The average over accounts reached through a shared counterparty, leaving out oneself.

    A counterparty with many accounts says less about each of them, so it counts for less.
    """
    known = np.isfinite(values)
    filled = np.where(known, values, 0.0)
    own = np.asarray(links.multiply(links).sum(axis=1))
    total = links @ (links.T @ filled) - own * filled
    size = links @ (links.T @ known.astype(float)) - own * known
    return np.divide(total, size, out=np.full(total.shape, np.nan), where=size > 1e-9)


def neighbour_features(links: pa.Table, own: pa.Table, rng: random.Random) -> pa.Table:
    """One row for each account with any links. `own` holds the accounts' own inputs."""
    pairs = without_hubs(links.select(["account_id", "counterparty_id"]))
    names, tight, _ = tight_links(pairs, rng)
    groups = grouped(names, tight)
    accounts = names.to_pylist()
    count = len(accounts)
    columns, values = fill(accounts, own)
    values = values[:, [columns.index(name) for name in AVERAGED]].astype(float)

    a, b = tight["a"].to_numpy(), tight["b"].to_numpy()
    shared = tight["counterparty_count"].to_numpy().astype(float)
    both = (np.concatenate([a, b]), np.concatenate([b, a]))
    close = csr_matrix((np.ones(2 * len(a)), both), shape=(count, count))
    strongest = csr_matrix((np.concatenate([shared, shared]), both), shape=(count, count))

    code = {name: i for i, name in enumerate(accounts)}
    group = np.array([code[groups[name]] for name in accounts])
    people = csr_matrix((np.ones(count), (np.arange(count), group)), shape=(count, count))
    known = np.isfinite(values)
    filled = np.where(known, values, 0.0)
    total = people @ (people.T @ filled) - filled  # everyone in the group except the account
    size = people @ (people.T @ known.astype(float)) - known
    in_group = np.divide(total, size, out=np.full(total.shape, np.nan), where=size > 0.5)

    first = np.array([code[name] for name in pairs["account_id"].to_pylist()])
    _, second = np.unique(
        pairs["counterparty_id"].to_numpy(zero_copy_only=False), return_inverse=True
    )
    weight = 1 / np.sqrt(np.bincount(second)[second])
    linked = csr_matrix((weight, (first, second)), shape=(count, second.max() + 1))
    around = nearby(linked, values)
    return pa.table(
        {
            "account_id": names,
            "group": [groups[name] for name in accounts],
            "group_size": np.bincount(group, minlength=count)[group].astype(float),
            "close_accounts": np.asarray(close.sum(axis=1)).ravel(),
            "most_shared": np.asarray(strongest.max(axis=1).todense()).ravel(),
            **{f"group_{name}": in_group[:, i] for i, name in enumerate(AVERAGED)},
            **{f"nearby_{name}": around[:, i] for i, name in enumerate(AVERAGED)},
        }
    )


def shuffled(links: pa.Table, rng: np.random.Generator) -> pa.Table:
    """The same accounts and amounts, joined to different counterparties."""
    kept = without_hubs(links)
    _, accounts = np.unique(kept["account_id"].to_numpy(), return_inverse=True)
    names, before = np.unique(kept["counterparty_id"].to_numpy(), return_inverse=True)
    after = shuffle_links(accounts, before, rng)
    return kept.set_column(1, "counterparty_id", pa.array(names[after]))


def build_links(paths: list[Path], days: tuple[date, ...], derived: Path, workers: int) -> None:
    """Save the links for each day, once with every file and once without the last one."""
    with ProcessPoolExecutor(workers, initializer=pa.set_cpu_count, initargs=(2,)) as pool:
        parts = list(pool.map(partial(file_links, days), paths))
    for folder, used in zip(VERSIONS.values(), (parts, parts[:-1]), strict=True):
        for place, day in enumerate(days):
            (derived / folder).mkdir(exist_ok=True)
            links = merged(pa.concat_tables([part[place] for part in used]))
            pq.write_table(links, derived / folder / f"links-{day}.parquet")


def build_neighbours(derived: Path, kind: str, seed: int, item: tuple[str, date]) -> str:
    folder, day = item
    links = pq.read_table(derived / folder / f"links-{day}.parquet")
    if kind == "shuffled":
        links = shuffled(links, np.random.default_rng([seed, day.toordinal()]))
    own = pq.read_table(derived / folder / f"features-{day}.parquet")
    table = neighbour_features(links, own, random.Random(seed))
    pq.write_table(table, derived / folder / f"neighbours-{kind}-{day}.parquet")
    grouped = sum(size > 1 for size in table["group_size"].to_pylist())
    return f"{day} {folder or 'all rows'}: {len(links)} links, {grouped} accounts in groups"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--links", choices=["real", "shuffled"], required=True)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    derived = args.derived.expanduser()
    days = tuple(snapshot.day for snapshot in TRAIN)
    if args.links == "real":
        build_links(rbih.all_transactions(args.data.expanduser()), days, derived, 4)
    items = [(folder, day) for folder in VERSIONS.values() for day in days]
    work = partial(build_neighbours, derived, args.links, args.seed)
    with ProcessPoolExecutor(2, initializer=pa.set_cpu_count, initargs=(4,)) as pool:
        for line in pool.map(work, items):
            print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

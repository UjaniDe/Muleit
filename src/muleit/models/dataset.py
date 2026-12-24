"""Rows of numbers for the models. `load` gives training and validation, never the test set.

There are two versions of every row: one uses all transactions, the other ignores `part_0396`, the
file added to the dataset afterwards. Being in that file predicts mules, so it is never an input.
"""

from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from muleit.data import rbih
from muleit.eval.snapshots import TRAIN, VALIDATION, Examples, load_labelled
from muleit.eval.splits import development_examples
from muleit.models.features import WINDOWS, WITHOUT, ZERO_WHEN_QUIET, accounts_in

VERSIONS = {"all rows": "", "without part_0396": WITHOUT}
# The rows added in part_0396 change these, so they can show who is in the file.
ARTEFACTS = ("counterparties_180d", *(f"near_limit_share_{days}d" for days in WINDOWS))


@dataclass(frozen=True)
class Rows:
    day: date
    accounts: np.ndarray
    names: tuple[str, ...]
    values: np.ndarray
    labels: np.ndarray
    in_file: np.ndarray
    """Whether the account appears in part_0396 at all. For weighting and reporting only."""
    late: dict[str, date]

    def only(self, chosen: np.ndarray) -> "Rows":
        parts = {n: getattr(self, n)[chosen] for n in ("accounts", "values", "labels", "in_file")}
        return replace(self, **parts)

    def adding(self, table: pa.Table, missing: dict[str, float]) -> "Rows":
        """Add more inputs. `missing` gives the value for accounts that the table doesn't have."""
        place = {name: i for i, name in enumerate(table["account_id"].to_pylist())}
        found = np.array([place.get(account, -1) for account in self.accounts])
        extra = [
            np.where(found >= 0, table[name].to_numpy().astype(float)[found], value)
            for name, value in missing.items()
        ]
        values = np.column_stack([self.values, *extra]).astype(np.float32)
        return replace(self, names=(*self.names, *missing), values=values)

    def without(self, names: tuple[str, ...]) -> "Rows":
        missing = set(names) - set(self.names)
        if missing:
            raise ValueError(f"No such inputs: {sorted(missing)}")
        kept = [i for i, name in enumerate(self.names) if name not in names]
        return replace(self, names=tuple(self.names[i] for i in kept), values=self.values[:, kept])

    def column(self, name: str) -> np.ndarray:
        return self.values[:, self.names.index(name)]


def last_file_accounts(data_dir: Path) -> set[str]:
    return set(accounts_in(rbih.all_transactions(data_dir)[-1]))


def with_ratios(names: list[str], values: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Comparisons a tree can't easily work out for itself."""
    get = {name: values[:, i] for i, name in enumerate(names)}
    extra = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for days in WINDOWS:
            through, money_in = get[f"same_day_through_{days}d"], get[f"money_in_{days}d"]
            extra[f"through_ratio_{days}d"] = np.where(money_in > 0, through / money_in, np.nan)
        for name in ("transactions", "money_in"):
            recent, usual = get[f"{name}_30d"], get[f"{name}_180d"] / 6
            extra[f"{name}_change"] = np.where(usual > 0, recent / usual, np.nan)
    return names + list(extra), np.column_stack([values, *extra.values()])


def fill(accounts: list[str], table: pa.Table) -> tuple[list[str], np.ndarray]:
    """One row for every account asked for, including those with no recent transactions."""
    names = [name for name in table.schema.names if name != "account_id"]
    place = {account: i for i, account in enumerate(table["account_id"].to_pylist())}
    found = np.array([place.get(account, -1) for account in accounts])
    columns = []
    for name in names:
        column = table[name].to_numpy(zero_copy_only=False).astype(float)
        if name == "days_since_last":
            missing = float(max(WINDOWS))  # nothing in the last 180 days
        else:
            missing = 0.0 if name.startswith(ZERO_WHEN_QUIET) else np.nan
        columns.append(np.where(found >= 0, column[found], missing))
    return with_ratios(names, np.column_stack(columns))


def rows_for(
    found: Examples,
    day: date,
    folder: Path,
    opened: dict,
    in_file: set[str],
    cutoff: date | None = None,
) -> Rows:
    """Inputs for the accounts judged at `day`, using nothing later than `cutoff`.

    The two are the same unless the last payments before `day` are incomplete.
    """
    known = cutoff or day
    if known > day:
        raise ValueError("The cutoff is after the day being judged")
    accounts = sorted(found.labels)
    names, values = fill(accounts, pq.read_table(folder / f"features-{known}.parquet"))
    # An account opened after the cutoff is not known yet, so its age is 0 and never negative.
    age = [max((known - opened[account]).days, 0) for account in accounts]
    return Rows(
        day,
        np.array(accounts),
        (*names, "account_age"),
        np.column_stack([values, age]).astype(np.float32),
        np.array([found.labels[account] for account in accounts]),
        np.array([account in in_file for account in accounts]),
        found.late,
    )


def load(data_dir: Path, derived: Path, name: str, version: str) -> list[Rows]:
    """`train` gives one item per snapshot; `validation` gives one."""
    in_file = last_file_accounts(data_dir)
    opened = {a.account_id: a.opened for a in load_labelled(data_dir)}
    folder = derived / VERSIONS[version]
    snapshots = TRAIN if name == "train" else (VALIDATION,)
    found = development_examples(data_dir, derived, name)
    return [
        rows_for(each, snapshot.day, folder, opened, in_file)
        for snapshot, each in zip(snapshots, found, strict=True)
    ]


def balance(in_file: np.ndarray, labels: np.ndarray) -> dict[tuple[bool, int], float]:
    """Weights that make mules equally common inside and outside part_0396.

    Each group keeps its total weight, and so do mules. Only the link between the two is removed.
    """
    weights = {}
    for group in (False, True):
        for label in (0, 1):
            here = np.sum((in_file == group) & (labels == label))
            if not here:
                raise ValueError("Every combination needs at least one account")
            expected = np.mean(in_file == group) * np.mean(labels == label)
            weights[group, label] = float(expected * len(labels) / here)
    return weights


def apply(weights: dict, in_file: np.ndarray, labels: np.ndarray) -> np.ndarray:
    pairs = zip(in_file, labels, strict=True)
    return np.array([weights[bool(group), int(label)] for group, label in pairs])

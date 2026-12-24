"""Who counts as an example on a given date, and what the right answer is.

Every account is judged on the same date with the same amount of history. Cutting each mule's
history at its own flag date instead would let a model learn the cutoff, not the behaviour.
"""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from muleit.data import rbih


@dataclass(frozen=True)
class Snapshot:
    """History up to and including `day`; mules are those flagged after it, up to `window_end`."""

    day: date
    window_end: date


TRAIN = (
    Snapshot(date(2022, 12, 31), date(2023, 6, 30)),
    Snapshot(date(2023, 6, 30), date(2023, 12, 31)),
    Snapshot(date(2023, 12, 31), date(2024, 6, 30)),
    Snapshot(date(2024, 6, 30), date(2024, 12, 31)),
    Snapshot(date(2024, 12, 31), date(2025, 6, 30)),
)
VALIDATION = TRAIN[-1]
TEST = Snapshot(date(2025, 6, 30), date(2025, 12, 31))


@dataclass(frozen=True)
class Account:
    account_id: str
    opened: date
    flagged: date | None


def load_labelled(data_dir: Path) -> list[Account]:
    accounts = rbih.read(data_dir, "accounts", ["account_id", "account_opening_date"])
    labels = rbih.read(data_dir, "train_labels", ["account_id", "is_mule", "mule_flag_date"])
    opened = dict(zip(*(column.to_pylist() for column in accounts.columns), strict=True))
    loaded = []
    for row in labels.to_pylist():
        if bool(row["is_mule"]) != bool(row["mule_flag_date"]):
            raise ValueError("Every mule, and only a mule, should have a flag date")
        flagged = date.fromisoformat(row["mule_flag_date"]) if row["is_mule"] else None
        name = row["account_id"]
        loaded.append(Account(name, date.fromisoformat(opened[name]), flagged))
    return loaded


def examples(
    accounts: Iterable[Account], snapshot: Snapshot, *, scoring: bool
) -> tuple[dict[str, int], Counter]:
    """Labels for the accounts that can be judged at this snapshot, and why others were left out.

    An account flagged after the window is a mule nobody knew about yet. Training treats it as
    unflagged, as a bank would have. Scoring leaves it out, since calling it innocent is wrong.
    """
    labels: dict[str, int] = {}
    left_out: Counter = Counter()
    for account in accounts:
        flagged = account.flagged
        if flagged and flagged < account.opened:
            left_out["flagged before opening"] += 1
        elif account.opened > snapshot.day:
            left_out["not open yet"] += 1
        elif flagged and flagged <= snapshot.day:
            left_out["already flagged"] += 1
        elif flagged and flagged > snapshot.window_end and scoring:
            left_out["flagged after the window"] += 1
        else:
            labels[account.account_id] = int(flagged is not None and flagged <= snapshot.window_end)
    return labels, left_out

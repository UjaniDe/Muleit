"""What AMLworld models may see about a payment. Knows nothing about labels.

`load` hides what gave the answers away (run amlworld-row-order-20261224T150351Z-4ba2869): the
file's order inside each minute is mixed, accounts get random numbers, and row numbers are dropped.
All history goes through `amlworld.before`, so no payment sees its own minute or a later one.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from muleit.data import amlworld
from muleit.eval import amlworld_split as split

START_UP_TYPE = "Reinvestment"  # only on 1 September, never laundering
TYPES = ["ACH", "Bitcoin", "Cash", "Cheque", "Credit Card", "Wire"]
CURRENCIES = [
    "Australian Dollar",
    "Bitcoin",
    "Brazil Real",
    "Canadian Dollar",
    "Euro",
    "Mexican Peso",
    "Ruble",
    "Rupee",
    "Saudi Riyal",
    "Shekel",
    "Swiss Franc",
    "UK Pound",
    "US Dollar",
    "Yen",
    "Yuan",
]
DAY = 1440
SPAN = 100 * DAY  # more minutes than the data has, so an account and a minute fit in one number
UNIT = 1_000_000  # amounts are added up as whole millionths, so order can't change a sum

OWN = [
    "amount_received",
    "amount_paid",
    "currency_received",
    "currency_paid",
    "payment_type",
    "hour",
    "same_bank",
]
LINKS = [
    f"{end}_{name}"
    for end in ("sender", "receiver")
    for name in (
        "sent",
        "received",
        "sent_24h",
        "received_24h",
        "partners_paid",
        "partners_paying",
        "mean_sent",
        "mean_received",
        "since_sent",
        "since_received",
        "ach_sent",
        "ach_received",
        # Two steps away: what each partner looked like when that earlier payment was made.
        "payers_sent",
        "payers_received",
        "payees_received",
    )
] + ["pair_before", "pair_returned", "since_pair", "money_in_24h_over_amount"]


@dataclass(frozen=True)
class Payments:
    """Payments in time order. `kept` gives each one's place in the split's own order."""

    own: dict[str, np.ndarray]
    sender: np.ndarray
    receiver: np.ndarray
    minutes: np.ndarray
    day: np.ndarray
    kept: np.ndarray


def numbered(column: pa.ChunkedArray, known: list[str]) -> np.ndarray:
    """Places in a fixed list, so a number means the same in every set."""
    text = column.cast(pa.string())
    places = pc.index_in(text, pa.array(known))
    if places.null_count:
        raise ValueError(f"Unknown value: {text.filter(pc.is_null(places))[0]}")
    return places.to_numpy()


def random_accounts(table: pa.Table, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    ends = [
        pc.binary_join_element_wise(
            table[f"{end}_bank"].cast(pa.string()), table[f"{end}_account"].cast(pa.string()), "|"
        ).combine_chunks()
        for end in ("from", "to")
    ]
    names = pa.concat_arrays(ends).dictionary_encode()
    numbers = rng.permutation(len(names.dictionary))[names.indices.to_numpy()]
    return numbers[: len(table)], numbers[len(table) :]


def load(folder: Path, names: list[str], seed: int) -> Payments:
    rng = np.random.default_rng(seed)
    table = pa.concat_tables(
        [split.payments(folder, name) for name in names], promote_options="none"
    )
    kept = np.flatnonzero(
        pc.not_equal(table["payment_type"].cast(pa.string()), START_UP_TYPE).to_numpy()
    )
    minutes = table["time"].cast(pa.timestamp("s")).cast(pa.int64()).to_numpy()[kept] // 60
    kept = kept[np.lexsort((rng.random(len(kept)), minutes))]
    table = table.take(kept)
    minutes = np.sort(minutes)
    same = pc.equal(table["from_bank"].cast(pa.string()), table["to_bank"].cast(pa.string()))
    own = {
        "amount_received": table["amount_received"].cast(pa.float64()).to_numpy(),
        "amount_paid": table["amount_paid"].cast(pa.float64()).to_numpy(),
        "currency_received": numbered(table["currency_received"], CURRENCIES),
        "currency_paid": numbered(table["currency_paid"], CURRENCIES),
        "payment_type": numbered(table["payment_type"], TYPES),
        "hour": minutes % DAY // 60,
        "same_bank": same.to_numpy().astype(np.int64),
    }
    sender, receiver = random_accounts(table, rng)
    first_day = minutes[0] // DAY * DAY
    return Payments(own, sender, receiver, minutes - first_day, table["day"].to_numpy(), kept)


class History:
    """Finds, for a key and a minute, that key's payments in strictly earlier minutes."""

    def __init__(self, keys: np.ndarray, minutes: np.ndarray):
        self.order = np.argsort(keys, kind="stable")  # payments come in time order
        self.codes = (keys * SPAN + minutes)[self.order]

    def ask(self, keys: np.ndarray, minutes: np.ndarray, back: int | None = None) -> "Past":
        since = np.zeros_like(minutes) if back is None else np.maximum(minutes - back, 0)
        start = amlworld.before(self.codes, keys * SPAN + since)
        return Past(self, start, amlworld.before(self.codes, keys * SPAN + minutes), minutes)


@dataclass(frozen=True)
class Past:
    history: History
    start: np.ndarray
    stop: np.ndarray
    minutes: np.ndarray

    @property
    def count(self) -> np.ndarray:
        return self.stop - self.start

    def total(self, values: np.ndarray) -> np.ndarray:
        """Adds up whole numbers. A running total may wrap round, but the difference is right."""
        running = np.concatenate([[0], np.cumsum(values[self.history.order])])
        return running[self.stop] - running[self.start]

    def mean(self, values: np.ndarray) -> np.ndarray:
        """Zero when there is no past; the count says which zeros are real."""
        return self.total(values) / np.maximum(self.count, 1)

    def since(self) -> np.ndarray:
        """Minutes since the last one, or missing if there was none."""
        last = self.history.codes[np.maximum(self.stop - 1, 0)] % SPAN
        return np.where(self.count > 0, self.minutes - last, np.nan)


def whole(amounts: np.ndarray, accounts: np.ndarray) -> np.ndarray:
    values = np.rint(amounts * UNIT).astype(np.int64)
    if np.bincount(accounts, amounts).max() * UNIT > np.iinfo(np.int64).max / 2:
        raise OverflowError("One account's total is too large to add up exactly")
    return values


def firsts(keys: np.ndarray) -> np.ndarray:
    """Where each key first appears. Payments come in time order."""
    return np.sort(np.unique(keys, return_index=True)[1])


def links(payments: Payments) -> dict[str, np.ndarray]:
    """The history of both accounts, up to the minute before each payment."""
    sender, receiver, minutes = payments.sender, payments.receiver, payments.minutes
    size = int(max(sender.max(), receiver.max())) + 1
    pair, back = sender * size + receiver, receiver * size + sender
    ach = (payments.own["payment_type"] == TYPES.index("ACH")).astype(np.int64)
    paid = whole(payments.own["amount_paid"], sender)
    received = whole(payments.own["amount_received"], receiver)
    out, into, pairs = History(sender, minutes), History(receiver, minutes), History(pair, minutes)
    new = firsts(pair)
    new_out, new_in = (History(end[new], minutes[new]) for end in (sender, receiver))

    found: dict[str, np.ndarray] = {}
    pasts = {}
    for end, account in (("sender", sender), ("receiver", receiver)):
        sent, got = out.ask(account, minutes), into.ask(account, minutes)
        pasts[end] = sent, got
        found |= {
            f"{end}_sent": sent.count,
            f"{end}_received": got.count,
            f"{end}_sent_24h": out.ask(account, minutes, DAY).count,
            f"{end}_received_24h": into.ask(account, minutes, DAY).count,
            f"{end}_partners_paid": new_out.ask(account, minutes).count,
            f"{end}_partners_paying": new_in.ask(account, minutes).count,
            f"{end}_mean_sent": sent.mean(paid) / UNIT,
            f"{end}_mean_received": got.mean(received) / UNIT,
            f"{end}_since_sent": sent.since(),
            f"{end}_since_received": got.since(),
            f"{end}_ach_sent": sent.total(ach),
            f"{end}_ach_received": got.total(ach),
        }
    for end, (sent, got) in pasts.items():
        found |= {
            f"{end}_payers_sent": got.mean(found["sender_sent"]),
            f"{end}_payers_received": got.mean(found["sender_received"]),
            f"{end}_payees_received": sent.mean(found["receiver_received"]),
        }
    before = pairs.ask(pair, minutes)
    arrived = into.ask(sender, minutes, DAY).total(received) / UNIT
    found |= {
        "pair_before": before.count,
        "pair_returned": pairs.ask(back, minutes).count,
        "since_pair": before.since(),
        "money_in_24h_over_amount": arrived / payments.own["amount_paid"],
    }
    return {name: found[name].astype(np.float32) for name in LINKS}

"""The shuffled-links control for AMLworld: the same payments between false pairs of accounts.

A pair is one sender and one receiver, with all the payments between them in that direction. Two
similar pairs swap receivers and keep their payments together, so repeat payments still go to one
partner. Rules are fixed in docs/amlworld-plan.md. It uses no labels. Port numbers and ego IDs come
from building a new `Graph` with the payments returned here.
"""

from dataclasses import dataclass, replace

import numpy as np

from muleit.models import amlworld_inputs as inputs

SHUFFLE_SEED = 20261224
NEAR = 20  # places away, in the list of similar pairs, to look for a partner first
WIDEN = 10  # after this many failed picks, look twice as far
PICKS = 100  # then the pair keeps its real receiver


@dataclass(frozen=True)
class Pairs:
    """Pairs of different accounts, sorted so that similar ones are next to each other."""

    sender: np.ndarray
    receiver: np.ndarray
    alike: np.ndarray  # same number of payments and same main type: only these may swap
    first: np.ndarray  # minute of the first payment
    of_payment: np.ndarray  # each payment's pair


def find_pairs(sender: np.ndarray, receiver: np.ndarray, minutes, kinds) -> Pairs:
    """Expects payments in time order, without payments to oneself."""
    size = int(max(sender.max(), receiver.max())) + 1
    _, start, pair, count = np.unique(
        sender * size + receiver, return_index=True, return_inverse=True, return_counts=True
    )
    each_kind = np.bincount(
        pair * len(inputs.TYPES) + kinds, minlength=len(start) * len(inputs.TYPES)
    )
    alike = count * len(inputs.TYPES) + each_kind.reshape(len(start), -1).argmax(axis=1)
    first, last = minutes[start], np.zeros(len(start), np.int64)
    np.maximum.at(last, pair, minutes)
    order = np.lexsort((first, last // inputs.DAY, first // inputs.DAY, alike))
    place = np.empty(len(order), np.int64)
    place[order] = np.arange(len(order))
    ends = sender[start][order], receiver[start][order]
    return Pairs(*ends, alike[order], first[order], place[pair])


def swap_receivers(
    pairs: Pairs, size: int, forbidden: set[int], rng: np.random.Generator
) -> np.ndarray:
    """A new receiver for each pair. `forbidden` holds pairs, as numbers, that may not be made.

    Every swap must give two pairs that are not forbidden, not in use and not one account. It
    starts from the real pairs and `forbidden` includes them, so every pair that moves is false.
    """
    sender, false, alike = pairs.sender.tolist(), pairs.receiver.tolist(), pairs.alike.tolist()
    used: set[int] = set()
    for one in rng.permutation(len(sender)).tolist():
        for tried in range(PICKS):
            reach = NEAR << tried // WIDEN
            other = one + int(rng.integers(-reach, reach + 1))
            if not 0 <= other < len(sender) or alike[other] != alike[one]:
                continue
            new = sender[one] * size + false[other], sender[other] * size + false[one]
            if sender[one] == false[other] or sender[other] == false[one]:
                continue
            if any(pair in forbidden or pair in used for pair in new):
                continue
            used.discard(sender[one] * size + false[one])
            used.discard(sender[other] * size + false[other])
            used.update(new)
            false[one], false[other] = false[other], false[one]
            break
    return np.array(false, np.int64)


def with_false_links(
    payments: inputs.Payments, seed: int, already: int | None = None
) -> tuple[inputs.Payments, dict]:
    """The payments with false receivers, and what changed.

    With `already`, the first that many payments are shuffled exactly as they would be alone, and
    their pairs keep the same false receiver afterwards. Pairs that first appear later then swap
    among themselves. The final test needs this: its network was trained on the earlier days.
    """
    rng = np.random.default_rng([SHUFFLE_SEED, seed])
    sender, receiver = payments.sender, payments.receiver
    size = int(max(sender.max(), receiver.max())) + 1
    code = sender * size + receiver
    false, moving = receiver.copy(), sender != receiver
    early = np.arange(len(code)) < (len(code) if already is None else already)
    made: set[int] = set()
    known = np.zeros(0, np.int64)
    for part in (early, ~early):
        chosen = np.flatnonzero(part & moving & ~np.isin(code, known))
        if not len(chosen):
            continue
        pairs = find_pairs(
            sender[chosen],
            receiver[chosen],
            payments.minutes[chosen],
            payments.own["payment_type"][chosen],
        )
        real = np.unique(code[part & moving])
        swapped = swap_receivers(pairs, size, made | set(real.tolist()), rng)
        false[chosen] = swapped[pairs.of_payment]
        # Later payments between a pair already met go to the same false receiver.
        numbers = pairs.sender * size + pairs.receiver
        order = np.argsort(numbers)
        later = np.flatnonzero(~part & moving & np.isin(code, numbers))
        if part is early:
            false[later] = swapped[order[np.searchsorted(numbers[order], code[later])]]
        made |= set((pairs.sender * size + swapped).tolist())
        known = np.concatenate([known, real])
    return replace(payments, receiver=false), what_changed(payments, false)


def what_changed(payments: inputs.Payments, false: np.ndarray) -> dict:
    """Shares are of payments between different accounts, unless the name says pairs."""
    sender, receiver = payments.sender, payments.receiver
    size = int(max(sender.max(), receiver.max())) + 1
    moving = sender != receiver
    real, now = (sender * size + end for end in (receiver, false))
    pairs, start = np.unique(real[moving], return_index=True)
    after = now[moving][start]
    received = [np.bincount(end, minlength=size) for end in (receiver, false)]
    return {
        "payments": len(sender),
        "to_oneself_left_alone": int((~moving).sum()),
        "new_payments_to_oneself": int((sender == false)[moving].sum()),
        "pairs": len(pairs),
        "pairs_left_real": int((pairs == after).sum()),
        "pairs_merged": int(len(pairs) - len(np.unique(after))),
        "share_changed": float((real != now)[moving].mean()),
        # Stricter: the two accounts never really paid each other in this direction.
        "share_false": float((~np.isin(now, pairs))[moving].mean()),
        "accounts_receiving_a_different_number": int((received[0] != received[1]).sum()),
    }

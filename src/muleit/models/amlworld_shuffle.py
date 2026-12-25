"""The shuffled-links control for AMLworld: the same payments, with false receivers.

Rules are fixed in docs/amlworld-plan.md. It uses no labels. Port numbers and ego IDs come from
building a new `Graph` with the payments returned here.
"""

from dataclasses import replace

import numpy as np

from muleit.models import amlworld_inputs as inputs

HOUR = 60
PICKS = 100  # tries to repair one payment before its hour and type goes back to its real links
SHUFFLE_SEED = 20261224


def swap_receivers(
    sender: np.ndarray, receiver: np.ndarray, group: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, int]:
    """New receivers, swapped only inside each group, and how many groups had to be put back.

    Payments to oneself are left alone, and no new ones are made.
    """
    movable = np.flatnonzero(sender != receiver)
    movable = movable[np.argsort(group[movable], kind="stable")]
    owner = group[movable]
    false = receiver.copy()
    false[movable] = receiver[movable[np.lexsort((rng.random(len(movable)), owner))]]

    put_back = set()
    for place in np.flatnonzero(sender[movable] == false[movable]):
        payment = movable[place]
        if sender[payment] != false[payment]:
            continue  # an earlier repair already fixed it
        start, stop = np.searchsorted(owner, [owner[place], owner[place] + 1])
        for other in movable[rng.integers(start, stop, PICKS)]:
            if sender[payment] != false[other] and sender[other] != false[payment]:
                false[[payment, other]] = false[[other, payment]]
                break
        else:
            put_back.add(int(owner[place]))
    for one in put_back:
        whole = movable[slice(*np.searchsorted(owner, [one, one + 1]))]
        false[whole] = receiver[whole]
    return false, len(put_back)


def with_false_links(payments: inputs.Payments, seed: int) -> tuple[inputs.Payments, dict]:
    """The payments with receivers swapped within each hour and payment type, and what changed."""
    group = payments.minutes // HOUR * len(inputs.TYPES) + payments.own["payment_type"]
    rng = np.random.default_rng([SHUFFLE_SEED, seed])
    false, put_back = swap_receivers(payments.sender, payments.receiver, group, rng)
    return replace(payments, receiver=false), what_changed(payments, false) | {
        "groups": len(np.unique(group)),
        "groups_put_back": put_back,
    }


def what_changed(payments: inputs.Payments, false: np.ndarray) -> dict:
    sender, receiver = payments.sender, payments.receiver
    size = int(max(sender.max(), receiver.max())) + 1
    to_self, changed = sender == receiver, receiver != false
    real_pair = np.isin(sender * size + false, sender * size + receiver)
    return {
        "payments": len(sender),
        "to_oneself_left_alone": int(to_self.sum()),
        "share_changed": float(changed.mean()),
        "share_changed_without_payments_to_oneself": float(changed[~to_self].mean()),
        # The false pair may still be a real pair from another payment.
        "share_whose_pair_never_really_happened": float((~real_pair)[~to_self].mean()),
    }

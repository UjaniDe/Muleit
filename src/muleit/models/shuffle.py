"""The shuffled-links control. If a gain survives this, it never came from who knows whom."""

import numpy as np

MOST_ROUNDS = 100  # real links need one or two


def find_repeats(accounts: np.ndarray, counterparties: np.ndarray) -> np.ndarray:
    """Positions of links that repeat an earlier account and counterparty pair."""
    size = counterparties.max() + 1
    keys = accounts * size + counterparties  # one unique number for each pair
    _, first = np.unique(keys, return_index=True)
    repeated = np.ones(len(keys), dtype=bool)
    repeated[first] = False
    return np.flatnonzero(repeated)


def shuffle_links(
    accounts: np.ndarray,
    counterparties: np.ndarray,
    rng: np.random.Generator,
    most_rounds: int = MOST_ROUNDS,
) -> np.ndarray:
    """Change who is linked to whom, and nothing else.

    Link number i joins accounts[i] to counterparties[i]. Both arrays hold whole numbers, and no
    pair appears twice. Returns the new counterparty for each link, in the same order.

    - Every account keeps its number of links, and so does every counterparty.
    - No account is linked to the same counterparty twice.
    - The arrays passed in are not changed.
    - The same generator state always gives the same answer.

    Raises ValueError if there are no links, the lengths differ or a pair appears twice. Raises
    RuntimeError if repeats are still left after `most_rounds`: when one account or counterparty has
    a large share of all links, mixing at random may never separate them.
    """
    if len(accounts) != len(counterparties):
        raise ValueError("Accounts and counterparties must have the same length.")
    if len(accounts) == 0:
        raise ValueError("There are no links to shuffle.")
    if len(find_repeats(accounts, counterparties)) > 0:
        raise ValueError("A pair appears twice.")

    shuffled = rng.permutation(counterparties)  # a copy, so the input is untouched

    repeats = find_repeats(accounts, shuffled)
    rounds = 0
    while len(repeats) > 0:
        if rounds == most_rounds:
            raise RuntimeError(f"{len(repeats)} repeated links are left after {rounds} rounds.")
        rounds += 1
        # Mix each repeat with random other links. This can make a new repeat, so check again.
        helpers = rng.integers(0, len(shuffled), len(repeats))
        pool = np.unique(np.concatenate([repeats, helpers]))
        shuffled[pool] = shuffled[rng.permutation(pool)]
        repeats = find_repeats(accounts, shuffled)

    return shuffled

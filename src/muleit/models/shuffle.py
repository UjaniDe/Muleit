"""The shuffled-links control. If a gain survives this, it never came from who knows whom."""

import numpy as np


def shuffle_links(
    accounts: np.ndarray, counterparties: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Change who is linked to whom, and nothing else.

    Link number i joins accounts[i] to counterparties[i]. Both arrays hold whole numbers, and no
    pair appears twice. Returns the new counterparty for each link, in the same order.

    - Every account keeps its number of links, and so does every counterparty.
    - No account is linked to the same counterparty twice.
    - The arrays passed in are not changed.
    - The same generator state always gives the same answer.

    Raises ValueError if the lengths differ or a pair appears twice.
    """
    raise NotImplementedError

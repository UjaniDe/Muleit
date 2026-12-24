import time

import numpy as np
import pytest

from muleit.models.shuffle import shuffle_links


def pairs(accounts, counterparties):
    return set(zip(accounts.tolist(), counterparties.tolist(), strict=True))


def links(seed=1, accounts=2_000, counterparties=1_500, each=17):
    """About as many links for each account as in the real data, with some busier than others."""
    rng = np.random.default_rng(seed)
    count = accounts * each
    chosen = np.unique(
        rng.integers(0, accounts, count) * counterparties
        + (counterparties * rng.random(count) ** 1.5).astype(int)
    )
    chosen = rng.permutation(chosen)
    return chosen // counterparties, chosen % counterparties


def test_accounts_and_counterparties_keep_their_number_of_links():
    accounts, before = links()
    after = shuffle_links(accounts, before, np.random.default_rng(1))
    assert len(after) == len(accounts)
    assert (np.bincount(after, minlength=1_500) == np.bincount(before, minlength=1_500)).all()


def test_no_account_is_linked_to_the_same_counterparty_twice():
    accounts, before = links()
    for seed in range(5):
        after = shuffle_links(accounts, before, np.random.default_rng(seed))
        assert len(pairs(accounts, after)) == len(accounts)


def test_a_very_busy_account_is_handled():
    """The busiest real account has 94 links. Repeats are likely there, so fixing them must end."""
    accounts, before = links(each=5)
    accounts = np.concatenate([accounts, np.full(100, 2_000)])
    before = np.concatenate([before, np.arange(100)])
    after = shuffle_links(accounts, before, np.random.default_rng(1))
    assert len(pairs(accounts, after)) == len(accounts)
    assert (np.bincount(after, minlength=1_500) == np.bincount(before, minlength=1_500)).all()


def test_hardly_any_original_link_survives():
    accounts, before = links()
    after = shuffle_links(accounts, before, np.random.default_rng(1))
    kept = pairs(accounts, before) & pairs(accounts, after)
    assert len(kept) < 0.05 * len(accounts)


def test_a_planted_group_disappears():
    """Thirty accounts share the same eight counterparties. Afterwards they should not."""
    accounts, before = links(counterparties=1_400)
    accounts = np.concatenate([accounts, np.repeat(np.arange(2_000, 2_030), 8)])
    before = np.concatenate([before, np.tile(np.arange(1_400, 1_408), 30)])
    after = shuffle_links(accounts, before, np.random.default_rng(1))
    group = [set(after[accounts == member].tolist()) for member in range(2_000, 2_030)]
    shared = [len(a & b) for i, a in enumerate(group) for b in group[:i]]
    assert max(shared) <= 3


def test_the_same_seed_gives_the_same_links_and_the_input_is_untouched():
    accounts, before = links()
    copies = accounts.copy(), before.copy()
    first = shuffle_links(accounts, before, np.random.default_rng(1))
    again = shuffle_links(accounts, before, np.random.default_rng(1))
    other = shuffle_links(accounts, before, np.random.default_rng(2))
    assert (first == again).all() and (first != other).any()
    assert (accounts == copies[0]).all() and (before == copies[1]).all()


def test_bad_input_is_refused():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        shuffle_links(np.array([1, 1, 2]), np.array([5, 5, 6]), rng)
    with pytest.raises(ValueError):
        shuffle_links(np.array([1, 2]), np.array([5]), rng)


def test_it_is_fast_enough_for_the_real_data():
    """The real graph has about 2.6 million links for each date. This is a fifth of that."""
    accounts, before = links(accounts=32_000, counterparties=22_000)
    start = time.perf_counter()
    shuffle_links(accounts, before, np.random.default_rng(1))
    assert time.perf_counter() - start < 10


def test_no_links_gives_a_clear_error():
    empty = np.array([], dtype=int)
    with pytest.raises(ValueError, match="no links"):
        shuffle_links(empty, empty, np.random.default_rng(1))


def test_it_gives_up_instead_of_running_for_ever():
    """One account deals with every counterparty, so mixing keeps making new repeats."""
    accounts, before = links(each=5)
    accounts = np.concatenate([accounts, np.full(1_500, 2_000)])
    before = np.concatenate([before, np.arange(1_500)])
    copy = before.copy()
    with pytest.raises(RuntimeError, match="after 100 rounds"):
        shuffle_links(accounts, before, np.random.default_rng(1))
    assert (before == copy).all()


def test_the_limit_counts_rounds_of_mixing():
    accounts, before = links()
    with pytest.raises(RuntimeError, match="after 0 rounds"):
        shuffle_links(accounts, before, np.random.default_rng(1), most_rounds=0)
    # With no repeats to fix, no rounds are needed.
    alone = np.arange(5)
    after = shuffle_links(alone, alone, np.random.default_rng(1), most_rounds=0)
    assert sorted(after) == alone.tolist()

from dataclasses import replace

import numpy as np
import pytest

from muleit.sim import settings
from muleit.sim.world import Kind, World, create_world

SETTINGS = settings.load()


def make(seed: int, chosen: settings.Settings = SETTINGS) -> World:
    return create_world(np.random.default_rng(seed), chosen)


def test_the_same_seed_gives_the_same_world_and_another_seed_does_not() -> None:
    assert make(1).accounts == make(1).accounts
    assert make(1).accounts != make(2).accounts


@pytest.mark.parametrize("seed", range(5))
def test_the_world_has_the_size_the_settings_ask_for(seed: int) -> None:
    accounts = make(seed).accounts
    kinds = [account.kind for account in accounts]
    assert len({account.name for account in accounts}) == len(accounts) == SETTINGS.accounts
    assert kinds.count(Kind.SHOP) == SETTINGS.shops
    low, high = SETTINGS.mules
    mules = len(accounts) - kinds.count(Kind.SHOP) - kinds.count(Kind.PERSON)
    assert low <= mules <= high
    assert {account.bank for account in accounts} == set(range(SETTINGS.banks))


def test_opening_balances_are_whole_paise() -> None:
    assert all(type(a.opening) is int and a.opening >= 0 for a in make(1).accounts)


def test_a_new_account_does_not_prove_a_mule() -> None:
    new = {kind: set() for kind in Kind}
    for seed in range(5):
        for account in make(seed).accounts:
            new[account.kind].add(account.age_days <= SETTINGS.new_account_days)
    assert new[Kind.NEW_MULE] == {True}
    assert new[Kind.RENTED_MULE] == new[Kind.SHOP] == {False}
    assert new[Kind.PERSON] == {True, False}


def test_names_and_order_do_not_give_mules_away() -> None:
    # Places in the list run from 0 to 1. Mules should average the middle.
    places = []
    for seed in range(40):
        accounts = make(seed).accounts
        assert [a.name for a in accounts] == sorted(a.name for a in accounts)
        places += [n / len(accounts) for n, a in enumerate(accounts) if a.kind.is_mule]
    assert np.mean(places) == pytest.approx(0.5, abs=0.04)


def test_changing_one_kind_of_account_leaves_the_others_alone() -> None:
    before = make(1).accounts
    after = make(1, replace(SETTINGS, shop_opening=(9e7, 0.1))).accounts
    for old, new in zip(before, after, strict=True):
        assert (old == new) == (old.kind is not Kind.SHOP)

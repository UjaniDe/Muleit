"""The accounts in one case, and the truth about them. Rules must never be given this."""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from muleit.sim.settings import Settings, Spread


class Kind(Enum):
    PERSON = "person"
    SHOP = "shop"
    NEW_MULE = "new mule"
    RENTED_MULE = "rented mule"
    """Real history, and behaves normally until the scam. Sleepers (E17) are these too."""

    @property
    def is_mule(self) -> bool:
        return self in (Kind.NEW_MULE, Kind.RENTED_MULE)


@dataclass(frozen=True)
class Account:
    name: str
    bank: int
    kind: Kind
    age_days: int
    """Age when the case starts."""
    opening: int


@dataclass(frozen=True)
class World:
    accounts: tuple[Account, ...]


def draw_paise(rng: np.random.Generator, spread: Spread) -> int:
    middle, width = spread
    return max(1, round(middle * rng.lognormal(0, width)))


def create_world(rng: np.random.Generator, settings: Settings) -> World:
    layout, *actors = rng.spawn(1 + settings.accounts)
    low, high = settings.mules
    kinds = [Kind.SHOP] * settings.shops
    kinds += [
        Kind.NEW_MULE if layout.random() < settings.new_mule_share else Kind.RENTED_MULE
        for _ in range(layout.integers(low, high + 1))
    ]
    kinds += [Kind.PERSON] * (settings.accounts - len(kinds))
    # Mixed up, so neither the name nor the place in the list gives a mule away.
    order = layout.permutation(len(kinds))
    return World(
        tuple(
            _create_account(f"a{n:04}", kinds[order[n]], actor, settings)
            for n, actor in enumerate(actors)
        )
    )


def _create_account(name: str, kind: Kind, rng: np.random.Generator, settings: Settings) -> Account:
    is_new = kind is Kind.NEW_MULE or (
        kind is Kind.PERSON and rng.random() < settings.new_person_share
    )
    if is_new:
        age = rng.integers(1, settings.new_account_days + 1)
        opening = settings.new_account_opening
    else:
        age = rng.integers(settings.new_account_days + 1, settings.oldest_account_days + 1)
        opening = settings.shop_opening if kind is Kind.SHOP else settings.person_opening
    return Account(
        name=name,
        bank=int(rng.integers(settings.banks)),
        kind=kind,
        age_days=int(age),
        opening=draw_paise(rng, opening),
    )

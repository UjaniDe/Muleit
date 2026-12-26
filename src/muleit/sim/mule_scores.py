"""Made-up mule scores that are wrong as often as a real model's. No model is trained here.

Everyone's score is drawn from a bell curve of the same width. Mules' curve is moved up just enough
that a random mule beats a random person as often as the AUC says. A rule is given the scores, never
the kinds of account they came from.
"""

from math import sqrt
from statistics import NormalDist

import numpy as np

from muleit.sim.settings import Settings
from muleit.sim.world import Kind, World

PEOPLE = NormalDist()


def draw_scores(
    rng: np.random.Generator, world: World, auc: float, settings: Settings
) -> dict[str, float]:
    """One score for each account, for the whole case."""
    # The difference between two such curves is sqrt(2) times as wide as either of them.
    mules = sqrt(2) * PEOPLE.inv_cdf(auc)
    shops = mules * settings.shop_looks_like_mule
    luck = rng.standard_normal(len(world.accounts))
    moved_up = [
        mules if a.kind.is_mule else shops if a.kind is Kind.SHOP else 0 for a in world.accounts
    ]
    return {
        account.name: float(up + extra)
        for account, up, extra in zip(world.accounts, moved_up, luck, strict=True)
    }


def score_that_flags(share_of_people: float) -> float:
    """The score that this share of ordinary people reach by bad luck."""
    return PEOPLE.inv_cdf(1 - share_of_people)

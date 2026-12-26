import numpy as np
import pytest

from muleit.sim import settings
from muleit.sim.case import create_case
from muleit.sim.criminals import Tactic
from muleit.sim.mule_scores import draw_scores, score_that_flags
from muleit.sim.world import Kind, World, create_world

SETTINGS = settings.load()


@pytest.fixture(scope="module")
def worlds() -> list[World]:
    return [create_world(np.random.default_rng(seed), SETTINGS) for seed in range(300)]


def scores_by_kind(worlds, auc):
    found = {"mule": [], "shop": [], "person": []}
    for seed, world in enumerate(worlds):
        scores = draw_scores(np.random.default_rng([1, seed]), world, auc, SETTINGS)
        for account in world.accounts:
            name = "mule" if account.kind.is_mule else account.kind.value
            found[name].append(scores[account.name])
    return {name: np.array(values) for name, values in found.items()}


@pytest.mark.parametrize("auc", [0.68, 0.87])
def test_a_random_mule_beats_a_random_person_as_often_as_the_auc_says(worlds, auc) -> None:
    found = scores_by_kind(worlds, auc)
    people = np.sort(found["person"])
    wins = np.searchsorted(people, found["mule"]).mean() / len(people)
    assert wins == pytest.approx(auc, abs=0.01)


def test_shops_are_halfway_between_people_and_mules(worlds) -> None:
    found = {name: values.mean() for name, values in scores_by_kind(worlds, 0.87).items()}
    assert found["shop"] == pytest.approx((found["person"] + found["mule"]) / 2, abs=0.05)


@pytest.mark.parametrize("share", [0.5, 0.2, 0.05, 0.01])
def test_a_limit_wrongly_flags_the_share_of_people_it_says(worlds, share) -> None:
    people = scores_by_kind(worlds, 0.87)["person"]
    flagged = (people >= score_that_flags(share)).mean()
    assert flagged == pytest.approx(share, rel=0.07)


def test_new_and_rented_mules_score_alike(worlds) -> None:
    found = {Kind.NEW_MULE: [], Kind.RENTED_MULE: []}
    for seed, world in enumerate(worlds):
        scores = draw_scores(np.random.default_rng([1, seed]), world, 0.87, SETTINGS)
        for account in world.accounts:
            if account.kind.is_mule:
                found[account.kind].append(scores[account.name])
    new, rented = (np.mean(values) for values in found.values())
    assert new == pytest.approx(rented, abs=0.1)


def test_better_scores_change_only_how_far_apart_the_groups_are() -> None:
    # The luck is the same, so the two qualities can be compared on the same case.
    case = create_case(np.random.default_rng(90001), Tactic.CHAIN, SETTINGS)
    twin = create_case(np.random.default_rng(90001), Tactic.CHAIN, SETTINGS)
    strong = draw_scores(case.score_rng, case.world, 0.87, SETTINGS)
    weak = draw_scores(twin.score_rng, twin.world, 0.68, SETTINGS)
    for account in case.world.accounts:
        same = strong[account.name] == weak[account.name]
        assert same == (account.kind is Kind.PERSON)

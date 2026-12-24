import numpy as np
import pytest

from muleit.models import amlworld_inputs as inputs
from muleit.models import amlworld_simple as simple


def example(size: int = 12_000) -> simple.Data:
    """Laundering is ACH, and is easier to find by how much the sender has received."""
    rng = np.random.default_rng(1)
    values = np.zeros((size, len(inputs.OWN) + len(inputs.LINKS)), np.float32)
    values[:, :2] = rng.lognormal(5, 1, (size, 2))
    for place, count in enumerate(simple.SIZES.values(), start=2):
        values[:, place] = rng.integers(0, count, size)
    column = len(inputs.OWN) + inputs.LINKS.index("sender_received")
    values[:, column] = rng.integers(0, 10, size)
    ach = values[:, 4] == 0
    labels = (ach & (rng.random(size) < np.where(values[:, column] > 6, 0.6, 0.02))).astype(int)
    payments = inputs.Payments(
        own={},
        sender=rng.integers(0, 500, size),
        receiver=rng.integers(0, 500, size),
        minutes=np.arange(size),
        day=np.sort(rng.integers(1, 9, size)),
        kept=np.arange(size),
    )
    return simple.Data(values, labels, payments)


@pytest.fixture(scope="module")
def data() -> simple.Data:
    return example()


def test_only_models_with_links_gain_from_links(data: simple.Data) -> None:
    held = data.held
    found = {}
    for name, (kind, settings, _) in simple.MODELS.items():
        model = kind(data, ~held, settings[0], 1)
        found[name] = simple.pr_auc(model.score(data.values[held]), data.labels[held])
    chance = data.labels[held].mean()
    assert found[simple.LOGISTIC] > 2 * chance
    assert found[simple.LINKED] > 2 * found[simple.TREES]


def test_link_inputs_never_reach_the_models_without_links(data: simple.Data) -> None:
    changed = data.values.copy()
    changed[:, len(inputs.OWN) :] = -1
    for name in (simple.LOGISTIC, simple.TREES):
        kind, settings, _ = simple.MODELS[name]
        model = kind(data, ~data.held, settings[0], 1)
        np.testing.assert_array_equal(model.score(data.values), model.score(changed))


def test_stopping_sample_is_validation_only_with_its_real_share(data: simple.Data) -> None:
    sample, share = simple.stopping_sample(data)
    assert data.held[sample].all()
    dirty = data.labels[sample] == 1
    assert dirty.sum() == data.labels[data.held].sum()
    assert share.sum() == pytest.approx(data.held.sum())


def test_every_model_gets_six_settings() -> None:
    assert [len(settings) for _, settings, _ in simple.MODELS.values()] == [6, 6, 6]


def test_new_accounts_leaves_out_both_ends_of_training_laundering() -> None:
    payments = inputs.Payments(
        own={},
        sender=np.array([1, 2, 5, 6]),
        receiver=np.array([2, 3, 1, 7]),
        minutes=np.arange(4),
        day=np.array([1, 7, 7, 8]),
        kept=np.arange(4),
    )
    data = simple.Data(np.zeros((4, 1)), np.array([1, 0, 1, 1]), payments)
    assert simple.new_accounts(data).tolist() == [False, False, True]

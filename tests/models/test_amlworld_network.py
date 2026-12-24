import numpy as np
import pytest
import torch

from muleit.models import amlworld_inputs as inputs
from muleit.models.amlworld_graph import Graph
from muleit.models.amlworld_network import (
    BATCH,
    NORMAL_PER_LAUNDERING,
    Details,
    Network,
    average_loss,
    learn,
    score,
    shuffled,
)
from muleit.models.amlworld_timing import one_pass

A, B, C, D, E = range(5)


def payments(minutes, sender, receiver, amounts=None) -> inputs.Payments:
    minutes, sender, receiver = map(np.asarray, (minutes, sender, receiver))
    size = len(minutes)
    own = {name: np.zeros(size, np.int64) for name in inputs.OWN}
    paid = np.full(size, 10.0) if amounts is None else np.asarray(amounts, float)
    own["amount_paid"] = own["amount_received"] = paid
    return inputs.Payments(own, sender, receiver, minutes, minutes // 1440 + 1, np.arange(size))


def random_payments(seed: int, size: int = 2000, accounts: int = 60) -> inputs.Payments:
    rng = np.random.default_rng(seed)
    ends = rng.integers(0, accounts, (2, size))
    return payments(np.sort(rng.integers(0, 900, size)), *ends, rng.lognormal(4, 1, size))


def build(found: inputs.Payments, training: int | None = None) -> tuple[Details, Network]:
    details = Details(Graph(found), slice(0, training or len(found.minutes)))
    degrees = details.calibrate([np.arange(len(found.minutes))[-BATCH:]])
    torch.manual_seed(0)
    return details, Network(20, degrees)


def scores(details: Details, network: Network, scored) -> np.ndarray:
    return score(network, details.batch(np.atleast_1d(scored)))


def test_later_and_same_minute_payments_do_not_change_a_score() -> None:
    before = random_payments(1)
    cut = 1500
    details, network = build(before, training=1000)
    later = np.flatnonzero(before.minutes >= before.minutes[cut])
    later = later[later != cut]
    rng = np.random.default_rng(2)
    sender, receiver = before.sender.copy(), before.receiver.copy()
    amounts = before.own["amount_paid"].copy()
    sender[later], receiver[later] = rng.integers(0, 60, (2, len(later)))
    amounts[later] *= 50
    after = Details(Graph(payments(before.minutes, sender, receiver, amounts)), slice(0, 1000))
    after.gap_scale = details.gap_scale
    assert scores(details, network, cut) == pytest.approx(scores(after, network, cut), abs=1e-6)


@pytest.mark.parametrize(
    ("changed", "why"),
    [
        (0, "money into C, who paid A: two steps, in"),
        (1, "money out of C: two steps, out"),
        (2, "money into A: one step, in"),
        (3, "money out of B: one step, out"),
        (4, "the payment itself"),
    ],
)
def test_the_score_uses_every_link_it_should(changed: int, why: str) -> None:
    rows = ([1, 2, 3, 4, 9], [D, C, C, B, A], [C, E, A, E, B])
    amounts = [10.0, 20.0, 30.0, 40.0, 50.0]
    details, network = build(payments(*rows, amounts))
    other = Details(Graph(payments(*rows, amounts)), slice(0, 5))
    other.gap_scale = details.gap_scale
    other.numbers[changed, 0] += 1
    assert abs(scores(details, network, 4) - scores(other, network, 4))[0] > 1e-6, why


def test_account_numbers_are_never_an_input() -> None:
    found = random_payments(3)
    details, network = build(found)
    new = np.random.default_rng(4).permutation(60)
    renamed = payments(
        found.minutes, new[found.sender], new[found.receiver], found.own["amount_paid"]
    )
    other = Details(Graph(renamed), slice(0, 2000))
    other.gap_scale = details.gap_scale
    chosen = np.arange(1500, 1600)
    np.testing.assert_allclose(
        scores(details, network, chosen), scores(other, network, chosen), atol=1e-5
    )


def test_a_score_does_not_depend_on_what_it_is_scored_with() -> None:
    details, network = build(random_payments(5))
    chosen = np.arange(1500, 1540)
    alone = np.concatenate([scores(details, network, one) for one in chosen])
    np.testing.assert_allclose(scores(details, network, chosen), alone, atol=1e-5)


def test_a_first_payment_with_no_history_gets_a_score() -> None:
    details, network = build(random_payments(6))
    assert np.isfinite(scores(details, network, 0)).all()


def test_scales_come_from_training_payments_only() -> None:
    found = random_payments(7)
    amounts = found.own["amount_paid"].copy()
    amounts[1000:] *= 1000
    other = payments(found.minutes, found.sender, found.receiver, amounts)
    first, second = (Details(Graph(each), slice(0, 1000)) for each in (found, other))
    torch.testing.assert_close(first.numbers[:1000], second.numbers[:1000])


def test_a_pass_uses_every_payment_once() -> None:
    seen = np.concatenate(list(shuffled(np.arange(3000), np.random.default_rng(1))))
    assert sorted(seen.tolist()) == list(range(3000))


def test_the_loss_is_averaged_by_total_weight() -> None:
    found, labels = torch.tensor([0.3, -1.0, 2.0]), torch.tensor([1, 0, 0])
    weight = torch.tensor([7.0, 11.0, 11.0])
    each = torch.nn.functional.binary_cross_entropy_with_logits(
        found, labels.float(), reduction="none"
    )
    expected = (7 * each[0] + 11 * each[1] + 11 * each[2]) / 29
    assert float(average_loss(found, labels, weight)) == pytest.approx(float(expected))
    assert float(average_loss(found, labels, weight * 50)) == pytest.approx(float(expected))


def test_a_pass_has_the_size_the_plan_fixed() -> None:
    # Every laundering payment in training, and 100 normal ones for each.
    assert one_pass(2530, NORMAL_PER_LAUNDERING) == 255_530


def every_link_every_layer(network: Network, batch) -> torch.Tensor:
    """The published calculation in full, without skipping results that are never read."""
    x = network.accounts(torch.stack([torch.ones_like(batch.is_ego), batch.is_ego], 1).float())
    about = {name: network.embed[name](found) for name, found in batch.links.items()}
    payment = network.embed["in"](batch.scored)
    ends = batch.scored.source, batch.scored.target
    for layer in (0, 1):
        told = [
            conv(x, torch.stack([batch.links[way].source, batch.links[way].target]), about[way])
            for way, conv in network.convs[layer].items()
        ]
        x = (x + network.norms[layer](sum(told) / 2).relu()) / 2
        seen = torch.cat([x[ends[0]], x[ends[1]], payment], 1)
        payment = payment + network.updates[layer]["in"](seen) / 2
        if layer == 0:
            for way, found in batch.links.items():
                seen = torch.cat([x[found.source], x[found.target], about[way]], 1)
                about[way] = about[way] + network.updates[0][way](seen) / 2
    return network.read(torch.cat([x[ends[0]].relu(), x[ends[1]].relu(), payment], 1)).squeeze(1)


def test_skipping_unread_links_changes_no_score() -> None:
    details, network = build(random_payments(9))
    batch = details.batch(np.arange(1400, 1500))
    fast = score(network, batch)
    with torch.no_grad():
        slow = every_link_every_layer(network, batch).numpy()
    np.testing.assert_allclose(fast, slow, atol=1e-5)
    assert fast.std() > 1e-4


def test_the_network_can_learn_a_pattern_only_links_show() -> None:
    # The label is "the receiver paid the sender earlier": a loop, invisible in one payment.
    rng = np.random.default_rng(8)
    sender, receiver = rng.integers(0, 300, (2, 3000))
    for n in np.flatnonzero(rng.random(3000) < 0.3):
        if n > 50:
            earlier = rng.integers(max(0, n - 600), n - 20)
            sender[n], receiver[n] = receiver[earlier], sender[earlier]
    minutes = np.arange(3000)
    seen: set[tuple[int, int]] = set()
    labels = np.zeros(3000, np.int64)
    for n, pair in enumerate(zip(sender.tolist(), receiver.tolist(), strict=True)):
        labels[n] = pair[::-1] in seen
        seen.add(pair)
    details, network = build(payments(minutes, sender, receiver), training=2000)
    optimiser = torch.optim.Adam(network.parameters(), lr=0.005)
    for _ in range(12):
        for scored in np.array_split(rng.permutation(2000), 10):
            known = torch.from_numpy(labels[scored])
            learn(network, details.batch(scored), known, torch.ones(len(scored)), optimiser)
    held = np.arange(2000, 3000)
    result, dirty = scores(details, network, held), labels[held] == 1
    higher = (result[dirty][:, None] > result[~dirty][None]).mean()
    assert higher > 0.75, higher  # 0.5 is guessing

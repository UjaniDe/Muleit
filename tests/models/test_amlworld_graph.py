"""Every test here goes through pyg-lib's real sampler."""

import numpy as np
import pytest

from muleit.models import amlworld_inputs as inputs
from muleit.models.amlworld_graph import FIRST, IN, OUT, SECOND, Graph, port_numbers

A, B, C, D, E, F = range(6)


def payments(*rows: tuple[int, int, int], amounts: list[float] | None = None) -> inputs.Payments:
    """Rows are (minute, sender, receiver), already in time order."""
    minutes, sender, receiver = (np.array(column) for column in zip(*rows, strict=True))
    size = len(rows)
    own = {name: np.zeros(size, np.int64) for name in inputs.OWN}
    own["amount_paid"] = own["amount_received"] = np.array(amounts or [10.0] * size)
    return inputs.Payments(own, sender, receiver, minutes, minutes // 1440 + 1, np.arange(size))


def random_payments(seed: int, size: int = 3000, accounts: int = 40) -> inputs.Payments:
    rng = np.random.default_rng(seed)
    minutes = np.sort(rng.integers(0, 600, size))  # about five payments a minute
    ends = rng.integers(0, accounts, (size, 2))
    return payments(*zip(minutes.tolist(), *ends.T.tolist(), strict=True))


def seen(graph: Graph, scored: int) -> dict[str, list[int]]:
    found = graph.sample(np.array([scored]))
    return {way: sorted(found.edges[way].payment.tolist()) for way in (IN, OUT)}


def every(graph: Graph, scored: int) -> set[int]:
    return {number for numbers in seen(graph, scored).values() for number in numbers}


def test_the_sampler_keeps_equal_times_unless_shifted() -> None:
    graph = Graph(payments((5, C, A), (7, D, A), (7, A, B)))
    scored = np.array([2])
    minute = graph.minutes[scored]
    unshifted = graph.draw(scored, minute).edge[IN].tolist()
    shifted = graph.draw(scored, minute - 1).edge[IN].tolist()
    assert 1 in unshifted  # D paid A in the same minute as the payment being scored
    assert shifted == [0]


def test_no_same_minute_payment_one_step_away() -> None:
    graph = Graph(payments((5, C, A), (5, B, D), (7, D, A), (7, A, E), (7, F, B), (7, A, B)))
    assert every(graph, 5) == {0, 1}


def test_no_same_minute_payment_two_steps_away() -> None:
    #                       C>A earlier, then D>C and C>E in the scored payment's own minute
    graph = Graph(payments((3, F, C), (5, C, A), (7, D, C), (7, C, E), (7, A, B)))
    assert every(graph, 4) == {0, 1}


def test_the_second_step_is_reached_in_both_directions() -> None:
    graph = Graph(payments((1, D, C), (2, C, E), (3, C, A), (9, A, B)))
    found = seen(graph, 3)
    assert 0 in found[IN]  # money that reached C, who paid A
    assert 1 in found[OUT]  # money C sent elsewhere


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_sampled_payment_is_strictly_earlier(seed: int) -> None:
    graph = Graph(random_payments(seed))
    scored = np.arange(2000, 3000)
    found = graph.sample(scored)
    for way in (IN, OUT):
        edges = found.edges[way]
        times = graph.minutes[edges.payment.numpy()]
        limit = graph.minutes[scored][found.scored_by[edges.target].numpy()]
        assert len(times) > 1000
        assert np.all(times < limit)


def test_a_payment_is_never_its_own_neighbour() -> None:
    # The same payment twice in one minute, then a loop back through both accounts.
    graph = Graph(payments((1, B, A), (7, A, B), (7, A, B), (8, B, A), (8, A, B)))
    assert every(graph, 1) == {0}
    assert every(graph, 2) == {0}
    assert 4 not in every(graph, 4)
    busy = Graph(random_payments(4))
    for scored in range(2900, 3000):
        assert scored not in every(busy, scored)


def test_changing_a_later_payment_changes_no_sample() -> None:
    before = random_payments(5)
    cut = 2000
    minute = before.minutes[cut]
    later = before.minutes > minute
    rng = np.random.default_rng(9)
    sender, receiver = before.sender.copy(), before.receiver.copy()
    sender[later], receiver[later] = rng.integers(0, 40, (2, later.sum()))
    rows = zip(before.minutes.tolist(), sender.tolist(), receiver.tolist(), strict=True)
    first, second = Graph(before), Graph(payments(*rows))
    for scored in range(cut - 100, cut + 1):
        assert seen(first, scored) == seen(second, scored)
    np.testing.assert_array_equal(first.ports[: cut + 1], second.ports[: cut + 1])


def test_the_sampler_takes_the_most_recent_payments() -> None:
    size = 3 * FIRST
    graph = Graph(payments(*[(n, C, A) for n in range(size)], (size + 5, A, B)))
    from_a = seen(graph, size)[IN]
    assert from_a == list(range(size - FIRST, size))


def test_the_second_step_is_limited_and_recent_too() -> None:
    size = 3 * SECOND
    rows = [(n, D, C) for n in range(size)]
    graph = Graph(payments(*rows, (size, C, A), (size + 5, A, B)))
    assert seen(graph, size + 1)[IN] == [*range(size - SECOND, size), size]


def test_an_account_reached_from_both_ends_is_one_node() -> None:
    # C paid A and was paid by B, so A > B closes a loop through C.
    graph = Graph(payments((1, C, A), (2, B, C), (5, A, B)))
    found = graph.sample(np.array([2]))
    assert sorted(found.account.tolist()) == [A, B, C]
    assert found.is_ego.tolist() == [account in (A, B) for account in found.account.tolist()]
    for way in (IN, OUT):
        numbers = found.edges[way].payment.tolist()
        assert len(numbers) == len(set(numbers)), "a payment was kept twice"


def test_payments_scored_together_do_not_mix() -> None:
    graph = Graph(random_payments(6))
    together = graph.sample(np.array([2500, 2600, 2999]))
    for place, scored in enumerate([2500, 2600, 2999]):
        for way, expected in seen(graph, scored).items():
            edges = together.edges[way]
            mine = together.scored_by[edges.target] == place
            assert sorted(edges.payment[mine].tolist()) == expected
            assert np.all((together.scored_by[edges.source] == place)[mine].numpy())


def test_sampled_links_join_the_right_accounts() -> None:
    graph = Graph(random_payments(7))
    found = graph.sample(np.arange(2500, 2600))
    for way, source, target in ((IN, "sender", "receiver"), (OUT, "receiver", "sender")):
        edges = found.edges[way]
        ends = {name: getattr(graph.payments, name)[edges.payment] for name in (source, target)}
        np.testing.assert_array_equal(found.account[edges.source], ends[source])
        np.testing.assert_array_equal(found.account[edges.target], ends[target])


def test_a_sample_is_the_same_every_time() -> None:
    first, second = (Graph(random_payments(8)).sample(np.arange(2000, 2100)) for _ in range(2))
    assert first.account.tolist() == second.account.tolist()
    assert first.edges[IN].payment.tolist() == second.edges[IN].payment.tolist()


def test_a_leak_would_stop_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = Graph(payments((5, C, A), (7, D, A), (7, A, B)))
    real = graph.draw
    monkeypatch.setattr(graph, "draw", lambda scored, _: real(scored, graph.minutes[scored]))
    with pytest.raises(RuntimeError, match="earlier"):
        graph.sample(np.array([2]))


def test_port_numbers_by_hand() -> None:
    rows = payments((1, C, A), (2, D, A), (2, E, A), (3, C, A), (4, F, A), (4, C, B))
    senders, receivers = port_numbers(rows).T
    # A's payers in order: C is 1, D and E tie on 2, F is 4 because three came before.
    assert senders.tolist() == [1, 2, 2, 1, 4, 1]
    # C's payees: A is 1, B is 2.
    assert receivers.tolist() == [1, 1, 1, 1, 1, 2]

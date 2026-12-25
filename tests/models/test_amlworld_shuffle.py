import numpy as np
import pytest

from muleit.models import amlworld_inputs as inputs
from muleit.models import amlworld_shuffle as shuffle
from muleit.models.amlworld_graph import IN, OUT, Graph

ACCOUNTS = 60


@pytest.fixture(scope="module")
def real() -> inputs.Payments:
    rng = np.random.default_rng(1)
    size = 6000
    own = {name: rng.integers(0, 2, size) for name in inputs.OWN}
    own["amount_paid"], own["amount_received"] = rng.lognormal(4, 1, (2, size))
    own["payment_type"] = rng.integers(0, len(inputs.TYPES), size)
    minutes = np.sort(rng.integers(0, 2 * inputs.DAY, size))
    # A few busy accounts, so swaps often make an account pay itself.
    sender, receiver = (rng.random((2, size)) ** 3 * ACCOUNTS).astype(np.int64)
    return inputs.Payments(
        own, sender, receiver, minutes, minutes // 1440 + 1, rng.permutation(size)
    )


@pytest.fixture(scope="module")
def false(real: inputs.Payments) -> inputs.Payments:
    return shuffle.with_false_links(real, 1)[0]


def test_every_account_sends_and_receives_as_many_payments(
    real: inputs.Payments, false: inputs.Payments
) -> None:
    for end in ("sender", "receiver"):
        before, after = (np.bincount(getattr(p, end), minlength=ACCOUNTS) for p in (real, false))
        np.testing.assert_array_equal(before, after)


def test_receivers_only_move_within_their_hour_and_payment_type(
    real: inputs.Payments, false: inputs.Payments
) -> None:
    group = real.minutes // 60 * 10 + real.own["payment_type"]
    order = [np.lexsort((p.receiver, group)) for p in (real, false)]
    np.testing.assert_array_equal(real.receiver[order[0]], false.receiver[order[1]])


def test_everything_but_the_receiver_stays_the_same(real: inputs.Payments) -> None:
    kept = {name: values.copy() for name, values in vars(real).items() if name != "own"}
    own = {name: values.copy() for name, values in real.own.items()}
    false, _ = shuffle.with_false_links(real, 1)
    for name in ("sender", "minutes", "day", "kept"):  # `kept` is what joins payments to labels
        np.testing.assert_array_equal(getattr(false, name), kept[name])
    for name, values in own.items():
        np.testing.assert_array_equal(false.own[name], values)
    np.testing.assert_array_equal(real.receiver, kept["receiver"])  # the real links are untouched


def test_payments_to_oneself_are_left_alone_and_none_are_added(
    real: inputs.Payments, false: inputs.Payments
) -> None:
    before, after = (p.sender == p.receiver for p in (real, false))
    assert before.sum() > 100
    np.testing.assert_array_equal(before, after)


def test_a_group_that_cannot_be_repaired_goes_back_to_its_real_links(
    real: inputs.Payments, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shuffle, "PICKS", 0)
    false, report = shuffle.with_false_links(real, 1)
    assert 0 < report["groups_put_back"] < report["groups"]
    np.testing.assert_array_equal(real.sender == real.receiver, false.sender == false.receiver)
    np.testing.assert_array_equal(
        np.bincount(real.receiver, minlength=ACCOUNTS),
        np.bincount(false.receiver, minlength=ACCOUNTS),
    )


def test_each_seed_has_its_own_shuffle_and_can_be_repeated(real: inputs.Payments) -> None:
    found = [shuffle.with_false_links(real, seed)[0].receiver for seed in (1, 2, 3, 4, 5)]
    np.testing.assert_array_equal(found[0], shuffle.with_false_links(real, 1)[0].receiver)
    for first in range(5):
        for second in range(first):
            assert (found[first] != found[second]).mean() > 0.5


def test_the_report_counts_what_changed(real: inputs.Payments) -> None:
    false, report = shuffle.with_false_links(real, 1)
    moved = real.sender != real.receiver
    changed = real.receiver != false.receiver
    assert report["share_changed_without_payments_to_oneself"] == changed[moved].mean() > 0.8
    pairs = set(zip(real.sender.tolist(), real.receiver.tolist(), strict=True))
    new = [pair not in pairs for pair in zip(real.sender, false.receiver, strict=True)]
    assert report["share_whose_pair_never_really_happened"] == np.mean(np.array(new)[moved])


def test_port_numbers_are_rebuilt_from_the_false_links(
    real: inputs.Payments, false: inputs.Payments
) -> None:
    met: dict[tuple[int, int], int] = {}
    ends = list(zip(false.sender.tolist(), false.receiver.tolist(), strict=True))
    for pair, minute in zip(ends, false.minutes.tolist(), strict=True):
        met.setdefault(pair, minute)
    graph = Graph(false)
    for place in range(0, len(ends), 37):
        sender, receiver = ends[place]
        first = met[sender, receiver]
        payers = sum(r == receiver and minute < first for (_, r), minute in met.items())
        payees = sum(s == sender and minute < first for (s, _), minute in met.items())
        assert graph.ports[place].tolist() == [1 + payers, 1 + payees]
    assert (graph.ports != Graph(real).ports).any(axis=1).mean() > 0.5


def test_ego_ids_and_sampled_links_come_from_the_false_links(
    real: inputs.Payments, false: inputs.Payments
) -> None:
    scored = np.flatnonzero(real.receiver != false.receiver)[-200:]
    sample = Graph(false).sample(scored)
    for place, payment in enumerate(scored):
        marked = sample.account[sample.is_ego & (sample.scored_by == place)]
        assert set(marked.tolist()) == {false.sender[payment], false.receiver[payment]}
    np.testing.assert_array_equal(sample.account[sample.receiver], false.receiver[scored])
    for way, (source, target) in {IN: ("sender", "receiver"), OUT: ("receiver", "sender")}.items():
        edges = sample.edges[way]
        assert len(edges.payment) > 1000
        for end, name in ((edges.source, source), (edges.target, target)):
            np.testing.assert_array_equal(sample.account[end], getattr(false, name)[edges.payment])

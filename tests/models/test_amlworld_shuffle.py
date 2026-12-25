from dataclasses import replace

import numpy as np
import pytest

from muleit.models import amlworld_inputs as inputs
from muleit.models import amlworld_shuffle as shuffle
from muleit.models.amlworld_graph import IN, OUT, Graph

ACCOUNTS = 300


@pytest.fixture(scope="module")
def real() -> inputs.Payments:
    """600 pairs or so, most paying more than once, with a few busy accounts."""
    rng = np.random.default_rng(1)
    pairs = (rng.random((2, 700)) ** 2 * ACCOUNTS).astype(np.int64)
    chosen = np.repeat(np.arange(700), rng.integers(1, 6, 700))
    chosen = rng.permutation(chosen)
    size = len(chosen)
    own = {name: rng.integers(0, 2, size) for name in inputs.OWN}
    own["amount_paid"], own["amount_received"] = rng.lognormal(4, 1, (2, size))
    own["payment_type"] = chosen % 2
    minutes = np.sort(rng.integers(0, 3 * inputs.DAY, size))
    return inputs.Payments(
        own, *pairs[:, chosen], minutes, minutes // inputs.DAY + 1, rng.permutation(size)
    )


@pytest.fixture(scope="module")
def false(real: inputs.Payments) -> inputs.Payments:
    return shuffle.with_false_links(real, 1)[0]


def ends(payments: inputs.Payments) -> list[tuple[int, int]]:
    return list(zip(payments.sender.tolist(), payments.receiver.tolist(), strict=True))


def test_repeat_payments_stay_together_and_pairs_are_never_merged(
    real: inputs.Payments, false: inputs.Payments
) -> None:
    joined = set(zip(ends(real), ends(false), strict=True))
    assert len(joined) == len(set(ends(real))) == len(set(ends(false))) > 500


def test_every_account_keeps_its_payments_and_its_number_of_partners(
    real: inputs.Payments, false: inputs.Payments
) -> None:
    for end in ("sender", "receiver"):
        before, after = (np.bincount(getattr(p, end), minlength=ACCOUNTS) for p in (real, false))
        np.testing.assert_array_equal(before, after)
        before, after = (
            np.bincount([pair[end == "receiver"] for pair in set(ends(p))], minlength=ACCOUNTS)
            for p in (real, false)
        )
        np.testing.assert_array_equal(before, after)


def test_pairs_only_swap_with_the_same_payment_count_and_main_type(
    real: inputs.Payments, false: inputs.Payments
) -> None:
    def kinds(payments: inputs.Payments) -> list[tuple]:
        found: dict[tuple[int, int], list[int]] = {}
        for pair, kind in zip(ends(payments), payments.own["payment_type"], strict=True):
            found.setdefault(pair, []).append(int(kind))
        return sorted((r, len(k), max(set(k), key=k.count)) for (s, r), k in found.items())

    assert kinds(real) == kinds(false)


def test_pairs_swap_with_others_that_started_at_a_similar_time() -> None:
    size = 4000  # every pair pays once, a minute apart
    own = {name: np.zeros(size, np.int64) for name in inputs.OWN}
    minutes, accounts = np.arange(size), np.arange(size)
    payments = inputs.Payments(own, accounts, accounts + size, minutes, minutes * 0, accounts)
    moved = np.abs(shuffle.with_false_links(payments, 1)[0].receiver - size - minutes)
    assert np.median(moved) <= 2 * shuffle.NEAR
    assert moved.max() < size / 10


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
    assert before.sum() > 5
    np.testing.assert_array_equal(before, after)


def test_a_pair_that_finds_no_partner_keeps_its_real_receiver(
    real: inputs.Payments, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shuffle, "PICKS", 0)
    false, report = shuffle.with_false_links(real, 1)
    np.testing.assert_array_equal(false.receiver, real.receiver)
    assert report["pairs_left_real"] == report["pairs"]
    assert report["share_changed"] == report["share_false"] == 0


def test_each_seed_has_its_own_shuffle_and_can_be_repeated(real: inputs.Payments) -> None:
    found = [shuffle.with_false_links(real, seed)[0].receiver for seed in (1, 2, 3)]
    np.testing.assert_array_equal(found[0], shuffle.with_false_links(real, 1)[0].receiver)
    for first, second in ((0, 1), (0, 2), (1, 2)):
        assert (found[first] != found[second]).mean() > 0.5


def test_the_report_counts_what_changed(real: inputs.Payments) -> None:
    false, report = shuffle.with_false_links(real, 1)
    moving = real.sender != real.receiver
    pairs = set(ends(real))
    new = np.array([pair not in pairs for pair in ends(false)])
    assert report["share_false"] == new[moving].mean() > 0.9
    assert report["share_changed"] == (real.receiver != false.receiver)[moving].mean()
    assert report["pairs_merged"] == report["new_payments_to_oneself"] == 0
    assert report["accounts_receiving_a_different_number"] == 0


@pytest.fixture(scope="module")
def early(real: inputs.Payments) -> int:
    return int(np.searchsorted(real.minutes, 2 * inputs.DAY))


def cut(payments: inputs.Payments, stop: int) -> inputs.Payments:
    own = {name: values[:stop] for name, values in payments.own.items()}
    rest = {name: values[:stop] for name, values in vars(payments).items() if name != "own"}
    return inputs.Payments(own, **rest)


def test_adding_later_days_does_not_change_the_earlier_shuffle(
    real: inputs.Payments, early: int
) -> None:
    alone, _ = shuffle.with_false_links(cut(real, early), 1)
    longer, _ = shuffle.with_false_links(real, 1, already=early)
    np.testing.assert_array_equal(longer.receiver[:early], alone.receiver)
    # Pairs already met keep the same false receiver on the later days.
    met = dict(zip(ends(cut(real, early)), alone.receiver.tolist(), strict=True))
    again = [place for place in range(early, len(real.sender)) if ends(real)[place] in met]
    assert len(again) > 100
    assert [met[ends(real)[p]] for p in again] == longer.receiver[again].tolist()


def test_later_pairs_are_shuffled_too_without_merging(real: inputs.Payments, early: int) -> None:
    longer, report = shuffle.with_false_links(real, 1, already=early)
    joined = set(zip(ends(real), ends(longer), strict=True))
    assert report["pairs_merged"] == report["new_payments_to_oneself"] == 0
    assert len(joined) == len(set(ends(real)))
    known = set(ends(cut(real, early)))
    new = [p for p in range(early, len(real.sender)) if ends(real)[p] not in known]
    assert len(new) > 20
    assert (longer.receiver[new] != real.receiver[new]).mean() > 0.5


def test_a_new_real_pair_that_an_earlier_swap_already_made_must_move() -> None:
    size = 40
    own = {name: np.zeros(size, np.int64) for name in inputs.OWN}
    sender, receiver = np.arange(size), np.arange(size) + size
    payments = inputs.Payments(
        own, sender, receiver, np.arange(size), np.zeros(size, np.int64), np.arange(size)
    )
    first, _ = shuffle.with_false_links(payments, 1)
    both = replace(
        payments,
        own={name: np.zeros(2 * size, np.int64) for name in inputs.OWN},
        sender=np.concatenate([sender, sender]),
        receiver=np.concatenate([receiver, first.receiver]),  # now really paid
        minutes=np.arange(2 * size),
        day=np.repeat([0, 1], size),
        kept=np.arange(2 * size),
    )
    _, report = shuffle.with_false_links(both, 1, already=size)
    assert report["pairs_merged"] == 0


def test_port_numbers_are_rebuilt_from_the_false_links(
    real: inputs.Payments, false: inputs.Payments
) -> None:
    met: dict[tuple[int, int], int] = {}
    for pair, minute in zip(ends(false), false.minutes.tolist(), strict=True):
        met.setdefault(pair, minute)
    graph = Graph(false)
    for place in range(0, len(false.sender), 17):
        sender, receiver = ends(false)[place]
        first = met[sender, receiver]
        payers = sum(r == receiver and minute < first for (_, r), minute in met.items())
        payees = sum(s == sender and minute < first for (s, _), minute in met.items())
        assert graph.ports[place].tolist() == [1 + payers, 1 + payees]
    assert (graph.ports != Graph(real).ports).any(axis=1).mean() > 0.3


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

from itertools import permutations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from muleit.sim.events import (
    Deposit,
    EventQueue,
    FailTransfer,
    PlaceHold,
    ReleaseHold,
    SettleTransfer,
    StartTransfer,
    Withdraw,
    replay,
)

OPENINGS = {"a": 1_000, "b": 0}


def state(result):
    ledger = result.ledger
    accounts = [(ledger.balance(name), ledger.held(name)) for name in OPENINGS]
    return accounts, ledger.totals(), result.refused


def drain(queue):
    return [queue.pop().event_id for _ in range(len(queue))]


def test_equal_times_go_settlement_then_hold_then_transfer_then_id():
    # IDs run against the phases, so sorting by ID alone would fail.
    events = [
        Deposit(5, "z1", "a", 1),
        FailTransfer(5, "z2", "t0"),
        SettleTransfer(5, "z3", "t0"),
        PlaceHold(5, "m1", "h1", "a", 1),
        ReleaseHold(5, "m2", "h1", 1),
        StartTransfer(5, "a1", "t1", "a", "b", 1),
        Withdraw(5, "a2", "a", 1),
    ]
    queue = EventQueue()
    for event in reversed(events):
        queue.push(event)
    queue.push(Withdraw(4, "zz", "a", 1))
    assert drain(queue) == ["zz", "z1", "z2", "z3", "m1", "m2", "a1", "a2"]


def test_e01_same_transaction_twice_counts_once():
    pay = StartTransfer(1, "e1", "t1", "a", "b", 300)
    settle = SettleTransfer(2, "e2", "t1")
    once = replay(OPENINGS, [pay, settle])
    twice = replay(OPENINGS, [pay, settle, settle, pay])
    assert once.ledger.balance("b") == 300
    assert state(twice) == state(once)


def test_e01_repeat_after_it_was_processed_is_ignored():
    queue = EventQueue()
    event = Deposit(1, "e1", "a", 100)
    assert queue.push(event) is True
    queue.pop()
    assert queue.push(event) is False
    assert len(queue) == 0


def test_e01_same_transfer_under_two_event_ids_moves_money_once():
    result = replay(
        OPENINGS,
        [
            StartTransfer(1, "from-bank-a", "t1", "a", "b", 300),
            StartTransfer(1, "from-bank-b", "t1", "a", "b", 300),
        ],
    )
    assert result.ledger.balance("a") == 700
    assert result.refused == ("from-bank-b",)


def test_event_id_with_different_details_is_refused():
    queue = EventQueue()
    queue.push(Deposit(1, "e1", "a", 100))
    with pytest.raises(ValueError):
        queue.push(Deposit(1, "e1", "a", 200))
    assert len(queue) == 1


def test_e02_any_arrival_order_matches_the_in_order_result():
    in_order = [
        Deposit(1, "e1", "a", 500),
        StartTransfer(2, "e2", "t1", "a", "b", 1_500),  # needs the deposit
        SettleTransfer(3, "e3", "t1"),
        Withdraw(4, "e4", "b", 1_200),  # needs the settlement
        PlaceHold(5, "e5", "h1", "b", 1_000),
    ]
    expected = replay(OPENINGS, in_order)
    assert expected.refused == ()
    assert expected.ledger.held("b") == 300
    for arrival in permutations(in_order):
        assert state(replay(OPENINGS, arrival)) == state(expected)


def test_e02_live_queue_refuses_an_event_from_the_past():
    queue = EventQueue()
    queue.push(Withdraw(5, "e1", "a", 1))
    queue.pop()
    for late in [Deposit(4, "e2", "a", 1), PlaceHold(5, "e3", "h1", "a", 1)]:
        with pytest.raises(ValueError):
            queue.push(late)
    assert queue.push(Withdraw(5, "e4", "a", 1)) is True


@pytest.mark.parametrize("hold_arrives_first", [True, False])
def test_e03_hold_and_withdrawal_at_the_same_instant(hold_arrives_first):
    # The withdrawal has the lower ID, so only the phase puts the hold first.
    events = [PlaceHold(5, "z", "h1", "a", 700), Withdraw(5, "a", "a", 1_000)]
    result = replay(OPENINGS, events if hold_arrives_first else events[::-1])
    assert result.refused == ("a",)
    assert (result.ledger.balance("a"), result.ledger.held("a")) == (1_000, 700)


@pytest.mark.parametrize("time", [1.0, "1", True])
def test_time_must_be_a_whole_number(time):
    with pytest.raises(TypeError):
        Deposit(time, "e1", "a", 1)


names = st.sampled_from(sorted(OPENINGS))
amounts = st.integers(1, 1_500)
refs = st.sampled_from(["x", "y", "z"])
# Few distinct times, so ties are common.
times = st.integers(0, 4)


@st.composite
def event_lists(draw):
    kinds = [
        (Deposit, names, amounts),
        (Withdraw, names, amounts),
        (StartTransfer, refs, names, names, amounts),
        (SettleTransfer, refs),
        (FailTransfer, refs),
        (PlaceHold, refs, names, amounts),
        (ReleaseHold, refs, amounts),
    ]
    events = []
    for number in range(draw(st.integers(0, 15))):
        kind, *fields = draw(st.sampled_from(kinds))
        events.append(kind(draw(times), f"e{number}", *(draw(field) for field in fields)))
    return events


@given(data=st.data(), events=event_lists())
def test_replay_is_repeatable_in_any_order_with_repeats(data, events):
    expected = state(replay(OPENINGS, events))
    assert state(replay(OPENINGS, events)) == expected
    repeats = data.draw(st.lists(st.sampled_from(events))) if events else []
    arrival = data.draw(st.permutations(events + repeats))
    assert state(replay(OPENINGS, arrival)) == expected


def test_the_queue_says_when_the_next_event_is() -> None:
    queue = EventQueue()
    assert queue.next_time is None
    queue.push(Deposit(9, "late", "a", 1))
    queue.push(Deposit(4, "early", "a", 1))
    assert queue.next_time == 4
    assert queue.pop().time == 4

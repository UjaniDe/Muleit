import numpy as np
import pytest

from muleit.eval.early_answer import Mix, Played, answer_for, best_mix, quick_answer
from muleit.eval.early_replay import record, replay
from muleit.sim.criminals import TUNING_TACTICS, Tactic
from muleit.sim.settings import load

SETTINGS = load()
# Seeds that no part of the plan uses.
SEEDS = range(57_000, 57_004)


@pytest.fixture(scope="module")
def cases():
    return [record((seed, tactic), SETTINGS, 14) for tactic in TUNING_TACTICS for seed in SEEDS]


def nothing(case) -> np.ndarray:
    return np.zeros(len(case.innocent), dtype=bool)


def test_stopping_nothing_saves_nothing(cases) -> None:
    assert all(replay(case, nothing(case)) == (0, 0) for case in cases)


def test_stopping_the_scam_itself_saves_everything(cases) -> None:
    for case in cases:
        [scam] = [s.row for s in case.steps if s.name == "scam" and s.row >= 0]
        stopped = nothing(case)
        stopped[scam] = True
        assert replay(case, stopped) == (case.stolen_paise, 1)


def test_no_rupee_is_saved_twice(cases) -> None:
    some = 0
    for case in cases:
        stopped = nothing(case)
        rows = [s.row for s in case.steps if s.row >= 0 and s.name != "scam"]
        stopped[rows] = True
        saved, alerts = replay(case, stopped)
        assert 0 <= saved <= case.stolen_paise
        some += alerts > 0
        one_by_one = [replay(case, np.arange(len(stopped)) == row)[0] for row in rows[:5]]
        assert all(one <= saved for one in one_by_one)
    assert some > 6


def test_one_stopped_payment_saves_the_stolen_part_that_the_truth_gives(cases) -> None:
    checked = 0
    for case in cases:
        for step in case.steps:
            if step.row >= 0 and step.name != "scam" and checked < 300:
                saved, _ = replay(case, np.arange(len(case.innocent)) == step.row)
                assert saved / step.amount == pytest.approx(case.stolen_share[step.row], abs=1e-6)
                checked += 1
    assert checked > 50


def test_stopping_innocent_payments_saves_nothing(cases) -> None:
    assert all(replay(case, case.innocent) == (0, 0) for case in cases)


def test_innocent_payments_are_counted_for_seven_days_in_every_case(cases) -> None:
    counts = [int(case.innocent.sum()) for case in cases]
    assert max(counts) < 1.5 * min(counts)


def test_only_payments_with_stolen_money_can_count_as_saved(cases) -> None:
    assert all(case.stolen_share[case.innocent].max() < 1 for case in cases)
    assert all((case.stolen_share[~case.innocent] > 0).all() for case in cases)


def test_a_mix_uses_the_whole_budget() -> None:
    mix = best_mix(np.array([0.2, 0.6]), np.array([2.0, 10.0]), 5)
    assert (mix.first, mix.second) == (0, 1)
    assert mix.weight * 2 + (1 - mix.weight) * 10 == pytest.approx(5)
    assert mix.saved == pytest.approx(0.35)


def test_a_mix_may_use_stopping_nothing() -> None:
    mix = best_mix(np.array([0.6]), np.array([10.0]), 5)
    assert mix == Mix(-1, 0, 0.5, 0.3)


def test_a_mixed_player_is_the_average_of_its_coin_flip() -> None:
    played = Played(np.array([[0.6]]), np.array([[2]]), np.array([[10]]), np.array([1000]))
    mixed = played.mixed(Mix(-1, 0, 0.5, 0.3))
    assert (mixed.saved[0, 0], mixed.alerts[0, 0], mixed.harm()[0]) == (0.3, 1, 5)


@pytest.mark.parametrize(
    ("gap", "interval", "stopped", "harm", "close", "answer"),
    [
        (0.06, (0.02, 0.1), 0.3, (5.0, 5.1), False, "yes"),
        (0.06, (-0.01, 0.1), 0.3, (5.0, 5.1), False, "unclear"),
        (0.06, (0.02, 0.1), 0.3, (5.0, 5.6), False, "unclear"),
        (0.06, (0.02, 0.1), 0.3, (4.0, 5.0), False, "unclear"),
        (0.06, (0.02, 0.1), 0.3, (5.0, 5.1), True, "unclear"),
        (0.04, (0.02, 0.1), 0.3, (5.0, 5.1), False, "no"),
        (0.06, (0.02, 0.1), 0.09, (5.0, 5.1), False, "no"),
    ],
)
def test_the_answer_follows_the_plan(gap, interval, stopped, harm, close, answer) -> None:
    assert answer_for(gap, interval, stopped, harm, close)[0] == answer


def test_the_whole_thing_runs_on_a_few_unused_cases() -> None:
    def names(first: int):
        return {
            t: [(first + 10 * n + i, t) for i in range(4)] for n, t in enumerate(TUNING_TACTICS)
        }

    parts = {"training": names(57_100), "tuning": names(57_200), "answer": names(57_300)}

    def run(work, *lists, chunksize=1):
        return map(work, *lists)

    result = quick_answer(parts, SETTINGS, 14, run)
    assert result["answer"] in ("yes", "no", "unclear")
    assert len(result["each_case"]) == 12
    assert set(result["by_left_out_tactic"]) == {t.value for t in TUNING_TACTICS}
    assert Tactic.SHOP.value not in str(result["chosen"])
    assert result["gap"] == pytest.approx(
        np.mean([row["model"] - row["best_rule"] for row in result["each_case"]]), abs=1e-3
    )

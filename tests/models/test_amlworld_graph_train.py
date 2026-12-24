from pathlib import Path

import numpy as np
import pytest
import torch

from muleit.models import amlworld_graph_train as train
from muleit.models import amlworld_inputs as inputs
from muleit.models import amlworld_simple as simple
from muleit.models.amlworld_graph import Graph
from muleit.models.amlworld_network import Details

SETTING = {"width": 20, "rate": 0.002}


@pytest.fixture(scope="module")
def problem() -> train.Problem:
    size, known = 1500, 1000
    rng = np.random.default_rng(1)
    minutes = np.sort(rng.integers(0, 1400, size))
    own = {name: np.zeros(size, np.int64) for name in inputs.OWN}
    own["amount_paid"] = own["amount_received"] = rng.lognormal(4, 1, size)
    ends = rng.integers(0, 300, (2, size))
    payments = inputs.Payments(own, *ends, minutes, np.ones(size, int), np.arange(size))
    labels = (rng.random(size) < 0.05).astype(np.int64)
    details = Details(Graph(payments), slice(0, known))
    degrees = details.calibrate([np.arange(known)])
    held = np.arange(known, size)
    return train.Problem(
        details, degrees, labels, slice(0, known), held, np.ones(len(held)), 5, batch=64
    )


def stop_after(batches: int):
    left = [batches]

    def before_each() -> None:
        if left[0] == 0:
            raise train.Paused
        left[0] -= 1

    return before_each


def same(first, second) -> bool:
    if isinstance(first, torch.Tensor):
        return torch.equal(first, second)
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(same(first[k], second[k]) for k in first)
    if isinstance(first, list):
        return len(first) == len(second) and all(map(same, first, second))
    return first == second


def state(folder: Path) -> dict:
    found = torch.load(folder / "state.pt", weights_only=True)
    for one in found["progress"]["history"]:
        del one["seconds"]
    return found


# Each pass is 5 batches of learning and 8 of scoring: stops fall in the first pass, in the middle
# of learning, during scoring, and more than once.
@pytest.mark.parametrize("stops", [[2], [16], [22], [14, 3, 20]])
def test_a_stopped_and_resumed_run_matches_an_uninterrupted_one(
    problem: train.Problem, tmp_path: Path, stops: list[int]
) -> None:
    network, progress = train.fit(problem, SETTING, 1, tmp_path / "whole", passes=4)
    for batches in stops:
        with pytest.raises(train.Paused):
            train.fit(problem, SETTING, 1, tmp_path / "parts", stop_after(batches), passes=4)
        torch.manual_seed(999)  # a new process would not have the old random state
    resumed, after = train.fit(problem, SETTING, 1, tmp_path / "parts", passes=4)
    assert progress["passes"] == after["passes"] >= 3
    assert same(state(tmp_path / "whole"), state(tmp_path / "parts"))
    assert same(network.state_dict(), resumed.state_dict())


def test_the_early_stopping_count_survives_a_pause(
    problem: train.Problem, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = iter([0.5, 0.4, 0.3, 0.2, 0.9])
    monkeypatch.setattr(train.Problem, "stopping_score", lambda *_: next(found))
    train.fit(problem, SETTING, 1, tmp_path, passes=2)  # stands in for a pause after pass 2
    _, progress = train.fit(problem, SETTING, 1, tmp_path, passes=20)
    assert (progress["passes"], progress["best_pass"], progress["best"]) == (4, 1, 0.5)
    assert not progress["reached_the_limit_while_still_improving"]


def test_the_best_pass_is_kept_not_the_last(
    problem: train.Problem, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = iter([0.5, 0.4, 0.3, 0.2])
    monkeypatch.setattr(train.Problem, "stopping_score", lambda *_: next(found))
    network, _ = train.fit(problem, SETTING, 1, tmp_path)
    saved = state(tmp_path)
    assert same(network.state_dict(), saved["best_model"])
    assert not same(saved["network"], saved["best_model"])


def test_reaching_the_limit_while_improving_is_reported(
    problem: train.Problem, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    found = iter([0.1, 0.2, 0.3])
    monkeypatch.setattr(train.Problem, "stopping_score", lambda *_: next(found))
    _, progress = train.fit(problem, SETTING, 1, tmp_path, passes=3)
    assert progress["reached_the_limit_while_still_improving"]


def test_each_pass_has_all_laundering_and_fresh_normal_payments(problem: train.Problem) -> None:
    rng = np.random.default_rng(3)
    dirty = set(np.flatnonzero(problem.labels[problem.training] == 1).tolist())
    drawn = []
    for _ in range(2):
        parts = list(problem.one_pass(rng))
        numbers = np.concatenate([scored for scored, _ in parts])
        weight = torch.cat([w for _, w in parts]).numpy()
        normal = set(numbers.tolist()) - dirty
        assert dirty <= set(numbers.tolist())
        assert len(numbers) == len(set(numbers.tolist())) == 6 * len(dirty)
        # Normal payments add up to all 1,000 minus the laundering ones, and laundering counts 7.
        assert weight[problem.labels[numbers] == 0].sum() == pytest.approx(1000 - len(dirty))
        assert set(weight[problem.labels[numbers] == 1]) == {7.0}
        drawn.append(normal)
    assert drawn[0] != drawn[1]


def test_the_stopping_sample_is_always_the_same() -> None:
    days = np.repeat([6, 7, 8], 1000)
    labels = (np.arange(3000) % 50 == 0).astype(np.int64)
    empty = np.empty(3000, int)
    payments = inputs.Payments({}, empty, empty, days * 1440, days, empty)
    data = simple.Data(np.empty((3000, 0)), labels, payments)
    first, second = simple.stopping_sample(data), simple.stopping_sample(data)
    np.testing.assert_array_equal(first[0], second[0])
    assert first[0].min() >= 1000  # validation days only
    assert first[1].sum() == 2000


def test_another_settings_progress_is_refused(problem: train.Problem, tmp_path: Path) -> None:
    train.fit(problem, SETTING, 1, tmp_path, passes=1)
    with pytest.raises(RuntimeError, match="another"):
        train.fit(problem, SETTING, 2, tmp_path, passes=1)

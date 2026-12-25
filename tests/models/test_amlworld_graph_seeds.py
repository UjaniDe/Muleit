import json
from pathlib import Path

import numpy as np
import pytest

from muleit.models import amlworld_graph_seeds as seeds
from muleit.models import amlworld_graph_train as train
from muleit.models import amlworld_inputs as inputs
from muleit.models import amlworld_simple as simple

SETTING = {"width": 40, "rate": 0.002}
SIZE = 400


@pytest.fixture(scope="module")
def payments() -> inputs.Payments:
    rng = np.random.default_rng(1)
    own = {name: np.zeros(SIZE, np.int64) for name in inputs.OWN}
    own["amount_paid"] = own["amount_received"] = rng.lognormal(4, 1, SIZE)
    ends = rng.integers(0, 50, (2, SIZE))
    day = np.repeat([6, 7], SIZE // 2)
    return inputs.Payments(own, *ends, np.arange(SIZE), day, np.arange(SIZE))


@pytest.fixture(scope="module")
def labels() -> np.ndarray:
    return (np.random.default_rng(2).random(SIZE) < 0.1).astype(np.int64)


def fake_training(monkeypatch: pytest.MonkeyPatch, stop_at: int | None = None) -> list:
    """Records what each job was given instead of training."""
    done = []
    monkeypatch.setattr(train, "prepare", lambda found, labels: (found, None))

    def one(problem, data, setting, seed, place, before_each):
        if len(done) == stop_at:
            raise train.Paused
        done.append((setting, seed, problem.receiver))
        place.mkdir(parents=True)
        (place / "done.json").write_text(json.dumps({"pr_auc": seed / 10}))

    monkeypatch.setattr(train, "train_and_score", one)
    return done


def test_each_shuffle_trains_on_its_own_false_links(
    payments: inputs.Payments, labels: np.ndarray, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = fake_training(monkeypatch)
    results = seeds.train_shuffles(payments, labels, SETTING, tmp_path, train.nothing)
    assert [seed for _, seed, _ in done] == [one["seed"] for one in results] == [1, 2, 3]
    assert all(setting == SETTING | {"links": "shuffled"} for setting, _, _ in done)
    false = {receiver.tobytes() for _, _, receiver in done}
    assert len(false | {payments.receiver.tobytes()}) == 4


@pytest.mark.parametrize("stop_at", [0, 2])
def test_resuming_skips_finished_runs_and_keeps_the_same_false_links(
    payments: inputs.Payments,
    labels: np.ndarray,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop_at: int,
) -> None:
    whole = fake_training(monkeypatch)
    seeds.train_shuffles(payments, labels, SETTING, tmp_path / "whole", train.nothing)
    first = fake_training(monkeypatch, stop_at)
    with pytest.raises(train.Paused):
        seeds.train_shuffles(payments, labels, SETTING, tmp_path / "parts", train.nothing)
    second = fake_training(monkeypatch)
    seeds.train_shuffles(payments, labels, SETTING, tmp_path / "parts", train.nothing)
    assert len(first) == stop_at
    for one, other in zip(whole, first + second, strict=True):
        assert one[:2] == other[:2]
        np.testing.assert_array_equal(one[2], other[2])


def test_the_limits_decide_whether_training_may_start() -> None:
    timing = {"accounts_per_batch": 100, "learning_seconds": 1.0, "scoring_seconds": 0.5}
    good = timing | {
        "share_false": 0.95,
        "pairs_merged": 0,
        "new_payments_to_oneself": 0,
        "written_to_swap_gb": 0.1,
        "accounts_per_batch": 200,
    }
    a_run = {"passes": 10, "history": [{"seconds": 720}] * 10, "final_scoring_seconds": 0}
    found = seeds.judge(timing, [good] * 3, [a_run])
    assert found["passes_all"]
    # Same speed as real links, so three runs of the two hours the real one took.
    assert found["forecast_hours"] == pytest.approx(6, abs=0.1)
    for name, bad, check in (
        ("accounts_per_batch", 201, "accounts"),
        ("share_false", 0.89, "false_links"),
        ("pairs_merged", 1, "no_merged_pairs_or_new_payments_to_oneself"),
        ("written_to_swap_gb", 1.1, "swapping"),
        ("learning_seconds", 30.0, "forecast"),
    ):
        checks = seeds.judge(timing, [good, good, good | {name: bad}], [a_run])["checks"]
        assert [name for name, passed in checks.items() if not passed] == [check]


def test_the_comparison_pairs_the_right_models(
    payments: inputs.Payments, labels: np.ndarray
) -> None:
    data = simple.Data(np.empty((SIZE, 0)), labels, payments)
    truth = labels[data.held]
    noise = np.random.default_rng(3).random((5, len(truth)))
    scores = {
        seeds.NETWORK: list(truth + 0.0 * noise),  # perfect
        seeds.CONTROL: list(noise),  # guessing
        simple.LINKED: list(truth + 1.5 * noise),  # in between
    }
    found = seeds.compare(scores, data, draws=200)
    means = {name: one["value"] for name, one in found["pr_auc"].items()}
    assert means[seeds.NETWORK] == 1
    for name, other in (
        ("network_minus_trees", simple.LINKED),
        ("real_minus_shuffled", seeds.CONTROL),
    ):
        gap = found[name]
        assert gap["difference"] == pytest.approx(1 - means[other])
        assert 0 < gap["low"] <= gap["difference"] <= gap["high"]
    assert found["real_minus_shuffled"]["difference"] > found["network_minus_trees"]["difference"]


def test_without_a_control_only_the_trees_are_compared(
    payments: inputs.Payments, labels: np.ndarray
) -> None:
    data = simple.Data(np.empty((SIZE, 0)), labels, payments)
    noise = np.random.default_rng(3).random((5, SIZE - data.held.start))
    scores = {seeds.NETWORK: list(noise), simple.LINKED: list(noise)}
    found = seeds.compare(scores, data, draws=20)
    assert found["network_minus_trees"]["difference"] == 0
    assert "real_minus_shuffled" not in found


def write_real_results(models: Path, data: simple.Data) -> dict:
    folder = models / "graph-seeds"
    rng, truth = np.random.default_rng(4), data.labels[data.held]
    scores = [rng.random(len(truth)).astype(np.float32) for _ in range(5)]
    chosen = SETTING | {"pr_auc": simple.pr_auc(scores[0], truth)}
    places = [models / "graph-tuning/width-40-rate-0.002"]
    places += [folder / f"real-seed-{seed}" for seed in (2, 3, 4, 5)]
    for place, found in zip(places, scores, strict=True):
        place.mkdir(parents=True)
        np.save(place / "validation-scores.npy", found)
        (place / "done.json").write_text(json.dumps({"pr_auc": simple.pr_auc(found, truth)}))
    (folder / "begun.json").write_text(json.dumps({"run": {"run_id": "training"}, "code": ""}))
    (models / seeds.TREES_RUN).mkdir()
    np.savez(
        models / seeds.TREES_RUN / "validation-scores.npz",
        place=data.payments.kept[data.held],
        **{simple.LINKED: np.array(scores)},
    )
    return {"tried": [chosen], "chosen": SETTING}


def test_real_results_are_read_back_and_checked(
    payments: inputs.Payments, labels: np.ndarray, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = simple.Data(np.empty((SIZE, 0)), labels, payments)
    monkeypatch.setattr(
        seeds, "compare", lambda scores, data: {name: len(scores) for name in scores}
    )
    tuning = write_real_results(tmp_path, data)
    found = seeds.real_results(tmp_path, tuning, data)
    assert [one["seed"] for one in found["seeds"]] == [1, 2, 3, 4, 5]
    assert found["trained_in"] == {"run_id": "training"}
    np.save(
        tmp_path / "graph-seeds/real-seed-3/validation-scores.npy", np.zeros(SIZE - data.held.start)
    )
    with pytest.raises(RuntimeError, match="Seed 3"):
        seeds.real_results(tmp_path, tuning, data)


def test_changed_code_cannot_resume_a_run(tmp_path: Path) -> None:
    run = train.begin(tmp_path, "amlworld-graph-seeds", "one")
    assert train.begin(tmp_path, "amlworld-graph-seeds", "one") == run
    with pytest.raises(RuntimeError, match="changed"):
        train.begin(tmp_path, "amlworld-graph-seeds", "two")


def test_the_chosen_run_is_the_one_tuning_picked() -> None:
    tried = [{"width": w, "rate": r, "pr_auc": w * r} for w in (20, 40) for r in (0.001, 0.002)]
    assert seeds.chosen_run({"tried": tried, "chosen": SETTING}) == tried[3]

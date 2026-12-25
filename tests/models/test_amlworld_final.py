import json
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch

from muleit.data import amlworld
from muleit.eval import amlworld_split as split
from muleit.models import amlworld_final as final
from muleit.models import amlworld_graph_seeds as seeds
from muleit.models import amlworld_graph_train as train
from muleit.models import amlworld_inputs as inputs
from muleit.models import amlworld_simple as simple
from muleit.models.amlworld_network import Network

SETTING = {"width": 20, "rate": 0.002}
ACCOUNTS = 80
SEED = train.DATA_SEED


@pytest.fixture(scope="module")
def derived(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Ten made-up days, split and locked by the real code."""
    folder = tmp_path_factory.mktemp("final")
    rng = np.random.default_rng(1)
    lines = []
    for _ in range(9000):
        day, hour, minute = rng.integers(1, 11), rng.integers(0, 24), rng.integers(0, 60)
        one, other = (rng.random(2) ** 2 * (ACCOUNTS + 5 * day)).astype(int)
        kind = "ACH" if rng.random() < 0.7 else "Cheque"
        lines.append(
            f"2022/09/{day:02} {hour:02}:{minute:02},{one % 7},A{one},{other % 7},A{other},"
            f"{rng.lognormal(4, 1):.2f},Euro,{rng.lognormal(4, 1):.2f},Euro,{kind},"
            f"{int(rng.random() < 0.05)}\n"
        )
    (folder / "raw.csv").write_text(amlworld.HEADER + "\n" + "".join(lines))
    split.prepare(folder / "raw.csv", folder / "derived", folder / "lock.json")
    return folder / "derived"


@pytest.fixture(scope="module")
def known(derived: Path) -> tuple[inputs.Payments, np.ndarray]:
    return train.load(derived)


def joined(derived: Path, known: tuple) -> tuple[inputs.Payments, np.ndarray]:
    return final.with_later_days(derived, known[0], final.KNOWN, "test", SEED)


def names_of(derived: Path, sets: list[str], kept: np.ndarray) -> list[tuple[str, str]]:
    rows = [row for name in sets for row in split.payments(derived, name).to_pylist()]
    return [
        tuple(f"{rows[k][f'{end}_bank']}|{rows[k][f'{end}_account']}" for end in ("from", "to"))
        for k in kept
    ]


def test_adding_later_days_leaves_the_known_payments_as_they_were(
    derived: Path, known: tuple
) -> None:
    longer, _ = joined(derived, known)
    size = len(known[0].sender)
    for name in ("sender", "receiver", "minutes", "day", "kept"):
        np.testing.assert_array_equal(getattr(longer, name)[:size], getattr(known[0], name))
    for name in inputs.OWN:
        np.testing.assert_array_equal(longer.own[name][:size], known[0].own[name])
    assert (np.diff(longer.minutes) >= 0).all()
    np.testing.assert_array_equal(longer.minutes // inputs.DAY + 1, longer.day)


def test_an_account_keeps_its_number_on_later_days(derived: Path, known: tuple) -> None:
    longer, _ = joined(derived, known)
    names = names_of(derived, ["train", "validation", "test"], longer.kept)
    number_of: dict[str, int] = {}
    for pair, *numbers in zip(names, longer.sender, longer.receiver, strict=True):
        for name, number in zip(pair, numbers, strict=True):
            assert number_of.setdefault(name, int(number)) == number
    assert len(set(number_of.values())) == len(number_of)
    size = len(known[0].sender)
    assert max(longer.sender[size:]) > max(known[0].sender.max(), known[0].receiver.max())


def test_places_join_later_payments_to_their_labels(derived: Path, known: tuple) -> None:
    longer, places = joined(derived, known)
    amounts = split.payments(derived, "test")["amount_paid"].to_numpy().astype(float)
    np.testing.assert_array_equal(
        longer.own["amount_paid"][len(known[0].sender) :], amounts[places]
    )


@pytest.fixture(scope="module")
def frozen(
    derived: Path, known: tuple, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, dict]:
    """Tiny real trees and untrained networks, with their validation scores."""
    payments, labels = known
    folder = tmp_path_factory.mktemp("frozen")
    data = simple.load(derived, SEED)
    trees = [
        simple.LinkedTrees(data, data.training, {"max_depth": 3, "eta": 0.3}, seed)
        for seed in seeds.SEEDS
    ]
    joblib.dump(trees, folder / final.TREES_FILE)
    scores: dict[str, list] = {seeds.NETWORK: [], seeds.CONTROL: []}
    held = np.arange(data.held.start, data.held.stop)
    for kind, seed in final.NETWORKS:
        problem = final.problem_for(kind, seed, payments, labels, payments)
        torch.manual_seed(seed)
        network = Network(SETTING["width"], problem.degrees)
        torch.save(network.state_dict(), folder / final.model_file(kind, seed))
        name = seeds.NETWORK if kind == seeds.REAL else seeds.CONTROL
        scores[name].append(problem.scores(network, held, train.nothing))
    scores[simple.LINKED] = [model.score(data.values[data.held]) for model in trees]
    np.savez(folder / "validation-scores.npz", **{n: np.array(s) for n, s in scores.items()})
    files = {path.name: final.digest(path) for path in folder.iterdir()}
    truth = labels[data.held]
    thresholds = {n: [final.best_threshold(s, truth) for s in each] for n, each in scores.items()}
    return folder, {"setting": SETTING, "files": files, "thresholds": thresholds}


def test_the_whole_test_runs_on_days_no_model_has_seen(
    derived: Path, known: tuple, frozen: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(final, "GUARD_BATCHES", 1)
    longer, places = joined(derived, known)
    size = len(known[0].sender)
    changed = final.score_all(tmp_path, *frozen, *known, longer, size, train.nothing)
    # Later days must not change a score already given. That covers all 13 models.
    assert len(changed) == 13
    assert max(changed.values()) < 1e-5
    opened = np.random.default_rng(2).random(len(places)) < 0.1  # stands in for locked labels
    labels = np.concatenate([known[1], opened.astype(np.int64)])
    data = final.Scored(np.empty((len(labels), 0)), labels, longer, size)
    scores = final.saved_scores(tmp_path)
    assert [len(s) for each in scores.values() for s in each] == [len(places)] * 13
    found = final.report(scores, data, frozen[1]["thresholds"])
    assert set(found["by_day"][seeds.NETWORK]) >= {"9 September", "10 September"}
    assert len(found["in_words"]) == 2
    json.dumps(found)


def test_finished_scores_are_kept_after_a_pause(
    known: tuple, frozen: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(final, "GUARD_BATCHES", 1)
    start = int(np.searchsorted(known[0].day, 6, side="right"))
    calls = []

    def stop_later() -> None:
        calls.append(1)
        if len(calls) > 8:
            raise train.Paused

    with pytest.raises(train.Paused):
        final.score_all(tmp_path, *frozen, *known, known[0], start, stop_later)
    done = {path.name for path in tmp_path.glob(f"{seeds.NETWORK}-*.npy")}
    assert 0 < len(done) < 5
    final.score_all(tmp_path, *frozen, *known, known[0], start, train.nothing)
    with np.load(frozen[0] / "validation-scores.npz") as before:
        for name, found in final.saved_scores(tmp_path).items():
            np.testing.assert_allclose(np.array(found), before[name], atol=1e-5)


def test_a_changed_model_file_is_refused(frozen: tuple, tmp_path: Path) -> None:
    files = frozen[1]["files"] | {final.TREES_FILE: "0" * 64}
    with pytest.raises(RuntimeError, match="changed"):
        final.check_frozen(frozen[0], files)


def test_a_model_that_no_longer_repeats_its_scores_stops_the_test(
    known: tuple, frozen: tuple, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(final, "GUARD_BATCHES", 1)
    monkeypatch.setattr(final, "tree_scores", lambda *_: [np.full(len(known[0].sender), 9.0)])
    start = int(np.searchsorted(known[0].day, 6, side="right"))
    with pytest.raises(RuntimeError, match="no longer"):
        final.score_all(tmp_path, *frozen, *known, known[0], start, train.nothing)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [(0.01, 0.05, "better than"), (-0.01, 0.05, "could not show"), (-0.05, -0.01, "worse than")],
)
def test_the_sentence_follows_the_interval(low: float, high: float, expected: str) -> None:
    gap = {"difference": (low + high) / 2, "low": low, "high": high}
    first, second = final.in_words({"network_minus_trees": gap, "real_minus_shuffled": gap})
    assert expected in first
    assert ("It used which accounts" in second) == (low > 0)
    if high < 0:
        assert "lower by 0.030 (0.010 to 0.050)" in first


def test_the_threshold_gives_the_best_f1() -> None:
    rng = np.random.default_rng(1)
    labels = (rng.random(300) < 0.2).astype(np.int64)
    scores = labels + rng.normal(0, 0.8, 300)
    best = max(final.f1(scores, labels, one) for one in scores)
    assert final.f1(scores, labels, final.best_threshold(scores, labels)) == pytest.approx(best)

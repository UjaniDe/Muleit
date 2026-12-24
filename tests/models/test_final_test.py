from dataclasses import asdict, replace

import numpy as np
import pytest

from muleit.models import boosted, final_test
from muleit.models.dataset import VERSIONS
from muleit.models.logistic import Logistic
from muleit.models.rules import Rules
from tests.models.test_baselines import bank

TINY = {"max_depth": 2, "min_child_weight": 1}


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    folder = tmp_path_factory.mktemp("models")
    rows = bank(1)
    logistic = Logistic.fit([rows], "log", 10.0)
    for version in VERSIONS:
        name = final_test.slug(version)
        (folder / f"{name}-logistic.pickle").write_bytes(final_test.pickle.dumps(logistic))
        for seed in final_test.SEEDS:
            boosted.train([rows], TINY, 10, seed).save_model(folder / f"{name}-seed-{seed}.ubj")
    record = {
        "files": {path.name: final_test.digest(path) for path in folder.iterdir()},
        "rules": {v: asdict(Rules.fit([rows], 30, (0.9, 0.99), 1)) for v in VERSIONS},
        "calibration": {v: {"slope": 1.0, "shift": 0.0} for v in VERSIONS},
    }
    return folder, record


def test_frozen_models_give_the_same_scores_as_the_originals(frozen):
    rows = bank(2)
    scores = final_test.Frozen.load(*frozen, "all rows").scores(rows)
    train = bank(1)
    assert (scores["rules"] == Rules.fit([train], 30, (0.9, 0.99), 1).score(rows)).all()
    assert np.allclose(
        scores["logistic regression"], Logistic.fit([train], "log", 10.0).score(rows)
    )
    each = [scores[f"trees seed {seed}"] for seed in final_test.SEEDS]
    assert np.allclose(scores["trees"], np.mean(each, axis=0))
    assert not np.allclose(each[0], each[1])


def test_a_changed_model_is_refused(frozen, tmp_path):
    folder, record = frozen
    files = record["files"] | {"all-rows-seed-1.ubj": "0" * 64}
    with pytest.raises(ValueError, match="all-rows-seed-1.ubj has changed"):
        final_test.Frozen.load(folder, record | {"files": files}, "all rows")


def test_the_test_set_stays_shut_without_approval(tmp_path):
    plan, runs = tmp_path / "plan.md", tmp_path / "runs"
    runs.mkdir()
    with pytest.raises(ValueError, match="not approved"):
        final_test.check_may_open(plan, runs, False)
    plan.write_text("Status: waiting\nWrite `Status: approved` to approve this.\n")
    with pytest.raises(ValueError, match="not approved"):
        final_test.check_may_open(plan, runs, False)
    plan.write_text("# Plan\n\nStatus: approved\n")
    final_test.check_may_open(plan, runs, False)
    with pytest.raises(ValueError, match="Commit"):
        final_test.check_may_open(plan, runs, True)
    (runs / "final-test-1.json").write_text("{}")
    with pytest.raises(ValueError, match="already has a result"):
        final_test.check_may_open(plan, runs, False)


@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [
        (0.001, 0.1, "clearly better"),
        (0.0, 0.1, "not shown to be different"),
        (-0.1, 0.1, "not shown to be different"),
        (-0.1, -0.001, "clearly worse"),
    ],
)
def test_a_win_needs_the_whole_interval_above_zero(low, high, expected):
    assert final_test.verdict({"low": low, "high": high}) == expected


def test_labels_are_handed_over_last_and_scores_are_saved_first(frozen, tmp_path, monkeypatch):
    """If anything breaks before the labels are needed, the test set must still be shut."""
    steps = []
    rows = replace(bank(3, count=600), late={})
    monkeypatch.setattr(final_test, "last_file_accounts", lambda _: set())
    monkeypatch.setattr(final_test, "load_labelled", lambda _: [])
    monkeypatch.setattr(final_test.rbih, "all_transactions", lambda _: ["a", "b"])
    monkeypatch.setattr(
        final_test.features,
        "build",
        lambda used, days, *_: steps.append(f"build from {len(used)} up to {days[0]}"),
    )
    monkeypatch.setattr(final_test, "rows_for", lambda *_: rows)
    monkeypatch.setattr(final_test, "DRAWS", 5)

    class Stop(Exception):
        pass

    def stop(*_):
        steps.append("work out results")
        raise Stop

    monkeypatch.setattr(final_test, "ProcessPoolExecutor", stop)
    with pytest.raises(Stop):
        final_test.run_models(
            tmp_path,
            rows.day,
            final_test.GAP,
            tmp_path,
            frozen,
            lambda: steps.append("open") or None,
        )
    assert steps == [
        "build from 2 up to 2024-12-24",
        "build from 1 up to 2024-12-24",
        "open",
        "work out results",
    ]
    assert len(list(tmp_path.glob("scores-*.parquet"))) == 2


def test_results_cover_everyone_and_outside_the_file(frozen, monkeypatch):
    monkeypatch.setattr(final_test, "DRAWS", 5)
    rows = bank(4)
    model = final_test.Frozen.load(*frozen, "all rows")
    scores = model.scores(rows)
    found = final_test.report(rows, scores, model.calibration(scores["trees"]))
    everyone, outside = (found["models"]["trees"][scope]["mules"] for scope in final_test.SCOPES)
    assert everyone == rows.labels.sum() and outside == rows.labels[~rows.in_file].sum()
    assert len(found["mules_in_top_100_by_seed"]) == 5
    gaps = final_test.differences(rows, scores, "outside the file")
    assert set(gaps) == {f"{a} minus {b}" for a, b in final_test.PAIRS}
    assert all("verdict" in gap for gap in gaps.values())


def test_what_the_gap_changed_is_measured_on_the_same_accounts(frozen, tmp_path):
    rows = bank(5)
    scores = final_test.Frozen.load(*frozen, "all rows").scores(rows)
    worse = scores | {"trees": np.random.default_rng(1).random(len(rows.labels))}
    for folder, found in (("now", worse), ("before", scores)):
        (tmp_path / folder).mkdir()
        for version in VERSIONS:
            path = tmp_path / folder / f"scores-{final_test.slug(version)}.parquet"
            final_test.save_scores(rows, found, path)
    change = final_test.change_from(tmp_path / "now", tmp_path / "before")["all rows"]["everyone"]
    assert change["trees"]["pr_auc"]["high"] < 0
    assert change["rules"]["pr_auc"] == {"difference": 0, "low": 0, "high": 0}

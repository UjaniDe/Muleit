"""Compares rules, logistic regression and boosted trees on validation. Never touches the test set.

    uv run python -m muleit.models.compare_detectors --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived \\
        --trees ~/muleit-data/models/detectors-validation-20261224T102723Z-6a02214

Each model gets eight settings, chosen by cross-validation inside the training accounts. The trees
from the earlier run are loaded, not trained again, so their results stay exactly the same.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import xgboost as xgb
from threadpoolctl import threadpool_limits

from muleit.eval.detection import compare, curve, evaluate
from muleit.eval.runs import save_run, start_run
from muleit.models import boosted, crossval, logistic, rules
from muleit.models.dataset import ARTEFACTS, VERSIONS, Rows, load
from muleit.models.last_file import reveals_file

SEEDS = [1, 2, 3, 4, 5]


def fitted(train: list[Rows], validation: Rows, model, settings: tuple) -> tuple:
    """Choose a setting, then train on every training account."""
    tried = crossval.tune(train, model, settings)
    best = {name: value for name, value in tried[0].items() if name != "score"}
    trained = model.fit(train, **best)
    return trained, trained.score(validation), tried


def run_version(data: Path, derived: Path, trees: Path, threads: int, version: str) -> dict:
    train = load(data, derived, "train", version)
    validation = load(data, derived, "validation", version)[0]
    with threadpool_limits(threads):
        chosen, rule_scores, rules_tried = fitted(train, validation, rules.Rules, rules.SETTINGS)
        _, logistic_scores, logistic_tried = fitted(
            train, validation, logistic.Logistic, logistic.SETTINGS
        )

    def average(models: list[xgb.Booster], rows: Rows) -> np.ndarray:
        return np.mean([model.predict(boosted.matrix(rows)) for model in models], axis=0)

    saved = [xgb.Booster() for _ in SEEDS]
    for seed, model in zip(SEEDS, saved, strict=True):
        model.load_model(trees / f"{version.replace(' ', '-')}-seed-{seed}.ubj")

    fewer, fewer_validation = [r.without(ARTEFACTS) for r in train], validation.without(ARTEFACTS)
    fewer_tried = boosted.tune(fewer, SEEDS[0], threads)
    best = fewer_tried[0]
    setting = {name: best[name] for name in ("max_depth", "min_child_weight")}
    retrained = [boosted.train(fewer, setting, best["rounds"], s, threads) for s in SEEDS]

    scores = {
        "rules": rule_scores,
        "logistic regression": logistic_scores,
        "trees": average(saved, validation),
        "trees without artefact inputs": average(retrained, fewer_validation),
    }
    rng = np.random.default_rng(1)
    outside = validation.only(~validation.in_file)
    pairs = [
        ("logistic regression", "rules"),
        ("trees", "logistic regression"),
        ("trees without artefact inputs", "trees"),
    ]
    return {
        "models": {
            name: evaluate(found, validation)
            | {
                "everyone": curve(found, validation, rng),
                "outside the file": curve(found[~validation.in_file], outside, rng),
            }
            for name, found in scores.items()
        },
        "differences": {
            f"{first} minus {second}": compare(scores[first], scores[second], validation, rng)
            for first, second in pairs
        },
        "rules": {"days": chosen.days, "signs": chosen.levels},
        "inputs_reveal_file": reveals_file(train[-1], validation)["auc"],
        "inputs_without_artefacts_reveal_file": reveals_file(fewer[-1], fewer_validation),
        "tried_on_held_out_training_accounts": {
            "rules": rules_tried,
            "logistic regression": logistic_tried,
            "trees without artefact inputs": fewer_tried,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--trees", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("baselines-validation")
    folders = [p.expanduser() for p in (args.data, args.derived, args.trees)]
    with ProcessPoolExecutor(2) as pool:
        found = pool.map(partial(run_version, *folders, 4), VERSIONS)
        result = dict(zip(VERSIONS, found, strict=True))
    record = {
        "data_source": "RBIH-NFPC-Phase-2",
        "scored_on": "validation",
        "trees_from": args.trees.name,
        "result": result,
    }
    print(save_run(args.runs, run | record))
    return 0


if __name__ == "__main__":
    sys.exit(main())

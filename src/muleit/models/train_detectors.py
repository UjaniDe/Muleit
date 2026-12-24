"""Trains the rules and boosted trees, and scores them on validation. Never touches the test set.

    uv run python -m muleit.models.train_detectors --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived --models ~/muleit-data/models

Settings are chosen inside the training accounts, by scoring each one with models that never saw
it. The rules and the trees get eight settings each. Validation is only used to report.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np

from muleit.eval.detection import compare, evaluate, group_score, probability_check
from muleit.eval.runs import save_run, start_run
from muleit.models import boosted, rules
from muleit.models.boosted import Calibration
from muleit.models.dataset import VERSIONS, load

SEEDS = [1, 2, 3, 4, 5]
# In these two windows one day holds more than 40% of the training flags.
SPIKES = (date(2023, 6, 30), date(2023, 12, 31))


def run_version(data: Path, derived: Path, threads: int, version: str) -> dict:
    """Choose settings, train, calibrate and score one version of the inputs."""
    train = load(data, derived, "train", version)
    validation = load(data, derived, "validation", version)[0]
    last = train[-1]

    tried = [
        {**setting, "score": group_score(rules.Rules.fit(last, **setting).score(last), last)}
        for setting in rules.SETTINGS
    ]
    best = max(tried, key=lambda t: t["score"])
    chosen = rules.Rules.fit(last, best["days"], best["level"])

    trees_tried = []
    for setting in boosted.SETTINGS:
        held_out = boosted.held_out_scores(train, setting, boosted.ROUNDS, SEEDS[:1], threads)
        for rounds, scores in held_out.items():
            trees_tried.append({**setting, "rounds": rounds, "score": group_score(scores, last)})
    top = max(trees_tried, key=lambda t: t["score"])
    setting = {name: top[name] for name in ("max_depth", "min_child_weight")}
    rounds = top["rounds"]

    held_out = boosted.held_out_scores(train, setting, (rounds,), SEEDS[:2], threads)[rounds]
    calibration = Calibration.fit(held_out, last.labels)

    def seeds(parts: list) -> tuple[list, np.ndarray]:
        models = [boosted.train(parts, setting, rounds, seed, threads) for seed in SEEDS]
        return models, np.array([m.predict(boosted.matrix(validation)) for m in models])

    models, each = seeds(train)
    _, without_spikes = seeds([rows for rows in train if rows.day not in SPIKES])
    return {
        "validation": validation,
        "rules": chosen.score(validation),
        "rule_levels": chosen.levels,
        "rules_tried": tried,
        "trees_tried": trees_tried,
        "seeds": each,
        "trees": calibration(each.mean(axis=0)),
        "trees_not_calibrated": each.mean(axis=0),
        "calibration": {"slope": calibration.slope, "shift": calibration.shift},
        "held_out_check": probability_check(calibration(held_out), last),
        "without_spikes": without_spikes,
        "models": [bytes(m.save_raw("ubj")) for m in models],
        "reasons": boosted.reasons(models, validation),
    }


def spread(each: np.ndarray, rows) -> dict:
    """How much the result moves when only the seed changes."""
    results = [evaluate(scores, rows) for scores in each]
    return {
        "mules_in_top_100": [r["strict"]["top_100"]["mules"] for r in results],
        "average_of_both_file_groups": [r["average_of_both_file_groups"] for r in results],
    }


def describe(found: dict, rng: np.random.Generator) -> dict:
    rows = found["validation"]
    alerts = np.argsort(-found["trees"], kind="stable")[:100]
    reasons = [name for place in alerts for name, _ in found["reasons"][place]]
    names, counts = np.unique(reasons, return_counts=True)
    common = sorted(zip(names.tolist(), counts.tolist(), strict=True), key=lambda p: -p[1])
    return {
        "rules": evaluate(found["rules"], rows),
        "trees": evaluate(found["trees"], rows),
        "trees_minus_rules": compare(found["trees"], found["rules"], rows, rng),
        "trees_by_seed": spread(found["seeds"], rows),
        "calibration": found["calibration"],
        "probabilities_before_calibration": probability_check(found["trees_not_calibrated"], rows),
        "probabilities_after_calibration": probability_check(found["trees"], rows),
        "probabilities_on_held_out_training_accounts": found["held_out_check"],
        "without_the_two_spike_periods": evaluate(found["without_spikes"].mean(axis=0), rows),
        "without_the_two_spike_periods_by_seed": spread(found["without_spikes"], rows),
        "all_periods_minus_without_spikes": compare(
            found["trees_not_calibrated"], found["without_spikes"].mean(axis=0), rows, rng
        ),
        "commonest_reasons_in_top_100": dict(common[:10]),
        "rule_levels": found["rule_levels"],
        "rules_tried": found["rules_tried"],
        "trees_tried": found["trees_tried"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("detectors-validation")
    work = partial(run_version, args.data.expanduser(), args.derived.expanduser(), 4)
    # Both versions at once, four threads each, on an eight-core machine.
    with ProcessPoolExecutor(2) as pool:
        found = dict(zip(VERSIONS, pool.map(work, VERSIONS), strict=True))
    rng = np.random.default_rng(1)
    result = {version: describe(parts, rng) for version, parts in found.items()}
    first, second = found.values()
    result["trees_all_rows_minus_without_part_0396"] = compare(
        first["trees"], second["trees"], first["validation"], rng
    )
    record = {"data_source": "RBIH-NFPC-Phase-2", "scored_on": "validation", "result": result}
    path = save_run(args.runs, run | record)
    folder = args.models.expanduser() / run["run_id"]
    folder.mkdir(parents=True)
    for version, parts in found.items():
        for seed, model in zip(SEEDS, parts["models"], strict=True):
            (folder / f"{version.replace(' ', '-')}-seed-{seed}.ubj").write_bytes(model)
    print(json.dumps(json.loads(path.read_text())["result"], indent=1))
    print(run["run_id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

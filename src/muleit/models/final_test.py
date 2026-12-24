"""The final test, and its rehearsal on validation. The plan is docs/final-test-plan.md.

    uv run python -m muleit.models.final_test freeze   --data ... --derived ... --models ...
    uv run python -m muleit.models.final_test rehearse --data ... --derived ... --models ... \\
        --frozen <run ID of freeze>
    uv run python -m muleit.models.final_test open     (the same, plus --reason)

`rehearse` and `open` run the same code on different accounts. `open` refuses unless the plan says
it is approved, everything is committed and no final result exists yet.
"""

import argparse
import hashlib
import json
import pickle
import sys
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xgboost as xgb
from threadpoolctl import threadpool_limits

from muleit.data import rbih
from muleit.eval.detection import compare, curve, evaluate, probability_check
from muleit.eval.runs import save_run, start_run
from muleit.eval.snapshots import TEST, VALIDATION, Examples, load_labelled
from muleit.eval.splits import development_examples, open_test
from muleit.models import boosted, features
from muleit.models.boosted import Calibration
from muleit.models.dataset import VERSIONS, Rows, last_file_accounts, load, rows_for
from muleit.models.logistic import Logistic
from muleit.models.rules import Rules

# Payments are complete up to this day and fade out after it: cutoff-check-20261224T140029Z-58be458.
CUTOFF = date(2025, 6, 23)
GAP = TEST.day - CUTOFF
PLAN = Path("docs/final-test-plan.md")
APPROVED = "Status: approved"
# Where the frozen choices were made. Nothing is chosen again here.
TREES_FROM = "detectors-validation-20261224T102723Z-6a02214"
SETTINGS_FROM = "baselines-validation-20261224T103854Z-2c5bb2b"
SEEDS = [1, 2, 3, 4, 5]
DRAWS = 2_000
PAIRS = [("trees", "logistic regression"), ("trees", "rules"), ("logistic regression", "rules")]
SCOPES = ("everyone", "outside the file")


def result_of(runs: Path, run_id: str) -> dict:
    return json.loads((runs / f"{run_id}.json").read_text())["result"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slug(version: str) -> str:
    return version.replace(" ", "-")


def freeze(data: Path, derived: Path, models: Path, runs: Path, folder: Path) -> dict:
    """Save all three models as they are, with a hash of every file.

    The trees were saved when they were trained. The other two weren't, so they are fitted again on
    the same rows with the settings already chosen. The rehearsal checks that nothing changed.
    """
    folder.mkdir(parents=True)
    chosen, trained = result_of(runs, SETTINGS_FROM), result_of(runs, TREES_FROM)
    frozen: dict = {"files": {}, "rules": {}, "calibration": {}, "logistic regression": {}}
    for version in VERSIONS:
        tried = chosen[version]["tried_on_held_out_training_accounts"]
        rows = load(data, derived, "train", version)
        best = {
            model: {name: value for name, value in tried[model][0].items() if name != "score"}
            for model in ("rules", "logistic regression")
        }
        frozen["rules"][version] = asdict(Rules.fit(rows, **best["rules"]))
        frozen["logistic regression"][version] = best["logistic regression"]
        frozen["calibration"][version] = trained[version]["calibration"]
        with threadpool_limits(4):
            logistic = Logistic.fit(rows, **best["logistic regression"])
        (folder / f"{slug(version)}-logistic.pickle").write_bytes(pickle.dumps(logistic))
        for seed in SEEDS:
            name = f"{slug(version)}-seed-{seed}.ubj"
            (folder / name).write_bytes((models / TREES_FROM / name).read_bytes())
    frozen["files"] = {path.name: digest(path) for path in sorted(folder.iterdir())}
    return frozen


@dataclass(frozen=True)
class Frozen:
    rules: Rules
    logistic: Logistic
    trees: list[xgb.Booster]
    calibration: Calibration

    @classmethod
    def load(cls, folder: Path, record: dict, version: str) -> "Frozen":
        """Every file is checked against its hash before it is read."""
        for name, expected in record["files"].items():
            if digest(folder / name) != expected:
                raise ValueError(f"{name} has changed since the models were frozen")
        trees = []
        for seed in SEEDS:
            trees.append(xgb.Booster())
            trees[-1].load_model(folder / f"{slug(version)}-seed-{seed}.ubj")
        return cls(
            Rules(**record["rules"][version]),
            pickle.loads((folder / f"{slug(version)}-logistic.pickle").read_bytes()),
            trees,
            Calibration(**record["calibration"][version]),
        )

    def scores(self, rows: Rows) -> dict[str, np.ndarray]:
        each = [model.predict(boosted.matrix(rows)) for model in self.trees]
        return {
            "rules": self.rules.score(rows),
            "logistic regression": self.logistic.score(rows),
            "trees": np.mean(each, axis=0),
            **{f"trees seed {seed}": found for seed, found in zip(SEEDS, each, strict=True)},
        }


def check_may_open(plan: Path, runs: Path, uncommitted: bool) -> None:
    if not plan.exists() or APPROVED not in plan.read_text().splitlines():
        raise ValueError(f"{plan} is not approved")
    if uncommitted:
        raise ValueError("Commit everything first, so the result can be traced to its code")
    if list(runs.glob("final-test-*.json")):
        raise ValueError("The final test already has a result")


def verdict(difference: dict) -> str:
    """Decided before opening: a win needs the whole 95% interval to be above zero."""
    if difference["low"] > 0:
        return "clearly better"
    return "clearly worse" if difference["high"] < 0 else "not shown to be different"


def report(rows: Rows, scores: dict[str, np.ndarray], probabilities: np.ndarray) -> dict:
    """Results for one version of the inputs, except the differences, which take longest."""
    rng = np.random.default_rng(1)
    outside = ~rows.in_file
    models = {
        name: evaluate(scores[name], rows)
        | {
            "everyone": curve(scores[name], rows, rng),
            "outside the file": curve(scores[name][outside], rows.only(outside), rng),
        }
        for name in ("rules", "logistic regression", "trees")
    }
    by_seed = [evaluate(scores[f"trees seed {seed}"], rows) for seed in SEEDS]
    return {
        "models": models,
        "mules_in_top_100_by_seed": [found["strict"]["top_100"]["mules"] for found in by_seed],
        "probabilities": probability_check(probabilities, rows),
        "accounts_quiet_for_180_days": int((rows.column("transactions_180d") == 0).sum()),
    }


def differences(rows: Rows, scores: dict[str, np.ndarray], scope: str) -> dict:
    chosen = ~rows.in_file if scope == "outside the file" else np.ones(len(rows.labels), bool)
    rng, part = np.random.default_rng(1), rows.only(chosen)
    found = {}
    for first, second in PAIRS:
        result = compare(scores[first][chosen], scores[second][chosen], part, rng, DRAWS)
        found[f"{first} minus {second}"] = result | {"verdict": verdict(result["pr_auc"])}
    return found


def save_scores(rows: Rows, scores: dict[str, np.ndarray], path: Path) -> None:
    """Saved before anything is worked out, so a crash never needs the test set opened again."""
    columns = {"account_id": rows.accounts, "label": rows.labels, "in_part_0396": rows.in_file}
    pq.write_table(pa.table(columns | scores), path)


def run_models(
    data: Path,
    day: date,
    gap: timedelta,
    folder: Path,
    frozen: tuple[Path, dict],
    choose: Callable[[], Examples],
) -> dict:
    """Everything that could break happens before `choose` hands over the accounts and labels.

    Accounts are judged at `day`, but their inputs stop `gap` earlier.
    """
    cutoff = day - gap
    models = {version: Frozen.load(*frozen, version) for version in VERSIONS}
    in_file = last_file_accounts(data)
    opened = {account.account_id: account.opened for account in load_labelled(data)}
    paths = rbih.all_transactions(data)
    for version, used in zip(VERSIONS, (paths, paths[:-1]), strict=True):
        features.build(used, (cutoff,), folder / VERSIONS[version], 4)

    found = choose()
    loaded = {}
    for version, model in models.items():
        rows = rows_for(found, day, folder / VERSIONS[version], opened, in_file, cutoff)
        scores = model.scores(rows)
        save_scores(rows, scores, folder / f"scores-{slug(version)}.parquet")
        loaded[version] = rows, scores, model.calibration(scores["trees"])

    with ProcessPoolExecutor(4) as pool:
        reports = {v: pool.submit(report, *parts) for v, parts in loaded.items()}
        gaps = {
            (version, scope): pool.submit(differences, rows, scores, scope)
            for version, (rows, scores, _) in loaded.items()
            for scope in SCOPES
        }
        return {
            version: reports[version].result()
            | {"differences": {scope: gaps[version, scope].result() for scope in SCOPES}}
            for version in VERSIONS
        }


def change_from(folder: Path, earlier: Path) -> dict:
    """What the gap changed: the same accounts and models, with the gap minus without it."""
    result: dict = {}
    for version in VERSIONS:
        now, before = (
            pq.read_table(f / f"scores-{slug(version)}.parquet") for f in (folder, earlier)
        )
        if not now.select(["account_id", "label"]).equals(before.select(["account_id", "label"])):
            raise ValueError("The two runs did not score the same accounts")
        labels, in_file = now["label"].to_numpy(), now["in_part_0396"].to_numpy()
        accounts = now["account_id"].to_numpy()
        result[version] = {}
        for scope in SCOPES:
            chosen = ~in_file if scope == "outside the file" else np.ones(len(labels), bool)
            rows = Rows(
                VALIDATION.day,
                accounts[chosen],
                (),
                np.empty((chosen.sum(), 0)),
                labels[chosen],
                in_file[chosen],
                {},
            )
            rng = np.random.default_rng(1)
            result[version][scope] = {
                model: compare(
                    now[model].to_numpy()[chosen], before[model].to_numpy()[chosen], rows, rng
                )
                for model in ("rules", "logistic regression", "trees")
            }
    return result


def same_as_before(result: dict, before: dict) -> dict:
    """Without a gap, the rehearsal must repeat the validation results already published."""
    return {
        f"{version}, {model}": all(
            result[version]["models"][model][scope][name]
            == before[version]["models"][model][scope][name]
            for scope in SCOPES
            for name in ("mules", "pr_auc", "found")
        )
        for version in VERSIONS
        for model in ("rules", "logistic regression", "trees")
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["freeze", "rehearse", "open"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--frozen", help="the run ID of freeze")
    parser.add_argument("--beside", help="for rehearse: a run without the gap, to compare with")
    parser.add_argument("--no-gap", action="store_true", help="for rehearse only")
    parser.add_argument("--reason", help="for open: goes in the log of every opening")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    data, derived, models = (p.expanduser() for p in (args.data, args.derived, args.models))
    if args.action != "freeze" and not args.frozen:
        parser.error("--frozen is needed")
    if args.action == "open" and not args.reason:
        parser.error("open needs --reason")
    if args.action != "rehearse" and (args.no_gap or args.beside):
        parser.error("--no-gap and --beside are only for rehearse")
    kind = {"freeze": "final-models", "rehearse": "test-rehearsal", "open": "final-test"}
    run = start_run(kind[args.action]) | {"data_source": "RBIH-NFPC-Phase-2"}

    if args.action == "freeze":
        frozen = freeze(data, derived, models, args.runs, models / run["run_id"])
        sources = {"trees_from": TREES_FROM, "settings_from": SETTINGS_FROM}
        print(save_run(args.runs, run | sources | {"result": frozen}))
        return 0

    if args.action == "open":
        check_may_open(PLAN, args.runs, run["uncommitted_changes"])
        run["plan_sha256"] = digest(PLAN)
        day, choose = TEST.day, partial(open_test, data, derived, args.reason)
    else:
        day = VALIDATION.day

        def choose() -> Examples:
            return development_examples(data, derived, "validation")[0]

    saved = models / args.frozen, result_of(args.runs, args.frozen)
    gap = timedelta(0) if args.no_gap else GAP
    folder = derived / "final" / run["run_id"]
    result = run_models(data, day, gap, folder, saved, choose)
    run |= {"judged_at": str(day), "inputs_up_to": str(day - gap)}
    run |= {"scored_on": "test" if args.action == "open" else "validation", "frozen": args.frozen}
    if args.beside:
        run["beside"] = args.beside
        run["change_from_the_gap"] = change_from(folder, derived / "final" / args.beside)
    if args.no_gap:
        run["same_as_published"] = same_as_before(result, result_of(args.runs, SETTINGS_FROM))
    print(save_run(args.runs, run | {"draws": DRAWS, "result": result}))
    return 0


if __name__ == "__main__":
    sys.exit(main())

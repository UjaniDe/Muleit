"""Trains the chosen graph network 9 more times: 4 seeds on real links, then 5 on shuffled ones.

    uv run python -m muleit.models.amlworld_graph_seeds real     # save the 5 real-links results
    uv run python -m muleit.models.amlworld_graph_seeds links    # how much does the shuffle change?
    uv run python -m muleit.models.amlworld_graph_seeds repeat   # does pass 1 match the saved run?
    uv run python -m muleit.models.amlworld_graph_seeds resume   # start, or carry on
    uv run python -m muleit.models.amlworld_graph_seeds pause

Pausing and resuming work as in amlworld_graph_train. Rules are fixed in docs/amlworld-plan.md. The
test days are never loaded.
"""

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from muleit.eval import amlworld_scores as scoring
from muleit.eval.runs import save_run, start_run
from muleit.models import amlworld_graph_train as train
from muleit.models import amlworld_inputs as inputs
from muleit.models import amlworld_shuffle as shuffle
from muleit.models import amlworld_simple as simple

TUNING_RUN = Path("runs/amlworld-graph-tuning-20261224T171804Z-54158bb.json")
TREES_RUN = "amlworld-simple-20261224T153556Z-da66881"
REAL, SHUFFLED = "real", "shuffled"
SEEDS = [1, 2, 3, 4, 5]
JOBS = [(REAL, seed) for seed in SEEDS if seed != train.TUNING_SEED] + [
    (SHUFFLED, seed) for seed in SEEDS
]
NETWORK, CONTROL = "graph network", "graph network with shuffled links"
NAMES = {"real": "real-seeds"}
SOURCE = "IBM AMLworld HI-Small (synthetic). Trained 1-6 September, scored 7-8"


def chosen_run(tuning: dict) -> dict:
    """The saved result of the setting that tuning chose."""
    return next(one for one in tuning["tried"] if tuning["chosen"].items() <= one.items())


def train_all(
    payments: inputs.Payments,
    labels: np.ndarray,
    setting: dict,
    folder: Path,
    before_each: Callable[[], None],
) -> dict[str, list[dict]]:
    """Every job in order. Finished ones are read, not repeated."""
    results: dict[str, list[dict]] = {REAL: [], SHUFFLED: []}
    problem = data = None
    for links, seed in JOBS:
        place = folder / f"{links}-seed-{seed}"
        if not (place / "done.json").exists():
            if links == SHUFFLED:
                problem = data = None  # frees the last graph before the next one is built
                false, _ = shuffle.with_false_links(payments, seed)
                problem, data = train.prepare(false, labels)
            elif problem is None:
                problem, data = train.prepare(payments, labels)
            train.train_and_score(
                problem, data, setting | {"links": links}, seed, place, before_each
            )
        results[links].append({"seed": seed} | json.loads((place / "done.json").read_text()))
    return results


def compare(scores: scoring.Scores, data: simple.Data, draws: int = scoring.DRAWS) -> dict:
    """Averages and differences, with groups from the real links. `data` holds real links."""
    held, labels = data.held, data.labels[data.held]
    parts = {
        "all": np.ones(len(labels), bool),
        "ACH only": data.payments.own["payment_type"][held] == inputs.TYPES.index("ACH"),
        "accounts not seen laundering in training": simple.new_accounts(data),
    }
    groups = scoring.schemes(data.payments.sender[held], data.payments.receiver[held], labels)
    rng = np.random.default_rng(train.DATA_SEED)
    areas = scoring.precision_recall_areas(scores, labels, groups, rng, draws)
    gaps = {"network_minus_trees": simple.LINKED, "real_minus_shuffled": CONTROL}
    return {
        "validation": {
            name: simple.describe(found, labels, parts) for name, found in scores.items()
        },
        "pr_auc": {name: scoring.interval(scoring.with_seeds(areas[name], rng)) for name in scores},
        **{
            name: scoring.differences(areas, NETWORK, other, rng)
            for name, other in gaps.items()
            if other in scores
        },
        "draws": draws,
        "laundering_groups": len(np.unique(groups[labels == 1])),
        "largest_group_share_of_laundering": scoring.largest_share(groups, labels),
    }


def real_scores(models: Path, folder: Path, tuning: dict, data: simple.Data) -> scoring.Scores:
    """Validation scores of the network with real links and of the trees, five seeds each."""
    chosen = chosen_run(tuning)
    first = models / "graph-tuning" / f"width-{chosen['width']}-rate-{chosen['rate']}"
    network = [np.load(first / "validation-scores.npy")]
    if simple.pr_auc(network[0], data.labels[data.held]) != chosen["pr_auc"]:
        raise RuntimeError("Seed 1's saved scores do not match its run")
    network += [np.load(folder / f"{REAL}-seed-{s}" / "validation-scores.npy") for s in SEEDS[1:]]
    with np.load(models / TREES_RUN / "validation-scores.npz") as trees:
        if not np.array_equal(trees["place"], data.payments.kept[data.held]):
            raise RuntimeError("The trees' scores are for other payments")
        linked = list(trees[simple.LINKED])
    return {NETWORK: network, simple.LINKED: linked}


def real_results(models: Path, folder: Path, tuning: dict, data: simple.Data) -> dict:
    """The finished real-links seeds, read from where training left them."""
    seeds = [{"seed": 1} | chosen_run(tuning)]
    for seed in SEEDS[1:]:
        done = json.loads((folder / f"{REAL}-seed-{seed}" / "done.json").read_text())
        seeds.append({"seed": seed} | done)
    scores = real_scores(models, folder, tuning, data)
    for one, found in zip(seeds, scores[NETWORK], strict=True):
        if simple.pr_auc(found, data.labels[data.held]) != one["pr_auc"]:
            raise RuntimeError(f"Seed {one['seed']}'s saved scores do not match its result")
    return {
        "trained_in": json.loads((folder / "begun.json").read_text())["run"],
        "trees_run": TREES_RUN,
        "setting": tuning["chosen"],
        "seeds": seeds,
        "comparison": compare(scores, data),
    }


def repeat(payments: inputs.Payments, labels: np.ndarray, tuning: dict) -> dict:
    """Trains pass 1 of the chosen setting again and compares it with the saved run."""
    problem, _ = train.prepare(payments, labels)
    setting = tuning["chosen"] | {"links": REAL}
    with tempfile.TemporaryDirectory() as empty:
        _, progress = train.fit(
            problem, setting, tuning["training_seed"], Path(empty), train.check_disk, passes=1
        )
    names = ("loss", "stopping_pr_auc")
    before, after = chosen_run(tuning)["history"][0], progress["history"][0]
    found = {"saved": {n: before[n] for n in names}, "repeated": {n: after[n] for n in names}}
    return found | {"matches_exactly": found["saved"] == found["repeated"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["real", "links", "repeat", "resume", "pause"])
    parser.add_argument("--derived", type=Path, default=train.HOME / "derived/amlworld")
    parser.add_argument("--models", type=Path, default=train.HOME / "models/amlworld")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    folder = args.models / "graph-seeds"
    tuning = json.loads(TUNING_RUN.read_text())
    about = {"data_source": SOURCE, "test_days_used": False, "tuning_run": tuning["run_id"]}

    def work() -> None:
        if args.action == "resume":
            run = train.begin(
                folder, "amlworld-graph-seeds", train.code_hash(shuffle.__file__, __file__)
            )
        else:
            run = start_run(f"amlworld-{NAMES.get(args.action, args.action)}")
        payments, labels = train.load(args.derived)
        if args.action == "links":
            changed = [
                {"seed": seed} | shuffle.with_false_links(payments, seed)[1] for seed in SEEDS
            ]
            print(save_run(args.runs, run | about | {"shuffles": changed}))
        elif args.action == "real":
            data = simple.Data(np.empty((len(labels), 0)), labels, payments)
            found = real_results(args.models, folder, tuning, data)
            print(save_run(args.runs, run | about | found))
        elif args.action == "repeat":
            found = repeat(payments, labels, tuning)
            print(save_run(args.runs, run | about | {"first_pass": found}), found)
            if not found["matches_exactly"]:
                raise SystemExit("Real-link training has changed. Do not start the 9 runs.")
        else:
            before_each = train.stop_if_asked(folder)
            results = train_all(payments, labels, tuning["chosen"], folder, before_each)
            data = simple.Data(np.empty((len(labels), 0)), labels, payments)
            record = {
                "trees_run": TREES_RUN,
                "setting": tuning["chosen"],
                "threads": torch.get_num_threads(),
                "seeds": {REAL: [{"seed": 1} | chosen_run(tuning), *results[REAL]]}
                | {SHUFFLED: results[SHUFFLED]},
                "comparison": compare(
                    real_scores(args.models, folder, tuning, data)
                    | {
                        CONTROL: [
                            np.load(folder / f"{SHUFFLED}-seed-{s}" / "validation-scores.npy")
                            for s in SEEDS
                        ]
                    },
                    data,
                ),
            }
            print(save_run(args.runs, run | about | record))

    return train.run_command(folder, args.action, work)


if __name__ == "__main__":
    sys.exit(main())

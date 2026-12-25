"""The chosen graph network on 5 real-links seeds and 3 shuffled ones.

    uv run python -m muleit.models.amlworld_graph_seeds real     # save the 5 real-links results
    uv run python -m muleit.models.amlworld_graph_seeds measure  # is the shuffle fit to train on?
    uv run python -m muleit.models.amlworld_graph_seeds repeat   # does pass 1 match the saved run?
    uv run python -m muleit.models.amlworld_graph_seeds resume   # train the shuffles, or carry on
    uv run python -m muleit.models.amlworld_graph_seeds pause

Pausing and resuming work as in amlworld_graph_train. Rules are fixed in docs/amlworld-plan.md. The
test days are never loaded.
"""

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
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
from muleit.models.amlworld_network import BATCH, LAUNDERING_WEIGHT, Network, learn, score

TUNING_RUN = Path("runs/amlworld-graph-tuning-20261224T171804Z-54158bb.json")
REAL_RUN = Path("runs/amlworld-real-seeds-20261225T184132Z-dd2bc73.json")
TREES_RUN = "amlworld-simple-20261224T153556Z-da66881"
REAL, SHUFFLED = "real", "shuffled"
SEEDS, SHUFFLES = [1, 2, 3, 4, 5], [1, 2, 3]
NETWORK, CONTROL = "graph network", "graph network with shuffled links"
RUN_NAMES = {"real": "real-seeds", "measure": "shuffle-check", "repeat": "repeat"}
SOURCE = "IBM AMLworld HI-Small (synthetic). Trained 1-6 September, scored 7-8"

# Fixed before the shuffle was measured.
MOST_ACCOUNTS = 2.0  # accounts in a batch, as a multiple of real links
LEAST_FALSE = 0.9  # of payments between different accounts
MOST_SWAP_GB = 1.0  # written to swap while training for STEPS batches
LIMIT_HOURS = 18
STEPS, WARM_UP = 12, 2


def chosen_run(tuning: dict) -> dict:
    """The saved result of the setting that tuning chose."""
    return next(one for one in tuning["tried"] if tuning["chosen"].items() <= one.items())


def train_shuffles(
    payments: inputs.Payments,
    labels: np.ndarray,
    setting: dict,
    folder: Path,
    before_each: Callable[[], None],
) -> list[dict]:
    """One training for each shuffle, in order. Finished ones are read, not repeated."""
    results = []
    for seed in SHUFFLES:
        place = folder / f"{SHUFFLED}-seed-{seed}"
        if not (place / "done.json").exists():
            false, _ = shuffle.with_false_links(payments, seed)
            problem, data = train.prepare(false, labels)
            train.train_and_score(
                problem, data, setting | {"links": SHUFFLED}, seed, place, before_each
            )
            del problem, data, false  # frees this graph before the next one is built
        results.append({"seed": seed} | json.loads((place / "done.json").read_text()))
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


def real_scores(models: Path, tuning: dict, data: simple.Data) -> scoring.Scores:
    """Validation scores of the network with real links and of the trees, five seeds each."""
    chosen = chosen_run(tuning)
    first = models / "graph-tuning" / f"width-{chosen['width']}-rate-{chosen['rate']}"
    places = [first] + [models / "graph-seeds" / f"{REAL}-seed-{seed}" for seed in SEEDS[1:]]
    network = [np.load(place / "validation-scores.npy") for place in places]
    if simple.pr_auc(network[0], data.labels[data.held]) != chosen["pr_auc"]:
        raise RuntimeError("Seed 1's saved scores do not match its run")
    with np.load(models / TREES_RUN / "validation-scores.npz") as trees:
        if not np.array_equal(trees["place"], data.payments.kept[data.held]):
            raise RuntimeError("The trees' scores are for other payments")
        linked = list(trees[simple.LINKED])
    return {NETWORK: network, simple.LINKED: linked}


def real_results(models: Path, tuning: dict, data: simple.Data) -> dict:
    """The finished real-links seeds, read from where training left them."""
    folder = models / "graph-seeds"
    seeds = [{"seed": 1} | chosen_run(tuning)]
    for seed in SEEDS[1:]:
        done = json.loads((folder / f"{REAL}-seed-{seed}" / "done.json").read_text())
        seeds.append({"seed": seed} | done)
    scores = real_scores(models, tuning, data)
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


def shuffled_results(
    models: Path, folder: Path, tuning: dict, results: list[dict], data: simple.Data
) -> dict:
    control = [np.load(folder / f"{SHUFFLED}-seed-{s}" / "validation-scores.npy") for s in SHUFFLES]
    return {
        "real_run": REAL_RUN.stem,
        "trees_run": TREES_RUN,
        "setting": tuning["chosen"],
        "threads": torch.get_num_threads(),
        "seeds": results,
        "comparison": compare(real_scores(models, tuning, data) | {CONTROL: control}, data),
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


def swapped_out_gb() -> float:
    """Everything macOS has written to swap since it started."""
    text = subprocess.run(["vm_stat"], check=True, capture_output=True, text=True).stdout
    page, pages = (
        int(re.search(rf"{name}\D+(\d+)", text)[1]) for name in ("page size", "Swapouts")
    )
    return page * pages / 1e9


def size_and_speed(payments: inputs.Payments, labels: np.ndarray, width: int) -> dict:
    """Runs a few batches with labels that are all zero and throws the network away."""
    problem, _ = train.prepare(payments, labels)
    torch.manual_seed(1)
    network = Network(width, problem.degrees)
    optimiser = torch.optim.Adam(network.parameters())
    batches = problem.one_pass(np.random.default_rng(1))
    accounts, links, learning, scoring_ = [], [], [], []
    for step in range(WARM_UP + STEPS):
        train.check_disk()
        if step == WARM_UP:
            swap = swapped_out_gb()
        scored, _ = next(batches)
        start = time.perf_counter()
        batch = problem.details.batch(scored)
        weight = torch.full((len(scored),), LAUNDERING_WEIGHT)
        learn(network, batch, torch.zeros(len(scored)), weight, optimiser)
        learning.append(time.perf_counter() - start)
        start = time.perf_counter()
        score(network, problem.details.batch(scored))
        scoring_.append(time.perf_counter() - start)
        accounts.append(len(batch.is_ego))
        links.append(sum(len(found.source) for found in batch.links.values()))
    return {
        "accounts_per_batch": round(float(np.mean(accounts))),
        "links_per_batch": round(float(np.mean(links))),
        "learning_seconds": round(float(np.mean(learning[WARM_UP:])), 2),
        "scoring_seconds": round(float(np.mean(scoring_[WARM_UP:])), 2),
        "written_to_swap_gb": round(swapped_out_gb() - swap, 2),
    }


def hours(found: dict, passes: float) -> float:
    """One whole training: every pass, its early-stopping score, and the final scores."""
    learn_batches = 2_530 * 101 / BATCH
    score_batches = (100_000 + 1_036) / BATCH
    a_pass = learn_batches * found["learning_seconds"] + score_batches * found["scoring_seconds"]
    return (passes * a_pass + 965_524 / BATCH * found["scoring_seconds"]) / 3600


def judge(real: dict, shuffles: list[dict], real_seeds: list[dict]) -> dict:
    """Applies the limits, and forecasts from how long the real seeds really took."""
    took = [
        (sum(p["seconds"] for p in s["history"]) + s["final_scoring_seconds"]) / 3600
        for s in real_seeds
        if "final_scoring_seconds" in s
    ]
    passes = float(np.mean([s["passes"] for s in real_seeds]))
    usual = float(np.mean([s["passes"] for s in real_seeds if "final_scoring_seconds" in s]))
    # Long runs were slower than a short timing suggests. Never assume they'll be faster.
    slower = max(float(np.mean(took)) / hours(real, usual), 1.0)
    forecast = sum(hours(one, passes) * slower for one in shuffles)
    longest = sum(hours(one, train.PASSES) * slower for one in shuffles)
    ratios = [one["accounts_per_batch"] / real["accounts_per_batch"] for one in shuffles]
    checks = {
        "accounts": max(ratios) <= MOST_ACCOUNTS,
        "false_links": min(one["share_false"] for one in shuffles) >= LEAST_FALSE,
        "no_merged_pairs_or_new_payments_to_oneself": all(
            one["pairs_merged"] == one["new_payments_to_oneself"] == 0 for one in shuffles
        ),
        "swapping": max(one["written_to_swap_gb"] for one in shuffles) <= MOST_SWAP_GB,
        "forecast": forecast < LIMIT_HOURS,
    }
    return {
        "accounts_against_real": ratios,
        "average_passes_of_the_real_seeds": passes,
        "long_runs_against_short_timing": slower,
        "forecast_hours": round(forecast, 1),
        "forecast_hours_if_every_run_uses_all_passes": round(longest, 1),
        "checks": checks,
        "passes_all": all(checks.values()),
    }


def measure(payments: inputs.Payments, labels: np.ndarray, tuning: dict, real_run: dict) -> dict:
    width = tuning["chosen"]["width"]
    real = size_and_speed(payments, labels, width)
    print(REAL, real, flush=True)
    shuffles = []
    for seed in SHUFFLES:
        false, changed = shuffle.with_false_links(payments, seed)
        shuffles.append({"seed": seed} | changed | size_and_speed(false, labels, width))
        print(SHUFFLED, shuffles[-1], flush=True)
    return {
        "limits": {
            "accounts": MOST_ACCOUNTS,
            "false_links": LEAST_FALSE,
            "swap_gb": MOST_SWAP_GB,
            "hours": LIMIT_HOURS,
        },
        REAL: real,
        SHUFFLED: shuffles,
        "judged": judge(real, shuffles, real_run["seeds"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=[*RUN_NAMES, "resume", "pause"])
    parser.add_argument("--derived", type=Path, default=train.HOME / "derived/amlworld")
    parser.add_argument("--models", type=Path, default=train.HOME / "models/amlworld")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    folder = args.models / "graph-shuffles"
    tuning = json.loads(TUNING_RUN.read_text())
    about = {"data_source": SOURCE, "test_days_used": False, "tuning_run": tuning["run_id"]}

    def work() -> None:
        if args.action == "resume":
            code = train.code_hash(shuffle.__file__, __file__)
            run = train.begin(folder, "amlworld-shuffled-seeds", code)
        else:
            run = start_run(f"amlworld-{RUN_NAMES[args.action]}")
        payments, labels = train.load(args.derived)
        data = simple.Data(np.empty((len(labels), 0)), labels, payments)
        if args.action == "real":
            found = real_results(args.models, tuning, data)
        elif args.action == "measure":
            found = measure(payments, labels, tuning, json.loads(REAL_RUN.read_text()))
            print(json.dumps(found["judged"], indent=1))
        elif args.action == "repeat":
            found = {"first_pass": repeat(payments, labels, tuning)}
            print(found)
        else:
            before_each = train.stop_if_asked(folder)
            results = train_shuffles(payments, labels, tuning["chosen"], folder, before_each)
            found = shuffled_results(args.models, folder, tuning, results, data)
        print(save_run(args.runs, run | about | found))
        if args.action == "repeat" and not found["first_pass"]["matches_exactly"]:
            raise SystemExit("Real-link training has changed. Do not start the shuffled runs.")

    return train.run_command(folder, args.action, work)


if __name__ == "__main__":
    sys.exit(main())

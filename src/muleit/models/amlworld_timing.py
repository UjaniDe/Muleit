"""Times a short run of the graph network and forecasts the whole of step 5.

    uv run python -m muleit.models.amlworld_timing --derived ~/muleit-data/derived/amlworld

Uses training payments only and reports no score, so nothing about the design can be tuned on it.
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from muleit.data import amlworld
from muleit.eval import amlworld_split as split
from muleit.eval.runs import save_run, start_run
from muleit.models import amlworld_inputs as inputs
from muleit.models.amlworld_graph import Graph
from muleit.models.amlworld_network import (
    BATCH,
    CALIBRATION_BATCHES,
    LAUNDERING_WEIGHT,
    NORMAL_PER_LAUNDERING,
    Details,
    Network,
    learn,
)
from muleit.models.amlworld_network import score as score_batch

WIDTHS = [20, 40]
WARM_UP = 2
STOPPING = 100_000  # normal payments scored after each pass, as in the plan
VALIDATION = 965_524
MOST_PASSES, FEWEST_PASSES = 20, 4  # stopping needs three passes without improvement
LIMIT_HOURS = 12


def wait_for(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def timed(details: Details, labels: torch.Tensor, network: Network, device: str, batches) -> dict:
    optimiser = torch.optim.Adam(network.parameters(), lr=0.0006)
    sampling, learning, scoring, links = [], [], [], []
    for scored in batches:
        amlworld.check_space(needed=0, free=shutil.disk_usage(Path.home()).free)
        start = time.perf_counter()
        batch = details.batch(scored)
        sampling.append(time.perf_counter() - start)
        links.append(sum(len(found.source) for found in batch.links.values()))
        for work, times in ((True, learning), (False, scoring)):
            wait_for(device)
            start = time.perf_counter()
            moved = batch.to(device)
            if work:
                known = labels[scored].to(device)
                weight = torch.where(known == 1, LAUNDERING_WEIGHT, 1.0)
                learn(network, moved, known, weight, optimiser)
            else:
                score_batch(network, moved)
            wait_for(device)
            times.append(time.perf_counter() - start)
    names = ("sampling", "learning", "scoring")
    return {
        f"{name}_seconds": round(float(np.mean(times[WARM_UP:])), 3)
        for name, times in zip(names, (sampling, learning, scoring), strict=True)
    } | {"links_per_batch": round(float(np.mean(links)))}


def one_pass(laundering: int, normal_each: int) -> int:
    return laundering * (1 + normal_each)


def forecast(found: dict[int, dict], payments: int) -> dict[str, float]:
    """Hours for 6 settings, 4 more seeds and 5 shuffled runs, for each width that could win."""

    def training(width: int, passes: int) -> float:
        step = found[width]
        learn_one = step["sampling_seconds"] + step["learning_seconds"]
        score_one = step["sampling_seconds"] + step["scoring_seconds"]
        checks = passes * STOPPING + VALIDATION
        return (passes * payments * learn_one + checks * score_one) / BATCH / 3600

    result = {}
    for label, passes in (("fewest", FEWEST_PASSES), ("most", MOST_PASSES)):
        tuning = 3 * sum(training(width, passes) for width in WIDTHS)
        for width in WIDTHS:
            hours = tuning + 9 * training(width, passes)
            result[f"hours_{label}_passes_width_{width}"] = round(hours, 1)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--normal-each", type=int, default=NORMAL_PER_LAUNDERING)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--devices", nargs="+", default=["cpu", "mps"])
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("amlworld-timing")
    folder = args.derived.expanduser()
    start = time.perf_counter()
    payments = inputs.load(folder, ["train"], args.seed)
    labels = torch.from_numpy(split.labels(folder, "train")[payments.kept].astype(np.int64))
    size = len(labels)
    a_pass = one_pass(int(labels.sum()), args.normal_each)
    graph = Graph(payments)
    details = Details(graph, slice(0, size))
    rng = np.random.default_rng(args.seed)
    batches = [rng.choice(size, BATCH, replace=False) for _ in range(args.steps + WARM_UP)]
    degrees = details.calibrate(
        [rng.choice(size, BATCH, replace=False) for _ in range(CALIBRATION_BATCHES)]
    )
    ready = time.perf_counter() - start
    print(f"ready in {ready:.0f} seconds", flush=True)
    result: dict[str, dict] = {}
    for device in args.devices:
        found = {}
        for width in WIDTHS:
            torch.manual_seed(1)
            network = Network(width, degrees).to(device)
            found[width] = timed(details, labels, network, device, batches)
            found[width]["parameters"] = sum(p.numel() for p in network.parameters())
            print(device, width, found[width], flush=True)
        result[device] = {"by_width": found, "forecast": forecast(found, a_pass)}
        print(device, result[device]["forecast"], flush=True)
    record = {
        "data_source": "IBM AMLworld HI-Small (synthetic), 1-6 September. No score reported",
        "seed": args.seed,
        "payments": size,
        "normal_for_each_laundering": args.normal_each,
        "payments_in_a_pass": a_pass,
        "batch": BATCH,
        "steps_timed": args.steps,
        "threads": torch.get_num_threads(),
        "seconds_to_get_ready": round(ready, 1),
        "limit_hours": LIMIT_HOURS,
        "devices": result,
    }
    print(save_run(args.runs, run | record))
    return 0


if __name__ == "__main__":
    sys.exit(main())

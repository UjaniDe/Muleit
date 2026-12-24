"""Trains the graph network's 6 settings, and can be paused at any time.

    uv run python -m muleit.models.amlworld_graph_train check    # can it memorise a small set?
    uv run python -m muleit.models.amlworld_graph_train resume   # start, or carry on
    uv run python -m muleit.models.amlworld_graph_train pause

Everything is saved after each pass. A pause drops the unfinished pass, and resuming repeats it with
the same random numbers, so the result is the same as without a pause. Rules are fixed in
docs/amlworld-plan.md. The test days are never loaded.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from muleit.data import amlworld
from muleit.eval import amlworld_split as split
from muleit.eval.runs import save_run, start_run
from muleit.models import amlworld_graph, amlworld_inputs, amlworld_network
from muleit.models import amlworld_simple as simple
from muleit.models.amlworld_graph import Graph
from muleit.models.amlworld_network import (
    BATCH,
    CALIBRATION_BATCHES,
    LAUNDERING_WEIGHT,
    NORMAL_PER_LAUNDERING,
    Details,
    Network,
    learn,
    score,
    shuffled,
)

SETTINGS = [{"width": w, "rate": rate} for w in (20, 40) for rate in (0.0003, 0.0006, 0.002)]
PASSES, PATIENCE = 20, 3
DATA_SEED, TUNING_SEED = 20261224, 1
MEMORISE = {"laundering": 32, "normal": 224, "steps": 400, "rate": 0.002, "pass_mark": 0.99}
HOME = Path("~/muleit-data").expanduser()


class Paused(Exception):
    pass


def nothing() -> None:
    pass


@dataclass(frozen=True)
class Problem:
    details: Details
    degrees: dict[str, torch.Tensor]
    labels: np.ndarray
    training: slice
    stopping: np.ndarray  # the same payments for every pass, setting and seed
    share: np.ndarray  # how many validation payments each of those stands for
    normal_each: int = NORMAL_PER_LAUNDERING
    batch: int = BATCH

    def one_pass(self, rng: np.random.Generator) -> Iterator[tuple[np.ndarray, torch.Tensor]]:
        """All laundering payments and fresh normal ones, weighted back to their real share."""
        known = self.labels[self.training]
        dirty, normal = np.flatnonzero(known == 1), np.flatnonzero(known == 0)
        size = min(len(normal), len(dirty) * self.normal_each)
        chosen = np.concatenate([dirty, rng.choice(normal, size, replace=False)])
        for scored in shuffled(chosen, rng, self.batch):
            weight = np.where(self.labels[scored] == 1, LAUNDERING_WEIGHT, len(normal) / size)
            yield scored, torch.from_numpy(weight.astype(np.float32))

    def scores(
        self, network: Network, numbers: np.ndarray, before_each: Callable[[], None]
    ) -> np.ndarray:
        found = []
        for at in range(0, len(numbers), self.batch):
            before_each()
            found.append(score(network, self.details.batch(numbers[at : at + self.batch])))
        return np.concatenate(found)

    def stopping_score(self, network: Network, before_each: Callable[[], None]) -> float:
        found = self.scores(network, self.stopping, before_each)
        labels = self.labels[self.stopping]
        return float(average_precision_score(labels, found, sample_weight=self.share))


def finished(progress: dict, passes: int) -> bool:
    done = progress["passes"]
    return done >= passes or (done > 0 and progress["without_improvement"] >= PATIENCE)


def fit(
    problem: Problem,
    setting: dict,
    seed: int,
    folder: Path,
    before_each: Callable[[], None] = nothing,
    passes: int = PASSES,
) -> tuple[Network, dict]:
    """Trains until it stops improving. `before_each` runs before every batch and may raise."""
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "state.pt"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    network = Network(setting["width"], problem.degrees)
    optimiser = torch.optim.Adam(network.parameters(), lr=setting["rate"])
    progress = {"passes": 0, "best": -1.0, "best_pass": 0, "without_improvement": 0, "history": []}
    best_model = network.state_dict()
    if saved.exists():
        state = torch.load(saved, weights_only=True)
        if (state["setting"], state["seed"]) != (setting, seed):
            raise RuntimeError(f"{saved} belongs to another setting or seed")
        network.load_state_dict(state["network"])
        optimiser.load_state_dict(state["optimiser"])
        rng.bit_generator.state = state["numpy"]
        torch.set_rng_state(state["torch"])
        progress, best_model = state["progress"], state["best_model"]

    while not finished(progress, passes):
        start, losses = time.perf_counter(), []
        for scored, weight in problem.one_pass(rng):
            before_each()
            labels = torch.from_numpy(problem.labels[scored])
            losses.append(learn(network, problem.details.batch(scored), labels, weight, optimiser))
        found = problem.stopping_score(network, before_each)
        if not np.isfinite([found, *losses]).all():
            raise RuntimeError("Training broke down: a loss or score is not a number")
        progress["passes"] += 1
        progress["without_improvement"] += 1
        if found > progress["best"]:
            progress |= {"best": found, "best_pass": progress["passes"], "without_improvement": 0}
            best_model = {name: value.clone() for name, value in network.state_dict().items()}
        progress["history"].append(
            {
                "loss": float(np.mean(losses)),
                "stopping_pr_auc": found,
                "seconds": round(time.perf_counter() - start, 1),
            }
        )
        state = {
            "setting": setting,
            "seed": seed,
            "network": network.state_dict(),
            "optimiser": optimiser.state_dict(),
            "numpy": rng.bit_generator.state,
            "torch": torch.get_rng_state(),
            "progress": progress,
            "best_model": best_model,
        }
        torch.save(state, saved.with_suffix(".part"))
        saved.with_suffix(".part").replace(saved)  # never leaves a half-written file
        print(
            setting, f"seed {seed} pass {progress['passes']}", progress["history"][-1], flush=True
        )
    network.load_state_dict(best_model)
    ran_out = progress["without_improvement"] < PATIENCE
    return network, progress | {"reached_the_limit_while_still_improving": ran_out}


def load(derived: Path) -> tuple[Problem, simple.Data]:
    names = ["train", "validation"]
    payments = amlworld_inputs.load(derived, names, DATA_SEED)
    labels = np.concatenate([split.labels(derived, name) for name in names])[payments.kept]
    labels = labels.astype(np.int64)
    data = simple.Data(np.empty((len(labels), 0)), labels, payments)
    stopping, share = simple.stopping_sample(data)  # the trees' own sample
    details = Details(Graph(payments), data.training)
    rng = np.random.default_rng(DATA_SEED)
    known = data.training.stop
    degrees = details.calibrate(
        [rng.choice(known, BATCH, replace=False) for _ in range(CALIBRATION_BATCHES)]
    )
    return Problem(details, degrees, labels, data.training, stopping, share), data


def check_disk() -> None:
    amlworld.check_space(needed=0, free=shutil.disk_usage(Path.home()).free)


def memorise(problem: Problem, width: int) -> dict:
    """Trains on a few payments again and again, then scores the same ones."""
    rng = np.random.default_rng(DATA_SEED)
    known = problem.labels[problem.training]
    chosen = np.concatenate(
        [
            rng.choice(np.flatnonzero(known == label), MEMORISE[name], replace=False)
            for label, name in ((1, "laundering"), (0, "normal"))
        ]
    )
    torch.manual_seed(TUNING_SEED)
    network = Network(width, problem.degrees)
    optimiser = torch.optim.Adam(network.parameters(), lr=MEMORISE["rate"])
    batch, labels = problem.details.batch(chosen), problem.labels[chosen]
    weight = torch.from_numpy(np.where(labels == 1, LAUNDERING_WEIGHT, 1.0).astype(np.float32))
    found = []
    for step in range(1, MEMORISE["steps"] + 1):
        check_disk()
        loss = learn(network, batch, torch.from_numpy(labels), weight, optimiser)
        if step % 25 == 0:
            area = float(average_precision_score(labels, score(network, batch)))
            found.append({"step": step, "loss": loss, "pr_auc": area})
            print(width, found[-1], flush=True)
            if area >= MEMORISE["pass_mark"]:
                break
    return {"steps": found, "passed": found[-1]["pr_auc"] >= MEMORISE["pass_mark"]}


def code_hash() -> str:
    """Resuming with changed code would mix two different trainings."""
    files = [amlworld_inputs.__file__, amlworld_graph.__file__, amlworld_network.__file__, __file__]
    return hashlib.sha256(b"".join(Path(file).read_bytes() for file in files)).hexdigest()


def tune(problem: Problem, data: simple.Data, folder: Path, runs: Path) -> Path:
    begun = folder / "begun.json"
    if not begun.exists():
        run = start_run("amlworld-graph-tuning")
        begun.write_text(json.dumps({"run": run, "code": code_hash()}))
    known = json.loads(begun.read_text())
    if known["code"] != code_hash():
        raise RuntimeError("The training code has changed since this run began")

    def before_each() -> None:
        if (folder / "pause").exists():
            raise Paused
        check_disk()

    numbers = np.arange(data.held.start, data.held.stop)
    labels = data.labels[data.held]
    tried = []
    for setting in SETTINGS:
        place = folder / f"width-{setting['width']}-rate-{setting['rate']}"
        done = place / "done.json"
        if not done.exists():
            network, progress = fit(problem, setting, TUNING_SEED, place, before_each)
            start = time.perf_counter()
            found = problem.scores(network, numbers, before_each)
            np.save(place / "validation-scores.npy", found)
            torch.save(network.state_dict(), place / "model.pt")
            result = setting | {"pr_auc": simple.pr_auc(found, labels)} | progress
            result["final_scoring_seconds"] = round(time.perf_counter() - start, 1)
            done.write_text(json.dumps(result))
            print("finished", setting, "validation PR-AUC", result["pr_auc"], flush=True)
        tried.append(json.loads(done.read_text()))
    best = max(tried, key=lambda one: one["pr_auc"])
    record = {
        "data_source": "IBM AMLworld HI-Small (synthetic). Trained 1-6 September, scored 7-8",
        "test_days_used": False,
        "data_seed": DATA_SEED,
        "training_seed": TUNING_SEED,
        "threads": torch.get_num_threads(),
        "validation": {"payments": len(labels), "laundering": int(labels.sum())},
        "tried": tried,
        "chosen": {name: best[name] for name in ("width", "rate")},
    }
    return save_run(runs, known["run"] | record)


def stay_awake() -> None:
    if sys.platform == "darwin":
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["check", "resume", "pause"])
    parser.add_argument("--derived", type=Path, default=HOME / "derived/amlworld")
    parser.add_argument("--folder", type=Path, default=HOME / "models/amlworld/graph-tuning")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    with (args.folder / "lock").open("w") as lock:
        if args.action == "pause":
            (args.folder / "pause").touch()
            fcntl.flock(lock, fcntl.LOCK_EX)  # waits for the training to let go
            print("Paused. Every finished pass is saved.")
            return 0
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Training is already running.")
            return 1
        (args.folder / "pause").unlink(missing_ok=True)
        stay_awake()
        run = start_run("amlworld-memorise")
        problem, data = load(args.derived)
        if args.action == "check":
            found = {str(width): memorise(problem, width) for width in (20, 40)}
            source = "IBM AMLworld HI-Small (synthetic), 1-6 September only"
            record = {"data_source": source, "rules": MEMORISE, "by_width": found}
            print(save_run(args.runs, run | record))
            return 0 if all(one["passed"] for one in found.values()) else 1
        try:
            print(tune(problem, data, args.folder, args.runs))
        except Paused:
            print("Paused. Every finished pass is saved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

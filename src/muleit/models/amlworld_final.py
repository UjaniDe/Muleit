"""AMLworld's final test, and its rehearsal on validation. The plan is docs/amlworld-plan.md.

    uv run python -m muleit.models.amlworld_final freeze
    uv run python -m muleit.models.amlworld_final rehearse --frozen <run ID of freeze>
    uv run python -m muleit.models.amlworld_final open     --frozen <run ID of freeze>
    uv run python -m muleit.models.amlworld_final pause

`rehearse` and `open` run the same code on different days. `open` refuses unless the plan says it is
approved, everything is committed and the days were never opened. It scores every payment first and
reads the locked labels last, so nothing that can go wrong while scoring uses up the test.
"""

import argparse
import hashlib
import json
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
from sklearn.metrics import precision_recall_curve

from muleit.eval import amlworld_split as split
from muleit.eval.runs import save_run, start_run
from muleit.models import amlworld_graph_seeds as seeds
from muleit.models import amlworld_graph_train as train
from muleit.models import amlworld_inputs as inputs
from muleit.models import amlworld_shuffle as shuffle
from muleit.models import amlworld_simple as simple
from muleit.models.amlworld_graph import Graph
from muleit.models.amlworld_network import Details, Network
from muleit.models.amlworld_simple import LINKED, LinkedTrees  # noqa: F401  joblib needs the class

TO_BEAT = Path("locked/amlworld-model-to-beat.json")
KNOWN = ["train", "validation"]
TREES_FILE = "trees.joblib"
AGREE = 1e-4  # the largest change allowed when known payments are scored again
GUARD_BATCHES = 2


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_file(kind: str, seed: int) -> str:
    return f"{kind}-seed-{seed}.pt"


NETWORKS = [(seeds.REAL, s) for s in seeds.SEEDS] + [(seeds.SHUFFLED, s) for s in seeds.SHUFFLES]


def trained_in(models: Path, kind: str, seed: int, setting: dict) -> Path:
    if kind == seeds.SHUFFLED:
        return models / "graph-shuffles" / f"{kind}-seed-{seed}"
    if seed == train.TUNING_SEED:
        return models / "graph-tuning" / f"width-{setting['width']}-rate-{setting['rate']}"
    return models / "graph-seeds" / f"{kind}-seed-{seed}"


def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """The score that gives the highest F1. Chosen on validation only."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    return float(thresholds[np.argmax(f1[:-1])])


def f1(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    chosen = scores >= threshold
    return float(2 * labels[chosen].sum() / (chosen.sum() + labels.sum()))


def freeze(models: Path, folder: Path, setting: dict, labels: np.ndarray) -> dict:
    """Copies every model, its validation scores and an F1 threshold, with a hash of each file."""
    to_beat = json.loads(TO_BEAT.read_text())
    source = models / to_beat["run_id"]
    if digest(source / to_beat["file"]) != to_beat["sha256"]:
        raise RuntimeError("The trees have changed since they were locked")
    folder.mkdir(parents=True)
    shutil.copy(source / to_beat["file"], folder / TREES_FILE)
    with np.load(source / "validation-scores.npz") as saved:
        known = {LINKED: list(saved[LINKED])}
    for kind, name in ((seeds.REAL, seeds.NETWORK), (seeds.SHUFFLED, seeds.CONTROL)):
        known[name] = []
        for seed in (s for k, s in NETWORKS if k == kind):
            place = trained_in(models, kind, seed, setting)
            shutil.copy(place / "model.pt", folder / model_file(kind, seed))
            known[name].append(np.load(place / "validation-scores.npy"))
    np.savez(folder / "validation-scores.npz", **{n: np.array(k) for n, k in known.items()})
    return {
        "setting": setting,
        "thresholds": {n: [best_threshold(s, labels) for s in k] for n, k in known.items()},
        "files": {path.name: digest(path) for path in sorted(folder.iterdir())},
    }


def check_frozen(folder: Path, files: dict[str, str]) -> None:
    for name, expected in files.items():
        if digest(folder / name) != expected:
            raise RuntimeError(f"{name} has changed since the models were frozen")


def account_names(table: pa.Table) -> list[pa.Array]:
    return [
        pc.binary_join_element_wise(
            table[f"{end}_bank"].cast(pa.string()), table[f"{end}_account"].cast(pa.string()), "|"
        ).combine_chunks()
        for end in ("from", "to")
    ]


def with_later_days(
    folder: Path, known: inputs.Payments, names: list[str], later: str, seed: int
) -> tuple[inputs.Payments, np.ndarray]:
    """`known` with another set's payments after it, and that set's places for its labels.

    The known payments come out exactly as they went in: same order, same account numbers. So the
    networks see the past exactly as they did in training.
    """
    new = inputs.load(folder, [later], seed)
    before = pa.concat_tables([split.payments(folder, n) for n in names], promote_options="none")
    ends = account_names(before.take(known.kept))
    ends += account_names(split.payments(folder, later).take(new.kept))
    coded = pa.concat_arrays(ends).dictionary_encode()
    codes, old = coded.indices.to_numpy(), len(known.sender)
    numbers = np.full(len(coded.dictionary), -1, np.int64)
    numbers[codes[: 2 * old]] = np.concatenate([known.sender, known.receiver])
    unseen = np.flatnonzero(numbers < 0)
    start = int(numbers.max()) + 1
    numbers[unseen] = start + np.random.default_rng([seed, 1]).permutation(len(unseen))
    sender, receiver = np.split(numbers[codes[2 * old :]], 2)
    # Each load counts minutes from its own first day.
    gap = (int(new.day[0]) - int(known.day[0])) * inputs.DAY

    def join(name: str, added: np.ndarray) -> np.ndarray:
        return np.concatenate([getattr(known, name), added])

    joined = inputs.Payments(
        {name: np.concatenate([values, new.own[name]]) for name, values in known.own.items()},
        join("sender", sender),
        join("receiver", receiver),
        join("minutes", new.minutes + gap),
        join("day", new.day),
        join("kept", new.kept + len(before)),
    )
    return joined, new.kept


@dataclass(frozen=True)
class Scored(simple.Data):
    """As in training, but only the payments from `start` on are being scored."""

    start: int = 0

    @property
    def held(self) -> slice:
        return slice(self.start, len(self.payments.sender))


def tree_scores(models: list, payments: inputs.Payments, part: slice) -> list[np.ndarray]:
    columns = payments.own | inputs.links(payments)
    values = np.empty((part.stop - part.start, len(columns)), np.float32)
    for place, name in enumerate(list(columns)):
        values[:, place] = columns.pop(name)[part]
    return [model.score(values) for model in models]


def problem_for(
    kind: str,
    seed: int,
    known: inputs.Payments,
    labels: np.ndarray,
    payments: inputs.Payments,
) -> train.Problem:
    """What a network needs to score `payments`, which start with the `known` ones.

    Scales and link counts are worked out from the known days alone, as in training.
    """
    size = len(known.sender)
    longer = len(payments.sender) > size
    if kind == seeds.SHUFFLED:
        known, _ = shuffle.with_false_links(known, seed)
        if longer:
            payments, _ = shuffle.with_false_links(payments, seed, already=size)
    problem, _ = train.prepare(known, labels)
    if longer:
        details = Details(Graph(payments), problem.training)
        details.gap_scale = problem.details.gap_scale
        problem = replace(problem, details=details)
    return problem


def score_all(
    folder: Path,
    frozen: Path,
    record: dict,
    known: inputs.Payments,
    labels: np.ndarray,
    payments: inputs.Payments,
    start: int,
    before_each: Callable[[], None],
) -> dict[str, float]:
    """Saves one file of scores for each model. Finished ones are kept after a pause.

    First, some payments already scored on validation are scored again. If adding later days
    changed them, it stops.
    """
    check_frozen(frozen, record["files"])
    held = np.arange(start, len(payments.sender))
    first = int(np.searchsorted(known.day, split.DAYS["train"][-1], side="right"))
    again = np.arange(first, first + GUARD_BATCHES * train.BATCH)
    names = {seeds.REAL: seeds.NETWORK, seeds.SHUFFLED: seeds.CONTROL}
    changed = {}
    with np.load(frozen / "validation-scores.npz") as saved:
        before = dict(saved)

    def compare(name: str, found: np.ndarray, expected: np.ndarray) -> None:
        changed[name] = float(np.abs(found - expected[: len(found)]).max())
        if changed[name] > AGREE:
            raise RuntimeError(f"{name} no longer gives its validation scores")

    trees = joblib.load(frozen / TREES_FILE)
    every = tree_scores(trees, payments, slice(first, len(payments.sender)))
    for number, found in enumerate(every, start=1):
        compare(
            f"{LINKED} seed {number}",
            found[: len(known.sender) - first],
            before[LINKED][number - 1],
        )
        np.save(folder / f"{LINKED}-{number}.npy", found[start - first :])
    del every

    problem = None
    for kind, seed in NETWORKS:
        name, place = names[kind], folder / f"{names[kind]}-{seed}.npy"
        if place.exists():
            continue
        if problem is None or kind == seeds.SHUFFLED:
            problem = None  # frees the last graph before the next one is built
            problem = problem_for(kind, seed, known, labels, payments)
        network = Network(record["setting"]["width"], problem.degrees)
        network.load_state_dict(torch.load(frozen / model_file(kind, seed), weights_only=True))
        compare(
            f"{name} seed {seed}",
            problem.scores(network, again, before_each),
            before[name][seed - 1],
        )
        np.save(folder / "part.npy", problem.scores(network, held, before_each))
        (folder / "part.npy").replace(place)  # never leaves a half-written file
        print("scored", name, seed, flush=True)
    return changed


def saved_scores(folder: Path) -> dict[str, list[np.ndarray]]:
    wanted = {seeds.NETWORK: seeds.SEEDS, LINKED: seeds.SEEDS, seeds.CONTROL: seeds.SHUFFLES}
    return {
        name: [np.load(folder / f"{name}-{seed}.npy") for seed in chosen]
        for name, chosen in wanted.items()
    }


def in_words(found: dict) -> list[str]:
    """The sentences fixed in the plan before the test."""

    def span(gap: dict, sign: int = 1) -> str:
        low, high = sorted((sign * gap["low"], sign * gap["high"]))
        return f"{sign * gap['difference']:.3f} ({low:.3f} to {high:.3f})"

    gap, links = found["network_minus_trees"], found["real_minus_shuffled"]
    start = "On synthetic AMLworld data, "
    if gap["low"] > 0:
        first = (
            f"{start}our graph network ranked laundering payments better than {LINKED}: "
            f"PR-AUC higher by {span(gap)}."
        )
    elif gap["high"] < 0:
        first = (
            f"{start}our graph network was worse than {LINKED}: PR-AUC lower by {span(gap, -1)}. "
            "We recommend the simpler model."
        )
    else:
        first = (
            f"{start}we could not show that our graph network was better or worse than {LINKED}: "
            f"difference {span(gap)}. We recommend the simpler model."
        )
    if links["low"] > 0:
        second = (
            "It used which accounts were joined: when similar pairs of accounts swapped "
            f"partners, it scored lower by {span(links)}, 3 shuffles."
        )
    else:
        second = (
            "We could not show that it used which accounts were joined, beyond repeat payments "
            f"and how active each account was: difference {span(links)}, 3 shuffles."
        )
    return [first, second]


def report(scores: dict[str, list[np.ndarray]], data: Scored, thresholds: dict) -> dict:
    """The deciding number first, then results that decide nothing."""
    found = seeds.compare(scores, data)
    labels, days = data.labels[data.held], data.payments.day[data.held]
    each_day = {f"{day} September": days == day for day in np.unique(days).tolist()}
    return {
        "in_words": in_words(found),
        "comparison": found,
        "by_day": {name: simple.describe(s, labels, each_day) for name, s in scores.items()},
        "f1_at_the_validation_threshold": {
            name: [f1(s, labels, t) for s, t in zip(each, thresholds[name], strict=True)]
            for name, each in scores.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=["freeze", "rehearse", "open", "pause"])
    parser.add_argument("--frozen", help="the run ID of freeze")
    parser.add_argument("--derived", type=Path, default=train.HOME / "derived/amlworld")
    parser.add_argument("--models", type=Path, default=train.HOME / "models/amlworld")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if args.action in ("rehearse", "open") and not args.frozen:
        parser.error("--frozen is needed")
    lock = args.models / "final"

    def work() -> None:
        kinds = {"freeze": "final-models", "rehearse": "test-rehearsal", "open": "final-test"}
        run = start_run(f"amlworld-{kinds[args.action]}") | {
            "data_source": "IBM AMLworld HI-Small (synthetic)",
            "test_days_used": args.action == "open",
        }
        if args.action == "open":
            split.check_may_open(uncommitted=run["uncommitted_changes"])
            run["plan_sha256"] = digest(split.PLAN)
        known, labels = train.load(args.derived)
        tuning = json.loads(seeds.TUNING_RUN.read_text())
        first = simple.Data(np.empty((len(labels), 0)), labels, known).held.start
        if args.action == "freeze":
            folder = args.models / run["run_id"]
            found = freeze(args.models, folder, tuning["chosen"], labels[first:])
            print(save_run(args.runs, run | {"tuning_run": tuning["run_id"]} | found))
            return

        record = json.loads((args.runs / f"{args.frozen}.json").read_text())
        frozen = args.models / args.frozen
        folder = lock / f"{args.action}-{args.frozen}"
        folder.mkdir(parents=True, exist_ok=True)
        payments, start = known, first
        if args.action == "open":
            payments, places = with_later_days(args.derived, known, KNOWN, "test", train.DATA_SEED)
            start = len(known.sender)
        else:
            run["adding_days_changes_no_tree_score"] = adding_days_changes_nothing(
                args.derived, frozen, first
            )
        before_each = train.stop_if_asked(lock)
        run["largest_change_when_scored_again"] = score_all(
            folder, frozen, record, known, labels, payments, start, before_each
        )
        if args.action == "open":
            opened = split.open_test(args.derived, uncommitted=run["uncommitted_changes"])
            np.save(
                folder / "labels.npy", opened[places]
            )  # so a crash never needs a second opening
            labels = np.concatenate([labels, opened[places].astype(np.int64)])
        data = Scored(np.empty((len(labels), 0)), labels, payments, start)
        found = report(saved_scores(folder), data, record["thresholds"])
        run["scored_on"] = "9-10 September" if args.action == "open" else "7-8 September"
        print(save_run(args.runs, run | {"frozen": args.frozen} | found))
        print("\n".join(found["in_words"]))

    return train.run_command(lock, args.action, work)


def adding_days_changes_nothing(derived: Path, frozen: Path, first: int) -> bool:
    """Rehearses joining later days: validation added to training must give the trees' scores."""
    early = inputs.load(derived, ["train"], train.DATA_SEED)
    joined, places = with_later_days(derived, early, ["train"], "validation", train.DATA_SEED)
    held = slice(first, len(joined.sender))
    with np.load(frozen / "validation-scores.npz") as saved:
        before = saved[LINKED]
    whole = inputs.load(derived, KNOWN, train.DATA_SEED)
    # The two loads order payments differently inside a minute, so both are put in file order.
    left, right = np.argsort(joined.kept[held]), np.argsort(whole.kept[held])
    if not np.array_equal(joined.kept[held][left], whole.kept[held][right]):
        raise RuntimeError("The joined payments are not the same payments")
    after = tree_scores(joblib.load(frozen / TREES_FILE), joined, held)
    return all(np.array_equal(a[left], b[right]) for a, b in zip(after, before, strict=True))


if __name__ == "__main__":
    sys.exit(main())

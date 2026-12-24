"""Do neighbours help the simpler models? Scored on held-out training accounts only.

    uv run python -m muleit.models.compare_neighbours --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived --links real

Then the control, which shuffles who is linked to whom and must lose any gain:

    uv run python -m muleit.models.compare_neighbours --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived --links shuffled --real-run <run ID of the first>

Groups are kept in one fold, so nobody is scored by a model that saw the rest of their group.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from muleit.eval.detection import ALERTS, compare, curve, evaluate, ranking
from muleit.eval.runs import save_run, start_run
from muleit.models import boosted, crossval, logistic, rules
from muleit.models.dataset import VERSIONS, Rows, load
from muleit.models.graph_checks import TIGHT
from muleit.models.graph_data import NEIGHBOUR_INPUTS
from muleit.models.last_file import reveals_file

SEEDS = [1, 2, 3]
MODELS = ("rules", "logistic regression", "trees")


def add_neighbours(parts: list[Rows], folder: Path, kind: str) -> list[Rows]:
    return [
        rows.adding(
            pq.read_table(folder / f"neighbours-{kind}-{rows.day}.parquet"), NEIGHBOUR_INPUTS
        )
        for rows in parts
    ]


def fold_groups(derived: Path, days: list) -> dict[str, str]:
    """Real groups from every training date. All versions of the inputs use the same folds."""
    tables = [pq.read_table(derived / f"neighbours-real-{day}.parquet") for day in days]
    return crossval.together(
        [
            dict(zip(t["account_id"].to_pylist(), t["group"].to_pylist(), strict=True))
            for t in tables
        ]
    )


def score(model: str, parts: list[Rows], groups: dict, threads: int) -> tuple[np.ndarray, dict]:
    """Choose a setting on held-out accounts, and return that setting's held-out scores."""
    if model == "trees":
        tried = boosted.tune(parts, SEEDS[0], threads, groups)
        best = {name: tried[0][name] for name in ("max_depth", "min_child_weight")}
        rounds = tried[0]["rounds"]
        found = boosted.held_out_scores(parts, best, (rounds,), SEEDS, threads, groups)
        return found[rounds], tried[0]
    kind, settings = {
        "rules": (rules.Rules, rules.SETTINGS),
        "logistic regression": (logistic.Logistic, logistic.SETTINGS),
    }[model]
    tried = crossval.tune(parts, kind, settings, groups)
    best = {name: value for name, value in tried[0].items() if name != "score"}
    return crossval.held_out(parts, lambda kept: kind.fit(kept, **best), groups), tried[0]


def by_group(scores: np.ndarray, rows: Rows, tight: np.ndarray) -> dict:
    """Mules found inside and outside the tight groups, at each number of alerts."""
    order = ranking(scores, rows.accounts)
    found = {
        str(alerts): {
            "mules_in_groups": int(rows.labels[order[:alerts]][tight[order[:alerts]]].sum()),
            "mules_elsewhere": int(rows.labels[order[:alerts]][~tight[order[:alerts]]].sum()),
            "alerts_in_groups": int(tight[order[:alerts]].sum()),
        }
        for alerts in ALERTS
    }
    return {
        "accounts_in_groups": int(tight.sum()),
        "mules_in_groups": int(rows.labels[tight].sum()),
        "mules_elsewhere": int(rows.labels[~tight].sum()),
        "found": found,
    }


def file_leak(rows: Rows, groups: dict[str, str]) -> dict:
    """Whether neighbour inputs alone can tell who is in part_0396."""
    only = rows.without(tuple(name for name in rows.names if name not in NEIGHBOUR_INPUTS))
    first = crossval.fold(rows.accounts, groups) == 0
    return reveals_file(only.only(~first), only.only(first))


def run_version(
    data: Path, derived: Path, kind: str, saved: Path, before: Path | None, version: str
) -> dict:
    threads = 4
    plain = load(data, derived, "train", version)
    groups = fold_groups(derived, [rows.day for rows in plain])
    last = plain[-1]
    real = pq.read_table(derived / f"neighbours-real-{last.day}.parquet")
    size = replace(last, names=(), values=np.empty((len(last.labels), 0))).adding(
        real, {"group_size": 1.0}
    )
    tight = size.column("group_size") >= TIGHT
    linked = add_neighbours(plain, derived / VERSIONS[version], kind)

    scores, chosen = {}, {}
    with threadpool_limits(threads):
        for model in MODELS:
            if before is None:
                scores[model], chosen[model] = score(model, plain, groups, threads)
            else:
                scores[model] = np.load(before / f"{version}-{model}.npy")
            name = f"{model} + {kind} links"
            scores[name], chosen[name] = score(model, linked, groups, threads)
    saved.mkdir(parents=True, exist_ok=True)
    for name, found in scores.items():
        np.save(saved / f"{version}-{name}.npy", found)

    rng = np.random.default_rng(1)
    outside = last.only(~last.in_file)
    return {
        "models": {
            name: evaluate(found, last)
            | {
                "everyone": curve(found, last, rng),
                "outside the file": curve(found[~last.in_file], outside, rng),
                "tight groups": by_group(found, last, tight),
            }
            for name, found in scores.items()
        },
        "gain_from_links": {
            model: compare(scores[f"{model} + {kind} links"], scores[model], last, rng)
            for model in MODELS
        },
        "chosen": chosen,
        "neighbour_inputs_reveal_file": file_leak(linked[-1], groups),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--links", choices=["real", "shuffled"], required=True)
    parser.add_argument("--real-run")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if (args.links == "shuffled") != bool(args.real_run):
        parser.error("--real-run goes with --links shuffled, and only with it")
    run = start_run(f"neighbours-{args.links}")
    data, derived = args.data.expanduser(), args.derived.expanduser()
    before = derived / "scores" / args.real_run if args.real_run else None
    saved = derived / "scores" / run["run_id"]
    work = partial(run_version, data, derived, args.links, saved, before)
    with ProcessPoolExecutor(2) as pool:
        result = dict(zip(VERSIONS, pool.map(work, VERSIONS), strict=True))
    record = {
        "data_source": "RBIH-NFPC-Phase-2",
        "scored_on": "held-out training accounts, last snapshot",
        "real_run": args.real_run,
        "result": result,
    }
    print(save_run(args.runs, run | record))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Is the change outside part_0396 with neighbour inputs clear, or could it be luck?

    uv run python -m muleit.models.outside_gain --data ~/muleit-data/rbih \\
        --derived ~/muleit-data/derived --real <run ID> --shuffled <run ID>

Reads scores saved by `compare_neighbours`. Trains nothing and chooses nothing.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from muleit.eval.detection import compare, curve
from muleit.eval.runs import save_run, start_run
from muleit.models.dataset import VERSIONS, load

DRAWS = 2_000


def differences(data: Path, derived: Path, real: str, shuffled: str, version: str) -> dict:
    last = load(data, derived, "train", version)[-1]
    outside = last.only(~last.in_file)

    def scores(run: str, name: str) -> np.ndarray:
        return np.load(derived / "scores" / run / f"{version}-{name}.npy")[~last.in_file]

    links = {
        "no links": scores(real, "trees"),
        "real links": scores(real, "trees + real links"),
        "shuffled links": scores(shuffled, "trees + shuffled links"),
    }
    rng = np.random.default_rng(1)
    pairs = [
        ("real links", "no links"),
        ("real links", "shuffled links"),
        ("shuffled links", "no links"),
    ]
    return {
        "accounts": len(outside.labels),
        "mules": int(outside.labels.sum()),
        "trees": {name: curve(found, outside, rng) for name, found in links.items()},
        "differences": {
            f"{first} minus {second}": compare(links[first], links[second], outside, rng, DRAWS)
            for first, second in pairs
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--derived", type=Path, required=True)
    parser.add_argument("--real", required=True)
    parser.add_argument("--shuffled", required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run = start_run("outside-gain")
    folders = args.data.expanduser(), args.derived.expanduser()
    with ProcessPoolExecutor(2) as pool:
        found = pool.map(partial(differences, *folders, args.real, args.shuffled), VERSIONS)
        result = dict(zip(VERSIONS, found, strict=True))
    record = {
        "data_source": "RBIH-NFPC-Phase-2",
        "scored_on": "held-out training accounts outside part_0396, last snapshot",
        "scores_from": [args.real, args.shuffled],
        "draws": DRAWS,
        "result": result,
    }
    print(save_run(args.runs, run | record))
    return 0


if __name__ == "__main__":
    sys.exit(main())

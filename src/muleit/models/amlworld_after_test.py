"""Two descriptions saved after AMLworld's final test. No model is scored and nothing is chosen.

    uv run python -m muleit.models.amlworld_after_test

1. How evenly the shuffle works on later days. A pair met in the earlier days keeps its false
   receiver, so if it pays again the counts no longer balance. This uses 1-8 September only.
2. The days left out of the comparison, 11-18 September, which the plan promised to describe.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.compute as pc

from muleit.data import amlworld
from muleit.eval import amlworld_split as split
from muleit.eval.runs import save_run, start_run
from muleit.models import amlworld_final as final
from muleit.models import amlworld_graph_seeds as seeds
from muleit.models import amlworld_graph_train as train
from muleit.models import amlworld_inputs as inputs
from muleit.models import amlworld_shuffle as shuffle


def balance(sender: np.ndarray, receiver: np.ndarray, false: np.ndarray) -> dict:
    """How far the shuffle changes the number of payments each account receives."""
    moving = sender != receiver
    size = int(max(receiver.max(), false.max())) + 1
    real, now = (np.bincount(end[moving], minlength=size) for end in (receiver, false))
    changed = np.abs(real - now)
    return {
        "payments": int(moving.sum()),
        # A payment that moves leaves one account short and another over, so it counts twice.
        "share_of_payments_out_of_balance": float(changed.sum() / 2 / moving.sum()),
        "accounts_paid": int((real > 0).sum()),
        "accounts_paid_a_different_number": int((changed > 0).sum()),
        "largest_change": int(changed.max()),
    }


def later_days(derived: Path, seed: int) -> dict:
    """Adds 7-8 September to 1-6 September, as the final test added 9-10 to 1-8."""
    early = inputs.load(derived, ["train"], train.DATA_SEED)
    joined, _ = final.with_later_days(derived, early, ["train"], "validation", train.DATA_SEED)
    size = len(early.sender)
    false, _ = shuffle.with_false_links(joined, seed, already=size)
    parts = {"earlier_days": slice(None, size), "added_days": slice(size, None)}
    return {
        name: balance(joined.sender[p], joined.receiver[p], false.receiver[p])
        for name, p in parts.items()
    }


def left_out_days(raw: Path) -> dict:
    days = pc.day(amlworld.load(raw)["time"]).to_numpy()
    left_out = days > split.DAYS["test"][-1]
    days, labels = days[left_out], amlworld.load_labels(raw).to_numpy()[left_out]
    return {
        "payments": len(days),
        "laundering": int(labels.sum()),
        "by_day": {
            f"{day} September": {
                "payments": int((days == day).sum()),
                "laundering": int(labels[days == day].sum()),
            }
            for day in np.unique(days).tolist()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=train.HOME / "amlworld" / amlworld.FILE)
    parser.add_argument("--derived", type=Path, default=train.HOME / "derived/amlworld")
    args = parser.parse_args()
    if not split.LOG.exists():
        raise RuntimeError("The final test comes first")
    run = start_run("amlworld-after-test") | {
        "data_source": "IBM AMLworld HI-Small (synthetic)",
        "shuffle_balance": {
            f"shuffle {seed}": later_days(args.derived, seed) for seed in seeds.SHUFFLES
        },
        "left_out_days": left_out_days(args.raw),
    }
    print(save_run(Path("runs"), run))
    return 0


if __name__ == "__main__":
    sys.exit(main())

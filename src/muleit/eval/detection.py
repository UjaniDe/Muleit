"""Scores for mule detection.

Accuracy is never reported: with mules this rare, calling everyone innocent scores about 99%.
"""

import hashlib
import math


def share_interval(found: int, total: int) -> tuple[float, float]:
    """A 95% interval for a share (Wilson's), which still works when nothing was found."""
    z = 1.96
    share = found / total
    scale = 1 + z * z / total
    middle = (share + z * z / (2 * total)) / scale
    margin = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total)) / scale
    return max(0.0, middle - margin), min(1.0, middle + margin)


def top_alerts(scores: dict[str, float], labels: dict[str, int], alerts: int = 100) -> dict:
    """Mules among the highest-scored accounts, and how many times better than picking at random.

    The comparison is with this set's own mule rate, because the sets differ.
    """
    if len(labels) < alerts:
        raise ValueError("Fewer accounts than alerts")

    def place(account: str) -> tuple[float, str]:
        # Ties are settled by a hash, so neither file order nor account number can help.
        return -scores[account], hashlib.sha256(account.encode()).hexdigest()

    chosen = sorted(labels, key=place)[:alerts]
    found = sum(labels[account] for account in chosen)
    rate = sum(labels.values()) / len(labels)
    low, high = share_interval(found, alerts)
    return {
        "alerts": alerts,
        "mules": found,
        "set_rate_percent": round(100 * rate, 2),
        "times_better": round(found / alerts / rate, 2),
        "times_better_low": round(low / rate, 2),
        "times_better_high": round(high / rate, 2),
    }

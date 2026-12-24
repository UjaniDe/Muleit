"""Logistic regression: one weight for each input, added up. The second baseline."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler

from muleit.models.dataset import Rows, apply, balance

SETTINGS = tuple(
    {"scale": scale, "penalty": penalty}
    for scale, penalty in product(("log", "rank"), (1.0, 10.0, 100.0, 1000.0))
)


def shrink(values: np.ndarray) -> np.ndarray:
    """Brings huge sums of money closer to the rest, and keeps their sign."""
    return np.sign(values) * np.log1p(np.abs(values))


@dataclass(frozen=True)
class Logistic:
    steps: Pipeline

    @classmethod
    def fit(cls, parts: list[Rows], scale: str, penalty: float) -> "Logistic":
        """Everything, including the scaling, is learned from these rows only."""
        in_file = np.concatenate([rows.in_file for rows in parts])
        labels = np.concatenate([rows.labels for rows in parts])
        spread = {
            "log": FunctionTransformer(shrink),
            "rank": QuantileTransformer(output_distribution="normal", random_state=0),
        }[scale]
        steps = make_pipeline(
            spread,
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            # Mules are so rare that a looser tolerance stops after ten steps, far from finished.
            LogisticRegression(alpha=penalty, max_iter=1_000, tol=1e-5),
        )
        weight = apply(balance(in_file, labels), in_file, labels)
        values = np.concatenate([rows.values for rows in parts]).astype(np.float64)
        return cls(steps.fit(values, labels, logisticregression__sample_weight=weight))

    def score(self, rows: Rows) -> np.ndarray:
        return self.steps.decision_function(rows.values.astype(np.float64))

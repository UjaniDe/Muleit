"""Boosted trees that say how likely a payment is to carry stolen money."""

from collections.abc import Sequence
from itertools import product

import numpy as np
import xgboost as xgb

SETTINGS = tuple(
    {"max_depth": depth, "min_child_weight": child} for depth, child in product((3, 6), (5, 50))
)
ROUNDS = 300
THREADS = 6


def train(
    values: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    settings: dict,
    names: Sequence[str],
) -> xgb.Booster:
    options = {
        "objective": "binary:logistic",
        "eta": 0.05,
        "subsample": 0.7,
        "colsample_bytree": 0.7,
        "seed": 0,
        "nthread": THREADS,
        **settings,
    }
    return xgb.train(
        options, xgb.DMatrix(values, labels, weight=weights, feature_names=list(names)), ROUNDS
    )


def predict(model: xgb.Booster, values: np.ndarray) -> np.ndarray:
    return model.predict(xgb.DMatrix(values, feature_names=model.feature_names, nthread=THREADS))

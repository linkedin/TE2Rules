"""
This file contains shared pytest fixtures: synthetic datasets and
a factory for training the tree ensemble models supported by te2rules.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from xgboost import XGBClassifier, XGBRFClassifier


def pytest_configure(config: Any) -> None:
    config.addinivalue_line("markers", "slow: marks tests as slow")


MODEL_CLASSES = {
    "gbc": GradientBoostingClassifier,
    "rf": RandomForestClassifier,
    "xgb": XGBClassifier,
    "xgbrf": XGBRFClassifier,
}


def make_dataset(
    name: str,
) -> Tuple[pd.DataFrame | List[List[float]], List[int], List[str]]:
    """
    Builds a small synthetic binary classification dataset.
    Returns X, y and feature names.
    """
    weights = [0.9, 0.1] if name == "imbalanced" else [0.5, 0.5]
    x, y = make_classification(
        n_samples=300,
        n_features=5,
        n_informative=3,
        n_redundant=1,
        weights=weights,
        random_state=42,
    )
    if name == "wide_range":
        # thresholds will be negative and above 10
        x = x * 10.0

    if name == "named_columns":
        feature_names = ["close_15m", "open_15m", "high_1h", "low_1h", "volume_1d"]
        return pd.DataFrame(x, columns=feature_names), y.tolist(), feature_names

    feature_names = ["f" + str(i) for i in range(x.shape[1])]
    return x.tolist(), y.tolist(), feature_names


DATASET_NAMES = ["balanced", "imbalanced", "wide_range", "named_columns"]
DATASETS = {name: make_dataset(name) for name in DATASET_NAMES}


@pytest.fixture(params=DATASET_NAMES)
def dataset(request: Any) -> Tuple[str, Any, List[int], List[str]]:
    """
    Fixture that yields (name, X, y, feature_names) for each dataset.
    """
    x, y, feature_names = DATASETS[request.param]
    return request.param, x, y, feature_names


@pytest.fixture
def named_columns_dataset() -> Tuple[str, Any, List[int], List[str]]:
    """
    Fixture that yields (name, X, y, feature_names) for the named_columns
    dataset only, for tests that need a model trained on named columns.
    """
    x, y, feature_names = DATASETS["named_columns"]
    return "named_columns", x, y, feature_names


@pytest.fixture
def model_factory() -> Callable[..., Any]:
    """
    Fixture that returns a function to train a supported model
    by name ("gbc", "rf", "xgb", "xgbrf") with the given hyperparameters.
    """

    def make_model(name: str, x: Any, y: List[int], params: Dict[str, Any]) -> Any:
        np.random.seed(42)
        model = MODEL_CLASSES[name](random_state=42, **params)
        model.fit(x, y)
        return model

    return make_model

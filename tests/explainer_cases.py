"""
This file contains the explainer cases shared by the snapshot and invariant
tests, and helpers that evaluate rule strings independently of te2rules.
"""
import json
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from conftest import DATASETS

from te2rules.explainer import ModelExplainer

MODEL_CONFIGS = {
    "gbc": {"max_depth": 3, "n_estimators": 10},
    "rf": {"max_depth": 3, "n_estimators": 10},
    "xgb": {"max_depth": 3, "n_estimators": 10},
}

EXPLAIN_PARAMS: List[Dict[str, Any]] = [
    {},
    {"min_precision": 0.8},
    {"num_stages": 2},
    {"jaccard_threshold": 0.5},
]

# Only XGB maps DataFrame column names to split names, so named_columns
# is only explained with XGB.
CASES = [
    (dataset_name, model_name, explain_params)
    for dataset_name in DATASETS
    for model_name in MODEL_CONFIGS
    for explain_params in EXPLAIN_PARAMS
    if dataset_name != "named_columns" or model_name == "xgb"
]


def case_id(dataset_name: str, model_name: str, explain_params: Dict[str, Any]) -> str:
    params = "-".join(k + "=" + str(v) for k, v in sorted(explain_params.items()))
    return "-".join([dataset_name, model_name, params or "default"])


def run_case(
    dataset_name: str,
    model_name: str,
    explain_params: Dict[str, Any],
    model_factory: Callable[..., Any],
) -> Tuple[ModelExplainer, List[List[float]], List[int]]:
    """
    Trains the model for a case and runs explain() on the training data
    with the model's predictions. Returns the explainer, X and y.
    """
    x, y, feature_names = DATASETS[dataset_name]
    model = model_factory(model_name, x, y, MODEL_CONFIGS[model_name])
    x_list = np.asarray(x, dtype=float).tolist()
    y_pred = [int(v) for v in model.predict(x)]
    explainer = ModelExplainer(model=model, feature_names=feature_names)
    explainer.explain(X=x_list, y=y_pred, **explain_params)
    return explainer, x_list, y_pred


def rule_mask(rule: str, x: List[List[float]], feature_names: List[str]) -> np.ndarray:
    """
    Evaluates a rule string such as "f0 <= 0.5 & f1 > 2.0" on x and returns
    a boolean mask of the rows that satisfy it. The threshold and operator
    are taken from the right of each term, so feature names may contain
    spaces and symbols.
    """
    data = np.asarray(x, dtype=float)
    mask = np.ones(len(data), dtype=bool)
    for term in rule.split(" & "):
        feature, op, threshold = term.rsplit(" ", 2)
        column = data[:, feature_names.index(feature)]
        value = float(threshold)
        if op == "<=":
            mask &= column <= value
        elif op == "<":
            mask &= column < value
        elif op == ">":
            mask &= column > value
        elif op == ">=":
            mask &= column >= value
        else:
            raise ValueError("Unknown operator " + op + " in rule " + rule)
    return mask


def to_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True)

"""
This file contains fidelity tests for the adapters in te2rules.adapter.
For every supported model, dataset and hyperparameter set, the adapted
te2rules tree ensemble must score every row like the original model.
"""
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pytest

from te2rules.adapter import (
    ScikitGradientBoostingClassifierAdapter,
    ScikitRandomForestClassifierAdapter,
    XgboostXGBClassifierAdapter,
)

ADAPTERS = {
    "gbc": ScikitGradientBoostingClassifierAdapter,
    "rf": ScikitRandomForestClassifierAdapter,
    "xgb": XgboostXGBClassifierAdapter,
    "xgbrf": XgboostXGBClassifierAdapter,
}

MODEL_PARAMS = [
    pytest.param("gbc", {"max_depth": 1, "n_estimators": 1}, id="gbc-stump"),
    pytest.param(
        "gbc",
        {"max_depth": 3, "n_estimators": 10, "learning_rate": 0.1},
        id="gbc-depth3",
    ),
    pytest.param(
        "gbc",
        {"max_depth": 6, "n_estimators": 100, "learning_rate": 0.5},
        id="gbc-depth6-100trees",
    ),
    pytest.param(
        "gbc",
        {"max_depth": 2, "n_estimators": 30, "learning_rate": 0.01},
        id="gbc-low-lr",
    ),
    pytest.param(
        "gbc",
        {"max_depth": 3, "n_estimators": 20, "max_features": "sqrt"},
        id="gbc-max-features",
    ),
    pytest.param("rf", {"max_depth": 1, "n_estimators": 1}, id="rf-stump"),
    pytest.param("rf", {"max_depth": 3, "n_estimators": 10}, id="rf-depth3"),
    pytest.param("rf", {"max_depth": 6, "n_estimators": 100}, id="rf-depth6-100trees"),
    pytest.param(
        "rf",
        {"max_depth": 4, "n_estimators": 20, "class_weight": "balanced"},
        id="rf-class-weight",
    ),
    pytest.param(
        "rf",
        {"max_depth": 4, "n_estimators": 20, "max_features": 2},
        id="rf-max-features",
    ),
    pytest.param("xgb", {"max_depth": 1, "n_estimators": 1}, id="xgb-stump"),
    pytest.param(
        "xgb",
        {"max_depth": 3, "n_estimators": 10, "learning_rate": 0.3},
        id="xgb-depth3",
    ),
    pytest.param(
        "xgb",
        {"max_depth": 6, "n_estimators": 100, "learning_rate": 0.1},
        id="xgb-depth6-100trees",
    ),
    pytest.param(
        "xgb",
        {"max_depth": 2, "n_estimators": 30, "learning_rate": 0.01},
        id="xgb-low-lr",
    ),
    pytest.param(
        "xgb",
        {"max_depth": 3, "n_estimators": 10, "base_score": 0.2},
        id="xgb-base-score",
    ),
    pytest.param("xgbrf", {"max_depth": 1, "n_estimators": 1}, id="xgbrf-stump"),
    pytest.param("xgbrf", {"max_depth": 3, "n_estimators": 10}, id="xgbrf-depth3"),
    pytest.param(
        "xgbrf", {"max_depth": 6, "n_estimators": 100}, id="xgbrf-depth6-100trees"
    ),
    pytest.param(
        "xgbrf",
        {"max_depth": 3, "n_estimators": 10, "base_score": 0.2},
        id="xgbrf-base-score",
    ),
]


@pytest.mark.slow
@pytest.mark.parametrize("model_name, params", MODEL_PARAMS)
def test_adapter_fidelity(
    model_name: str,
    params: Dict[str, Any],
    dataset: Tuple[str, Any, List[int], List[str]],
    model_factory: Callable[..., Any],
) -> None:
    """
    Fidelity test for te2rules.adapter adapters: scores of the adapted
    tree ensemble match predict_proba within 1e-6 and labels are identical.
    """
    _, x, y, feature_names = dataset
    model = model_factory(model_name, x, y, params)
    model_scores = model.predict_proba(x)[:, 1]
    model_labels = model.predict(x)

    adapted_model = ADAPTERS[model_name](model, feature_names).random_forest
    adapted_model.get_rules(np.asarray(x, dtype=float).tolist())
    adapted_model_scores = adapted_model.get_scores()
    adapted_model_labels = [
        adapted_model._thresholding_function(s) for s in adapted_model_scores
    ]

    assert len(model_scores) == len(adapted_model_scores)
    for i in range(len(model_scores)):
        assert abs(model_scores[i] - adapted_model_scores[i]) < 10 ** (-6)
        assert model_labels[i] == adapted_model_labels[i]


def test_xgb_adapter_rejects_feature_names_of_wrong_length(
    named_columns_dataset: Tuple[str, Any, List[int], List[str]],
    model_factory: Callable[..., Any],
) -> None:
    """
    The XGB adapter raises when feature_names has a different length
    than the columns the model was trained on.
    """
    _, x, y, feature_names = named_columns_dataset
    model = model_factory("xgb", x, y, {"max_depth": 2, "n_estimators": 2})
    with pytest.raises(ValueError, match="does not match the number of features"):
        XgboostXGBClassifierAdapter(model, feature_names[:-1])


def test_xgb_adapter_warns_on_renamed_features(
    named_columns_dataset: Tuple[str, Any, List[int], List[str]],
    model_factory: Callable[..., Any],
) -> None:
    """
    The XGB adapter warns when feature_names differ from the training
    column names, and still matches features by position.
    """
    _, x, y, feature_names = named_columns_dataset
    model = model_factory("xgb", x, y, {"max_depth": 2, "n_estimators": 2})
    renamed = ["x" + str(i) for i in range(len(feature_names))]
    with pytest.warns(UserWarning, match="matched by position"):
        adapted_model = XgboostXGBClassifierAdapter(model, renamed).random_forest
    adapted_model.get_rules(np.asarray(x, dtype=float).tolist())
    model_scores = model.predict_proba(x)[:, 1]
    adapted_model_scores = adapted_model.get_scores()
    for i in range(len(model_scores)):
        assert abs(model_scores[i] - adapted_model_scores[i]) < 10 ** (-6)


def test_xgb_adapter_rejects_unknown_split_name(
    named_columns_dataset: Tuple[str, Any, List[int], List[str]],
    model_factory: Callable[..., Any],
) -> None:
    """
    The XGB adapter raises a clear error when a split name in the dump
    is not one of the booster's feature names.
    """
    _, x, y, feature_names = named_columns_dataset
    model = model_factory("xgb", x, y, {"max_depth": 2, "n_estimators": 2})
    adapter = XgboostXGBClassifierAdapter(model, feature_names)
    tree_dict = {
        "split": "not_a_feature",
        "split_condition": 0.0,
        "children": [{"leaf": 0.1}, {"leaf": -0.1}],
    }
    with pytest.raises(ValueError, match="Unknown split feature 'not_a_feature'"):
        adapter._build_tree(tree_dict)

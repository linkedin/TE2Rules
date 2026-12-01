"""
This file contains regression tests for issues reported on GitHub
and bugs found during review. Each test reproduces one failure.
"""
from typing import Any, Callable, List, Tuple

import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from te2rules.adapter import (
    ScikitDecisionTreeClassifierAdapter,
    ScikitGradientBoostingClassifierAdapter,
    ScikitRandomForestClassifierAdapter,
    XgboostXGBClassifierAdapter,
)
from te2rules.explainer import ModelExplainer, RuleBuilder
from te2rules.rule import Rule
from te2rules.tree import DecisionTree, LeafNode, RandomForest, TreeNode

tree_0 = DecisionTree(
    TreeNode("f0", 0.5),
    left=DecisionTree(LeafNode(0.0)),
    right=DecisionTree(LeafNode(1.0)),
)
random_forest = RandomForest(
    [tree_0], weight=1.0, bias=0.0, feature_names=["f0"], activation="sigmoid"
)
rule_builder = RuleBuilder(random_forest=random_forest)


@pytest.mark.parametrize(
    "decision_rule, shortened_rule",
    [
        pytest.param(["f0 <= 10.5", "f0 <= 9.5"], ["f0 <= 9.5"], id="less-than"),
        pytest.param(["f0 > 9.5", "f0 > 10.5"], ["f0 > 10.5"], id="greater-than"),
        pytest.param(
            ["f0 <= -1.5", "f0 <= -10.5"], ["f0 <= -10.5"], id="negative-less-than"
        ),
        pytest.param(
            ["f0 > -10.5", "f0 > -1.5"], ["f0 > -1.5"], id="negative-greater-than"
        ),
    ],
)
def test_shorten_numeric_ordering(
    decision_rule: List[str], shortened_rule: List[str]
) -> None:
    """
    Regression test for te2rules.explainer.RuleBuilder._shorten():
    of two bounds on the same feature, the numerically tighter one is kept.
    """
    rule = Rule(decision_rule=decision_rule, decision_support=[0], identity=["0_1"])
    shortened = rule_builder._shorten([rule])
    assert shortened[0].decision_rule == shortened_rule


x_train, y_train = make_classification(
    n_samples=200, n_features=4, n_informative=3, n_redundant=1, random_state=42
)
x_train = x_train.tolist()
model = GradientBoostingClassifier(n_estimators=3, max_depth=2, random_state=42)
model.fit(x_train, y_train)
model_pred = model.predict(x_train).tolist()


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("a-b", id="hyphen"),
        pytest.param("a_1.5", id="dot"),
    ],
)
def test_special_character_feature_names(name: str) -> None:
    """
    Regression test for #1 and #12: feature names with special characters
    give the same rules and predictions as plain feature names.
    """
    plain_names = ["f" + str(i) for i in range(4)]
    special_names = [name + "_" + str(i) for i in range(4)]

    plain_explainer = ModelExplainer(model=model, feature_names=plain_names)
    plain_rules = plain_explainer.explain(X=x_train, y=model_pred)

    special_explainer = ModelExplainer(model=model, feature_names=special_names)
    special_rules = special_explainer.explain(X=x_train, y=model_pred)

    assert len(special_rules) == len(plain_rules) > 0
    assert any(name in r for r in special_rules)
    assert special_explainer.predict(x_train) == plain_explainer.predict(x_train)


x_multiclass, y_multiclass = make_classification(
    n_samples=150,
    n_features=4,
    n_informative=3,
    n_redundant=1,
    n_classes=3,
    random_state=42,
)


@pytest.mark.parametrize("model_name", ["gbc", "rf", "xgb", "xgbrf"])
def test_multiclass_model_is_rejected(
    model_name: str, model_factory: Callable[..., Any]
) -> None:
    """
    Regression test: ModelExplainer only supports binary classifiers, so
    a model trained on 3 classes is rejected with a clear ValueError.
    """
    model = model_factory(
        model_name,
        x_multiclass,
        y_multiclass.tolist(),
        {"max_depth": 2, "n_estimators": 3},
    )
    with pytest.raises(ValueError, match="binary"):
        ModelExplainer(model=model, feature_names=["f0", "f1", "f2", "f3"])


MULTICLASS_ADAPTERS = {
    "gbc": ScikitGradientBoostingClassifierAdapter,
    "rf": ScikitRandomForestClassifierAdapter,
    "xgb": XgboostXGBClassifierAdapter,
    "xgbrf": XgboostXGBClassifierAdapter,
}


@pytest.mark.parametrize("model_name", ["gbc", "rf", "xgb", "xgbrf"])
def test_multiclass_model_is_rejected_by_adapter(
    model_name: str, model_factory: Callable[..., Any]
) -> None:
    """
    Regression test: the te2rules.adapter adapters only support binary
    classifiers, so a model trained on 3 classes is rejected with a clear
    ValueError when an adapter is used directly, without ModelExplainer.
    """
    model = model_factory(
        model_name,
        x_multiclass,
        y_multiclass.tolist(),
        {"max_depth": 2, "n_estimators": 3},
    )
    with pytest.raises(ValueError, match="Only binary classifiers"):
        MULTICLASS_ADAPTERS[model_name](model, ["f0", "f1", "f2", "f3"])


def test_multiclass_decision_tree_is_rejected_by_adapter() -> None:
    """
    Regression test: te2rules.adapter.ScikitDecisionTreeClassifierAdapter
    rejects a tree trained on 3 classes with a ValueError, instead of an
    assert that is skipped under python -O.
    """
    tree = DecisionTreeClassifier(max_depth=2, random_state=42)
    tree.fit(x_multiclass, y_multiclass)
    with pytest.raises(ValueError, match="Only binary classifiers"):
        ScikitDecisionTreeClassifierAdapter(tree, ["f0", "f1", "f2", "f3"])


def test_xgb_non_logistic_objective_is_rejected() -> None:
    """
    Regression test: te2rules.adapter.XgboostXGBClassifierAdapter applies a
    sigmoid to the sum of the tree leaves, which is only correct for the
    binary:logistic objective, so binary models with other objectives
    are rejected with a ValueError.
    """
    x, y = make_classification(
        n_samples=150, n_features=4, n_informative=3, n_redundant=1, random_state=42
    )
    model = XGBClassifier(
        max_depth=2, n_estimators=3, objective="binary:logitraw", random_state=42
    )
    model.fit(x, y)
    with pytest.raises(ValueError, match="binary:logistic objective"):
        XgboostXGBClassifierAdapter(model, ["f0", "f1", "f2", "f3"])
    with pytest.raises(ValueError, match="binary:logistic objective"):
        ModelExplainer(model=model, feature_names=["f0", "f1", "f2", "f3"])


def train_named_columns_model(
    named_columns_dataset: Tuple[str, Any, List[int], List[str]],
    model_factory: Callable[..., Any],
) -> Tuple[Any, Any, List[int], List[str]]:
    """
    Trains XGB on the named_columns DataFrame. Returns the model,
    the DataFrame, the model predictions and the feature names.
    """
    _, x, y, feature_names = named_columns_dataset
    model = model_factory("xgb", x, y, {"max_depth": 2, "n_estimators": 3})
    model_pred = [int(v) for v in model.predict(x)]
    return model, x, model_pred, feature_names


@pytest.mark.parametrize("rows", [slice(None), slice(100, None)], ids=["all", "slice"])
def test_explain_dataframe_input(
    rows: slice,
    named_columns_dataset: Tuple[str, Any, List[int], List[str]],
    model_factory: Callable[..., Any],
) -> None:
    """
    Regression test for #2 and #5: explain() on a DataFrame, or on a slice
    of one whose index doesn't start at 0, gives the same rules as on a list.
    """
    model, x, model_pred, feature_names = train_named_columns_model(
        named_columns_dataset, model_factory
    )
    x_rows = x.iloc[rows]
    y_rows = model_pred[rows]

    list_explainer = ModelExplainer(model=model, feature_names=feature_names)
    list_rules = list_explainer.explain(X=x_rows.values.tolist(), y=y_rows)
    dataframe_explainer = ModelExplainer(model=model, feature_names=feature_names)
    dataframe_rules = dataframe_explainer.explain(X=x_rows, y=y_rows)
    assert dataframe_rules == list_rules


@pytest.mark.parametrize("rows", [slice(None), slice(100, None)], ids=["all", "slice"])
def test_dataframe_input_after_explain(
    rows: slice,
    named_columns_dataset: Tuple[str, Any, List[int], List[str]],
    model_factory: Callable[..., Any],
) -> None:
    """
    Regression test for #2 and #5: predict(), get_fidelity() and
    explain_instance_with_rules() on a DataFrame, or on a slice of one,
    give the same result as on a list.
    """
    model, x, model_pred, feature_names = train_named_columns_model(
        named_columns_dataset, model_factory
    )
    model_explainer = ModelExplainer(model=model, feature_names=feature_names)
    model_explainer.explain(X=x.values.tolist(), y=model_pred)
    x_rows = x.iloc[rows]
    x_rows_list = x_rows.values.tolist()
    y_rows = model_pred[rows]

    assert model_explainer.predict(x_rows) == model_explainer.predict(x_rows_list)
    assert model_explainer.get_fidelity(x_rows, y_rows) == (
        model_explainer.get_fidelity(x_rows_list, y_rows)
    )
    assert model_explainer.explain_instance_with_rules(x_rows) == (
        model_explainer.explain_instance_with_rules(x_rows_list)
    )


def test_dataframe_columns_are_matched_by_name(
    named_columns_dataset: Tuple[str, Any, List[int], List[str]],
    model_factory: Callable[..., Any],
) -> None:
    """
    Regression test: predict() on a DataFrame with its columns in a different
    order than feature_names gives the same result as in the original order.
    """
    model, x, model_pred, feature_names = train_named_columns_model(
        named_columns_dataset, model_factory
    )
    model_explainer = ModelExplainer(model=model, feature_names=feature_names)
    model_explainer.explain(X=x.values.tolist(), y=model_pred)

    reordered = x[feature_names[::-1]]
    assert model_explainer.predict(reordered) == model_explainer.predict(x)


def test_dataframe_with_unknown_column_is_rejected(
    named_columns_dataset: Tuple[str, Any, List[int], List[str]],
    model_factory: Callable[..., Any],
) -> None:
    """
    Regression test: predict() on a DataFrame whose columns don't match
    feature_names raises a ValueError instead of silently using the
    columns by position.
    """
    model, x, model_pred, feature_names = train_named_columns_model(
        named_columns_dataset, model_factory
    )
    model_explainer = ModelExplainer(model=model, feature_names=feature_names)
    model_explainer.explain(X=x.values.tolist(), y=model_pred)

    renamed = x.rename(columns={feature_names[0]: "not_a_feature"})
    with pytest.raises(ValueError):
        model_explainer.predict(renamed)


def test_series_labels_and_extra_columns(
    named_columns_dataset: Tuple[str, Any, List[int], List[str]],
    model_factory: Callable[..., Any],
) -> None:
    """
    Regression test for #2 and #5: explain() and get_fidelity() accept
    labels as a pandas Series slice whose index doesn't start at 0, and
    DataFrame columns that are not feature names are ignored.
    """
    model, x, model_pred, feature_names = train_named_columns_model(
        named_columns_dataset, model_factory
    )
    x_rows = x.iloc[100:]
    y_rows = model_pred[100:]
    y_series = pd.Series(model_pred, index=x.index).iloc[100:]

    list_explainer = ModelExplainer(model=model, feature_names=feature_names)
    list_rules = list_explainer.explain(X=x_rows.values.tolist(), y=y_rows)

    with_extra = x_rows.assign(extra_column=1.0)
    series_explainer = ModelExplainer(model=model, feature_names=feature_names)
    assert series_explainer.explain(X=with_extra, y=y_series) == list_rules
    assert series_explainer.get_fidelity(with_extra, y_series) == (
        list_explainer.get_fidelity(x_rows.values.tolist(), y_rows)
    )
    assert series_explainer.predict(with_extra) == list_explainer.predict(x_rows)

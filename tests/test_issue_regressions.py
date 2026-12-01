"""
This file contains regression tests for issues reported on GitHub
and bugs found during review. Each test reproduces one failure.
"""
from typing import List

import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier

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

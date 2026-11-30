"""
This file contains regression tests for issues reported on GitHub
and bugs found during review. Each test reproduces one failure.
"""
from typing import List

import pytest

from te2rules.explainer import RuleBuilder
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

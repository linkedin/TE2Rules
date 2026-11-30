"""
This file contains unit tests for the internal helper methods of
te2rules.explainer.RuleBuilder and te2rules.explainer.ModelExplainer.
"""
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


def make_rule(decision_rule: list, decision_support: list, identity: list) -> Rule:
    return Rule(
        decision_rule=decision_rule,
        decision_support=decision_support,
        identity=identity,
    )


def test_shorten() -> None:
    """
    Unit test for te2rules.explainer.RuleBuilder._shorten()
    """
    rules = [
        make_rule(["f1 <= 0.5", "f1 <= 0.3"], [0], ["0_1"]),
        make_rule(["f1 <= 0.5", "f1 < 0.5"], [0], ["0_1"]),
        make_rule(["f1 < 0.5", "f1 <= 0.5"], [0], ["0_1"]),
        make_rule(["f1 > 0.5", "f1 > 0.7", "f2 <= 1.5"], [0], ["0_1"]),
        make_rule(["f1 >= 0.5", "f1 > 0.5"], [0], ["0_1"]),
        make_rule(["f1 > 0.5", "f1 <= 0.9"], [0], ["0_1"]),
    ]
    shortened = rule_builder._shorten(rules)
    assert len(shortened) == 6
    assert set(shortened[0].decision_rule) == set(["f1 <= 0.3"])
    assert set(shortened[1].decision_rule) == set(["f1 < 0.5"])
    assert set(shortened[2].decision_rule) == set(["f1 < 0.5"])
    assert set(shortened[3].decision_rule) == set(["f1 > 0.7", "f2 <= 1.5"])
    assert set(shortened[4].decision_rule) == set(["f1 > 0.5"])
    assert set(shortened[5].decision_rule) == set(["f1 > 0.5", "f1 <= 0.9"])


def test_deduplicate() -> None:
    """
    Unit test for te2rules.explainer.RuleBuilder._deduplicate()
    """
    rules = [
        make_rule(["f0 > 0.5"], [0, 1], ["0_1"]),
        make_rule(["f1 > 0.5"], [1, 2], ["0_2"]),
        make_rule(["f0 > 0.5"], [0, 1], ["1_1"]),
    ]
    dedup_rules = rule_builder._deduplicate(rules)
    assert [str(r) for r in dedup_rules] == ["f0 > 0.5", "f1 > 0.5"]
    assert set(dedup_rules[0].identity) == set(["0_1", "1_1"])
    assert set(dedup_rules[1].identity) == set(["0_2"])


def test_prune() -> None:
    """
    Unit test for te2rules.explainer.RuleBuilder._prune()
    """
    rules = [
        make_rule(["f0 > 0.5"], [0, 1], ["0_1"]),
        make_rule(["f1 > 0.5"], [2, 3], ["0_2"]),
        make_rule(["f2 > 0.5"], [], ["0_3"]),
        make_rule(["f3 > 0.5"], [1, 3], ["0_4"]),
    ]
    pruned_rules = rule_builder._prune(rules, positives=[1])
    assert [str(r) for r in pruned_rules] == ["f0 > 0.5", "f3 > 0.5"]
    assert rule_builder._prune(rules, positives=[]) == []


def test_rules_to_cover_positives() -> None:
    """
    Unit test for te2rules.explainer.RuleBuilder._rules_to_cover_positives()
    """
    rule_builder.solution_rules = [
        make_rule(["f0 > 0.5", "f1 > 0.5"], [0, 1, 2], ["0_1"]),
        make_rule(["f0 > 0.5"], [0, 1, 2], ["0_2"]),
        make_rule(["f2 > 0.5", "f3 > 0.5"], [3], ["0_3"]),
        make_rule(["f2 > 0.5"], [2, 3], ["0_4"]),
        make_rule(["f4 > 0.5"], [5], ["0_5"]),
    ]
    rule_builder._rules_to_cover_positives(positives=[0, 1, 2, 3])
    # highest coverage first, ties broken by fewer terms;
    # rules covering no positives are never selected.
    assert [str(r) for r in rule_builder.solution_rules] == [
        "f0 > 0.5",
        "f2 > 0.5",
    ]


def test_explain_instance_with_rules() -> None:
    """
    Unit test for te2rules.explainer.ModelExplainer.explain_instance_with_rules()
    """
    model_explainer = ModelExplainer.__new__(ModelExplainer)
    model_explainer.feature_names = ["f0", "f1"]
    model_explainer.rules = ["f0 > 0.5"]
    model_explainer.longer_rules = ["f0 > 0.5", "f1 > 0.5"]

    X = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]

    explanations = model_explainer.explain_instance_with_rules(X)
    assert explanations == [[], ["f0 > 0.5"], ["f1 > 0.5"], ["f0 > 0.5", "f1 > 0.5"]]

    explanations = model_explainer.explain_instance_with_rules(
        X, explore_all_rules=False
    )
    assert explanations == [[], ["f0 > 0.5"], [], ["f0 > 0.5"]]

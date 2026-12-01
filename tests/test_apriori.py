"""
This file contains tests for the Apriori stages of
te2rules.explainer.RuleBuilder. From stage 3 onwards, a k-tree candidate
is formed by joining two (k-1)-tree candidates whose identities share
k-2 tree nodes. These tests use hand-built trees, so that the stage at
which each rule must be found is known.
"""
import itertools
import random
from typing import Dict, List, Set

import numpy as np
import pytest

from te2rules.explainer import RuleBuilder
from te2rules.rule import Rule
from te2rules.tree import DecisionTree, LeafNode, RandomForest, TreeNode


def make_stump(feature: str) -> DecisionTree:
    """
    Tree with a single split on feature at 0.5.
    """
    return DecisionTree(
        TreeNode(feature, 0.5),
        left=DecisionTree(LeafNode(0.0)),
        right=DecisionTree(LeafNode(1.0)),
    )


def make_depth_2_tree(feature_0: str, feature_1: str) -> DecisionTree:
    """
    Tree that splits on feature_0 at 0.5, then on feature_1 at 0.5
    on both sides.
    """
    return DecisionTree(
        TreeNode(feature_0, 0.5),
        left=DecisionTree(
            TreeNode(feature_1, 0.5),
            left=DecisionTree(LeafNode(0.0)),
            right=DecisionTree(LeafNode(0.0)),
        ),
        right=DecisionTree(
            TreeNode(feature_1, 0.5),
            left=DecisionTree(LeafNode(0.0)),
            right=DecisionTree(LeafNode(0.0)),
        ),
    )


def num_trees(rule: Rule) -> int:
    """
    Fewest trees among the tree node combinations that produce the rule,
    i.e. the earliest stage at which the rule can be found.
    """
    return min(len(identity.split(",")) for identity in rule.identity)


@pytest.mark.parametrize("k", [3, 4])
def test_k_way_and_is_found_at_stage_k(k: int) -> None:
    """
    k stumps on f0..f(k-1), and a row is positive only when all k features
    are 1. With min_precision = 1.0, a rule on fewer than k features also
    covers negatives, so the only rule is the conjunction of all k stumps,
    found at stage k by joining two (k-1)-tree candidates.
    """
    feature_names = ["f" + str(i) for i in range(k)]
    # Each combination appears once, so there is exactly one positive row.
    x = [list(map(float, row)) for row in itertools.product([0, 1], repeat=k)]
    y = [int(all(row)) for row in x]

    random_forest = RandomForest(
        [make_stump(f) for f in feature_names],
        weight=1.0,
        bias=0.0,
        feature_names=feature_names,
        activation="sigmoid",
    )
    rule_builder = RuleBuilder(
        random_forest=random_forest, min_precision=1.0, jaccard_threshold=0.5
    )
    rules = rule_builder.explain(x, y)

    assert [str(r) for r in rules] == [" & ".join(f + " > 0.5" for f in feature_names)]
    assert rules[0].identity == [",".join(str(i) + "_2" for i in range(k))]
    assert [num_trees(r) for r in rule_builder.longer_rules] == [k]
    assert rule_builder.get_fidelity()[1] == pytest.approx(1.0)


def test_join_of_2_tree_rules() -> None:
    """
    Unit test for te2rules.explainer.RuleBuilder._get_join_indices() and
    te2rules.rule.Rule.join() at stage 3: a 2-tree rule joins another
    2-tree rule only when its last tree node is the other's first.
    """
    random_forest = RandomForest(
        [make_stump("f" + str(i)) for i in range(4)],
        weight=1.0,
        bias=0.0,
        feature_names=["f0", "f1", "f2", "f3"],
        activation="sigmoid",
    )
    # Every support contains row 0, an unexplained positive, so the
    # pair filter only depends on the identities.
    rules = [
        Rule(["f0 > 0.5", "f1 > 0.5"], [0, 1, 2, 3], ["0_2,1_2"]),
        Rule(["f1 > 0.5", "f2 > 0.5"], [0, 1, 4, 5], ["1_2,2_2"]),
        Rule(["f2 > 0.5", "f3 > 0.5"], [0, 4, 6, 7], ["2_2,3_2"]),
        Rule(["f0 > 0.5", "f2 > 0.5"], [0, 2, 4, 8], ["0_2,2_2"]),
    ]
    rule_builder = RuleBuilder(random_forest=random_forest, jaccard_threshold=1.0)
    rule_builder.candidate_rules = rules
    rule_builder.positives_to_explain = [0]

    join_indices = rule_builder._get_join_indices(rules)
    assert set(join_indices) == set([(0, 1), (1, 2), (3, 2)])
    assert len(join_indices) == 3

    joined: Dict[str, Rule] = {}
    for i, j in join_indices:
        joined_rule = rules[i].join(rules[j])
        assert joined_rule is not None
        if joined_rule is not None:
            assert len(joined_rule.identity) == 1
            joined[joined_rule.identity[0]] = joined_rule
    assert set(joined.keys()) == set(["0_2,1_2,2_2", "1_2,2_2,3_2", "0_2,2_2,3_2"])

    rule_012 = joined["0_2,1_2,2_2"]
    assert str(rule_012) == "f0 > 0.5 & f1 > 0.5 & f2 > 0.5"
    assert set(rule_012.decision_support) == set([0, 1])

    # 0_2,1_2 and 2_2,3_2 share no tree node, so they cannot be joined.
    assert rules[0].join(rules[2]) is None


# (seed, deepest stage needed): the stage at which the hardest positive
# can first be explained, for the planted rules generated from the seed.
BRUTE_FORCE_CASES = [
    pytest.param(0, 3, id="seed0-stage3"),
    pytest.param(1, 3, id="seed1-stage2-and-3"),
    pytest.param(3, 4, id="seed3-stage4"),
    pytest.param(5, 3, id="seed5-stage3"),
]


@pytest.mark.parametrize("seed, deepest_stage", BRUTE_FORCE_CASES)
def test_apriori_matches_brute_force(seed: int, deepest_stage: int) -> None:
    """
    Completeness test for the Apriori stages of RuleBuilder.explain().
    Positives are two planted 3- or 4-way conjunctions over random binary
    data, explained by 5 depth-2 trees. A brute force tries every
    combination of one node from each of k distinct trees. For every
    positive, the earliest stage at which te2rules explains it must be
    the fewest trees in a combination with precision >= min_precision
    that covers it. jaccard_threshold = 1.0 turns off the pair filter,
    which drops joins on purpose.
    """
    rnd = random.Random(seed)
    feature_names = ["f" + str(i) for i in range(6)]
    trees = [make_depth_2_tree(*rnd.sample(feature_names, 2)) for _ in range(5)]
    x = [[float(rnd.random() < 0.5) for _ in feature_names] for _ in range(300)]
    planted = [rnd.sample(range(6), rnd.choice([3, 4])) for _ in range(2)]
    y = [int(any(all(row[j] for j in p) for p in planted)) for row in x]

    random_forest = RandomForest(
        trees,
        weight=1.0,
        bias=0.0,
        feature_names=feature_names,
        activation="sigmoid",
    )
    rule_builder = RuleBuilder(
        random_forest=random_forest, min_precision=1.0, jaccard_threshold=1.0
    )
    rule_builder.explain(x, y)

    te2rules_stage: Dict[int, int] = {}
    for rule in rule_builder.longer_rules:
        for i in rule.decision_support:
            if y[i] == 1:
                te2rules_stage[i] = min(
                    te2rules_stage.get(i, len(trees)), num_trees(rule)
                )

    # Supports of all nodes (other than the root) of each tree.
    node_supports: Dict[int, List[Set[int]]] = {}
    for rule in random_forest.get_rules(x):
        if len(rule.decision_rule) > 0:
            tree_id = int(rule.identity[0].split("_")[0])
            node_supports.setdefault(tree_id, []).append(set(rule.decision_support))

    labels = np.asarray(y)
    brute_force_stage: Dict[int, int] = {}
    for k in range(1, len(trees) + 1):
        for tree_ids in itertools.combinations(sorted(node_supports), k):
            for supports in itertools.product(*[node_supports[t] for t in tree_ids]):
                support = set.intersection(*supports)
                if len(support) > 0 and labels[list(support)].mean() >= 1.0:
                    for i in support:
                        brute_force_stage[i] = min(brute_force_stage.get(i, k), k)

    assert max(brute_force_stage.values()) == deepest_stage
    assert te2rules_stage == brute_force_stage

"""
This file contains invariant tests for te2rules.explainer.ModelExplainer.
The invariants hold for any correct implementation, independent of which
rules are found. Rules are evaluated with explainer_cases.rule_mask(),
independently of te2rules.
"""
from typing import Any, Callable, Dict

import numpy as np
import pytest
from explainer_cases import CASES, case_id, rule_mask, run_case


@pytest.mark.slow
@pytest.mark.parametrize(
    "dataset_name, model_name, explain_params",
    [pytest.param(*case, id=case_id(*case)) for case in CASES],
)
def test_explainer_invariants(
    dataset_name: str,
    model_name: str,
    explain_params: Dict[str, Any],
    model_factory: Callable[..., Any],
) -> None:
    """
    Invariant test for te2rules.explainer.ModelExplainer:
    1) rules returned by explain() are a subset of longer_rules,
    2) every rule in longer_rules covers some data and has
        precision >= min_precision on the data used by explain(),
    3) predict() labels a row 1 exactly when some rule covers it,
    4) get_fidelity() matches the fidelity computed from predict(),
    5) explain_instance_with_rules() lists exactly the rules that
        cover each instance, in both explore_all_rules modes.
    """
    explainer, x, y = run_case(dataset_name, model_name, explain_params, model_factory)
    feature_names = explainer.feature_names
    min_precision = explain_params.get("min_precision", 0.95)
    labels = np.asarray(y)

    # 1)
    assert set(explainer.rules) <= set(explainer.longer_rules)

    # 2)
    for rule in explainer.longer_rules:
        mask = rule_mask(rule, x, feature_names)
        assert mask.sum() > 0, rule
        assert labels[mask].mean() >= min_precision, rule

    # 3)
    covered = np.zeros(len(x), dtype=bool)
    for rule in explainer.rules:
        covered |= rule_mask(rule, x, feature_names)
    assert explainer.predict(x) == covered.astype(int).tolist()

    # 4)
    positives = labels == 1
    negatives = labels == 0
    agree = covered.astype(int) == labels
    expected_fidelity = (
        agree.sum() / (len(labels) + 2e-6),
        agree[positives].sum() / (positives.sum() + 1e-6),
        agree[negatives].sum() / (negatives.sum() + 1e-6),
    )
    assert explainer.get_fidelity() == pytest.approx(expected_fidelity, abs=1e-9)
    assert explainer.get_fidelity(X=x, y=y) == pytest.approx(
        expected_fidelity, abs=1e-9
    )

    # 5)
    instances = x[:50]
    for explore_all_rules, rules in [
        (True, explainer.longer_rules),
        (False, explainer.rules),
    ]:
        explanations = explainer.explain_instance_with_rules(
            instances, explore_all_rules=explore_all_rules
        )
        masks = {rule: rule_mask(rule, instances, feature_names) for rule in rules}
        assert len(explanations) == len(instances)
        for i, explanation in enumerate(explanations):
            assert explanation == [rule for rule in rules if masks[rule][i]]

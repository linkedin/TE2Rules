"""
This file contains unit tests for te2rules.rule.Term, the structured terms
of te2rules.rule.Rule, and feature name handling in
te2rules.explainer.ModelExplainer.
"""
from typing import Any, Callable, List

import numpy as np
import pytest
from conftest import DATASETS
from explainer_cases import rule_mask

from te2rules.explainer import ModelExplainer
from te2rules.rule import Rule, Term, parse_rule, terms_mask


@pytest.mark.parametrize(
    "term_str, feature, op, threshold",
    [
        pytest.param("f1 <= 0.5", "f1", "<=", 0.5, id="simple"),
        pytest.param("f1 > -10.25", "f1", ">", -10.25, id="negative"),
        pytest.param("price ($) >= 3.0", "price ($)", ">=", 3.0, id="spaces"),
        pytest.param("a<b < 1e-07", "a<b", "<", 1e-07, id="operator-in-name"),
    ],
)
def test_term_parse_and_str(
    term_str: str, feature: str, op: str, threshold: float
) -> None:
    """
    Unit test for te2rules.rule.Term.parse() and Term.__str__():
    the operator and threshold are taken from the right, and the
    string form round-trips.
    """
    term = Term.parse(term_str)
    assert term == Term(feature, op, threshold)
    assert str(term) == term_str
    assert Term.parse(str(term)) == term


def test_term_rejects_unknown_operator() -> None:
    """
    Unit test for te2rules.rule.Term: only <=, <, > and >= are allowed.
    """
    with pytest.raises(ValueError, match="Operator of a term"):
        Term("f1", "==", 0.5)
    with pytest.raises(ValueError, match="Cannot parse term"):
        Term.parse("f1<=0.5")


def test_term_and_rule_masks() -> None:
    """
    Unit test for te2rules.rule.Term.mask(), terms_mask() and Rule.mask().
    """
    data = np.array([[0.0, 0.0], [0.5, 1.0], [1.0, 2.0]])
    feature_index = {"a": 0, "b": 1}
    assert Term("a", "<=", 0.5).mask(data, feature_index).tolist() == [
        True,
        True,
        False,
    ]
    assert Term("a", "<", 0.5).mask(data, feature_index).tolist() == [
        True,
        False,
        False,
    ]
    assert Term("b", ">", 1.0).mask(data, feature_index).tolist() == [
        False,
        False,
        True,
    ]
    assert Term("b", ">=", 1.0).mask(data, feature_index).tolist() == [
        False,
        True,
        True,
    ]
    terms = parse_rule("a <= 0.5 & b >= 1.0")
    assert terms_mask(terms, data, feature_index).tolist() == [False, True, False]
    rule = Rule(decision_rule=terms, decision_support=[1], identity=["0_1"])
    assert rule.mask(data, feature_index).tolist() == [False, True, False]
    assert parse_rule("") == []


def test_rule_keeps_string_interface() -> None:
    """
    Unit test for te2rules.rule.Rule: rules created from term strings or
    Term objects give the same terms, decision_rule strings and string form.
    """
    from_strings = Rule(
        decision_rule=["f1 > 0.5", "f2 <= 1.5"], decision_support=[0], identity=["0_1"]
    )
    from_terms = Rule(
        decision_rule=[Term("f1", ">", 0.5), Term("f2", "<=", 1.5)],
        decision_support=[0],
        identity=["0_1"],
    )
    assert from_strings.terms == from_terms.terms
    assert from_strings.decision_rule == ["f1 > 0.5", "f2 <= 1.5"]
    assert str(from_terms) == "f1 > 0.5 & f2 <= 1.5"

    from_terms.decision_rule = ["f3 < 2.0"]
    assert from_terms.terms == [Term("f3", "<", 2.0)]


@pytest.mark.parametrize(
    "feature_names, message",
    [
        pytest.param(["a & b", "c"], 'must not contain " & "', id="separator"),
        pytest.param(["a", "a"], "must be unique", id="duplicate"),
        pytest.param(["a", 1], "must be strings", id="not-string"),
    ],
)
def test_explainer_rejects_invalid_feature_names(
    feature_names: List[Any], message: str, model_factory: Callable[..., Any]
) -> None:
    """
    Unit test for te2rules.explainer.ModelExplainer: feature names must be
    unique strings that don't contain the term separator " & ".
    """
    x, y, _ = DATASETS["balanced"]
    x = [row[:2] for row in x]
    model = model_factory("gbc", x, y, {"max_depth": 2, "n_estimators": 2})
    with pytest.raises(ValueError, match=message):
        ModelExplainer(model=model, feature_names=feature_names)


def test_explainer_rejects_data_with_wrong_number_of_columns(
    model_factory: Callable[..., Any],
) -> None:
    """
    Unit test for te2rules.explainer.ModelExplainer.predict(): data must
    have one column per feature.
    """
    x, y, feature_names = DATASETS["balanced"]
    model = model_factory("gbc", x, y, {"max_depth": 2, "n_estimators": 2})
    explainer = ModelExplainer(model=model, feature_names=feature_names)
    explainer.explain(X=x, y=[int(v) for v in model.predict(x)])
    with pytest.raises(ValueError, match="one per feature"):
        explainer.predict([row[:-1] for row in x])


def test_explainer_with_special_character_feature_names(
    model_factory: Callable[..., Any],
) -> None:
    """
    Unit test for te2rules.explainer.ModelExplainer with feature names
    containing spaces, symbols, operators and non-ASCII characters:
    longer_rules are the plain-name longer_rules with the names substituted,
    and predict() and explain_instance_with_rules() agree with the rules.

    Terms are sorted by their string form, so renaming features changes the
    order of candidates and how ties in the set cover are broken. So the
    selected rules are only compared by count, and longer_rules as sets.
    """
    x, y, plain_names = DATASETS["balanced"]
    special_names = ["price ($)", "a-b.c", "x<=y", "a&b", "café"]
    model = model_factory("gbc", x, y, {"max_depth": 3, "n_estimators": 5})
    y_pred = [int(v) for v in model.predict(x)]

    plain = ModelExplainer(model=model, feature_names=plain_names)
    plain_rules = plain.explain(X=x, y=y_pred)
    special = ModelExplainer(model=model, feature_names=special_names)
    special_rules = special.explain(X=x, y=y_pred)

    def renamed_terms(rule: str) -> frozenset:
        terms = []
        for term in rule.split(" & "):
            feature, op, threshold = term.rsplit(" ", 2)
            name = special_names[plain_names.index(feature)]
            terms.append(" ".join([name, op, threshold]))
        return frozenset(terms)

    assert len(plain_rules) > 0
    assert len(special_rules) == len(plain_rules)
    assert {frozenset(r.split(" & ")) for r in special.longer_rules} == {
        renamed_terms(r) for r in plain.longer_rules
    }

    covered = np.zeros(len(x), dtype=bool)
    for r in special_rules:
        covered |= rule_mask(r, x, special_names)
    assert special.predict(x) == covered.astype(int).tolist()

    explanations = special.explain_instance_with_rules(x[:20])
    for i, explanation in enumerate(explanations):
        assert explanation == [
            r for r in special.longer_rules if rule_mask(r, x[:20], special_names)[i]
        ]

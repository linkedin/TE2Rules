"""
This file contains snapshot tests for te2rules.explainer.ModelExplainer.
For every case in explainer_cases.CASES, the rules, predictions and
fidelity must match the snapshot recorded from a known-good version.

To re-record the snapshot after an intended change in behavior, run:
    TE2RULES_UPDATE_SNAPSHOTS=1 python3 -m pytest tests/test_explainer_snapshots.py
and review the diff of tests/snapshots/explainer.json.
"""
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict

import pytest
from explainer_cases import CASES, case_id, run_case

SNAPSHOT_PATH = Path(__file__).parent / "snapshots" / "explainer.json"
UPDATE = os.environ.get("TE2RULES_UPDATE_SNAPSHOTS") == "1"

# Cases where two candidate rules tie on positive coverage and length in the
# greedy set cover of RuleBuilder._rules_to_cover_positives(). The winner
# depends on set iteration order, which changes with PYTHONHASHSEED, so the
# selected rules can differ between runs. longer_rules, predict and fidelity
# do not depend on the tie. For these cases only the number of selected rules
# is compared.
SET_COVER_TIES = {
    "balanced-rf-jaccard_threshold=0.5",
    "wide_range-rf-jaccard_threshold=0.5",
}

recorded: Dict[str, Any] = {}


def summarize(explainer: Any, x: Any, y: Any) -> Dict[str, Any]:
    longer_rules = sorted(explainer.longer_rules)
    return {
        "rules": sorted(explainer.rules),
        "num_longer_rules": len(longer_rules),
        "longer_rules_sha256": hashlib.sha256(
            "\n".join(longer_rules).encode()
        ).hexdigest(),
        "predict": "".join(str(v) for v in explainer.predict(x)),
        "fidelity": [round(f, 9) for f in explainer.get_fidelity()],
    }


@pytest.fixture(scope="module")
def snapshot() -> Any:
    if UPDATE:
        yield {}
        SNAPSHOT_PATH.parent.mkdir(exist_ok=True)
        with open(SNAPSHOT_PATH, "w") as f:
            json.dump(recorded, f, indent=1, sort_keys=True)
            f.write("\n")
    else:
        with open(SNAPSHOT_PATH) as f:
            yield json.load(f)


@pytest.mark.slow
@pytest.mark.parametrize(
    "dataset_name, model_name, explain_params",
    [pytest.param(*case, id=case_id(*case)) for case in CASES],
)
def test_explainer_snapshot(
    dataset_name: str,
    model_name: str,
    explain_params: Dict[str, Any],
    model_factory: Callable[..., Any],
    snapshot: Any,
) -> None:
    """
    Snapshot test for te2rules.explainer.ModelExplainer: explain(),
    longer_rules, predict() and get_fidelity() give the recorded results.
    """
    key = case_id(dataset_name, model_name, explain_params)
    explainer, x, y = run_case(dataset_name, model_name, explain_params, model_factory)
    actual = summarize(explainer, x, y)

    if UPDATE:
        recorded[key] = actual
        return

    expected = snapshot[key]
    if key in SET_COVER_TIES:
        assert len(actual.pop("rules")) == len(expected.pop("rules"))
    assert actual == expected

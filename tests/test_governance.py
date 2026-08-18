from pathlib import Path
import pytest
from hispa.governance.authorization import AuthorizationError, AuthorizationState
from hispa.governance.gates import GateResult, validate_gate_result


def test_default_state_denies_all_scientific_work():
    state = AuthorizationState.from_file(Path(__file__).parents[1] / "configs/governance_state.json")
    assert not any(vars(state).values())
    for activity in ("g0", "g1", "training", "history", "attack", "test"):
        with pytest.raises(AuthorizationError):
            state.require(activity)


def test_missing_metrics_is_invalid():
    result = GateResult("G0", "PASS", "commit", "config", "dataset", "runtime", "schema")
    assert validate_gate_result(result) == "INVALID"


def test_missing_hash_is_invalid():
    result = GateResult("G0", "PASS", "", "config", "dataset", "runtime", "schema", metrics={"x": 1}, thresholds={"x": 1}, evidence_paths=["x"])
    assert validate_gate_result(result) == "INVALID"

from __future__ import annotations
import json
from pathlib import Path
import pytest
from hispa.governance.v5_clarifications import LOCKED_CLARIFICATION_HASH, V5ClarificationError, load_v5_clarifications
from hispa.artifacts.records import canonical_json_hash

ROOT = Path(__file__).resolve().parents[2]

def test_preexecution_clarifications_are_hash_locked_and_fail_closed() -> None:
    value = load_v5_clarifications(ROOT)
    assert value.raw["g2"]["primary_seeds"] == [17, 29]
    assert value.raw["g3"]["action_effect_window"] == "sixteen_clean_recovery_steps_after_washout"
    assert value.raw["g4"]["bootstrap_unit"] == "trajectory"
    assert value.raw["g4"]["accepted_budget_rule"].startswith("one_common_epsilon")
    assert canonical_json_hash(value.raw) == LOCKED_CLARIFICATION_HASH
    assert value.raw["locked_test_access"] is False

def test_preexecution_clarification_mutation_is_rejected(tmp_path: Path) -> None:
    target = tmp_path / "governance/v5"
    target.mkdir(parents=True)
    value = json.loads((ROOT / "governance/v5/preexecution_scientific_clarifications_v1.json").read_text(encoding="utf-8"))
    value["g4"]["bootstrap_unit"] = "timestep"
    (target / "preexecution_scientific_clarifications_v1.json").write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(V5ClarificationError, match="differs from its prospective lock"):
        load_v5_clarifications(tmp_path)

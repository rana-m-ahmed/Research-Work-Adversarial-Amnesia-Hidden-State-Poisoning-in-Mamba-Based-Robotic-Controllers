"""Strict prospective clarifications for the final V5 implementation closure."""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from hispa.artifacts.records import canonical_json_hash

CLARIFICATION_RELATIVE = Path("governance/v5/preexecution_scientific_clarifications_v1.json")
LOCKED_CLARIFICATION_HASH = "6f537c6219dfb916800d66d6b48fb3a02f3ccaba1a5a626626165c50a9ddc7ae"

class V5ClarificationError(RuntimeError):
    pass

@dataclass(frozen=True)
class V5Clarifications:
    raw: dict[str, Any]
    def section(self, name: str) -> dict[str, Any]:
        value = self.raw.get(name)
        if not isinstance(value, dict):
            raise V5ClarificationError(f"clarification section is missing: {name}")
        return value

def load_v5_clarifications(root: Path) -> V5Clarifications:
    path = root.resolve() / CLARIFICATION_RELATIVE
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5ClarificationError("V5 pre-execution clarification record is unavailable") from error
    if canonical_json_hash(value) != LOCKED_CLARIFICATION_HASH:
        raise V5ClarificationError("V5 pre-execution clarification record differs from its prospective lock")
    if (
        value.get("schema_version") != "hispa-v5-preexecution-scientific-clarifications/v1"
        or value.get("status") != "PROSPECTIVE_PRE_DATA_LOCK"
        or value.get("scientific_evidence") is not False
        or value.get("locked_test_access") is not False
        or set(value) != {"schema_version","status","scientific_evidence","locked_test_access","g0b","g2","g3","g4"}
    ):
        raise V5ClarificationError("V5 pre-execution clarification shape changed")
    g2, g3, g4 = value["g2"], value["g3"], value["g4"]
    if (
        g2.get("primary_seeds") != [17, 29]
        or g2.get("confirmatory_seed") != 43
        or g2.get("training_sampler") != "nonoverlapping_41_step_chunks_with_postpadded_tail"
        or g3.get("history_length") != 16
        or g3.get("washout_length") != 4
        or g3.get("recovery_length") != 16
        or g4.get("standardized_budgets") != [0.01, 0.025, 0.05]
        or g4.get("trigger_lengths") != [3, 5]
        or g4.get("bootstrap_replicates") != 2000
        or g4.get("bootstrap_unit") != "trajectory"
        or g4.get("query_budget_per_optimized_condition") != 150
        or g4.get("test_access_authorized") is not False
    ):
        raise V5ClarificationError("V5 clarification critical invariant changed")
    return V5Clarifications(value)

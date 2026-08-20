"""Fail-closed root-cause and future-collector decision logic."""
from __future__ import annotations

from typing import Any, Mapping


ALLOWED_STATUS = {"CONFIRMED", "PARTIALLY_SUPPORTED", "UNRESOLVED", "NOT_TESTED"}
REQUIRED_HYPOTHESES = (
    "gmm_sampling", "post_network_action_transformation", "recurrent_state_lifecycle",
    "rng_lifecycle", "cuda_rnn_nondeterminism", "simulator_controller_restoration",
    "hybrid_dataset_mismatch", "validation_loss_pathology",
)
REQUIRED_CAUSAL_STATEMENT = (
    "root_cause", "invalid_action_subtype", "repeat_instability", "mitigation",
    "residual_risks", "new_protocol_implication",
)


def validate_fresh_state_namespace(candidate_hashes: set[str], exposed_v4_hashes: set[str]) -> None:
    overlap = candidate_hashes & exposed_v4_hashes
    if overlap:
        raise ValueError(f"future qualification namespace reuses {len(overlap)} exposed v4 state identities")
    if not candidate_hashes or len(candidate_hashes) != 50:
        raise ValueError("future qualification namespace must contain 50 unique fresh state identities")


def adjudicate(hypotheses: Mapping[str, str], *, hybrid_mismatch: str = "UNRESOLVED",
               scripted_expert_feasible: bool | None = None,
               causal_statement: Mapping[str, str] | None = None) -> dict[str, Any]:
    if set(hypotheses) != set(REQUIRED_HYPOTHESES) or any(value not in ALLOWED_STATUS for value in hypotheses.values()):
        raise ValueError("root-cause hypotheses are incomplete or use an unsupported status")
    if hybrid_mismatch not in {"SMALL", "SUBSTANTIAL", "UNRESOLVED"}:
        raise ValueError("hybrid mismatch must be SMALL, SUBSTANTIAL, or UNRESOLVED")
    root_resolved = any(value == "CONFIRMED" for value in hypotheses.values()) and all(
        value in {"CONFIRMED", "PARTIALLY_SUPPORTED"} for value in hypotheses.values()
    )
    statement = dict(causal_statement or {})
    if root_resolved and (set(statement) != set(REQUIRED_CAUSAL_STATEMENT)
                          or any(not isinstance(statement[key], str) or not statement[key].strip()
                                 for key in REQUIRED_CAUSAL_STATEMENT)):
        raise ValueError("resolved root cause requires the complete causal statement")
    if not root_resolved:
        selection = "NO_COLLECTOR_SELECTED"
        rationale = "root cause remains unresolved"
    elif hybrid_mismatch == "SUBSTANTIAL" and scripted_expert_feasible is True:
        selection = "SCRIPTED_SAME_RUNTIME_EXPERT_THEN_BOUNDED_DETERMINISTIC_HETEROGENEOUS_BC_RNN"
        rationale = "hybrid mismatch is substantial and a declared same-runtime scripted expert is feasible"
    elif hybrid_mismatch == "SUBSTANTIAL":
        selection = "TELEOPERATED_SAME_RUNTIME_SEED_THEN_BOUNDED_DETERMINISTIC_HETEROGENEOUS_BC_RNN"
        rationale = "hybrid mismatch is substantial and no scripted expert has been qualified"
    elif hybrid_mismatch == "SMALL" and (
        hypotheses["gmm_sampling"] == "CONFIRMED"
        or hypotheses["post_network_action_transformation"] == "CONFIRMED"
    ):
        selection = "BOUNDED_DETERMINISTIC_HETEROGENEOUS_BC_RNN"
        rationale = "causal action-path failure is resolved and hybrid mismatch is not substantial"
    else:
        selection = "NO_COLLECTOR_SELECTED"
        rationale = "evidence does not support one prospective collector route"
    return {
        "schema_version": "collector-root-cause-adjudication/v1",
        "scientific_evidence": False, "modifies_v4_decision": False, "authorizes_collection": False,
        "authorizes_new_protocol": False, "hypotheses": dict(hypotheses),
        "root_cause_resolved": root_resolved, "hybrid_mismatch": hybrid_mismatch,
        "causal_statement": statement if statement else None,
        "collector_selection": selection, "rationale": rationale,
        "required_human_review": True,
    }

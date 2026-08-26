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
EVIDENCE_CLASSES = {
    "HISTORICAL_DIRECT", "EXACT_CHECKPOINT_REPLICATION", "CANDIDATE_COHORT_REPLICATION",
    "STATIC_SOURCE", "UNRESOLVED",
}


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


def adjudicate_revision(*, f01: Mapping[str, Any], f02: Mapping[str, Any],
                        f03: Mapping[str, Any], f04: Mapping[str, Any]) -> dict[str, Any]:
    """Conjunctively adjudicate validated recovery evidence without granting authority."""
    mismatch = f03.get("hybrid_mismatch")
    if mismatch not in {"SMALL", "SUBSTANTIAL", "INVALID"}:
        raise ValueError("candidate F03 hybrid classification is missing or unsupported")
    candidate_valid = mismatch in {"SMALL", "SUBSTANTIAL"} and f03.get("candidate_valid") is True
    conclusions = {
        "invalid_action_cause": {
            "value": "unbounded Gaussian-mixture samples emitted outside environment range"
            if f04.get("gmm_sampling_confirmed") is True else "UNRESOLVED",
            "evidence_class": "EXACT_CHECKPOINT_REPLICATION" if f04.get("gmm_sampling_confirmed") is True else "UNRESOLVED",
        },
        "repeat_instability_cause": {
            "value": "stochastic GMM sampling with uncontrolled repetition-level RNG state"
            if f04.get("rng_lifecycle_confirmed") is True else "UNRESOLVED",
            "evidence_class": "EXACT_CHECKPOINT_REPLICATION" if f04.get("rng_lifecycle_confirmed") is True else "UNRESOLVED",
        },
        "post_network_transformation": {
            "value": "excluded: invalidity exists in raw network action"
            if f04.get("post_network_transformation_excluded") is True else "UNRESOLVED",
            "evidence_class": "EXACT_CHECKPOINT_REPLICATION" if f04.get("post_network_transformation_excluded") is True else "UNRESOLVED",
        },
        "recurrent_reset": {
            "value": "excluded within exact-checkpoint ablation envelope"
            if f04.get("recurrent_reset_excluded") is True else "UNRESOLVED",
            "evidence_class": "EXACT_CHECKPOINT_REPLICATION" if f04.get("recurrent_reset_excluded") is True else "UNRESOLVED",
        },
        "cuda_repeat_mechanism": {
            "value": "excluded when same-device restored-RNG traces agree"
            if f04.get("cuda_repeat_mechanism_excluded") is True else "UNRESOLVED",
            "evidence_class": "EXACT_CHECKPOINT_REPLICATION" if f04.get("cuda_repeat_mechanism_excluded") is True else "UNRESOLVED",
        },
        "simulator_first_divergence": {
            "value": "excluded within fixed-action replay envelope"
            if f02.get("fixed_action_replay_identical") is True else "UNRESOLVED",
            "evidence_class": "EXACT_CHECKPOINT_REPLICATION" if f02.get("fixed_action_replay_identical") is True else "UNRESOLVED",
        },
        "hybrid_mismatch": {"value": mismatch, "evidence_class": "CANDIDATE_COHORT_REPLICATION"},
        "validation_loss": {
            "value": f03.get("loss_reconstruction", "UNRESOLVED"),
            "evidence_class": "CANDIDATE_COHORT_REPLICATION",
        },
        "historical_training_provenance": {"value": "UNRESOLVED", "evidence_class": "UNRESOLVED"},
        "static_distribution_semantics": {
            "value": f01.get("distribution_semantics", "unbounded mixture sampling after bounded component means"),
            "evidence_class": "STATIC_SOURCE",
        },
    }
    if any(item["evidence_class"] not in EVIDENCE_CLASSES for item in conclusions.values()):
        raise ValueError("adjudication contains an unsupported evidence class")
    causal_resolved = f04.get("causal_evidence_valid") is True and all(f04.get(name) is True for name in (
        "gmm_sampling_confirmed", "rng_lifecycle_confirmed", "post_network_transformation_excluded",
        "recurrent_reset_excluded", "cuda_repeat_mechanism_excluded",
    )) and f02.get("fixed_action_replay_identical") is True
    if not candidate_valid:
        route = "NO_COLLECTOR_ROUTE_AUTHORIZED"
    elif mismatch == "SMALL":
        route = "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID"
    else:
        route = "DETERMINISTIC_PRIVILEGED_STATE_LIFT_EXPERT"
    return {
        "schema_version": "collector-root-cause-adjudication-revision/v1", "scientific_evidence": False,
        "modifies_v4_decision": False, "authorizes_collection": False, "authorizes_training": False,
        "root_cause_resolved": causal_resolved, "historical_training_provenance_recovered": False,
        "candidate_f03_valid": candidate_valid, "conclusions": conclusions,
        "prospective_collector_route": route,
        "required_mitigation": {
            "deterministic_inference": True, "final_tanh_arm_head": True,
            "categorical_gripper_head": True, "explicit_recurrent_reset": True,
            "evaluator_clipping": False,
        },
        "required_human_review": True,
    }

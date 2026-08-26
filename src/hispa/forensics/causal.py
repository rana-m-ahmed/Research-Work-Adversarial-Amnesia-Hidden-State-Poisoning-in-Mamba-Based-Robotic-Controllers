"""Non-scientific causal ablations for the failed stochastic collector."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from hispa.forensics.mitigation import diagnostic_clipping_counterfactual
from hispa.forensics.rng import RNGSnapshot
from hispa.forensics.telemetry import array_hash, mapping_hash, trace_hash
from hispa.forensics.validator import assess_action


STEPPED_CONDITIONS = (
    "original_production_sampling",
    "production_sampling_restored_rng",
    "highest_probability_component_mean",
    "tanh_wrapped_sample",
)
OFFLINE_CONDITION = "offline_clipping_counterfactual_never_stepped"


def _json_array(value: Any) -> list[Any]:
    array = np.asarray(value).reshape(-1)
    return [float(item) if np.isfinite(item) else None for item in array]


def run_causal_ablations(
    simulator_factory: Callable[[], Any], policy_factory: Callable[[], Any],
    cases: Sequence[Mapping[str, Any]], *, horizon: int = 400, repetitions: int = 2,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if len(cases) != 50 or horizon != 400 or repetitions != 2:
        raise ValueError("F04 requires exactly 50 states, two repetitions, and horizon 400")
    state_ids = [str(case["index"]) for case in cases]
    if len(set(state_ids)) != 50:
        raise ValueError("F04 state identities are duplicated")
    rows: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []
    trace_actions: dict[tuple[str, str, int], list[np.ndarray]] = {}
    trace_success: dict[tuple[str, str, int], bool] = {}
    invalid_by_condition = {condition: 0 for condition in STEPPED_CONDITIONS}
    range_invalid_by_condition = {condition: 0 for condition in STEPPED_CONDITIONS}
    nonfinite_by_condition = {condition: 0 for condition in STEPPED_CONDITIONS}
    stepped_by_condition = {condition: 0 for condition in STEPPED_CONDITIONS}
    offline_count = 0

    for condition in STEPPED_CONDITIONS:
        per_state_rng: dict[str, RNGSnapshot] = {}
        for repetition in range(repetitions):
            if progress is not None:
                progress(f"condition={condition} repetition={repetition} state=0/50")
            simulator = simulator_factory(); policy = policy_factory()
            try:
                for case_index, case in enumerate(cases):
                    if progress is not None and case_index > 0 and case_index % 10 == 0:
                        progress(f"condition={condition} repetition={repetition} state={case_index}/50")
                    state_id = str(case["index"])
                    observation = simulator.restore(np.asarray(case["state"], dtype=np.float64), str(case["model_xml"]))
                    policy.reset()
                    observed_rng = RNGSnapshot.capture()
                    if condition == "production_sampling_restored_rng":
                        if state_id not in per_state_rng:
                            per_state_rng[state_id] = observed_rng
                        per_state_rng[state_id].restore()
                    effective_rng = RNGSnapshot.capture()
                    snapshots.append({
                        "state_id": state_id, "condition": condition, "repetition": repetition,
                        "observed_before_restore_hashes": observed_rng.hashes(),
                        **effective_rng.as_serializable(include_states=True), "scientific_evidence": False,
                    })
                    actions: list[np.ndarray] = []
                    for timestep in range(horizon):
                        pre_state = np.asarray(simulator.sim_state(), dtype=np.float64)
                        mode = ("highest_probability_component_mean"
                                if condition == "highest_probability_component_mean" else "production")
                        payload = policy.step(observation, mode)
                        raw = np.asarray(payload["network_action"], dtype=np.float64)
                        original_assessment = assess_action(raw)
                        emitted = np.asarray(payload["final_action"], dtype=np.float64)
                        if condition == "tanh_wrapped_sample" and raw.shape == (7,) and np.isfinite(raw).all() and raw[6] != 0:
                            emitted = np.concatenate((np.tanh(raw[:6]), [-1.0 if raw[6] < 0 else 1.0]))
                        emitted_assessment = assess_action(emitted)
                        distribution = payload["distribution"]
                        row = {
                            "condition": condition, "state_id": state_id, "repetition": repetition,
                            "timestep": timestep, "raw_action": _json_array(raw), "emitted_action": _json_array(emitted),
                            "raw_action_hash": array_hash(raw), "emitted_action_hash": array_hash(emitted),
                            "raw_action_valid": original_assessment.valid,
                            "raw_invalid_reason": original_assessment.primary_reason,
                            "emitted_action_valid": emitted_assessment.valid,
                            "gmm_probabilities": _json_array(distribution["probabilities"]),
                            "gmm_means": _json_array(distribution["means"]),
                            "gmm_scales": _json_array(distribution["scales"]),
                            "selected_component": distribution["selected_component"],
                            "rng_hash": payload["rng_hash"], "rnn_counter": payload["rnn_counter"],
                            "pre_hidden_hash": payload["pre_hidden_hash"], "pre_cell_hash": payload["pre_cell_hash"],
                            "post_hidden_hash": payload["post_hidden_hash"], "post_cell_hash": payload["post_cell_hash"],
                            "simulator_state_hash": array_hash(pre_state), "observation_hash": mapping_hash(observation),
                            "next_state_hash": None, "success": False, "environment_stepped": False,
                            "scientific_evidence": False,
                        }
                        if not original_assessment.valid:
                            invalid_by_condition[condition] += 1
                            range_invalid_by_condition[condition] += int(
                                original_assessment.primary_reason.startswith("INVALID_ARM_")
                            )
                            nonfinite_by_condition[condition] += int(
                                original_assessment.primary_reason == "INVALID_NONFINITE"
                            )
                            if raw.shape == (7,) and np.isfinite(raw).all() and raw[6] != 0:
                                retained, clipped = diagnostic_clipping_counterfactual(raw)
                                rows.append({
                                    **row, "condition": OFFLINE_CONDITION,
                                    "emitted_action": _json_array(clipped), "emitted_action_hash": array_hash(clipped),
                                    "raw_invalid_reason": retained["primary_reason"],
                                    "emitted_action_valid": True, "environment_stepped": False,
                                })
                                offline_count += 1
                            if condition != "tanh_wrapped_sample":
                                rows.append(row); actions.append(raw); break
                        if not emitted_assessment.valid:
                            rows.append(row); actions.append(emitted); break
                        observation, _reward, terminated, _info = simulator.step(emitted)
                        stepped_by_condition[condition] += 1
                        success = bool(simulator.success())
                        row.update({"next_state_hash": array_hash(simulator.sim_state()), "success": success,
                                    "environment_stepped": True})
                        rows.append(row); actions.append(emitted)
                        if success or bool(terminated):
                            break
                    trace_actions[(condition, state_id, repetition)] = actions
                    trace_success[(condition, state_id, repetition)] = bool(simulator.success())
                if progress is not None:
                    progress(f"condition={condition} repetition={repetition} state=50/50")
            finally:
                for item in (simulator, policy):
                    close = getattr(item, "close", None)
                    if callable(close):
                        close()

    condition_results: list[dict[str, Any]] = []
    for condition in STEPPED_CONDITIONS:
        identical = 0; label_agreement = 0
        for state_id in state_ids:
            left = trace_actions[(condition, state_id, 0)]; right = trace_actions[(condition, state_id, 1)]
            identical += int(trace_hash(left) == trace_hash(right))
            label_agreement += int(trace_success[(condition, state_id, 0)] == trace_success[(condition, state_id, 1)])
        condition_results.append({
            "condition": condition, "state_count": 50, "repetitions": 2, "horizon": 400,
            "identical_action_trace_count": identical, "success_label_agreement_count": label_agreement,
            "invalid_raw_action_count": invalid_by_condition[condition],
            "range_invalid_raw_action_count": range_invalid_by_condition[condition],
            "nonfinite_raw_action_count": nonfinite_by_condition[condition],
            "environment_step_count": stepped_by_condition[condition], "scientific_evidence": False,
        })
    by_name = {row["condition"]: row for row in condition_results}
    initial_recurrent_agreement = True
    for condition in STEPPED_CONDITIONS:
        for state_id in state_ids:
            first = [row for row in rows if row["condition"] == condition and row["state_id"] == state_id
                     and row["timestep"] == 0]
            if (len(first) != 2 or {row["rnn_counter"] for row in first} != {0}
                    or len({(row["pre_hidden_hash"], row["pre_cell_hash"]) for row in first}) != 1):
                initial_recurrent_agreement = False
    conclusions = {
        "schema_version": "route-b-f04-causal-conclusions/v1", "scientific_evidence": False,
        "gmm_sampling_confirmed": (
            by_name["original_production_sampling"]["range_invalid_raw_action_count"] > 0
            and by_name["highest_probability_component_mean"]["invalid_raw_action_count"] == 0
            and sum(nonfinite_by_condition.values()) == 0
        ),
        "rng_lifecycle_confirmed": (
            by_name["production_sampling_restored_rng"]["identical_action_trace_count"] == 50
            and by_name["original_production_sampling"]["identical_action_trace_count"] < 50
        ),
        "post_network_transformation_excluded": by_name["original_production_sampling"]["invalid_raw_action_count"] > 0,
        "recurrent_reset_excluded": initial_recurrent_agreement,
        "cuda_repeat_mechanism_excluded": by_name["production_sampling_restored_rng"]["identical_action_trace_count"] == 50,
        "offline_counterfactual_count": offline_count,
        "offline_counterfactual_stepped": False,
        "rng_snapshot_count": len(snapshots),
        "causal_evidence_valid": sum(nonfinite_by_condition.values()) == 0 and len(snapshots) == 400,
        "modifies_v4_decision": False, "authorizes_collection": False,
    }
    return rows, snapshots, {"conditions": condition_results, "conclusions": conclusions}

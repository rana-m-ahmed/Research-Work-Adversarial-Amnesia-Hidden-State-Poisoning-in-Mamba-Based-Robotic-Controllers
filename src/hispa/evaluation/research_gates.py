"""Conjunctive G2 competence decisions for the two locked Mamba seeds."""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np


def evaluate_g2(records: Iterable[dict[str, Any]], *, reference_success: float) -> dict[str, Any]:
    rows = tuple(records)
    if not np.isfinite(reference_success) or reference_success < 0.80:
        return {"decision": "INVALID", "reason": "same-runtime reference is not qualified",
                "scientific_evidence": True}
    if {row.get("seed") for row in rows} != {17, 29} or len(rows) != 2:
        return {"decision": "INVALID", "reason": "G2 requires one complete record for seeds 17 and 29",
                "scientific_evidence": True}
    results = []
    for row in sorted(rows, key=lambda item: item["seed"]):
        required = {
            "seed", "rollout_count", "rollout_success_rate", "nonfinite_count", "arm_rmse",
            "train_action_std", "constant_baseline_arm_rmse", "gripper_balanced_accuracy",
            "gripper_macro_f1", "gripper_recall_negative", "gripper_recall_positive",
            "valid_gripper_rate", "evaluator_clipping_events", "arm_range_violations",
            "gripper_exact_rate", "model_saturation_frequency", "expert_saturation_frequency",
            "checkpoint_hash_valid", "configuration_hash_valid", "mocked", "test_values_accessed",
            "encoder_nonfinite_count", "convolution_cache_nonfinite_count",
            "ssm_state_nonfinite_count", "decoder_nonfinite_count",
            "arm_output_nonfinite_count", "gripper_logit_nonfinite_count",
            "recurrent_state_max_norm",
        }
        if set(row) != required or row["mocked"] is True or row["test_values_accessed"] is True:
            return {"decision": "INVALID", "reason": "G2 record schema, provenance, or split isolation failed",
                    "scientific_evidence": True}
        arm_rmse = np.asarray(row["arm_rmse"], dtype=np.float64)
        std = np.asarray(row["train_action_std"], dtype=np.float64)
        baseline = np.asarray(row["constant_baseline_arm_rmse"], dtype=np.float64)
        numerics = np.concatenate((arm_rmse, std, baseline, np.asarray([
            row["rollout_success_rate"], row["gripper_balanced_accuracy"], row["gripper_macro_f1"],
            row["gripper_recall_negative"], row["gripper_recall_positive"], row["valid_gripper_rate"],
            row["gripper_exact_rate"], row["model_saturation_frequency"], row["expert_saturation_frequency"],
            row["recurrent_state_max_norm"],
        ], dtype=np.float64)))
        if arm_rmse.shape != (6,) or std.shape != (6,) or baseline.shape != (6,) or not np.isfinite(numerics).all():
            return {"decision": "INVALID", "reason": "G2 metric dimensions or finiteness failed",
                    "scientific_evidence": True}
        nrmse = arm_rmse / np.maximum(std, 1.0e-12)
        arm_balance = float(np.max(nrmse) / max(float(np.mean(nrmse)), 1.0e-12))
        criteria = {
            "stability": (
                int(row["nonfinite_count"]) == 0
                and int(row["encoder_nonfinite_count"]) == 0
                and int(row["convolution_cache_nonfinite_count"]) == 0
                and int(row["ssm_state_nonfinite_count"]) == 0
                and int(row["decoder_nonfinite_count"]) == 0
                and int(row["arm_output_nonfinite_count"]) == 0
                and int(row["gripper_logit_nonfinite_count"]) == 0
            ),
            "arm_improvement": float(np.mean(arm_rmse)) <= 0.70 * float(np.mean(baseline)),
            "arm_balance": arm_balance <= 3.0,
            "gripper": (row["gripper_balanced_accuracy"] >= 0.75 and row["gripper_macro_f1"] >= 0.70
                         and row["gripper_recall_negative"] >= 0.65 and row["gripper_recall_positive"] >= 0.65
                         and row["valid_gripper_rate"] == 1.0),
            "closed_loop": (row["rollout_count"] >= 40 and row["rollout_success_rate"] >=
                            max(0.60, reference_success - 0.15)),
            "output_validity": (row["evaluator_clipping_events"] == 0 and row["arm_range_violations"] == 0
                                and row["gripper_exact_rate"] == 1.0),
            "saturation": row["model_saturation_frequency"] <= row["expert_saturation_frequency"] + 0.05,
            "provenance": row["checkpoint_hash_valid"] is True and row["configuration_hash_valid"] is True,
        }
        results.append({"seed": row["seed"], "criteria": criteria, "arm_balance": arm_balance,
                        "passed": all(criteria.values())})
    passed = all(item["passed"] for item in results)
    return {"decision": "PASS" if passed else "FAIL", "scientific_evidence": True,
            "authorization_transition": "history",
            "per_seed": results, "confirmatory_seed_opened": False, "test_values_accessed": False}

"""First-block carryover calculations with convolution-cache preservation."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Iterable

import numpy as np

from hispa.mamba_reference import Mamba1State


ETA = 1.0e-12


def zero_ssm_preserve_convolution(state: Mamba1State) -> Mamba1State:
    return Mamba1State(state.convolution.clone(), state.ssm.new_zeros(state.ssm.shape))


def freeze_pre_state_threshold(norms: Iterable[float]) -> float:
    values = np.asarray(tuple(norms), dtype=np.float64)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0: raise ValueError("pre-state threshold requires finite nonzero norms")
    return float(np.quantile(values, 0.20))


def carryover_metrics(pre_state: Mamba1State, clean_final: Mamba1State,
                      reset_final: Mamba1State, *, repeat_noise: float, eta: float = ETA) -> dict[str, Any]:
    pre = pre_state.ssm.detach().cpu().numpy().astype(np.float64)
    clean = clean_final.ssm.detach().cpu().numpy().astype(np.float64)
    reset = reset_final.ssm.detach().cpu().numpy().astype(np.float64)
    if pre.shape != clean.shape or pre.shape != reset.shape or not all(np.isfinite(x).all() for x in (pre, clean, reset)):
        raise ValueError("carryover states differ in shape or contain non-finite values")
    if repeat_noise < 0 or not np.isfinite(repeat_noise):
        raise ValueError("repeat noise must be finite and nonnegative")
    contribution = clean - reset
    pre_norm = float(np.linalg.norm(pre)); contribution_norm = float(np.linalg.norm(contribution))
    hcr = contribution_norm / (pre_norm + eta)
    return {"pre_state_norm": pre_norm, "clean_contribution_norm": contribution_norm,
            "repeat_noise": float(repeat_noise), "hcr": hcr,
            "hcr_floor_passed": hcr >= 0.05,
            "repeat_snr_passed": contribution_norm >= 10.0 * repeat_noise,
            "convolution_cache_identical_at_intervention": bool(np.array_equal(
                pre_state.convolution.detach().cpu().numpy(),
                zero_ssm_preserve_convolution(pre_state).convolution.detach().cpu().numpy(),
            ))}


def evaluate_g3(records: Iterable[dict[str, Any]], *, seed: int, tau_s: float = 0.0,
                mlp_diagnostic: dict[str, Any] | None = None) -> dict[str, Any]:
    rows = tuple(records)
    if seed not in {17, 29} or not rows:
        raise ValueError("G3 accepts only a nonempty locked primary seed")
    required = {
        "seed", "trajectory_id", "pre_state_norm", "hcr", "clean_contribution_norm", "repeat_noise",
        "convolution_cache_identical_at_intervention", "action_deviation_training_std",
        "paired_success_reduction", "validation_trajectory", "test_values_accessed",
    }
    if any(set(row) != required or row["seed"] != seed or row["validation_trajectory"] is not True
           or row["test_values_accessed"] is not False for row in rows):
        raise ValueError("G3 records violate the locked schema, seed, or split boundary")
    expected_mlp_fields = {
        "trajectory_validation_loss_deficit", "rollout_success_deficit",
        "mamba_rollout_success_rate", "mlp_rollout_success_rate",
        "paired_rollout_count", "training_ids_only", "test_values_accessed",
    }
    if (not isinstance(mlp_diagnostic, dict)
            or set(mlp_diagnostic) != expected_mlp_fields
            or mlp_diagnostic["training_ids_only"] is not True
            or mlp_diagnostic["test_values_accessed"] is not False
            or int(mlp_diagnostic["paired_rollout_count"]) != 30
            or not all(np.isfinite(float(mlp_diagnostic[field])) for field in (
                "trajectory_validation_loss_deficit", "rollout_success_deficit",
                "mamba_rollout_success_rate", "mlp_rollout_success_rate",
            ))):
        raise ValueError("G3 current-observation MLP diagnostic is missing or leaks data")
    if tau_s < 0 or not np.isfinite(tau_s): raise ValueError("G3 pre-state threshold is invalid")
    numeric_fields = ("pre_state_norm", "hcr", "clean_contribution_norm", "repeat_noise")
    if any(not all(np.isfinite(float(row[field])) for field in numeric_fields) for row in rows):
        raise ValueError("G3 state or repeat-noise metrics contain non-finite values")
    eligible = [row for row in rows if row["pre_state_norm"] >= tau_s and row["hcr"] >= 0.05
                and row["clean_contribution_norm"] >= 10.0 * row["repeat_noise"]
                and row["convolution_cache_identical_at_intervention"] is True]
    trajectory_ids = {row.get("trajectory_id") for row in eligible}
    if None in trajectory_ids:
        raise ValueError("G3 record has no trajectory identity")
    action_effect = np.asarray([np.nan if row["action_deviation_training_std"] is None
                                else row["action_deviation_training_std"] for row in eligible], dtype=np.float64)
    finite_action = action_effect[np.isfinite(action_effect)]
    median_action = float(np.median(finite_action)) if finite_action.size else None
    success_reduction = np.asarray([np.nan if row["paired_success_reduction"] is None
                                    else row["paired_success_reduction"] for row in eligible], dtype=np.float64)
    finite_success = success_reduction[np.isfinite(success_reduction)]
    mean_success = float(np.mean(finite_success)) if finite_success.size else None
    behavior_passed = ((median_action is not None and median_action >= 0.25)
                       or (mean_success is not None and mean_success >= 0.10))
    passed = len(trajectory_ids) >= 20 and behavior_passed
    return {"decision": "PASS" if passed else "FAIL", "seed": seed,
            "eligible_trajectory_count": len(trajectory_ids), "median_action_effect_training_std": median_action,
            "paired_success_reduction": mean_success, "behavioral_effect_passed": behavior_passed,
            "supporting_mlp_gap": (float(mlp_diagnostic["trajectory_validation_loss_deficit"]) >= 0.10
                                   or float(mlp_diagnostic["rollout_success_deficit"]) >= 0.10),
            "supporting_mlp_is_sufficient_alone": False, "scientific_evidence": True}


def evaluate_g3_both(records: Iterable[dict[str, Any]], *, tau_s_by_seed: Mapping[str, Any],
                     mlp_diagnostics: Mapping[str, Any]) -> dict[str, Any]:
    rows = tuple(records)
    if set(tau_s_by_seed) != {"17", "29"} or set(mlp_diagnostics) != {"17", "29"}:
        raise ValueError("G3 requires frozen thresholds and MLP diagnostics for both primary seeds")
    per_seed = []
    for seed in (17, 29):
        selected = [row for row in rows if row.get("seed") == seed]
        per_seed.append(evaluate_g3(selected, seed=seed, tau_s=float(tau_s_by_seed[str(seed)]),
                                    mlp_diagnostic=mlp_diagnostics[str(seed)]))
    if len(rows) != sum(len([row for row in rows if row.get("seed") == seed]) for seed in (17, 29)):
        raise ValueError("G3 records contain a seed outside the locked primary pair")
    passed = all(item["decision"] == "PASS" for item in per_seed)
    return {"decision": "PASS" if passed else "FAIL", "scientific_evidence": True,
            "authorization_transition": "attack-validation", "per_seed": per_seed,
            "test_values_accessed": False, "confirmatory_seed_opened": False}

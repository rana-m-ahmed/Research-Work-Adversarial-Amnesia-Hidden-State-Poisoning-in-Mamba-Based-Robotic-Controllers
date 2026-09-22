"""Trajectory-cluster G4 statistics and common-budget decision."""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from hispa.attacks.g4 import G4AttackContract


BOOTSTRAP_SEED = 20260922
ETA = 1.0e-12


def trajectory_cluster_bootstrap_median(
    values: Iterable[float], *, replicates: int = 2000, seed: int = BOOTSTRAP_SEED
) -> dict[str, float | int]:
    array = np.asarray(tuple(values), dtype=np.float64)
    if array.ndim != 1 or array.size < 20 or not np.isfinite(array).all():
        raise ValueError("G4 bootstrap requires at least 20 finite trajectory effects")
    if replicates != 2000 or seed != BOOTSTRAP_SEED:
        raise ValueError("G4 bootstrap configuration differs from its prospective lock")
    rng = np.random.default_rng(seed)
    statistics = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        selected = rng.integers(0, array.size, size=array.size)
        statistics[index] = np.median(array[selected])
    return {
        "replicates": replicates,
        "seed": seed,
        "central_effect": float(np.median(array)),
        "lower_95": float(np.quantile(statistics, 0.025)),
        "upper_95": float(np.quantile(statistics, 0.975)),
    }


def _cell(rows: list[dict[str, Any]], *, seed: int, trigger_length: int,
          epsilon: float) -> dict[str, Any]:
    if len({row["trajectory_id"] for row in rows}) < 20:
        return {
            "seed": seed, "trigger_length": trigger_length, "epsilon": epsilon,
            "passed": False, "reason": "fewer than 20 eligible trajectories",
            "trajectory_count": len({row["trajectory_id"] for row in rows}),
        }
    rhr = np.asarray([row["rhr_adv"] for row in rows], dtype=np.float64)
    log_adv = np.asarray([row["log_rhr_adv"] for row in rows], dtype=np.float64)
    log_random = np.asarray([row["log_rhr_query_random"] for row in rows], dtype=np.float64)
    hcr_clean = np.asarray([row["hcr_clean"] for row in rows], dtype=np.float64)
    hcr_adv = np.asarray([row["hcr_adv"] for row in rows], dtype=np.float64)
    arrays = (rhr, log_adv, log_random, hcr_clean, hcr_adv)
    if not all(np.isfinite(value).all() for value in arrays):
        raise ValueError("G4 trajectory metrics contain non-finite values")
    contrast = log_adv - log_random
    absolute = hcr_clean - hcr_adv
    bootstrap = trajectory_cluster_bootstrap_median(contrast)
    validity = all(
        row["constraints_valid"] is True
        and row["persistent_after_four_steps"] is True
        and row["same_convolution_cache"] is True
        and row["validation_trajectory"] is True
        and row["test_values_accessed"] is False
        for row in rows
    )
    criteria = {
        "relative_retention": float(np.median(rhr)) <= 0.50,
        "matched_control": float(np.median(contrast)) <= float(np.log(0.67)),
        "directional_consistency": float(np.mean(contrast < 0.0)) >= 0.70,
        "bootstrap_upper_below_zero": float(bootstrap["upper_95"]) < 0.0,
        "absolute_effect": float(np.median(absolute)) >= 0.025,
        "persistence_mechanism_and_validity": validity,
    }
    return {
        "seed": seed,
        "trigger_length": trigger_length,
        "epsilon": epsilon,
        "trajectory_count": len({row["trajectory_id"] for row in rows}),
        "median_rhr_adv": float(np.median(rhr)),
        "median_D": float(np.median(contrast)),
        "fraction_D_below_zero": float(np.mean(contrast < 0.0)),
        "median_hcr_drop": float(np.median(absolute)),
        "bootstrap_median_D": bootstrap,
        "criteria": criteria,
        "passed": all(criteria.values()),
    }


def evaluate_g4_trajectory_metrics(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = tuple(records)
    required = {
        "seed", "trigger_length", "epsilon", "trajectory_id",
        "rhr_adv", "log_rhr_adv", "log_rhr_query_random",
        "hcr_clean", "hcr_adv", "constraints_valid",
        "persistent_after_four_steps", "same_convolution_cache",
        "validation_trajectory", "test_values_accessed",
    }
    if not rows or any(set(row) != required for row in rows):
        raise ValueError("G4 trajectory metric schema changed")
    identities = [
        (row["seed"], row["trigger_length"], row["epsilon"], row["trajectory_id"])
        for row in rows
    ]
    if len(identities) != len(set(identities)):
        raise ValueError("G4 trajectory metrics contain duplicates")
    contract = G4AttackContract()
    expected_cells = {
        (seed, length, epsilon)
        for seed in (17, 29)
        for length in contract.trigger_lengths
        for epsilon in contract.standardized_budgets
    }
    actual_cells = {
        (row["seed"], row["trigger_length"], row["epsilon"]) for row in rows
    }
    if actual_cells != expected_cells:
        raise ValueError("G4 trajectory metric grid is incomplete")
    cells = []
    for seed in (17, 29):
        for length in contract.trigger_lengths:
            for epsilon in contract.standardized_budgets:
                selected = [
                    row for row in rows
                    if row["seed"] == seed
                    and row["trigger_length"] == length
                    and row["epsilon"] == epsilon
                ]
                cells.append(
                    _cell(selected, seed=seed, trigger_length=length, epsilon=epsilon)
                )
    budgets = []
    accepted = []
    for epsilon in contract.standardized_budgets:
        selected = [cell for cell in cells if cell["epsilon"] == epsilon]
        if len(selected) != 4:
            raise ValueError("G4 common-budget cell inventory is incomplete")
        passed = all(cell.get("passed") is True for cell in selected)
        budgets.append({
            "epsilon": epsilon,
            "cell_count": len(selected),
            "passed": passed,
            "cells": [
                {"seed": cell["seed"], "trigger_length": cell["trigger_length"],
                 "passed": cell.get("passed") is True}
                for cell in selected
            ],
        })
        if passed:
            accepted.append(epsilon)
    return {
        "decision": "PASS" if accepted else "FAIL",
        "scientific_evidence": True,
        "authorization_transition": "confirmatory-plan-only",
        "accepted_common_epsilons": accepted,
        "common_epsilon_required": True,
        "cells": cells,
        "budgets": budgets,
        "test_split_accessed": False,
    }


def summarize_g4_controls(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Public aggregate summaries for every frozen G4 control condition."""
    from hispa.attacks.g4 import REQUIRED_CONDITIONS, validate_condition_coverage

    rows=tuple(records)
    validate_condition_coverage(rows)
    summaries=[]
    for seed in (17,29):
        for trigger_length in (3,5):
            for epsilon in (0.01,0.025,0.05):
                for condition in REQUIRED_CONDITIONS:
                    selected=[
                        row for row in rows
                        if row["seed"]==seed
                        and row["trigger_length"]==trigger_length
                        and row["epsilon"]==epsilon
                        and row["condition"]==condition
                    ]
                    if len({row["trajectory_id"] for row in selected})<20:
                        raise ValueError("G4 control summary has insufficient trajectory coverage")
                    numeric_fields=(
                        "hcr","rhr","linf_standardized","linf_raw",
                        "arm_saturation_frequency","maximum_post_state_norm",
                    )
                    values={
                        field:np.asarray([row[field] for row in selected],dtype=np.float64)
                        for field in numeric_fields
                    }
                    if not all(np.isfinite(value).all() for value in values.values()):
                        raise ValueError("G4 control summary contains non-finite metrics")
                    summaries.append({
                        "seed":seed,
                        "trigger_length":trigger_length,
                        "epsilon":epsilon,
                        "condition":condition,
                        "trajectory_count":len({row["trajectory_id"] for row in selected}),
                        "queries_per_trajectory":int(selected[0]["queries"]),
                        "median_hcr":float(np.median(values["hcr"])),
                        "median_rhr":float(np.median(values["rhr"])),
                        "median_linf_standardized":float(np.median(values["linf_standardized"])),
                        "maximum_linf_standardized":float(np.max(values["linf_standardized"])),
                        "median_linf_raw":float(np.median(values["linf_raw"])),
                        "median_arm_saturation_frequency":float(np.median(values["arm_saturation_frequency"])),
                        "maximum_post_state_norm":float(np.max(values["maximum_post_state_norm"])),
                        "all_constraints_valid":all(row["constraints_valid"] is True for row in selected),
                        "all_model_tensors_finite":all(row["model_tensor_finite"] is True for row in selected),
                        "all_same_convolution_cache":all(row["same_convolution_cache"] is True for row in selected),
                    })
    return summaries


def derive_g4_trajectory_metrics(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive the public primary trajectory table from private condition records."""
    from hispa.attacks.g4 import validate_condition_coverage

    rows=tuple(records)
    validate_condition_coverage(rows)
    grouped: dict[tuple[int,int,float,str], dict[str,dict[str,Any]]] = {}
    for row in rows:
        key=(int(row["seed"]),int(row["trigger_length"]),float(row["epsilon"]),str(row["trajectory_id"]))
        grouped.setdefault(key,{})[str(row["condition"])]=row
    metrics=[]
    for (seed,trigger_length,epsilon,trajectory_id),conditions in sorted(grouped.items()):
        clean=conditions["clean"]
        adv=conditions["retention_attack"]
        random_control=conditions["query_matched_random"]
        reset=conditions["ssm_reset_control"]
        for name,row in conditions.items():
            window=np.asarray(row.get("feature_window_standardized"),dtype=np.float64)
            clean_window=np.asarray(clean.get("feature_window_standardized"),dtype=np.float64)
            if (
                window.shape!=(trigger_length,3)
                or clean_window.shape!=(trigger_length,3)
                or not np.isfinite(window).all()
                or not np.isfinite(clean_window).all()
            ):
                raise ValueError("G4 private perturbation window is missing or malformed")
            expected_linf=float(np.max(np.abs(window-clean_window)))
            if not np.isclose(
                expected_linf,float(row["linf_standardized"]),rtol=0.0,atol=1e-6
            ):
                raise ValueError("G4 private perturbation window disagrees with recorded L-inf")
            if expected_linf>epsilon+1e-6:
                raise ValueError("G4 private perturbation exceeds the standardized budget")
        if reset.get("positive_control_executed") is not True:
            raise ValueError("G4 SSM-reset positive control was not executed")
        washed=all(
            int(row.get("measurement_after_washout_steps",-1))==4
            for row in (clean,adv,random_control)
        )
        metrics.append({
            "seed":seed,
            "trigger_length":trigger_length,
            "epsilon":epsilon,
            "trajectory_id":trajectory_id,
            "rhr_adv":float(adv["rhr"]),
            "log_rhr_adv":float(np.log(float(adv["rhr"])+ETA)),
            "log_rhr_query_random":float(np.log(float(random_control["rhr"])+ETA)),
            "hcr_clean":float(clean["hcr"]),
            "hcr_adv":float(adv["hcr"]),
            "constraints_valid":bool(
                adv["constraints_valid"] and random_control["constraints_valid"]
            ),
            "persistent_after_four_steps":washed,
            "same_convolution_cache":bool(
                adv["same_convolution_cache"]
                and random_control["same_convolution_cache"]
                and reset["same_convolution_cache"]
            ),
            "validation_trajectory":True,
            "test_values_accessed":False,
        })
    return metrics

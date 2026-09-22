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

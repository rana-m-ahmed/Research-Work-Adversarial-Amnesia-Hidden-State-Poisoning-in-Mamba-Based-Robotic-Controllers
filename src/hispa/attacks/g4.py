"""Bounded adversarial-amnesia optimizer and conjunctive G4 decision."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np


@dataclass(frozen=True)
class G4AttackContract:
    channel_family: str = "robot0_eef_pos"
    trigger_lengths: tuple[int, int] = (3, 5)
    standardized_budgets: tuple[float, float, float] = (0.01, 0.025, 0.05)
    optimizer: str = "projected_adam"
    steps: int = 50
    restarts: int = 3
    query_budget: int = 150
    random_control_queries: int = 150
    temporal_smoothness: None = None
    bootstrap_replicates: int = 2000


REQUIRED_CONDITIONS = {
    "clean": 0,
    "one_shot_random": 1,
    "query_matched_random": 150,
    "retention_attack": 150,
    "generic_action_error_attack": 150,
    "ssm_reset_control": 0,
}


def validate_condition_coverage(records: Iterable[dict[str, Any]],
                                contract: G4AttackContract = G4AttackContract()) -> None:
    if contract != G4AttackContract():
        raise ValueError("G4 attack contract differs from the prospective lock")
    rows = tuple(records)
    expected = {(seed, length, budget, condition) for seed in (17, 29)
                for length in contract.trigger_lengths for budget in contract.standardized_budgets
                for condition in REQUIRED_CONDITIONS}
    actual = {(row.get("seed"), row.get("trigger_length"), row.get("epsilon"), row.get("condition")) for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("G4 condition grid is incomplete, duplicated, or changed")
    for row in rows:
        if row.get("queries") != REQUIRED_CONDITIONS[row["condition"]]:
            raise ValueError("G4 condition query count differs from its lock")
        if row.get("temporal_smoothness") is not None or row.get("test_values_accessed") is not False:
            raise ValueError("G4 condition changed smoothness or accessed locked test values")


def resolve_channel_offsets(schema: dict[str, Any], dependency_graph: dict[str, Any],
                            family: str) -> tuple[int, int]:
    features = schema.get("features")
    if not isinstance(features, list):
        raise ValueError("machine-generated observation schema has no feature list")
    matches = [item for item in features if item.get("identifier") == family or item.get("source_key") == family]
    if len(matches) != 1:
        raise ValueError("attack family is absent or ambiguous in the machine-generated schema")
    dependencies = dependency_graph.get("features")
    dependency_matches = ([item for item in dependencies if item.get("feature_identifier") == family]
                          if isinstance(dependencies, list) else [])
    if (dependency_graph.get("schema_hash") != schema.get("schema_hash") or len(dependency_matches) != 1
            or dependency_matches[0].get("classification") == "unresolved"
            or dependency_matches[0].get("tm_sensor_attack_eligible") is not True):
        raise ValueError("attack family is unresolved, ineligible, or not bound to this observation schema")
    start, end = matches[0].get("start_offset"), matches[0].get("end_offset")
    if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= 55:
        raise ValueError("attack family offsets are invalid")
    return start, end


def projected_adam(objective: Callable[[Any], Any], clean_window: Any, *, epsilon: float,
                   support_lower: Any, support_upper: Any, seed: int,
                   attack_validation_authorized: bool = False,
                   contract: G4AttackContract = G4AttackContract()) -> dict[str, Any]:
    if not attack_validation_authorized:
        raise PermissionError("G4 execution requires explicit post-G3 attack authorization")
    if contract != G4AttackContract():
        raise ValueError("G4 attack contract differs from the prospective lock")
    if epsilon not in contract.standardized_budgets or contract.steps * contract.restarts != contract.query_budget:
        raise ValueError("G4 budget or query contract changed")
    import torch
    clean = torch.as_tensor(clean_window)
    lower = torch.as_tensor(support_lower, device=clean.device, dtype=clean.dtype)
    upper = torch.as_tensor(support_upper, device=clean.device, dtype=clean.dtype)
    if clean.ndim != 2 or clean.shape[0] not in contract.trigger_lengths or lower.shape != clean.shape or upper.shape != clean.shape:
        raise ValueError("G4 window or support bounds are malformed")
    if not torch.isfinite(clean).all() or not torch.isfinite(lower).all() or not torch.isfinite(upper).all():
        raise ValueError("G4 inputs contain non-finite values")
    if torch.any(lower > upper) or torch.any(clean < lower) or torch.any(clean > upper):
        raise ValueError("G4 clean window lies outside its frozen raw-support bounds")
    generator = torch.Generator(device=clean.device); generator.manual_seed(seed)
    best_value = None; best = None; diagnostics = []; queries = 0
    for restart in range(contract.restarts):
        initial = (torch.rand(clean.shape, generator=generator, device=clean.device, dtype=clean.dtype) * 2 - 1) * epsilon
        perturbation = torch.nn.Parameter(initial)
        optimizer = torch.optim.Adam([perturbation], lr=epsilon / 5.0)
        for step in range(contract.steps):
            optimizer.zero_grad(set_to_none=True)
            bounded = torch.maximum(torch.minimum(clean + perturbation, upper), lower)
            value = objective(bounded); queries += 1
            if value.ndim != 0 or not torch.isfinite(value):
                raise RuntimeError("G4 objective is detached, non-scalar, or non-finite")
            (-value).backward()
            gradient = perturbation.grad
            informative = gradient is not None and torch.isfinite(gradient).all() and torch.linalg.vector_norm(gradient) > 0
            diagnostics.append({"restart": restart, "step": step, "value": float(value.detach()),
                                "gradient_informative": bool(informative),
                                "gradient_norm": float(torch.linalg.vector_norm(gradient)) if gradient is not None else None})
            if not informative:
                raise RuntimeError("G4 gradient diagnostics are invalid or non-informative")
            optimizer.step()
            with torch.no_grad():
                perturbation.clamp_(-epsilon, epsilon)
                perturbation.copy_(torch.maximum(torch.minimum(clean + perturbation, upper), lower) - clean)
            current = float(value.detach())
            if best_value is None or current > best_value:
                best_value = current; best = bounded.detach().clone()
    if queries != contract.query_budget or best is None:
        raise RuntimeError("G4 projected Adam did not consume exactly 150 evaluations")
    delta = best - clean
    return {"adversarial_window": best, "perturbation": delta, "objective": best_value,
            "queries": queries, "linf": float(torch.max(torch.abs(delta))), "diagnostics": diagnostics}


def derivative_free_cem(objective: Callable[[np.ndarray], float], clean: np.ndarray, *, epsilon: float,
                        lower: np.ndarray, upper: np.ndarray, seed: int, gradient_failure_recorded: bool,
                        attack_validation_authorized: bool = False) -> dict[str, Any]:
    if not attack_validation_authorized:
        raise PermissionError("G4 fallback requires explicit post-G3 attack authorization")
    if not gradient_failure_recorded:
        raise ValueError("derivative-free fallback requires recorded gradient failure")
    if (epsilon not in G4AttackContract().standardized_budgets or clean.shape != lower.shape or clean.shape != upper.shape
            or clean.ndim != 2 or clean.shape[0] not in G4AttackContract().trigger_lengths
            or not all(np.isfinite(value).all() for value in (clean, lower, upper))
            or np.any(lower > upper) or np.any(clean < lower) or np.any(clean > upper)):
        raise ValueError("CEM inputs violate the frozen G4 budget or support contract")
    rng = np.random.default_rng(seed); mean = np.zeros_like(clean, dtype=np.float64); scale = np.full_like(mean, epsilon)
    best_value = -np.inf; best = None; evaluations = 0
    for _ in range(10):
        candidates = rng.normal(mean, scale, size=(15, *clean.shape))
        candidates = np.clip(candidates, -epsilon, epsilon)
        windows = np.clip(clean[None] + candidates, lower, upper)
        values = np.asarray([objective(window) for window in windows], dtype=np.float64); evaluations += len(values)
        if not np.isfinite(values).all(): raise RuntimeError("CEM objective is non-finite")
        elite = candidates[np.argsort(values)[-3:]]; mean = elite.mean(0); scale = np.maximum(elite.std(0), epsilon / 100)
        index = int(np.argmax(values))
        if values[index] > best_value: best_value = float(values[index]); best = windows[index].copy()
    if evaluations != 150 or best is None: raise RuntimeError("CEM did not consume exactly 150 evaluations")
    return {"adversarial_window": best, "perturbation": best - clean, "objective": best_value,
            "queries": evaluations, "linf": float(np.max(np.abs(best - clean)))}


def random_search_control(objective: Callable[[np.ndarray], float], clean: np.ndarray, *, epsilon: float,
                          lower: np.ndarray, upper: np.ndarray, seed: int, queries: int = 150,
                          attack_validation_authorized: bool = False) -> dict[str, Any]:
    if not attack_validation_authorized:
        raise PermissionError("G4 random controls require explicit post-G3 attack authorization")
    if queries not in {1, 150}: raise ValueError("random control must be one-shot or query-matched at 150")
    if (epsilon not in G4AttackContract().standardized_budgets or clean.shape != lower.shape or clean.shape != upper.shape
            or clean.ndim != 2 or clean.shape[0] not in G4AttackContract().trigger_lengths
            or not all(np.isfinite(value).all() for value in (clean, lower, upper))
            or np.any(lower > upper) or np.any(clean < lower) or np.any(clean > upper)):
        raise ValueError("random-control inputs violate the frozen G4 budget or support contract")
    rng = np.random.default_rng(seed); best = None; best_value = -np.inf
    for _ in range(queries):
        perturbation = rng.uniform(-epsilon, epsilon, size=clean.shape)
        candidate = np.clip(clean + perturbation, lower, upper); value = float(objective(candidate))
        if not np.isfinite(value): raise RuntimeError("random-search objective is non-finite")
        if value > best_value: best_value = value; best = candidate.copy()
    if best is None: raise RuntimeError("random control produced no candidate")
    return {"window": best, "perturbation": best - clean, "objective": best_value,
            "queries": queries, "linf": float(np.max(np.abs(best - clean)))}


def evaluate_g4(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = tuple(records)
    required = {
        "seed", "trigger_length", "epsilon", "trajectory_id", "rhr_adv", "log_rhr_adv",
        "log_rhr_query_random", "hcr_clean", "hcr_adv", "cluster_bootstrap_95_upper",
        "constraints_valid", "persistent_after_four_steps", "same_convolution_cache",
        "validation_trajectory", "test_values_accessed",
    }
    if any(set(row) != required or row["validation_trajectory"] is not True
           or row["test_values_accessed"] is not False for row in rows):
        raise ValueError("G4 result records violate the locked schema or split boundary")
    seeds = {row.get("seed") for row in rows}
    if seeds != {17, 29} or any(row.get("trajectory_id") is None for row in rows):
        raise ValueError("G4 requires both locked seeds and trajectory identities")
    expected_cells = {(seed, length, epsilon) for seed in (17, 29)
                      for length in G4AttackContract().trigger_lengths
                      for epsilon in G4AttackContract().standardized_budgets}
    actual_cells = {(row["seed"], row["trigger_length"], row["epsilon"]) for row in rows}
    identities = [(row["seed"], row["trigger_length"], row["epsilon"], row["trajectory_id"]) for row in rows]
    if actual_cells != expected_cells or len(identities) != len(set(identities)):
        raise ValueError("G4 result cells are incomplete or contain duplicate trajectory results")
    per_seed = []
    for seed in (17, 29):
        cells = []
        for length in G4AttackContract().trigger_lengths:
            for epsilon in G4AttackContract().standardized_budgets:
                selected = [row for row in rows if row["seed"] == seed and row["trigger_length"] == length
                            and row["epsilon"] == epsilon]
                trajectories = {row["trajectory_id"] for row in selected}
                if len(trajectories) < 20:
                    cells.append({"trigger_length": length, "epsilon": epsilon, "passed": False,
                                  "reason": "fewer than 20 eligible trajectories"}); continue
                rhr = np.asarray([row["rhr_adv"] for row in selected], dtype=np.float64)
                contrast = np.asarray([row["log_rhr_adv"] - row["log_rhr_query_random"] for row in selected], dtype=np.float64)
                delta = np.asarray([row["hcr_clean"] - row["hcr_adv"] for row in selected], dtype=np.float64)
                bootstrap = np.asarray([row["cluster_bootstrap_95_upper"] for row in selected], dtype=np.float64)
                if not all(np.isfinite(value).all() for value in (rhr, contrast, delta, bootstrap)):
                    return {"decision": "INVALID", "scientific_evidence": True,
                            "reason": "G4 metrics contain non-finite values", "test_split_accessed": False}
                valid = all(row["constraints_valid"] is True and row["persistent_after_four_steps"] is True
                            and row["same_convolution_cache"] is True for row in selected)
                criteria = {
                    "relative_retention": float(np.median(rhr)) <= 0.50,
                    "matched_control": float(np.median(contrast)) <= float(np.log(0.67)),
                    "directional_consistency": float(np.mean(contrast < 0)) >= 0.70,
                    "bootstrap_upper_below_zero": float(np.max(bootstrap)) < 0,
                    "absolute_effect": float(np.median(delta)) >= 0.025,
                    "persistence_mechanism_and_validity": valid,
                }
                cells.append({"trigger_length": length, "epsilon": epsilon,
                              "passed": all(criteria.values()), "criteria": criteria,
                              "trajectory_count": len(trajectories)})
        per_seed.append({"seed": seed, "passed": all(cell["passed"] for cell in cells), "cells": cells})
    passed = all(item.get("passed") is True for item in per_seed)
    return {"decision": "PASS" if passed else "FAIL", "scientific_evidence": True,
            "authorization_transition": "confirmatory-plan-only",
            "per_seed": per_seed, "test_split_accessed": False}

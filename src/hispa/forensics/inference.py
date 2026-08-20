"""Inference isolation and exact first-divergence classification."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Protocol

import numpy as np

from hispa.forensics.rng import RNGSnapshot
from hispa.forensics.telemetry import array_hash, mapping_hash, trace_hash
from hispa.forensics.validator import assess_action


class TraceablePolicy(Protocol):
    def reset(self) -> None: ...
    def step(self, observation: Mapping[str, Any], mode: str) -> dict[str, Any]: ...


TRACE_FIELDS = (
    "observation_hash", "pre_hidden_hash", "pre_cell_hash", "rnn_counter",
    "distribution_hash", "network_action_hash", "final_action_hash",
    "post_hidden_hash", "post_cell_hash", "rng_hash",
)


def first_divergence(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
    if len(left) != len(right):
        return {"status": "DIVERGED", "timestep": min(len(left), len(right)), "field": "trace_length",
                "left": len(left), "right": len(right)}
    for timestep, (a, b) in enumerate(zip(left, right, strict=True)):
        for field in TRACE_FIELDS:
            if a.get(field) != b.get(field):
                return {"status": "DIVERGED", "timestep": timestep, "field": field,
                        "left": a.get(field), "right": b.get(field)}
    return {"status": "IDENTICAL", "timestep": None, "field": None}


def classify_inference_divergence(value: dict[str, Any]) -> str:
    field = value.get("field")
    if field in {"network_action_hash", "distribution_hash", "final_action_hash"}:
        return "POLICY_DISTRIBUTION_SAMPLING_OR_ACTION_TRANSFORMATION"
    if field in {"pre_hidden_hash", "pre_cell_hash", "post_hidden_hash", "post_cell_hash", "rnn_counter"}:
        return "RECURRENT_RESET_KERNEL_INPUT_OR_RNG"
    if field == "observation_hash":
        return "OBSERVATION_INPUT_DIFFERENCE"
    if field == "rng_hash":
        return "RNG_LIFECYCLE_DIFFERENCE"
    if field is None:
        return "NO_INFERENCE_DIVERGENCE"
    return "TRACE_COVERAGE_OR_LENGTH_DIFFERENCE"


def run_fixed_sequence(
    policy: TraceablePolicy,
    observations: Iterable[Mapping[str, Any]],
    *,
    mode: str,
    restore_rng: RNGSnapshot | None = None,
) -> list[dict[str, Any]]:
    policy.reset()
    if restore_rng is not None:
        restore_rng.restore()
    rows = []
    for timestep, observation in enumerate(observations):
        payload = policy.step(observation, mode)
        if not isinstance(payload, dict) or "final_action" not in payload:
            raise RuntimeError("traceable policy did not return a complete action payload")
        final = np.asarray(payload["final_action"])
        assessment = assess_action(final)
        rows.append({
            "timestep": timestep,
            "observation_hash": mapping_hash(observation),
            "pre_hidden_hash": payload.get("pre_hidden_hash"),
            "pre_cell_hash": payload.get("pre_cell_hash"),
            "post_hidden_hash": payload.get("post_hidden_hash"),
            "post_cell_hash": payload.get("post_cell_hash"),
            "rnn_counter": payload.get("rnn_counter"),
            "distribution_hash": payload.get("distribution_hash"),
            "network_action_hash": array_hash(payload.get("network_action", final)),
            "final_action_hash": array_hash(final),
            "rng_hash": payload.get("rng_hash"),
            "valid": assessment.valid,
            "primary_reason": assessment.primary_reason,
            "all_reasons": list(assessment.all_reasons),
        })
    return rows


def stateless_repeat(
    factory: Callable[[], TraceablePolicy], observation: Mapping[str, Any], *, mode: str,
    repetitions: int, restore_rng: bool,
) -> dict[str, Any]:
    if repetitions < 2:
        raise ValueError("at least two stateless repetitions are required")
    snapshot = RNGSnapshot.capture()
    traces = []
    for _ in range(repetitions):
        policy = factory()
        traces.append(run_fixed_sequence(policy, [observation], mode=mode,
                                         restore_rng=snapshot if restore_rng else None))
    hashes = [trace_hash([row["final_action_hash"] for row in trace]) for trace in traces]
    return {"mode": mode, "repetitions": repetitions, "rng_restored": restore_rng,
            "trace_hashes": hashes, "identical": len(set(hashes)) == 1,
            "first_divergence": first_divergence(traces[0], traces[1])}


def determinism_interpretation(results: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "collector-inference-interpretation/v1",
        "scientific_evidence": False,
        "restored_rng_removes_divergence": results.get("restored_rng_identical") is True
        and results.get("unrestored_rng_identical") is False,
        "interpretation": (
            "EXPLICIT_STOCHASTIC_SAMPLING_OR_RNG_LIFECYCLE"
            if results.get("restored_rng_identical") is True and results.get("unrestored_rng_identical") is False
            else "REQUIRES_FIRST_DIVERGENCE_TRACE"
        ),
        "warning": "Expected distribution sampling is not CUDA nondeterminism.",
    }

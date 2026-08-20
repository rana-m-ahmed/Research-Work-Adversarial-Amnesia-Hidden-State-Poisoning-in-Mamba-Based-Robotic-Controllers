"""Simulator restoration and closed-loop first-divergence utilities."""
from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping, Protocol

import numpy as np

from hispa.forensics.telemetry import array_hash, mapping_hash
from hispa.forensics.validator import assess_action


class RestorableSimulator(Protocol):
    def restore(self, state: np.ndarray, model_xml: str) -> Any: ...
    def sim_state(self) -> np.ndarray: ...
    def step(self, action: np.ndarray) -> Any: ...


def fixed_action_replay(
    factory: Callable[[], RestorableSimulator], state: np.ndarray, model_xml: str,
    actions: Iterable[np.ndarray], repetitions: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    action_list = [np.asarray(action, dtype=np.float64) for action in actions]
    if not action_list or repetitions < 2:
        raise ValueError("fixed-action replay requires actions and at least two repetitions")
    rows: list[dict[str, Any]] = []
    trace_hashes = []
    for repetition in range(repetitions):
        simulator = factory()
        close = getattr(simulator, "close", None)
        try:
            simulator.restore(np.asarray(state, dtype=np.float64), model_xml)
            hashes = [array_hash(simulator.sim_state())]
            for timestep, action in enumerate(action_list):
                pre = simulator.sim_state()
                simulator.step(action)
                post = simulator.sim_state()
                hashes.append(array_hash(post))
                rows.append({"repetition": repetition, "timestep": timestep,
                             "pre_state_hash": array_hash(pre), "action_hash": array_hash(action),
                             "post_state_hash": array_hash(post)})
            trace_hashes.append(array_hash(np.frombuffer("".join(hashes).encode(), dtype=np.uint8)))
        finally:
            if callable(close):
                close()
    first = None
    reference = [row for row in rows if row["repetition"] == 0]
    for repetition in range(1, repetitions):
        candidate = [row for row in rows if row["repetition"] == repetition]
        for left, right in zip(reference, candidate, strict=True):
            if left["post_state_hash"] != right["post_state_hash"]:
                first = {"repetition": repetition, "timestep": left["timestep"],
                         "classification": "SAME_ACTION_DIFFERENT_NEXT_SIMULATOR_STATE"}
                break
        if first:
            break
    return rows, {"identical": len(set(trace_hashes)) == 1, "trace_hashes": trace_hashes,
                  "first_divergence": first}


def closed_loop_first_divergence(left: list[dict[str, Any]], right: list[dict[str, Any]]) -> dict[str, Any]:
    stages = ("simulator_state_hash", "observation_hash", "recurrent_state_hash", "action_hash", "next_state_hash")
    for timestep, (a, b) in enumerate(zip(left, right, strict=False)):
        for stage in stages:
            if a.get(stage) != b.get(stage):
                if stage == "action_hash":
                    classification = "POLICY_OUTPUT_SAMPLING_OR_ACTION_TRANSFORMATION"
                elif stage == "recurrent_state_hash":
                    classification = "RESET_RECURRENCE_KERNEL_OR_RNG"
                elif stage == "next_state_hash" and a.get("action_hash") == b.get("action_hash"):
                    classification = "SIMULATOR_OR_CONTROLLER_RESTORATION"
                elif stage == "observation_hash":
                    classification = "PREVIOUS_SIMULATOR_OR_OBSERVATION_CONSTRUCTION"
                else:
                    classification = "SIMULATOR_STATE_IDENTITY"
                return {"status": "DIVERGED", "timestep": timestep, "stage": stage,
                        "classification": classification}
    if len(left) != len(right):
        return {"status": "DIVERGED", "timestep": min(len(left), len(right)),
                "stage": "trace_length", "classification": "TERMINATION_OR_COVERAGE"}
    return {"status": "IDENTICAL", "timestep": None, "stage": None, "classification": "NO_DIVERGENCE"}


def closed_loop_replay(
    simulator_factory: Callable[[], RestorableSimulator], policy_factory: Callable[[], Any],
    cases: Iterable[Mapping[str, Any]], *, horizon: int = 400, repetitions: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compare paired real closed-loop traces and localise their first divergence."""
    if horizon <= 0 or repetitions != 2:
        raise ValueError("closed-loop forensics requires a positive horizon and exactly two paired repetitions")
    simulator = simulator_factory()
    policy = policy_factory()
    rows: list[dict[str, Any]] = []
    divergences: list[dict[str, Any]] = []
    invalid_counts = [0, 0]
    disagreements = 0
    case_list = list(cases)
    traces_by_state: dict[str, list[list[dict[str, Any]] | None]] = {
        str(case["index"]): [None] * repetitions for case in case_list
    }
    successes_by_state: dict[str, list[bool | None]] = {
        str(case["index"]): [None] * repetitions for case in case_list
    }
    try:
        # Match the historical qualification loop exactly: repetition outer,
        # state identity inner. Changing this order changes the global RNG
        # lifecycle and would prevent faithful failure-signature reproduction.
        for repetition in range(repetitions):
            for case in case_list:
                state_id = str(case["index"])
                initial_state = np.asarray(case["state"], dtype=np.float64)
                model_xml = str(case["model_xml"])
                observation = simulator.restore(initial_state, model_xml)
                policy.reset()
                trace: list[dict[str, Any]] = []
                invalid = False
                for timestep in range(horizon):
                    pre_state = simulator.sim_state()
                    payload = policy.step(observation, "production")
                    raw_action = np.asarray(payload["network_action"], dtype=np.float64)
                    final_action = np.asarray(payload["final_action"], dtype=np.float64)
                    assessment = assess_action(raw_action)
                    assessed = assessment.as_dict()
                    row = {
                        "state_id": state_id, "repetition": repetition, "timestep": timestep,
                        "simulator_state_hash": array_hash(pre_state),
                        "observation_hash": mapping_hash(observation),
                        "recurrent_state_hash": payload["pre_hidden_hash"],
                        "cell_state_hash": payload["pre_cell_hash"],
                        "distribution_hash": payload["distribution_hash"],
                        "action_hash": array_hash(raw_action),
                        "final_action_hash": array_hash(final_action),
                        "rng_hash": payload["rng_hash"],
                        "valid": assessment.valid, "primary_reason": assessment.primary_reason,
                        "all_reasons": list(assessment.all_reasons),
                        "reason_bitmask": assessed["reason_bitmask"],
                        "violating_dimensions": assessed["violating_dimensions"],
                        "positive_excess": assessed["positive_excess"],
                        "negative_excess": assessed["negative_excess"],
                        "absolute_excess": assessed["absolute_excess"],
                        "valid_margin": assessed["valid_margin"],
                        "maximum_excess": assessed["maximum_excess"],
                        "first_invalid_indicator": not assessment.valid,
                        "next_state_hash": None, "reward": None, "success": None,
                        "terminated": None, "truncated": None, "scientific_evidence": False,
                    }
                    if not assessment.valid:
                        invalid = True; invalid_counts[repetition] += 1
                        rows.append(row); trace.append(row); break
                    observation, reward, terminated, info = simulator.step(final_action)
                    next_state = simulator.sim_state()
                    success = bool(getattr(simulator, "success")())
                    row.update({"next_state_hash": array_hash(next_state), "reward": float(reward),
                                "success": success, "terminated": bool(terminated),
                                "truncated": bool(info.get("truncated", False)) if isinstance(info, dict) else False})
                    rows.append(row); trace.append(row)
                    if success or bool(terminated):
                        break
                traces_by_state[state_id][repetition] = trace
                successes_by_state[state_id][repetition] = False if invalid else bool(getattr(simulator, "success")())
        for case in case_list:
            state_id = str(case["index"])
            paired = traces_by_state[state_id]
            success_labels = successes_by_state[state_id]
            if any(trace is None for trace in paired) or any(value is None for value in success_labels):
                raise RuntimeError(f"closed-loop forensic coverage is incomplete for state {state_id}")
            left, right = paired
            if left is None or right is None:  # narrowed above; retained for type checkers
                raise RuntimeError("paired trace is unexpectedly absent")
            divergence = closed_loop_first_divergence(left, right)
            divergences.append({"state_id": state_id, **divergence,
                                "success_rep0": success_labels[0], "success_rep1": success_labels[1],
                                "scientific_evidence": False})
            disagreements += int(success_labels[0] != success_labels[1])
    finally:
        for item in (simulator, policy):
            close = getattr(item, "close", None)
            if callable(close): close()
    return rows, divergences, {
        "schema_version": "collector-closed-loop-forensics/v1", "scientific_evidence": False,
        "state_count": len(divergences), "repeat_count": repetitions,
        "invalid_rollouts_per_repetition": invalid_counts,
        "success_label_disagreements": disagreements,
        "divergent_state_count": sum(item["status"] == "DIVERGED" for item in divergences),
    }


RESTORED_STATE_FIELDS = (
    "qpos", "qvel", "act", "simulation_time", "warm_start_acceleration",
    "controller_state", "interpolator_state", "robot_caches", "reset_rng_state", "model_xml",
)


def restoration_inventory(values: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": "collector-simulator-restoration/v1", "scientific_evidence": False,
            "fields": [{"name": field, "captured": field in values,
                        "status": "CAPTURED" if field in values else "UNRESOLVED"}
                       for field in RESTORED_STATE_FIELDS],
            "complete": all(field in values for field in RESTORED_STATE_FIELDS)}

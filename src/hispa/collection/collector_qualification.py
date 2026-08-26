"""Collector qualification metrics independent from scientific reference qualification."""
from __future__ import annotations

from collections import defaultdict
import re
import math
from typing import Any, Iterable


class CollectorQualificationError(RuntimeError):
    """Raised when qualification evidence is malformed or incomplete."""


_SHA256 = re.compile(r"[0-9a-f]{64}")


def qualify_collector(rollouts: Iterable[dict[str, Any]], lock: dict[str, Any]) -> dict[str, Any]:
    qualification = lock["qualification"]
    state_count = int(qualification["state_count"])
    repeat_count = int(qualification["repeat_count"])
    records = tuple(rollouts)
    if len(records) != state_count * repeat_count:
        raise CollectorQualificationError("collector qualification coverage is incomplete")
    by_repeat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen: set[tuple[int, int]] = set()
    state_identities: dict[int, tuple[str, str]] = {}
    for record in records:
        required = {"state_index", "state_hash", "xml_hash", "repetition", "success", "numerical_failure",
                    "invalid_action", "hidden_clipping_events"}
        if set(record) != required:
            raise CollectorQualificationError("collector qualification record schema changed")
        if (type(record["state_index"]) is not int or type(record["repetition"]) is not int
                or type(record["hidden_clipping_events"]) is not int
                or record["hidden_clipping_events"] < 0
                or any(type(record[field]) is not bool for field in
                       ("success", "numerical_failure", "invalid_action"))
                or not isinstance(record["state_hash"], str) or _SHA256.fullmatch(record["state_hash"]) is None
                or not isinstance(record["xml_hash"], str) or _SHA256.fullmatch(record["xml_hash"]) is None):
            raise CollectorQualificationError("collector qualification record types or hashes are invalid")
        key = (record["repetition"], record["state_index"])
        if key in seen:
            raise CollectorQualificationError("duplicate collector qualification state/repetition")
        seen.add(key)
        identity = (record["state_hash"], record["xml_hash"])
        previous = state_identities.setdefault(record["state_index"], identity)
        if previous != identity:
            raise CollectorQualificationError("collector qualification state identity changed between repetitions")
        by_repeat[key[0]].append(record)
    if set(by_repeat) != set(range(repeat_count)):
        raise CollectorQualificationError("collector qualification repetition IDs are incomplete")
    for values in by_repeat.values():
        if {int(item["state_index"]) for item in values} != set(range(state_count)):
            raise CollectorQualificationError("collector qualification state IDs are incomplete")
    summaries = []
    labels: dict[int, list[bool]] = defaultdict(list)
    passed = True
    for repetition in range(repeat_count):
        values = by_repeat[repetition]
        successes = sum(bool(item["success"]) for item in values)
        numerical = sum(bool(item["numerical_failure"]) for item in values)
        invalid = sum(bool(item["invalid_action"]) for item in values)
        clipping = sum(int(item["hidden_clipping_events"]) for item in values)
        repeat_passed = (
            successes >= int(qualification["minimum_success_count_per_repeat"])
            and successes / state_count >= float(qualification["minimum_success_rate_per_repeat"])
            and numerical <= int(qualification["maximum_numerical_failures"])
            and invalid <= int(qualification["maximum_invalid_actions"])
            and clipping <= int(qualification["maximum_hidden_clipping_events"])
        )
        passed &= repeat_passed
        summaries.append({"repetition": repetition, "successes": successes, "success_rate": successes / state_count,
                          "numerical_failures": numerical, "invalid_actions": invalid,
                          "hidden_clipping_events": clipping, "passed": repeat_passed})
        for item in values:
            labels[int(item["state_index"])].append(bool(item["success"]))
    instability = sum(len(set(values)) != 1 for values in labels.values())
    passed &= instability <= int(qualification["maximum_repeat_instability"])
    return {
        "decision": "PASS" if passed else "FAIL",
        "passed": passed,
        "state_count": state_count,
        "repeat_count": repeat_count,
        "repeat_summaries": summaries,
        "repeated_outcome_instability": instability,
        "thresholds": qualification,
    }


def qualify_prospective_collector(rollouts: Iterable[dict[str, Any]], contract: dict[str, Any]) -> dict[str, Any]:
    """Apply the stricter bounded deterministic v5 collector contract."""
    records = tuple(rollouts)
    required = {
        "state_index", "state_hash", "xml_hash", "repetition", "success", "numerical_failures",
        "invalid_action_rollouts", "invalid_timesteps", "maximum_arm_exceedance", "evaluator_clipping",
        "success_label", "recurrent_state_finite", "gripper_commands_exact", "canary_action_trace_hash",
    }
    count = int(contract["state_count"]); repeats = int(contract["repeat_count"])
    if len(records) != count * repeats or any(set(record) != required for record in records):
        raise CollectorQualificationError("prospective qualification coverage or schema is incomplete")
    by_key: dict[tuple[int, int], dict[str, Any]] = {}
    identities: dict[int, tuple[str, str]] = {}
    for record in records:
        integer_fields = ("state_index", "repetition", "numerical_failures", "invalid_action_rollouts",
                          "invalid_timesteps", "evaluator_clipping")
        boolean_fields = ("success", "success_label", "recurrent_state_finite", "gripper_commands_exact")
        if (any(type(record[field]) is not int or record[field] < 0 for field in integer_fields)
                or any(type(record[field]) is not bool for field in boolean_fields)
                or not isinstance(record["maximum_arm_exceedance"], (int, float))
                or isinstance(record["maximum_arm_exceedance"], bool)
                or not math.isfinite(float(record["maximum_arm_exceedance"]))
                or float(record["maximum_arm_exceedance"]) < 0
                or _SHA256.fullmatch(str(record["state_hash"])) is None
                or _SHA256.fullmatch(str(record["xml_hash"])) is None
                or _SHA256.fullmatch(str(record["canary_action_trace_hash"])) is None
                or record["success"] is not record["success_label"]):
            raise CollectorQualificationError("prospective qualification record types or values are invalid")
        key = (int(record["repetition"]), int(record["state_index"]))
        if key in by_key or key[0] not in range(repeats) or key[1] not in range(count):
            raise CollectorQualificationError("prospective qualification contains duplicate or invalid IDs")
        identity = (str(record["state_hash"]), str(record["xml_hash"]))
        if identities.setdefault(key[1], identity) != identity:
            raise CollectorQualificationError("prospective qualification identity changed across repetitions")
        by_key[key] = record
    summaries = []; passed = True
    for repetition in range(repeats):
        values = [by_key[(repetition, index)] for index in range(count)]
        success = sum(bool(item["success"]) for item in values)
        metrics = {
            "success_count": success,
            "numerical_failures": sum(int(item["numerical_failures"]) for item in values),
            "invalid_action_rollouts": sum(int(item["invalid_action_rollouts"]) for item in values),
            "invalid_timesteps": sum(int(item["invalid_timesteps"]) for item in values),
            "maximum_arm_exceedance": max(float(item["maximum_arm_exceedance"]) for item in values),
            "evaluator_clipping": sum(int(item["evaluator_clipping"]) for item in values),
            "finite_recurrent_state": all(bool(item["recurrent_state_finite"]) for item in values),
            "exact_gripper_commands": all(bool(item["gripper_commands_exact"]) for item in values),
        }
        repeat_pass = (
            metrics["success_count"] >= int(contract["minimum_success_count_per_repeat"])
            and metrics["numerical_failures"] <= int(contract["maximum_numerical_failures"])
            and metrics["invalid_action_rollouts"] <= int(contract["maximum_invalid_action_rollouts"])
            and metrics["invalid_timesteps"] <= int(contract["maximum_invalid_timesteps"])
            and metrics["maximum_arm_exceedance"] <= float(contract["maximum_arm_exceedance"])
            and metrics["evaluator_clipping"] <= int(contract["maximum_evaluator_clipping"])
            and metrics["finite_recurrent_state"] and metrics["exact_gripper_commands"]
        )
        summaries.append({"repetition": repetition, **metrics, "passed": repeat_pass}); passed &= repeat_pass
    disagreements = sum(by_key[(0, index)]["success_label"] != by_key[(1, index)]["success_label"]
                        for index in range(count))
    canary_mismatches = sum(by_key[(0, index)]["canary_action_trace_hash"] !=
                            by_key[(1, index)]["canary_action_trace_hash"] for index in range(count))
    passed &= disagreements <= int(contract["maximum_success_label_disagreements"])
    passed &= canary_mismatches == 0
    return {"decision": "PASS" if passed else "FAIL", "scientific_evidence": True,
            "authorization_transition": "collection",
            "repeat_summaries": summaries, "success_label_disagreements": disagreements,
            "canary_trace_mismatches": canary_mismatches, "passed": passed}

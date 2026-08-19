"""Collector qualification metrics independent from scientific reference qualification."""
from __future__ import annotations

from collections import defaultdict
import re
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

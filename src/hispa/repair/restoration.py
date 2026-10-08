"""Explicit snapshot coverage and independent replay comparisons.

This validates a snapshot exporter/reader contract. It does not pretend a compact
MuJoCo qpos/qvel state restores controller, observation, RNG or policy history.
The pinned exporter must be qualified before the study can be frozen.
"""

from __future__ import annotations

import numpy as np

from hispa.repair.protocol import RepairError, digest
from hispa.artifacts.records import canonical_json_hash


COMPONENTS = {
    "mujoco_integration",
    "controller",
    "gripper_accumulator",
    "observation_cache",
    "rng",
    "wrapper_time",
    "recurrent",
    "expert",
}


def validate_snapshot(snapshot: dict) -> str:
    if set(snapshot) != {
        "schema_version",
        "source_commit",
        "runtime_hash",
        "model_xml_hash",
        "component_manifest",
        "components",
    } or (
        snapshot["schema_version"] != "hispa-repair-full-snapshot/v1"
        or not digest(snapshot["source_commit"], 40)
        or not digest(snapshot["runtime_hash"])
        or not digest(snapshot["model_xml_hash"])
        or set(snapshot["components"]) != COMPONENTS
        or set(snapshot["component_manifest"]) != COMPONENTS
    ):
        raise RepairError("full restoration snapshot coverage is incomplete")
    for name in COMPONENTS:
        record = snapshot["component_manifest"][name]
        if set(record) != {"exporter", "fields", "payload_hash"} or (
            not isinstance(record["exporter"], str)
            or not record["exporter"]
            or not record["fields"]
            or len(set(record["fields"])) != len(record["fields"])
            or record["payload_hash"]
            != canonical_json_hash(snapshot["components"][name])
        ):
            raise RepairError("snapshot exporter field coverage or bytes differ")
    # Explicit physical history, not an unreviewed arbitrary state dictionary.
    required = {
        "mujoco_integration": {
            "time",
            "qpos",
            "qvel",
            "act",
            "ctrl",
            "qacc_warmstart",
            "mocap_pos",
            "mocap_quat",
            "qfrc_applied",
            "xfrc_applied",
            "eq_active",
            "userdata",
            "plugin_state",
        },
        "controller": {"goals", "integrators"},
        "gripper_accumulator": {"current_action"},
        "observation_cache": {"cache", "observables"},
        "rng": {"python", "numpy", "environment", "torch", "cuda"},
        "wrapper_time": {"time", "timestep", "done"},
        "recurrent": {"hidden", "cell"},
        "expert": {"phase", "counter", "lift_target"},
    }
    for name, fields in required.items():
        if not fields.issubset(
            snapshot["component_manifest"][name]["fields"]
        ) or not fields.issubset(snapshot["components"][name]):
            raise RepairError("snapshot omits declared integration or control history")
    return canonical_json_hash(snapshot)


def compare_replay(reference: dict, restored: dict, tolerances: dict) -> dict:
    """Compare complete ordered traces, exact identity and declared numeric fields."""
    required = {
        "snapshot_hash",
        "source_commit",
        "runtime_hash",
        "model_xml_hash",
        "actions",
        "observations",
        "physical",
        "success",
        "termination_reason",
    }
    if (
        set(reference) != required
        or set(restored) != required
        or set(tolerances) != {"actions", "observations", "physical"}
    ):
        raise RepairError("restore replay fields or tolerances differ")
    for key in required - set(tolerances):
        if reference[key] != restored[key]:
            raise RepairError("restore replay identity or result differs: " + key)
    errors = {}
    for field, tolerance in tolerances.items():
        if (
            not isinstance(tolerance, (int, float))
            or isinstance(tolerance, bool)
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise RepairError(
                "restore tolerance must be predeclared finite nonnegative"
            )
        left, right = np.asarray(reference[field]), np.asarray(restored[field])
        if (
            left.shape != right.shape
            or left.size == 0
            or not np.isfinite(left).all()
            or not np.isfinite(right).all()
        ):
            raise RepairError("restore replay arrays are incomplete or non-finite")
        maximum = float(np.max(np.abs(left - right)))
        if maximum > tolerance:
            raise RepairError("restore replay mismatch: " + field)
        errors[field] = maximum
    return {
        "decision": "RESTORE_TRACE_MATCH_REQUIRES_REVIEW",
        "errors": errors,
        "scientific_evidence": False,
        "successor_authorized": False,
    }

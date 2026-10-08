"""Immutable private stage handoffs and exact-phase training continuation."""

from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.repair.protocol import RepairError, STAGES, digest


def write_once(path: Path, value: dict) -> None:
    """Exclusive immutable JSON publication; readers reject a partial write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    # Never replace a finalized file. An interrupted write remains invalid,
    # visible, and must be preserved rather than silently repaired.
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())


def private_root(root: Path, repository: Path) -> Path:
    if root.is_symlink():
        raise RepairError("private output cannot be a symlink")
    value = root.resolve()
    repo = repository.resolve()
    if value == repo or repo in value.parents:
        raise RepairError("private payload must stay outside Git")
    return value


def inventory(root: Path) -> dict:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RepairError("private inventory contains symlink")
        if path.is_file() and path != root / "handoff.json":
            result[path.relative_to(root).as_posix()] = {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    if not result:
        raise RepairError("empty stage payload")
    return result


def validate_binding(binding: dict, stage: str, predecessor: str | None) -> None:
    if (
        stage not in STAGES
        or set(binding)
        != {"study_id", "run_id", "protocol_hash", "source_commit", "runtime_hash"}
        or (
            not digest(binding["protocol_hash"])
            or not digest(binding["source_commit"], 40)
            or not digest(binding["runtime_hash"])
            or not isinstance(binding["study_id"], str)
            or not binding["study_id"]
            or not isinstance(binding["run_id"], str)
            or not binding["run_id"]
        )
    ):
        raise RepairError("handoff identity or stage differs")
    index = STAGES.index(stage)
    if (index == 0 and predecessor is not None) or (
        index > 0 and not digest(predecessor)
    ):
        raise RepairError("predecessor receipt hash missing or invalid")


def seal_handoff(
    root: Path, binding: dict, *, stage: str, predecessor: str | None, status: str
) -> dict:
    validate_binding(binding, stage, predecessor)
    if status not in {"COMPLETE", "FAIL", "INCOMPLETE"}:
        raise RepairError("invalid handoff stage or status")
    files = inventory(root)
    receipt = {
        "schema_version": "hispa-repair-handoff/v1",
        **binding,
        "stage": stage,
        "predecessor_hash": predecessor,
        "status": status,
        "inventory": files,
        "inventory_hash": canonical_json_hash(files),
        "scientific_evidence": False,
        "successor_authorized": False,
    }
    write_once(root / "handoff.json", receipt)
    return receipt


def audit_handoff(
    root: Path, expected_binding: dict, *, stage: str, predecessor: str | None
) -> dict:
    validate_binding(expected_binding, stage, predecessor)
    path = root / "handoff.json"
    if path.is_symlink():
        raise RepairError("receipt symlink is forbidden")
    r = json.loads(path.read_text())
    expected_fields = {
        "schema_version",
        *expected_binding,
        "stage",
        "predecessor_hash",
        "status",
        "inventory",
        "inventory_hash",
        "scientific_evidence",
        "successor_authorized",
    }
    if (
        set(r) != expected_fields
        or r["schema_version"] != "hispa-repair-handoff/v1"
        or (
            any(r[k] != v for k, v in expected_binding.items())
            or r["stage"] != stage
            or r["predecessor_hash"] != predecessor
            or r["status"] != "COMPLETE"
            or r["scientific_evidence"] is not False
            or r["successor_authorized"] is not False
        )
    ):
        raise RepairError("handoff identity, predecessor or status differs")
    for name, record in r["inventory"].items():
        posix = PurePosixPath(name)
        if (
            posix.is_absolute()
            or ".." in posix.parts
            or "\\" in name
            or ":" in name
            or set(record) != {"sha256", "size_bytes"}
        ):
            raise RepairError("unsafe inventory entry")
    actual = inventory(root)
    if actual != r["inventory"] or canonical_json_hash(actual) != r["inventory_hash"]:
        raise RepairError("payload is missing, expanded, extra or changed")
    return r


def audit_remote_bytes(local: Path, downloaded: Path) -> str:
    """Read-only byte verification, after transfer, with no automatic upload."""
    a, b = inventory(local), inventory(downloaded)
    if (
        a != b
        or (local / "handoff.json").read_bytes()
        != (downloaded / "handoff.json").read_bytes()
    ):
        raise RepairError("remote custody bytes differ; preserve local files")
    return canonical_json_hash(a)


def validate_continuation(
    saved: dict, expected: dict, *, max_updates: int = 6000
) -> None:
    if saved["binding"] != expected or saved["status"] != "IN_PROGRESS":
        raise RepairError(
            "continuation requires original in-progress exact phase binding"
        )
    if type(saved["update"]) is not int or not 0 <= saved["update"] < max_updates:
        raise RepairError("finalized or invalid update cannot resume")


def claim_evaluation(root: Path, identity: dict) -> None:
    """Consume a sealed evaluation exactly once; interrupted runs need adjudication."""
    write_once(
        root / "evaluation-claim.json",
        {
            "schema_version": "hispa-repair-evaluation-claim/v1",
            "identity": identity,
            "scientific_evidence": False,
            "successor_authorized": False,
        },
    )

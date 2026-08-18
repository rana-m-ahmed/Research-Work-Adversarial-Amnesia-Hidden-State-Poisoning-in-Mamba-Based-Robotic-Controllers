"""Append-only Phase 2 evidence records and integrity audit."""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hispa.artifacts.phase1 import repository_commit, repository_commit_is_ancestor, working_tree_clean
from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file


class Phase2ArtifactError(RuntimeError):
    """Raised when Phase 2 evidence is incomplete, stale, or edited."""


PARITY_REQUIRED = {
    "phase2_prerequisite.json", "source_dataset_manifest.json", "derivation_manifest.json",
    "runtime_lock_manifest.json", "controller_contract.json", "action_semantics_validation.json",
    "observation_runtime_validation.json", "reset_stability.json", "transition_metrics.json",
    "self_replay_metrics.json", "full_replay_metrics.json", "success_determinism.json",
    "phase2_parity_decision.json", "artifact_hashes.sha256",
}
FINAL_REQUIRED = PARITY_REQUIRED | {
    "upstream_bc_rnn_config.json", "bc_rnn_override_patch.json", "frozen_bc_rnn_config.json",
    "reference_recipe_manifest.json", "reference_training_curves.json", "checkpoint_manifest.json",
    "paired_state_manifest.json", "reference_qualification.json", "reference_policy.pth",
    "g0_decision.json", "phase2_report.md",
}


def create_run_directory(root: Path, run_id: str | None = None) -> tuple[str, Path]:
    identifier = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", identifier) is None:
        raise Phase2ArtifactError("Phase 2 run ID must be an exact UTC timestamp")
    path = root / "artifacts" / "phase2" / "runs" / identifier
    try:
        path.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise Phase2ArtifactError(f"refusing to overwrite Phase 2 run {identifier}") from error
    return identifier, path


def provenance(root: Path, configuration: dict[str, Any], source_hash: str, derived_hash: str | None,
               run_id: str, command: str) -> dict[str, Any]:
    return {
        "artifact_schema_version": "phase2/v1",
        "repository_commit": repository_commit(root),
        "working_tree_clean": working_tree_clean(root),
        "configuration_hash": canonical_json_hash(configuration),
        "source_dataset_hash": source_hash,
        "derived_dataset_hash": derived_hash,
        "runtime_information": {"python": sys.version, "platform": platform.platform()},
        "producer_command": command,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "synthetic_fixture": False,
        "scientific_evidence": True,
    }


def write_artifact(path: Path, payload: dict[str, Any], record: dict[str, Any]) -> None:
    if "provenance" in payload:
        raise Phase2ArtifactError("payload may not supply its own provenance")
    atomic_json_write(path, payload | {"provenance": record})


def write_hash_ledger(run_dir: Path) -> None:
    paths = sorted(path for path in run_dir.iterdir() if path.is_file() and path.name != "artifact_hashes.sha256")
    lines = [f"{sha256_file(path)}  {path.name}" for path in paths]
    temporary = run_dir / ".artifact_hashes.sha256.tmp"
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, run_dir / "artifact_hashes.sha256")


def audit_run(run_dir: Path, root: Path, configuration: dict[str, Any], *, final: bool | None = None) -> dict[str, Any]:
    if not run_dir.is_dir():
        raise Phase2ArtifactError("Phase 2 run directory is missing")
    if any(path.suffix.lower() in {".h5", ".hdf5"} for path in run_dir.rglob("*")):
        raise Phase2ArtifactError("HDF5 data is forbidden in Phase 2 evidence")
    decision_path = run_dir / "g0_decision.json"
    expected = FINAL_REQUIRED if (final if final is not None else decision_path.exists()) else PARITY_REQUIRED
    missing = sorted(name for name in expected if not (run_dir / name).is_file())
    if missing:
        raise Phase2ArtifactError(f"missing Phase 2 evidence: {', '.join(missing)}")
    source = json.loads((run_dir / "source_dataset_manifest.json").read_text(encoding="utf-8"))
    record = source.get("provenance", {})
    if record.get("synthetic_fixture") or record.get("scientific_evidence") is not True:
        raise Phase2ArtifactError("synthetic or non-scientific evidence cannot qualify Phase 2")
    if record.get("configuration_hash") != canonical_json_hash(configuration):
        raise Phase2ArtifactError("Phase 2 configuration hash mismatch")
    if not record.get("source_dataset_hash") or not record.get("derived_dataset_hash"):
        raise Phase2ArtifactError("Phase 2 dataset provenance is incomplete")
    if not record.get("working_tree_clean"):
        raise Phase2ArtifactError("Phase 2 evidence was generated from a dirty worktree")
    if not repository_commit_is_ancestor(root, record.get("repository_commit")):
        raise Phase2ArtifactError("Phase 2 evidence repository commit is stale or unrelated")
    ledger = (run_dir / "artifact_hashes.sha256").read_text(encoding="utf-8").splitlines()
    ledger_names: set[str] = set()
    for line in ledger:
        try:
            digest, name = line.split("  ", 1)
        except ValueError as error:
            raise Phase2ArtifactError("malformed Phase 2 hash ledger") from error
        target = run_dir / name
        if not target.is_file() or sha256_file(target) != digest:
            raise Phase2ArtifactError(f"edited or missing Phase 2 artifact: {name}")
        ledger_names.add(name)
    unhashed = sorted(path.name for path in run_dir.iterdir() if path.is_file() and path.name != "artifact_hashes.sha256" and path.name not in ledger_names)
    if unhashed:
        raise Phase2ArtifactError(f"unhashed Phase 2 artifacts: {', '.join(unhashed)}")
    if decision_path.exists():
        checkpoint = json.loads((run_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        checkpoint_path = run_dir / "reference_policy.pth"
        if checkpoint.get("sha256") != sha256_file(checkpoint_path):
            raise Phase2ArtifactError("reference checkpoint differs from its selection manifest")
        parity = json.loads((run_dir / "phase2_parity_decision.json").read_text(encoding="utf-8"))
        reference = json.loads((run_dir / "reference_qualification.json").read_text(encoding="utf-8"))
        g0 = json.loads(decision_path.read_text(encoding="utf-8"))
        expected_decision = "PASS" if parity.get("decision") == "PASS" and reference.get("passed") is True else "FAIL"
        if g0.get("decision") != expected_decision or g0.get("g0_authorized") is not False:
            raise Phase2ArtifactError("G0 decision is not the conjunction of parity and reference evidence")
    decision_file = decision_path if decision_path.exists() else run_dir / "phase2_parity_decision.json"
    return json.loads(decision_file.read_text(encoding="utf-8"))

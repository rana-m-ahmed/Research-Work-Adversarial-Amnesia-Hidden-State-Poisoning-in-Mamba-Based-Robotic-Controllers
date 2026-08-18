"""Phase 1 artifact layout, provenance, and integrity helpers."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file


class Phase1ArtifactError(RuntimeError):
    pass


def repository_commit(root: Path) -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True)
    if result.returncode:
        raise Phase1ArtifactError("repository commit is unavailable")
    return result.stdout.strip()


def repository_commit_is_ancestor(root: Path, recorded_commit: object) -> bool:
    """Require evidence to originate from this repository's current history."""
    if not isinstance(recorded_commit, str) or re.fullmatch(r"[0-9a-f]{40}", recorded_commit) is None:
        return False
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", recorded_commit, "HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
    )
    return result.returncode == 0


def working_tree_clean(root: Path) -> bool:
    return not subprocess.run(["git", "status", "--porcelain"], cwd=root, text=True, capture_output=True).stdout.strip()


def create_run_directory(root: Path, *, overwrite: bool = False) -> tuple[str, Path]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = root / "artifacts" / "phase1" / "runs" / run_id
    if directory.exists() and not overwrite:
        raise Phase1ArtifactError(f"refusing to overwrite existing Phase 1 run: {directory}")
    directory.mkdir(parents=True, exist_ok=False)
    return run_id, directory


def provenance(root: Path, configuration: dict[str, Any], dataset_hash: str, run_id: str) -> dict[str, Any]:
    return {"artifact_schema_version": "phase1/v1", "repository_commit": repository_commit(root),
            "working_tree_clean": working_tree_clean(root), "configuration_hash": canonical_json_hash(configuration),
            "dataset_hash": dataset_hash, "runtime_information": {"python": __import__("sys").version},
            "producer_command": "python -m hispa.cli.phase1 --run", "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id, "synthetic_fixture": False, "scientific_evidence": True}


def write_artifact(path: Path, value: dict[str, Any], provenance_record: dict[str, Any]) -> None:
    if "provenance" in value:
        raise Phase1ArtifactError("artifact payload must not supply its own provenance")
    atomic_json_write(path, value | {"provenance": provenance_record})


def write_hash_manifest(run_dir: Path) -> None:
    lines = []
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.name != "artifact_hashes.sha256":
            lines.append(f"{sha256_file(path)}  {path.name}")
    (run_dir / "artifact_hashes.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def package_evidence_bundle(run_dir: Path) -> Path:
    """Create a portable download bundle after all source artifacts are finalized."""
    bundle = run_dir / "phase1_evidence_bundle.zip"
    if bundle.exists():
        raise Phase1ArtifactError("refusing to overwrite evidence bundle")
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(run_dir.iterdir()):
            if path.is_file() and path != bundle:
                archive.write(path, path.name)
    if zipfile.is_zipfile(bundle) is False:
        raise Phase1ArtifactError("evidence bundle creation failed")
    return bundle


def validate_run(run_dir: Path, root: Path, configuration: dict[str, Any]) -> dict[str, Any]:
    required = {"dataset_manifest.json", "dataset_sha256.txt", "environment_metadata.json", "dataset_structure.json",
                "trajectory_inventory.json", "observation_schema.json", "observation_dependency_graph.json", "split_manifest.json",
                "normalization_contract.json", "normalization_statistics.npz", "runtime_preflight_manifest.json",
                "phase_2_route_recommendation.json", "phase_1_decision.json", "phase_1_report.md", "artifact_hashes.sha256", "phase1_evidence_bundle.zip"}
    missing = sorted(name for name in required if not (run_dir / name).is_file())
    if missing:
        raise Phase1ArtifactError(f"missing required Phase 1 artifacts: {', '.join(missing)}")
    manifest = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    record = manifest.get("provenance", {})
    if record.get("synthetic_fixture") or not record.get("scientific_evidence") or not record.get("dataset_hash"):
        raise Phase1ArtifactError("artifact provenance is not eligible scientific evidence")
    if record.get("configuration_hash") != canonical_json_hash(configuration):
        raise Phase1ArtifactError("artifact configuration hash mismatch")
    if not repository_commit_is_ancestor(root, record.get("repository_commit")):
        raise Phase1ArtifactError("stale repository commit in Phase 1 artifacts")
    expected = (run_dir / "artifact_hashes.sha256").read_text(encoding="utf-8").splitlines()
    for line in expected:
        digest, filename = line.split("  ", 1)
        if sha256_file(run_dir / filename) != digest:
            raise Phase1ArtifactError(f"manually modified artifact: {filename}")
    return json.loads((run_dir / "phase_1_decision.json").read_text(encoding="utf-8"))

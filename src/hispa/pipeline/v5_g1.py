"""V5 G1 wrapper around the pinned official-Mamba fidelity harness."""

from __future__ import annotations

from hispa.artifacts.v5 import require_stage_not_failed

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run
from hispa.governance.v5_protocol import validate_v5_authorization
from hispa.mamba_reference.fidelity import PINNED_MAMBA_COMMIT, run_fidelity_suite
from hispa.pipeline.v5_g0b import audit_g0b_run


STAGE = "g1"
REQUIRED = {
    "run_manifest.json",
    "input_binding.json",
    "official_source_attestation.json",
    "fidelity_report.json",
    "g1_decision.json",
    "artifact_hashes.sha256",
}


class V5G1Error(RuntimeError):
    pass


def _git(source: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=source, text=True, capture_output=True)
    if result.returncode:
        raise V5G1Error((result.stderr or result.stdout).strip())
    return result.stdout.strip()


def _source_attestation(source: Path) -> dict[str, Any]:
    source = source.resolve(strict=True)
    commit = _git(source, "rev-parse", "HEAD")
    status = _git(source, "status", "--porcelain=v1", "--untracked-files=all")
    if commit != PINNED_MAMBA_COMMIT or status:
        raise V5G1Error("official Mamba source is not the exact clean pinned commit")
    tree = _git(source, "rev-parse", "HEAD^{tree}")
    tracked = _git(source, "ls-files").splitlines()
    digest = hashlib.sha256()
    for relative in sorted(tracked):
        path = source / relative
        if not path.is_file():
            raise V5G1Error("tracked official Mamba source member is missing")
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return {
        "schema_version": "hispa-v5-g1-source-attestation/v1",
        "repository": "state-spaces/mamba",
        "commit": commit,
        "tree": tree,
        "tracked_file_count": len(tracked),
        "tracked_tree_payload_sha256": digest.hexdigest(),
        "working_tree_clean": True,
    }


def run_g1(
    root: Path,
    reference_run: Path,
    official_source: Path,
    private_output: Path,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    require_stage_not_failed(root, 'g1')
    root = root.resolve()
    state = validate_v5_authorization(root)
    if (
        state.get("g1_authorized") is not True
        or state.get("training_authorized") is not False
        or state.get("test_access_authorized") is not False
    ):
        raise V5G1Error("G1 authorization state is not exact")
    reference = audit_g0b_run(root, reference_run)
    if reference.get("decision") != "PASS":
        raise V5G1Error("G1 requires a passing audited G0B reference")

    private = private_output.resolve()
    if private == root or root in private.parents or (private.exists() and any(private.iterdir())):
        raise V5G1Error("G1 private output must be empty and outside Git")
    private.mkdir(parents=True, exist_ok=True)
    attestation = _source_attestation(official_source)
    atomic_json_write(private / "official_source_attestation.json", attestation)

    fidelity = run_fidelity_suite(official_source)
    decision_name = fidelity["decision"]

    run = V5Run.create(
        root,
        STAGE,
        producer_command="python -m hispa.cli.v5_pipeline run-g1",
        scientific_evidence=True,
        source_files=(
            Path(__file__),
            root / "src/hispa/mamba_reference/fidelity.py",
            root / "src/hispa/mamba_reference/mamba1.py",
        ),
        run_id=run_id,
    )
    run.write_json("input_binding.json", {
        "schema_version": "hispa-v5-g1-input/v1",
        "reference_decision_sha256": sha256_file(reference_run / "reference_decision.json"),
        "official_commit": PINNED_MAMBA_COMMIT,
        "test_values_accessed": False,
    })
    run.write_json("official_source_attestation.json", attestation | {
        "private_attestation_sha256": sha256_file(private / "official_source_attestation.json")
    })
    run.write_json("fidelity_report.json", fidelity)
    decision = {
        "schema_version": "hispa-v5-g1-decision/v1",
        "decision": decision_name,
        "scientific_evidence": True,
        "authorization_transition": "mamba-training" if decision_name == "PASS" else None,
        "official_commit": PINNED_MAMBA_COMMIT,
        "all_fidelity_checks_passed": decision_name == "PASS",
        "test_values_accessed": False,
    }
    run.write_json("g1_decision.json", decision)
    run.finalize(decision_name)
    audit_g1_run(root, run.directory, private)
    return decision | {"run_id": run.run_id, "run_directory": str(run.directory),
                       "private_output": str(private)}


def audit_g1_run(root: Path, run_directory: Path, private_output: Path | None = None) -> dict[str, Any]:
    manifest = audit_v5_run(root, run_directory, expected_stage=STAGE)
    actual = {p.name for p in run_directory.iterdir() if p.is_file()}
    if actual != REQUIRED:
        raise V5ArtifactError(f"G1 inventory changed: missing={sorted(REQUIRED-actual)}, extra={sorted(actual-REQUIRED)}")
    decision = json.loads((run_directory/"g1_decision.json").read_text(encoding="utf-8"))
    fidelity = json.loads((run_directory/"fidelity_report.json").read_text(encoding="utf-8"))
    source = json.loads((run_directory/"official_source_attestation.json").read_text(encoding="utf-8"))
    expected = "PASS" if fidelity.get("decision") == "PASS" else "FAIL"
    if (
        manifest.get("scientific_evidence") is not True
        or decision.get("decision") != expected
        or source.get("commit") != PINNED_MAMBA_COMMIT
        or source.get("working_tree_clean") is not True
        or decision.get("test_values_accessed") is not False
    ):
        raise V5ArtifactError("G1 evidence violates source or fidelity contract")
    if expected == "PASS" and decision.get("authorization_transition") != "mamba-training":
        raise V5ArtifactError("passing G1 does not target Mamba training authorization")
    if expected == "FAIL" and decision.get("authorization_transition") is not None:
        raise V5ArtifactError("failed G1 improperly targets training")
    if private_output is not None:
        path=private_output.resolve(strict=True)/"official_source_attestation.json"
        if not path.is_file() or sha256_file(path)!=source.get("private_attestation_sha256"):
            raise V5ArtifactError("G1 private source attestation is missing or changed")
    return decision

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hispa.governance.v5_release import (
    V5ReleaseError,
    approve_release_certification,
    validate_external_release_certification,
    validate_release_certification_attestation,
)


def _certification(commit: str) -> dict:
    return {
        "schema_version": "hispa-v5-release-certification/v1",
        "decision": "RELEASE_CERTIFICATION_PASS",
        "scientific_evidence": False,
        "data_accessed": False,
        "locked_test_values_accessed": False,
        "repository_commit": commit,
        "no_data_session": {"kaggle_input_file_count": 0, "data_accessed": False},
        "portable_checks": {
            name: {"returncode": 0}
            for name in (
                "repository_validator", "full_pytest", "notebook_regeneration",
                "release_notebook_regeneration", "managed_notebook_regeneration", "generated_diff", "whitespace", "clean_worktree",
            )
        },
        "runtime_candidate_sha256": "a" * 64,
        "runtime_payload_hash": "b" * 64,
        "mamba_install_record_sha256": "",
        "bc_rnn_determinism": {
            "decision": "PASS", "independent_process_count": 2, "result": {}
        },
        "mujoco_integration_replay": {
            "decision": "PASS", "replica_count": 3,
            "integration_state_spec": "mjSTATE_INTEGRATION",
        },
        "mamba_fidelity_smoke": {
            "decision": "PASS",
            "official_commit": "a07faffa36a7b89e754b5de972418475bcdd77b6",
        },
        "g4_canary": {
            "decision": "PASS", "objective_sign_mutation_detected": True
        },
        "custody_canary": {"decision": "PASS"},
    }


def _mamba() -> dict:
    return {
        "schema_version": "hispa-v5-mamba-source-install/v1",
        "scientific_evidence": False,
        "official_commit": "a07faffa36a7b89e754b5de972418475bcdd77b6",
        "source_tree": "1" * 40,
        "dependency_versions": {
            "torch": "2.10.0+cu128", "packaging": "26.1", "wheel": "0.45.1",
            "ninja": "1.13.0", "einops": "0.8.1", "triton": "3.6.0",
            "transformers": "4.56.0",
        },
        "nvcc": {"version": "12.8"},
        "pip_returncode": 0,
        "decision": "MAMBA_BUILD_IMPORT_PASS",
        "import_probe": {"mamba_version": "1.2.2"},
    }


def _write(tmp_path: Path, certification: dict, mamba: dict) -> tuple[Path, Path]:
    first = tmp_path / "cert.json"
    second = tmp_path / "mamba.json"
    second.write_text(json.dumps(mamba), encoding="utf-8")
    from hispa.artifacts.records import sha256_file
    certification["mamba_install_record_sha256"] = sha256_file(second)
    first.write_text(json.dumps(certification), encoding="utf-8")
    return first, second


def test_release_certification_external_payload_accepts_only_full_pass(tmp_path: Path) -> None:
    first, second = _write(tmp_path, _certification("1" * 40), _mamba())
    cert, mamba = validate_external_release_certification(first, second)
    assert cert["decision"] == "RELEASE_CERTIFICATION_PASS"
    assert mamba["decision"] == "MAMBA_BUILD_IMPORT_PASS"


@pytest.mark.parametrize(
    "mutation",
    ("data", "pytest", "mamba", "g4", "mujoco"),
)
def test_release_certification_external_payload_mutations_fail(
    tmp_path: Path, mutation: str
) -> None:
    certification = _certification("1" * 40)
    mamba = _mamba()
    if mutation == "data":
        certification["data_accessed"] = True
    elif mutation == "pytest":
        certification["portable_checks"]["full_pytest"]["returncode"] = 1
    elif mutation == "mamba":
        mamba["decision"] = "INVALID_MAMBA_BUILD"
    elif mutation == "g4":
        certification["g4_canary"]["objective_sign_mutation_detected"] = False
    else:
        certification["mujoco_integration_replay"]["decision"] = "FAIL"
    first, second = _write(tmp_path, certification, mamba)
    with pytest.raises(V5ReleaseError):
        validate_external_release_certification(first, second)


def _git(root: Path, *args: str) -> str:
    import subprocess
    result = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=True)
    return result.stdout.strip()


@pytest.mark.parametrize("mutation", ["source", "approval", "reverted_source"])
def test_release_approval_is_exact_single_file_child_and_stales_after_code_change(
    tmp_path: Path, monkeypatch, mutation,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "user.name", "Test")
    (root / "baseline.txt").write_text("baseline\n", encoding="utf-8")
    _git(root, "add", "baseline.txt")
    _git(root, "commit", "-m", "baseline")
    base = _git(root, "rev-parse", "HEAD")

    external = tmp_path / "external"
    external.mkdir()
    certification = _certification(base)
    first, second = _write(external, certification, _mamba())

    candidate = external / "candidate.json"
    candidate.write_text("fixture", encoding="utf-8")
    from hispa.artifacts.records import sha256_file
    certification["runtime_candidate_sha256"] = sha256_file(candidate)
    first.write_text(json.dumps(certification), encoding="utf-8")
    monkeypatch.setattr("hispa.governance.v5_protocol.validate_execution_attestation_candidate",
                        lambda root, path: {"payload_hash": certification["runtime_payload_hash"],
                                            "execution_repository_commit": base})
    approve_release_certification(root, first, second, runtime_candidate_path=candidate)
    assert validate_release_certification_attestation(
        root, require_committed=False
    )["approved_base_commit"] == base

    relative = "governance/v5/release_certification_attestation.json"
    _git(root, "add", relative)
    _git(root, "commit", "-m", "approve release")
    assert validate_release_certification_attestation(
        root, require_committed=True
    )["approved_base_commit"] == base

    runtime = root / "governance/v5/execution_runtime_attestation.json"
    runtime.write_text("fixture runtime approval", encoding="utf-8")
    _git(root, "add", runtime.relative_to(root).as_posix())
    _git(root, "commit", "-m", "runtime approval")
    validate_release_certification_attestation(root)
    evidence = root / "evidence/v5/g1/runs/fixture/decision.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_text("fixture evidence", encoding="utf-8")
    _git(root, "add", evidence.relative_to(root).as_posix())
    _git(root, "commit", "-m", "evidence")
    validate_release_certification_attestation(root)
    if mutation == "approval":
        item = root / relative
        value = json.loads(item.read_text(encoding="utf-8"))
        value["certification_sha256"] = "f" * 64
        item.write_text(json.dumps(value), encoding="utf-8")
        _git(root, "add", relative)
        _git(root, "commit", "-m", "changed approval")
    else:
        (root / "unrelated.txt").write_text("changed\n", encoding="utf-8")
        _git(root, "add", "unrelated.txt")
        _git(root, "commit", "-m", "unrelated")
        if mutation == "reverted_source":
            _git(root, "revert", "--no-edit", "HEAD")
    with pytest.raises(V5ReleaseError, match="source or approval bytes|approval bytes changed"):

        validate_release_certification_attestation(root, require_committed=True)


@pytest.mark.parametrize("mutation", ["byte", "payload", "commit", "schema"])
def test_release_approval_validates_actual_runtime_candidate(tmp_path, monkeypatch, mutation):
    from hispa.governance import v5_protocol
    from hispa.artifacts.records import sha256_file
    root = tmp_path / "repo"
    runtime = root / v5_protocol.RUNTIME_MANIFEST_RELATIVE
    runtime.parent.mkdir(parents=True)
    runtime.write_text("fixture runtime", encoding="utf-8")
    (root / v5_protocol.PROTOCOL_LOCK_AUDIT_RELATIVE).write_text("fixture lock", encoding="utf-8")
    _git(root, "init")
    _git(root, "config", "user.email", "fixture@example.invalid")
    _git(root, "config", "user.name", "Fixture")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "fixture baseline")
    base = _git(root, "rev-parse", "HEAD")
    fields = {
        "execution_repository_commit": base, "python_version": "3.12",
        "pytorch_version": "2.10", "cuda_runtime": "12.8", "cudnn_version": 1,
        "gpu_model": ["Tesla T4", "Tesla T4"],
        "gpu_driver_inventory": ["fixture driver", "fixture driver"], "os": "Linux",
        "packages": [{"name": "numpy", "version": "2"}],
        "package_payload_hashes": {"numpy": "b" * 64},
        "source_revisions": {
            "robosuite": v5_protocol.PINNED_RUNTIME["robosuite_commit"],
            "robomimic": v5_protocol.PINNED_RUNTIME["robomimic_commit"],
        },
        "package_inventory_scope": "resolved_transitive_closure_of_runtime_roots",
        "runtime_root_distributions": list(v5_protocol.RUNTIME_ROOT_DISTRIBUTIONS),
    }
    monkeypatch.setattr(v5_protocol, "validate_runtime_manifest", lambda _: {"runtime_hash": "d" * 64})
    monkeypatch.setattr(v5_protocol, "_current_execution_payload_fields", lambda _: fields)
    candidate = tmp_path / "candidate.json"
    value = v5_protocol.capture_execution_attestation_candidate(root, candidate)
    certification = _certification(base)
    certification["runtime_candidate_sha256"] = sha256_file(candidate)
    certification["runtime_payload_hash"] = value["payload_hash"]
    if mutation == "byte":
        candidate.write_bytes(candidate.read_bytes() + b" ")
    elif mutation == "payload":
        certification["runtime_payload_hash"] = "f" * 64
    else:
        if mutation == "commit":
            value["execution_repository_commit"] = "f" * 40
            value["payload_hash"] = v5_protocol._execution_payload_hash(value)
            certification["runtime_payload_hash"] = value["payload_hash"]
        else:
            del value["packages"]
        candidate.write_text(json.dumps(value), encoding="utf-8")
        certification["runtime_candidate_sha256"] = sha256_file(candidate)
    first, second = _write(tmp_path, certification, _mamba())
    with pytest.raises(V5ReleaseError, match="runtime candidate"):
        approve_release_certification(root, first, second, runtime_candidate_path=candidate)
    assert not (root / "governance/v5/release_certification_attestation.json").exists()

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file
from hispa.governance import v5_delivery, v5_protocol


def _unlocked_state() -> dict[str, object]:
    return {
        "schema_version": "route-b-v5-authorization-state/v1",
        "status": "UNLOCKED",
        "protocol_locked": False,
        "forensics_complete": False,
        "independent_review_approved": False,
        "collector_training_authorized": False,
        "collector_qualification_authorized": False,
        "collection_authorized": False,
        "phase1_authorized": False,
        "parity_authorized": False,
        "reference_authorized": False,
        "g0_authorized": False,
        "g1_authorized": False,
        "training_authorized": False,
        "history_authorized": False,
        "attack_validation_authorized": False,
        "test_access_authorized": False,
    }


def _write_state(root: Path, value: dict[str, object] | None = None) -> Path:
    path = root / v5_protocol.AUTHORIZATION_RELATIVE
    atomic_json_write(path, value or _unlocked_state())
    return path


def _readiness() -> dict[str, object]:
    return {
        "schema_version": "route-b-v5-protocol-lock-audit/v1",
        "decision": "READY_FOR_PROSPECTIVE_LOCK",
        "scientific_evidence": False,
        "created_utc": "2026-08-26T13:30:00+00:00",
        "repository_commit": "a" * 40,
        "protocol_family": "v5.0",
        "draft_hashes": {"contract.json": "b" * 64},
        "review_record_sha256": "c" * 64,
        "f05_ledger_sha256": "d" * 64,
        "runtime_manifest_sha256": "e" * 64,
        "runtime_hash": "f" * 64,
        "prospective_collector_route": "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID",
        "authorizes_collection": False,
        "authorizes_training": False,
    }


def test_protocol_lock_materializes_audit_and_state_from_one_clean_base(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _write_state(tmp_path)
    monkeypatch.setattr(v5_protocol, "_clean_commit", lambda root: "a" * 40)
    monkeypatch.setattr(v5_protocol, "audit_lock", lambda root, f05, runtime: _readiness())
    monkeypatch.setattr(v5_protocol, "validate_v5_authorization", v5_protocol.load_authorization)
    evidence = tmp_path / v5_protocol.PROTOCOL_LOCK_AUDIT_RELATIVE
    result = v5_protocol.authorize_transition(
        tmp_path, "protocol-lock", evidence,
        f05_run=tmp_path / "f05", runtime_manifest=tmp_path / "runtime.json",
    )
    state = v5_protocol.load_authorization(tmp_path)
    assert result["decision"] == "AUTHORIZED" and result["base_commit"] == "a" * 40
    assert json.loads(evidence.read_text(encoding="utf-8")) == _readiness()
    assert state["protocol_lock_evidence_sha256"] == sha256_file(evidence)
    assert state["protocol_locked"] is True and state["forensics_complete"] is True
    assert state["independent_review_approved"] is True
    assert all(value is False for key, value in state.items() if key.endswith("_authorized"))


def test_runtime_identity_hash_excludes_capture_time_but_detects_runtime_drift(tmp_path: Path) -> None:
    manifest = {
        "schema_version": "route-b-v5-runtime-manifest/v1",
        "decision": "RUNTIME_CAPTURED",
        "scientific_evidence": False,
        "captured_utc": "2026-08-26T00:00:00+00:00",
        **v5_protocol.PINNED_RUNTIME,
        "python_version": "3.12.13",
        "pytorch_version": "2.10.0+cu128",
        "cuda_runtime": "12.8",
        "gpu_model": ["Tesla T4", "Tesla T4"],
        "gpu_driver_inventory": ["0, Tesla T4, 580.159.04", "1, Tesla T4, 580.159.04"],
        "os": "Linux",
        "packages": [
            {"name": name, "version": "3.2.3" if name == "mujoco" else "fixture"}
            for name in v5_protocol.RUNTIME_ROOT_DISTRIBUTIONS
        ],
        "package_hashes": {name: "a" * 64 for name in v5_protocol.RUNTIME_ROOT_DISTRIBUTIONS},
        "package_inventory_scope": "resolved_transitive_closure_of_runtime_roots",
        "runtime_root_distributions": list(v5_protocol.RUNTIME_ROOT_DISTRIBUTIONS),
        "duplicate_distribution_records": {},
        "source_revisions": {
            "robosuite": v5_protocol.PINNED_RUNTIME["robosuite_commit"],
            "robomimic": v5_protocol.PINNED_RUNTIME["robomimic_commit"],
        },
        "project_source_binding": {
            "distribution": "hispa-robotics",
            "version": "3.1.0",
            "metadata_record_count": 2,
            "metadata_hashes": ["b" * 64, "c" * 64],
            "code_binding": "protocol-lock audit repository_commit plus repository/src import precedence",
        },
    }
    manifest["runtime_hash"] = canonical_json_hash({
        key: value for key, value in manifest.items() if key not in {"runtime_hash", "captured_utc"}
    })
    path = tmp_path / "runtime.json"; atomic_json_write(path, manifest)
    assert v5_protocol.validate_runtime_manifest(path)["runtime_hash"] == manifest["runtime_hash"]
    manifest["captured_utc"] = "2026-08-27T00:00:00+00:00"
    atomic_json_write(path, manifest)
    v5_protocol.validate_runtime_manifest(path)
    manifest["cuda_runtime"] = "12.7"
    atomic_json_write(path, manifest)
    with pytest.raises(v5_protocol.V5ProtocolError, match="runtime hash"):
        v5_protocol.validate_runtime_manifest(path)
    manifest["cuda_runtime"] = "12.8"
    manifest["gpu_model"] = ["Tesla T4"]
    manifest["runtime_hash"] = canonical_json_hash({
        key: value for key, value in manifest.items() if key not in {"runtime_hash", "captured_utc"}
    })
    atomic_json_write(path, manifest)
    with pytest.raises(v5_protocol.V5ProtocolError, match="exactly two Tesla T4"):
        v5_protocol.validate_runtime_manifest(path)


def test_current_runtime_attestation_detects_executing_package_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packages = [{"name": "numpy", "version": "2.0.2"}]
    package_hashes = {"numpy": "a" * 64}
    revisions = {
        "robosuite": v5_protocol.PINNED_RUNTIME["robosuite_commit"],
        "robomimic": v5_protocol.PINNED_RUNTIME["robomimic_commit"],
    }
    binding = {"distribution": "hispa-robotics"}
    duplicates: dict[str, object] = {}
    driver_lines = ["0, Tesla T4, 580.159.04", "1, Tesla T4, 580.159.04"]
    fake_torch = SimpleNamespace(
        __version__="2.10.0+cu128",
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_name=lambda index: "Tesla T4",
        ),
        backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 91002)),
    )
    current = {
        "python_version": v5_protocol.sys.version,
        "pytorch_version": fake_torch.__version__,
        "cuda_runtime": "12.8",
        "cudnn_version": 91002,
        "gpu_model": ["Tesla T4", "Tesla T4"],
        "gpu_driver_inventory": driver_lines,
        "os": "LOCKED_OS",
        "packages": packages,
        "package_hashes": package_hashes,
        "source_revisions": revisions,
        "project_source_binding": binding,
        "duplicate_distribution_records": duplicates,
        "package_inventory_scope": "resolved_transitive_closure_of_runtime_roots",
        "runtime_root_distributions": list(v5_protocol.RUNTIME_ROOT_DISTRIBUTIONS),
    }
    locked = current | {"runtime_hash": "f" * 64}
    monkeypatch.setattr(v5_protocol, "validate_runtime_manifest", lambda path: locked)
    monkeypatch.setattr(v5_protocol, "_assert_project_import_precedence", lambda: "hispa/__init__.py")
    monkeypatch.setattr(
        v5_protocol,
        "_runtime_package_inventory",
        lambda distributions: (packages, package_hashes, revisions, binding, duplicates),
    )
    monkeypatch.setattr(v5_protocol.importlib.metadata, "distributions", lambda: ())
    monkeypatch.setattr(v5_protocol.platform, "platform", lambda: "LOCKED_OS")
    monkeypatch.setitem(v5_protocol.sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        v5_protocol.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="\n".join(driver_lines)
        ),
    )
    result = v5_protocol.attest_current_runtime(Path("runtime.json"))
    assert result["decision"] == "RUNTIME_ATTESTED"
    locked["package_hashes"] = {"numpy": "b" * 64}
    diagnostic = v5_protocol.runtime_attestation_diagnostic(Path("runtime.json"))
    assert diagnostic["decision"] == "RUNTIME_MISMATCH"
    assert diagnostic["changed_fields"] == ["package_hashes"]
    assert diagnostic["package_hash_differences"] == [
        {
            "name": "numpy",
            "expected_sha256": "b" * 64,
            "actual_sha256": "a" * 64,
        }
    ]
    with pytest.raises(v5_protocol.V5ProtocolError, match="package_hashes"):
        v5_protocol.attest_current_runtime(Path("runtime.json"))


def test_execution_payload_attestation_accepts_only_descendant_governance_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    baseline = {
        "execution_repository_commit": "a" * 40,
        "python_version": "3.12", "pytorch_version": "2.10", "cuda_runtime": "12.8",
        "cudnn_version": 1, "gpu_model": ["Tesla T4", "Tesla T4"],
        "gpu_driver_inventory": ["0", "1"], "os": "Linux",
        "packages": [{"name": "numpy", "version": "2"}],
        "package_payload_hashes": {"numpy": "b" * 64},
        "source_revisions": {"robosuite": v5_protocol.PINNED_RUNTIME["robosuite_commit"], "robomimic": v5_protocol.PINNED_RUNTIME["robomimic_commit"]},
        "package_inventory_scope": "resolved_transitive_closure_of_runtime_roots",
        "runtime_root_distributions": list(v5_protocol.RUNTIME_ROOT_DISTRIBUTIONS),
        "payload_hash": "c" * 64,
    }
    current = baseline | {"execution_repository_commit": "d" * 40}
    monkeypatch.setattr(v5_protocol, "validate_execution_attestation", lambda root: baseline)
    monkeypatch.setattr("hispa.governance.v5_release.validate_release_certification_attestation",
                        lambda root, **kwargs: {})
    monkeypatch.setattr(v5_protocol, "_current_execution_payload_fields", lambda root: current)
    monkeypatch.setattr(v5_protocol.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=""))
    result = v5_protocol.attest_execution_runtime(tmp_path)
    assert result["execution_baseline_repository_commit"] == "a" * 40
    assert result["execution_repository_commit"] == "d" * 40
    current["package_payload_hashes"] = {"numpy": "e" * 64}
    with pytest.raises(v5_protocol.V5ProtocolError, match="package_payload_hashes"):
        v5_protocol.attest_execution_runtime(tmp_path)


def test_execution_payload_capture_exercises_real_commit_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    class Distribution:
        version = "1.0"

        def __init__(self, revision: str) -> None:
            self.revision = revision

        def read_text(self, name: str) -> str | None:
            if name != "direct_url.json":
                return None
            return json.dumps({"vcs_info": {"commit_id": self.revision}})

    closure = {
        "robosuite": Distribution(v5_protocol.PINNED_RUNTIME["robosuite_commit"]),
        "robomimic": Distribution(v5_protocol.PINNED_RUNTIME["robomimic_commit"]),
    }
    fake_torch = SimpleNamespace(
        __version__="2.10.0+cu128",
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_name=lambda index: "Tesla T4",
        ),
        backends=SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 91002)),
    )
    monkeypatch.setattr(v5_protocol, "_assert_project_import_precedence", lambda: None)
    monkeypatch.setattr(v5_protocol.importlib.metadata, "distributions", lambda: ())
    monkeypatch.setattr(v5_protocol, "_runtime_distribution_closure", lambda items: closure)
    monkeypatch.setattr(
        v5_protocol, "_runtime_payload_fingerprint", lambda distribution, name: "b" * 64
    )
    monkeypatch.setitem(v5_protocol.sys.modules, "torch", fake_torch)

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        if command[0] == "nvidia-smi":
            return SimpleNamespace(
                returncode=0,
                stdout="0, Tesla T4, 580.159.04\n1, Tesla T4, 580.159.04\n",
            )
        assert command == ["git", "rev-parse", "HEAD"]
        return SimpleNamespace(returncode=0, stdout="a" * 40 + "\n")

    monkeypatch.setattr(v5_protocol.subprocess, "run", run)
    monkeypatch.setattr(v5_protocol.platform, "platform", lambda: "fixture-linux-platform")
    result = v5_protocol._current_execution_payload_fields(tmp_path)
    assert result["execution_repository_commit"] == "a" * 40
    assert result["package_payload_hashes"] == {
        "robomimic": "b" * 64,
        "robosuite": "b" * 64,
    }


def test_c0_capture_compare_and_approval_require_independent_commit_bound_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    runtime = root / v5_protocol.RUNTIME_MANIFEST_RELATIVE
    protocol = root / v5_protocol.PROTOCOL_LOCK_AUDIT_RELATIVE
    runtime.parent.mkdir(parents=True)
    runtime.write_text("runtime\n", encoding="utf-8")
    protocol.write_text("protocol\n", encoding="utf-8")
    runtime_hash = "d" * 64
    commit = "a" * 40
    fields = {
        "execution_repository_commit": commit,
        "python_version": "3.12",
        "pytorch_version": "2.10",
        "cuda_runtime": "12.8",
        "cudnn_version": 1,
        "gpu_model": ["Tesla T4", "Tesla T4"],
        "gpu_driver_inventory": ["0, Tesla T4, driver", "1, Tesla T4, driver"],
        "os": "Linux",
        "packages": [{"name": "numpy", "version": "2"}],
        "package_payload_hashes": {"numpy": "b" * 64},
        "source_revisions": {
            "robosuite": v5_protocol.PINNED_RUNTIME["robosuite_commit"],
            "robomimic": v5_protocol.PINNED_RUNTIME["robomimic_commit"],
        },
        "package_inventory_scope": "resolved_transitive_closure_of_runtime_roots",
        "runtime_root_distributions": list(v5_protocol.RUNTIME_ROOT_DISTRIBUTIONS),
    }
    monkeypatch.setattr(
        v5_protocol, "validate_runtime_manifest", lambda path: {"runtime_hash": runtime_hash}
    )
    monkeypatch.setattr(v5_protocol, "_current_execution_payload_fields", lambda path: fields)
    first, second = tmp_path / "candidate-a.json", tmp_path / "candidate-b.json"
    v5_protocol.capture_execution_attestation_candidate(root, first)
    v5_protocol.capture_execution_attestation_candidate(root, second)
    second_value = json.loads(second.read_text(encoding="utf-8"))
    second_value["candidate_captured_utc"] += "-independent"
    second_value["payload_hash"] = v5_protocol._execution_payload_hash(second_value)
    atomic_json_write(second, second_value)

    with pytest.raises(v5_protocol.V5ProtocolError, match="two distinct"):
        v5_protocol.compare_execution_attestation_candidates(root, first, first)
    comparison = v5_protocol.compare_execution_attestation_candidates(root, first, second)
    assert comparison["decision"] == "RUNTIME_EXECUTION_BASELINE_MATCH"

    monkeypatch.setattr(v5_protocol, "_clean_commit", lambda path: "f" * 40)
    with pytest.raises(v5_protocol.V5ProtocolError, match="exact clean approval commit"):
        v5_protocol.approve_execution_attestation(root, first, second)
    monkeypatch.setattr(v5_protocol, "_clean_commit", lambda path: commit)
    approved = v5_protocol.approve_execution_attestation(root, first, second)
    assert approved["decision"] == "EXECUTION_RUNTIME_APPROVED"
    assert approved["approved_from_candidate_sha256"] != approved["independent_candidate_sha256"]


def test_runtime_reconciliation_refuses_non_package_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mismatch = {
        "decision": "RUNTIME_MISMATCH",
        "runtime_hash": "a" * 64,
        "changed_fields": ["gpu_model", "package_hashes"],
        "package_hash_differences": [],
    }
    monkeypatch.setattr(v5_protocol, "runtime_attestation_diagnostic", lambda path: mismatch)
    manifest = tmp_path / "runtime_manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    destination = tmp_path / "runtime_reconciliation.json"

    result = v5_protocol.reconcile_runtime_package_hashes(
        manifest, destination
    )

    assert result["decision"] == "RUNTIME_RECONCILIATION_REFUSED"
    assert json.loads(destination.read_text(encoding="utf-8"))["before"] == mismatch


def test_runtime_reconciliation_reinstalls_only_the_locked_mismatched_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = {
        "decision": "RUNTIME_MISMATCH",
        "runtime_hash": "a" * 64,
        "changed_fields": ["package_hashes"],
        "package_hash_differences": [
            {
                "name": "numpy",
                "expected_sha256": "b" * 64,
                "actual_sha256": "c" * 64,
            }
        ],
    }
    after = before | {
        "decision": "RUNTIME_ATTESTED",
        "changed_fields": [],
        "package_hash_differences": [],
    }
    diagnostics = iter((before, after))
    monkeypatch.setattr(
        v5_protocol, "runtime_attestation_diagnostic", lambda path: next(diagnostics)
    )
    monkeypatch.setattr(
        v5_protocol,
        "validate_runtime_manifest",
        lambda path: {"packages": [{"name": "numpy", "version": "2.0.2"}]},
    )
    commands: list[list[str]] = []
    monkeypatch.setattr(
        v5_protocol.subprocess,
        "run",
        lambda command, **kwargs: (
            commands.append(command)
            or SimpleNamespace(returncode=0, stdout="installed", stderr="")
        ),
    )
    manifest = tmp_path / "runtime_manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    destination = tmp_path / "runtime_reconciliation.json"

    result = v5_protocol.reconcile_runtime_package_hashes(
        manifest, destination, python_executable="python"
    )

    assert result["decision"] == "RUNTIME_RECONCILED"
    assert result["attempts"][0]["package"] == "numpy"
    assert commands == [
        [
            "python",
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            "--no-deps",
            "--force-reinstall",
            "numpy==2.0.2",
        ]
    ]
    assert json.loads(destination.read_text(encoding="utf-8"))["decision"] == "RUNTIME_RECONCILED"


def test_runtime_inventory_allows_repository_editable_metadata_duplicates_only(tmp_path: Path) -> None:
    payload = tmp_path / "dependency.py"; payload.write_text("x = 1\n", encoding="utf-8")

    class Distribution:
        def __init__(self, name: str, version: str, files: tuple[Path, ...] | None) -> None:
            self.metadata = {"Name": name}; self.version = version; self.files = files; self.requires = ()
        def read_text(self, name: str) -> str | None:
            return "metadata" if name == "METADATA" else None
        def locate_file(self, relative: Path) -> Path:
            return relative

    project_one = Distribution("hispa-robotics", "3.1.0", None)
    project_two = Distribution("hispa-robotics", "3.1.0", None)
    dependency = Distribution("example-dependency", "1.0", (payload,))
    packages, hashes, revisions, binding, duplicates = v5_protocol._runtime_package_inventory(
        (project_one, project_two, dependency), roots=("example-dependency",)
    )
    assert packages == [{"name": "example-dependency", "version": "1.0"}]
    assert set(hashes) == {"example-dependency"} and revisions == {}
    assert binding["metadata_record_count"] == 2
    assert duplicates == {}
    # Ambient Kaggle collisions must not broaden the scientific runtime identity.
    ambient_duplicate = Distribution("PyGObject", "3.0", (payload,))
    packages, _, _, _, duplicates = v5_protocol._runtime_package_inventory(
        (project_one, project_two, dependency, ambient_duplicate, ambient_duplicate),
        roots=("example-dependency",),
    )
    assert packages == [{"name": "example-dependency", "version": "1.0"}]
    assert duplicates == {}
    # Duplicate dist-info records for the same payload are accepted deterministically.
    packages, _, _, _, duplicates = v5_protocol._runtime_package_inventory(
        (project_one, dependency, dependency), roots=("example-dependency",)
    )
    assert packages == [{"name": "example-dependency", "version": "1.0"}]
    assert len(duplicates["example-dependency"]) == 2
    # Kaggle can also expose a metadata-only record beside the installed payload.
    packages, _, _, _, duplicates = v5_protocol._runtime_package_inventory(
        (project_one, dependency, Distribution("example-dependency", "0.9", None)),
        roots=("example-dependency",),
    )
    assert packages == [{"name": "example-dependency", "version": "1.0"}]
    assert {record["version"] for record in duplicates["example-dependency"]} == {"0.9", "1.0"}
    packages, _, _, _, duplicates = v5_protocol._runtime_package_inventory(
        (project_one, dependency, Distribution("example-dependency", "0.9", (payload,))),
        roots=("example-dependency",),
    )
    assert packages == [{"name": "example-dependency", "version": "0.9"}]
    assert {record["version"] for record in duplicates["example-dependency"]} == {"0.9", "1.0"}
    conflicting_payload = tmp_path / "conflicting_dependency.py"
    conflicting_payload.write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(v5_protocol.V5ProtocolError, match="ambiguous duplicate"):
        v5_protocol._runtime_package_inventory(
            (project_one, dependency, Distribution("example-dependency", "1.0", (conflicting_payload,))),
            roots=("example-dependency",),
        )
    with pytest.raises(v5_protocol.V5ProtocolError, match="no hashable file inventory"):
        v5_protocol._runtime_package_inventory(
            (project_one, Distribution("example-dependency", "1.0", None)), roots=("example-dependency",)
        )
    with pytest.raises(v5_protocol.V5ProtocolError, match="locked project version"):
        v5_protocol._runtime_package_inventory(
            (Distribution("hispa-robotics", "0.1", None), dependency), roots=("example-dependency",)
        )


def test_protocol_lock_rejects_wrong_or_preexisting_audit_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    _write_state(tmp_path)
    monkeypatch.setattr(v5_protocol, "_clean_commit", lambda root: "a" * 40)
    monkeypatch.setattr(v5_protocol, "audit_lock", lambda root, f05, runtime: _readiness())
    monkeypatch.setattr(v5_protocol, "validate_v5_authorization", v5_protocol.load_authorization)
    arguments = {"f05_run": tmp_path / "f05", "runtime_manifest": tmp_path / "runtime.json"}
    with pytest.raises(v5_protocol.V5ProtocolError, match="must use governance/v5"):
        v5_protocol.authorize_transition(tmp_path, "protocol-lock", tmp_path / "audit.json", **arguments)
    expected = tmp_path / v5_protocol.PROTOCOL_LOCK_AUDIT_RELATIVE
    expected.parent.mkdir(parents=True); expected.write_text("{}", encoding="utf-8")
    with pytest.raises(v5_protocol.V5ProtocolError, match="never overwrites"):
        v5_protocol.authorize_transition(tmp_path, "protocol-lock", expected, **arguments)


def test_locked_state_validator_binds_runtime_review_contracts_and_base(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    runtime = tmp_path / v5_protocol.RUNTIME_MANIFEST_RELATIVE
    runtime.parent.mkdir(parents=True); runtime.write_text("{}\n", encoding="utf-8")
    f05_ledger = tmp_path / v5_protocol.F05_RUN_RELATIVE / "artifact_hashes.sha256"
    f05_ledger.parent.mkdir(parents=True); f05_ledger.write_text("fixture\n", encoding="utf-8")
    payload = _readiness()
    payload["runtime_manifest_sha256"] = sha256_file(runtime)
    payload["f05_ledger_sha256"] = sha256_file(f05_ledger)
    evidence = tmp_path / v5_protocol.PROTOCOL_LOCK_AUDIT_RELATIVE
    atomic_json_write(evidence, payload)
    state = _unlocked_state() | {
        "status": "PROSPECTIVE_LOCKED",
        "protocol_locked": True,
        "forensics_complete": True,
        "independent_review_approved": True,
        "prospective_collector_route": payload["prospective_collector_route"],
        "protocol_lock_evidence_sha256": sha256_file(evidence),
    }
    _write_state(tmp_path, state)
    monkeypatch.setattr(v5_protocol, "validate_runtime_manifest", lambda path: {"runtime_hash": "f" * 64})
    monkeypatch.setattr(v5_protocol, "validate_v5_draft", lambda root: {"contract.json": "b" * 64})
    monkeypatch.setattr(
        v5_protocol, "_adjudication",
        lambda path: {"prospective_collector_route": payload["prospective_collector_route"]},
    )
    monkeypatch.setattr(
        v5_protocol, "review_disposition", lambda root: {"review_record_sha256": "c" * 64}
    )
    monkeypatch.setattr(
        v5_protocol.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0)
    )
    assert v5_protocol.validate_v5_authorization(tmp_path)["protocol_locked"] is True
    state["collector_qualification_authorized"] = True
    state["collector_qualification_evidence_sha256"] = "1" * 64
    _write_state(tmp_path, state)
    with pytest.raises(v5_protocol.V5ProtocolError, match="prerequisite chain"):
        v5_protocol.validate_v5_authorization(tmp_path)
    state["collector_qualification_authorized"] = False
    state.pop("collector_qualification_evidence_sha256")
    _write_state(tmp_path, state)
    payload["authorizes_training"] = True
    atomic_json_write(evidence, payload)
    state["protocol_lock_evidence_sha256"] = sha256_file(evidence)
    _write_state(tmp_path, state)
    with pytest.raises(v5_protocol.V5ProtocolError, match="immutable audit inputs"):
        v5_protocol.validate_v5_authorization(tmp_path)


def test_v5_delivery_is_exact_allowlisted_and_fast_forward_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    runtime = tmp_path / v5_protocol.RUNTIME_MANIFEST_RELATIVE
    runtime.parent.mkdir(parents=True); runtime.write_text('{"runtime_hash":"x"}\n', encoding="utf-8")
    monkeypatch.setenv("GITHUB_TOKEN", "unit-test-token")
    monkeypatch.setattr(v5_delivery, "validate_runtime_manifest", lambda path: {})
    calls: list[tuple[tuple[str, ...], bool]] = []
    committed = False
    pushed = False
    base, commit = "a" * 40, "b" * 40

    def fake_git(root: Path, arguments: list[str], *, header: str | None = None) -> str:
        nonlocal committed, pushed
        calls.append((tuple(arguments), header is not None))
        if arguments[:3] == ["remote", "get-url", "origin"]: return v5_delivery.REPOSITORY_URL
        if arguments[:2] == ["rev-parse", "HEAD"]: return commit if committed else base
        if arguments[:2] == ["rev-parse", "origin/main"]: return commit if pushed else base
        if arguments[:3] == ["diff", "--cached", "--name-only"]:
            return v5_protocol.RUNTIME_MANIFEST_RELATIVE.as_posix() if any(call[0][0] == "add" for call in calls) else ""
        if arguments[0] == "status": return "" if committed else f"?? {v5_protocol.RUNTIME_MANIFEST_RELATIVE.as_posix()}"
        if arguments[0] == "commit": committed = True
        if arguments[0] == "push": pushed = True
        return ""

    monkeypatch.setattr(v5_delivery, "_git", fake_git)
    result = v5_delivery.push_v5_governance(tmp_path, stage="runtime-capture", base_commit=base)
    assert result == commit
    assert not any("--force" in call[0] or "rebase" in call[0] for call in calls)
    network = [call for call in calls if call[0][0] in {"fetch", "push"}]
    assert network and all(has_header for _, has_header in network)


def test_delivery_git_preserves_first_porcelain_status_column(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        v5_delivery.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=" M config/route_b/v5_authorization_state.json\n",
            stderr="",
        ),
    )
    status = v5_delivery._git(tmp_path, ["status", "--porcelain=v1"])
    assert status == " M config/route_b/v5_authorization_state.json"
    assert v5_delivery._dirty_paths(status) == {"config/route_b/v5_authorization_state.json"}


def test_protocol_lock_notebook_is_output_free_self_contained_and_stops_before_training() -> None:
    root = Path(__file__).resolve().parents[2]
    path = root / "notebooks/prospective/KAGGLE_V5_PROTOCOL_LOCK.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells and all(cell["outputs"] == [] and cell["execution_count"] is None for cell in code_cells)
    source = "".join("".join(cell["source"]) for cell in code_cells)
    compile("\n".join("".join(cell["source"]) for cell in code_cells), str(path), "exec")
    assert v5_delivery.REPOSITORY_URL in source
    assert "GITHUB_TOKEN" in source and "pull" not in source.lower()  # explicit fetch + ff-only merge
    assert v5_protocol.PINNED_RUNTIME["robosuite_commit"] in source
    assert v5_protocol.PINNED_RUNTIME["robomimic_commit"] in source
    assert "mujoco==3.2.3" in source
    assert "stage='runtime-capture'" in source and "stage='protocol-lock'" in source
    assert "RESUME: using the already committed, hash-valid prospective runtime" in source
    assert "ls-files', '--error-unmatch', 'governance/v5/runtime_manifest.json'" in source
    assert "hispa must import from the cloned repository source" in source
    assert "collector_training_authorized'] is not False" in source
    assert "collection_authorized'] is not False" in source



def test_execution_runtime_rejects_invalid_release_before_payload_capture(monkeypatch, tmp_path):
    from hispa.governance.v5_release import V5ReleaseError
    monkeypatch.setattr(v5_protocol, "validate_execution_attestation", lambda root: {})
    def rejected(root, **kwargs):
        raise V5ReleaseError("fixture altered certified source")
    monkeypatch.setattr("hispa.governance.v5_release.validate_release_certification_attestation", rejected)
    monkeypatch.setattr(v5_protocol, "_current_execution_payload_fields",
                        lambda root: pytest.fail("payload capture must follow release validation"))
    with pytest.raises(V5ReleaseError, match="altered certified source"):
        v5_protocol.attest_execution_runtime(tmp_path)

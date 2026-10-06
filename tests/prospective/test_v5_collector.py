from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.artifacts.v5_custody import (
    audit_custody_receipt,
    create_custody_receipt,
    package_pending_custody,
    validate_public_custody_receipt,
)
from hispa.collection.collector_qualification import qualify_prospective_collector
from hispa.collection.v5_action import V5ActionError, require_v5_action
from hispa.collection.v5_collection import _collection_seeds
from hispa.governance import v5_delivery
from hispa.training.prospective_collector import (
    LOCKED_TRAINING_SEEDS,
    select_seed_attempt,
)
from hispa.training import v5_data
from hispa.training import v5_collector


def _candidate_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    h5py = pytest.importorskip("h5py")
    dataset = tmp_path / "collector_training_derived.hdf5"
    with h5py.File(dataset, "w", libver="earliest", track_order=True) as handle:
        handle.attrs["env_args"] = json.dumps({"env_name": "Lift", "env_kwargs": {"lite_physics": False}})
        data = handle.create_group("data", track_order=True)
        for index in range(200):
            demo = data.create_group(f"demo_{index}", track_order=True)
            actions = np.zeros((2, 7), dtype=np.float32)
            actions[:, 6] = (-1.0, 1.0)
            demo.create_dataset("actions", data=actions)
            obs = demo.create_group("obs", track_order=True)
            obs.create_dataset(
                "generated_feature", data=np.full((2, 55), index, dtype=np.float32)
            )
    manifest = tmp_path / "bootstrap_training_manifest.json"
    manifest.write_text(
        json.dumps({"machine_generated_observation_keys": ["generated_feature"]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(v5_data, "DERIVED_DATASET_SHA256", sha256_file(dataset))
    monkeypatch.setattr(v5_data, "BOOTSTRAP_MANIFEST_SHA256", sha256_file(manifest))
    return dataset, manifest


def test_candidate_contract_hashes_twice_generates_55d_and_140_30_30(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, manifest = _candidate_fixture(tmp_path, monkeypatch)
    contract = v5_data.inspect_candidate_dataset(dataset, manifest)
    assert sum(contract.feature_widths) == 55
    assert [
        len(contract.split[name]) for name in ("train", "validation", "test_locked")
    ] == [140, 30, 30]
    assert not (set(contract.split["train"]) & set(contract.split["test_locked"]))
    assert contract.split == v5_data.stable_split(
        reversed(sorted(contract.trajectory_lengths))
    )


def test_candidate_hash_drift_and_schema_permutation_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, manifest = _candidate_fixture(tmp_path, monkeypatch)
    manifest.write_text(
        json.dumps({"machine_generated_observation_keys": ["other"]}), encoding="utf-8"
    )
    monkeypatch.setattr(v5_data, "BOOTSTRAP_MANIFEST_SHA256", sha256_file(manifest))
    with pytest.raises(v5_data.V5DataError, match="observation order"):
        v5_data.inspect_candidate_dataset(dataset, manifest)
    dataset.write_bytes(dataset.read_bytes() + b"mutation")
    with pytest.raises(v5_data.V5DataError, match="hash differs"):
        v5_data.inspect_candidate_dataset(dataset, manifest)


def test_value_loader_rejects_locked_test_and_has_exact_sequence_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset, manifest = _candidate_fixture(tmp_path, monkeypatch)
    contract = v5_data.inspect_candidate_dataset(dataset, manifest)
    train = v5_data.HDF5SequenceDataset(contract, contract.split["train"], role="train")
    sample = train[0]
    assert sample["observations"].shape == (10, 55)
    assert sample["actions"].shape == (10, 7) and sample["mask"].shape == (10,)
    with pytest.raises(v5_data.V5DataError, match="immutable split"):
        v5_data.HDF5SequenceDataset(
            contract, contract.split["test_locked"], role="validation"
        )


def test_seed_selection_is_validation_only_and_lower_seed_breaks_exact_tie() -> None:
    low, high = sorted(LOCKED_TRAINING_SEEDS)
    attempts = [
        {
            "decision": "PASS",
            "seed": high,
            "selected": {"trajectory_validation_loss": 1.0},
        },
        {
            "decision": "PASS",
            "seed": low,
            "selected": {"trajectory_validation_loss": 1.0},
        },
    ]
    assert select_seed_attempt(attempts)["seed"] == low
    with pytest.raises(ValueError, match="infrastructure-invalid"):
        select_seed_attempt([attempts[0], {"seed": low, "decision": "INVALID"}])
    with pytest.raises(ValueError, match="invalid attempt inventory"):
        select_seed_attempt(
            attempts + [{"decision": "PASS", "seed": 1, "selected": {}}]
        )


def test_training_windows_postpad_without_recurrent_prefix_contamination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, manifest = _candidate_fixture(tmp_path, monkeypatch)
    contract = v5_data.inspect_candidate_dataset(dataset, manifest)
    train = v5_data.HDF5SequenceDataset(contract, contract.split["train"], role="train")
    first = train[0]
    assert first["mask"].tolist() == [1.0] + [0.0] * 9
    assert np.all(first["observations"][1:] == 0.0)
    assert np.all(first["actions"][1:] == 0.0)


def test_validation_loader_exposes_each_complete_trajectory_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, manifest = _candidate_fixture(tmp_path, monkeypatch)
    contract = v5_data.inspect_candidate_dataset(dataset, manifest)
    _, validation = v5_data.make_loaders(contract, seed=LOCKED_TRAINING_SEEDS[0])
    trajectory_id = contract.split["validation"][0]
    batches = list(validation[trajectory_id])
    assert len(batches) == 1
    assert set(batches[0]) == {"observations", "actions"}
    assert tuple(batches[0]["observations"].shape) == (1, 2, 55)
    assert tuple(batches[0]["actions"].shape) == (1, 2, 7)


def test_training_data_rejects_non_categorical_gripper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, manifest = _candidate_fixture(tmp_path, monkeypatch)
    h5py = pytest.importorskip("h5py")
    train_id = v5_data.inspect_candidate_dataset(dataset, manifest).split["train"][0]
    with h5py.File(dataset, "r+") as handle:
        handle["data"][train_id]["actions"][0, 6] = 0.2
    monkeypatch.setattr(v5_data, "DERIVED_DATASET_SHA256", sha256_file(dataset))
    contract = v5_data.inspect_candidate_dataset(dataset, manifest)
    with pytest.raises(v5_data.V5DataError, match="bounded action support"):
        v5_data.HDF5SequenceDataset(contract, contract.split["train"], role="train")



def test_v5_action_validator_rejects_repairable_but_nonexact_commands() -> None:
    valid = np.asarray([0.0, 0.25, -0.5, 1.0, -1.0, 0.1, 1.0], dtype=np.float64)
    assert np.array_equal(require_v5_action(valid), valid)
    with pytest.raises(V5ActionError, match="gripper"):
        require_v5_action(np.asarray([0.0] * 6 + [0.2], dtype=np.float64))
    with pytest.raises(V5ActionError, match="arm"):
        require_v5_action(np.asarray([1.001] + [0.0] * 5 + [1.0], dtype=np.float64))


def _qualification_records(successes: int = 45) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for repetition in range(2):
        for index in range(50):
            rows.append(
                {
                    "state_index": index,
                    "state_hash": f"{index:064x}",
                    "xml_hash": f"{index + 100:064x}",
                    "repetition": repetition,
                    "success": index < successes,
                    "numerical_failures": 0,
                    "invalid_action_rollouts": 0,
                    "invalid_timesteps": 0,
                    "maximum_arm_exceedance": 0.0,
                    "evaluator_clipping": 0,
                    "success_label": index < successes,
                    "recurrent_state_finite": True,
                    "gripper_commands_exact": True,
                    "canary_action_trace_hash": f"{index + 200:064x}",
                }
            )
    return rows


def _qualification_contract() -> dict[str, object]:
    return {
        "state_count": 50,
        "repeat_count": 2,
        "minimum_success_count_per_repeat": 45,
        "maximum_numerical_failures": 0,
        "maximum_invalid_action_rollouts": 0,
        "maximum_invalid_timesteps": 0,
        "maximum_arm_exceedance": 0.0,
        "maximum_evaluator_clipping": 0,
        "maximum_success_label_disagreements": 0,
    }


@pytest.mark.parametrize(
    "mutation", ["clipping", "recurrent", "gripper", "canary", "repeat"]
)
def test_qualification_mutations_fail(mutation: str) -> None:
    rows = _qualification_records()
    if mutation == "clipping":
        rows[0]["evaluator_clipping"] = 1
    elif mutation == "recurrent":
        rows[0]["recurrent_state_finite"] = False
    elif mutation == "gripper":
        rows[0]["gripper_commands_exact"] = False
    elif mutation == "canary":
        rows[50]["canary_action_trace_hash"] = "f" * 64
    else:
        rows[50]["success"] = rows[50]["success_label"] = False
    assert (
        qualify_prospective_collector(rows, _qualification_contract())["decision"]
        == "FAIL"
    )


def test_collection_seed_namespace_is_capped_unique_and_repeatable() -> None:
    first = _collection_seeds()
    second = _collection_seeds()
    assert first == second and len(first) == len(set(first)) == 250


def test_delivery_rejects_private_data_token_and_oversized_blob(tmp_path: Path) -> None:
    private = tmp_path / "data.hdf5"
    private.write_bytes(b"fixture")
    with pytest.raises(RuntimeError, match="private data"):
        v5_delivery._validate_files(tmp_path, (private.name,))
    numpy_private = tmp_path / "trajectory.npz"
    numpy_private.write_bytes(b"fixture")
    with pytest.raises(RuntimeError, match="private data"):
        v5_delivery._validate_files(tmp_path, (numpy_private.name,))
    token = tmp_path / "manifest.json"
    token.write_text("github_pat_fixture", encoding="utf-8")
    with pytest.raises(RuntimeError, match="credential"):
        v5_delivery._validate_files(tmp_path, (token.name,))
    kaggle_token = tmp_path / "kaggle.json"
    kaggle_token.write_text("KAGGLE_API_TOKEN=fixture", encoding="utf-8")
    with pytest.raises(RuntimeError, match="credential"):
        v5_delivery._validate_files(tmp_path, (kaggle_token.name,))
    large = tmp_path / "large.json"
    with large.open("wb") as handle:
        handle.truncate(50 * 1024 * 1024 + 1)
    with pytest.raises(RuntimeError, match="small artifact"):
        v5_delivery._validate_files(tmp_path, (large.name,))


def test_training_execution_attestation_record_is_copied_only_after_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repository"
    manifest = root / "governance/v5/execution_runtime_attestation.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "route-b-v5-execution-runtime-attestation/v2",
                "decision": "EXECUTION_RUNTIME_APPROVED",
                "scientific_evidence": False,
                "payload_hash": "a" * 64,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(v5_collector, "attest_execution_runtime", lambda path: {
        "decision": "EXECUTION_RUNTIME_ATTESTED", "payload_hash": "a" * 64
    })

    value = v5_collector._execution_attestation_record(root)

    assert value["decision"] == "EXECUTION_RUNTIME_APPROVED"
    monkeypatch.setattr(v5_collector, "attest_execution_runtime", lambda path: {
        "decision": "EXECUTION_RUNTIME_ATTESTED", "payload_hash": "b" * 64
    })
    with pytest.raises(v5_collector.V5CollectorTrainingError, match="changed during preflight"):
        v5_collector._execution_attestation_record(root)


def test_private_custody_receipt_rejects_changed_private_bytes(tmp_path: Path) -> None:
    root = tmp_path / "repository"
    decision = root / "evidence/v5/collector_training/runs/20260831T010203Z/training_decision.json"
    decision.parent.mkdir(parents=True)
    decision.write_text('{"decision":"PASS"}\n', encoding="utf-8")
    for command in (("init",), ("config", "user.email", "test@example.invalid"), ("config", "user.name", "Test"), ("add", "."), ("commit", "-m", "evidence")):
        subprocess.run(["git", *command], cwd=root, check=True, capture_output=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, text=True, capture_output=True).stdout.strip()
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", commit], cwd=root, check=True, capture_output=True)
    committed_decision_hash = __import__("hashlib").sha256(
        subprocess.run(["git", "show", f"{commit}:{decision.relative_to(root).as_posix()}"], cwd=root, check=True, capture_output=True).stdout
    ).hexdigest()
    dataset = tmp_path / "dataset"
    private = dataset / "payload"
    private.mkdir(parents=True)
    (private / "selected_collector.pth").write_bytes(b"checkpoint")
    archive = dataset / "private.zip"
    import zipfile
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(private / "selected_collector.pth", "selected_collector.pth")
    sidecar = dataset / "private.zip.sha256"
    sidecar.write_text(f"{sha256_file(archive)}  {archive.name}\n", encoding="utf-8")
    notebook = dataset / "executed.ipynb"
    notebook.write_text("{}\n", encoding="utf-8")
    handoff = dataset / "private_handoff.json"
    handoff.write_text(json.dumps({
        "schema_version": "hispa-v5-private-handoff/v2", "stage": "collector_training",
        "run_id": "20260831T010203Z", "scientific_decision": "PASS",
        "public_evidence_commit": commit,
        "public_decision_path": decision.relative_to(root).as_posix(),
        "public_evidence_decision_sha256": committed_decision_hash,
        "archive_filename": archive.name, "archive_sha256": sha256_file(archive),
        "archive_sidecar_filename": sidecar.name, "archive_sidecar_sha256": sha256_file(sidecar),
        "executed_notebook_filename": notebook.name, "executed_notebook_sha256": sha256_file(notebook),
    }), encoding="utf-8")
    receipt = tmp_path / "receipt.json"
    create_custody_receipt(
        root, dataset, private, archive, sidecar, notebook, handoff, receipt,
        stage="collector_training", run_id="20260831T010203Z", public_evidence_commit=commit,
        public_decision=decision, private_dataset_slug="owner/dataset", private_dataset_version="3",
        executed_notebook_sha256=sha256_file(notebook),
    )
    assert audit_custody_receipt(receipt, dataset, root)["decision"] == "CUSTODY_AUDITED"
    (private / "selected_collector.pth").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="differs"):
        audit_custody_receipt(receipt, dataset, root)


def test_public_custody_receipt_requires_the_exact_upstream_decision(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repository"
    decision = root / "evidence/v5/collector_training/runs/20260831T010203Z/training_decision.json"
    decision.parent.mkdir(parents=True)
    decision.write_text('{"decision":"PASS"}\n', encoding="utf-8")
    for command in (("init",), ("config", "user.email", "test@example.invalid"), ("config", "user.name", "Test"), ("add", "."), ("commit", "-m", "evidence")):
        subprocess.run(["git", *command], cwd=root, check=True, capture_output=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True, text=True, capture_output=True).stdout.strip()
    subprocess.run(["git", "update-ref", "refs/remotes/origin/main", commit], cwd=root, check=True, capture_output=True)
    committed_decision_hash = __import__("hashlib").sha256(
        subprocess.run(["git", "show", f"{commit}:{decision.relative_to(root).as_posix()}"], cwd=root, check=True, capture_output=True).stdout
    ).hexdigest()
    receipt = root / "evidence/v5/custody/collector_training/runs/20260831T010203Z/custody_receipt.json"
    receipt.parent.mkdir(parents=True)
    value = {
        "schema_version": "hispa-v5-private-custody-receipt/v2",
        "decision": "CUSTODY_RECORDED", "scientific_evidence": False,
        "stage": "collector_training", "run_id": "20260831T010203Z",
        "recorded_utc": "2026-08-31T01:02:03+00:00",
        "private_dataset_slug": "owner/dataset", "private_dataset_version": "1",
        "public_evidence_commit": commit,
        "public_decision_path": decision.relative_to(root).as_posix(),
        "public_evidence_decision_sha256": committed_decision_hash,
        "private_payload_relative": "payload", "archive_relative": "private.zip", "archive_sha256": "d" * 64,
        "archive_sidecar_relative": "private.zip.sha256", "archive_sidecar_sha256": "e" * 64,
        "executed_notebook_relative": "executed.ipynb", "executed_notebook_sha256": "c" * 64,
        "private_handoff_relative": "private_handoff.json",
        "payload_inventory": {"selected_collector.pth": {"size_bytes": 10, "sha256": "f" * 64}},
        "dataset_inventory": {"payload/selected_collector.pth": {"size_bytes": 10, "sha256": "f" * 64}},
    }
    value["payload_inventory_hash"] = canonical_json_hash(value["payload_inventory"])
    value["dataset_inventory_hash"] = canonical_json_hash(value["dataset_inventory"])
    receipt.write_text(json.dumps(value), encoding="utf-8")
    kaggle_receipt = receipt.parent / "kaggle_dataset_receipt.json"
    kaggle_receipt.write_text(
        json.dumps(
            {
                "schema_version": "hispa-v5-kaggle-dataset-receipt/v1",
                "decision": "KAGGLE_DATASET_VERIFIED",
                "scientific_evidence": False,
                "stage": "collector_training",
                "run_id": "20260831T010203Z",
                "verified_utc": "2026-08-31T01:02:04+00:00",
                "dataset_handle": "owner/dataset",
                "dataset_version": 1,
                "creation_visibility_requested": "private",
                "adopted_existing_version_one": False,
                "dataset_inventory": value["dataset_inventory"],
                "dataset_inventory_hash": value["dataset_inventory_hash"],
                "remote_verification": {
                    "decision": "KAGGLE_REMOTE_VERIFIED",
                    "dataset_handle": "owner/dataset",
                    "dataset_version": 1,
                    "dataset_inventory_hash": value["dataset_inventory_hash"],
                },
            }
        ),
        encoding="utf-8",
    )
    assert validate_public_custody_receipt(
        root, stage="collector_training", run_id="20260831T010203Z", decision_sha256=committed_decision_hash
    )["run_id"] == "20260831T010203Z"
    with pytest.raises(RuntimeError, match="exact upstream decision"):
        validate_public_custody_receipt(
            root, stage="collector_training", run_id="20260831T010203Z", decision_sha256="0" * 64
        )


def test_pending_custody_preserves_scientific_result_when_export_is_absent(tmp_path: Path) -> None:
    custody = tmp_path / "custody"
    payload = custody / "payload"
    payload.mkdir(parents=True)
    (payload / "private.bin").write_bytes(b"private")
    result = package_pending_custody(
        payload, custody, archive_filename="private.zip",
        executed_notebook_source=tmp_path / "missing.ipynb", stage="collector_training",
        run_id="20260831T010203Z", scientific_decision="PASS", public_evidence_commit="a" * 40,
        public_decision_path="evidence/v5/collector_training/runs/20260831T010203Z/training_decision.json",
        public_decision_sha256="b" * 64,
    )
    assert result["custody_complete"] is False
    assert "archive_sha256" in result and "executed" in result["custody_error"]


def test_custody_commit_recovery_accepts_lost_push_acknowledgement(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    for command in (
        ("init",),
        ("config", "user.email", "test@example.invalid"),
        ("config", "user.name", "Test"),
    ):
        subprocess.run(["git", *command], cwd=root, check=True, capture_output=True)
    (root / "baseline.txt").write_text("baseline\n", encoding="utf-8")
    subprocess.run(["git", "add", "baseline.txt"], cwd=root, check=True)
    subprocess.run(
        ["git", "commit", "-m", "baseline"], cwd=root, check=True, capture_output=True
    )
    base = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()

    run_id = "20260923T010203Z"
    relative_root = Path("evidence/v5/custody/g2/runs") / run_id
    allowed = {
        (relative_root / "custody_receipt.json").as_posix(),
        (relative_root / "kaggle_dataset_receipt.json").as_posix(),
    }
    for relative in sorted(allowed):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
    subprocess.run(["git", "add", *sorted(allowed)], cwd=root, check=True)
    message = f"custody(v5): record clean Mamba competence {run_id}"
    subprocess.run(
        ["git", "commit", "-m", message], cwd=root, check=True, capture_output=True
    )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()
    subprocess.run(
        ["git", "update-ref", "refs/remotes/origin/main", head],
        cwd=root,
        check=True,
    )

    recovered = v5_delivery._recover_custody_commit(
        root,
        base_commit=base,
        allowed=allowed,
        message=message,
        header="AUTHORIZATION: basic fixture",
    )
    assert recovered == head


@pytest.mark.parametrize("declared", [False, True, "absent"])
def test_prospective_simulator_metadata_preserves_training_provenance(declared):
    source = {"env_name": "Lift", "env_kwargs": {"controller_configs": {"nested": [1, 2]}}}
    if declared != "absent":
        source["env_kwargs"]["lite_physics"] = declared
    original = json.dumps(source, sort_keys=True)
    simulator = v5_data.prospective_environment_metadata(source)
    assert simulator["env_kwargs"]["lite_physics"] is True
    assert json.dumps(source, sort_keys=True) == original
    simulator["env_kwargs"]["controller_configs"]["nested"].append(3)
    assert json.dumps(source, sort_keys=True) == original


@pytest.mark.parametrize("declared", [None, 0, 1, "false", [], {}])
def test_prospective_simulator_rejects_malformed_source_physics(declared):
    with pytest.raises(v5_data.V5DataError, match="boolean"):
        v5_data.prospective_environment_metadata({"env_name": "Lift", "env_kwargs": {"lite_physics": declared}})


def test_candidate_inspection_retains_original_physics(tmp_path, monkeypatch):
    dataset, manifest = _candidate_fixture(tmp_path, monkeypatch)
    contract = v5_data.inspect_candidate_dataset(dataset, manifest)
    assert contract.environment_metadata["env_kwargs"]["lite_physics"] is False
    configured = v5_data.prospective_environment_metadata(contract.environment_metadata)
    assert configured["env_kwargs"]["lite_physics"] is True
    assert contract.environment_metadata["env_kwargs"]["lite_physics"] is False


def test_prospective_metadata_survives_dataset_export_and_downstream_load(tmp_path):
    from hispa.collection.dataset_finalizer import _write_dataset
    from hispa.pipeline.v5_g0a import _environment_metadata
    source = {"env_name": "Lift", "env_kwargs": {"lite_physics": False, "control_freq": 20}}
    configured = v5_data.prospective_environment_metadata(source)
    destination = tmp_path / "metadata-roundtrip.hdf5"
    # Empty local serialization fixture; never produced as gate evidence.
    _write_dataset(destination, (), dataset_name="metadata-regression",
                   runtime_hash="a" * 64, controller_hash="b" * 64,
                   selection="serialization-test", environment_metadata=configured)
    loaded = _environment_metadata(destination)
    assert loaded == configured
    assert loaded["env_kwargs"]["lite_physics"] is True
    assert source["env_kwargs"]["lite_physics"] is False

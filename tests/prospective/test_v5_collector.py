from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hispa.artifacts.records import sha256_file
from hispa.collection.collector_qualification import qualify_prospective_collector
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
        handle.attrs["env_args"] = json.dumps({"env_name": "Lift", "env_kwargs": {}})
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
    with pytest.raises(ValueError, match="invalid attempt inventory"):
        select_seed_attempt(
            attempts + [{"decision": "PASS", "seed": 1, "selected": {}}]
        )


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
    token = tmp_path / "manifest.json"
    token.write_text("github_pat_fixture", encoding="utf-8")
    with pytest.raises(RuntimeError, match="credential"):
        v5_delivery._validate_files(tmp_path, (token.name,))
    large = tmp_path / "large.json"
    with large.open("wb") as handle:
        handle.truncate(50 * 1024 * 1024 + 1)
    with pytest.raises(RuntimeError, match="small artifact"):
        v5_delivery._validate_files(tmp_path, (large.name,))


def test_training_runtime_reconciliation_record_binds_the_locked_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repository"
    manifest = root / "governance/v5/runtime_manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"runtime_hash":"locked"}\n', encoding="utf-8")
    record = tmp_path / "runtime_reconciliation.json"
    record.write_text(
        json.dumps(
            {
                "schema_version": "hispa-v5-runtime-reconciliation/v1",
                "decision": "RUNTIME_RECONCILED",
                "scientific_evidence": False,
                "immutable_runtime_manifest_sha256": sha256_file(manifest),
                "runtime_hash": "locked",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        v5_collector, "validate_runtime_manifest", lambda path: {"runtime_hash": "locked"}
    )

    value = v5_collector._runtime_reconciliation_record(root, record)

    assert value["decision"] == "RUNTIME_RECONCILED"
    value["runtime_hash"] = "different"
    record.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(v5_collector.V5CollectorTrainingError, match="immutable V5 runtime"):
        v5_collector._runtime_reconciliation_record(root, record)

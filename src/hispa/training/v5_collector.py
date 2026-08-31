"""Prospective V5 collector training orchestration and independent audit."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run
from hispa.governance.v5_protocol import (
    RUNTIME_MANIFEST_RELATIVE,
    attest_current_runtime,
    validate_runtime_manifest,
    validate_v5_authorization,
)
from hispa.training.prospective_collector import (
    LOCKED_TRAINING_SEEDS,
    select_seed_attempt,
    train_bounded_collector,
)
from hispa.training.v5_data import (
    V5DatasetContract,
    inspect_candidate_dataset,
    make_loaders,
)


TRAINING_STAGE = "collector_training"
TRAINING_REQUIRED = {
    "run_manifest.json",
    "input_manifest.json",
    "runtime_reconciliation.json",
    "data_access_ledger.json",
    "training_decision.json",
    "artifact_hashes.sha256",
}


class V5CollectorTrainingError(RuntimeError):
    """Raised when the locked two-attempt collector workflow is invalid."""


def _ensure_private_root(root: Path, private_output: Path) -> Path:
    resolved = private_output.resolve()
    if resolved == root.resolve() or root.resolve() in resolved.parents:
        raise V5CollectorTrainingError(
            "private collector outputs must stay outside the Git repository"
        )
    if resolved.exists():
        if not resolved.is_dir() or any(resolved.iterdir()):
            raise V5CollectorTrainingError(
                "refusing to overwrite a private collector output directory"
            )
    else:
        resolved.mkdir(parents=True)
    return resolved


def _contract_record(contract: V5DatasetContract) -> dict[str, Any]:
    return {
        "dataset_filename": contract.dataset.name,
        "dataset_sha256": contract.dataset_sha256,
        "bootstrap_manifest_filename": contract.bootstrap_manifest.name,
        "bootstrap_manifest_sha256": contract.bootstrap_manifest_sha256,
        "observation_keys": list(contract.observation_keys),
        "feature_widths": list(contract.feature_widths),
        "observation_dimension": sum(contract.feature_widths),
        "schema_hash": contract.schema_hash,
        "split": contract.split,
        "split_seed": 20260724,
        "split_unit": "trajectory_id",
        "trajectory_lengths_hash": canonical_json_hash(contract.trajectory_lengths),
    }


def _runtime_reconciliation_record(root: Path, path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    if root.resolve() == resolved or root.resolve() in resolved.parents:
        raise V5CollectorTrainingError(
            "runtime reconciliation record must be produced outside the Git repository"
        )
    try:
        value = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5CollectorTrainingError(
            "runtime reconciliation record is missing or malformed"
        ) from error
    runtime_manifest = root / RUNTIME_MANIFEST_RELATIVE
    if (
        not isinstance(value, dict)
        or value.get("schema_version") != "hispa-v5-runtime-reconciliation/v1"
        or value.get("decision")
        not in {"RUNTIME_ALREADY_ATTESTED", "RUNTIME_RECONCILED"}
        or value.get("scientific_evidence") is not False
        or value.get("immutable_runtime_manifest_sha256")
        != sha256_file(runtime_manifest)
        or value.get("runtime_hash")
        != validate_runtime_manifest(runtime_manifest)["runtime_hash"]
    ):
        raise V5CollectorTrainingError(
            "runtime reconciliation record does not bind the immutable V5 runtime"
        )
    return value


def train_v5_collector(
    root: Path,
    dataset: Path,
    bootstrap_manifest: Path,
    private_output: Path,
    *,
    run_id: str | None = None,
    device: str = "cuda",
    runtime_reconciliation: Path | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    state = validate_v5_authorization(root)
    if state.get("collector_training_authorized") is not True:
        raise V5CollectorTrainingError(
            "prospective collector training is not authorized"
        )
    if any(
        state.get(field) is True
        for field in (
            "collector_qualification_authorized",
            "collection_authorized",
            "test_access_authorized",
        )
    ):
        raise V5CollectorTrainingError(
            "collector training started after a prohibited downstream transition"
        )
    runtime_attestation = attest_current_runtime(root / RUNTIME_MANIFEST_RELATIVE)
    if runtime_reconciliation is None:
        raise V5CollectorTrainingError(
            "collector training requires a preflight runtime reconciliation record"
        )
    reconciliation = _runtime_reconciliation_record(root, runtime_reconciliation)
    if reconciliation.get("runtime_hash") != runtime_attestation["runtime_hash"]:
        raise V5CollectorTrainingError(
            "runtime reconciliation record differs from the executing attested runtime"
        )
    contract = inspect_candidate_dataset(dataset, bootstrap_manifest)
    private_root = _ensure_private_root(root, private_output)
    run = V5Run.create(
        root,
        TRAINING_STAGE,
        producer_command="python -m hispa.cli.v5_collector train",
        scientific_evidence=False,
        source_files=(
            Path(__file__),
            Path(__file__).with_name("prospective_collector.py"),
            Path(__file__).with_name("v5_data.py"),
            root / "src/hispa/forensics/mitigation.py",
            root / "src/hispa/artifacts/v5.py",
            root / "src/hispa/governance/v5_protocol.py",
        ),
        run_id=run_id,
    )
    run.write_json("input_manifest.json", _contract_record(contract))
    run.write_json("runtime_reconciliation.json", reconciliation)
    run.write_json(
        "data_access_ledger.json",
        {
            "schema_version": "hispa-v5-training-access-ledger/v1",
            "training_ids": contract.split["train"],
            "validation_ids": contract.split["validation"],
            "locked_test_ids_structural_only": contract.split["test_locked"],
            "value_read_roles": ["train", "validation"],
            "locked_test_values_accessed": False,
            "normalization_computed": False,
        },
    )
    attempts: list[dict[str, Any]] = []
    for attempt_index, seed in enumerate(LOCKED_TRAINING_SEEDS):
        print(
            f"V5_TRAINING_PROGRESS stage=attempt_start attempt={attempt_index + 1}/2 seed={seed}",
            flush=True,
        )
        attempt_directory = private_root / f"attempt_{attempt_index:02d}_seed_{seed}"
        train_loader, validation_loaders = make_loaders(
            contract, seed=seed, batch_size=64
        )
        try:
            result = train_bounded_collector(
                train_loader=train_loader,
                validation_loaders=validation_loaders,
                seed=seed,
                output_directory=attempt_directory,
                training_authorized=True,
                training_ids=contract.split["train"],
                validation_ids=contract.split["validation"],
                locked_test_ids=contract.split["test_locked"],
                device=device,
            )
        except Exception as error:
            failed_path = attempt_directory / "failed_training_attempt.json"
            failed = (
                json.loads(failed_path.read_text(encoding="utf-8"))
                if failed_path.is_file()
                else {
                    "decision": "FAIL",
                    "scientific_evidence": False,
                    "seed": seed,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "attempt_retained": True,
                    "locked_test_values_accessed": False,
                }
            )
            failed["error"] = str(failed.get("error", "UNRESOLVED")).replace(
                str(private_root), "PRIVATE_OUTPUT"
            )
            attempts.append(failed)
        else:
            attempts.append(result)
        print(
            f"V5_TRAINING_PROGRESS stage=attempt_complete attempt={attempt_index + 1}/2 "
            f"decision={attempts[-1].get('decision')}",
            flush=True,
        )
    successful = [item for item in attempts if item.get("decision") == "PASS"]
    selected: dict[str, Any] | None = None
    if successful:
        selected_attempt = select_seed_attempt(attempts)
        selected = {
            "seed": int(selected_attempt["seed"]),
            "epoch": int(selected_attempt["selected"]["epoch"]),
            "trajectory_validation_loss": float(
                selected_attempt["selected"]["trajectory_validation_loss"]
            ),
            "checkpoint_sha256": str(selected_attempt["selected"]["sha256"]),
        }
        source = (
            private_root
            / f"attempt_{LOCKED_TRAINING_SEEDS.index(selected['seed']):02d}_seed_{selected['seed']}"
            / str(selected_attempt["selected"]["checkpoint"])
        )
        destination = private_root / "selected_collector.pth"
        if destination.exists():
            raise V5CollectorTrainingError(
                "refusing to overwrite the selected private checkpoint"
            )
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".selected_collector.", dir=private_root
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()
        if sha256_file(destination) != selected["checkpoint_sha256"]:
            raise V5CollectorTrainingError(
                "selected checkpoint changed during private preservation"
            )
    decision_value: dict[str, Any] = {
        "schema_version": "hispa-v5-collector-training-decision/v1",
        "decision": "PASS" if selected is not None else "FAIL",
        "scientific_evidence": False,
        "authorization_transition": "collector-qualification"
        if selected is not None
        else None,
        "selection_rule": "earliest minimum trajectory-level validation loss",
        "seed_selection_rule": "minimum validation loss; exact tie resolved by lower seed",
        "rollout_based_selection": False,
        "locked_training_seeds": list(LOCKED_TRAINING_SEEDS),
        "attempt_count": len(attempts),
        "all_attempts_retained": True,
        "attempts": attempts,
        "selected": selected,
        "dataset_sha256": contract.dataset_sha256,
        "bootstrap_manifest_sha256": contract.bootstrap_manifest_sha256,
        "schema_hash": contract.schema_hash,
        "split_hash": canonical_json_hash(contract.split),
        "training_trajectory_count": 140,
        "validation_trajectory_count": 30,
        "locked_test_trajectory_count": 30,
        "locked_test_values_accessed": False,
        "evaluator_rollouts_used_for_selection": 0,
    }
    run.write_json("training_decision.json", decision_value)
    atomic_json_write(
        private_root / "private_training_manifest.json",
        {
            "schema_version": "hispa-v5-private-training-bundle/v1",
            "public_run_id": run.run_id,
            "public_training_decision_sha256": sha256_file(
                run.directory / "training_decision.json"
            ),
            "selected_checkpoint": None
            if selected is None
            else "selected_collector.pth",
            "selected_checkpoint_sha256": None
            if selected is None
            else selected["checkpoint_sha256"],
            "attempt_directories": [
                f"attempt_{index:02d}_seed_{seed}"
                for index, seed in enumerate(LOCKED_TRAINING_SEEDS)
            ],
            "private_not_for_git": True,
        },
    )
    run.finalize(decision_value["decision"])
    return decision_value | {
        "run_id": run.run_id,
        "run_directory": str(run.directory),
        "private_output": str(private_root),
    }


def audit_training_run(root: Path, run_directory: Path) -> dict[str, Any]:
    manifest = audit_v5_run(root, run_directory, expected_stage=TRAINING_STAGE)
    actual = {path.name for path in run_directory.iterdir() if path.is_file()}
    if actual != TRAINING_REQUIRED:
        raise V5ArtifactError(
            f"collector-training artifact inventory changed: missing={sorted(TRAINING_REQUIRED - actual)}, "
            f"extra={sorted(actual - TRAINING_REQUIRED)}"
        )
    input_manifest = json.loads(
        (run_directory / "input_manifest.json").read_text(encoding="utf-8")
    )
    access = json.loads(
        (run_directory / "data_access_ledger.json").read_text(encoding="utf-8")
    )
    decision = json.loads(
        (run_directory / "training_decision.json").read_text(encoding="utf-8")
    )
    reconciliation = json.loads(
        (run_directory / "runtime_reconciliation.json").read_text(encoding="utf-8")
    )
    if (
        manifest["scientific_evidence"] is not False
        or manifest["decision"] != decision.get("decision")
        or input_manifest.get("dataset_sha256") != decision.get("dataset_sha256")
        or input_manifest.get("bootstrap_manifest_sha256")
        != decision.get("bootstrap_manifest_sha256")
        or input_manifest.get("schema_hash") != decision.get("schema_hash")
        or input_manifest.get("observation_dimension") != 55
        or [
            len(input_manifest.get("split", {}).get(name, ()))
            for name in ("train", "validation", "test_locked")
        ]
        != [140, 30, 30]
        or access.get("locked_test_values_accessed") is not False
        or access.get("value_read_roles") != ["train", "validation"]
        or decision.get("scientific_evidence") is not False
        or decision.get("attempt_count") != 2
        or decision.get("locked_training_seeds") != list(LOCKED_TRAINING_SEEDS)
        or decision.get("selection_rule")
        != "earliest minimum trajectory-level validation loss"
        or decision.get("rollout_based_selection") is not False
        or decision.get("locked_test_values_accessed") is not False
        or reconciliation.get("schema_version")
        != "hispa-v5-runtime-reconciliation/v1"
        or reconciliation.get("decision")
        not in {"RUNTIME_ALREADY_ATTESTED", "RUNTIME_RECONCILED"}
        or reconciliation.get("scientific_evidence") is not False
        or reconciliation.get("immutable_runtime_manifest_sha256")
        != sha256_file(root / RUNTIME_MANIFEST_RELATIVE)
        or reconciliation.get("runtime_hash")
        != validate_runtime_manifest(root / RUNTIME_MANIFEST_RELATIVE)["runtime_hash"]
    ):
        raise V5ArtifactError(
            "collector-training evidence violates the locked V5 contract"
        )
    attempts = decision.get("attempts")
    if (
        not isinstance(attempts, list)
        or len(attempts) != 2
        or {item.get("seed") for item in attempts} != set(LOCKED_TRAINING_SEEDS)
    ):
        raise V5ArtifactError("collector-training attempt inventory is incomplete")
    if decision.get("decision") == "PASS":
        selected = select_seed_attempt(attempts)
        expected = {
            "seed": int(selected["seed"]),
            "epoch": int(selected["selected"]["epoch"]),
            "trajectory_validation_loss": float(
                selected["selected"]["trajectory_validation_loss"]
            ),
            "checkpoint_sha256": str(selected["selected"]["sha256"]),
        }
        if (
            decision.get("selected") != expected
            or decision.get("authorization_transition") != "collector-qualification"
        ):
            raise V5ArtifactError(
                "collector-training selection differs from independent recomputation"
            )
    elif (
        decision.get("selected") is not None
        or decision.get("authorization_transition") is not None
    ):
        raise V5ArtifactError("failed collector training selected a checkpoint")
    return decision

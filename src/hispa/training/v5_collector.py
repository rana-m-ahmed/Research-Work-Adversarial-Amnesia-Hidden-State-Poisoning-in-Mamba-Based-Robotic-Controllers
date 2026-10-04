"""Prospective V5 collector training orchestration and independent audit."""

from __future__ import annotations

from hispa.artifacts.v5 import require_stage_not_failed

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run, pristine_continuation_checkout
from hispa.governance.v5_protocol import (
    EXECUTION_ATTESTATION_RELATIVE,
    attest_execution_runtime,
    validate_v5_authorization,
)
from hispa.training.v5_continuation import EpochContinuation
from hispa.forensics.firewall import audit_hash_ledger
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
    "execution_runtime_attestation.json",
    "data_access_ledger.json",
    "training_decision.json",
    "artifact_hashes.sha256",
}


class V5CollectorTrainingError(RuntimeError):
    """Raised when the locked two-attempt collector workflow is invalid."""


def _ensure_private_root(root: Path, private_output: Path, *, resume: bool = False) -> Path:
    resolved = private_output.resolve()
    if resolved == root.resolve() or root.resolve() in resolved.parents:
        raise V5CollectorTrainingError(
            "private collector outputs must stay outside the Git repository"
        )
    if resume:
        if not resolved.is_dir() or not any(resolved.iterdir()):
            raise V5CollectorTrainingError("same-run continuation requires its preserved private payload")
        return resolved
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


def _execution_attestation_record(root: Path) -> dict[str, Any]:
    path = root / EXECUTION_ATTESTATION_RELATIVE
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise V5CollectorTrainingError(
            "approved execution runtime attestation is missing or malformed"
        ) from error
    result = attest_execution_runtime(root)
    if value.get("payload_hash") != result.get("payload_hash"):
        raise V5CollectorTrainingError(
            "approved execution runtime attestation changed during preflight"
        )
    return value | {"execution_attestation_result": result}


def train_v5_collector(
    root: Path,
    dataset: Path,
    bootstrap_manifest: Path,
    private_output: Path,
    *,
    run_id: str | None = None,
    device: str = "cuda",
    resume: bool = False,
    finalize_only: bool = False,
) -> dict[str, Any]:
    require_stage_not_failed(root, 'collector_training')
    root = root.resolve()
    if finalize_only and not resume:
        raise V5CollectorTrainingError("finalization-only requires the original preserved run via --resume")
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
    source_files = (
        Path(__file__), Path(__file__).with_name("prospective_collector.py"),
        Path(__file__).with_name("v5_data.py"), Path(__file__).with_name("v5_continuation.py"),
        root/"src/hispa/forensics/mitigation.py", root/"src/hispa/artifacts/v5.py",
        root/"src/hispa/governance/v5_protocol.py",
    )
    retained = {"input_manifest.json", "execution_runtime_attestation.json", "data_access_ledger.json"}
    if resume:
        if run_id is None:
            raise V5CollectorTrainingError("continuation must name the original run ID")
        run = V5Run.resume_in_progress(root,TRAINING_STAGE,run_id,source_files=source_files,retained_files=retained,
                                         optional_files={"training_decision.json"} if finalize_only else ())
        with pristine_continuation_checkout(root,run.manifest["repository_commit"]) as pristine:
            execution_attestation = _execution_attestation_record(pristine)
    else:
        execution_attestation = _execution_attestation_record(root)
    # Live runtime validation still precedes any scientific data access.
    contract = inspect_candidate_dataset(dataset, bootstrap_manifest)
    private_root = _ensure_private_root(root, private_output, resume=resume)
    access = {
        "schema_version": "hispa-v5-training-access-ledger/v1",
        "training_ids": contract.split["train"], "validation_ids": contract.split["validation"],
        "locked_test_ids_structural_only": contract.split["test_locked"],
        "value_read_roles": ["train", "validation"], "locked_test_values_accessed": False,
        "normalization_computed": False,
    }
    records = {"input_manifest.json":_contract_record(contract),
               "execution_runtime_attestation.json":execution_attestation,"data_access_ledger.json":access}
    if not resume:
        run = V5Run.create(root,TRAINING_STAGE,producer_command="python -m hispa.cli.v5_collector train",
                           scientific_evidence=False,source_files=source_files,run_id=run_id)
        for name,value in records.items():run.write_json(name,value)
    elif any(json.loads((run.directory/name).read_text(encoding="utf-8")) != value for name,value in records.items()):
        raise V5CollectorTrainingError("continuation input/runtime/access records changed")
    origin = {"schema_version":"hispa-v5-continuation-origin/v1", "run_id":run.run_id,
              "stage":TRAINING_STAGE, "public_run_relative":run.directory.relative_to(root).as_posix(),
              "records":{"run_manifest.json":run.manifest,**records}}
    origin_path = private_root/"continuation/run_origin.json"
    if resume:
        if not origin_path.is_file() or origin_path.is_symlink() or json.loads(origin_path.read_text(encoding="utf-8")) != origin:
            raise V5CollectorTrainingError("original private continuation origin is missing or changed")
    else:
        atomic_json_write(origin_path,origin)
    if finalize_only and not all((private_root/f"attempt_{index:02d}_seed_{seed}"/"training_attempt.json").is_file()
                                 for index,seed in enumerate(LOCKED_TRAINING_SEEDS)):
        raise V5CollectorTrainingError("finalization-only requires both sealed completed attempts; no training is permitted")
    attempts: list[dict[str, Any]] = []
    for attempt_index, seed in enumerate(LOCKED_TRAINING_SEEDS):
        print(
            f"V5_TRAINING_PROGRESS stage=attempt_start attempt={attempt_index + 1}/2 seed={seed}",
            flush=True,
        )
        attempt_directory = private_root / f"attempt_{attempt_index:02d}_seed_{seed}"
        try:
            train_loader, validation_loaders = make_loaders(
                contract, seed=seed, batch_size=64
            )
            binding = {
                "stage": TRAINING_STAGE,
                "run_id": run.run_id,
                "repository_commit": run.manifest["repository_commit"],
                "runtime_payload_hash": run.manifest["execution_runtime_payload_hash"],
                "protocol_hash": canonical_json_hash(run.manifest["contract_hashes"]),
                "input_hashes": {"dataset": contract.dataset_sha256,
                                 "bootstrap_manifest": contract.bootstrap_manifest_sha256},
                "seed": seed, "device": device,
                "training_contract": {"producer_source_hash": run.manifest["producer_source_hash"],
                                      "input_manifest_hash": canonical_json_hash(_contract_record(contract)),
                                      "run_origin_manifest_hash":canonical_json_hash(run.manifest)},
            }
            progress_directory = private_root/"continuation"/str(seed)
            completed = attempt_directory/"training_attempt.json"
            if resume and completed.is_file():
                audit_hash_ledger(attempt_directory)
                sealed = EpochContinuation.completed_selection(root,progress_directory,binding)
                result = json.loads(completed.read_text(encoding="utf-8"))
                if (sealed["epoch"] != 500 or result.get("decision") != "PASS" or result.get("seed") != seed
                        or sealed["selection"].get("candidates") != result.get("candidates")
                        or result.get("training_ids") != sorted(contract.split["train"])
                        or result.get("validation_ids") != sorted(contract.split["validation"])
                        or result.get("locked_test_values_accessed") is not False):
                    raise V5CollectorTrainingError("completed original attempt changed; do not retrain it")
                candidates=result["candidates"]
                if [row["epoch"] for row in candidates] != list(range(25,501,25)) or result["selected"] != min(candidates,key=lambda row:(row["trajectory_validation_loss"],row["epoch"])):
                    raise V5CollectorTrainingError("completed original selection differs from its locked rule")
                print(f"V5_TRAINING_PROGRESS stage=completed_attempt_reused seed={seed}",flush=True)
            else:
                if resume and (attempt_directory/"failed_training_attempt.json").exists():
                    raise V5CollectorTrainingError("classified infrastructure-invalid attempts require separate review")
                continuation = EpochContinuation(root,progress_directory,binding)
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
                    continuation=continuation,
                    resume=resume and attempt_directory.exists(),
                )
        except Exception as error:
            if resume:
                raise
            failed_path = attempt_directory / "failed_training_attempt.json"
            failed = (
                json.loads(failed_path.read_text(encoding="utf-8"))
                if failed_path.is_file()
                else {
                    "decision": "INVALID",
                    "scientific_evidence": False,
                    "seed": seed,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "attempt_retained": True,
                    "locked_test_values_accessed": False,
                }
            )
            # A caught exception is not evidence of a declared scientific failure.
            failed["decision"] = "INVALID"
            failed["failure_category"] = "infrastructure_or_unclassified_execution_error"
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
    invalid = any(item.get("decision") not in {"PASS", "FAIL"} for item in attempts)
    if successful and not invalid:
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
            if not finalize_only or destination.is_symlink() or sha256_file(destination) != selected["checkpoint_sha256"]:
                raise V5CollectorTrainingError("existing selected checkpoint differs or is outside finalization-only recovery")
        else:
            descriptor, temporary_name = tempfile.mkstemp(prefix=".selected_collector.", dir=private_root)
            os.close(descriptor)
            temporary = Path(temporary_name)
            try:
                shutil.copyfile(source, temporary)
                with temporary.open("r+b") as stream:
                    os.fsync(stream.fileno())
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
        "decision": "INVALID" if invalid else ("PASS" if selected is not None else "FAIL"),
        "scientific_evidence": False,
        "authorization_transition": "collector-qualification"
        if selected is not None
        else None,
        "selection_rule": "earliest minimum complete-trajectory validation loss",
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
    decision_path = run.directory / "training_decision.json"
    if decision_path.exists():
        if not finalize_only or json.loads(decision_path.read_text(encoding="utf-8")) != decision_value:
            raise V5CollectorTrainingError("existing training decision differs; preserve it and do not recompute")
    else:
        run.write_json("training_decision.json", decision_value)
    private_manifest = {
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
        }
    private_manifest_path = private_root / "private_training_manifest.json"
    if private_manifest_path.exists():
        if not finalize_only or private_manifest_path.is_symlink() or json.loads(private_manifest_path.read_text(encoding="utf-8")) != private_manifest:
            raise V5CollectorTrainingError("existing private manifest differs; original bytes are preserved")
    else:
        atomic_json_write(private_manifest_path, private_manifest)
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
    execution_attestation = json.loads(
        (run_directory / "execution_runtime_attestation.json").read_text(encoding="utf-8")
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
        != "earliest minimum complete-trajectory validation loss"
        or decision.get("rollout_based_selection") is not False
        or decision.get("locked_test_values_accessed") is not False
        or execution_attestation.get("schema_version")
        != "route-b-v5-execution-runtime-attestation/v2"
        or execution_attestation.get("decision") != "EXECUTION_RUNTIME_APPROVED"
        or execution_attestation.get("scientific_evidence") is not False
        or execution_attestation.get("payload_hash") is None
        or execution_attestation.get("execution_attestation_result", {}).get("decision")
        != "EXECUTION_RUNTIME_ATTESTED"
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
    if any(item.get("decision") not in {"PASS", "FAIL"} for item in attempts) and decision.get("decision") != "INVALID":
        raise V5ArtifactError("infrastructure-invalid attempt was misclassified as scientific evidence")
    return decision

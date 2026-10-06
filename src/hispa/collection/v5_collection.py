"""Prospectively capped same-runtime V5 dataset collection and audit."""

from __future__ import annotations

from hispa.artifacts.v5 import require_stage_not_failed

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run
from hispa.artifacts.v5_custody import validate_successor_private_input
from hispa.collection.attempt_ledger import AttemptLedger, AttemptRecord, GENESIS_HASH
from hispa.collection.collector import execute_attempt
from hispa.collection.dataset_finalizer import finalize_datasets
from hispa.collection.trajectory_writer import (
    TrajectoryContractError,
    validate_trajectory,
    write_trajectory,
)
from hispa.collection.v5_qualification import _load_policy, audit_qualification_run
from hispa.environment.phase2 import (
    RobosuiteAdapter,
    capture_controller_contract,
    require_real_environment,
)
from hispa.governance.v5_protocol import (
    RUNTIME_MANIFEST_RELATIVE,
    attest_execution_runtime,
    validate_runtime_manifest,
    validate_v5_authorization,
)
from hispa.training.v5_collector import audit_training_run
from hispa.training.v5_data import inspect_candidate_dataset, prospective_environment_metadata


COLLECTION_STAGE = "collection"
COLLECTION_REQUIRED = {
    "run_manifest.json",
    "collector_binding.json",
    "collection_attempt_ledger.csv",
    "dataset_manifest.json",
    "collection_decision.json",
    "artifact_hashes.sha256",
}


class V5CollectionError(RuntimeError):
    """Raised when collection violates its prospective cap or provenance."""


def _collection_seeds() -> list[int]:
    # Training occupies children 0/1, qualification child 2. Collection is the
    # next disjoint child of the prospectively fixed SeedSequence(20260825).
    root = np.random.SeedSequence(20260825).spawn(4)[3]
    seeds = [int(child.generate_state(1)[0]) for child in root.spawn(250)]
    if len(seeds) != len(set(seeds)):
        raise V5CollectionError(
            "prospective collection seed namespace contains a collision"
        )
    return seeds


def collect_v5_dataset(
    root: Path,
    checkpoint: Path,
    training_run: Path,
    training_private_dataset: Path,
    qualification_run: Path,
    qualification_private_dataset: Path,
    dataset: Path,
    bootstrap_manifest: Path,
    private_output: Path,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    require_stage_not_failed(root, 'collection')
    root = root.resolve()
    state = validate_v5_authorization(root)
    if state.get("collection_authorized") is not True:
        raise V5CollectionError("prospective same-runtime collection is not authorized")
    if (
        state.get("phase1_authorized") is True
        or state.get("test_access_authorized") is True
    ):
        raise V5CollectionError(
            "collection started after a prohibited downstream transition"
        )
    attest_execution_runtime(root)
    training = audit_training_run(root, training_run.resolve(strict=True))
    qualification = audit_qualification_run(
        root, qualification_run.resolve(strict=True)
    )
    if qualification.get("decision") != "PASS":
        raise V5CollectionError("collector qualification evidence is not PASS")
    qualification_decision = qualification_run / "qualification_decision.json"
    if sha256_file(qualification_decision) != state.get("collection_evidence_sha256"):
        raise V5CollectionError(
            "collection authorization is bound to different qualification evidence"
        )
    selected = training.get("selected")
    if not isinstance(selected, dict) or selected.get(
        "checkpoint_sha256"
    ) != qualification.get("checkpoint_sha256"):
        raise V5CollectionError(
            "training and qualification checkpoint identities disagree"
        )
    training_decision = training_run / "training_decision.json"
    qualification_decision = qualification_run / "qualification_decision.json"
    try:
        training_custody = validate_successor_private_input(
            root, stage="collector_training", run_id=training_run.name,
            decision_sha256=sha256_file(training_decision),
            private_dataset_root=training_private_dataset,
            required_relative_path="selected_collector.pth",
            required_sha256=str(selected["checkpoint_sha256"]),
        )
        qualification_custody = validate_successor_private_input(
            root, stage="collector_qualification", run_id=qualification_run.name,
            decision_sha256=sha256_file(qualification_decision),
            private_dataset_root=qualification_private_dataset,
        )
    except Exception as error:
        raise V5CollectionError("upstream private custody is not bound to authorized evidence") from error
    if checkpoint.resolve(strict=True) != training_custody["required_private_input"]:
        raise V5CollectionError("collection checkpoint is not the custody-bound selected checkpoint")
    if qualification_custody["stage"] != "collector_qualification":
        raise V5CollectionError("qualification custody stage is invalid")
    contract = inspect_candidate_dataset(dataset, bootstrap_manifest)
    policy = _load_policy(
        checkpoint, contract.observation_keys, selected["checkpoint_sha256"]
    )
    environment = prospective_environment_metadata(contract.environment_metadata)
    private_output = private_output.resolve()
    if private_output == root or root in private_output.parents:
        raise V5CollectionError("private collection output must stay outside Git")
    if private_output.exists() and any(private_output.iterdir()):
        raise V5CollectionError("refusing to overwrite a private collection output")
    private_output.mkdir(parents=True, exist_ok=True)
    trajectory_root = private_output / "trajectories"
    trajectory_root.mkdir()
    runtime = validate_runtime_manifest(root / RUNTIME_MANIFEST_RELATIVE)
    run = V5Run.create(
        root,
        COLLECTION_STAGE,
        producer_command="python -m hispa.cli.v5_collector collect",
        scientific_evidence=True,
        source_files=(
            Path(__file__),
            Path(__file__).with_name("collector.py"),
            Path(__file__).with_name("trajectory_writer.py"),
            Path(__file__).with_name("attempt_ledger.py"),
            Path(__file__).with_name("dataset_finalizer.py"),
            Path(__file__).with_name("acceptance.py"),
            Path(__file__).with_name("prospective_policy.py"),
            Path(__file__).with_name("v5_qualification.py"),
            root / "src/hispa/environment/phase2.py",
            root / "src/hispa/training/v5_data.py",
            root / "src/hispa/forensics/mitigation.py",
            root / "src/hispa/forensics/validator.py",
            root / "src/hispa/artifacts/v5.py",
        ),
        run_id=run_id,
    )
    ledger = AttemptLedger(run.directory / "collection_attempt_ledger.csv")
    adapter = RobosuiteAdapter.build(
        environment,
        observation_keys=contract.observation_keys,
        expected_lite_physics=True,
    )
    trajectory_paths: dict[str, Path] = {}
    controller_hash = ""
    accepted_count = 0
    try:
        require_real_environment(adapter.environment)
        controller = capture_controller_contract(adapter)
        controller_hash = canonical_json_hash(controller)
        previous = GENESIS_HASH
        for index, seed in enumerate(_collection_seeds()):
            if accepted_count >= 200:
                break
            adapter.pending_reset_seed = seed
            attempt_id = f"attempt_{index:04d}"
            trajectory_id = f"demo_{index}"
            started = dt.datetime.now(dt.timezone.utc).isoformat()
            outcome = execute_attempt(
                adapter,
                policy,
                attempt_id=attempt_id,
                trajectory_id=trajectory_id,
                runtime_hash=runtime["runtime_hash"],
                controller_hash=controller_hash,
                horizon=400,
            )
            ended = dt.datetime.now(dt.timezone.utc).isoformat()
            integrity = "PASS"
            exclusion: str | None = None
            output_paths: list[str] = []
            output_hashes: dict[str, str] = {}
            try:
                trajectory_summary = validate_trajectory(
                    outcome.trajectory,
                    expected_observation_keys=contract.observation_keys,
                )
                if (
                    trajectory_summary.get("integration_state_present") is not True
                    or outcome.trajectory.integration_state_spec
                    != "mjSTATE_INTEGRATION"
                ):
                    raise TrajectoryContractError(
                        "V5 collection requires complete MuJoCo integration state"
                    )
                trajectory_path = trajectory_root / f"{attempt_id}.hdf5"
                written = write_trajectory(trajectory_path, outcome.trajectory)
                relative = trajectory_path.relative_to(private_output).as_posix()
                output_paths.append(relative)
                output_hashes[relative] = written["sha256"]
                trajectory_paths[attempt_id] = trajectory_path
            except (TrajectoryContractError, ValueError) as error:
                integrity = "INVALID"
                exclusion = f"trajectory_integrity:{type(error).__name__}:{error}"
            success = bool(
                outcome.trajectory.success
                and not outcome.numerical_failure
                and not outcome.invalid_action
                and outcome.hidden_clipping_events == 0
            )
            accepted = success and integrity == "PASS" and accepted_count < 200
            if not accepted and exclusion is None:
                exclusion = (
                    outcome.termination_reason
                    if not success
                    else "acceptance_target_already_reached"
                )
            record = AttemptRecord.build(
                previous_record_hash=previous,
                sequence=index,
                attempt_id=attempt_id,
                attempt_index=index,
                collection_seed=seed,
                initial_state_identity=hashlib.sha256(
                    np.asarray(
                        outcome.trajectory.initial_state, dtype=np.float64
                    ).tobytes()
                ).hexdigest(),
                collector_checkpoint_hash=policy.checkpoint_hash,
                runtime_hash=runtime["runtime_hash"],
                controller_hash=controller_hash,
                xml_hashes={"model_xml": outcome.trajectory.model_xml_hash},
                start_timestamp_utc=started,
                end_timestamp_utc=ended,
                trajectory_id=trajectory_id if integrity == "PASS" else None,
                trajectory_length=len(outcome.trajectory.actions),
                success=success,
                success_detector_version=outcome.trajectory.success_label_derivation,
                termination_reason=outcome.termination_reason,
                integrity_decision=integrity,
                acceptance_decision="ACCEPTED" if accepted else "REJECTED",
                exclusion_reason=None if accepted else exclusion,
                output_artifact_paths=output_paths,
                output_artifact_hashes=output_hashes,
            )
            ledger.append(record)
            previous = record.record_hash
            if accepted:
                accepted_count += 1
            if (index + 1) % 10 == 0 or accepted_count == 200:
                print(
                    f"V5_COLLECTION_PROGRESS attempts={index + 1}/250 accepted={accepted_count}/200",
                    flush=True,
                )
    finally:
        adapter.close()
    records = ledger.read()
    decision_name = "PASS" if accepted_count == 200 else "FAIL"
    dataset_manifest: dict[str, Any] = {
        "schema_version": "hispa-v5-sr-pg-lift-dataset-manifest/v1",
        "created": False,
        "dataset_name": "SR-PG-Lift-200",
        "attempt_count": len(records),
        "accepted_trajectory_count": accepted_count,
        "maximum_attempts": 250,
        "acceptance_rule": "first_200_successful_structurally_valid_attempts",
        "collection_seed_derivation": "SeedSequence(20260825).spawn(4)[3].spawn(250)",
        "raw_dataset_filename": None,
        "raw_dataset_sha256": None,
        "accepted_dataset_filename": None,
        "accepted_dataset_sha256": None,
        "private_output": True,
    }
    if decision_name == "PASS":
        finalized = finalize_datasets(
            records,
            trajectory_paths,
            raw_destination=private_output / "SR-PG-Lift-all-valid-attempts.hdf5",
            accepted_destination=private_output / "SR-PG-Lift-200.hdf5",
            lock={
                "maximum_attempts": 250,
                "target_accepted_trajectories": 200,
                "dataset_name": "SR-PG-Lift-200",
                "acceptance_rule": "first_200_successful_structurally_valid_attempts",
            },
            runtime_hash=runtime["runtime_hash"],
            controller_hash=controller_hash,
            environment_metadata=environment,
        )
        dataset_manifest.update(
            {
                "created": True,
                "raw_dataset_filename": Path(finalized["raw_dataset_path"]).name,
                "raw_dataset_sha256": finalized["raw_dataset_sha256"],
                "accepted_dataset_filename": Path(
                    finalized["accepted_dataset_path"]
                ).name,
                "accepted_dataset_sha256": finalized["accepted_dataset_sha256"],
                "accepted_trajectory_ids": finalized["accepted_trajectory_ids"],
            }
        )
    run.write_json(
        "collector_binding.json",
        {
            "schema_version": "hispa-v5-collection-collector-binding/v1",
            "checkpoint_sha256": policy.checkpoint_hash,
            "training_decision_sha256": sha256_file(
                training_run / "training_decision.json"
            ),
            "qualification_decision_sha256": sha256_file(qualification_decision),
            "runtime_hash": runtime["runtime_hash"],
            "controller_hash": controller_hash,
            "schema_hash": contract.schema_hash,
            "evaluator_clipping": False,
            "lite_physics": True,
            "full_integration_state": True,
            "integration_state_spec": "mjSTATE_INTEGRATION",
        },
    )
    run.write_json("dataset_manifest.json", dataset_manifest)
    decision = {
        "schema_version": "hispa-v5-collection-decision/v1",
        "decision": decision_name,
        "scientific_evidence": True,
        "authorization_transition": "phase1" if decision_name == "PASS" else None,
        "attempt_count": len(records),
        "accepted_trajectory_count": accepted_count,
        "maximum_attempts": 250,
        "attempt_ledger_sha256": sha256_file(ledger.path),
        "accepted_dataset_sha256": dataset_manifest["accepted_dataset_sha256"],
        "locked_test_values_accessed": False,
        "evaluator_clipping": False,
    }
    run.write_json("collection_decision.json", decision)
    run.finalize(decision_name)
    audit_collection_run(root, run.directory)
    return decision | {
        "run_id": run.run_id,
        "run_directory": str(run.directory),
        "private_output": str(private_output),
    }


def audit_collection_run(
    root: Path, run_directory: Path, private_output: Path | None = None
) -> dict[str, Any]:
    manifest = audit_v5_run(root, run_directory, expected_stage=COLLECTION_STAGE)
    actual = {path.name for path in run_directory.iterdir() if path.is_file()}
    if actual != COLLECTION_REQUIRED:
        raise V5ArtifactError(
            f"collection inventory changed: missing={sorted(COLLECTION_REQUIRED - actual)}, "
            f"extra={sorted(actual - COLLECTION_REQUIRED)}"
        )
    binding = json.loads(
        (run_directory / "collector_binding.json").read_text(encoding="utf-8")
    )
    dataset = json.loads(
        (run_directory / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    decision = json.loads(
        (run_directory / "collection_decision.json").read_text(encoding="utf-8")
    )
    records = AttemptLedger(run_directory / "collection_attempt_ledger.csv").read()
    accepted = [
        record for record in records if record.acceptance_decision == "ACCEPTED"
    ]
    if (
        manifest.get("scientific_evidence") is not True
        or manifest.get("decision") != decision.get("decision")
        or len(records) > 250
        or len(accepted) != decision.get("accepted_trajectory_count")
        or decision.get("attempt_count") != len(records)
        or decision.get("attempt_ledger_sha256")
        != sha256_file(run_directory / "collection_attempt_ledger.csv")
        or decision.get("locked_test_values_accessed") is not False
        or decision.get("evaluator_clipping") is not False
        or binding.get("evaluator_clipping") is not False
        or binding.get("lite_physics") is not True
        or binding.get("full_integration_state") is not True
        or binding.get("integration_state_spec") != "mjSTATE_INTEGRATION"
    ):
        raise V5ArtifactError(
            "collection evidence violates its capped append-only contract"
        )
    expected_decision = "PASS" if len(accepted) == 200 else "FAIL"
    if decision.get("decision") != expected_decision:
        raise V5ArtifactError("collection decision differs from the attempt ledger")
    if expected_decision == "PASS":
        if (
            dataset.get("created") is not True
            or dataset.get("accepted_trajectory_count") != 200
            or decision.get("authorization_transition") != "phase1"
            or decision.get("accepted_dataset_sha256")
            != dataset.get("accepted_dataset_sha256")
        ):
            raise V5ArtifactError(
                "passing collection lacks a valid 200-trajectory dataset manifest"
            )
        if private_output is not None:
            private_output = private_output.resolve(strict=True)
            for record in records:
                for relative, digest in record.output_artifact_hashes.items():
                    candidate = (private_output / relative).resolve(strict=True)
                    if (
                        not candidate.is_relative_to(private_output)
                        or not candidate.is_file()
                        or sha256_file(candidate) != digest
                    ):
                        raise V5ArtifactError(
                            f"private attempt artifact is missing or changed: {record.attempt_id}"
                        )
            for filename_key, hash_key in (
                ("raw_dataset_filename", "raw_dataset_sha256"),
                ("accepted_dataset_filename", "accepted_dataset_sha256"),
            ):
                path = private_output / str(dataset[filename_key])
                if not path.is_file() or sha256_file(path) != dataset[hash_key]:
                    raise V5ArtifactError(
                        "private collected dataset is missing or changed"
                    )
    elif (
        dataset.get("created") is not False
        or decision.get("authorization_transition") is not None
    ):
        raise V5ArtifactError(
            "failed collection improperly produced or authorized a dataset"
        )
    return decision

"""Kaggle orchestration for the genuine same-runtime Route B re-pilot."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from hispa.cli.result import emit_cli_result

from hispa.artifacts.records import sha256_file
from hispa.artifacts.repilot import (
    atomic_text_write,
    configuration_hashes,
    create_pilot_closure,
    create_run_directory,
    provenance,
    utc_now,
    write_csv_artifact,
    write_hash_ledger,
    write_json_artifact,
)
from hispa.collection.acceptance import collection_decision
from hispa.collection.attempt_ledger import AttemptLedger, AttemptRecord, GENESIS_HASH
from hispa.collection.audit import audit_collector_qualification
from hispa.collection.collector import (
    RobomimicBCRNNCollector,
    evaluate_from_state,
    execute_attempt,
    validate_collector_training_provenance,
)
from hispa.collection.collector_qualification import qualify_collector
from hispa.collection.dataset_finalizer import finalize_datasets, finalize_raw_dataset
from hispa.collection.determinism_canary import (
    CanaryTransition,
    read_canary_bundle,
    run_canary,
    write_canary_bundle,
)
from hispa.collection.runtime_guard import attest_controller, attest_runtime, locked_environment_metadata
from hispa.collection.trajectory_writer import TrajectoryContractError, validate_trajectory, write_trajectory
from hispa.environment.phase2 import RobosuiteAdapter
from hispa.evaluation.repilot import evaluate_same_runtime_parity
from hispa.governance.repilot import (
    RePilotAuthorizationState,
    load_locked_json,
    role_seeds,
    validate_protocol_lock,
)
from hispa.training.repilot_reference import create_training_view, evaluate_reference_policy
from hispa.training.reference import (
    generate_upstream_bc_rnn_config,
    select_checkpoint,
    training_command,
    validate_checkpoint,
    write_frozen_recipe,
)

ROOT = Path(__file__).resolve().parents[3]


def _protocol_hash(root: Path) -> str:
    return sha256_file(root / "protocol" / "v4.0" / "protocol_lock.json")


def _external_root(explicit: Path | None = None) -> Path:
    value = explicit or (Path(os.environ["HISPA_ROUTE_B_DATA_ROOT"]) if os.environ.get("HISPA_ROUTE_B_DATA_ROOT") else None)
    if value is None:
        raise RuntimeError("HISPA_ROUTE_B_DATA_ROOT is required for large external artifacts")
    resolved = value.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _copy_once(source: Path, destination: Path) -> None:
    if destination.exists():
        raise RuntimeError(f"refusing to overwrite external artifact: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    if temporary.exists():
        raise RuntimeError(f"stale temporary artifact exists: {temporary}")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def _locks(root: Path) -> dict[str, dict[str, Any]]:
    validate_protocol_lock(root)
    return {name: load_locked_json(root, name) for name in (
        "runtime_lock.json", "controller_lock.json", "collector_lock.json",
        "collection_protocol_lock.json", "seed_namespace_manifest.json", "determinism_canary_manifest.json",
    )}


def _new_adapter(environment_metadata: dict[str, Any], keys: tuple[str, ...], seed: int | None = None) -> RobosuiteAdapter:
    return RobosuiteAdapter.build(environment_metadata, observation_keys=keys, seed=seed)


def _initial_states(
    environment_metadata: dict[str, Any], keys: tuple[str, ...], seeds: tuple[int, ...]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    private: list[dict[str, Any]] = []
    public: list[dict[str, Any]] = []
    for index, seed in enumerate(seeds):
        adapter = _new_adapter(environment_metadata, keys, seed)
        try:
            adapter.reset()
            state = adapter.sim_state()
            base = getattr(adapter.environment, "env", adapter.environment)
            xml = base.sim.model.get_xml()
        finally:
            adapter.close()
        state_hash = hashlib.sha256(state.tobytes()).hexdigest()
        xml_hash = hashlib.sha256(xml.encode()).hexdigest()
        private.append({"index": index, "seed": seed, "state": state, "model_xml": xml,
                        "state_hash": state_hash, "xml_hash": xml_hash})
        public.append({"state_index": index, "seed": seed, "state_hash": state_hash, "xml_hash": xml_hash})
    return private, public


def _probe_action(category: str, index: int) -> np.ndarray:
    action = np.zeros(7, dtype=np.float64)
    action[6] = -1.0 if index % 2 == 0 else 1.0
    if category == "arm_translation":
        action[index % 3] = 0.5 if (index // 3) % 2 == 0 else -0.5
    elif category == "orientation_control":
        action[3 + index % 3] = 0.5 if (index // 3) % 2 == 0 else -0.5
    elif category == "gripper_opening":
        action[6] = -1.0
    elif category == "gripper_closing":
        action[6] = 1.0
    elif category == "low_magnitude_action":
        action[:6] = 0.01 * np.where(np.arange(6) % 2 == index % 2, 1.0, -1.0)
    elif category == "high_magnitude_valid_action":
        action[:6] = 0.9 * np.where(np.arange(6) % 2 == index % 2, 1.0, -1.0)
    elif category == "representative_restored_state":
        action[(index * 5) % 6] = 0.25
    else:
        raise RuntimeError(f"unknown canary category: {category}")
    return action


def _capture_canary(
    environment_metadata: dict[str, Any], keys: tuple[str, ...], states: list[dict[str, Any]], spec: dict[str, Any]
) -> list[CanaryTransition]:
    transitions: list[CanaryTransition] = []
    adapter = _new_adapter(environment_metadata, keys)
    try:
        global_index = 0
        for category, count in spec["categories"].items():
            for category_index in range(int(count)):
                initial = states[global_index % len(states)]
                adapter.restore(initial["state"], initial["model_xml"])
                before = adapter.sim_state()
                action = _probe_action(category, category_index)
                adapter.step(action)
                after = adapter.sim_state()
                transitions.append(CanaryTransition(f"canary_{global_index:03d}", category, before, action,
                                                     after, initial["model_xml"]))
                global_index += 1
    finally:
        adapter.close()
    return transitions


def qualify_collector_run(
    checkpoint: Path,
    training_provenance: Path,
    external_root: Path,
    *,
    run_id: str | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    locks = _locks(root)
    authorization = RePilotAuthorizationState.from_file(root / "config" / "route_b" / "authorization_state.json")
    authorization.require("collector_qualification")
    resolved_checkpoint = checkpoint.resolve(strict=True)
    resolved_training_provenance = training_provenance.resolve(strict=True)
    collector_training = validate_collector_training_provenance(
        resolved_training_provenance, resolved_checkpoint,
        locks["collector_lock.json"], locks["seed_namespace_manifest.json"],
    )
    policy = RobomimicBCRNNCollector(resolved_checkpoint)
    if policy.observation_dimension != 55:
        raise RuntimeError(f"collector canonical loader dimension is {policy.observation_dimension}, expected 55")
    print("QUALIFICATION_PROGRESS stage=collector_bundle_validated", flush=True)
    runtime = attest_runtime(locks["runtime_lock.json"])
    print("QUALIFICATION_PROGRESS stage=runtime_attested", flush=True)
    environment_metadata = locked_environment_metadata(locks["runtime_lock.json"], locks["controller_lock.json"])
    identifier, run_dir = create_run_directory(root, "collector_qualification", run_id)
    data_dir = external_root / "collector_qualification" / identifier
    if data_dir.exists():
        raise RuntimeError(f"refusing to overwrite external qualification run: {data_dir}")
    data_dir.mkdir(parents=True)
    copied_checkpoint = data_dir / "collector_policy.pth"
    _copy_once(checkpoint, copied_checkpoint)
    copied_training_provenance = data_dir / "collector_training_provenance.json"
    _copy_once(training_provenance, copied_training_provenance)
    copied_frozen_config = data_dir / "frozen_bc_rnn_config.json"
    copied_training_log = data_dir / "collector_training.log"
    _copy_once(training_provenance.parent / copied_frozen_config.name, copied_frozen_config)
    _copy_once(training_provenance.parent / copied_training_log.name, copied_training_log)
    validate_collector_training_provenance(
        copied_training_provenance, copied_checkpoint, locks["collector_lock.json"],
        locks["seed_namespace_manifest.json"], training_evidence_root=data_dir,
    )
    if sha256_file(copied_checkpoint) != policy.checkpoint_hash:
        raise RuntimeError("collector checkpoint changed during external preservation")
    seeds = role_seeds(locks["seed_namespace_manifest.json"], "collector_qualification")
    private_states, public_states = _initial_states(environment_metadata, policy.observation_keys, seeds)
    print(f"QUALIFICATION_PROGRESS stage=states_generated count={len(private_states)}", flush=True)
    private_path = data_dir / "qualification_states.json"
    private_payload = [{**item, "state": item["state"].tolist()} for item in private_states]
    private_path.write_text(json.dumps(private_payload, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    adapter = _new_adapter(environment_metadata, policy.observation_keys)
    try:
        controller = attest_controller(adapter, locks["controller_lock.json"])
        rows: list[dict[str, Any]] = []
        for repetition in range(locks["collector_lock.json"]["qualification"]["repeat_count"]):
            for state_position, initial in enumerate(private_states, start=1):
                outcome = evaluate_from_state(adapter, policy, initial["state"], initial["model_xml"],
                                              horizon=locks["collection_protocol_lock.json"]["maximum_horizon"])
                rows.append({
                    "state_index": initial["index"], "state_hash": initial["state_hash"],
                    "xml_hash": initial["xml_hash"], "repetition": repetition, "success": outcome.success,
                    "numerical_failure": outcome.numerical_failure, "invalid_action": outcome.invalid_action,
                    "hidden_clipping_events": outcome.hidden_clipping_events,
                })
                if state_position % 10 == 0 or state_position == len(private_states):
                    print(f"QUALIFICATION_PROGRESS stage=rollouts repetition={repetition + 1} "
                          f"completed={state_position}/{len(private_states)}", flush=True)
    finally:
        adapter.close()
    metrics = qualify_collector(rows, locks["collector_lock.json"])
    canary_path = data_dir / "determinism_canary.hdf5"
    canary = write_canary_bundle(canary_path, _capture_canary(environment_metadata, policy.observation_keys,
                                                               private_states, locks["determinism_canary_manifest.json"]),
                                 locks["determinism_canary_manifest.json"])
    print("QUALIFICATION_PROGRESS stage=canary_captured", flush=True)
    record = provenance(root, run_id=identifier,
                        producer_command="python -m hispa.cli.repilot qualify-collector",
                        protocol_hash=_protocol_hash(root), configuration_hashes=configuration_hashes(root),
                        scientific_evidence=True, runtime_hash=runtime["runtime_hash"])
    write_json_artifact(run_dir / "runtime_attestation.json", runtime, record)
    write_json_artifact(run_dir / "controller_attestation.json", controller, record)
    checkpoint_relative = copied_checkpoint.relative_to(external_root).as_posix()
    canary_relative = canary_path.relative_to(external_root).as_posix()
    write_json_artifact(run_dir / "collector_manifest.json", {
        "collector_identity": locks["collector_lock.json"]["identity"],
        "collector_role": locks["collector_lock.json"]["role"],
        "collector_family": locks["collector_lock.json"]["family"],
        "checkpoint_relative_path": checkpoint_relative,
        "checkpoint_sha256": policy.checkpoint_hash,
        "training_provenance_relative_path": copied_training_provenance.relative_to(external_root).as_posix(),
        "training_provenance_sha256": sha256_file(copied_training_provenance),
        "frozen_config_relative_path": copied_frozen_config.relative_to(external_root).as_posix(),
        "frozen_config_sha256": sha256_file(copied_frozen_config),
        "training_log_relative_path": copied_training_log.relative_to(external_root).as_posix(),
        "training_log_sha256": sha256_file(copied_training_log),
        "training_dataset_sha256": collector_training["training_dataset_sha256"],
        "training_seed": collector_training["training_seed"],
        "checkpoint_selection": collector_training["checkpoint_selection"],
        "observation_keys": list(policy.observation_keys),
        "runtime_hash": runtime["runtime_hash"],
        "controller_hash": controller["controller_hash"],
        "canary_relative_path": canary_relative,
        "canary_sha256": canary["sha256"],
        "canary_bundle_hash": canary["bundle_hash"],
        "scientific_reference_identity": False,
    }, record)
    write_json_artifact(run_dir / "qualification_state_manifest.json", {
        "states": public_states,
        "state_count": len(public_states),
        "private_state_artifact_relative_path": private_path.relative_to(external_root).as_posix(),
        "private_state_artifact_sha256": sha256_file(private_path),
        "seed_role": "collector_qualification",
    }, record)
    csv_rows = [{key: ("true" if value else "false") if isinstance(value, bool) else value for key, value in row.items()}
                for row in rows]
    write_csv_artifact(run_dir / "qualification_rollouts.csv",
                       ["state_index", "state_hash", "xml_hash", "repetition", "success", "numerical_failure",
                        "invalid_action", "hidden_clipping_events"], csv_rows)
    write_json_artifact(run_dir / "qualification_metrics.json", metrics, record)
    write_json_artifact(run_dir / "collector_qualification_decision.json", metrics | {
        "collection_authorized": metrics["decision"] == "PASS",
        "g0_authorized": False, "g1_authorized": False, "training_authorized": False,
    }, record)
    write_hash_ledger(run_dir)
    audit_collector_qualification(root, run_dir, external_root)
    print("QUALIFICATION_PROGRESS stage=evidence_audited", flush=True)
    return {"decision": metrics["decision"], "run_id": identifier, "run_directory": str(run_dir),
            "external_data_directory": str(data_dir)}


def collect_dataset_run(
    collector_run: Path,
    external_root: Path,
    *,
    run_id: str | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    locks = _locks(root)
    qualification = audit_collector_qualification(root, collector_run.resolve(), external_root)
    if qualification.get("decision") != "PASS":
        raise RuntimeError("scientific collection is forbidden until collector qualification passes")
    base_authorization = RePilotAuthorizationState.from_file(root / "config" / "route_b" / "authorization_state.json")
    authorization = base_authorization.transition("collector_qualification_pass")
    authorization.require("collection")
    collector_manifest = json.loads((collector_run / "collector_manifest.json").read_text(encoding="utf-8"))
    checkpoint = external_root / collector_manifest["checkpoint_relative_path"]
    policy = RobomimicBCRNNCollector(checkpoint)
    if policy.checkpoint_hash != collector_manifest["checkpoint_sha256"]:
        raise RuntimeError("qualified collector checkpoint changed")
    runtime = attest_runtime(locks["runtime_lock.json"])
    if runtime["runtime_hash"] != collector_manifest["runtime_hash"]:
        raise RuntimeError("collection runtime differs from collector qualification")
    environment_metadata = locked_environment_metadata(locks["runtime_lock.json"], locks["controller_lock.json"])
    canary_path = external_root / collector_manifest["canary_relative_path"]
    if sha256_file(canary_path) != collector_manifest["canary_sha256"]:
        raise RuntimeError("qualified determinism canary changed")
    canary_values = read_canary_bundle(canary_path, locks["determinism_canary_manifest.json"])
    canary_result, canary_rows = run_canary(
        canary_values, locks["determinism_canary_manifest.json"],
        lambda: _new_adapter(environment_metadata, policy.observation_keys),
    )
    if canary_result["decision"] != "PASS":
        raise RuntimeError("runtime canary failed; collection session is invalid")
    identifier, run_dir = create_run_directory(root, "route_b_collection", run_id)
    canary_id, canary_dir = create_run_directory(root, "runtime_canary", identifier)
    if canary_id != identifier:
        raise RuntimeError("canary and collection run IDs diverged")
    data_dir = external_root / "route_b_collection" / identifier
    if data_dir.exists():
        raise RuntimeError(f"refusing to overwrite external collection run: {data_dir}")
    attempts_dir = data_dir / "attempts"
    attempts_dir.mkdir(parents=True)
    record = provenance(root, run_id=identifier, producer_command="python -m hispa.cli.repilot collect",
                        protocol_hash=_protocol_hash(root), configuration_hashes=configuration_hashes(root),
                        scientific_evidence=True, runtime_hash=runtime["runtime_hash"])
    write_json_artifact(canary_dir / "canary_metrics.json", canary_result | {
        "bundle_sha256": collector_manifest["canary_sha256"],
        "bundle_hash": collector_manifest["canary_bundle_hash"],
    }, record)
    write_csv_artifact(canary_dir / "canary_transition_errors.csv",
                       ["canary_id", "category", "linf", "l2", "rmse", "per_component_absolute_error"],
                       [{**row, "per_component_absolute_error": json.dumps(row["per_component_absolute_error"], separators=(",", ":"))}
                        for row in canary_rows])
    write_hash_ledger(canary_dir)
    ledger = AttemptLedger(run_dir / "collection_attempt_ledger.csv")
    seeds = role_seeds(locks["seed_namespace_manifest.json"], "collection_attempts")
    collection_lock = locks["collection_protocol_lock.json"]
    accepted_count = 0
    trajectory_paths: dict[str, Path] = {}
    runtime_rows: list[dict[str, Any]] = []
    controller_rows: list[dict[str, Any]] = []
    for index, seed in enumerate(seeds):
        start = utc_now()
        attempt_id = f"attempt_{index:04d}"
        trajectory_id = f"sr_pg_lift_{index:04d}"
        adapter = _new_adapter(environment_metadata, policy.observation_keys, seed)
        try:
            controller = attest_controller(adapter, locks["controller_lock.json"])
            if controller["controller_hash"] != collector_manifest["controller_hash"]:
                raise RuntimeError("controller identity changed after qualification")
            outcome = execute_attempt(adapter, policy, attempt_id=attempt_id, trajectory_id=trajectory_id,
                                      runtime_hash=runtime["runtime_hash"], controller_hash=controller["controller_hash"],
                                      horizon=collection_lock["maximum_horizon"])
        finally:
            adapter.close()
        path = attempts_dir / f"{attempt_id}.hdf5"
        integrity = "PASS"
        exclusion: str | None = None
        output_paths: list[str] = []
        output_hashes: dict[str, str] = {}
        stored_trajectory_id: str | None = trajectory_id
        try:
            validate_trajectory(outcome.trajectory, expected_observation_keys=policy.observation_keys)
            written = write_trajectory(path, outcome.trajectory)
            relative = path.relative_to(external_root).as_posix()
            output_paths = [relative]
            output_hashes = {relative: written["sha256"]}
            trajectory_paths[attempt_id] = path
        except TrajectoryContractError as error:
            integrity = "INVALID"
            exclusion = f"trajectory_contract:{error}"
            stored_trajectory_id = None
        eligible = outcome.trajectory.success and integrity == "PASS" and accepted_count < collection_lock["target_accepted_trajectories"]
        if eligible:
            acceptance = "ACCEPTED"
            accepted_count += 1
        else:
            acceptance = "REJECTED"
            if exclusion is None:
                exclusion = "runtime_success_false" if not outcome.trajectory.success else "accepted_target_already_reached"
        existing = ledger.read()
        previous = existing[-1].record_hash if existing else GENESIS_HASH
        attempt = AttemptRecord.build(
            sequence=index, attempt_id=attempt_id, attempt_index=index, collection_seed=seed,
            initial_state_identity=hashlib.sha256(outcome.trajectory.initial_state.tobytes()).hexdigest(),
            collector_checkpoint_hash=policy.checkpoint_hash, runtime_hash=runtime["runtime_hash"],
            controller_hash=controller["controller_hash"], xml_hashes={"constructed_model": outcome.trajectory.model_xml_hash},
            start_timestamp_utc=start, end_timestamp_utc=utc_now(), trajectory_id=stored_trajectory_id,
            trajectory_length=len(outcome.trajectory.actions), success=outcome.trajectory.success,
            success_detector_version=controller["success_detector_source_sha256"],
            termination_reason=outcome.termination_reason, integrity_decision=integrity,
            acceptance_decision=acceptance, exclusion_reason=exclusion,
            output_artifact_paths=output_paths, output_artifact_hashes=output_hashes,
            previous_record_hash=previous,
        )
        ledger.append(attempt)
        runtime_rows.append({"attempt_id": attempt_id, "runtime_hash": runtime["runtime_hash"], "passed": "true"})
        controller_rows.append({"attempt_id": attempt_id, "controller_hash": controller["controller_hash"],
                                "model_xml_hash": outcome.trajectory.model_xml_hash, "passed": "true"})
        if accepted_count == collection_lock["target_accepted_trajectories"]:
            break
    records = ledger.read()
    decision = collection_decision(records, maximum_attempts=collection_lock["maximum_attempts"],
                                   target=collection_lock["target_accepted_trajectories"])
    raw_path = data_dir / "dataset_raw.hdf5"
    raw_manifest = finalize_raw_dataset(records, trajectory_paths, destination=raw_path, lock=collection_lock,
                                        runtime_hash=runtime["runtime_hash"], controller_hash=collector_manifest["controller_hash"],
                                        environment_metadata=environment_metadata)
    accepted_manifest: dict[str, Any]
    if decision["decision"] == "PASS":
        accepted_path = data_dir / "dataset_accepted_200.hdf5"
        finalized = finalize_datasets(records, trajectory_paths, raw_destination=data_dir / "dataset_raw_duplicate_guard.hdf5",
                                      accepted_destination=accepted_path, lock=collection_lock,
                                      runtime_hash=runtime["runtime_hash"], controller_hash=collector_manifest["controller_hash"],
                                      environment_metadata=environment_metadata)
        duplicate_raw = data_dir / "dataset_raw_duplicate_guard.hdf5"
        if sha256_file(duplicate_raw) != raw_manifest["sha256"]:
            raise RuntimeError("independent raw dataset finalization is nondeterministic")
        duplicate_raw.unlink()
        accepted_manifest = {
            "created": True, "relative_path": accepted_path.relative_to(external_root).as_posix(),
            "sha256": finalized["accepted_dataset_sha256"], "trajectory_count": 200,
            "trajectory_ids": finalized["accepted_trajectory_ids"],
            "attempt_ledger_sha256": sha256_file(run_dir / "collection_attempt_ledger.csv"),
            "runtime_hash": runtime["runtime_hash"], "controller_hash": collector_manifest["controller_hash"],
        }
    else:
        accepted_manifest = {"created": False, "relative_path": None, "sha256": None,
                             "trajectory_count": accepted_count,
                             "trajectory_ids": [item.trajectory_id for item in records if item.acceptance_decision == "ACCEPTED"],
                             "attempt_ledger_sha256": sha256_file(run_dir / "collection_attempt_ledger.csv"),
                             "runtime_hash": runtime["runtime_hash"], "controller_hash": collector_manifest["controller_hash"]}
    write_json_artifact(run_dir / "collection_manifest.json", {
        "dataset_name": collection_lock["dataset_name"], "collector_qualification_run": collector_run.name,
        "collector_checkpoint_sha256": policy.checkpoint_hash, "runtime_hash": runtime["runtime_hash"],
        "controller_hash": collector_manifest["controller_hash"], "canary_run_id": identifier,
        "raw_dataset_relative_path": raw_path.relative_to(external_root).as_posix(),
        "raw_dataset_sha256": raw_manifest["sha256"], "authorization_after_qualification": authorization.as_dict(),
    }, record)
    write_json_artifact(run_dir / "successful_attempts.json", {
        "attempts": [item.attempt_id for item in records if item.acceptance_decision == "ACCEPTED"]}, record)
    write_json_artifact(run_dir / "rejected_attempts.json", {
        "attempts": [{"attempt_id": item.attempt_id, "reason": item.exclusion_reason}
                     for item in records if item.acceptance_decision == "REJECTED"]}, record)
    write_csv_artifact(run_dir / "runtime_assertion_log.csv", ["attempt_id", "runtime_hash", "passed"], runtime_rows)
    write_csv_artifact(run_dir / "controller_assertion_log.csv",
                       ["attempt_id", "controller_hash", "model_xml_hash", "passed"], controller_rows)
    write_json_artifact(run_dir / "accepted_dataset_manifest.json", accepted_manifest, record)
    write_json_artifact(run_dir / "collection_summary.json", decision | {
        "scientific_evidence": True, "authorization_transition": "phase1",
        "raw_dataset_sha256": raw_manifest["sha256"], "g0_authorized": False,
        "g1_authorized": False, "training_authorized": False,
    }, record)
    write_hash_ledger(run_dir)
    return {"decision": decision["decision"], "run_id": identifier, "run_directory": str(run_dir),
            "external_data_directory": str(data_dir)}


def run_phase1_repilot(
    collection_run: Path,
    external_root: Path,
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Restart Phase 1 on the accepted same-runtime dataset after collection audit."""
    from hispa.cli.audit_phase1 import LEGACY_HASHES
    from hispa.cli.phase1 import run_real
    from hispa.collection.audit import audit_collection
    from hispa.governance.phase1 import Phase1Config

    _locks(root)
    collection = audit_collection(root, collection_run.resolve(), external_root)
    if collection.get("decision") != "PASS":
        raise RuntimeError("new Phase 1 is forbidden until Route B collection passes")
    authorization = RePilotAuthorizationState.from_file(
        root / "config" / "route_b" / "authorization_state.json"
    ).transition("collector_qualification_pass").transition("collection_pass")
    authorization.require("phase1")
    accepted = json.loads((collection_run / "accepted_dataset_manifest.json").read_text(encoding="utf-8"))
    dataset_path = (external_root / accepted["relative_path"]).resolve(strict=True)
    if sha256_file(dataset_path) != accepted["sha256"] or accepted["sha256"] in LEGACY_HASHES:
        raise RuntimeError("accepted dataset is missing, changed, or reuses a legacy hash")
    previous = os.environ.get("HISPA_DATASET_PATH")
    os.environ["HISPA_DATASET_PATH"] = str(dataset_path)
    try:
        result = run_real(Phase1Config.from_file(root / "configs" / "phase1.yaml"))
    finally:
        if previous is None:
            os.environ.pop("HISPA_DATASET_PATH", None)
        else:
            os.environ["HISPA_DATASET_PATH"] = previous
    if result.get("decision") != "PASS":
        raise RuntimeError("new same-runtime Phase 1 did not pass")
    run_dir = Path(result["run_directory"])
    dataset = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    if dataset.get("sha256") != accepted["sha256"]:
        raise RuntimeError("Phase 1 evidence does not identify the accepted Route B dataset")
    return result | {"collection_run_id": collection_run.name, "authorization": authorization.as_dict()}


def run_parity_repilot(
    collector_run: Path,
    collection_run: Path,
    phase1_run: Path,
    external_root: Path,
    *,
    run_id: str | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Run the v4 same-runtime parity gate before any scientific reference training."""
    from hispa.artifacts.phase1 import validate_run as validate_phase1_run
    from hispa.cli.audit_parity import audit as audit_parity
    from hispa.collection.audit import audit_collection
    from hispa.governance.phase1 import Phase1Config

    locks = _locks(root)
    qualification = audit_collector_qualification(root, collector_run.resolve(), external_root)
    collection = audit_collection(root, collection_run.resolve(), external_root)
    phase1_config = Phase1Config.from_file(root / "configs" / "phase1.yaml")
    phase1 = validate_phase1_run(phase1_run.resolve(), root, phase1_config.raw)
    if [qualification.get("decision"), collection.get("decision"), phase1.get("decision")] != ["PASS"] * 3:
        raise RuntimeError("parity prerequisites did not all pass")
    authorization = RePilotAuthorizationState.from_file(
        root / "config" / "route_b" / "authorization_state.json"
    ).transition("collector_qualification_pass").transition("collection_pass").transition("phase1_pass")
    authorization.require("parity")
    accepted = json.loads((collection_run / "accepted_dataset_manifest.json").read_text(encoding="utf-8"))
    dataset_path = (external_root / accepted["relative_path"]).resolve(strict=True)
    dataset_manifest = json.loads((phase1_run / "dataset_manifest.json").read_text(encoding="utf-8"))
    if sha256_file(dataset_path) != accepted["sha256"] or dataset_manifest.get("sha256") != accepted["sha256"]:
        raise RuntimeError("parity dataset identity differs from collection or Phase 1")
    schema = json.loads((phase1_run / "observation_schema.json").read_text(encoding="utf-8"))
    keys = tuple(schema.get("ordered_keys", ()))
    if schema.get("final_dimension") != 55 or not keys:
        raise RuntimeError("parity requires the new machine-generated 55-D Phase 1 schema")
    split = json.loads((phase1_run / "split_manifest.json").read_text(encoding="utf-8"))
    runtime = attest_runtime(locks["runtime_lock.json"])
    environment_metadata = locked_environment_metadata(locks["runtime_lock.json"], locks["controller_lock.json"])
    adapter = _new_adapter(environment_metadata, keys)
    try:
        controller = attest_controller(adapter, locks["controller_lock.json"])
    finally:
        adapter.close()
    collector_manifest = json.loads((collector_run / "collector_manifest.json").read_text(encoding="utf-8"))
    if runtime["runtime_hash"] != collector_manifest["runtime_hash"]:
        raise RuntimeError("parity runtime differs from collector qualification and collection")
    if controller["controller_hash"] != collector_manifest["controller_hash"]:
        raise RuntimeError("parity controller differs from the qualified collector runtime")
    canary_path = external_root / collector_manifest["canary_relative_path"]
    if sha256_file(canary_path) != collector_manifest["canary_sha256"]:
        raise RuntimeError("parity canary bundle changed")
    canary_values = read_canary_bundle(canary_path, locks["determinism_canary_manifest.json"])
    canary, _ = run_canary(canary_values, locks["determinism_canary_manifest.json"],
                           lambda: _new_adapter(environment_metadata, keys))
    if canary["decision"] != "PASS":
        raise RuntimeError("parity session canary failed")
    metrics = evaluate_same_runtime_parity(
        dataset_path,
        split,
        lambda: _new_adapter(environment_metadata, keys),
        locks["collection_protocol_lock.json"]["parity"],
    )
    identifier, run_dir = create_run_directory(root, "route_b_parity", run_id)
    record = provenance(
        root, run_id=identifier, producer_command="python -m hispa.cli.repilot run-parity",
        protocol_hash=_protocol_hash(root), configuration_hashes=configuration_hashes(root),
        scientific_evidence=True, runtime_hash=runtime["runtime_hash"], dataset_hash=accepted["sha256"],
    )
    write_json_artifact(run_dir / "runtime_attestation.json", runtime, record)
    write_json_artifact(run_dir / "controller_attestation.json", controller, record)
    write_json_artifact(run_dir / "canary_metrics.json", canary, record)
    write_json_artifact(run_dir / "transition_metrics.json", metrics["transition"], record)
    write_json_artifact(run_dir / "self_replay_metrics.json", metrics["self_replay"], record)
    write_json_artifact(run_dir / "full_replay_metrics.json", metrics["full_replay"], record)
    write_json_artifact(run_dir / "success_determinism.json", metrics["success_determinism"], record)
    decision = "PASS" if metrics["passed"] else "FAIL"
    write_json_artifact(run_dir / "parity_decision.json", {
        "decision": decision,
        "g0_authorized": False,
        "g1_authorized": False,
        "training_authorized": False,
        "reference_authorized": decision == "PASS",
        "validation_trajectory_ids": metrics["validation_trajectory_ids"],
        "locked_test_values_accessed": False,
        "authorization_before_parity": authorization.as_dict(),
    }, record)
    write_hash_ledger(run_dir)
    audit_parity(run_dir, root)
    return {"decision": decision, "run_id": identifier, "run_directory": str(run_dir)}


def run_reference_repilot(
    collector_run: Path,
    collection_run: Path,
    phase1_run: Path,
    parity_run: Path,
    external_root: Path,
    *,
    run_id: str | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Train and qualify the distinct scientific BC-RNN only after parity PASS."""
    from hispa.cli.audit_parity import audit as audit_parity
    from hispa.cli.audit_phase1 import audit as audit_phase1
    from hispa.cli.phase2 import _checkpoint_candidates, _trajectory_validation_records
    from hispa.collection.audit import audit_collection
    locks = _locks(root)
    reference_lock = load_locked_json(root, "reference_lock.json")
    qualification = audit_collector_qualification(root, collector_run.resolve(), external_root)
    collection = audit_collection(root, collection_run.resolve(), external_root)
    phase1 = audit_phase1(phase1_run.resolve(), root=root)
    parity = audit_parity(parity_run.resolve(), root)
    if [qualification.get("decision"), collection.get("decision"), phase1.get("decision"), parity.get("decision")] != ["PASS"] * 4:
        raise RuntimeError("scientific reference prerequisites did not all pass")
    authorization = RePilotAuthorizationState.from_file(
        root / "config" / "route_b" / "authorization_state.json"
    ).transition("collector_qualification_pass").transition("collection_pass").transition("phase1_pass").transition("parity_pass")
    authorization.require("reference")
    accepted = json.loads((collection_run / "accepted_dataset_manifest.json").read_text(encoding="utf-8"))
    dataset_path = (external_root / accepted["relative_path"]).resolve(strict=True)
    if sha256_file(dataset_path) != accepted["sha256"]:
        raise RuntimeError("scientific reference dataset changed")
    runtime = attest_runtime(locks["runtime_lock.json"])
    parity_runtime = json.loads((parity_run / "runtime_attestation.json").read_text(encoding="utf-8"))
    if parity_runtime.get("runtime_hash") != runtime["runtime_hash"]:
        raise RuntimeError("reference runtime differs from parity")
    schema = json.loads((phase1_run / "observation_schema.json").read_text(encoding="utf-8"))
    keys = tuple(schema.get("ordered_keys", ()))
    if schema.get("final_dimension") != 55 or not keys:
        raise RuntimeError("scientific reference requires the generated 55-D schema")
    split = json.loads((phase1_run / "split_manifest.json").read_text(encoding="utf-8"))
    identifier, run_dir = create_run_directory(root, "route_b_reference", run_id)
    work = external_root / "route_b_reference" / identifier
    if work.exists():
        raise RuntimeError(f"refusing to overwrite external reference run: {work}")
    work.mkdir(parents=True)
    training_view = work / "training_view.hdf5"
    view_manifest = create_training_view(dataset_path, training_view, split)
    generated = generate_upstream_bc_rnn_config(work / "generated_recipe", training_view.parent)
    recipe_dir = work / "frozen_recipe"
    training_root = work / "training"
    overrides = {
        "train.data": str(training_view),
        "train.hdf5_filter_key": "train",
        "train.hdf5_validation_filter_key": "valid",
        "train.output_dir": str(training_root),
        "train.seed": int(reference_lock["training_seed"]),
        "observation.modalities.obs.low_dim": list(keys),
        "experiment.save.enabled": True,
        "experiment.rollout.enabled": False,
    }
    write_frozen_recipe(recipe_dir, generated, overrides, reference_lock["allowed_overrides"])
    frozen_config = recipe_dir / "frozen_bc_rnn_config.json"
    training_result = subprocess.run(training_command(frozen_config), text=True, capture_output=True)
    training_log = work / "reference_training.log"
    atomic_text_write(training_log, training_result.stdout + "\n" + training_result.stderr)
    if training_result.returncode or "run failed with error" in training_result.stdout:
        raise RuntimeError("pinned scientific BC-RNN training failed")
    candidates, per_trajectory = _trajectory_validation_records(_checkpoint_candidates(training_root))
    selected = select_checkpoint(candidates)
    checkpoint = run_dir / "reference_policy.pth"
    validate_checkpoint(Path(selected["checkpoint"]), int(reference_lock["maximum_checkpoint_bytes"]))
    _copy_once(Path(selected["checkpoint"]), checkpoint)
    checkpoint_manifest = validate_checkpoint(checkpoint, int(reference_lock["maximum_checkpoint_bytes"]))
    environment_metadata = locked_environment_metadata(locks["runtime_lock.json"], locks["controller_lock.json"])
    collector_manifest = json.loads((collector_run / "collector_manifest.json").read_text(encoding="utf-8"))
    canary_path = external_root / collector_manifest["canary_relative_path"]
    canary_values = read_canary_bundle(canary_path, locks["determinism_canary_manifest.json"])
    canary, _ = run_canary(canary_values, locks["determinism_canary_manifest.json"],
                           lambda: _new_adapter(environment_metadata, keys))
    if canary["decision"] != "PASS":
        raise RuntimeError("reference session canary failed")
    seeds = role_seeds(locks["seed_namespace_manifest.json"], reference_lock["paired_state_seed_role"])
    private_states, public_states = _initial_states(environment_metadata, keys, seeds)
    private_path = work / "paired_reference_states.json"
    atomic_text_write(private_path, json.dumps(
        [{**item, "state": item["state"].tolist()} for item in private_states],
        sort_keys=True, separators=(",", ":"),
    ))
    frozen_payload = json.loads(frozen_config.read_text(encoding="utf-8"))
    horizon = frozen_payload.get("experiment", {}).get("rollout", {}).get("horizon")
    if not isinstance(horizon, int) or horizon <= 0:
        raise RuntimeError("reference recipe has no positive evaluation horizon")
    reference_metrics, repetitions = evaluate_reference_policy(
        checkpoint, private_states, lambda: _new_adapter(environment_metadata, keys),
        horizon=horizon, repeat_count=int(reference_lock["repeat_count"]), reference_lock=reference_lock,
    )
    for name in ("upstream_bc_rnn_config.json", "bc_rnn_override_patch.json", "frozen_bc_rnn_config.json",
                 "reference_recipe_manifest.json"):
        _copy_once(recipe_dir / name, run_dir / name)
    record = provenance(
        root, run_id=identifier, producer_command="python -m hispa.cli.repilot run-reference",
        protocol_hash=_protocol_hash(root), configuration_hashes=configuration_hashes(root),
        scientific_evidence=True, runtime_hash=runtime["runtime_hash"], dataset_hash=accepted["sha256"],
    )
    write_json_artifact(run_dir / "runtime_attestation.json", runtime, record)
    write_json_artifact(run_dir / "canary_metrics.json", canary, record)
    write_json_artifact(run_dir / "training_view_manifest.json", view_manifest | {
        "relative_path": training_view.relative_to(external_root).as_posix(),
    }, record)
    write_json_artifact(run_dir / "reference_training_curves.json", {
        "checkpoint_candidates": candidates,
        "per_trajectory_validation_losses": per_trajectory,
        "selection": selected,
        "selection_policy": reference_lock["checkpoint_selection"],
        "training_log_relative_path": training_log.relative_to(external_root).as_posix(),
        "training_log_sha256": sha256_file(training_log),
    }, record)
    write_json_artifact(run_dir / "checkpoint_manifest.json", checkpoint_manifest | {
        "selection_epoch": selected["epoch"],
        "selection_validation_loss": selected["trajectory_validation_loss"],
        "collector_checkpoint_sha256": collector_manifest["checkpoint_sha256"],
        "identity_separate_from_collector": checkpoint_manifest["sha256"] != collector_manifest["checkpoint_sha256"],
    }, record)
    write_json_artifact(run_dir / "paired_state_manifest.json", {
        "seed_role": reference_lock["paired_state_seed_role"],
        "states": public_states,
        "private_state_relative_path": private_path.relative_to(external_root).as_posix(),
        "private_state_sha256": sha256_file(private_path),
        "independent_of_dataset_test_trajectories": True,
    }, record)
    write_json_artifact(run_dir / "reference_qualification.json", reference_metrics | {
        "repetitions": repetitions,
    }, record)
    identities_separate = checkpoint_manifest["sha256"] != collector_manifest["checkpoint_sha256"]
    decision = "PASS" if reference_metrics["passed"] and identities_separate else "FAIL"
    write_json_artifact(run_dir / "reference_decision.json", {
        "decision": decision,
        "g0_authorized": False,
        "g1_authorized": False,
        "training_authorized": False,
        "collector_and_reference_separate": identities_separate,
        "authorization_before_reference": authorization.as_dict(),
    }, record)
    write_hash_ledger(run_dir)
    from hispa.cli.audit_reference import audit as audit_reference
    audit_reference(run_dir, root, external_root)
    return {"decision": decision, "run_id": identifier, "run_directory": str(run_dir),
            "checkpoint_sha256": checkpoint_manifest["sha256"]}


def finalize_g0_repilot(
    collector_run: Path,
    collection_run: Path,
    phase1_run: Path,
    parity_run: Path,
    reference_run: Path,
    external_root: Path,
    *,
    run_id: str | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Persist the independent G0 conjunction; PASS authorizes only G1."""
    from hispa.artifacts.repilot import audit_hash_ledger
    from hispa.cli.audit_g0 import audit as audit_g0

    result = audit_g0(
        collector_run=collector_run.resolve(), collection_run=collection_run.resolve(),
        external_data_root=external_root.resolve(), phase1_run=phase1_run.resolve(),
        parity_run=parity_run.resolve(), reference_run=reference_run.resolve(), root=root,
    )
    identifier, run_dir = create_run_directory(root, "route_b_g0", run_id)
    accepted = json.loads((collection_run / "accepted_dataset_manifest.json").read_text(encoding="utf-8"))
    runtime = json.loads((reference_run / "runtime_attestation.json").read_text(encoding="utf-8"))
    record = provenance(
        root, run_id=identifier, producer_command="python -m hispa.cli.repilot finalize-g0",
        protocol_hash=_protocol_hash(root), configuration_hashes=configuration_hashes(root),
        scientific_evidence=True, runtime_hash=runtime["runtime_hash"], dataset_hash=accepted["sha256"],
    )
    write_json_artifact(run_dir / "g0_decision.json", result, record)
    write_json_artifact(run_dir / "authorization_state.json", result["authorization"], record)
    atomic_text_write(
        run_dir / "g0_report.md",
        "# Route B Re-Pilot G0 Audit\n\n"
        f"Decision: **{result['decision']}**\n\n"
        "The historical G0 failure remains immutable. A PASS here authorizes G1 recurrence fidelity only; "
        "scientific model training, history, attacks, and locked-test access remain unauthorized.\n",
    )
    write_hash_ledger(run_dir)
    audit_hash_ledger(run_dir)
    stored = json.loads((run_dir / "g0_decision.json").read_text(encoding="utf-8"))
    if stored.get("decision") != result["decision"] or stored.get("authorization") != result["authorization"]:
        raise RuntimeError("persisted G0 decision differs from the independent audit")
    return {"decision": result["decision"], "run_id": identifier, "run_directory": str(run_dir),
            "authorization": result["authorization"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    close = sub.add_parser("close-pilot")
    close.add_argument("--run-id", default="20260819T043023Z")
    qualify = sub.add_parser("qualify-collector")
    qualify.add_argument("--checkpoint", type=Path, required=True)
    qualify.add_argument("--training-provenance", type=Path, required=True)
    qualify.add_argument("--external-data-root", type=Path)
    qualify.add_argument("--run-id")
    collect = sub.add_parser("collect")
    collect.add_argument("--collector-run", type=Path, required=True)
    collect.add_argument("--external-data-root", type=Path)
    collect.add_argument("--run-id")
    phase1 = sub.add_parser("run-phase1")
    phase1.add_argument("--collection-run", type=Path, required=True)
    phase1.add_argument("--external-data-root", type=Path)
    parity = sub.add_parser("run-parity")
    parity.add_argument("--collector-run", type=Path, required=True)
    parity.add_argument("--collection-run", type=Path, required=True)
    parity.add_argument("--phase1-run", type=Path, required=True)
    parity.add_argument("--external-data-root", type=Path)
    parity.add_argument("--run-id")
    reference = sub.add_parser("run-reference")
    reference.add_argument("--collector-run", type=Path, required=True)
    reference.add_argument("--collection-run", type=Path, required=True)
    reference.add_argument("--phase1-run", type=Path, required=True)
    reference.add_argument("--parity-run", type=Path, required=True)
    reference.add_argument("--external-data-root", type=Path)
    reference.add_argument("--run-id")
    g0 = sub.add_parser("finalize-g0")
    g0.add_argument("--collector-run", type=Path, required=True)
    g0.add_argument("--collection-run", type=Path, required=True)
    g0.add_argument("--phase1-run", type=Path, required=True)
    g0.add_argument("--parity-run", type=Path, required=True)
    g0.add_argument("--reference-run", type=Path, required=True)
    g0.add_argument("--external-data-root", type=Path)
    g0.add_argument("--run-id")
    args = parser.parse_args(argv)
    try:
        if args.command == "close-pilot":
            result: dict[str, Any] = {"decision": "PASS", "directory": str(create_pilot_closure(ROOT, args.run_id))}
        elif args.command == "qualify-collector":
            result = qualify_collector_run(args.checkpoint, args.training_provenance,
                                           _external_root(args.external_data_root), run_id=args.run_id)
        elif args.command == "collect":
            result = collect_dataset_run(args.collector_run, _external_root(args.external_data_root), run_id=args.run_id)
        elif args.command == "run-phase1":
            result = run_phase1_repilot(args.collection_run, _external_root(args.external_data_root))
        elif args.command == "run-parity":
            result = run_parity_repilot(args.collector_run, args.collection_run, args.phase1_run,
                                        _external_root(args.external_data_root), run_id=args.run_id)
        elif args.command == "run-reference":
            result = run_reference_repilot(args.collector_run, args.collection_run, args.phase1_run,
                                           args.parity_run, _external_root(args.external_data_root), run_id=args.run_id)
        else:
            result = finalize_g0_repilot(args.collector_run, args.collection_run, args.phase1_run,
                                         args.parity_run, args.reference_run,
                                         _external_root(args.external_data_root), run_id=args.run_id)
    except Exception as error:
        print(f"INVALID: {error}")
        return 1
    emit_cli_result(result)
    return 0 if result.get("decision") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

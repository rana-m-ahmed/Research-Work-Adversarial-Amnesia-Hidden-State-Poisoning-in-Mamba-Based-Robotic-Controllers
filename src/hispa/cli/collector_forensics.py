"""Fail-closed Route B collector forensic commands."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.cli.result import emit_cli_result
from hispa.forensics.adjudication import REQUIRED_HYPOTHESES, adjudicate, adjudicate_revision
from hispa.forensics.delivery import push_forensic_run
from hispa.forensics.firewall import (
    ForensicError, ForensicRun, audit_hash_ledger, atomic_gzip_text, atomic_text, write_forensic_json,
)
from hispa.forensics.hybrid import (
    action_target_support, assess_recorded_model_xml_restore, classify_candidate_mismatch, legacy_transition_mismatch, observation_shift_rows, reconstruct_selection_from_log,
    recompute_checkpoint_validation_loss, selection_curve_from_log,
)
from hispa.forensics.inference import first_divergence, run_fixed_sequence, stateless_repeat
from hispa.forensics.inventory import DIAGNOSTIC_POLICY_HASHES, EXPECTED_BUNDLE_HASHES, write_bootstrap_inventory
from hispa.forensics.mitigation import mitigation_matrix
from hispa.forensics.policy import (
    InstrumentedRobomimicPolicy, action_path_graph, recurrent_lifecycle, static_collector_audit,
)
from hispa.forensics.rng import RNGSnapshot, runtime_determinism_identity
from hispa.forensics.simulator import closed_loop_replay, fixed_action_replay, restoration_inventory
from hispa.forensics.telemetry import TimestepRecord, TimestepRecorder, mapping_hash, write_flat_csv
from hispa.forensics.validator import ActionReason


ROOT = Path(__file__).resolve().parents[3]

# These are identities from the immutable, historically failed v4
# qualification.  Recovery is intentionally admissible only when it recreates
# the exact bytes, never merely equivalent-looking inputs.
EXPECTED_V4_QUALIFICATION_STATES_SHA256 = "3e5d7813f537200cc753e8f346cae91fd5a7e2f53b8cfcb5654817b51b25181f"
EXPECTED_V4_CANARY_SHA256 = "7fb96b9011524909a3b56266d87028c8ba3564efef61715155031fc992ac188f"


def _forensic_runtime_comparison(historical: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """Describe, rather than hide, whole-environment drift after lock attestation.

    ``attest_runtime`` has already rejected drift in every locked runtime field.
    The historical runtime hash additionally contains Kaggle's complete ambient
    package inventory, which Kaggle is free to change without altering the
    simulator stack.  That broader difference is disqualifying for scientific
    parity, but may be recorded for non-scientific diagnosis when exact output
    byte hashes independently succeed.
    """
    historical_capture = historical.get("complete_runtime_capture")
    current_capture = current.get("complete_runtime_capture")
    if not isinstance(historical_capture, dict) or not isinstance(current_capture, dict):
        raise ForensicError("immutable or current runtime capture is malformed")
    historical_packages = {
        canonical_json_hash(item): item for item in historical_capture.get("packages", []) if isinstance(item, dict)
    }
    current_packages = {
        canonical_json_hash(item): item for item in current_capture.get("packages", []) if isinstance(item, dict)
    }
    exact = current.get("runtime_hash") == historical.get("runtime_hash")
    return {
        "scientific_evidence": False,
        "historical_runtime_hash": historical.get("runtime_hash"),
        "current_runtime_hash": current.get("runtime_hash"),
        "historical_complete_capture_hash": canonical_json_hash(historical_capture),
        "current_complete_capture_hash": canonical_json_hash(current_capture),
        "classification": (
            "EXACT_FULL_RUNTIME_MATCH" if exact
            else "LOCKED_RUNTIME_ATTESTED_WITH_AMBIENT_CAPTURE_DRIFT"
        ),
        "scientific_parity_claim_permitted": False,
        "ambient_package_records_added": len(set(current_packages) - set(historical_packages)),
        "ambient_package_records_removed": len(set(historical_packages) - set(current_packages)),
        "ambient_package_records_shared": len(set(historical_packages) & set(current_packages)),
        "locked_runtime_checks": "passed by attest_runtime before this comparison",
    }


def _attest_locked_runtime(root: Path, run: ForensicRun, adapter: Any | None = None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Attest locked simulator identity and preserve any ambient Kaggle drift."""
    from hispa.collection.runtime_guard import attest_controller, attest_runtime
    from hispa.governance.repilot import load_locked_json

    locked_manifest = json.loads(
        (root / "artifacts/collector_qualification/20260819T182222Z/collector_manifest.json").read_text(encoding="utf-8")
    )
    runtime = attest_runtime(load_locked_json(root, "runtime_lock.json"))
    historical_runtime = json.loads(
        (root / "artifacts/collector_qualification/20260819T182222Z/runtime_attestation.json").read_text(encoding="utf-8")
    )
    comparison = _forensic_runtime_comparison(historical_runtime, runtime)
    controller = None
    if adapter is not None:
        controller = attest_controller(adapter, load_locked_json(root, "controller_lock.json"))
        if controller.get("controller_hash") != locked_manifest.get("controller_hash"):
            raise ForensicError("forensic controller differs from the immutable v4 executed controller")
    directory = run.subdirectory("runtime")
    write_forensic_json(directory / "runtime_attestation.json",
                        {"scientific_evidence": False, **runtime, "historical_v4_comparison": comparison}, run.directory)
    if controller is not None:
        write_forensic_json(directory / "controller_attestation.json",
                            {"scientific_evidence": False, **controller}, run.directory)
    return runtime, controller


def _write_static_outputs(directory: Path, bundle: Path, run_directory: Path,
                          *, loaded_policy: InstrumentedRobomimicPolicy | None = None) -> dict[str, Any]:
    """Write the canonical F1 static package into an existing forensic run."""
    audit = static_collector_audit(bundle)
    if loaded_policy is not None:
        audit["loaded_checkpoint_class"] = loaded_policy.algo.__class__.__name__
        audit["findings"]["actual_collector_is_bc_rnn_gmm"] = {
            "status": "CONFIRMED", "value": True,
            "evidence": ["hash-verified checkpoint dynamically loaded in the pinned runtime"],
        }
    write_forensic_json(directory / "static_collector_audit.json", audit, run_directory)
    write_forensic_json(directory / "action_path_graph.json", action_path_graph(), run_directory)
    write_forensic_json(directory / "normalisation_path.json", {
        "scientific_evidence": False, "observation_normalisation": False, "action_normalisation": False,
        "post_network_arm_transform": "identity", "gripper_transform": "sign; zero rejected",
    }, run_directory)
    write_forensic_json(directory / "distribution_semantics.json", audit["gmm"] | {
        "scientific_evidence": False, "production_inference": "MixtureSameFamily.sample",
        "component_means_bounded": True, "complete_samples_bounded": False,
    }, run_directory)
    write_forensic_json(directory / "recurrent_lifecycle.json", recurrent_lifecycle(), run_directory)
    write_forensic_json(directory / "validator_taxonomy_results.json", {
        "scientific_evidence": False, "synthetic_fixture": False,
        "taxonomy": [reason.value for reason in ActionReason],
        "boundary_contract": "arm dimensions inclusive [-1,1]; finite nonzero gripper converted by sign",
        "evidence_source": "validator implementation and separately retained unit-test results; no fixture vectors embedded",
    }, run_directory)
    loaded = audit["loaded_checkpoint_class"]
    atomic_text(directory / "actual_policy_class.txt",
                f"Expected from frozen config and pinned factory: BC_RNN_GMM\nDynamic loaded checkpoint class: {loaded}\n")
    atomic_text(directory / "policy_network_summary.txt",
                "RNNGMMActorNetwork: LSTM, 2 layers, hidden 400, horizon 10, closed-loop, 5 GMM modes.\n")
    atomic_text(directory / "static_audit_report.md",
                "# Static collector audit\n\nThis is non-scientific forensic analysis and does not modify the v4 FAIL.\n\n"
                "The hash-verified frozen configuration and exact pinned Robomimic factory map to BC_RNN_GMM. "
                "Pinned inference samples a categorical Gaussian mixture even in low-noise evaluation; only "
                "component means are tanh-bounded.\n")
    return audit


def _bundle_file_hashes(bundle: Path) -> dict[str, str]:
    """Read the four-file bundle without following links or trusting paths."""
    names = set(EXPECTED_BUNDLE_HASHES)
    if bundle.is_dir() and not bundle.is_symlink():
        files = {path.name: path for path in bundle.iterdir() if path.is_file() and not path.is_symlink()}
        if set(files) != names:
            raise ForensicError("collector bundle directory is not the exact four-file bundle")
        return {name: sha256_file(path) for name, path in files.items()}
    if not bundle.is_file() or bundle.suffix.lower() != ".zip":
        raise ForensicError("collector bundle must be the exact directory or zip")
    try:
        with zipfile.ZipFile(bundle) as archive:
            entries = [item for item in archive.infolist() if not item.is_dir()]
            archive_names = [Path(item.filename).name for item in entries]
            if set(archive_names) != names or len(archive_names) != len(set(archive_names)):
                raise ForensicError("collector zip does not contain the exact four-file bundle")
            hashes: dict[str, str] = {}
            import hashlib
            for item in entries:
                digest = hashlib.sha256()
                with archive.open(item) as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(block)
                hashes[Path(item.filename).name] = digest.hexdigest()
            return hashes
    except zipfile.BadZipFile as error:
        raise ForensicError("collector bundle zip is unreadable") from error


def _forensic_bundle_identity(bundle: Path, *, allow_policy_compatible: bool) -> dict[str, Any]:
    """Classify an input without allowing a new training bundle to rewrite v4 history."""
    hashes = _bundle_file_hashes(bundle)
    mismatches = {
        name: {"expected_sha256": expected, "actual_sha256": hashes[name]}
        for name, expected in EXPECTED_BUNDLE_HASHES.items() if hashes[name] != expected
    }
    if not mismatches:
        return {
            "classification": "HISTORICAL_EXACT",
            "historical_v4_substitution": False,
            "policy_and_config_byte_identical": True,
            "file_hashes": hashes,
            "mismatches": {},
        }
    policy_compatible = all(hashes[name] == expected for name, expected in DIAGNOSTIC_POLICY_HASHES.items())
    training_only_mismatches = set(mismatches).isdisjoint(DIAGNOSTIC_POLICY_HASHES)
    if allow_policy_compatible and policy_compatible and training_only_mismatches:
        return {
            "classification": "POLICY_CONFIG_COMPATIBLE_DIAGNOSTIC_ONLY",
            "historical_v4_substitution": True,
            "policy_and_config_byte_identical": True,
            "permitted_scope": ["recover-v4-inputs", "F01 inference diagnostics", "F02 simulator diagnostics"],
            "prohibited_scope": ["historical training provenance", "historical F03 loss reconstruction", "v4 PASS", "authorization"],
            "file_hashes": hashes,
            "mismatches": mismatches,
        }
    raise ForensicError(
        "collector bundle is neither the exact historical bundle nor a byte-compatible policy/config diagnostic bundle"
    )


def _materialize_bundle(bundle: Path, destination: Path, *, allow_policy_compatible: bool = False) -> Path:
    _forensic_bundle_identity(bundle, allow_policy_compatible=allow_policy_compatible)
    if bundle.is_dir():
        source_files = {path.name: path for path in bundle.iterdir() if path.is_file()}
        if set(source_files) != set(EXPECTED_BUNDLE_HASHES):
            raise ForensicError("collector bundle directory is not the exact four-file bundle")
        for name, source in source_files.items():
            shutil.copyfile(source, destination / name)
        return destination
    if bundle.suffix.lower() != ".zip" or not bundle.is_file():
        raise ForensicError("collector bundle must be the exact directory or zip")
    with zipfile.ZipFile(bundle) as archive:
        entries = [item for item in archive.infolist() if not item.is_dir()]
        names = [Path(item.filename).name for item in entries]
        if set(names) != set(EXPECTED_BUNDLE_HASHES) or len(names) != len(set(names)):
            raise ForensicError("collector zip does not contain the exact four-file bundle")
        for item in entries:
            name = Path(item.filename).name
            target = destination / name
            with archive.open(item) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    return destination


def _load_private_states(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or len(payload) != 50:
        raise ForensicError("private qualification state file must contain the exact 50 exposed v4 states")
    for index, item in enumerate(payload):
        if item.get("index") != index or not isinstance(item.get("model_xml"), str):
            raise ForensicError("private qualification states are malformed or reordered")
    return payload


def serialize_private_qualification_states(states: list[dict[str, Any]]) -> str:
    """Return the original v4 private-state serialization, byte-for-byte.

    This deliberately matches the historical writer in ``qualify_collector_run``:
    sorted compact JSON, no newline, and only the ndarray converted to a list.
    """
    payload = [{**item, "state": np.asarray(item["state"]).tolist()} for item in states]
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def recover_v4_diagnostic_inputs(root: Path, bundle: Path, run_id: str | None) -> dict[str, Any]:
    """Recreate only the two lost private diagnostic inputs under exact locks.

    This command never invokes the collector, does no rollouts, and cannot create
    a scientific qualification. Both resulting byte hashes must equal the
    historical manifest; any difference is a hard stop rather than a new run.
    """
    run = ForensicRun.create(root, run_id, "python -m hispa.cli.collector_forensics recover-v4-inputs")
    directory = run.subdirectory("recovered_v4_inputs")
    from hispa.cli.repilot import _capture_canary, _initial_states
    from hispa.collection.collector import RobomimicBCRNNCollector
    from hispa.collection.determinism_canary import write_canary_bundle
    from hispa.collection.runtime_guard import locked_environment_metadata
    from hispa.environment.phase2 import RobosuiteAdapter
    from hispa.governance.repilot import load_locked_json, role_seeds

    runtime_lock = load_locked_json(root, "runtime_lock.json")
    controller_lock = load_locked_json(root, "controller_lock.json")
    seed_lock = load_locked_json(root, "seed_namespace_manifest.json")
    canary_spec = load_locked_json(root, "determinism_canary_manifest.json")
    metadata = locked_environment_metadata(runtime_lock, controller_lock)
    with tempfile.TemporaryDirectory(prefix="hispa-forensic-recovery-bundle-") as temporary:
        identity = _forensic_bundle_identity(bundle, allow_policy_compatible=True)
        bundle_dir = _materialize_bundle(bundle, Path(temporary), allow_policy_compatible=True)
        # Loading the pinned checkpoint is used solely to obtain its
        # machine-generated observation order.  ``action`` is never invoked.
        collector = RobomimicBCRNNCollector(bundle_dir / "collector_policy.pth")
        if collector.observation_dimension != 55:
            raise ForensicError("recovery checkpoint does not expose the locked 55-dimensional loader")
        keys = collector.observation_keys
        probe = RobosuiteAdapter.build(metadata, observation_keys=keys)
        try:
            _attest_locked_runtime(root, run, probe)
        finally:
            probe.close()
        seeds = role_seeds(seed_lock, "collector_qualification")
        private_states, public_states = _initial_states(metadata, keys, seeds)
        states_path = directory / "qualification_states.json"
        atomic_text(states_path, serialize_private_qualification_states(private_states))
        states_hash = sha256_file(states_path)
        if states_hash != EXPECTED_V4_QUALIFICATION_STATES_SHA256:
            raise ForensicError(
                "recovered qualification states do not byte-match the immutable v4 input: "
                f"expected {EXPECTED_V4_QUALIFICATION_STATES_SHA256}, found {states_hash}"
            )
        canary_path = directory / "determinism_canary.hdf5"
        canary = write_canary_bundle(canary_path, _capture_canary(metadata, keys, private_states, canary_spec), canary_spec)
        canary_hash = str(canary["sha256"])
        if canary_hash != EXPECTED_V4_CANARY_SHA256:
            raise ForensicError(
                "recovered determinism canary does not byte-match the immutable v4 input: "
                f"expected {EXPECTED_V4_CANARY_SHA256}, found {canary_hash}"
            )
    write_forensic_json(directory / "recovery_manifest.json", {
        "scientific_evidence": False,
        "synthetic_fixture": False,
        "recovery_kind": "EXACT_HASH_RECOVERY_OF_LOST_V4_DIAGNOSTIC_INPUTS",
        "qualification_states_sha256": states_hash,
        "determinism_canary_sha256": canary_hash,
        "expected_qualification_states_sha256": EXPECTED_V4_QUALIFICATION_STATES_SHA256,
        "expected_determinism_canary_sha256": EXPECTED_V4_CANARY_SHA256,
        "state_count": len(private_states),
        "state_hashes": [item["state_hash"] for item in public_states],
        "observation_keys": list(keys),
        "observation_dimension": collector.observation_dimension,
        "policy_actions_or_rollouts_executed": False,
        "git_delivery_prohibited": True,
        "historical_v4_decision_changed": False,
        "collector_bundle_identity": identity,
    }, run.directory)
    run.finalize("COMPLETE")
    return {"status": "COMPLETE", "scientific_evidence": False, "run_id": run.run_id,
            "run_directory": str(run.directory), "recovered_inputs_directory": str(directory),
            "qualification_states_sha256": states_hash, "determinism_canary_sha256": canary_hash,
            "git_delivery_prohibited": True}


def bootstrap(root: Path, destination: Path, collector_bundle: Path | None,
              external_artifacts: dict[str, Path] | None = None) -> dict[str, Any]:
    values = write_bootstrap_inventory(root, destination, collector_bundle, external_artifacts)
    missing = values["missing_primary_artifacts"]["items"]
    critical = [item for item in missing if item.get("critical") is True]
    if critical:
        raise ForensicError(f"critical forensic preflight inputs failed: {[item['name'] for item in critical]}")
    return {"status": "COMPLETE_WITH_BLOCKERS" if missing else "COMPLETE", "scientific_evidence": False,
            "destination": str(destination), "missing_count": len(missing)}


def static_audit(root: Path, bundle: Path, run_id: str | None) -> dict[str, Any]:
    run = ForensicRun.create(root, run_id, "python -m hispa.cli.collector_forensics static-audit")
    directory = run.subdirectory("static_audit")
    identity = _forensic_bundle_identity(bundle, allow_policy_compatible=True)
    _write_static_outputs(directory, bundle, run.directory)
    write_forensic_json(directory / "collector_bundle_identity.json", {
        "scientific_evidence": False, **identity,
    }, run.directory)
    run.finalize("COMPLETE", ["dynamic loaded checkpoint attestation requires Kaggle"])
    return {"status": "COMPLETE", "scientific_evidence": False, "run_id": run.run_id,
            "run_directory": str(run.directory)}


def inference_forensics(root: Path, bundle: Path, private_states: Path, run_id: str | None) -> dict[str, Any]:
    run = ForensicRun.create(root, run_id, "python -m hispa.cli.collector_forensics inference-forensics")
    states = _load_private_states(private_states)
    with tempfile.TemporaryDirectory(prefix="hispa-forensic-bundle-") as temporary:
        identity = _forensic_bundle_identity(bundle, allow_policy_compatible=True)
        bundle_dir = _materialize_bundle(bundle, Path(temporary), allow_policy_compatible=True)
        checkpoint = bundle_dir / "collector_policy.pth"
        policy = InstrumentedRobomimicPolicy(checkpoint)
        _write_static_outputs(run.subdirectory("static_audit"), bundle, run.directory, loaded_policy=policy)
        write_forensic_json(run.subdirectory("static_audit") / "collector_bundle_identity.json", {
            "scientific_evidence": False, **identity,
        }, run.directory)
        from hispa.collection.runtime_guard import locked_environment_metadata
        from hispa.environment.phase2 import RobosuiteAdapter
        from hispa.governance.repilot import load_locked_json

        metadata = locked_environment_metadata(load_locked_json(root, "runtime_lock.json"),
                                               load_locked_json(root, "controller_lock.json"))
        adapter = RobosuiteAdapter.build(metadata, observation_keys=policy.observation_keys)
        try:
            _attest_locked_runtime(root, run, adapter)
            item = states[0]
            observation = adapter.restore(np.asarray(item["state"], dtype=np.float64), item["model_xml"])
        finally:
            adapter.close()
        snapshot = RNGSnapshot.capture()
        stateless = {
            "production_unrestored": stateless_repeat(
                lambda: policy, observation, mode="production", repetitions=10, restore_rng=False,
            ),
            "production_restored": stateless_repeat(
                lambda: policy, observation, mode="production", repetitions=10, restore_rng=True,
            ),
            "highest_probability_component_mean": stateless_repeat(
                lambda: policy, observation, mode="highest_probability_component_mean",
                repetitions=10, restore_rng=False,
            ),
        }
        snapshot.restore()
        traces: dict[str, list[dict[str, Any]]] = {}
        for name, restore_rng in (("production_restored_a", True), ("production_restored_b", True),
                                  ("production_unrestored_a", False), ("production_unrestored_b", False)):
            policy.reset()
            if restore_rng:
                snapshot.restore()
            traces[name] = run_fixed_sequence(policy, [observation] * 10, mode="production")
        policy.reset(); snapshot.restore()
        traces["highest_probability_component_mean"] = run_fixed_sequence(
            policy, [observation] * 10, mode="highest_probability_component_mean"
        )
        policy.reset(); snapshot.restore()
        traces["fixed_component_fixed_zero_noise"] = run_fixed_sequence(
            policy, [observation] * 10, mode="fixed_component_fixed_zero_noise"
        )
        import torch

        cpu_policy = InstrumentedRobomimicPolicy(checkpoint, device=torch.device("cpu"))
        snapshot.restore()
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        cpu_snapshot = RNGSnapshot.capture()
        for suffix in ("a", "b"):
            traces[f"cpu_deterministic_{suffix}"] = run_fixed_sequence(
                cpu_policy, [observation] * 10, mode="production", restore_rng=cpu_snapshot,
            )
        if not torch.cuda.is_available():
            raise ForensicError("F01 CPU/GPU determinism ladder requires a real Kaggle GPU runtime")
        gpu_policy = InstrumentedRobomimicPolicy(checkpoint, device=torch.device("cuda:0"))
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        traces["gpu_default"] = run_fixed_sequence(
            gpu_policy, [observation] * 10, mode="production", restore_rng=snapshot,
        )
        snapshot.restore()
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        gpu_snapshot = RNGSnapshot.capture()
        for suffix in ("a", "b"):
            traces[f"gpu_deterministic_{suffix}"] = run_fixed_sequence(
                gpu_policy, [observation] * 10, mode="production", restore_rng=gpu_snapshot,
            )
        snapshot.restore()
        restored = first_divergence(traces["production_restored_a"], traces["production_restored_b"])
        unrestored = first_divergence(traces["production_unrestored_a"], traces["production_unrestored_b"])
        cpu_repeat = first_divergence(traces["cpu_deterministic_a"], traces["cpu_deterministic_b"])
        gpu_repeat = first_divergence(traces["gpu_deterministic_a"], traces["gpu_deterministic_b"])
        cpu_gpu = first_divergence(traces["cpu_deterministic_a"], traces["gpu_deterministic_a"])
        directory = run.subdirectory("inference")
        rows = [{"condition": condition, **row} for condition, values in traces.items() for row in values]
        write_flat_csv(directory / "inference_repeat_metrics.csv", rows)
        write_flat_csv(directory / "recurrent_trace_metrics.csv", rows)
        rng_report = {
            "scientific_evidence": False, "snapshot": snapshot.as_serializable(False),
            "restored_first_divergence": restored, "unrestored_first_divergence": unrestored,
        }
        write_forensic_json(directory / "rng_reproducibility.json", rng_report, run.directory)
        write_forensic_json(directory / "rng_determinism_report.json", rng_report, run.directory)
        write_forensic_json(directory / "cpu_gpu_determinism.json", {
            "scientific_evidence": False, "runtime": runtime_determinism_identity(),
            "cpu_gpu_ladder_status": "COMPLETE",
            "cpu_repeat_first_divergence": cpu_repeat,
            "gpu_repeat_first_divergence": gpu_repeat,
            "cpu_vs_gpu_first_divergence": cpu_gpu,
            "warning": "cross-device numerical differences are classified, not mislabeled as sampling",
        }, run.directory)
        write_forensic_json(directory / "first_inference_divergence.json", {
            "scientific_evidence": False, "restored_rng": restored, "unrestored_rng": unrestored,
        }, run.directory)
        write_forensic_json(directory / "stateless_inference_metrics.json",
                            {"scientific_evidence": False, "conditions": stateless}, run.directory)
        telemetry = TimestepRecorder(run.subdirectory("telemetry"))
        policy.reset(); snapshot.restore()
        runtime_identity = runtime_determinism_identity()
        repository_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True, check=True
        ).stdout.strip()
        state_hash = str(states[0]["state_hash"]); xml_hash = str(states[0]["xml_hash"])
        configuration_hash = sha256_file(bundle_dir / "frozen_bc_rnn_config.json")
        tracked_manifest = json.loads((root / "artifacts/collector_qualification/20260819T182222Z/collector_manifest.json").read_text(encoding="utf-8"))
        for timestep in range(10):
            payload = policy.step(observation, "production")
            raw_action = np.asarray(payload["network_action"], dtype=np.float64)
            final_action = np.asarray(payload["final_action"], dtype=np.float64)
            validation = telemetry.assessment(raw_action, "state_000", 0, timestep)
            raw_refs = {key: telemetry.arrays.put(observation[key]) for key in policy.observation_keys}
            raw_vector = np.concatenate([np.asarray(observation[key]).reshape(-1) for key in policy.observation_keys])
            transformed_mapping = payload["prepared_observation"]
            transformed_vector = np.concatenate([np.asarray(transformed_mapping[key]).reshape(-1)
                                                 for key in policy.observation_keys])
            if raw_vector.size != 55 or transformed_vector.size != 55:
                raise ForensicError("instrumented observation path is not the frozen 55-dimensional contract")
            distribution = payload["distribution"]
            distribution_refs = {
                key: telemetry.arrays.put(distribution[key])
                for key in ("logits", "probabilities", "means", "scales")
            } | {
                "class": distribution["class"], "selected_component": distribution["selected_component"],
                "use_tanh": distribution["use_tanh"], "low_noise_eval": distribution["low_noise_eval"],
                "dtype": str(np.asarray(distribution["means"]).dtype),
                "device": str(policy.algo.device),
            }
            recurrent = {
                "rnn_counter": payload["rnn_counter"],
                "pre_hidden": telemetry.arrays.put(payload["pre_hidden"]),
                "post_hidden": telemetry.arrays.put(payload["post_hidden"]),
                "pre_cell": telemetry.arrays.put(payload["pre_cell"]) if payload["pre_cell"] is not None else None,
                "post_cell": telemetry.arrays.put(payload["post_cell"]) if payload["post_cell"] is not None else None,
                "pre_hidden_hash": payload["pre_hidden_hash"], "post_hidden_hash": payload["post_hidden_hash"],
                "pre_cell_hash": payload["pre_cell_hash"], "post_cell_hash": payload["post_cell_hash"],
                "hidden_norm": float(np.linalg.norm(payload["post_hidden"])),
                "cell_norm": float(np.linalg.norm(payload["post_cell"])) if payload["post_cell"] is not None else None,
            }
            telemetry.append(TimestepRecord(
                forensic_run_id=run.run_id, condition_id="original_production_inference",
                state_id="state_000", state_hash=state_hash, xml_hash=xml_hash,
                repetition=0, timestep=timestep, checkpoint_hash=policy.checkpoint_hash,
                configuration_hash=configuration_hash,
                runtime_hash=str(tracked_manifest["runtime_hash"]),
                controller_hash=str(tracked_manifest["controller_hash"]),
                repository_commit=repository_commit, notebook_identity="KAGGLE_F01_STATIC_AND_INFERENCE_FORENSICS",
                ordered_observation_keys=list(policy.observation_keys),
                raw_observation_hash=mapping_hash(observation),
                transformed_observation_hash=mapping_hash(transformed_mapping),
                observation_dtype=str(raw_vector.dtype), observation_device=str(policy.algo.device),
                observation_finite=bool(np.isfinite(raw_vector).all() and np.isfinite(transformed_vector).all()),
                observation={
                    "raw_key_arrays": raw_refs,
                    "raw_concatenated_vector": telemetry.arrays.put(raw_vector),
                    "transformed_vector": telemetry.arrays.put(transformed_vector),
                    "raw_finite_mask": telemetry.arrays.put(np.isfinite(raw_vector)),
                    "transformed_finite_mask": telemetry.arrays.put(np.isfinite(transformed_vector)),
                },
                action_pipeline={
                    "network_action": telemetry.arrays.put(raw_action),
                    "sampled_action": telemetry.arrays.put(raw_action),
                    "pre_unnormalisation_action": telemetry.arrays.put(raw_action),
                    "post_unnormalisation_action": telemetry.arrays.put(raw_action),
                    "action_unnormalisation_active": False,
                    "raw_gripper_output": (
                        float(raw_action[6]) if raw_action.shape == (7,) and np.isfinite(raw_action[6]) else None
                    ),
                    "post_gripper_transform_action": telemetry.arrays.put(final_action),
                    "final_pre_validator_vector": telemetry.arrays.put(raw_action),
                    "action_sent_to_environment": None,
                },
                validation=validation, recurrent=recurrent,
                rng=payload["rng_runtime"] | runtime_identity | {
                    "numpy_generator_states": [],
                    "numpy_generator_coverage": "no independent Generator is used by the loaded policy path",
                },
                simulator={"pre_step_state_hash": state_hash, "post_step_state_hash": None,
                           "policy_removed": False, "environment_stepped": False},
                distribution=distribution_refs,
            ))
        atomic_text(directory / "inference_forensic_report.md",
                    "# Inference forensic report\n\nNon-scientific diagnostic output. Review the first-divergence JSON and "
                    "recurrent trace before simulator isolation.\n")
    run.finalize("COMPLETE")
    return {"status": "COMPLETE", "scientific_evidence": False, "run_id": run.run_id,
            "run_directory": str(run.directory)}


def hybrid_audit(root: Path, legacy: Path, derived: Path, training_log: Path, schema: Path,
                 collector_bundle: Path, run_id: str | None) -> dict[str, Any]:
    run = ForensicRun.create(root, run_id, "python -m hispa.cli.collector_forensics hybrid-audit")
    schema_payload = json.loads(schema.read_text(encoding="utf-8"))
    keys = schema_payload.get("ordered_keys")
    if not isinstance(keys, list) or len(keys) != 11:
        raise ForensicError("hybrid audit requires the machine-generated 11-family schema")
    directory = run.subdirectory("hybrid_dataset")
    shifts = observation_shift_rows(legacy, derived, keys)
    write_flat_csv(directory / "hybrid_observation_shift.csv", shifts)
    from hispa.collection.runtime_guard import locked_environment_metadata
    from hispa.environment.phase2 import RobosuiteAdapter
    from hispa.governance.repilot import load_locked_json

    metadata = locked_environment_metadata(load_locked_json(root, "runtime_lock.json"),
                                           load_locked_json(root, "controller_lock.json"))
    probe = RobosuiteAdapter.build(metadata, observation_keys=tuple(keys))
    try:
        _attest_locked_runtime(root, run, probe)
    finally:
        probe.close()
    transition_rows, transition_summary = legacy_transition_mismatch(
        legacy, lambda: RobosuiteAdapter.build(metadata, observation_keys=tuple(keys)), repetitions=3,
    )
    write_flat_csv(directory / "legacy_transition_mismatch.csv", transition_rows)
    write_forensic_json(directory / "legacy_transition_mismatch_summary.json", transition_summary, run.directory)
    write_forensic_json(directory / "action_target_support.json", action_target_support(derived), run.directory)
    write_forensic_json(directory / "action_multimodality_report.json", {
        "scientific_evidence": False, "status": "REQUIRES_CONDITIONAL_DENSITY_ANALYSIS",
        "warning": "target histograms alone do not establish conditional multimodality",
    }, run.directory)
    loss = reconstruct_selection_from_log(training_log)
    validation = run.subdirectory("validation_loss")
    write_flat_csv(validation / "checkpoint_selection_curve.csv", selection_curve_from_log(training_log))
    with tempfile.TemporaryDirectory(prefix="hispa-forensic-loss-") as temporary:
        materialized = _materialize_bundle(collector_bundle, Path(temporary))
        loss_rows, dynamic_loss = recompute_checkpoint_validation_loss(
            materialized / "collector_policy.pth", derived,
        )
    write_flat_csv(validation / "validation_loss_per_trajectory.csv", loss_rows)
    write_forensic_json(validation / "validation_loss_reconstruction.json", {
        "scientific_evidence": False, "retained_log_reconstruction": loss,
        "dynamic_checkpoint_recomputation": dynamic_loss,
    }, run.directory)
    atomic_text(directory / "hybrid_dataset_audit.md",
                "# Hybrid dataset audit\n\nThis audit compares observation reconstruction, target support, and every "
                "usable legacy transition against three same-runtime replay replicas. It imposes no invented "
                "transition tolerance. The retained selection log is reconstructed separately from dynamic loss recomputation.\n")
    run.finalize("COMPLETE")
    return {"status": "COMPLETE", "scientific_evidence": False, "run_id": run.run_id,
            "run_directory": str(run.directory)}


def candidate_hybrid_audit(root: Path, legacy: Path, derived: Path, bootstrap_manifest: Path,
                           collector_bundle: Path, run_id: str | None) -> dict[str, Any]:
    """Run candidate F03 without substituting the cohort for historical v4 evidence."""
    from hispa.collection.runtime_guard import locked_environment_metadata
    from hispa.environment.phase2 import RobosuiteAdapter
    from hispa.forensics.candidate import (
        assert_validation_rows, candidate_split, gmm_validation_diagnostics, validate_candidate_inputs,
    )
    from hispa.governance.repilot import load_locked_json

    run = ForensicRun.create(root, run_id, "python -m hispa.cli.collector_forensics candidate-hybrid-audit")
    with tempfile.TemporaryDirectory(prefix="hispa-candidate-f03-") as temporary:
        bundle = _materialize_bundle(
            collector_bundle, Path(temporary), allow_policy_compatible=True,
        )
        lock, paths = validate_candidate_inputs(
            root, checkpoint=bundle / "collector_policy.pth",
            frozen_config=bundle / "frozen_bc_rnn_config.json",
            training_log=bundle / "collector_training.log",
            training_provenance=bundle / "collector_training_provenance.json",
            derived_hdf5=derived, bootstrap_manifest=bootstrap_manifest, legacy_hdf5=legacy,
        )
        split = candidate_split(paths["bootstrap_manifest"])
        print("FORENSIC_PROGRESS stage=candidate_inputs_and_split_validated", flush=True)
        manifest_payload = json.loads(paths["bootstrap_manifest"].read_text(encoding="utf-8"))
        keys = manifest_payload.get("machine_generated_observation_keys")
        if not isinstance(keys, list) or len(keys) != 11 or len(set(keys)) != 11:
            raise ForensicError("candidate F03 requires the machine-generated 11-family observation contract")
        directory = run.subdirectory("candidate_hybrid")
        write_forensic_json(directory / "input_lock_attestation.json", {
            "schema_version": "route-b-candidate-input-attestation/v1", "scientific_evidence": False,
            "cohort_id": lock["cohort_id"], "locked_hashes": {key: value for key, value in lock.items() if key.endswith("_sha256")},
            "historical_v4_substitution": False, "locked_test_values_accessed": False,
            "train_trajectory_count": len(split["train"]), "validation_trajectory_count": len(split["validation"]),
        }, run.directory)
        shifts = observation_shift_rows(paths["legacy_hdf5"], paths["derived_hdf5"], keys, split["train"])
        write_flat_csv(directory / "descriptive_training_observation_shift.csv", shifts)
        write_forensic_json(directory / "action_target_support.json",
                            action_target_support(paths["derived_hdf5"], split["train"]), run.directory)
        print("FORENSIC_PROGRESS stage=training_only_support_analysis_complete", flush=True)
        metadata = locked_environment_metadata(load_locked_json(root, "runtime_lock.json"),
                                               load_locked_json(root, "controller_lock.json"))
        # Model XML is structural metadata.  Scan exactly the thirty locked
        # validation IDs before constructing replay replicas so a missing
        # legacy asset is reported up front, never after partial evidence.
        import h5py
        validation_models: list[str] = []
        with h5py.File(paths["legacy_hdf5"], "r") as handle:
            data = handle.get("data")
            if not isinstance(data, h5py.Group):
                raise ForensicError("candidate legacy HDF5 has no /data group")
            for trajectory_id in split["validation"]:
                if trajectory_id not in data:
                    raise ForensicError(f"candidate legacy HDF5 lacks validation trajectory {trajectory_id}")
                model = data[trajectory_id].attrs.get("model_file")
                if isinstance(model, bytes):
                    model = model.decode("utf-8")
                if not isinstance(model, str) or not model:
                    raise ForensicError(f"candidate legacy HDF5 has no model XML for {trajectory_id}")
                validation_models.append(model)
        probe = RobosuiteAdapter.build(
            metadata, observation_keys=tuple(keys), enable_legacy_panda_xml_assets=True,
        )
        try:
            _attest_locked_runtime(root, run, probe)
            if probe.legacy_asset_compatibility is None:
                raise ForensicError("candidate F03 did not provision the locked legacy Panda XML asset layer")
            compatibility = probe.preflight_recorded_model_xml_assets(validation_models)
            write_forensic_json(directory / "legacy_recorded_model_asset_compatibility.json",
                                {"scientific_evidence": False, **compatibility,
                                 "trajectory_ids": list(split["validation"]),
                                 "locked_test_values_accessed": False}, run.directory)
            print("FORENSIC_PROGRESS stage=recorded_model_xml_assets_preflight_validated", flush=True)
        finally:
            probe.close()
        adapter_factory = lambda: RobosuiteAdapter.build(
                metadata, observation_keys=tuple(keys), enable_legacy_panda_xml_assets=True,
            )
        restore_assessment = assess_recorded_model_xml_restore(
            paths["legacy_hdf5"], adapter_factory, trajectory_ids=split["validation"],
        )
        write_forensic_json(directory / "recorded_model_xml_restore_assessment.json", restore_assessment, run.directory)
        if not restore_assessment["assessment_passed"]:
            raise ForensicError("candidate F03 recorded model XML has mixed or unknown restore incompatibilities")
        print("FORENSIC_PROGRESS stage=recorded_model_xml_restore_mode_validated", flush=True)
        transition_rows, transition_summary = legacy_transition_mismatch(
            paths["legacy_hdf5"], adapter_factory,
            repetitions=int(lock["same_runtime_replicas"]), trajectory_ids=split["validation"],
            recorded_model_xml_mode=str(restore_assessment["transition_restore_mode"]),
        )
        assert_validation_rows(transition_rows, split["validation"])
        mismatch = classify_candidate_mismatch(
            transition_summary, minimum_transitions=int(lock["minimum_transition_count"]),
        )
        write_flat_csv(directory / "validation_transition_mismatch.csv", transition_rows)
        write_forensic_json(directory / "validation_transition_summary.json",
                            transition_summary | {"candidate_classification": mismatch,
                                                  "recorded_model_xml_restore_assessment": {
                                                      "transition_restore_mode": restore_assessment["transition_restore_mode"],
                                                      "assessment_passed": restore_assessment["assessment_passed"],
                                                  }}, run.directory)
        print("FORENSIC_PROGRESS stage=three_replica_validation_transitions_complete", flush=True)
        validation = run.subdirectory("candidate_validation_loss")
        loss_rows, loss = recompute_checkpoint_validation_loss(
            paths["checkpoint"], paths["derived_hdf5"], epoch=int(lock["selected_epoch"]),
            expected_value=float(lock["retained_validation_loss"]),
        )
        assert_validation_rows(loss_rows, split["validation"])
        write_flat_csv(validation / "validation_loss_per_trajectory.csv", loss_rows)
        ordered_losses = sorted((float(row["loss"]) for row in loss_rows), reverse=True)
        total_loss = sum(ordered_losses)
        concentration = {
            "top_1_fraction": ordered_losses[0] / total_loss if total_loss else None,
            "top_5_fraction": sum(ordered_losses[:5]) / total_loss if total_loss else None,
            "maximum_to_median_ratio": ordered_losses[0] / max(float(np.median(ordered_losses)), np.finfo(float).tiny),
        }
        write_forensic_json(validation / "dynamic_loss_reconstruction.json",
                            loss | {"loss_concentration": concentration}, run.directory)
        print("FORENSIC_PROGRESS stage=dynamic_validation_loss_reconstructed", flush=True)
        gmm_rows, gmm_summary = gmm_validation_diagnostics(
            paths["checkpoint"], paths["derived_hdf5"], split["validation"],
        )
        write_flat_csv(validation / "gmm_validation_diagnostics.csv", gmm_rows)
        write_forensic_json(validation / "gmm_validation_summary.json", gmm_summary, run.directory)
        print("FORENSIC_PROGRESS stage=gmm_diagnostics_complete", flush=True)
        decision = {
            "schema_version": "route-b-candidate-f03-decision/v1", "scientific_evidence": False,
            "cohort_id": lock["cohort_id"], "hybrid_mismatch": mismatch["classification"],
            "loss_reconstruction": "PASS" if loss["reconstruction_passed"] else "MISMATCH",
            "candidate_valid": (mismatch["classification"] in {"SMALL", "SUBSTANTIAL"}
                                and loss["reconstruction_passed"]),
            "recorded_model_xml_transition_restore_mode": restore_assessment["transition_restore_mode"],
            "recorded_model_xml_parity_claim_permitted": restore_assessment["transition_restore_mode"] == "RECORDED_XML",
            "observation_shift_used_for_route_decision": False, "locked_test_values_accessed": False,
            "historical_v4_modified": False, "authorizes_collection": False,
        }
        write_forensic_json(directory / "candidate_f03_decision.json", decision, run.directory)
    run.finalize("COMPLETE")
    return {"status": "COMPLETE",
            "scientific_evidence": False, "run_id": run.run_id,
            "hybrid_mismatch": decision["hybrid_mismatch"], "loss_reconstruction": decision["loss_reconstruction"],
            "run_directory": str(run.directory)}


def simulator_forensics(root: Path, canary_bundle: Path, collector_bundle: Path,
                        private_states: Path, run_id: str | None) -> dict[str, Any]:
    run = ForensicRun.create(root, run_id, "python -m hispa.cli.collector_forensics simulator-forensics")
    from hispa.collection.determinism_canary import read_canary_bundle
    from hispa.collection.runtime_guard import locked_environment_metadata
    from hispa.environment.phase2 import RobosuiteAdapter
    from hispa.governance.repilot import load_locked_json

    spec = load_locked_json(root, "determinism_canary_manifest.json")
    transitions = read_canary_bundle(canary_bundle, spec)
    metadata = locked_environment_metadata(load_locked_json(root, "runtime_lock.json"),
                                           load_locked_json(root, "controller_lock.json"))
    identity = _forensic_bundle_identity(collector_bundle, allow_policy_compatible=True)
    audit = static_collector_audit(collector_bundle)
    with tempfile.TemporaryDirectory(prefix="hispa-forensic-config-") as temporary:
        bundle_dir = _materialize_bundle(collector_bundle, Path(temporary), allow_policy_compatible=True)
        frozen = json.loads((bundle_dir / "frozen_bc_rnn_config.json").read_text(encoding="utf-8"))
    keys = tuple(frozen["observation"]["modalities"]["obs"]["low_dim"])
    if audit["class_from_pinned_factory"] != "BC_RNN_GMM" or len(keys) != 11:
        raise ForensicError("simulator forensics requires the hash-verified machine-generated collector key set")
    factory = lambda: RobosuiteAdapter.build(metadata, observation_keys=keys)
    probe = factory()
    try:
        _attest_locked_runtime(root, run, probe)
    finally:
        probe.close()
    rows: list[dict[str, Any]] = []
    divergences = []
    for transition in transitions:
        replay_rows, summary = fixed_action_replay(
            factory, transition.state, transition.model_xml, [transition.action], repetitions=3
        )
        rows.extend([{"canary_id": transition.canary_id, "category": transition.category, **row}
                     for row in replay_rows])
        if not summary["identical"]:
            divergences.append({"canary_id": transition.canary_id, **summary})
    directory = run.subdirectory("simulator")
    write_forensic_json(directory / "collector_bundle_identity.json", {
        "scientific_evidence": False, **identity,
    }, run.directory)
    write_flat_csv(directory / "simulator_replay_metrics.csv", rows)
    write_flat_csv(directory / "fixed_action_first_divergence.csv",
                   divergences or [{"status": "NO_FIXED_ACTION_DIVERGENCE", "scientific_evidence": False}])
    states = _load_private_states(private_states)
    with tempfile.TemporaryDirectory(prefix="hispa-forensic-simulator-policy-") as temporary:
        materialized = _materialize_bundle(collector_bundle, Path(temporary), allow_policy_compatible=True)
        closed_rows, closed_divergences, closed_summary = closed_loop_replay(
            factory,
            lambda: InstrumentedRobomimicPolicy(materialized / "collector_policy.pth"),
            states, horizon=400, repetitions=2,
        )
    write_flat_csv(directory / "closed_loop_trace_metrics.csv", closed_rows)
    write_flat_csv(directory / "closed_loop_first_divergence.csv", closed_divergences)
    write_forensic_json(directory / "closed_loop_summary.json", closed_summary, run.directory)
    write_forensic_json(directory / "restored_state_inventory.json", restoration_inventory({
        "qpos": True, "qvel": True, "model_xml": True,
    }), run.directory)
    atomic_text(directory / "simulator_determinism_report.md",
                "# Simulator determinism report\n\nFixed-action replay is separated from policy inference. "
                "Warm-start, controller, interpolator, robot-cache, and reset-RNG restoration remain unresolved "
                "unless captured by a later runtime-specific hook. The v4 run did not retain its initial Torch/CUDA "
                "RNG state, so these new stochastic closed-loop traces diagnose mechanisms but are not represented "
                "as bit-exact reproductions of the original action traces.\n")
    run.finalize("COMPLETE")
    return {"status": "COMPLETE", "scientific_evidence": False, "run_id": run.run_id,
            "run_directory": str(run.directory), "divergent_canaries": len(divergences),
            "closed_loop_divergent_states": closed_summary["divergent_state_count"]}


def prepare_mitigations(root: Path, run_id: str | None) -> dict[str, Any]:
    run = ForensicRun.create(root, run_id, "python -m hispa.cli.collector_forensics mitigation-ablations")
    directory = run.subdirectory("mitigation_ablations")
    rows = mitigation_matrix()
    write_flat_csv(directory / "mitigation_ablation_matrix.csv", rows)
    write_forensic_json(directory / "mitigation_contract.json", {
        "scientific_evidence": False, "modifies_v4_decision": False, "authorizes_collection": False,
        "execution_authorized": False,
        "reason": "root-cause adjudication and explicit non-scientific Kaggle execution are prerequisites",
    }, run.directory)
    run.finalize("BLOCKED", ["root-cause evidence incomplete; ablation execution is not yet causally justified"])
    return {"status": "BLOCKED", "scientific_evidence": False, "run_id": run.run_id,
            "run_directory": str(run.directory)}


def causal_ablations(root: Path, collector_bundle: Path, private_states: Path,
                     run_id: str | None) -> dict[str, Any]:
    """Execute candidate F04 against the exact checkpoint and exposed v4 states."""
    from hispa.collection.runtime_guard import locked_environment_metadata
    from hispa.environment.phase2 import RobosuiteAdapter
    from hispa.forensics.causal import run_causal_ablations
    from hispa.governance.repilot import load_locked_json

    run = ForensicRun.create(root, run_id, "python -m hispa.cli.collector_forensics causal-ablations")
    if sha256_file(private_states) != EXPECTED_V4_QUALIFICATION_STATES_SHA256:
        raise ForensicError("F04 private states differ from the exposed v4 diagnostic state set")
    states = _load_private_states(private_states)
    identity = _forensic_bundle_identity(collector_bundle, allow_policy_compatible=True)
    with tempfile.TemporaryDirectory(prefix="hispa-f04-bundle-") as temporary:
        materialized = _materialize_bundle(collector_bundle, Path(temporary), allow_policy_compatible=True)
        frozen = json.loads((materialized / "frozen_bc_rnn_config.json").read_text(encoding="utf-8"))
        keys = tuple(frozen["observation"]["modalities"]["obs"]["low_dim"])
        if len(keys) != 11 or len(set(keys)) != 11:
            raise ForensicError("F04 checkpoint configuration does not expose the generated 11-family schema")
        metadata = locked_environment_metadata(load_locked_json(root, "runtime_lock.json"),
                                               load_locked_json(root, "controller_lock.json"))
        probe = RobosuiteAdapter.build(metadata, observation_keys=keys)
        try:
            _attest_locked_runtime(root, run, probe)
        finally:
            probe.close()
        rows, snapshots, result = run_causal_ablations(
            lambda: RobosuiteAdapter.build(metadata, observation_keys=keys),
            lambda: InstrumentedRobomimicPolicy(materialized / "collector_policy.pth"),
            states, horizon=400, repetitions=2,
            progress=lambda message: print(f"FORENSIC_PROGRESS {message}", flush=True),
        )
    directory = run.subdirectory("causal_ablations")
    write_forensic_json(directory / "collector_bundle_identity.json", {"scientific_evidence": False, **identity},
                        run.directory)
    for condition in sorted({str(row["condition"]) for row in rows}):
        selected = [row for row in rows if row["condition"] == condition]
        atomic_gzip_text(directory / f"{condition}.jsonl.gz", "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for row in selected
        ))
    atomic_gzip_text(directory / "restorable_rng_snapshots.jsonl.gz", "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for row in snapshots
    ))
    write_flat_csv(directory / "condition_summary.csv", result["conditions"])
    write_forensic_json(directory / "causal_conclusions.json", result["conclusions"], run.directory)
    atomic_text(directory / "F04_REPORT.md",
                "# Candidate F04 causal ablations\n\nThese are non-scientific exact-checkpoint diagnostics. "
                "The clipping condition is retained only as an offline counterfactual and is never stepped. "
                "The immutable v4 decision and every authorization remain unchanged.\n")
    run.finalize("COMPLETE")
    return {"status": "COMPLETE", "scientific_evidence": False, "run_id": run.run_id,
            "run_directory": str(run.directory), **result["conclusions"]}


def adjudicate_run(root: Path, hypothesis_file: Path, run_id: str | None) -> dict[str, Any]:
    payload = json.loads(hypothesis_file.read_text(encoding="utf-8"))
    hypotheses = payload.get("hypotheses")
    if not isinstance(hypotheses, dict):
        raise ForensicError("adjudication input has no hypothesis map")
    result = adjudicate(hypotheses, hybrid_mismatch=payload.get("hybrid_mismatch", "UNRESOLVED"),
                        scripted_expert_feasible=payload.get("scripted_expert_feasible"),
                        causal_statement=payload.get("causal_statement"))
    run = ForensicRun.create(root, run_id, "python -m hispa.cli.collector_forensics adjudicate")
    directory = run.subdirectory("reports")
    write_forensic_json(directory / "root_cause_adjudication.json", result, run.directory)
    write_forensic_json(directory / "collector_selection_decision.json", result, run.directory)
    atomic_text(directory / "root_cause_adjudication.md",
                "# Root-cause adjudication\n\n"
                f"Root cause resolved: **{result['root_cause_resolved']}**\n\n"
                f"Collector selection: **{result['collector_selection']}**\n\n"
                "This non-scientific decision does not authorize a new protocol or collection.\n")
    atomic_text(directory / "collector_selection_decision.md",
                "# Collector selection decision\n\n"
                f"Selection: **{result['collector_selection']}**\n\n{result['rationale']}\n")
    status = "COMPLETE" if result["root_cause_resolved"] else "BLOCKED"
    run.finalize(status, [] if status == "COMPLETE" else ["root cause remains unresolved"])
    return {"status": status, "scientific_evidence": False, "run_id": run.run_id,
            "run_directory": str(run.directory), "collector_selection": result["collector_selection"]}


def adjudicate_revision_run(root: Path, f01_run: Path, f02_run: Path, f03_run: Path,
                            f04_run: Path, run_id: str | None) -> dict[str, Any]:
    """Validate four immutable ledgers and issue a non-authorizing revised adjudication."""
    for path in (f01_run, f02_run, f03_run, f04_run):
        audit_hash_ledger(path)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("status") != "COMPLETE" or manifest.get("scientific_evidence") is not False:
            raise ForensicError(f"forensic prerequisite is not a complete non-scientific run: {path.name}")

    def load(path: Path, relative: str) -> dict[str, Any]:
        target = path / relative
        if not target.is_file():
            raise ForensicError(f"forensic prerequisite lacks {relative}")
        value = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ForensicError(f"forensic prerequisite {relative} is malformed")
        return value

    f01_rng = load(f01_run, "inference/rng_reproducibility.json")
    f01_distribution = load(f01_run, "static_audit/distribution_semantics.json")
    f02_summary = load(f02_run, "simulator/closed_loop_summary.json")
    fixed_text = (f02_run / "simulator/fixed_action_first_divergence.csv").read_text(encoding="utf-8")
    f03 = load(f03_run, "candidate_hybrid/candidate_f03_decision.json")
    f04 = load(f04_run, "causal_ablations/causal_conclusions.json")
    result = adjudicate_revision(
        f01={"rng": f01_rng, "distribution_semantics": f01_distribution.get("production_inference")},
        f02={"fixed_action_replay_identical": "NO_FIXED_ACTION_DIVERGENCE" in fixed_text,
             "closed_loop_divergent_states": f02_summary.get("divergent_state_count")},
        f03=f03, f04=f04,
    )
    run = ForensicRun.create(root, run_id, "python -m hispa.cli.collector_forensics adjudicate-revision")
    directory = run.subdirectory("adjudication_revision")
    write_forensic_json(directory / "evidence_run_bindings.json", {
        "schema_version": "collector-adjudication-revision-bindings/v1", "scientific_evidence": False,
        "f01_run_id": f01_run.name, "f02_run_id": f02_run.name,
        "candidate_f03_run_id": f03_run.name, "f04_run_id": f04_run.name,
        "ledgers_validated": True,
    }, run.directory)
    write_forensic_json(directory / "root_cause_adjudication_revision.json", result, run.directory)
    atomic_text(directory / "F05_REVISED_REPORT.md",
                "# Revised F05 adjudication\n\nThis adjudication separates historical direct evidence, exact-checkpoint "
                "replication, candidate-cohort replication, static source evidence, and unresolved claims. "
                "It does not repair historical training provenance, modify v4, or authorize training or collection.\n")
    status = "COMPLETE"
    run.finalize(status, () if result["root_cause_resolved"] and result["candidate_f03_valid"]
                 else ("causal or candidate evidence remains unresolved; no prospective route authorized",))
    return {"status": status, "scientific_evidence": False, "run_id": run.run_id,
            "root_cause_resolved": result["root_cause_resolved"],
            "prospective_collector_route": result["prospective_collector_route"],
            "run_directory": str(run.directory)}


def audit_run(path: Path) -> dict[str, Any]:
    audit_hash_ledger(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("scientific_evidence") is not False or manifest.get("original_run_immutable") is not True:
        raise ForensicError("forensic manifest violates namespace separation")
    return {"status": "VALID", "scientific_evidence": False, "run_id": manifest["forensic_run_id"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("bootstrap"); p.add_argument("--destination", type=Path); p.add_argument("--collector-bundle", type=Path)
    p.add_argument("--private-states", type=Path); p.add_argument("--canary-bundle", type=Path)
    p.add_argument("--derived-hdf5", type=Path); p.add_argument("--legacy-hdf5", type=Path)
    p.add_argument("--bootstrap-manifest", type=Path)
    p = sub.add_parser("recover-v4-inputs"); p.add_argument("--collector-bundle", type=Path, required=True); p.add_argument("--run-id")
    p = sub.add_parser("static-audit"); p.add_argument("--collector-bundle", type=Path, required=True); p.add_argument("--run-id")
    p = sub.add_parser("inference-forensics"); p.add_argument("--collector-bundle", type=Path, required=True); p.add_argument("--private-states", type=Path, required=True); p.add_argument("--run-id")
    p = sub.add_parser("simulator-forensics"); p.add_argument("--canary-bundle", type=Path, required=True); p.add_argument("--collector-bundle", type=Path, required=True); p.add_argument("--private-states", type=Path, required=True); p.add_argument("--run-id")
    p = sub.add_parser("hybrid-audit"); p.add_argument("--legacy-hdf5", type=Path, required=True); p.add_argument("--derived-hdf5", type=Path, required=True); p.add_argument("--training-log", type=Path, required=True); p.add_argument("--schema", type=Path, required=True); p.add_argument("--collector-bundle", type=Path, required=True); p.add_argument("--run-id")
    p = sub.add_parser("candidate-hybrid-audit"); p.add_argument("--legacy-hdf5", type=Path, required=True); p.add_argument("--derived-hdf5", type=Path, required=True); p.add_argument("--bootstrap-manifest", type=Path, required=True); p.add_argument("--collector-bundle", type=Path, required=True); p.add_argument("--run-id")
    p = sub.add_parser("mitigation-ablations"); p.add_argument("--run-id")
    p = sub.add_parser("causal-ablations"); p.add_argument("--collector-bundle", type=Path, required=True); p.add_argument("--private-states", type=Path, required=True); p.add_argument("--run-id")
    p = sub.add_parser("adjudicate"); p.add_argument("--hypotheses", type=Path, required=True); p.add_argument("--run-id")
    p = sub.add_parser("adjudicate-revision"); p.add_argument("--f01-run", type=Path, required=True); p.add_argument("--f02-run", type=Path, required=True); p.add_argument("--f03-run", type=Path, required=True); p.add_argument("--f04-run", type=Path, required=True); p.add_argument("--run-id")
    p = sub.add_parser("audit-run"); p.add_argument("run_directory", type=Path)
    p = sub.add_parser("push-run"); p.add_argument("run_directory", type=Path); p.add_argument("--repository-url", required=True); p.add_argument("--base-commit", required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        if args.command == "bootstrap":
            external = {
                name: path for name, path in {
                    "private qualification states and XML": args.private_states,
                    "determinism canary bundle": args.canary_bundle,
                    "collector_training_derived.hdf5": args.derived_hdf5,
                    "original legacy HDF5": args.legacy_hdf5,
                    "bootstrap_training_manifest.json": args.bootstrap_manifest,
                }.items() if path is not None
            }
            result = bootstrap(root, args.destination or root / "diagnostics/collector_forensics/bootstrap",
                               args.collector_bundle, external)
        elif args.command == "recover-v4-inputs": result = recover_v4_diagnostic_inputs(root, args.collector_bundle, args.run_id)
        elif args.command == "static-audit": result = static_audit(root, args.collector_bundle, args.run_id)
        elif args.command == "inference-forensics": result = inference_forensics(root, args.collector_bundle, args.private_states, args.run_id)
        elif args.command == "simulator-forensics": result = simulator_forensics(root, args.canary_bundle, args.collector_bundle, args.private_states, args.run_id)
        elif args.command == "hybrid-audit": result = hybrid_audit(root, args.legacy_hdf5, args.derived_hdf5, args.training_log, args.schema, args.collector_bundle, args.run_id)
        elif args.command == "candidate-hybrid-audit": result = candidate_hybrid_audit(root, args.legacy_hdf5, args.derived_hdf5, args.bootstrap_manifest, args.collector_bundle, args.run_id)
        elif args.command == "mitigation-ablations": result = prepare_mitigations(root, args.run_id)
        elif args.command == "causal-ablations": result = causal_ablations(root, args.collector_bundle, args.private_states, args.run_id)
        elif args.command == "adjudicate": result = adjudicate_run(root, args.hypotheses, args.run_id)
        elif args.command == "adjudicate-revision": result = adjudicate_revision_run(root, args.f01_run, args.f02_run, args.f03_run, args.f04_run, args.run_id)
        elif args.command == "audit-run": result = audit_run(args.run_directory)
        else:
            commit = push_forensic_run(root, args.run_directory, repository_url=args.repository_url, base_commit=args.base_commit)
            result = {"status": "DELIVERED", "scientific_evidence": False, "commit": commit}
    except Exception as error:
        print(f"INVALID: {error}")
        return 1
    result = {"decision": f"FORENSIC_{result['status']}", **result}
    emit_cli_result(result)
    return 0 if result.get("status") in {"COMPLETE", "VALID", "DELIVERED", "COMPLETE_WITH_BLOCKERS"} else 2


if __name__ == "__main__":
    raise SystemExit(main())

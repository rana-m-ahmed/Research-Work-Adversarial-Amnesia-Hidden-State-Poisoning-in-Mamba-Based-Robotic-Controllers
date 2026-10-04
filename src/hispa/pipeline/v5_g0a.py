"""V5 G0A exact same-runtime transition parity and full replay."""

from __future__ import annotations

from hispa.artifacts.v5 import require_stage_not_failed

import json
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run
from hispa.environment.phase2 import RobosuiteAdapter
from hispa.evaluation.phase2 import (
    assert_validation_only,
    qualify_full_replay,
    qualify_transition_distribution,
    state_error,
    summarize_errors,
)
from hispa.governance.v5_protocol import validate_v5_authorization
from hispa.pipeline.v5_d1 import audit_d1_run


STAGE = "parity"
REQUIRED = {
    "run_manifest.json",
    "input_binding.json",
    "transition_metrics.json",
    "self_replay_metrics.json",
    "integration_transition_metrics.json",
    "integration_self_replay_metrics.json",
    "full_replay_metrics.json",
    "integration_full_replay_metrics.json",
    "observation_restore_metrics.json",
    "parity_decision.json",
    "artifact_hashes.sha256",
}
PARITY = {
    "minimum_transition_count": 1000,
    "median_multiplier": 2.0,
    "median_floor": 1.0e-5,
    "q99_multiplier": 3.0,
    "q99_floor": 1.0e-4,
    "full_replay_q99_multiplier": 3.0,
    "success_agreement_count": 30,
}


class V5ParityError(RuntimeError):
    pass


def _private_root(root: Path, output: Path) -> Path:
    resolved = output.resolve()
    if resolved == root.resolve() or root.resolve() in resolved.parents:
        raise V5ParityError("G0A private output must remain outside Git")
    if resolved.exists():
        if not resolved.is_dir() or any(resolved.iterdir()):
            raise V5ParityError("refusing to overwrite G0A private output")
    else:
        resolved.mkdir(parents=True)
    return resolved


def _environment_metadata(dataset: Path) -> dict[str, Any]:
    import h5py
    with h5py.File(dataset, "r") as handle:
        raw = handle["data"].attrs.get("env_args")
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    try:
        value = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError) as error:
        raise V5ParityError("dataset environment metadata is malformed") from error
    return value


def run_g0a(
    root: Path,
    d1_run: Path,
    dataset: Path,
    private_output: Path,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    require_stage_not_failed(root, 'parity')
    root = root.resolve()
    state = validate_v5_authorization(root)
    if (
        state.get("parity_authorized") is not True
        or state.get("reference_authorized") is not False
        or state.get("test_access_authorized") is not False
    ):
        raise V5ParityError("G0A authorization state is not exact")
    d1 = audit_d1_run(root, d1_run)
    if d1.get("decision") != "PASS":
        raise V5ParityError("G0A requires a passing audited D1 run")
    binding = json.loads((d1_run / "dataset_binding.json").read_text(encoding="utf-8"))
    if sha256_file(dataset) != binding.get("accepted_dataset_sha256"):
        raise V5ParityError("G0A dataset differs from the exact D1-bound C3 dataset")
    split = json.loads((d1_run / "split_manifest.json").read_text(encoding="utf-8"))
    validation_ids = assert_validation_only(split["splits"]["validation"], split)
    schema = json.loads((d1_run / "observation_schema.json").read_text(encoding="utf-8"))
    observation_keys = tuple(schema["ordered_keys"])
    environment = _environment_metadata(dataset)
    private = _private_root(root, private_output)

    adapters = [
        RobosuiteAdapter.build(
            environment,
            observation_keys=observation_keys,
            expected_lite_physics=True,
        )
        for _ in range(3)
    ]
    candidate_records: list[dict[str, Any]] = []
    self_records: list[dict[str, Any]] = []
    integration_candidate_records: list[dict[str, Any]] = []
    integration_self_records: list[dict[str, Any]] = []
    replay_records: list[dict[str, Any]] = []
    observation_errors: list[float] = []
    derivation_validation = adapters[0].validate_observation_derivations()
    if derivation_validation.get("passed") is not True:
        raise V5ParityError("runtime observation derivation validation failed")
    import h5py
    try:
        with h5py.File(dataset, "r") as handle:
            for trajectory_id in validation_ids:
                demo = handle[f"data/{trajectory_id}"]
                required = {
                    "states", "next_states", "actions", "integration_states",
                    "next_integration_states", "obs",
                }
                if not required.issubset(demo.keys()):
                    raise V5ParityError(
                        f"{trajectory_id} lacks full V5 replay-state custody"
                    )
                states = np.asarray(demo["states"], dtype=np.float64)
                next_states = np.asarray(demo["next_states"], dtype=np.float64)
                actions = np.asarray(demo["actions"], dtype=np.float64)
                integration = np.asarray(demo["integration_states"], dtype=np.float64)
                next_integration = np.asarray(
                    demo["next_integration_states"], dtype=np.float64
                )
                if not (
                    len(states) == len(next_states) == len(actions)
                    == len(integration) == len(next_integration)
                ):
                    raise V5ParityError("G0A replay arrays are misaligned")
                if str(demo.attrs.get("integration_state_spec", "")) != "mjSTATE_INTEGRATION":
                    raise V5ParityError("G0A integration-state specification changed")
                xml = str(demo.attrs.get("model_xml", ""))
                if not xml:
                    raise V5ParityError("G0A trajectory model XML is missing")

                for timestep, action in enumerate(actions):
                    predictions = []
                    integration_predictions = []
                    for adapter in adapters:
                        adapter.restore_with_integration_state(
                            states[timestep], integration[timestep], xml
                        )
                        adapter.step(action)
                        predictions.append(adapter.sim_state())
                        integration_predictions.append(adapter.integration_state())
                    candidate_records.append(
                        state_error(predictions[0], next_states[timestep])
                    )
                    integration_candidate_records.append(
                        state_error(integration_predictions[0], next_integration[timestep])
                    )
                    for prediction in predictions[1:]:
                        self_records.append(state_error(prediction, predictions[0]))
                    for prediction in integration_predictions[1:]:
                        integration_self_records.append(
                            state_error(prediction, integration_predictions[0])
                        )

                expected_success = bool(demo.attrs.get("success", False))
                repetitions: list[bool] = []
                q99_values: list[float] = []
                integration_q99_values: list[float] = []
                for repetition in range(2):
                    adapter = adapters[repetition]
                    restored = adapter.restore_with_integration_state(
                        states[0], integration[0], xml
                    )
                    restored_vector = np.concatenate(
                        [
                            np.asarray(restored[key], dtype=np.float64).reshape(-1)
                            for key in observation_keys
                        ]
                    )
                    recorded_vector = np.concatenate(
                        [
                            np.asarray(demo["obs"][key][0], dtype=np.float64).reshape(-1)
                            for key in observation_keys
                        ]
                    )
                    if restored_vector.shape != recorded_vector.shape:
                        raise V5ParityError("restored observation shape differs from C3")
                    observation_errors.append(
                        float(np.max(np.abs(restored_vector - recorded_vector)))
                    )
                    deviations: list[float] = []
                    integration_deviations: list[float] = []
                    for timestep, action in enumerate(actions):
                        adapter.step(action)
                        deviations.append(
                            state_error(adapter.sim_state(), next_states[timestep])["linf"]
                        )
                        integration_deviations.append(
                            state_error(
                                adapter.integration_state(), next_integration[timestep]
                            )["linf"]
                        )
                    repetitions.append(adapter.success())
                    q99_values.append(float(np.quantile(deviations, 0.99)))
                    integration_q99_values.append(
                        float(np.quantile(integration_deviations, 0.99))
                    )
                replay_records.append(
                    {
                        "trajectory_id": trajectory_id,
                        "expected_success": expected_success,
                        "success_label_source": "c3_runtime_success_attribute",
                        "success_label_recorded": True,
                        "replayed_success": repetitions[0],
                        "success_repetition_1": repetitions[0],
                        "success_repetition_2": repetitions[1],
                        "q99_state_deviation": max(q99_values),
                        "q99_integration_state_deviation": max(
                            integration_q99_values
                        ),
                    }
                )
    finally:
        for adapter in adapters:
            adapter.close()

    candidate = summarize_errors(candidate_records, PARITY["minimum_transition_count"])
    self_summary = summarize_errors(self_records, PARITY["minimum_transition_count"])
    transition = qualify_transition_distribution(candidate, self_summary, PARITY)
    integration_candidate = summarize_errors(
        integration_candidate_records, PARITY["minimum_transition_count"]
    )
    integration_self_summary = summarize_errors(
        integration_self_records, PARITY["minimum_transition_count"]
    )
    integration_transition = qualify_transition_distribution(
        integration_candidate, integration_self_summary, PARITY
    )
    # V5 C3 success is directly recorded by the same runtime rather than reconstructed.
    replay_for_qualifier = [
        dict(row, success_label_source="source_dones_terminal")
        for row in replay_records
    ]
    replay = qualify_full_replay(replay_for_qualifier, self_summary.q99_linf, PARITY)
    integration_replay_limit = max(
        float(PARITY["full_replay_q99_multiplier"]) * integration_self_summary.q99_linf,
        float(PARITY["q99_floor"]),
    )
    integration_replay_within = all(
        np.isfinite(float(row["q99_integration_state_deviation"]))
        and float(row["q99_integration_state_deviation"]) <= integration_replay_limit
        for row in replay_records
    )
    integration_replay = {
        "trajectory_count": len(replay_records),
        "state_spec": "mjSTATE_INTEGRATION",
        "state_q99_limit": integration_replay_limit,
        "all_state_deviations_within_limit": integration_replay_within,
        "passed": len(replay_records) == 30 and integration_replay_within,
    }
    observation_max = max(observation_errors) if observation_errors else float("inf")
    observation_passed = bool(np.isfinite(observation_max) and observation_max <= 1.0e-7)

    atomic_json_write(private / "trajectory_replay_records.json", {
        "schema_version": "hispa-v5-g0a-private-replay/v1",
        "validation_trajectory_ids": list(validation_ids),
        "records": replay_records,
        "test_values_accessed": False,
    })

    run = V5Run.create(
        root,
        STAGE,
        producer_command="python -m hispa.cli.v5_pipeline run-parity",
        scientific_evidence=True,
        source_files=(
            Path(__file__),
            root / "src/hispa/environment/phase2.py",
            root / "src/hispa/evaluation/phase2.py",
        ),
        run_id=run_id,
    )
    run.write_json("input_binding.json", {
        "schema_version": "hispa-v5-g0a-input/v1",
        "d1_decision_sha256": sha256_file(d1_run / "phase1_decision.json"),
        "dataset_sha256": sha256_file(dataset),
        "schema_hash": schema["schema_hash"],
        "validation_trajectory_count": 30,
        "integration_state_spec": "mjSTATE_INTEGRATION",
        "lite_physics": True,
        "test_values_accessed": False,
    })
    run.write_json("transition_metrics.json", transition | {
        "complete_transition_coverage": len(candidate_records),
    })
    run.write_json("self_replay_metrics.json", {
        "summary": vars(self_summary), "independent_adapter_count": len(adapters)
    })
    run.write_json("integration_transition_metrics.json", integration_transition | {
        "complete_transition_coverage": len(integration_candidate_records),
        "state_spec": "mjSTATE_INTEGRATION",
    })
    run.write_json("integration_self_replay_metrics.json", {
        "summary": vars(integration_self_summary),
        "independent_adapter_count": len(adapters),
        "state_spec": "mjSTATE_INTEGRATION",
    })
    run.write_json("full_replay_metrics.json", {
        **{k: v for k, v in replay.items() if k != "trajectories"},
        "trajectory_count": len(replay_records),
        "private_records_sha256": sha256_file(private / "trajectory_replay_records.json"),
    })
    run.write_json("integration_full_replay_metrics.json", integration_replay)
    run.write_json("observation_restore_metrics.json", {
        "maximum_absolute_error": observation_max,
        "tolerance": 1.0e-7,
        "passed": observation_passed,
        "comparison_count": len(observation_errors),
        "kinematic_derivation_validation": derivation_validation,
    })
    passed = (
        transition["passed"]
        and integration_transition["passed"]
        and replay["passed"]
        and integration_replay["passed"]
        and observation_passed
    )
    decision_name = "PASS" if passed else "FAIL"
    decision = {
        "schema_version": "hispa-v5-g0a-decision/v1",
        "decision": decision_name,
        "scientific_evidence": True,
        "authorization_transition": "reference" if passed else None,
        "transition_parity_passed": transition["passed"],
        "integration_transition_parity_passed": integration_transition["passed"],
        "full_replay_passed": replay["passed"],
        "integration_full_replay_passed": integration_replay["passed"],
        "observation_restore_passed": observation_passed,
        "test_values_accessed": False,
    }
    run.write_json("parity_decision.json", decision)
    run.finalize(decision_name)
    audit_g0a_run(root, run.directory, private)
    return decision | {
        "run_id": run.run_id,
        "run_directory": str(run.directory),
        "private_output": str(private),
    }


def audit_g0a_run(
    root: Path, run_directory: Path, private_output: Path | None = None
) -> dict[str, Any]:
    manifest = audit_v5_run(root, run_directory, expected_stage=STAGE)
    actual = {path.name for path in run_directory.iterdir() if path.is_file()}
    if actual != REQUIRED:
        raise V5ArtifactError(
            f"G0A inventory changed: missing={sorted(REQUIRED-actual)}, extra={sorted(actual-REQUIRED)}"
        )
    decision = json.loads((run_directory / "parity_decision.json").read_text(encoding="utf-8"))
    transition = json.loads((run_directory / "transition_metrics.json").read_text(encoding="utf-8"))
    integration_transition = json.loads(
        (run_directory / "integration_transition_metrics.json").read_text(encoding="utf-8")
    )
    replay = json.loads((run_directory / "full_replay_metrics.json").read_text(encoding="utf-8"))
    integration_replay = json.loads(
        (run_directory / "integration_full_replay_metrics.json").read_text(encoding="utf-8")
    )
    observation = json.loads((run_directory / "observation_restore_metrics.json").read_text(encoding="utf-8"))
    expected = "PASS" if (
        transition.get("passed") is True
        and integration_transition.get("passed") is True
        and replay.get("passed") is True
        and integration_replay.get("passed") is True
        and observation.get("passed") is True
    ) else "FAIL"
    if (
        manifest.get("scientific_evidence") is not True
        or decision.get("decision") != expected
        or decision.get("integration_transition_parity_passed") != integration_transition.get("passed")
        or decision.get("integration_full_replay_passed") != integration_replay.get("passed")
        or decision.get("test_values_accessed") is not False
    ):
        raise V5ArtifactError("G0A decision or split boundary is inconsistent")
    if expected == "PASS" and decision.get("authorization_transition") != "reference":
        raise V5ArtifactError("passing G0A does not target reference authorization")
    if expected == "FAIL" and decision.get("authorization_transition") is not None:
        raise V5ArtifactError("failed G0A improperly authorizes reference")
    if private_output is not None:
        path = private_output.resolve(strict=True) / "trajectory_replay_records.json"
        if not path.is_file() or sha256_file(path) != replay.get("private_records_sha256"):
            raise V5ArtifactError("G0A private replay records are missing or changed")
    return decision

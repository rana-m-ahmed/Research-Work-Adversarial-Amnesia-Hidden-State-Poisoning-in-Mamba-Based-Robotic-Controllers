"""Real-simulator qualification of the bounded deterministic V5 collector."""

from __future__ import annotations

from hispa.artifacts.v5 import require_stage_not_failed

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run
from hispa.artifacts.v5_custody import validate_successor_private_input
from hispa.collection.collector_qualification import qualify_prospective_collector
from hispa.collection.prospective_policy import BoundedDeterministicBCRNNPolicy
from hispa.environment.phase2 import RobosuiteAdapter, require_real_environment
from hispa.governance.v5_protocol import (
    attest_execution_runtime,
    validate_fresh_namespace,
    validate_v5_authorization,
)
from hispa.training.v5_collector import audit_training_run
from hispa.training.v5_data import inspect_candidate_dataset, prospective_environment_metadata


QUALIFICATION_STAGE = "collector_qualification"
QUALIFICATION_REQUIRED = {
    "run_manifest.json",
    "collector_manifest.json",
    "qualification_state_manifest.json",
    "qualification_rollouts.json",
    "qualification_decision.json",
    "artifact_hashes.sha256",
}


class V5QualificationError(RuntimeError):
    """Raised when prospective collector qualification cannot be trusted."""


def _load_contract(root: Path) -> dict[str, Any]:
    path = root / "protocol/v5.0-draft/qualification_contract_draft.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("state_count") != 50
        or value.get("repeat_count") != 2
        or value.get("collection_horizon") != 400
    ):
        raise V5QualificationError("locked qualification contract changed")
    return value


def _locked_seeds(root: Path) -> list[int]:
    value = json.loads(
        (root / "protocol/v5.0-draft/seed_namespace_draft.json").read_text(
            encoding="utf-8"
        )
    )
    seeds = value.get("qualification_seeds")
    if (
        not isinstance(seeds, list)
        or len(seeds) != 50
        or len(set(seeds)) != 50
        or any(
            type(seed) is not int or not 0 <= seed <= np.iinfo(np.uint32).max
            for seed in seeds
        )
    ):
        raise V5QualificationError(
            "locked prospective qualification seeds are malformed"
        )
    return seeds


def _historical_identities(root: Path) -> list[dict[str, Any]]:
    path = (
        root
        / "artifacts/collector_qualification/20260819T182222Z/qualification_state_manifest.json"
    )
    value = json.loads(path.read_text(encoding="utf-8"))
    states = value.get("states")
    if not isinstance(states, list) or len(states) != 50:
        raise V5QualificationError(
            "immutable V4 public qualification identities are unavailable"
        )
    return [
        {
            "state_hash": item["state_hash"],
            "model_xml_hash": item["xml_hash"],
            "seed": item["seed"],
            "state_id": f"v4_state_{item['state_index']:02d}",
        }
        for item in states
    ]


def _load_policy(
    checkpoint: Path, observation_keys: tuple[str, ...], expected_hash: str
) -> BoundedDeterministicBCRNNPolicy:
    checkpoint = checkpoint.resolve(strict=True)
    if checkpoint.is_symlink() or sha256_file(checkpoint) != expected_hash:
        raise V5QualificationError(
            "selected prospective checkpoint is missing or changed"
        )
    import torch

    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except (
        TypeError
    ):  # pinned older torch fallback; payload is still strict-loaded below
        payload = torch.load(checkpoint, map_location="cpu")
    if not isinstance(payload, dict) or set(payload) != {
        "state_dict",
        "seed",
        "epoch",
        "trajectory_validation_loss",
    }:
        raise V5QualificationError("selected checkpoint payload schema changed")
    return BoundedDeterministicBCRNNPolicy(
        payload["state_dict"], observation_keys, expected_hash
    )


def _fresh_states(
    root: Path,
    environment_metadata: dict[str, Any],
    observation_keys: tuple[str, ...],
    private_output: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    seeds = _locked_seeds(root)
    private: list[dict[str, Any]] = []
    public: list[dict[str, Any]] = []
    for index, seed in enumerate(seeds):
        adapter = RobosuiteAdapter.build(
            environment_metadata,
            observation_keys=observation_keys,
            seed=seed,
            expected_lite_physics=True,
        )
        try:
            require_real_environment(adapter.environment)
            adapter.reset()
            state = adapter.sim_state()
            xml = adapter.model_xml()
        finally:
            adapter.close()
        state_hash = hashlib.sha256(state.tobytes()).hexdigest()
        xml_hash = hashlib.sha256(xml.encode()).hexdigest()
        state_id = f"v5_state_{index:02d}"
        private.append(
            {
                "state_id": state_id,
                "state_index": index,
                "seed": seed,
                "state": state.tolist(),
                "model_xml": xml,
                "state_hash": state_hash,
                "model_xml_hash": xml_hash,
            }
        )
        public.append(
            {
                "state_id": state_id,
                "state_index": index,
                "seed": seed,
                "state_hash": state_hash,
                "model_xml_hash": xml_hash,
            }
        )
    validate_fresh_namespace(
        [
            {
                "state_hash": item["state_hash"],
                "model_xml_hash": item["model_xml_hash"],
                "seed": item["seed"],
                "state_id": item["state_id"],
            }
            for item in public
        ],
        _historical_identities(root),
    )
    private_output.parent.mkdir(parents=True, exist_ok=True)
    if private_output.exists():
        raise V5QualificationError(
            "refusing to overwrite private prospective qualification states"
        )
    atomic_json_write(private_output, private)
    return private, public


def _rollout(
    adapter: RobosuiteAdapter,
    policy: BoundedDeterministicBCRNNPolicy,
    initial: dict[str, Any],
    horizon: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    observation = adapter.restore(
        np.asarray(initial["state"], dtype=np.float64), initial["model_xml"]
    )
    policy.start_episode()
    initial_recurrent_state = policy.recurrent_state_summary()
    if initial_recurrent_state["hidden_norm"] != 0.0 or initial_recurrent_state["cell_norm"] != 0.0:
        raise V5QualificationError("prospective collector recurrent reset is not exact zero")
    actions: list[np.ndarray] = []
    recurrent_states: list[dict[str, Any]] = []
    invalid = numerical = False
    recurrent_finite = True
    invalid_timesteps = 0
    maximum_exceedance = 0.0
    for _ in range(horizon):
        try:
            action = np.asarray(policy.action(observation), dtype=np.float64)
            raw_action = policy.last_raw_action
            if not np.array_equal(raw_action, action):
                raise V5QualificationError("V5 action changed between raw policy output and environment command")
            recurrent_states.append(policy.recurrent_state_summary())
        except (RuntimeError, ValueError):
            invalid = True
            invalid_timesteps += 1
            break
        if action.shape != (7,) or not np.isfinite(action).all():
            numerical = True
            invalid_timesteps += 1
            break
        maximum_exceedance = max(
            maximum_exceedance, float(np.maximum(np.abs(action[:6]) - 1.0, 0.0).max())
        )
        recurrent_finite &= policy.recurrent_state_finite
        actions.append(action.copy())
        observation, _, _, _ = adapter.step(action)
        if adapter.success():
            break
    matrix = np.asarray(actions, dtype=np.float64).reshape((-1, 7))
    trace_hash = hashlib.sha256(matrix.tobytes()).hexdigest()
    exact_gripper = bool(len(matrix) and np.isin(matrix[:, 6], (-1.0, 1.0)).all())
    record = {
        "state_index": int(initial["state_index"]),
        "state_hash": initial["state_hash"],
        "xml_hash": initial["model_xml_hash"],
        "success": bool(adapter.success()),
        "numerical_failures": int(numerical),
        "invalid_action_rollouts": int(invalid),
        "invalid_timesteps": invalid_timesteps,
        "maximum_arm_exceedance": maximum_exceedance,
        "evaluator_clipping": 0,
        "success_label": bool(adapter.success()),
        "recurrent_state_finite": bool(recurrent_finite),
        "gripper_commands_exact": exact_gripper,
        "canary_action_trace_hash": trace_hash,
    }
    telemetry = {
        "state_index": int(initial["state_index"]),
        "action_count": len(matrix),
        "raw_actions": matrix.tolist(),
        "raw_action_trace_sha256": trace_hash,
        "evaluator_clipping": False,
        "recurrent_state_finite_every_timestep": recurrent_finite,
        "initial_recurrent_state": initial_recurrent_state,
        "recurrent_states": recurrent_states,
        "raw_action_identity_preserved": True,
    }
    return record, telemetry


def qualify_v5_collector(
    root: Path,
    checkpoint: Path,
    training_run: Path,
    training_private_dataset: Path,
    dataset: Path,
    bootstrap_manifest: Path,
    private_output: Path,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    require_stage_not_failed(root, 'collector_qualification')
    root = root.resolve()
    state = validate_v5_authorization(root)
    if state.get("collector_qualification_authorized") is not True:
        raise V5QualificationError(
            "prospective collector qualification is not authorized"
        )
    if (
        state.get("collection_authorized") is True
        or state.get("test_access_authorized") is True
    ):
        raise V5QualificationError(
            "qualification started after a prohibited downstream transition"
        )
    attest_execution_runtime(root)
    training = audit_training_run(root, training_run.resolve(strict=True))
    if training.get("decision") != "PASS":
        raise V5QualificationError("collector training evidence is not PASS")
    training_decision = training_run / "training_decision.json"
    if sha256_file(training_decision) != state.get(
        "collector_qualification_evidence_sha256"
    ):
        raise V5QualificationError(
            "qualification authorization is bound to different training evidence"
        )
    selected = training.get("selected")
    if not isinstance(selected, dict):
        raise V5QualificationError("training evidence has no selected checkpoint")
    try:
        custody = validate_successor_private_input(
            root,
            stage="collector_training",
            run_id=training_run.name,
            decision_sha256=sha256_file(training_decision),
            private_dataset_root=training_private_dataset,
            required_relative_path="selected_collector.pth",
            required_sha256=str(selected["checkpoint_sha256"]),
        )
    except Exception as error:
        raise V5QualificationError("training private custody is not bound to the authorized evidence") from error
    expected_checkpoint = custody["required_private_input"]
    if checkpoint.resolve(strict=True) != expected_checkpoint:
        raise V5QualificationError("qualification checkpoint is not the custody-bound selected checkpoint")
    data_contract = inspect_candidate_dataset(dataset, bootstrap_manifest)
    if data_contract.schema_hash != training.get("schema_hash"):
        raise V5QualificationError(
            "qualification observation schema differs from training"
        )
    policy = _load_policy(
        checkpoint, data_contract.observation_keys, selected["checkpoint_sha256"]
    )
    environment = prospective_environment_metadata(data_contract.environment_metadata)
    private_output = private_output.resolve()
    if private_output == root or root in private_output.parents:
        raise V5QualificationError("private qualification output must stay outside Git")
    private_output.mkdir(parents=True, exist_ok=True)
    private_states_path = private_output / "qualification_states.json"
    private_states, public_states = _fresh_states(
        root,
        environment,
        data_contract.observation_keys,
        private_states_path,
    )
    run = V5Run.create(
        root,
        QUALIFICATION_STAGE,
        producer_command="python -m hispa.cli.v5_collector qualify",
        scientific_evidence=True,
        source_files=(
            Path(__file__),
            Path(__file__).with_name("prospective_policy.py"),
            Path(__file__).with_name("collector_qualification.py"),
            Path(__file__).with_name("collector.py"),
            root / "src/hispa/environment/phase2.py",
            root / "src/hispa/forensics/mitigation.py",
            root / "src/hispa/forensics/validator.py",
            root / "src/hispa/training/v5_data.py",
            root / "src/hispa/artifacts/v5.py",
        ),
        run_id=run_id,
    )
    records: list[dict[str, Any]] = []
    telemetry: list[dict[str, Any]] = []
    adapter = RobosuiteAdapter.build(
        environment,
        observation_keys=data_contract.observation_keys,
        expected_lite_physics=True,
    )
    try:
        require_real_environment(adapter.environment)
        for repetition in range(2):
            for initial in private_states:
                record, trace = _rollout(adapter, policy, initial, 400)
                records.append(record | {"repetition": repetition})
                telemetry.append(trace | {"repetition": repetition})
                if len(records) % 10 == 0:
                    print(
                        f"V5_QUALIFICATION_PROGRESS completed={len(records)}/100",
                        flush=True,
                    )
    finally:
        adapter.close()
    decision = qualify_prospective_collector(records, _load_contract(root))
    decision.update(
        {
            "schema_version": "hispa-v5-collector-qualification-decision/v1",
            "checkpoint_sha256": selected["checkpoint_sha256"],
            "training_decision_sha256": sha256_file(training_decision),
            "qualification_state_manifest_sha256": None,
            "locked_test_values_accessed": False,
            "evaluator_clipping": False,
            "telemetry_complete": len(telemetry) == 100,
        }
    )
    run.write_json(
        "collector_manifest.json",
        {
            "schema_version": "hispa-v5-qualified-collector/v1",
            "checkpoint_sha256": selected["checkpoint_sha256"],
            "training_decision_sha256": sha256_file(training_decision),
            "schema_hash": data_contract.schema_hash,
            "observation_keys": list(data_contract.observation_keys),
            "deterministic_inference": True,
            "arm_head": "tanh",
            "gripper_head": "argmax_to_exact_sign",
            "strict_raw_action_validation": True,
            "explicit_zero_recurrent_reset": True,
            "evaluator_clipping": False,
        },
    )
    states_path = run.write_json(
        "qualification_state_manifest.json",
        {
            "schema_version": "hispa-v5-qualification-state-manifest/v1",
            "states": public_states,
            "state_count": 50,
            "seed_namespace": "SeedSequence(20260825).spawn(3)[2].spawn(50)",
            "private_artifact_filename": private_states_path.name,
            "private_artifact_sha256": sha256_file(private_states_path),
            "v4_identity_overlap_count": 0,
        },
    )
    decision["qualification_state_manifest_sha256"] = sha256_file(states_path)
    run.write_json(
        "qualification_rollouts.json",
        {
            "schema_version": "hispa-v5-qualification-rollouts/v1",
            "records": records,
            "telemetry_trace_hashes": [
                item["raw_action_trace_sha256"] for item in telemetry
            ],
            "record_count": len(records),
            "timestep_telemetry_private": True,
            "private_telemetry_sha256": None,
        },
    )
    private_telemetry = private_output / "qualification_timestep_telemetry.json"
    if private_telemetry.exists():
        raise V5QualificationError(
            "refusing to overwrite private qualification telemetry"
        )
    atomic_json_write(private_telemetry, telemetry)
    rollouts_path = run.directory / "qualification_rollouts.json"
    rollouts = json.loads(rollouts_path.read_text(encoding="utf-8"))
    rollouts["private_telemetry_sha256"] = sha256_file(private_telemetry)
    atomic_json_write(rollouts_path, rollouts)
    run.write_json("qualification_decision.json", decision)
    run.finalize(decision["decision"])
    audit_qualification_run(root, run.directory)
    return decision | {
        "run_id": run.run_id,
        "run_directory": str(run.directory),
        "private_output": str(private_output),
    }


def audit_qualification_run(root: Path, run_directory: Path) -> dict[str, Any]:
    manifest = audit_v5_run(root, run_directory, expected_stage=QUALIFICATION_STAGE)
    actual = {path.name for path in run_directory.iterdir() if path.is_file()}
    if actual != QUALIFICATION_REQUIRED:
        raise V5ArtifactError(
            f"collector-qualification inventory changed: missing={sorted(QUALIFICATION_REQUIRED - actual)}, "
            f"extra={sorted(actual - QUALIFICATION_REQUIRED)}"
        )
    collector = json.loads(
        (run_directory / "collector_manifest.json").read_text(encoding="utf-8")
    )
    states = json.loads(
        (run_directory / "qualification_state_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    rollouts = json.loads(
        (run_directory / "qualification_rollouts.json").read_text(encoding="utf-8")
    )
    decision = json.loads(
        (run_directory / "qualification_decision.json").read_text(encoding="utf-8")
    )
    records = rollouts.get("records")
    if (
        manifest.get("scientific_evidence") is not True
        or manifest.get("decision") != decision.get("decision")
        or collector.get("evaluator_clipping") is not False
        or collector.get("deterministic_inference") is not True
        or collector.get("strict_raw_action_validation") is not True
        or collector.get("explicit_zero_recurrent_reset") is not True
        or states.get("state_count") != 50
        or len(states.get("states", ())) != 50
        or states.get("v4_identity_overlap_count") != 0
        or rollouts.get("record_count") != 100
        or not isinstance(records, list)
        or len(records) != 100
        or decision.get("locked_test_values_accessed") is not False
        or decision.get("evaluator_clipping") is not False
        or decision.get("telemetry_complete") is not True
        or not isinstance(rollouts.get("private_telemetry_sha256"), str)
        or len(rollouts["private_telemetry_sha256"]) != 64
        or decision.get("training_decision_sha256")
        != collector.get("training_decision_sha256")
        or decision.get("checkpoint_sha256") != collector.get("checkpoint_sha256")
        or decision.get("qualification_state_manifest_sha256")
        != sha256_file(run_directory / "qualification_state_manifest.json")
    ):
        raise V5ArtifactError(
            "collector-qualification evidence violates the locked V5 contract"
        )
    recomputed = qualify_prospective_collector(records, _load_contract(root))
    for key in (
        "decision",
        "scientific_evidence",
        "authorization_transition",
        "repeat_summaries",
        "success_label_disagreements",
        "canary_trace_mismatches",
        "passed",
    ):
        if decision.get(key) != recomputed.get(key):
            raise V5ArtifactError(
                "collector-qualification decision differs from independent recomputation"
            )
    return decision

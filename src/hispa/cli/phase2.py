"""Phase 2 Route B preparation, parity, reference, audit, and evidence push."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.git_push import push_evidence
from hispa.artifacts.phase1 import repository_commit
from hispa.artifacts.phase2 import audit_run, create_run_directory, provenance, write_artifact, write_hash_ledger
from hispa.artifacts.records import sha256_file
from hispa.data.route_b import (acquire_raw_corpus, derive_twice, inspect_raw_corpus, load_feature_spec,
                                summarize_derived_success_labels, validate_regenerated_schema)
from hispa.environment.phase2 import (RobosuiteAdapter, capture_controller_contract, validate_action_semantics,
                                      validate_gripper_reset_stability, validate_runtime_lock)
from hispa.evaluation.phase2 import (assert_validation_only, qualify_full_replay, qualify_reference,
                                     qualify_transition_distribution, state_error, summarize_errors,
                                     normalize_gripper_action, validate_arm_action)
from hispa.governance.phase2 import Phase2Config, validate_phase2_prerequisite
from hispa.training.reference import (generate_upstream_bc_rnn_config, paired_initial_state_seeds,
                                      select_checkpoint, training_command, validate_checkpoint, write_frozen_recipe)

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "configs" / "phase2.yaml"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        raise RuntimeError(f"refusing to overwrite evidence artifact: {destination.name}")
    temporary = destination.with_name(f".{destination.name}.tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def _atomic_text(destination: Path, value: str) -> None:
    if destination.exists():
        raise RuntimeError(f"refusing to overwrite evidence artifact: {destination.name}")
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, destination)


def _cache_root() -> Path:
    path = Path(os.environ.get("HISPA_PHASE2_WORK_DIR", "/kaggle/working/hispa-phase2-data"))
    if os.name == "nt" and str(path).startswith("/"):
        path = Path(tempfile.gettempdir()) / "hispa-phase2-data"
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def _code_hash(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _xml_hashes(raw_path: Path) -> dict[str, str]:
    import h5py  # type: ignore
    hashes: dict[str, str] = {}
    with h5py.File(raw_path, "r") as handle:
        for trajectory_id in handle["data"]:
            value = handle[f"data/{trajectory_id}"].attrs.get("model_file")
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            hashes[trajectory_id] = hashlib.sha256(value.encode()).hexdigest() if isinstance(value, str) else "UNRESOLVED"
    return hashes


def _model_xml(group: Any) -> str | None:
    value = group.attrs.get("model_file")
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value if isinstance(value, str) else None


def _latest_run(*, prepared: bool = False, parity: bool = False) -> Path:
    root = ROOT / "artifacts" / "phase2" / "runs"
    candidates = []
    for path in root.glob("*") if root.exists() else []:
        if prepared and not (path / "derivation_manifest.json").is_file():
            continue
        if parity and not (path / "phase2_parity_decision.json").is_file():
            continue
        candidates.append(path)
    if not candidates:
        raise RuntimeError("no matching Phase 2 run exists")
    return sorted(candidates)[-1]


def _prerequisite_payload(value: Any) -> dict[str, Any]:
    return {
        "phase1_run_id": value.phase1_run_id, "phase1_dataset_hash": value.phase1_dataset_hash,
        "phase1_schema_hash": value.phase1_schema_hash, "phase1_split_hash": value.phase1_split_hash,
        "route": value.route, "all_authorization_flags_false": True,
    }


def prepare_route_b(config: Phase2Config) -> dict[str, Any]:
    prerequisite = validate_phase2_prerequisite(ROOT, config)
    runtime = validate_runtime_lock(config.section("runtime"))
    cache = _cache_root()
    raw_path = acquire_raw_corpus(config.section("source_dataset"), cache / "source")
    corpus = inspect_raw_corpus(raw_path, config.section("source_dataset"))
    accepted_schema = (ROOT / config.section("derivation")["accepted_schema"]).resolve()
    features = load_feature_spec(accepted_schema, config.section("derivation")["expected_dimension"])
    observation_keys = tuple(field["identifier"] for field in features)
    historical_split = _json(ROOT / "artifacts" / "phase1" / "runs" / prerequisite.phase1_run_id / "split_manifest.json")
    base_commit = repository_commit(ROOT)
    run_id, run_dir = create_run_directory(ROOT)
    adapter = RobosuiteAdapter.build(corpus.environment_metadata, observation_keys=observation_keys)
    try:
        derived_environment_metadata = adapter.environment.serialize()
        controller = capture_controller_contract(adapter)
        action_semantics = validate_action_semantics(adapter, controller)
        observation_derivations = adapter.validate_observation_derivations()
        reset = validate_gripper_reset_stability(
            adapter, controller["gripper_speed"], config.section("parity")["reset_count"]
        )
    finally:
        adapter.close()
    derivation_provenance = {
        "source_sha256": corpus.sha256,
        "schema_hash": _json(accepted_schema)["schema_hash"],
        "runtime_manifest_hash": hashlib.sha256(json.dumps(runtime, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "controller_hash": hashlib.sha256(json.dumps(controller, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "derivation_code_hash": _code_hash([ROOT / "src/hispa/data/route_b.py", ROOT / "src/hispa/environment/phase2.py"]),
        "source_environment_metadata": corpus.environment_metadata,
        "derived_environment_metadata": derived_environment_metadata,
        "source_embedded_env_version": config.section("source_dataset")["embedded_env_version"],
        "candidate_runtime_version": config.section("runtime")["robosuite_version"],
        "source_runtime_version_contradiction_preserved": True,
        "source_success_semantics": config.section("source_dataset")["success_semantics"],
        "observation_derivations": observation_derivations,
        "split_manifest": {"splits": historical_split["splits"]},
    }
    derived_path, derived_hash = derive_twice(
        corpus, cache / "derived", features,
        lambda: RobosuiteAdapter.build(corpus.environment_metadata, observation_keys=observation_keys),
        derivation_provenance,
    )
    success_label_summary = summarize_derived_success_labels(derived_path, corpus.trajectory_ids)
    # Requalify the immutable derived dataset under the complete Phase 1 pipeline.
    old_dataset = os.environ.get("HISPA_DATASET_PATH")
    os.environ["HISPA_DATASET_PATH"] = str(derived_path)
    try:
        from hispa.cli.phase1 import run_real
        from hispa.governance.phase1 import Phase1Config
        phase1_result = run_real(Phase1Config.from_file(ROOT / "configs" / "phase1.yaml"))
    finally:
        if old_dataset is None:
            os.environ.pop("HISPA_DATASET_PATH", None)
        else:
            os.environ["HISPA_DATASET_PATH"] = old_dataset
    if phase1_result["decision"] != "PASS":
        raise RuntimeError("derived Route B dataset failed Phase 1 requalification")
    phase1_run = Path(phase1_result["run_directory"])
    regenerated_schema = _json(phase1_run / "observation_schema.json")
    regenerated_split = _json(phase1_run / "split_manifest.json")
    validate_regenerated_schema(regenerated_schema, features)
    if regenerated_split["splits"] != historical_split["splits"]:
        raise RuntimeError("derived Phase 1 schema or trajectory split differs from the frozen contract")
    record = provenance(ROOT, config.raw, corpus.sha256, derived_hash, run_id,
                        "python -m hispa.cli.phase2 prepare-route-b --config configs/phase2.yaml")
    write_artifact(run_dir / "phase2_prerequisite.json", _prerequisite_payload(prerequisite) | {
        "base_commit": base_commit, "derived_phase1_run_id": phase1_run.name,
    }, record)
    write_artifact(run_dir / "source_dataset_manifest.json", {
        "url": config.section("source_dataset")["url"], "revision": config.section("source_dataset")["revision"],
        "sha256_first": corpus.sha256, "sha256_second": corpus.sha256, "file_size": corpus.file_size,
        "trajectory_count": len(corpus.trajectory_ids), "environment_metadata": corpus.environment_metadata,
        "embedded_env_version": config.section("source_dataset")["embedded_env_version"],
        "success_semantics": config.section("source_dataset")["success_semantics"],
        "candidate_runtime_version": config.section("runtime")["robosuite_version"],
        "version_contradiction_preserved": True, "per_demo_xml_hashes": _xml_hashes(raw_path),
    }, record)
    write_artifact(run_dir / "runtime_lock_manifest.json", runtime, record)
    write_artifact(run_dir / "controller_contract.json", controller, record)
    write_artifact(run_dir / "action_semantics_validation.json", action_semantics | {"passed": True}, record)
    write_artifact(run_dir / "reset_stability.json", reset, record)
    write_artifact(run_dir / "derivation_manifest.json", derivation_provenance | {
        "derived_path": str(derived_path), "derived_sha256_first": derived_hash,
        "derived_sha256_second": derived_hash, "byte_identical": True,
        "derived_phase1_run_id": phase1_run.name, "feature_family_count": len(features), "dimension": 55,
        "success_label_summary": success_label_summary,
    }, record)
    return {"decision": "ROUTE_B_PREPARED", "run_id": run_id, "run_directory": str(run_dir),
            "derived_phase1_run_id": phase1_run.name, "derived_dataset_hash": derived_hash}


def _observation_runtime_validation(derived_path: Path, validation_id: str, record: dict[str, Any]) -> dict[str, Any]:
    import h5py  # type: ignore
    schema_run = ROOT / "artifacts" / "phase1" / "runs" / record["derived_phase1_run_id"]
    schema = _json(schema_run / "observation_schema.json")
    dependencies = _json(schema_run / "observation_dependency_graph.json")
    resolved: list[dict[str, Any]] = []
    with h5py.File(derived_path, "r") as handle:
        obs = handle[f"data/{validation_id}/obs"]
        identifiers = [feature["identifier"] for feature in schema["features"]]
        joint = next((key for key in identifiers if key.endswith("joint_pos")), None)
        sine = next((key for key in identifiers if key.endswith("joint_pos_sin")), None)
        cosine = next((key for key in identifiers if key.endswith("joint_pos_cos")), None)
        if joint and sine and cosine:
            qpos = np.asarray(obs[joint])
            sin_error = float(np.max(np.abs(np.sin(qpos) - np.asarray(obs[sine]))))
            cos_error = float(np.max(np.abs(np.cos(qpos) - np.asarray(obs[cosine]))))
            tolerance = max(10 * np.finfo(qpos.dtype).eps, 1e-7)
            if sin_error > tolerance or cos_error > tolerance:
                raise RuntimeError("joint sine/cosine observation dependency failed numerical validation")
            resolved += [
                {"feature": sine, "classification": "algebraically_derived", "parents": [joint],
                 "source": "numpy.sin", "recomputation_available": True,
                 "tm_sensor_attack_eligible": False, "physical_unit": "dimensionless",
                 "max_error": sin_error, "tolerance": tolerance},
                {"feature": cosine, "classification": "algebraically_derived", "parents": [joint],
                 "source": "numpy.cos", "recomputation_available": True,
                 "tm_sensor_attack_eligible": False, "physical_unit": "dimensionless",
                 "max_error": cos_error, "tolerance": tolerance},
            ]
        derivations = record.get("observation_derivations", {})
        velocity_features = record.get("observation_derivations", {}).get("features", {})
        if velocity_features:
            for key, contract in velocity_features.items():
                if key not in identifiers or key not in obs:
                    raise RuntimeError(f"derived runtime observation feature is absent: {key}")
                validation_name = "eef_position" if key.endswith("eef_pos") else "eef_velocity"
                feature_validation = derivations.get(validation_name)
                if not isinstance(feature_validation, dict) or feature_validation.get("passed") is not True:
                    raise RuntimeError(f"{key} derivation lacks independent runtime validation")
                resolved.append({
                    "feature": key,
                    "classification": contract["classification"],
                    "parents": contract["parents"],
                    "source": contract["source"],
                    "recomputation": contract["recomputation"],
                    "physical_unit": ("metre" if key.endswith("eef_pos") else
                                      "metre_per_second" if key.endswith("eef_vel_lin") else
                                      "radian_per_second"),
                    "recomputation_available": True,
                    "tm_sensor_attack_eligible": key.endswith("eef_pos"),
                    "maximum_absolute_error": feature_validation["maximum_absolute_error"],
                    "tolerance": feature_validation["tolerance"],
                })
    resolved_by_feature = {entry["feature"]: entry for entry in resolved}
    graph_features = []
    for item in dependencies["features"]:
        feature = item["feature_identifier"]; evidence = resolved_by_feature.get(feature)
        if evidence is None:
            graph_features.append(item)
        else:
            graph_features.append({
                "feature_identifier": feature, "classification": evidence["classification"],
                "parent_features": evidence.get("parents", []), "derivation_source": evidence["source"],
                "recomputation_function": evidence.get("recomputation", evidence["source"]),
                "physical_unit": evidence["physical_unit"],
                "recomputation_available": evidence["recomputation_available"],
                "tm_sensor_attack_eligible": evidence["tm_sensor_attack_eligible"],
            })
    unresolved = [item["feature_identifier"] for item in dependencies["features"]
                  if item["feature_identifier"] not in {entry["feature"] for entry in resolved}]
    return {"schema_hash": schema["schema_hash"], "resolved_dependencies": resolved,
            "unresolved_dependencies": unresolved,
            "tm_sensor_ineligible": [item["feature_identifier"] for item in graph_features
                                      if item["tm_sensor_attack_eligible"] is not True],
            "dependency_graph": {"schema_hash": schema["schema_hash"], "features": graph_features},
            "passed": True}


def run_parity(config: Phase2Config) -> dict[str, Any]:
    validate_phase2_prerequisite(ROOT, config)
    run_dir = _latest_run(prepared=True)
    derivation = _json(run_dir / "derivation_manifest.json")
    source_manifest = _json(run_dir / "source_dataset_manifest.json")
    derived_path = Path(derivation["derived_path"]).resolve(strict=True)
    if sha256_file(derived_path) != derivation["derived_sha256_first"]:
        raise RuntimeError("derived dataset cache changed after preparation")
    phase1_run = ROOT / "artifacts" / "phase1" / "runs" / derivation["derived_phase1_run_id"]
    features = load_feature_spec(
        phase1_run / "observation_schema.json", config.section("derivation")["expected_dimension"]
    )
    observation_keys = tuple(field["identifier"] for field in features)
    split = _json(phase1_run / "split_manifest.json")
    validation_ids = assert_validation_only(split["splits"]["validation"], split)
    env_metadata = _json(run_dir / "source_dataset_manifest.json")["environment_metadata"]
    parity = config.section("parity")
    adapters = [RobosuiteAdapter.build(env_metadata, observation_keys=observation_keys)
                for _ in range(parity["self_replay_count"])]
    controller = _json(run_dir / "controller_contract.json")
    expected_speed = controller["gripper_speed"]
    candidate_records: list[dict[str, Any]] = []
    self_records: list[dict[str, Any]] = []
    replay_records: list[dict[str, Any]] = []
    import h5py  # type: ignore
    try:
        with h5py.File(derived_path, "r") as handle:
            for trajectory_id in validation_ids:
                demo = handle[f"data/{trajectory_id}"]
                states, actions = np.asarray(demo["states"]), np.asarray(demo["actions"])
                xml = _model_xml(demo)
                for timestep in range(len(actions) - 1):
                    predictions = []
                    for adapter in adapters:
                        adapter.restore(states[timestep], xml)
                        base = getattr(adapter.environment, "env", adapter.environment)
                        grippers = base.robots[0].gripper
                        gripper = grippers.get("right") if isinstance(grippers, dict) else grippers
                        if float(gripper.speed) != expected_speed:
                            raise RuntimeError("gripper speed changed before teacher-forced action")
                        adapter.step(actions[timestep])
                        predictions.append(adapter.sim_state())
                    candidate_records.append(state_error(predictions[0], states[timestep + 1]))
                    for prediction in predictions[1:]:
                        self_records.append(state_error(prediction, predictions[0]))
                success_repetitions, q99_values = [], []
                if "dones" in demo and len(demo["dones"]) > 0:
                    expected_success = bool(np.asarray(demo["dones"])[-1])
                    success_label_source = "source_dones_terminal"
                    success_label_recorded = True
                else:
                    required_attrs = {
                        "hispa_success_label", "hispa_success_label_source", "hispa_success_label_recorded"
                    }
                    if not required_attrs.issubset(demo.attrs):
                        raise RuntimeError(f"{trajectory_id} has no provenance-qualified success label")
                    expected_success = bool(demo.attrs["hispa_success_label"])
                    success_label_source = str(demo.attrs["hispa_success_label_source"])
                    success_label_recorded = bool(demo.attrs["hispa_success_label_recorded"])
                    if (success_label_source != "success_only_corpus_plus_terminal_transition_detector"
                            or success_label_recorded or not expected_success):
                        raise RuntimeError(f"{trajectory_id} has invalid derived success provenance")
                for repetition in range(2):
                    adapter = adapters[repetition]
                    adapter.restore(states[0], xml)
                    deviations: list[float] = []
                    for timestep, action in enumerate(actions):
                        adapter.step(action)
                        if timestep + 1 < len(states):
                            deviations.append(state_error(adapter.sim_state(), states[timestep + 1])["linf"])
                    success_repetitions.append(adapter.success())
                    q99_values.append(float(np.quantile(deviations, 0.99)))
                    base = getattr(adapter.environment, "env", adapter.environment)
                    grippers = base.robots[0].gripper
                    gripper = grippers.get("right") if isinstance(grippers, dict) else grippers
                    if float(gripper.speed) != expected_speed:
                        raise RuntimeError("gripper speed changed after full replay")
                replay_records.append({"trajectory_id": trajectory_id, "expected_success": expected_success,
                                       "success_label_source": success_label_source,
                                       "success_label_recorded": success_label_recorded,
                                       "replayed_success": success_repetitions[0],
                                       "success_repetition_1": success_repetitions[0],
                                       "success_repetition_2": success_repetitions[1],
                                       "q99_state_deviation": max(q99_values)})
    finally:
        for adapter in adapters:
            adapter.close()
    candidate = summarize_errors(candidate_records, parity["minimum_transition_count"])
    self_summary = summarize_errors(self_records, parity["minimum_transition_count"])
    transition = qualify_transition_distribution(candidate, self_summary, parity)
    component_errors = np.asarray([item["per_component_absolute_error"] for item in candidate_records], dtype=np.float64)
    transition["per_component"] = {
        "maximum_absolute_error": component_errors.max(axis=0).tolist(),
        "mean_absolute_error": component_errors.mean(axis=0).tolist(),
        "rmse": np.sqrt(np.mean(np.square(component_errors), axis=0)).tolist(),
    }
    transition["complete_transition_coverage"] = len(candidate_records)
    replay = qualify_full_replay(replay_records, self_summary.q99_linf, parity)
    observation = _observation_runtime_validation(derived_path, validation_ids[0], derivation)
    record = provenance(ROOT, config.raw, source_manifest["sha256_first"], derivation["derived_sha256_first"],
                        run_dir.name, "python -m hispa.cli.phase2 run-parity --config configs/phase2.yaml")
    write_artifact(run_dir / "transition_metrics.json", transition, record)
    write_artifact(run_dir / "self_replay_metrics.json", {"summary": vars(self_summary), "instance_count": len(adapters)}, record)
    write_artifact(run_dir / "full_replay_metrics.json", replay | {"trajectories": replay_records}, record)
    write_artifact(run_dir / "success_determinism.json", {"all_labels_identical": replay["deterministic_success"], "passed": replay["deterministic_success"]}, record)
    write_artifact(run_dir / "observation_runtime_validation.json", observation, record)
    write_artifact(run_dir / "observation_runtime_dependency_graph.json", observation["dependency_graph"], record)
    decision = "PASS" if transition["passed"] and replay["passed"] and observation["passed"] else "FAIL"
    write_artifact(run_dir / "phase2_parity_decision.json", {
        "decision": decision, "scientific_evidence": True, "authorization_transition": "reference",
        "g0_authorized": False, "reference_qualification_required": True,
    }, record)
    write_hash_ledger(run_dir)
    audit_run(run_dir, ROOT, config.raw, final=False)
    return {"decision": decision, "run_id": run_dir.name, "run_directory": str(run_dir)}


def _checkpoint_candidates(training_root: Path) -> list[tuple[int, Path]]:
    pattern = re.compile(r"model_epoch_(\d+)(?:_.*)?\.pth$")
    records: list[tuple[int, Path]] = []
    for path in training_root.rglob("*.pth"):
        match = pattern.match(path.name)
        if match:
            records.append((int(match.group(1)), path))
    if not records:
        raise RuntimeError("training produced no periodic BC-RNN checkpoints")
    return sorted(records)


def _trajectory_validation_records(candidates: list[tuple[int, Path]]) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """Evaluate every periodic checkpoint over every complete validation trajectory."""
    import torch  # type: ignore
    from torch.utils.data import DataLoader, Subset  # type: ignore
    import robomimic.utils.file_utils as FileUtils  # type: ignore
    import robomimic.utils.train_utils as TrainUtils  # type: ignore

    first_dict = FileUtils.load_dict_from_checkpoint(str(candidates[0][1]))
    config, _ = FileUtils.config_from_checkpoint(ckpt_dict=first_dict)
    shape_meta = first_dict["shape_metadata"]
    validset = TrainUtils.dataset_factory(config, shape_meta["all_obs_keys"],
                                          filter_by_attribute=config.train.hdf5_validation_filter_key)
    if len(validset.demos) != 30:
        raise RuntimeError("reference checkpoint selection did not load exactly 30 validation trajectories")
    records: list[dict[str, Any]] = []
    detail: dict[str, list[float]] = {}
    for epoch, checkpoint in candidates:
        rollout_policy, checkpoint_dict = FileUtils.policy_from_checkpoint(ckpt_path=str(checkpoint), verbose=False)
        if checkpoint_dict["config"] != first_dict["config"]:
            raise RuntimeError("reference checkpoint configuration mutated during training")
        losses: list[float] = []
        model = rollout_policy.policy
        with torch.no_grad():
            for trajectory_id in validset.demos:
                indices = [index for index, demo_id in validset._index_to_demo_id.items() if demo_id == trajectory_id]
                loader = DataLoader(Subset(validset, indices), batch_size=config.train.batch_size,
                                    shuffle=False, num_workers=0, drop_last=False)
                log = TrainUtils.run_epoch(model=model, data_loader=loader, epoch=epoch, validate=True,
                                           num_steps=None, obs_normalization_stats=rollout_policy.obs_normalization_stats)
                if "Loss" not in log or not np.isfinite(float(log["Loss"])):
                    raise RuntimeError("trajectory-level checkpoint validation loss is missing or non-finite")
                losses.append(float(log["Loss"]))
        value = float(np.mean(losses))
        records.append({"epoch": epoch, "trajectory_validation_loss": value, "checkpoint": str(checkpoint)})
        detail[str(epoch)] = losses
    return records, detail


def _initial_state_manifest(
    env_metadata: dict[str, Any], seeds: list[int], observation_keys: tuple[str, ...]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    private: list[dict[str, Any]] = []
    public: list[dict[str, Any]] = []
    for index, seed in enumerate(seeds):
        adapter = RobosuiteAdapter.build(env_metadata, observation_keys=observation_keys, seed=seed)
        try:
            base = getattr(adapter.environment, "env", adapter.environment)
            adapter.reset()
            state = adapter.sim_state()
            xml = base.sim.model.get_xml()
            item = {"index": index, "seed": seed, "state": state.tolist(), "model_xml": xml}
            private.append(item)
            public.append({"index": index, "seed": seed,
                           "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
                           "xml_sha256": hashlib.sha256(xml.encode()).hexdigest()})
        finally:
            adapter.close()
    return private, public


def _evaluate_reference(
    checkpoint: Path,
    env_metadata: dict[str, Any],
    initial_states: list[dict[str, Any]],
    horizon: int,
    observation_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    from robomimic.utils.file_utils import policy_from_checkpoint  # type: ignore
    policy, _ = policy_from_checkpoint(ckpt_path=str(checkpoint), verbose=False)
    adapter = RobosuiteAdapter.build(env_metadata, observation_keys=observation_keys)
    records: list[dict[str, Any]] = []
    try:
        for initial in initial_states:
            observation = adapter.restore(np.asarray(initial["state"], dtype=np.float64), initial["model_xml"])
            policy.start_episode()
            arm_actions: list[list[float]] = []
            gripper_commands: list[float] = []
            numerical_failure = False
            for _ in range(horizon):
                raw_action = np.asarray(policy(ob=observation), dtype=np.float64).reshape(-1)
                if raw_action.size != 7 or not np.isfinite(raw_action).all():
                    numerical_failure = True
                    break
                arm = validate_arm_action(raw_action[:6])
                gripper = normalize_gripper_action(float(raw_action[6]))
                applied = np.concatenate((arm, [gripper]))
                observation, _, _, _ = adapter.step(applied)
                arm_actions.append(arm.tolist())
                gripper_commands.append(gripper)
                if adapter.success():
                    break
            records.append({"index": initial["index"], "success": adapter.success(),
                            "arm_actions": arm_actions, "gripper_commands": gripper_commands,
                            "numerical_failure": numerical_failure, "evaluator_clipping": False})
    finally:
        adapter.close()
    return records


def run_reference(config: Phase2Config, run_id: str) -> dict[str, Any]:
    validate_phase2_prerequisite(ROOT, config)
    current_runtime = validate_runtime_lock(config.section("runtime"))
    run_dir = ROOT / "artifacts" / "phase2" / "runs" / run_id
    parity_decision = audit_run(run_dir, ROOT, config.raw, final=False)
    if parity_decision.get("decision") != "PASS":
        raise RuntimeError("reference training is forbidden until real parity evidence passes")
    source_manifest = _json(run_dir / "source_dataset_manifest.json")
    derivation = _json(run_dir / "derivation_manifest.json")
    schema_path = ROOT / "artifacts" / "phase1" / "runs" / derivation["derived_phase1_run_id"] / "observation_schema.json"
    features = load_feature_spec(schema_path, config.section("derivation")["expected_dimension"])
    observation_keys = tuple(field["identifier"] for field in features)
    current_runtime_hash = hashlib.sha256(json.dumps(current_runtime, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if current_runtime_hash != derivation["runtime_manifest_hash"]:
        raise RuntimeError("reference runtime differs from the complete parity runtime lock")
    derived_path = Path(derivation["derived_path"])
    if not derived_path.is_file():
        raw_path = acquire_raw_corpus(config.section("source_dataset"), _cache_root() / "source")
        corpus = inspect_raw_corpus(raw_path, config.section("source_dataset"))
        derived_path, regenerated_hash = derive_twice(
            corpus, _cache_root() / "derived", features,
            lambda: RobosuiteAdapter.build(corpus.environment_metadata, observation_keys=observation_keys),
            {key: value for key, value in derivation.items() if key not in {
                "provenance", "derived_path", "derived_sha256_first", "derived_sha256_second",
                "byte_identical", "derived_phase1_run_id", "feature_family_count", "dimension",
                "success_label_summary",
            }},
        )
        if regenerated_hash != derivation["derived_sha256_first"]:
            raise RuntimeError("fresh-clone Route B regeneration differs from the parity dataset")
    derived_path = derived_path.resolve(strict=True)
    if sha256_file(derived_path) != derivation["derived_sha256_first"]:
        raise RuntimeError("derived dataset must be regenerated or hash-verified before reference training")
    reference = config.section("reference")
    schema_run = ROOT / "artifacts" / "phase1" / "runs" / derivation["derived_phase1_run_id"]
    schema = _json(schema_run / "observation_schema.json")
    work = _cache_root() / "reference" / run_id
    if work.exists():
        raise RuntimeError("refusing to overwrite an existing reference training workspace")
    generated = generate_upstream_bc_rnn_config(work / "generated", derived_path.parent)
    training_root = work / "training"
    overrides = {
        "train.data": str(derived_path),
        "train.hdf5_filter_key": "train",
        "train.hdf5_validation_filter_key": "valid",
        "train.output_dir": str(training_root),
        "train.seed": reference["seed"],
        "observation.modalities.obs.low_dim": schema["ordered_keys"],
        "experiment.save.enabled": True,
        "experiment.rollout.enabled": False,
    }
    recipe_dir = work / "recipe"
    write_frozen_recipe(recipe_dir, generated, overrides, reference["allowed_overrides"])
    frozen_config = recipe_dir / "frozen_bc_rnn_config.json"
    from robomimic.config import config_factory  # type: ignore
    frozen_payload = _json(frozen_config)
    frozen_runtime_config = config_factory(frozen_payload["algo_name"], dic=frozen_payload)
    if list(frozen_runtime_config.all_obs_keys) != schema["ordered_keys"]:
        raise RuntimeError("Robomimic canonical loader order differs from the regenerated 55-D schema")
    result = subprocess.run(training_command(frozen_config), text=True, capture_output=True)
    (work / "reference_training_stdout.txt").write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    if result.returncode or "run failed with error" in result.stdout:
        raise RuntimeError("pinned Robomimic BC-RNN training failed")
    checkpoints, per_trajectory_losses = _trajectory_validation_records(_checkpoint_candidates(training_root))
    selected = select_checkpoint(checkpoints)
    source_checkpoint = Path(selected["checkpoint"])
    checkpoint = run_dir / "reference_policy.pth"
    _atomic_copy(source_checkpoint, checkpoint)
    checkpoint_manifest = validate_checkpoint(checkpoint, reference["maximum_checkpoint_bytes"])
    seeds = paired_initial_state_seeds(reference["seed"], reference["rollout_count"])
    env_metadata = _json(run_dir / "source_dataset_manifest.json")["environment_metadata"]
    private_states, public_states = _initial_state_manifest(env_metadata, seeds, observation_keys)
    horizon = frozen_payload.get("experiment", {}).get("rollout", {}).get("horizon")
    if not isinstance(horizon, int) or horizon <= 0:
        raise RuntimeError("upstream BC-RNN recipe does not declare a positive evaluation horizon")
    repetitions = [
        _evaluate_reference(checkpoint, env_metadata, private_states, horizon, observation_keys)
        for _ in range(reference["repeat_count"])
    ]
    qualification = qualify_reference(repetitions, reference)
    for name in ("upstream_bc_rnn_config.json", "bc_rnn_override_patch.json", "frozen_bc_rnn_config.json", "reference_recipe_manifest.json"):
        _atomic_copy(recipe_dir / name, run_dir / name)
    record = provenance(ROOT, config.raw, source_manifest["sha256_first"], derivation["derived_sha256_first"],
                        run_id, f"python -m hispa.cli.phase2 run-reference --run-id {run_id}")
    write_artifact(run_dir / "reference_training_curves.json", {"checkpoint_candidates": checkpoints,
                                                                  "selection": selected,
                                                                  "per_trajectory_validation_losses": per_trajectory_losses,
                                                                  "selection_policy": reference["checkpoint_selection"]}, record)
    write_artifact(run_dir / "checkpoint_manifest.json", checkpoint_manifest | {
        "selection_epoch": selected["epoch"], "selection_validation_loss": selected["trajectory_validation_loss"]}, record)
    write_artifact(run_dir / "paired_state_manifest.json", {"seed_sequence": reference["seed"], "states": public_states,
                                                              "independent_of_dataset_test_trajectories": True}, record)
    write_artifact(run_dir / "reference_qualification.json", qualification | {"repetitions": repetitions}, record)
    decision = "PASS" if qualification["passed"] else "FAIL"
    write_artifact(run_dir / "g0_decision.json", {"decision": decision, "scientific_evidence": True,
                                                   "authorization_transition": "g0", "g0_authorized": False,
                                                   "g1_authorized": False, "training_authorized": False,
                                                   "all_conditions_conjunctive": True,
                                                   "base_commit": repository_commit(ROOT)}, record)
    _atomic_text(run_dir / "phase2_report.md",
        f"# Phase 2 G0 Qualification\n\nDecision: **{decision}**\n\n"
        "The Route B dataset was regenerated twice, requalified under Phase 1, and evaluated only on the validation split. "
        "Official authorization flags remain unchanged pending an independent audit.\n")
    write_hash_ledger(run_dir)
    audit_run(run_dir, ROOT, config.raw, final=True)
    return {"decision": decision, "run_id": run_id, "run_directory": str(run_dir),
            "checkpoint": str(checkpoint), "checkpoint_hash": checkpoint_manifest["sha256"]}


def push_run(config: Phase2Config, run_id: str) -> dict[str, Any]:
    run_dir = ROOT / "artifacts" / "phase2" / "runs" / run_id
    decision = audit_run(run_dir, ROOT, config.raw)
    prerequisite = _json(run_dir / "phase2_prerequisite.json")
    final = (run_dir / "g0_decision.json").exists()
    label = f"finalize G0 {decision['decision']}" if final else "record runtime parity"
    message = f"evidence(phase2): {label} {run_id}"
    evidence = config.section("evidence")
    paths = [path for path in run_dir.iterdir() if path.is_file()]
    derived_phase1 = prerequisite.get("derived_phase1_run_id")
    if not final and derived_phase1:
        phase1_dir = ROOT / "artifacts" / "phase1" / "runs" / derived_phase1
        phase1_commit = push_evidence(
            ROOT, [path for path in phase1_dir.iterdir() if path.is_file()],
            repository_url=evidence["repository_url"], branch=evidence["branch"],
            token_env=evidence["token_env"], maximum_blob_bytes=evidence["maximum_blob_bytes"],
            base_commit=prerequisite["base_commit"],
            message=f"evidence(phase1): lock Route B v1.5.1-derived dataset {derived_phase1}",
        )
        base_commit = phase1_commit
    else:
        base_commit = _json(run_dir / "g0_decision.json").get("base_commit") if final else prerequisite["base_commit"]
    commit = push_evidence(ROOT, paths, repository_url=evidence["repository_url"], branch=evidence["branch"],
                           token_env=evidence["token_env"], maximum_blob_bytes=evidence["maximum_blob_bytes"],
                           base_commit=base_commit, message=message)
    repository_web = evidence["repository_url"].removesuffix(".git")
    return {"commit": commit, "commit_url": f"{repository_web}/commit/{commit}",
            "evidence_url": f"{repository_web}/tree/{commit}/artifacts/phase2/runs/{run_id}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")
    for name in ("prepare-route-b", "run-parity"):
        command = subparsers.add_parser(name)
        command.add_argument("--config", type=Path, default=CONFIG_PATH)
    reference_parser = subparsers.add_parser("run-reference")
    reference_parser.add_argument("--run-id", required=True)
    audit_parser = subparsers.add_parser("audit-run")
    audit_parser.add_argument("run_directory", type=Path)
    push_parser = subparsers.add_parser("push-evidence")
    push_parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    if args.command is None:
        print(json.dumps({"mode": "implementation", "decision": "READY_FOR_KAGGLE_EXECUTION"}, sort_keys=True))
        return 0
    config_path = getattr(args, "config", CONFIG_PATH)
    config = Phase2Config.from_file(config_path.resolve())
    try:
        if args.command == "prepare-route-b":
            result = prepare_route_b(config)
        elif args.command == "run-parity":
            result = run_parity(config)
        elif args.command == "run-reference":
            result = run_reference(config, args.run_id)
        elif args.command == "audit-run":
            result = audit_run(args.run_directory.resolve(), ROOT, config.raw)
        elif args.command == "push-evidence":
            result = push_run(config, args.run_id)
        else:
            raise AssertionError(args.command)
    except Exception as error:
        print(json.dumps({"decision": "INVALID", "error_type": type(error).__name__, "error": str(error)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

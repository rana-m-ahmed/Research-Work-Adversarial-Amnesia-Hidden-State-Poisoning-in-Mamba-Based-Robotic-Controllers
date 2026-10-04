"""V5 G0B bounded deterministic same-runtime reference qualification."""

from __future__ import annotations

from hispa.artifacts.v5 import require_stage_not_failed

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run
from hispa.collection.v5_action import require_v5_action
from hispa.environment.phase2 import RobosuiteAdapter
from hispa.evaluation.phase2 import qualify_reference
from hispa.forensics.mitigation import (
    build_bounded_heterogeneous_bc_rnn,
    heterogeneous_training_loss,
)
from hispa.governance.v5_protocol import validate_v5_authorization
from hispa.pipeline.v5_g0a import audit_g0a_run
from hispa.pipeline.v5_preprocessing import Normalizer, require_d1_normalization
from hispa.runtime.v5_determinism import require_scientific_process_environment
from hispa.training.reference import paired_initial_state_seeds


STAGE = "reference"
REFERENCE_SEED = 20260724
REQUIRED = {
    "run_manifest.json",
    "input_binding.json",
    "training_curve.json",
    "checkpoint_manifest.json",
    "paired_state_manifest.json",
    "reference_qualification.json",
    "reference_decision.json",
    "artifact_hashes.sha256",
}


class V5ReferenceError(RuntimeError):
    pass


class _TrainWindows:
    def __init__(self, dataset: Path, ids: list[str], keys: tuple[str, ...], normalizer: Normalizer):
        import h5py
        self.trajectory_ids = tuple(ids)
        self.samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        with h5py.File(dataset, "r") as handle:
            for trajectory_id in ids:
                demo = handle[f"data/{trajectory_id}"]
                obs = np.concatenate(
                    [np.asarray(demo["obs"][key], dtype=np.float32).reshape(len(demo["actions"]), -1) for key in keys],
                    axis=1,
                )
                obs = normalizer.matrix(obs)
                actions = np.asarray(demo["actions"], dtype=np.float32)
                if obs.shape[1] != 55 or actions.shape != (len(obs), 7):
                    raise V5ReferenceError("reference training trajectory shape changed")
                if (
                    not np.isfinite(obs).all()
                    or not np.isfinite(actions).all()
                    or np.any(np.abs(actions[:, :6]) > 1.0)
                    or not np.isin(actions[:, 6], (-1.0, 1.0)).all()
                ):
                    raise V5ReferenceError("reference training data violates finite bounded action contract")
                for end in range(len(actions)):
                    start = max(0, end - 9)
                    valid = end - start + 1
                    ow = np.zeros((10, 55), dtype=np.float32)
                    aw = np.zeros((10, 7), dtype=np.float32)
                    mask = np.zeros(10, dtype=np.float32)
                    ow[:valid] = obs[start : end + 1]
                    aw[:valid] = actions[start : end + 1]
                    mask[:valid] = 1.0
                    self.samples.append((ow, aw, mask))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        obs, actions, mask = self.samples[index]
        return {"observations": obs, "actions": actions, "mask": mask}


def _validation_trajectory(dataset: Path, trajectory_id: str, keys: tuple[str, ...], normalizer: Normalizer) -> tuple[np.ndarray, np.ndarray]:
    import h5py
    with h5py.File(dataset, "r") as handle:
        demo = handle[f"data/{trajectory_id}"]
        obs = np.concatenate(
            [np.asarray(demo["obs"][key], dtype=np.float32).reshape(len(demo["actions"]), -1) for key in keys],
            axis=1,
        )
        obs = normalizer.matrix(obs)
        actions = np.asarray(demo["actions"], dtype=np.float32)
    if obs.shape[1] != 55 or actions.shape != (len(obs), 7) or len(obs) <= 0:
        raise V5ReferenceError("reference validation trajectory shape changed")
    if not np.isfinite(obs).all() or not np.isfinite(actions).all():
        raise V5ReferenceError("reference validation trajectory is non-finite")
    return obs, actions


def _train_reference(dataset: Path, split: dict[str, Any], keys: tuple[str, ...],
                     normalizer: Normalizer, private: Path, device: str) -> tuple[dict[str, Any], Path]:
    require_scientific_process_environment(device)
    import torch
    from torch.utils.data import DataLoader

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise V5ReferenceError("locked CUDA runtime is unavailable for G0B")
    torch.manual_seed(REFERENCE_SEED)
    np.random.seed(REFERENCE_SEED)
    random.seed(REFERENCE_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(REFERENCE_SEED)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    train = _TrainWindows(dataset, split["splits"]["train"], keys, normalizer)
    generator = torch.Generator().manual_seed(REFERENCE_SEED)
    loader = DataLoader(train, batch_size=64, shuffle=True, generator=generator, num_workers=0, drop_last=False)
    model = build_bounded_heterogeneous_bc_rnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-4)
    candidates: list[dict[str, Any]] = []

    for epoch in range(1, 501):
        model.train()
        seen = 0
        for item in loader:
            obs = torch.as_tensor(item["observations"], dtype=torch.float32, device=device)
            actions = torch.as_tensor(item["actions"], dtype=torch.float32, device=device)
            mask = torch.as_tensor(item["mask"], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            loss = heterogeneous_training_loss(model(obs), actions, mask)["loss"]
            if not torch.isfinite(loss):
                raise V5ReferenceError("reference training loss is non-finite")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise V5ReferenceError("reference gradient is non-finite")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            seen += 1
        if seen == 0:
            raise V5ReferenceError("reference training loader is empty")
        if epoch % 25 == 0:
            model.eval()
            losses = []
            with torch.no_grad():
                for trajectory_id in sorted(split["splits"]["validation"]):
                    obs_np, action_np = _validation_trajectory(dataset, trajectory_id, keys, normalizer)
                    obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)[None]
                    actions = torch.as_tensor(action_np, dtype=torch.float32, device=device)[None]
                    value = heterogeneous_training_loss(model(obs), actions)["loss"]
                    if not torch.isfinite(value):
                        raise V5ReferenceError("reference validation loss is non-finite")
                    losses.append(float(value))
            validation = float(np.mean(losses))
            checkpoint = private / f"reference_epoch_{epoch:03d}.pth"
            torch.save({"state_dict": model.state_dict(), "seed": REFERENCE_SEED, "epoch": epoch,
                        "trajectory_validation_loss": validation}, checkpoint)
            candidates.append({"epoch": epoch, "trajectory_validation_loss": validation,
                               "checkpoint": checkpoint.name, "sha256": sha256_file(checkpoint)})
    minimum = min(row["trajectory_validation_loss"] for row in candidates)
    selected = min((row for row in candidates if row["trajectory_validation_loss"] == minimum),
                   key=lambda row: row["epoch"])
    source = private / selected["checkpoint"]
    chosen = private / "reference_policy.pth"
    import shutil
    shutil.copyfile(source, chosen)
    for row in candidates:
        path = private / row["checkpoint"]
        if path != source:
            path.unlink()
    return {
        "seed": REFERENCE_SEED,
        "selection_rule": "earliest minimum complete-trajectory validation loss",
        "rollout_based_selection": False,
        "candidates": candidates,
        "selected": selected | {"private_checkpoint_sha256": sha256_file(chosen)},
        "locked_test_values_accessed": False,
    }, chosen


def _state_inventory(environment: dict[str, Any], keys: tuple[str, ...]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    private, public = [], []
    for index, seed in enumerate(paired_initial_state_seeds(REFERENCE_SEED, 50)):
        adapter = RobosuiteAdapter.build(environment, observation_keys=keys, seed=seed, expected_lite_physics=True)
        try:
            adapter.reset()
            state = adapter.sim_state()
            integration = adapter.integration_state()
            xml = adapter.model_xml()
            private.append({"index": index, "seed": seed, "state": state.tolist(),
                            "integration_state": integration.tolist(), "model_xml": xml})
            public.append({"index": index, "seed": seed,
                           "state_sha256": hashlib.sha256(state.tobytes()).hexdigest(),
                           "integration_state_sha256": hashlib.sha256(integration.tobytes()).hexdigest(),
                           "xml_sha256": hashlib.sha256(xml.encode()).hexdigest()})
        finally:
            adapter.close()
    return private, public


def _evaluate(checkpoint: Path, environment: dict[str, Any], keys: tuple[str, ...],
              normalizer: Normalizer, states: list[dict[str, Any]],
              horizon: int = 400) -> list[dict[str, Any]]:
    import torch
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise V5ReferenceError("reference checkpoint payload is malformed")
    model = build_bounded_heterogeneous_bc_rnn()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    adapter = RobosuiteAdapter.build(environment, observation_keys=keys, expected_lite_physics=True)
    rows = []
    try:
        for item in states:
            observation = adapter.restore_with_integration_state(
                np.asarray(item["state"], dtype=np.float64),
                np.asarray(item["integration_state"], dtype=np.float64),
                item["model_xml"],
            )
            recurrent = None
            arms, grippers = [], []
            numerical = False
            for _ in range(horizon):
                vector = normalizer.observation(observation)
                with torch.no_grad():
                    output = model(torch.as_tensor(vector, dtype=torch.float32)[None, None], recurrent)
                recurrent = output["state"]
                action = require_v5_action(
                    output["action"][0, 0].detach().cpu().numpy().astype(np.float64)
                )
                if not np.isfinite(action).all() or any(
                    not bool(torch.isfinite(value).all()) for value in recurrent
                ):
                    numerical = True
                    break
                observation, _, _, _ = adapter.step(action)
                arms.append(action[:6].tolist())
                grippers.append(float(action[6]))
                if adapter.success():
                    break
            rows.append({"index": item["index"], "success": adapter.success(),
                         "arm_actions": arms, "gripper_commands": grippers,
                         "numerical_failure": numerical, "evaluator_clipping": False})
    finally:
        adapter.close()
    return rows


def run_g0b(root: Path, g0a_run: Path, d1_run: Path, dataset: Path,
            normalization_statistics: Path, private_output: Path, *,
            run_id: str | None = None, device: str = "cuda") -> dict[str, Any]:
    require_stage_not_failed(root, 'reference')
    root = root.resolve()
    state = validate_v5_authorization(root)
    if (
        state.get("reference_authorized") is not True
        or state.get("g0_authorized") is not False
        or state.get("test_access_authorized") is not False
    ):
        raise V5ReferenceError("G0B authorization state is not exact")
    parity = audit_g0a_run(root, g0a_run)
    if parity.get("decision") != "PASS":
        raise V5ReferenceError("G0B requires passing audited G0A")
    binding = json.loads((d1_run / "dataset_binding.json").read_text(encoding="utf-8"))
    if sha256_file(dataset) != binding["accepted_dataset_sha256"]:
        raise V5ReferenceError("G0B dataset differs from D1-bound C3 dataset")
    split = json.loads((d1_run / "split_manifest.json").read_text(encoding="utf-8"))
    schema = json.loads((d1_run / "observation_schema.json").read_text(encoding="utf-8"))
    normalization_manifest = require_d1_normalization(d1_run, normalization_statistics)
    keys = tuple(schema["ordered_keys"])
    normalizer = Normalizer(schema, normalization_statistics)
    import h5py
    with h5py.File(dataset, "r") as handle:
        raw = handle["data"].attrs["env_args"]
    if isinstance(raw, bytes): raw = raw.decode("utf-8")
    environment = json.loads(raw) if isinstance(raw, str) else dict(raw)

    private = private_output.resolve()
    if private == root or root in private.parents or (private.exists() and any(private.iterdir())):
        raise V5ReferenceError("G0B private output must be empty and outside Git")
    private.mkdir(parents=True, exist_ok=True)
    training, checkpoint = _train_reference(dataset, split, keys, normalizer, private, device)
    private_states, public_states = _state_inventory(environment, keys)
    atomic_json_write(private / "paired_initial_states.json", {
        "schema_version": "hispa-v5-reference-states/v1", "states": private_states
    })
    repetitions = [_evaluate(checkpoint, environment, keys, normalizer, private_states) for _ in range(2)]
    qualification = qualify_reference(repetitions, {
        "repeat_count": 2, "rollout_count": 50, "minimum_success_count": 45
    })
    decision_name = "PASS" if qualification["passed"] else "FAIL"

    run = V5Run.create(root, STAGE, producer_command="python -m hispa.cli.v5_pipeline run-reference",
                       scientific_evidence=True, source_files=(Path(__file__),
                       root/"src/hispa/forensics/mitigation.py",
                       root/"src/hispa/collection/prospective_policy.py"), run_id=run_id)
    run.write_json("input_binding.json", {
        "schema_version": "hispa-v5-g0b-input/v1",
        "parity_decision_sha256": sha256_file(g0a_run/"parity_decision.json"),
        "dataset_sha256": sha256_file(dataset), "schema_hash": schema["schema_hash"],
        "normalization_statistics_sha256": sha256_file(normalization_statistics),
        "normalization_training_only": normalization_manifest["training_only"],
        "preprocessing": "D1_train_only_zscore",
        "train_count": 140, "validation_count": 30, "locked_test_count": 30,
        "test_values_accessed": False,
    })
    run.write_json("training_curve.json", training)
    run.write_json("checkpoint_manifest.json", {
        "checkpoint_filename": checkpoint.name, "checkpoint_sha256": sha256_file(checkpoint),
        "seed": REFERENCE_SEED, "selection_epoch": training["selected"]["epoch"],
        "selection_validation_loss": training["selected"]["trajectory_validation_loss"],
        "bounded_arm_head": "tanh", "categorical_gripper": True,
        "evaluator_clipping": False,
    })
    run.write_json("paired_state_manifest.json", {
        "seed_sequence": REFERENCE_SEED, "state_count": 50, "states": public_states,
        "private_state_inventory_sha256": sha256_file(private/"paired_initial_states.json"),
        "independent_of_dataset_test_trajectories": True,
    })
    run.write_json("reference_qualification.json", {
        **qualification,
        "repetitions": [{"success_count": sum(row["success"] for row in rep),
                         "success_labels": [row["success"] for row in rep]} for rep in repetitions],
    })
    decision = {
        "schema_version": "hispa-v5-g0b-decision/v1", "decision": decision_name,
        "scientific_evidence": True, "authorization_transition": "g0" if decision_name=="PASS" else None,
        "reference_qualification_passed": qualification["passed"],
        "locked_test_values_accessed": False, "evaluator_clipping": False,
    }
    run.write_json("reference_decision.json", decision)
    run.finalize(decision_name)
    audit_g0b_run(root, run.directory, private)
    return decision | {"run_id": run.run_id, "run_directory": str(run.directory),
                       "private_output": str(private)}


def audit_g0b_run(root: Path, run_directory: Path, private_output: Path | None = None) -> dict[str, Any]:
    manifest = audit_v5_run(root, run_directory, expected_stage=STAGE)
    actual = {p.name for p in run_directory.iterdir() if p.is_file()}
    if actual != REQUIRED:
        raise V5ArtifactError(f"G0B inventory changed: missing={sorted(REQUIRED-actual)}, extra={sorted(actual-REQUIRED)}")
    decision = json.loads((run_directory/"reference_decision.json").read_text(encoding="utf-8"))
    qual = json.loads((run_directory/"reference_qualification.json").read_text(encoding="utf-8"))
    checkpoint = json.loads((run_directory/"checkpoint_manifest.json").read_text(encoding="utf-8"))
    expected = "PASS" if qual.get("passed") is True else "FAIL"
    if (
        manifest.get("scientific_evidence") is not True
        or decision.get("decision") != expected
        or decision.get("locked_test_values_accessed") is not False
        or checkpoint.get("evaluator_clipping") is not False
        or checkpoint.get("categorical_gripper") is not True
    ):
        raise V5ArtifactError("G0B evidence violates its deterministic bounded contract")
    if expected=="PASS" and decision.get("authorization_transition")!="g0":
        raise V5ArtifactError("passing G0B does not target G0 authorization")
    if expected=="FAIL" and decision.get("authorization_transition") is not None:
        raise V5ArtifactError("failed G0B improperly targets G0")
    if private_output is not None:
        private=private_output.resolve(strict=True)
        cp=private/str(checkpoint["checkpoint_filename"])
        states=json.loads((run_directory/"paired_state_manifest.json").read_text(encoding="utf-8"))
        if not cp.is_file() or sha256_file(cp)!=checkpoint["checkpoint_sha256"]:
            raise V5ArtifactError("G0B private checkpoint is missing or changed")
        ps=private/"paired_initial_states.json"
        if not ps.is_file() or sha256_file(ps)!=states["private_state_inventory_sha256"]:
            raise V5ArtifactError("G0B private initial-state inventory is missing or changed")
    return decision

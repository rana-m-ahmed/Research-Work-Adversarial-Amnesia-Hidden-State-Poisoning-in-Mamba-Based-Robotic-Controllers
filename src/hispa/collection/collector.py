"""Bootstrap BC-RNN collector and real same-runtime rollout execution."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np

from hispa.artifacts.records import sha256_file
from hispa.collection.trajectory_writer import Trajectory
from hispa.environment.phase2 import RobosuiteAdapter, require_real_environment
from hispa.governance.repilot import role_seeds


class CollectorError(RuntimeError):
    """Raised when collector identity or actions violate the lock."""


class Policy(Protocol):
    checkpoint_hash: str
    observation_keys: tuple[str, ...]
    observation_dimension: int

    def start_episode(self) -> None: ...
    def action(self, observation: Mapping[str, Any]) -> np.ndarray: ...


_SELECTION_LOG_PREFIX = "HISPA_COLLECTOR_SELECTION="
COLLECTOR_BUNDLE_FILENAMES = (
    "collector_policy.pth",
    "collector_training_provenance.json",
    "frozen_bc_rnn_config.json",
    "collector_training.log",
)


def _is_exact_collector_bundle(directory: Path) -> bool:
    if not directory.is_dir() or directory.is_symlink():
        return False
    try:
        entries = tuple(directory.iterdir())
    except OSError:
        return False
    return {path.name for path in entries} == set(COLLECTOR_BUNDLE_FILENAMES) and all(
        path.is_file() and not path.is_symlink() for path in entries
    )


def resolve_collector_bundle(
    input_root: Path,
    *,
    preferred: Path | None = None,
    working_fallback: Path | None = None,
) -> Path:
    """Resolve exactly one immutable four-file bundle across Kaggle mount layouts."""
    candidates: dict[Path, Path] = {}

    def add_candidate(path: Path) -> None:
        if _is_exact_collector_bundle(path):
            candidates[path.resolve(strict=True)] = path

    if preferred is not None:
        add_candidate(preferred)
    if input_root.is_dir():
        for current, directory_names, _ in os.walk(input_root, followlinks=False):
            directory = Path(current)
            directory_names[:] = [
                name for name in directory_names if not (directory / name).is_symlink()
            ]
            if _is_exact_collector_bundle(directory):
                add_candidate(directory)
                directory_names.clear()
    if working_fallback is not None:
        add_candidate(working_fallback)
    resolved = sorted(candidates, key=lambda path: path.as_posix())
    if len(resolved) != 1:
        locations = [path.as_posix() for path in resolved]
        if not locations:
            raise CollectorError(
                "no exact collector bundle is mounted; attach the private Kaggle Dataset or retain the "
                "Notebook 01a working directory, with the four extracted files at one directory root"
            )
        raise CollectorError(
            f"multiple exact collector bundles are mounted: {locations}"
        )
    return resolved[0]


def validate_collector_frozen_config(payload: Any, expected_seed: int) -> None:
    """Validate Robomimic's actual BC-RNN representation before it is trained.

    Robomimic v0.4 represents BC-RNN as the ``bc`` algorithm with its RNN
    subconfiguration enabled; ``algo_name=bc_rnn`` is a paper-config filename,
    not the serialized upstream configuration identity.
    """
    train = payload.get("train") if isinstance(payload, dict) else None
    observation = payload.get("observation") if isinstance(payload, dict) else None
    algorithm = payload.get("algo") if isinstance(payload, dict) else None
    low_dim = (
        observation.get("modalities", {}).get("obs", {}).get("low_dim")
        if isinstance(observation, dict)
        else None
    )
    rnn = algorithm.get("rnn") if isinstance(algorithm, dict) else None
    gmm = algorithm.get("gmm") if isinstance(algorithm, dict) else None
    if (
        not isinstance(payload, dict)
        or payload.get("algo_name") != "bc"
        or not isinstance(rnn, dict)
        or rnn.get("enabled") is not True
        or rnn.get("horizon") != 10
        or not isinstance(gmm, dict)
        or gmm.get("enabled") is not True
        or not isinstance(train, dict)
        or train.get("seq_length") != 10
        or train.get("seed") != expected_seed
        or train.get("hdf5_filter_key") != "train"
        or train.get("hdf5_validation_filter_key") != "valid"
        or not isinstance(low_dim, list)
        or not low_dim
        or len(low_dim) != len(set(low_dim))
    ):
        raise CollectorError(
            "collector frozen configuration differs from the prospective BC-RNN contract"
        )


class RobomimicBCRNNCollector:
    """Thin policy adapter; this identity is never a scientific reference."""

    def __init__(self, checkpoint: Path):
        if not checkpoint.is_file():
            raise CollectorError("collector checkpoint is missing")
        from robomimic.utils.file_utils import policy_from_checkpoint  # type: ignore

        self._policy, checkpoint_dict = policy_from_checkpoint(
            ckpt_path=str(checkpoint), verbose=False
        )
        self.checkpoint_hash = sha256_file(checkpoint)
        keys = checkpoint_dict.get("shape_metadata", {}).get("all_obs_keys")
        if not isinstance(keys, list) or not keys or len(keys) != len(set(keys)):
            raise CollectorError(
                "collector checkpoint observation keys are missing or duplicated"
            )
        self.observation_keys = tuple(str(key) for key in keys)
        metadata = checkpoint_dict.get("shape_metadata", {})
        shapes = metadata.get("all_shapes", metadata.get("all_obs_shapes"))
        if not isinstance(shapes, dict) or any(
            key not in shapes for key in self.observation_keys
        ):
            raise CollectorError("collector checkpoint observation shapes are missing")
        widths: list[int] = []
        for key in self.observation_keys:
            shape = shapes[key]
            if (
                not isinstance(shape, (list, tuple))
                or not shape
                or any(int(value) <= 0 for value in shape)
            ):
                raise CollectorError(
                    f"collector checkpoint has an invalid shape for {key}"
                )
            widths.append(int(np.prod(np.asarray(shape, dtype=np.int64))))
        self.observation_dimension = sum(widths)
        if self.observation_dimension != 55:
            raise CollectorError(
                f"collector checkpoint canonical observation dimension is {self.observation_dimension}, expected 55"
            )

    def start_episode(self) -> None:
        self._policy.start_episode()

    def action(self, observation: Mapping[str, Any]) -> np.ndarray:
        raw = np.asarray(self._policy(ob=dict(observation)), dtype=np.float64).reshape(
            -1
        )
        return validate_collector_action(raw)


def validate_collector_training_provenance(
    path: Path,
    checkpoint: Path,
    collector_lock: dict[str, Any],
    seed_manifest: dict[str, Any],
    *,
    training_evidence_root: Path | None = None,
) -> dict[str, Any]:
    if not path.is_file():
        raise CollectorError("collector training provenance is missing")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = set(collector_lock["required_training_provenance_fields"])
    if set(payload) != required:
        raise CollectorError(
            "collector training provenance has missing or unknown fields"
        )
    expected_seed = role_seeds(seed_manifest, collector_lock["training_seed_role"])[0]
    comparisons = {
        "schema_version": payload["schema_version"]
        == collector_lock["training_provenance_schema"],
        "algorithm": payload["algorithm"] == collector_lock["family"],
        "training_dataset": payload["training_dataset_sha256"]
        == collector_lock["legacy_training_dataset_sha256"],
        "training_seed": payload["training_seed"] == expected_seed,
        "robomimic_commit": payload["robomimic_commit"]
        == "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9",
        "selection": payload["checkpoint_selection"]
        == collector_lock["checkpoint_selection"],
        "checkpoint": payload["checkpoint_sha256"] == sha256_file(checkpoint),
        "evidence_class": payload["synthetic_fixture"] is False
        and payload["scientific_evidence"] is False,
    }
    if not all(comparisons.values()):
        raise CollectorError(
            "collector training provenance differs from its prospective lock"
        )
    if not isinstance(payload["selected_epoch"], int) or payload["selected_epoch"] < 0:
        raise CollectorError("collector selected epoch is invalid")
    if not np.isfinite(float(payload["selected_trajectory_validation_loss"])):
        raise CollectorError("collector selection loss is non-finite")
    for field in ("frozen_config_sha256", "training_log_sha256"):
        value = payload[field]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise CollectorError(f"collector provenance {field} is not SHA-256")
    for field in ("producer_command", "created_utc"):
        if not isinstance(payload[field], str) or not payload[field]:
            raise CollectorError(f"collector provenance {field} is missing")
    evidence_root = (training_evidence_root or path.parent).resolve()
    expected_files = {
        "frozen_config_sha256": evidence_root / "frozen_bc_rnn_config.json",
        "training_log_sha256": evidence_root / "collector_training.log",
    }
    for field, artifact in expected_files.items():
        if not artifact.is_file() or sha256_file(artifact) != payload[field]:
            raise CollectorError(
                f"collector provenance {field} does not validate its retained artifact"
            )
    try:
        frozen = json.loads(
            expected_files["frozen_config_sha256"].read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise CollectorError(
            "collector frozen configuration is not valid JSON"
        ) from error
    validate_collector_frozen_config(frozen, expected_seed)
    selection_lines = [
        line.removeprefix(_SELECTION_LOG_PREFIX)
        for line in expected_files["training_log_sha256"]
        .read_text(encoding="utf-8")
        .splitlines()
        if line.startswith(_SELECTION_LOG_PREFIX)
    ]
    if len(selection_lines) != 1:
        raise CollectorError(
            "collector training log has no unique complete-trajectory selection record"
        )
    try:
        selection = json.loads(selection_lines[0])
        candidates = selection["checkpoint_candidates"]
        selected = selection["selection"]
        selection_policy = selection["selection_policy"]
    except (TypeError, KeyError, json.JSONDecodeError) as error:
        raise CollectorError(
            "collector training log selection record is malformed"
        ) from error
    if (
        not isinstance(candidates, list)
        or not candidates
        or selection_policy != collector_lock["checkpoint_selection"]
        or set(selected) != {"epoch", "trajectory_validation_loss", "checkpoint"}
    ):
        raise CollectorError("collector training log selection record is incomplete")
    try:
        minimum = min(float(item["trajectory_validation_loss"]) for item in candidates)
        expected_selected = min(
            (
                item
                for item in candidates
                if float(item["trajectory_validation_loss"]) == minimum
            ),
            key=lambda item: int(item["epoch"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise CollectorError(
            "collector training log has invalid checkpoint candidates"
        ) from error
    if (
        selected != expected_selected
        or int(selected["epoch"]) != payload["selected_epoch"]
        or float(selected["trajectory_validation_loss"])
        != float(payload["selected_trajectory_validation_loss"])
    ):
        raise CollectorError(
            "collector provenance does not use the earliest minimum validation-loss checkpoint"
        )
    return payload


def validate_collector_action(raw: np.ndarray) -> np.ndarray:
    from hispa.forensics.validator import assess_action

    assessment = assess_action(raw)
    if not assessment.valid or assessment.transformed_action is None:
        if assessment.primary_reason in {
            "INVALID_SHAPE",
            "INVALID_DTYPE",
            "INVALID_NONFINITE",
        }:
            message = "collector action must be a finite seven-vector"
        elif assessment.violating_dimensions:
            message = "collector arm output is outside its declared range; clipping is prohibited"
        elif assessment.primary_reason == "INVALID_GRIPPER_ZERO":
            message = "zero gripper output has no locked sign command"
        else:
            message = "collector action failed lossless forensic validation"
        raise CollectorError(
            f"{message}; forensic_reason={assessment.primary_reason}; all={','.join(assessment.all_reasons)}"
        )
    return np.asarray(assessment.transformed_action, dtype=np.float64)


def concatenate_observation(
    observation: Mapping[str, Any], keys: tuple[str, ...], expected_dimension: int = 55
) -> np.ndarray:
    missing = [key for key in keys if key not in observation]
    if missing:
        raise CollectorError(
            f"runtime observation is missing collector-loader keys: {', '.join(missing)}"
        )
    components = [
        np.asarray(observation[key], dtype=np.float64).reshape(-1) for key in keys
    ]
    vector = np.concatenate(components)
    if vector.size != expected_dimension or not np.isfinite(vector).all():
        raise CollectorError("canonical runtime observation is not a finite 55-vector")
    return vector


def _raw_components(
    observation: Mapping[str, Any], keys: tuple[str, ...]
) -> dict[str, np.ndarray]:
    return {
        key: np.asarray(observation[key], dtype=np.float64).reshape(-1) for key in keys
    }


@dataclass(frozen=True)
class AttemptOutcome:
    trajectory: Trajectory
    termination_reason: str
    numerical_failure: bool
    invalid_action: bool
    hidden_clipping_events: int


@dataclass(frozen=True)
class EvaluationOutcome:
    success: bool
    numerical_failure: bool
    invalid_action: bool
    hidden_clipping_events: int
    actions: tuple[np.ndarray, ...]
    states: tuple[np.ndarray, ...]


def evaluate_from_state(
    adapter: RobosuiteAdapter,
    policy: Policy,
    state: np.ndarray,
    model_xml: str,
    *,
    horizon: int,
) -> EvaluationOutcome:
    require_real_environment(adapter.environment)
    observation = adapter.restore(np.asarray(state, dtype=np.float64), model_xml)
    policy.start_episode()
    actions: list[np.ndarray] = []
    states = [adapter.sim_state()]
    numerical_failure = False
    invalid_action = False
    for _ in range(horizon):
        try:
            action = policy.action(observation)
        except (CollectorError, ValueError):
            invalid_action = True
            break
        if not np.isfinite(action).all():
            numerical_failure = True
            break
        observation, _, _, _ = adapter.step(action)
        actions.append(action.copy())
        states.append(adapter.sim_state())
        if adapter.success():
            break
    return EvaluationOutcome(
        adapter.success(),
        numerical_failure,
        invalid_action,
        0,
        tuple(actions),
        tuple(states),
    )


def execute_attempt(
    adapter: RobosuiteAdapter,
    policy: Policy,
    *,
    attempt_id: str,
    trajectory_id: str,
    runtime_hash: str,
    controller_hash: str,
    horizon: int,
) -> AttemptOutcome:
    require_real_environment(adapter.environment)
    if horizon <= 0:
        raise CollectorError("collection horizon must be positive")
    observation = adapter.reset()
    base = getattr(adapter.environment, "env", adapter.environment)
    xml = base.sim.model.get_xml()
    xml_hash = hashlib.sha256(xml.encode()).hexdigest()
    policy.start_episode()
    states = [adapter.sim_state()]
    integration_states = [adapter.integration_state()]
    raw_rows = {
        key: [_raw_components(observation, policy.observation_keys)[key]]
        for key in policy.observation_keys
    }
    derived = [concatenate_observation(observation, policy.observation_keys)]
    actions: list[np.ndarray] = []
    numerical_failure = False
    invalid_action = False
    termination = "horizon"
    for _ in range(horizon):
        try:
            action = policy.action(observation)
        except (CollectorError, ValueError):
            invalid_action = True
            termination = "invalid_action"
            break
        if not np.isfinite(action).all():
            numerical_failure = True
            termination = "numerical_failure"
            break
        observation, _, _, _ = adapter.step(action)
        if not isinstance(observation, Mapping):
            raise CollectorError("runtime step did not return an observation mapping")
        actions.append(action.copy())
        states.append(adapter.sim_state())
        integration_states.append(adapter.integration_state())
        components = _raw_components(observation, policy.observation_keys)
        for key, value in components.items():
            raw_rows[key].append(value)
        derived.append(concatenate_observation(observation, policy.observation_keys))
        if adapter.success():
            termination = "success"
            break
    state_array = np.asarray(states, dtype=np.float64)
    integration_state_array = np.asarray(integration_states, dtype=np.float64)
    action_array = np.asarray(actions, dtype=np.float64).reshape((-1, 7))
    trajectory = Trajectory(
        trajectory_id=trajectory_id,
        attempt_id=attempt_id,
        initial_state=state_array[0],
        states=state_array,
        actions=action_array,
        next_states=state_array[1:].copy(),
        raw_observations={
            key: np.asarray(values, dtype=np.float64)
            for key, values in raw_rows.items()
        },
        derived_observations=np.asarray(derived, dtype=np.float64),
        observation_keys=policy.observation_keys,
        success=adapter.success(),
        success_label_derivation="runtime_success_detector_at_termination",
        runtime_hash=runtime_hash,
        controller_hash=controller_hash,
        model_xml=xml,
        model_xml_hash=xml_hash,
        control_frequency_hz=20,
        metadata={
            "collector_checkpoint_hash": policy.checkpoint_hash,
            "evaluator_clipping": False,
            "full_integration_state_recorded": True,
        },
        integration_states=integration_state_array,
        integration_state_spec="mjSTATE_INTEGRATION",
    )
    return AttemptOutcome(trajectory, termination, numerical_failure, invalid_action, 0)

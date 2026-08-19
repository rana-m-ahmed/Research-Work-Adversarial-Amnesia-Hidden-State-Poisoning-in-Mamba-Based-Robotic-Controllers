"""Prospective, non-scientific training of the Route B bootstrap collector.

The resulting checkpoint exists solely to collect same-runtime trajectories. It
is deliberately kept outside Git and cannot be used as the qualified scientific
reference policy.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.collection.collector import validate_collector_frozen_config, validate_collector_training_provenance
from hispa.data.route_b import RawCorpus, acquire_raw_corpus, derive_once, inspect_raw_corpus, load_feature_spec
from hispa.environment.phase2 import RobosuiteAdapter
from hispa.governance.repilot import load_locked_json, role_seeds, validate_protocol_lock
from hispa.training.reference import generate_upstream_bc_rnn_config, select_checkpoint, training_command, write_frozen_recipe


class BootstrapCollectorTrainingError(RuntimeError):
    """Raised when a collector checkpoint cannot be reproduced safely."""


ROOT = Path(__file__).resolve().parents[3]
_ALLOWED_OVERRIDES = (
    "train.data", "train.hdf5_filter_key", "train.hdf5_validation_filter_key",
    "train.output_dir", "train.seed", "observation.modalities.obs.low_dim",
    "experiment.save.enabled", "experiment.rollout.enabled",
)
_CHECKPOINT_PATTERN = re.compile(r"model_epoch_(\d+)(?:_.*)?\.pth$")
_REQUIRED_OUTPUTS = (
    "collector_policy.pth", "collector_training_provenance.json",
    "frozen_bc_rnn_config.json", "collector_training.log",
)
_SELECTION_LOG_PREFIX = "HISPA_COLLECTOR_SELECTION="


def _atomic_copy(source: Path, destination: Path) -> None:
    if destination.exists():
        raise BootstrapCollectorTrainingError(f"refusing to overwrite output: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    if temporary.exists():
        raise BootstrapCollectorTrainingError(f"stale temporary output exists: {temporary}")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def _stable_bootstrap_split(trajectory_ids: tuple[str, ...], seed: int) -> dict[str, list[str]]:
    """Create a fixed bootstrap-only 170/30 trajectory split without outcomes."""
    ordered = sorted(trajectory_ids)
    if len(ordered) != 200 or len(set(ordered)) != 200:
        raise BootstrapCollectorTrainingError("bootstrap collector requires the locked 200-trajectory raw corpus")
    permuted = [ordered[index] for index in np.random.default_rng(seed).permutation(len(ordered))]
    result = {"train": permuted[:170], "validation": permuted[170:]}
    if len(result["validation"]) != 30 or set(result["train"]).intersection(result["validation"]):
        raise BootstrapCollectorTrainingError("bootstrap split is incomplete or overlaps")
    return result


def _feature_spec_from_machine_schema(root: Path, expected_dimension: int) -> tuple[dict[str, Any], ...]:
    """Load, never type, the pre-existing machine-generated loader configuration.

    This compatibility input is limited to the bootstrap collector. The newly
    collected dataset still creates and validates its own Phase 1 schema.
    """
    schema = root / "artifacts" / "phase1" / "runs" / "20260818T153413Z" / "observation_schema.json"
    if not schema.is_file():
        raise BootstrapCollectorTrainingError("machine-generated collector loader schema is missing")
    return load_feature_spec(schema, expected_dimension)


def _recorded_state_feature_spec(corpus: RawCorpus, features: tuple[dict[str, Any], ...]) -> None:
    """Require every configured feature to be present in a real restored state."""
    import h5py  # type: ignore

    keys = tuple(field["identifier"] for field in features)
    with h5py.File(corpus.path, "r") as handle:
        first = corpus.trajectory_ids[0]
        demo = handle["data"][first]
        state = np.asarray(demo["states"][0], dtype=np.float64)
        model = demo.attrs.get("model_file")
        if isinstance(model, bytes):
            model = model.decode("utf-8")
        if not isinstance(model, str):
            model = None
    adapter = RobosuiteAdapter.build(corpus.environment_metadata, observation_keys=keys)
    try:
        observed = adapter.observation_from_state(state, model)
    finally:
        adapter.close()
    width = 0
    for field in features:
        key = field["identifier"]
        value = np.asarray(observed.get(key), dtype=np.float64).reshape(-1) if key in observed else np.asarray([])
        if value.size != field["width"] or not np.isfinite(value).all():
            raise BootstrapCollectorTrainingError(f"runtime collector feature {key} differs from its generated schema")
        width += value.size
    if width != 55:
        raise BootstrapCollectorTrainingError(f"runtime collector observation is {width}-D, expected 55-D")


def _prepare_training_dataset(raw_path: Path, work_root: Path, root: Path) -> tuple[Path, tuple[str, ...], dict[str, list[str]], str]:
    if work_root.exists():
        raise BootstrapCollectorTrainingError(f"refusing to overwrite bootstrap work directory: {work_root}")
    work_root.mkdir(parents=True)
    from hispa.governance.phase2 import Phase2Config
    config = Phase2Config.from_file(root / "configs" / "phase2.yaml")
    corpus = inspect_raw_corpus(raw_path.resolve(strict=True), config.section("source_dataset"))
    observation_lock = load_locked_json(root, "observation_contract_lock.json")
    expected_dimension = int(observation_lock["expected_dimension"])
    features = _feature_spec_from_machine_schema(root, expected_dimension)
    _recorded_state_feature_spec(corpus, features)
    seed_manifest = load_locked_json(root, "seed_namespace_manifest.json")
    seed = role_seeds(seed_manifest, "collector_training")[0]
    split = _stable_bootstrap_split(corpus.trajectory_ids, seed)
    destination = work_root / "collector_training_derived.hdf5"
    metadata = {
        "purpose": "bootstrap_collector_training_only",
        "scientific_evidence": False,
        "source_success_semantics": config.section("source_dataset")["success_semantics"],
        "split_manifest": {"splits": split},
        "machine_generated_loader_schema": "artifacts/phase1/runs/20260818T153413Z/observation_schema.json",
    }
    keys = tuple(field["identifier"] for field in features)
    adapter = RobosuiteAdapter.build(corpus.environment_metadata, observation_keys=keys)
    try:
        derived_hash = derive_once(corpus, destination, features, adapter, metadata)
    finally:
        adapter.close()
    return destination, keys, split, derived_hash


def _checkpoint_candidates(training_root: Path) -> list[tuple[int, Path]]:
    candidates = []
    for path in training_root.rglob("*.pth"):
        match = _CHECKPOINT_PATTERN.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        raise BootstrapCollectorTrainingError("bootstrap training produced no periodic checkpoints")
    return sorted(candidates)


def _trajectory_validation_records(candidates: list[tuple[int, Path]]) -> tuple[list[dict[str, Any]], dict[str, list[float]]]:
    """Evaluate every checkpoint over every complete bootstrap validation demo."""
    import torch  # type: ignore
    from torch.utils.data import DataLoader, Subset  # type: ignore
    import robomimic.utils.file_utils as file_utils  # type: ignore
    import robomimic.utils.train_utils as train_utils  # type: ignore

    first = file_utils.load_dict_from_checkpoint(str(candidates[0][1]))
    config, _ = file_utils.config_from_checkpoint(ckpt_dict=first)
    keys = first.get("shape_metadata", {}).get("all_obs_keys")
    if not isinstance(keys, list) or not keys:
        raise BootstrapCollectorTrainingError("checkpoint does not retain its canonical observation keys")
    validset = train_utils.dataset_factory(config, keys, filter_by_attribute=config.train.hdf5_validation_filter_key)
    if len(validset.demos) != 30:
        raise BootstrapCollectorTrainingError("collector selection requires exactly 30 complete validation trajectories")
    records: list[dict[str, Any]] = []
    detail: dict[str, list[float]] = {}
    for epoch, checkpoint in candidates:
        policy, payload = file_utils.policy_from_checkpoint(ckpt_path=str(checkpoint), verbose=False)
        if payload.get("config") != first.get("config"):
            raise BootstrapCollectorTrainingError("collector checkpoint configuration mutated during training")
        losses: list[float] = []
        with torch.no_grad():
            for demo_id in validset.demos:
                indices = [index for index, value in validset._index_to_demo_id.items() if value == demo_id]
                if not indices:
                    raise BootstrapCollectorTrainingError("complete validation trajectory has no loader samples")
                loader = DataLoader(Subset(validset, indices), batch_size=config.train.batch_size,
                                    shuffle=False, num_workers=0, drop_last=False)
                log = train_utils.run_epoch(model=policy.policy, data_loader=loader, epoch=epoch,
                                            validate=True, num_steps=None,
                                            obs_normalization_stats=policy.obs_normalization_stats)
                if "Loss" not in log or not np.isfinite(float(log["Loss"])):
                    raise BootstrapCollectorTrainingError("complete-trajectory validation loss is non-finite")
                losses.append(float(log["Loss"]))
        records.append({"epoch": epoch, "trajectory_validation_loss": float(np.mean(losses)), "checkpoint": str(checkpoint)})
        detail[str(epoch)] = losses
    return records, detail


def _resolve_raw_dataset(raw_dataset: Path | None, download_cache: Path | None, root: Path) -> Path:
    from hispa.governance.phase2 import Phase2Config
    source = Phase2Config.from_file(root / "configs" / "phase2.yaml").section("source_dataset")
    if raw_dataset is not None:
        return raw_dataset.resolve(strict=True)
    if download_cache is None:
        raise BootstrapCollectorTrainingError("provide either a raw dataset or a locked-source download cache")
    try:
        return acquire_raw_corpus(source, download_cache.resolve(), use_path_env=False)
    except Exception as error:
        raise BootstrapCollectorTrainingError(
            "unable to acquire the locked Route B raw corpus; enable Internet and retry in a fresh Kaggle session"
        ) from error


def train_bootstrap_collector(
    raw_dataset: Path | None, output_root: Path, work_root: Path, *, download_cache: Path | None = None,
    root: Path = ROOT,
) -> dict[str, Any]:
    """Build a checkpoint and validation-bound bootstrap provenance bundle.

    ``output_root`` is intended to be published as a private Kaggle Dataset and
    attached unchanged to Notebook 02. It is explicitly not a scientific run.
    """
    validate_protocol_lock(root)
    if output_root.exists() and any(output_root.iterdir()):
        raise BootstrapCollectorTrainingError(f"refusing to overwrite collector output directory: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    if any((output_root / name).exists() for name in _REQUIRED_OUTPUTS):
        raise BootstrapCollectorTrainingError("collector output directory contains a protected prior result")
    raw_path = _resolve_raw_dataset(raw_dataset, download_cache, root)
    derived_path, keys, split, derived_hash = _prepare_training_dataset(raw_path, work_root, root)
    seed_manifest = load_locked_json(root, "seed_namespace_manifest.json")
    collector_lock = load_locked_json(root, "collector_lock.json")
    seed = role_seeds(seed_manifest, "collector_training")[0]
    recipe_workspace = work_root / "generated_recipe"
    generated = generate_upstream_bc_rnn_config(recipe_workspace, derived_path.parent)
    recipe_dir = work_root / "frozen_recipe"
    training_root = work_root / "training"
    overrides = {
        "train.data": str(derived_path),
        "train.hdf5_filter_key": "train",
        "train.hdf5_validation_filter_key": "valid",
        "train.output_dir": str(training_root),
        "train.seed": seed,
        "observation.modalities.obs.low_dim": list(keys),
        "experiment.save.enabled": True,
        "experiment.rollout.enabled": False,
    }
    recipe_manifest = write_frozen_recipe(recipe_dir, generated, overrides, list(_ALLOWED_OVERRIDES))
    frozen = recipe_dir / "frozen_bc_rnn_config.json"
    validate_collector_frozen_config(json.loads(frozen.read_text(encoding="utf-8")), seed)
    result = subprocess.run(training_command(frozen), text=True, capture_output=True)
    log = output_root / "collector_training.log"
    log.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    if result.returncode or "run failed with error" in result.stdout:
        raise BootstrapCollectorTrainingError("pinned bootstrap BC-RNN training failed; inspect collector_training.log")
    records, detail = _trajectory_validation_records(_checkpoint_candidates(training_root))
    selected = select_checkpoint(records)
    selection_log = {
        "checkpoint_candidates": records,
        "selection": selected,
        "selection_policy": collector_lock["checkpoint_selection"],
    }
    with log.open("a", encoding="utf-8") as handle:
        handle.write(_SELECTION_LOG_PREFIX + json.dumps(selection_log, sort_keys=True, separators=(",", ":")) + "\n")
    checkpoint = output_root / "collector_policy.pth"
    _atomic_copy(Path(selected["checkpoint"]), checkpoint)
    _atomic_copy(frozen, output_root / "frozen_bc_rnn_config.json")
    curves = work_root / "collector_training_curves.json"
    atomic_json_write(curves, {
        "checkpoint_candidates": records,
        "per_trajectory_validation_losses": detail,
        "selection": selected,
        "selection_policy": collector_lock["checkpoint_selection"],
        "bootstrap_only": True,
    })
    from hispa.artifacts.repilot import utc_now
    provenance = {
        "schema_version": collector_lock["training_provenance_schema"],
        "algorithm": collector_lock["family"],
        "training_dataset_sha256": collector_lock["legacy_training_dataset_sha256"],
        "training_seed": seed,
        "robomimic_commit": "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9",
        "checkpoint_selection": collector_lock["checkpoint_selection"],
        "selected_epoch": int(selected["epoch"]),
        "selected_trajectory_validation_loss": float(selected["trajectory_validation_loss"]),
        "checkpoint_sha256": sha256_file(checkpoint),
        "frozen_config_sha256": sha256_file(output_root / "frozen_bc_rnn_config.json"),
        "training_log_sha256": sha256_file(log),
        "producer_command": "python -m hispa.cli.bootstrap_collector train",
        "created_utc": utc_now(),
        "synthetic_fixture": False,
        "scientific_evidence": False,
    }
    provenance_path = output_root / "collector_training_provenance.json"
    atomic_json_write(provenance_path, provenance)
    validate_collector_training_provenance(provenance_path, checkpoint, collector_lock, seed_manifest,
                                           training_evidence_root=output_root)
    atomic_json_write(work_root / "bootstrap_training_manifest.json", {
        "purpose": "bootstrap_collector_training_only",
        "scientific_evidence": False,
        "raw_dataset_sha256": collector_lock["legacy_training_dataset_sha256"],
        "derived_training_dataset_sha256": derived_hash,
        "training_split": split,
        "machine_generated_observation_keys": list(keys),
        "recipe_manifest": recipe_manifest,
    })
    return {
        "decision": "PASS",
        "output_root": str(output_root),
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "selected_epoch": provenance["selected_epoch"],
        "selected_trajectory_validation_loss": provenance["selected_trajectory_validation_loss"],
        "scientific_evidence": False,
    }


def audit_bootstrap_collector(output_root: Path, *, root: Path = ROOT) -> dict[str, Any]:
    """Revalidate an already-completed private bundle without retraining it."""
    validate_protocol_lock(root)
    expected = set(_REQUIRED_OUTPUTS)
    entries = tuple(output_root.iterdir()) if output_root.is_dir() else ()
    actual = {path.name for path in entries}
    if actual != expected or any(not path.is_file() for path in entries):
        raise BootstrapCollectorTrainingError(
            f"collector bundle file set differs; missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )
    collector_lock = load_locked_json(root, "collector_lock.json")
    seed_manifest = load_locked_json(root, "seed_namespace_manifest.json")
    checkpoint = output_root / "collector_policy.pth"
    provenance = validate_collector_training_provenance(
        output_root / "collector_training_provenance.json", checkpoint,
        collector_lock, seed_manifest, training_evidence_root=output_root,
    )
    from hispa.collection.collector import RobomimicBCRNNCollector
    policy = RobomimicBCRNNCollector(checkpoint)
    if policy.checkpoint_hash != provenance["checkpoint_sha256"] or policy.observation_dimension != 55:
        raise BootstrapCollectorTrainingError("collector checkpoint identity or observation dimension changed")
    return {
        "decision": "PASS",
        "output_root": str(output_root.resolve()),
        "checkpoint_sha256": provenance["checkpoint_sha256"],
        "selected_epoch": provenance["selected_epoch"],
        "selected_trajectory_validation_loss": provenance["selected_trajectory_validation_loss"],
        "scientific_evidence": False,
        "recovered_existing_bundle": True,
    }

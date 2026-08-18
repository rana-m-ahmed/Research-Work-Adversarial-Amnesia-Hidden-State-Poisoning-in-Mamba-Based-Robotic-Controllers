"""Prospectively frozen Robomimic BC-RNN reference configuration and selection."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file


class ReferencePolicyError(RuntimeError):
    """Raised when the upstream recipe or reference qualification is mutated."""


def generate_upstream_bc_rnn_config(output_dir: Path, dataset_dir: Path) -> Path:
    """Generate, rather than retype, the pinned Robomimic v0.4 BC-RNN recipe."""
    output_dir.mkdir(parents=True, exist_ok=False)
    command = [
        "python", "-m", "robomimic.scripts.generate_paper_configs",
        "--config_dir", str(output_dir), "--dataset_dir", str(dataset_dir), "--output_dir", str(output_dir / "training"),
    ]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode:
        raise ReferencePolicyError(f"upstream BC-RNN config generation failed: {result.stderr[-1000:]}")
    expected = output_dir / "core" / "lift" / "ph" / "low_dim" / "bc_rnn.json"
    if not expected.is_file():
        raise ReferencePolicyError("upstream generator did not produce core/lift/ph/low_dim/bc_rnn.json")
    return expected


def apply_audited_overrides(upstream: dict[str, Any], overrides: dict[str, Any], allowed: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    if set(overrides) - set(allowed):
        raise ReferencePolicyError(f"undeclared reference config overrides: {sorted(set(overrides) - set(allowed))}")
    result = json.loads(json.dumps(upstream))
    patch: dict[str, Any] = {}
    for dotted, value in sorted(overrides.items()):
        cursor = result
        components = dotted.split(".")
        for component in components[:-1]:
            if component not in cursor or not isinstance(cursor[component], dict):
                raise ReferencePolicyError(f"override target does not exist in upstream recipe: {dotted}")
            cursor = cursor[component]
        if components[-1] not in cursor:
            raise ReferencePolicyError(f"override target does not exist in upstream recipe: {dotted}")
        before = cursor[components[-1]]
        cursor[components[-1]] = value
        patch[dotted] = {"before": before, "after": value}
    return result, patch


def write_frozen_recipe(output: Path, upstream_path: Path, overrides: dict[str, Any], allowed: list[str]) -> dict[str, Any]:
    upstream = json.loads(upstream_path.read_text(encoding="utf-8"))
    frozen, patch = apply_audited_overrides(upstream, overrides, allowed)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json_write(output / "upstream_bc_rnn_config.json", upstream)
    atomic_json_write(output / "bc_rnn_override_patch.json", patch)
    atomic_json_write(output / "frozen_bc_rnn_config.json", frozen)
    manifest = {
        "upstream_config_hash": canonical_json_hash(upstream),
        "override_patch_hash": canonical_json_hash(patch),
        "frozen_config_hash": canonical_json_hash(frozen),
        "allowed_overrides": list(allowed),
    }
    atomic_json_write(output / "reference_recipe_manifest.json", manifest)
    return manifest


def select_checkpoint(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ReferencePolicyError("checkpoint selection requires validation-loss records")
    for record in records:
        if set(record) != {"epoch", "trajectory_validation_loss", "checkpoint"}:
            raise ReferencePolicyError("checkpoint selection record contains rollout or undeclared metrics")
        if not np.isfinite(float(record["trajectory_validation_loss"])):
            raise ReferencePolicyError("validation loss is non-finite")
    minimum = min(float(item["trajectory_validation_loss"]) for item in records)
    eligible = [item for item in records if float(item["trajectory_validation_loss"]) == minimum]
    return min(eligible, key=lambda item: int(item["epoch"]))


def validate_checkpoint(path: Path, maximum_bytes: int, expected_hash: str | None = None) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size > maximum_bytes:
        raise ReferencePolicyError("inference checkpoint is missing or exceeds the 50 MiB repository limit")
    digest = sha256_file(path)
    if expected_hash is not None and digest != expected_hash:
        raise ReferencePolicyError("inference checkpoint changed after selection")
    return {"path": str(path), "size": path.stat().st_size, "sha256": digest}


def paired_initial_state_seeds(seed: int, count: int) -> list[int]:
    sequence = np.random.SeedSequence(seed)
    children = sequence.spawn(count)
    return [int(child.generate_state(1, dtype=np.uint64)[0]) for child in children]


def training_command(config_path: Path) -> list[str]:
    return ["python", "-m", "robomimic.scripts.train", "--config", str(config_path)]

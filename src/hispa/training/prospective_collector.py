"""Bounded deterministic v5 collector training with validation-only selection."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.forensics.firewall import write_hash_ledger
from hispa.forensics.mitigation import (
    build_bounded_heterogeneous_bc_rnn,
    heterogeneous_training_loss,
)


LOCKED_TRAINING_SEEDS = (3988000416, 2833462640)


def validate_split_roles(
    training_ids: Iterable[str],
    validation_ids: Iterable[str],
    locked_test_ids: Iterable[str],
) -> None:
    train, validation, test = (
        set(training_ids),
        set(validation_ids),
        set(locked_test_ids),
    )
    if (
        not train
        or not validation
        or not test
        or train & validation
        or train & test
        or validation & test
    ):
        raise ValueError("prospective training split roles are empty or overlap")


def _batch(batch: Any) -> tuple[Any, Any, Any | None]:
    if not isinstance(batch, Mapping) or set(batch) not in (
        {"observations", "actions"},
        {"observations", "actions", "mask"},
    ):
        raise ValueError("collector loader batch schema changed")
    return batch["observations"], batch["actions"], batch.get("mask")


def _loader_ids(loader: Any) -> set[str]:
    values = getattr(loader, "trajectory_ids", None)
    if values is None:
        values = getattr(getattr(loader, "dataset", None), "trajectory_ids", None)
    if values is None:
        raise ValueError("training loader does not expose its trajectory-ID provenance")
    return {str(value) for value in values}


def train_bounded_collector(
    *,
    train_loader: Any,
    validation_loaders: Mapping[str, Any],
    seed: int,
    output_directory: Path,
    training_authorized: bool,
    training_ids: Iterable[str],
    validation_ids: Iterable[str],
    locked_test_ids: Iterable[str],
    device: str = "cuda",
) -> dict[str, Any]:
    if not training_authorized:
        raise PermissionError("prospective collector training is not authorized")
    if seed not in LOCKED_TRAINING_SEEDS:
        raise ValueError(
            "collector training seed is outside the locked two-attempt namespace"
        )
    training_set = {str(value) for value in training_ids}
    validation_set = {str(value) for value in validation_ids}
    test_set = {str(value) for value in locked_test_ids}
    validate_split_roles(training_set, validation_set, test_set)
    if _loader_ids(train_loader) != training_set:
        raise ValueError(
            "collector training loader is not bound exactly to training trajectory IDs"
        )
    if set(validation_loaders) != validation_set or set(validation_loaders) & test_set:
        raise ValueError(
            "validation loaders do not bind exactly the validation trajectory IDs"
        )
    if any(
        _loader_ids(loader) != {trajectory_id}
        for trajectory_id, loader in validation_loaders.items()
    ):
        raise ValueError(
            "a validation loader exposes a trajectory outside its declared key"
        )
    if output_directory.exists():
        raise FileExistsError("collector training attempt output already exists")
    output_directory.mkdir(parents=True)
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "the prospectively locked CUDA collector runtime is unavailable"
        )
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model = build_bounded_heterogeneous_bc_rnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-4)
    candidates = []
    try:
        for epoch in range(1, 501):
            model.train()
            training_batch_count = 0
            for item in train_loader:
                observations, actions, mask = _batch(item)
                observations = torch.as_tensor(
                    observations, dtype=torch.float32, device=device
                )
                actions = torch.as_tensor(actions, dtype=torch.float32, device=device)
                mask = (
                    None
                    if mask is None
                    else torch.as_tensor(mask, dtype=torch.float32, device=device)
                )
                if observations.ndim != 3 or observations.shape[1:] != (10, 55):
                    raise ValueError(
                        "collector training batches must have shape [batch,10,55]"
                    )
                optimizer.zero_grad(set_to_none=True)
                loss = heterogeneous_training_loss(model(observations), actions, mask)[
                    "loss"
                ]
                if not torch.isfinite(loss):
                    raise RuntimeError("collector training loss is non-finite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                training_batch_count += 1
            if training_batch_count == 0:
                raise RuntimeError("collector training loader is empty")
            if epoch % 25 == 0:
                model.eval()
                trajectory_losses = []
                with torch.no_grad():
                    for trajectory_id in sorted(validation_loaders):
                        weighted_loss = 0.0
                        weight_count = 0.0
                        for item in validation_loaders[trajectory_id]:
                            observations, actions, _mask = _batch(item)
                            observations = torch.as_tensor(
                                observations, dtype=torch.float32, device=device
                            )
                            actions = torch.as_tensor(
                                actions, dtype=torch.float32, device=device
                            )
                            _mask = (
                                None
                                if _mask is None
                                else torch.as_tensor(
                                    _mask, dtype=torch.float32, device=device
                                )
                            )
                            if observations.ndim != 3 or observations.shape[1:] != (
                                10,
                                55,
                            ):
                                raise ValueError(
                                    "collector validation batches must have shape [batch,10,55]"
                                )
                            value = heterogeneous_training_loss(
                                model(observations), actions, _mask
                            )["loss"]
                            if not torch.isfinite(value):
                                raise RuntimeError(
                                    "collector validation loss is non-finite"
                                )
                            batch_weight = (
                                float(observations.shape[0] * observations.shape[1])
                                if _mask is None
                                else float(_mask.sum().item())
                            )
                            if batch_weight <= 0:
                                raise RuntimeError(
                                    "collector validation batch mask is empty"
                                )
                            weighted_loss += float(value) * batch_weight
                            weight_count += batch_weight
                        if weight_count <= 0:
                            raise RuntimeError(
                                f"validation trajectory {trajectory_id} is empty"
                            )
                        trajectory_losses.append(weighted_loss / weight_count)
                value = float(np.mean(trajectory_losses))
                checkpoint = output_directory / f"epoch_{epoch:03d}.pth"
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "seed": seed,
                        "epoch": epoch,
                        "trajectory_validation_loss": value,
                    },
                    checkpoint,
                )
                candidates.append(
                    {
                        "epoch": epoch,
                        "trajectory_validation_loss": value,
                        "checkpoint": checkpoint.name,
                        "sha256": sha256_file(checkpoint),
                    }
                )
                print(
                    f"V5_TRAINING_PROGRESS seed={seed} epoch={epoch}/500 validation_loss={value:.12g}",
                    flush=True,
                )
        minimum = min(item["trajectory_validation_loss"] for item in candidates)
        selected = min(
            (
                item
                for item in candidates
                if item["trajectory_validation_loss"] == minimum
            ),
            key=lambda item: item["epoch"],
        )
        result = {
            "decision": "PASS",
            "scientific_evidence": False,
            "seed": seed,
            "authorization_transition": "collector-qualification",
            "selection_rule": "earliest minimum trajectory-level validation loss",
            "rollout_based_selection": False,
            "candidates": candidates,
            "selected": selected,
            "training_ids": sorted(training_set),
            "validation_ids": sorted(validation_set),
            "locked_test_values_accessed": False,
            "device": device,
            "deterministic_algorithms": True,
        }
        atomic_json_write(output_directory / "training_attempt.json", result)
        write_hash_ledger(output_directory)
        return result
    except Exception as error:
        atomic_json_write(
            output_directory / "failed_training_attempt.json",
            {
                "decision": "INVALID",
                "failure_category": "infrastructure_or_unclassified_execution_error",
                "scientific_evidence": False,
                "seed": seed,
                "error_type": type(error).__name__,
                "error": str(error),
                "attempt_retained": True,
                "locked_test_values_accessed": False,
            },
        )
        write_hash_ledger(output_directory)
        raise


def select_seed_attempt(attempts: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = tuple(attempts)
    if (
        not rows
        or len(rows) > 2
        or {row.get("seed") for row in rows} - set(LOCKED_TRAINING_SEEDS)
    ):
        raise ValueError("prospective collector has an invalid attempt inventory")
    successful = [row for row in rows if row.get("decision") == "PASS"]
    if any(row.get("decision") not in {"PASS", "FAIL"} for row in rows):
        raise ValueError("infrastructure-invalid attempt prohibits collector selection")
    if not successful:
        raise ValueError("no successful prospective collector training attempt")
    return min(
        successful,
        key=lambda row: (
            float(row["selected"]["trajectory_validation_loss"]),
            int(row["seed"]),
        ),
    )

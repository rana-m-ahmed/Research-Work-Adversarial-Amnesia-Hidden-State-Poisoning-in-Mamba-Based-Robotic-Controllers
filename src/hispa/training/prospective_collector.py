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
from hispa.runtime.v5_determinism import require_scientific_process_environment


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
    continuation: Any | None = None,
    resume: bool = False,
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
    if continuation is not None:
        continuation.preflight(stage='collector_training',seed=seed,device=device,resume=resume)
    if resume:
        if continuation is None or not output_directory.is_dir():
            raise ValueError("same-run continuation requires existing private output and sealed state")
        if (output_directory / "training_attempt.json").exists() or (output_directory / "failed_training_attempt.json").exists():
            raise ValueError("a terminal or infrastructure-classified attempt requires separate review; it cannot resume here")
    else:
        if output_directory.exists():
            raise FileExistsError("collector training attempt output already exists")
        output_directory.mkdir(parents=True)
    require_scientific_process_environment(device)
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "the prospectively locked CUDA collector runtime is unavailable"
        )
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
    completed_epoch = 0
    loader_roles = {"train": train_loader, **{"validation:" + key: value for key, value in validation_loaders.items()}}
    if resume:
        restored = continuation.restore(model, optimizer, loader_roles)
        completed_epoch = restored["epoch"]
        candidates = restored["selection"]["candidates"]
        if not 0 <= completed_epoch <= 500:
            raise ValueError("continuation epoch is outside the locked training budget")
        if [row["epoch"] for row in candidates] != list(range(25, completed_epoch + 1, 25)):
            raise ValueError("retained validation candidates do not cover every locked selection epoch")
        for candidate in candidates:
            if not np.isfinite(candidate["trajectory_validation_loss"]):
                raise ValueError("retained validation loss is non-finite")
            path = output_directory / candidate["checkpoint"]
            if path.name != f"epoch_{candidate['epoch']:03d}.pth" or path.parent != output_directory or sha256_file(path) != candidate["sha256"]:
                raise ValueError("retained validation-selected checkpoint changed since interruption")
    try:
        if continuation is not None and not resume:
            continuation.save(0, model, optimizer, loader_roles, {"candidates": candidates})
        for epoch in range(completed_epoch + 1, 501):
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
                        items = list(validation_loaders[trajectory_id])
                        if len(items) != 1:
                            raise RuntimeError(
                                f"validation trajectory {trajectory_id} must be evaluated exactly once"
                            )
                        observations, actions, mask = _batch(items[0])
                        if mask is not None:
                            raise ValueError(
                                "complete-trajectory validation must not use sequence masks"
                            )
                        observations = torch.as_tensor(
                            observations, dtype=torch.float32, device=device
                        )
                        actions = torch.as_tensor(
                            actions, dtype=torch.float32, device=device
                        )
                        if (
                            observations.ndim != 3
                            or observations.shape[0] != 1
                            or observations.shape[2] != 55
                            or observations.shape[1] <= 0
                            or actions.shape != (
                                observations.shape[0],
                                observations.shape[1],
                                7,
                            )
                        ):
                            raise ValueError(
                                "collector validation requires one complete [1,time,55] trajectory"
                            )
                        value = heterogeneous_training_loss(
                            model(observations), actions
                        )["loss"]
                        if not torch.isfinite(value):
                            raise RuntimeError(
                                "collector complete-trajectory validation loss is non-finite"
                            )
                        trajectory_losses.append(float(value))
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
            if continuation is not None:
                continuation.save(epoch, model, optimizer, loader_roles, {"candidates": candidates})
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
            "selection_rule": "earliest minimum complete-trajectory validation loss",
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
        if continuation is not None:
            continuation.finish("PASS")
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

"""Locked two-seed G2 Mamba training loop."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.models.mamba_policy import G2MambaPolicy, G2TrainingContract, heterogeneous_policy_loss
from hispa.forensics.firewall import write_hash_ledger
from hispa.training.prospective_collector import _loader_ids, validate_split_roles
from hispa.runtime.v5_determinism import require_scientific_process_environment


def _batch(value: Any) -> tuple[Any, Any, Any | None]:
    if not isinstance(value, Mapping) or set(value) not in ({"observations", "actions"},
                                                           {"observations", "actions", "mask"}):
        raise ValueError("G2 loader batch schema changed")
    return value["observations"], value["actions"], value.get("mask")


def train_mamba_seed(*, train_loader: Any, validation_loaders: Mapping[str, Any], seed: int,
                     output_directory: Path, training_authorized: bool,
                     training_ids: Iterable[str], validation_ids: Iterable[str],
                     locked_test_ids: Iterable[str], contract: G2TrainingContract = G2TrainingContract(),
                     device: str = "cuda") -> dict[str, Any]:
    if not training_authorized: raise PermissionError("G2 training is not authorized by G0")
    if seed not in contract.seeds or seed == contract.confirmatory_seed:
        raise ValueError("G2 seed is not one of the two locked primary seeds")
    training_set = {str(value) for value in training_ids}
    validation_set = {str(value) for value in validation_ids}
    test_set = {str(value) for value in locked_test_ids}
    validate_split_roles(training_set, validation_set, test_set)
    if _loader_ids(train_loader) != training_set:
        raise ValueError("G2 training loader is not bound exactly to training trajectory IDs")
    if set(validation_loaders) != validation_set or set(validation_loaders) & test_set:
        raise ValueError("G2 validation loaders expose the wrong trajectory set")
    if any(_loader_ids(loader) != {trajectory_id} for trajectory_id, loader in validation_loaders.items()):
        raise ValueError("a G2 validation loader exposes a trajectory outside its declared key")
    if output_directory.exists(): raise FileExistsError("G2 output directory already exists")
    output_directory.mkdir(parents=True)
    require_scientific_process_environment(device)
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("the prospectively locked CUDA Mamba runtime is unavailable")
    torch.manual_seed(seed); np.random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    model = G2MambaPolicy(contract).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=contract.learning_rate, weight_decay=contract.weight_decay)
    curve = []; best = None; best_epoch = None; patience = 0; nonfinite = 0
    try:
        for epoch in range(1, contract.maximum_epochs + 1):
            model.train(); training_losses = []
            for item in train_loader:
                observations, actions, mask = _batch(item); optimizer.zero_grad(set_to_none=True)
                observations = torch.as_tensor(observations, dtype=torch.float32, device=device)
                actions = torch.as_tensor(actions, dtype=torch.float32, device=device)
                mask = None if mask is None else torch.as_tensor(mask, dtype=torch.float32, device=device)
                if observations.ndim != 3 or observations.shape[1:] != (contract.sequence_length,
                                                                         contract.observation_dimension):
                    raise ValueError("G2 training sequence shape differs from the frozen contract")
                parts = heterogeneous_policy_loss(model(observations), actions, mask); loss = parts["loss"]
                if not torch.isfinite(loss): nonfinite += 1; raise RuntimeError("G2 loss is non-finite")
                loss.backward()
                if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                       for parameter in model.parameters()):
                    nonfinite += 1; raise RuntimeError("G2 gradient is non-finite")
                torch.nn.utils.clip_grad_norm_(model.parameters(), contract.gradient_clip_norm); optimizer.step()
                training_losses.append(float(loss.detach()))
            if not training_losses:
                raise RuntimeError("G2 training loader is empty")
            model.eval(); trajectory_losses = []; arm_losses = []; gripper_losses = []
            with torch.no_grad():
                for trajectory_id in sorted(validation_loaders):
                    items = list(validation_loaders[trajectory_id])
                    if len(items) != 1:
                        raise RuntimeError(
                            f"G2 validation trajectory {trajectory_id} must be evaluated exactly once"
                        )
                    observations, actions, mask = _batch(items[0])
                    if mask is not None:
                        raise ValueError("G2 complete-trajectory validation must not use masks")
                    observations = torch.as_tensor(observations, dtype=torch.float32, device=device)
                    actions = torch.as_tensor(actions, dtype=torch.float32, device=device)
                    if (
                        observations.ndim != 3
                        or observations.shape[0] != 1
                        or observations.shape[2] != contract.observation_dimension
                        or observations.shape[1] <= 0
                        or actions.shape != (
                            observations.shape[0], observations.shape[1], 7
                        )
                    ):
                        raise ValueError(
                            "G2 validation requires one complete [1,time,55] trajectory"
                        )
                    parts = heterogeneous_policy_loss(model(observations), actions)
                    trajectory_losses.append(float(parts["loss"]))
                    arm_losses.append(float(parts["arm_huber"]))
                    gripper_losses.append(float(parts["gripper_cross_entropy"]))
            validation = float(np.mean(trajectory_losses))
            curve.append({"epoch": epoch, "training_loss": float(np.mean(training_losses)),
                          "trajectory_validation_loss": validation, "arm_validation_loss": float(np.mean(arm_losses)),
                          "gripper_validation_loss": float(np.mean(gripper_losses))})
            if best is None or validation < best:
                best = validation; best_epoch = epoch; patience = 0
                import os, tempfile
                with tempfile.NamedTemporaryFile("wb", delete=False, dir=output_directory) as handle:
                    temporary = Path(handle.name)
                torch.save({"state_dict": model.state_dict(), "seed": seed, "epoch": epoch,
                            "trajectory_validation_loss": validation}, temporary)
                os.replace(temporary, output_directory / "best.pth")
            else:
                patience += 1
            if patience >= contract.early_stopping_patience: break
        torch.save({"state_dict": model.state_dict(), "seed": seed, "epoch": epoch}, output_directory / "final.pth")
        result = {"decision": "PASS", "scientific_evidence": True, "seed": seed,
                  "best_epoch": best_epoch, "best_trajectory_validation_loss": best,
                  "best_checkpoint_sha256": sha256_file(output_directory / "best.pth"),
                  "final_checkpoint_sha256": sha256_file(output_directory / "final.pth"),
                  "curve": curve, "nonfinite_count": nonfinite,
                  "selection_rule": "earliest minimum complete-trajectory validation loss",
                  "selection_uses_rollout_success": False, "locked_test_values_accessed": False,
                  "confirmatory_seed_opened": False, "device": device,
                  "deterministic_algorithms": True}
        atomic_json_write(output_directory / "training_manifest.json", result)
        write_hash_ledger(output_directory)
        return result
    except Exception as error:
        atomic_json_write(output_directory / "failed_training_manifest.json", {
            "decision": "INVALID", "scientific_evidence": True, "seed": seed,
            "error_type": type(error).__name__, "error": str(error), "failed_attempt_retained": True,
            "locked_test_values_accessed": False, "confirmatory_seed_opened": False})
        write_hash_ledger(output_directory)
        raise

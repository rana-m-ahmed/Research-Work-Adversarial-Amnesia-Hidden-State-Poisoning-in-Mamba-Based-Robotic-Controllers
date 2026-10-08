"""Whole-episode recurrent BC, component gradients and exact update recovery.

No scientific authorization is supplied here. Governed callers must authenticate
the separately committed stage approval before opening any dataset.
"""

from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path

import numpy as np

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.repair.protocol import RepairError
from hispa.repair.protocol import digest
from hispa.repair.artifacts import validate_continuation


def seeded_model(seed: int):
    """Construct the declared architecture under the prospective seed."""
    import torch
    from hispa.forensics.mitigation import build_bounded_heterogeneous_bc_rnn

    if type(seed) is not int or seed < 0:
        raise RepairError("invalid model initialization seed")
    torch.manual_seed(seed)
    return build_bounded_heterogeneous_bc_rnn()


def validate_episodes(episodes: list[dict]) -> str:
    ids, records = set(), []
    for ep in episodes:
        if set(ep) != {"lineage_id", "role", "observations", "actions", "corpus"}:
            raise RepairError("episode fields differ")
        o, a = np.asarray(ep["observations"]), np.asarray(ep["actions"])
        if (
            ep["role"] != "train"
            or ep["lineage_id"] in ids
            or not isinstance(ep["lineage_id"], str)
            or ep["corpus"] not in {"nominal", "corrective"}
            or o.ndim != 2
            or o.shape[1] != 55
            or not 1 <= len(o) <= 400
            or a.shape != (len(o), 7)
            or not np.isfinite(o).all()
            or not np.isfinite(a).all()
            or np.any(np.abs(a[:, :6]) > 1)
            or not np.isin(a[:, 6], [-1.0, 1.0]).all()
        ):
            raise RepairError(
                "training episode violates role, length or action support"
            )
        ids.add(ep["lineage_id"])
        records.append(
            {
                "lineage_id": ep["lineage_id"],
                "corpus": ep["corpus"],
                "observations": hashlib.sha256(
                    np.ascontiguousarray(o, dtype=np.float32).tobytes()
                ).hexdigest(),
                "actions": hashlib.sha256(
                    np.ascontiguousarray(a, dtype=np.float32).tobytes()
                ).hexdigest(),
            }
        )
    if not records:
        raise RepairError("training corpus is empty")
    return canonical_json_hash(records)


def episode_batch(episodes: list[dict], indices: list[int], *, device: str = "cpu"):
    import torch

    length = max(len(episodes[i]["actions"]) for i in indices)
    obs = torch.zeros((len(indices), length, 55), dtype=torch.float32, device=device)
    targets = torch.zeros((len(indices), length, 7), dtype=torch.float32, device=device)
    # Valid placeholder target on masked padding; padded CE cannot leak NaNs.
    targets[..., 6] = -1
    mask = torch.zeros((len(indices), length), dtype=torch.float32, device=device)
    for row, index in enumerate(indices):
        ep = episodes[index]
        n = len(ep["actions"])
        obs[row, :n] = torch.as_tensor(
            ep["observations"], dtype=torch.float32, device=device
        )
        targets[row, :n] = torch.as_tensor(
            ep["actions"], dtype=torch.float32, device=device
        )
        mask[row, :n] = 1
    return obs, targets, mask


def _grad_norm(grads) -> float:
    import torch

    values = [g.square().sum() for g in grads if g is not None]
    return float(torch.sqrt(torch.stack(values).sum()).item()) if values else 0.0


def train_update(model, optimizer, batch) -> dict:
    import torch
    from hispa.forensics.mitigation import heterogeneous_training_loss

    observations, targets, mask = batch
    model.train()
    optimizer.zero_grad(set_to_none=True)
    # Entire independent episode per batch row. No reset inside a trajectory.
    output = model(observations, None)
    losses = heterogeneous_training_loss(output, targets, mask)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    grads = {
        k: torch.autograd.grad(losses[k], params, retain_graph=True, allow_unused=True)
        for k in ("arm_huber", "gripper_cross_entropy")
    }
    losses["loss"].backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
        raise RepairError("non-finite gradients; retain failed attempt")
    valid = mask.bool()
    errors = (output["action"][..., :6] - targets[..., :6]).abs()[valid]
    grip_errors = (output["action"][..., 6][valid] != targets[..., 6][valid]).sum()
    metrics = {k: float(v.detach()) for k, v in losses.items()}
    metrics.update(
        {
            "valid_timesteps": int(mask.sum()),
            "gripper_errors": int(grip_errors),
            "translation_command_mae": errors[:, :3].mean(0).detach().cpu().tolist(),
            "rotation_command_mae": errors[:, 3:].mean(0).detach().cpu().tolist(),
            "arm_component_gradient_norm": _grad_norm(grads["arm_huber"]),
            "gripper_component_gradient_norm": _grad_norm(
                grads["gripper_cross_entropy"]
            ),
        }
    )
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in params):
        raise RepairError("non-finite updated parameters; stop")
    return metrics


def rng_snapshot(generator) -> dict:
    import torch

    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy_kind": state[0],
        "numpy_keys": torch.tensor(state[1].astype(np.int64)),
        "numpy_position": state[2],
        "numpy_has_gauss": state[3],
        "numpy_cached": state[4],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "sampler": generator.bit_generator.state,
    }


def restore_rng(state: dict, generator) -> None:
    import torch

    random.setstate(state["python"])
    np.random.set_state(
        (
            state["numpy_kind"],
            state["numpy_keys"].cpu().numpy().astype(np.uint32),
            state["numpy_position"],
            state["numpy_has_gauss"],
            state["numpy_cached"],
        )
    )
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if (
            not torch.cuda.is_available()
            or len(state["cuda"]) != torch.cuda.device_count()
        ):
            raise RepairError("CUDA RNG/device identity differs during resume")
        torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])
    generator.bit_generator.state = state["sampler"]


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    generator,
    *,
    binding: dict,
    update: int,
    metrics: list,
    status: str = "IN_PROGRESS",
) -> str:
    import torch

    if path.exists():
        raise RepairError("checkpoint already exists; no overwriting original attempt")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    if temporary.exists():
        raise RepairError("partial checkpoint exists; preserve it for review")
    payload = {
        "schema_version": "hispa-repair-training-checkpoint/v1",
        "binding": binding,
        "update": update,
        "status": status,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "rng": rng_snapshot(generator),
        "metrics": metrics,
    }
    with temporary.open("xb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    # Exclusive destination publication; an existing checkpoint is immutable.
    if os.name == "nt":
        # Windows rename is atomic and refuses an existing destination.
        os.rename(temporary, path)
    else:
        os.link(temporary, path)
        temporary.unlink()
    return sha256_file(path)


def load_checkpoint(
    path: Path,
    expected_hash: str,
    expected_binding: dict,
    model,
    optimizer,
    generator,
    *,
    device: str = "cpu",
) -> dict:
    import torch

    if path.is_symlink() or sha256_file(path) != expected_hash:
        raise RepairError("continuation checkpoint bytes differ")
    value = torch.load(path, weights_only=True, map_location=device)
    if value["schema_version"] != "hispa-repair-training-checkpoint/v1":
        raise RepairError("training checkpoint schema differs")
    validate_continuation(value, expected_binding)
    model.load_state_dict(value["model"], strict=True)
    optimizer.load_state_dict(value["optimizer"])
    restore_rng(value["rng"], generator)
    return value


def train_episodes(
    model,
    episodes: list[dict],
    output: Path,
    binding: dict,
    *,
    seed: int,
    stop_update: int,
    batch_size: int = 8,
    resume: Path | None = None,
    resume_hash: str | None = None,
    device: str = "cpu",
    checkpoint_interval: int = 50,
    corrective: bool = False,
    transition_from: Path | None = None,
    transition_hash: str | None = None,
) -> dict:
    """Bounded phase runner. No authorization, dataset discovery or gate delivery.

    Every checkpoint retains complete sampler/optimizer/RNG and metric history.
    An interrupted phase can continue; completed phases cannot silently reopen.
    """
    import torch

    if (
        type(stop_update) is not int
        or not 1 <= stop_update <= 6000
        or type(seed) is not int
        or seed < 0
        or type(batch_size) is not int
        or batch_size <= 0
        or type(checkpoint_interval) is not int
        or checkpoint_interval <= 0
    ):
        raise RepairError("training budget is invalid")
    corpus_hash = validate_episodes(episodes)
    if binding.get("corpus_hash") != corpus_hash or set(binding) != {
        "study_id",
        "run_id",
        "protocol_hash",
        "source_commit",
        "runtime_hash",
        "phase",
        "corpus_hash",
        "seed",
        "candidate",
        "training_config_hash",
        "phase_parent_checkpoint_hash",
    }:
        raise RepairError(
            "training binding must include exact corpus and configuration"
        )
    settings = {
        "seed": seed,
        "batch_size": batch_size,
        "device": device,
        "checkpoint_interval": checkpoint_interval,
        "corrective": corrective,
        "learning_rate": 0.0001,
        "recurrence": "whole_episode",
    }
    if binding["seed"] != seed or binding[
        "training_config_hash"
    ] != canonical_json_hash(settings):
        raise RepairError("training configuration changed")
    candidate, phase, parent = (
        binding["candidate"],
        binding["phase"],
        binding["phase_parent_checkpoint_hash"],
    )
    if candidate == "A":
        if (
            phase != "A"
            or parent is not None
            or corrective
            or transition_from is not None
        ):
            raise RepairError("candidate A must use only its declared nominal phase")
    elif candidate == "B":
        if not corrective or phase not in {"B_round1", "B_round2"}:
            raise RepairError("candidate B requires declared corrective phases")
        if phase == "B_round1" and (
            stop_update != 3000 or parent is not None or transition_from is not None
        ):
            raise RepairError(
                "B round1 ends exactly at update3000 without a predecessor"
            )
        if phase == "B_round2" and (
            stop_update != 6000
            or not digest(parent)
            or (resume is None and transition_from is None)
        ):
            raise RepairError("B round2 requires its verified update3000 predecessor")
    else:
        raise RepairError("candidate outside the reviewed A/B envelope")
    nominal = [i for i, ep in enumerate(episodes) if ep["corpus"] == "nominal"]
    recovery = [i for i, ep in enumerate(episodes) if ep["corpus"] == "corrective"]
    if not nominal or (corrective and not recovery) or (not corrective and recovery):
        raise RepairError("candidate corpus/sampling rule is inconsistent")
    if output.exists() and resume is None:
        raise RepairError(
            "training output exists; preserve or use exact unfinished resume"
        )
    output.mkdir(parents=True, exist_ok=True)
    if (output / "completed.pth").exists():
        raise RepairError("completed training cannot reopen")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=0.0)
    generator = np.random.default_rng(seed)
    update, metrics = 0, []
    if transition_from is not None:
        if resume is not None or not corrective or stop_update != 6000:
            raise RepairError(
                "B phase transition must be separate from same-phase resume"
            )
        if (
            transition_from.is_symlink()
            or sha256_file(transition_from) != transition_hash
        ):
            raise RepairError("B phase predecessor bytes differ")
        old = torch.load(transition_from, weights_only=True, map_location=device)
        if (
            old["schema_version"] != "hispa-repair-training-checkpoint/v1"
            or old["update"] != 3000
            or old["status"] != "COMPLETE"
            or old["binding"]["candidate"] != "B"
            or old["binding"]["phase"] != "B_round1"
            or binding["candidate"] != "B"
            or binding["phase"] != "B_round2"
            or binding["phase_parent_checkpoint_hash"] != transition_hash
            or old["binding"]["corpus_hash"] == binding["corpus_hash"]
            or any(
                old["binding"][k] != binding[k]
                for k in binding
                if k not in {"phase", "corpus_hash", "phase_parent_checkpoint_hash"}
            )
        ):
            raise RepairError(
                "B curriculum boundary differs from fixed update3000 contract"
            )
        model.load_state_dict(old["model"], strict=True)
        optimizer.load_state_dict(old["optimizer"])
        restore_rng(old["rng"], generator)
        update, metrics = 3000, old["metrics"]
    elif resume is None and binding["phase_parent_checkpoint_hash"] is not None:
        raise RepairError("declared curriculum predecessor must be loaded")
    if resume is not None:
        if resume.resolve().parent != output.resolve():
            raise RepairError(
                "resume checkpoint must belong to this exact run directory"
            )
        value = load_checkpoint(
            resume, resume_hash, binding, model, optimizer, generator, device=device
        )
        update, metrics = value["update"], value["metrics"]
        if update >= stop_update:
            raise RepairError("resume must continue an unfinished phase")
        if any(
            int(p.stem.split("-")[-1]) > update for p in output.glob("update-*.pth")
        ):
            raise RepairError(
                "newer checkpoint exists; stale resume would repeat updates"
            )
    for current in range(update + 1, stop_update + 1):
        indices = []
        for _ in range(batch_size):
            pool = recovery if corrective and generator.random() >= 0.5 else nominal
            indices.append(int(generator.choice(pool)))
        metric = train_update(
            model, optimizer, episode_batch(episodes, indices, device=device)
        )
        metric.update(
            {
                "update": current,
                "lineages": [episodes[i]["lineage_id"] for i in indices],
            }
        )
        metrics.append(metric)
        if current % checkpoint_interval == 0 or current in (50, 250, 1000, 3000, 6000):
            save_checkpoint(
                output / f"update-{current:06d}.pth",
                model,
                optimizer,
                generator,
                binding=binding,
                update=current,
                metrics=metrics,
            )
    final_hash = save_checkpoint(
        output / "completed.pth",
        model,
        optimizer,
        generator,
        binding=binding,
        update=stop_update,
        metrics=metrics,
        status="COMPLETE",
    )
    return {
        "decision": "TRAINING_PHASE_COMPLETE_REQUIRES_REVIEW",
        "update": stop_update,
        "checkpoint_hash": final_hash,
        "valid_timesteps": sum(m["valid_timesteps"] for m in metrics),
        "scientific_evidence": False,
        "successor_authorized": False,
    }

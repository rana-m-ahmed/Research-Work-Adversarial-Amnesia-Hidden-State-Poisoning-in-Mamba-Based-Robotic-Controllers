"""Bounded non-scientific collector candidates and ablation contracts."""
from __future__ import annotations

from typing import Any

import numpy as np


ABLATIONS = (
    ("A", "original_production_inference"),
    ("B", "complete_rng_restoration"),
    ("C", "highest_probability_gmm_component_mean"),
    ("D", "tanh_wrapped_gmm"),
    ("E", "diagnostic_clipping_counterfactual"),
    ("F", "bounded_deterministic_heterogeneous_bc_rnn"),
    ("G", "alternative_same_runtime_expert_feasibility"),
)


def bounded_environment_action(arm_logits: Any, gripper_logits: Any) -> np.ndarray:
    arm = np.asarray(arm_logits, dtype=np.float64)
    grip = np.asarray(gripper_logits, dtype=np.float64)
    if arm.shape[-1] != 6 or grip.shape[-1] != 2 or not np.isfinite(arm).all() or not np.isfinite(grip).all():
        raise ValueError("finite six-dimensional arm logits and two gripper logits are required")
    arm_action = np.tanh(arm)
    grip_action = np.where(np.argmax(grip, axis=-1) == 0, -1.0, 1.0)[..., None]
    return np.concatenate((arm_action, grip_action), axis=-1)


def assert_no_post_tanh_unnormalisation(transform_name: str | None) -> None:
    if transform_name not in {None, "identity"}:
        raise ValueError("no post-tanh arm unnormalisation is permitted")


def diagnostic_clipping_counterfactual(raw_action: Any) -> tuple[dict[str, Any], np.ndarray]:
    """Return an explicitly counterfactual clipped action after retaining the failure."""
    from hispa.forensics.validator import assess_action

    raw = np.asarray(raw_action)
    assessment = assess_action(raw)
    if assessment.valid:
        raise ValueError("diagnostic clipping is defined only for an already-recorded invalid action")
    if raw.shape != (7,) or not np.isfinite(raw).all() or raw[6] == 0:
        raise ValueError("non-finite, malformed, or zero-gripper actions cannot be counterfactually repaired")
    counterfactual = np.concatenate((np.clip(raw[:6].astype(np.float64), -1.0, 1.0),
                                     [-1.0 if raw[6] < 0 else 1.0]))
    return assessment.as_dict(), counterfactual


def build_bounded_heterogeneous_bc_rnn(observation_dimension: int = 55, hidden_dimension: int = 256):
    """Construct the future-candidate torch module lazily on the Kaggle runtime."""
    import torch

    class BoundedHeterogeneousBCRNN(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.Sequential(
                torch.nn.Linear(observation_dimension, 128), torch.nn.SiLU(),
                torch.nn.LayerNorm(128), torch.nn.Linear(128, hidden_dimension), torch.nn.SiLU(),
            )
            self.rnn = torch.nn.LSTM(hidden_dimension, hidden_dimension, num_layers=2, batch_first=True)
            self.arm_head = torch.nn.Linear(hidden_dimension, 6)
            self.gripper_head = torch.nn.Linear(hidden_dimension, 2)

        def forward(self, observations, state=None):
            if observations.shape[-1] != observation_dimension:
                raise ValueError("collector input dimension changed")
            encoded = self.encoder(observations)
            recurrent, next_state = self.rnn(encoded, state)
            arm_logits = self.arm_head(recurrent)
            gripper_logits = self.gripper_head(recurrent)
            arm_action = torch.tanh(arm_logits)
            gripper_action = torch.where(torch.argmax(gripper_logits, dim=-1, keepdim=True) == 0, -1.0, 1.0)
            action = torch.cat((arm_action, gripper_action), dim=-1)
            return {"action": action, "arm_logits": arm_logits, "gripper_logits": gripper_logits, "state": next_state}

    return BoundedHeterogeneousBCRNN()


def heterogeneous_training_loss(output: dict[str, Any], target: Any, mask: Any | None = None,
                                *, huber_delta: float = 1.0):
    """Huber arm loss plus categorical gripper loss for candidate F."""
    import torch
    import torch.nn.functional as functional

    expected = torch.as_tensor(target, device=output["arm_logits"].device,
                               dtype=output["arm_logits"].dtype)
    if expected.shape != output["action"].shape or not torch.isfinite(expected).all():
        raise ValueError("training targets must be finite seven-vectors with nonzero gripper labels")
    arm_per = functional.huber_loss(torch.tanh(output["arm_logits"]), expected[..., :6],
                                    delta=huber_delta, reduction="none").mean(-1)
    gripper_class = (expected[..., 6] > 0).long()
    gripper_per = functional.cross_entropy(output["gripper_logits"].reshape(-1, 2),
                                           gripper_class.reshape(-1), reduction="none").reshape(expected.shape[:-1])
    weight = torch.ones_like(arm_per) if mask is None else torch.as_tensor(
        mask, device=arm_per.device, dtype=arm_per.dtype
    )
    if weight.shape != arm_per.shape or not torch.isfinite(weight).all() or torch.any(weight < 0) or torch.sum(weight) <= 0:
        raise ValueError("training loss mask is empty or malformed")
    valid = weight > 0
    gripper = expected[..., 6][valid]
    exact_gripper = (gripper == -1.0) | (gripper == 1.0)
    if torch.any(~exact_gripper) or torch.any(torch.abs(expected[..., :6][valid]) > 1.0):
        raise ValueError("unmasked training targets violate bounded arm or exact categorical gripper support")
    arm = torch.sum(arm_per * weight) / torch.sum(weight)
    gripper = torch.sum(gripper_per * weight) / torch.sum(weight)
    return {"loss": arm + gripper, "arm_huber": arm, "gripper_cross_entropy": gripper}


def mitigation_matrix() -> list[dict[str, Any]]:
    return [{"ablation": label, "condition": name, "scientific_evidence": False,
             "modifies_v4_decision": False, "authorizes_collection": False,
             "status": "NOT_EXECUTED", "result": None} for label, name in ABLATIONS]

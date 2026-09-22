"""Frozen G2 Mamba controller architecture and heterogeneous loss."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hispa.mamba_reference import Mamba1Config, TransparentMamba1


@dataclass(frozen=True)
class G2TrainingContract:
    observation_dimension: int = 55
    d_model: int = 64
    layers: int = 2
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dropout: float = 0.0
    seeds: tuple[int, int] = (17, 29)
    confirmatory_seed: int = 43
    sequence_length: int = 41
    learning_rate: float = 3.0e-4
    weight_decay: float = 1.0e-4
    gradient_clip_norm: float = 1.0
    maximum_epochs: int = 100
    early_stopping_patience: int = 10
    huber_delta: float = 1.0


class G2MambaPolicy:
    def __new__(cls, contract: G2TrainingContract = G2TrainingContract()):
        import torch

        class Module(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                if contract != G2TrainingContract() or contract.confirmatory_seed in contract.seeds:
                    raise ValueError("G2 contract changed or confirmatory seed was opened")
                self.contract = contract
                self.encoder_linear_1 = torch.nn.Linear(55, 128)
                self.encoder_activation_1 = torch.nn.SiLU()
                self.encoder_normalization = torch.nn.LayerNorm(128)
                self.encoder_linear_2 = torch.nn.Linear(128, 64)
                self.encoder_activation_2 = torch.nn.SiLU()
                spec = Mamba1Config(d_model=64, d_state=16, d_conv=4, expand=2)
                self.blocks = torch.nn.ModuleList([TransparentMamba1(spec) for _ in range(2)])
                self.decoder = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.SiLU())
                self.arm_head = torch.nn.Linear(128, 6)
                self.gripper_head = torch.nn.Linear(128, 2)

            def initial_state(self, batch_size: int, *, device=None, dtype=None):
                return tuple(block.initial_state(batch_size, device=device, dtype=dtype) for block in self.blocks)

            def _encode(self, observations):
                first = self.encoder_activation_1(self.encoder_linear_1(observations))
                normalized = self.encoder_normalization(first)
                embedding = self.encoder_activation_2(self.encoder_linear_2(normalized))
                return embedding, {"model_input_normalized_observation": observations,
                                   "first_hidden_activation": first,
                                   "normalized_hidden_activation": normalized,
                                   "final_embedding": embedding}

            def _decode(self, encoded):
                decoded = self.decoder(encoded); arm_logits = self.arm_head(decoded)
                arm = torch.tanh(arm_logits); gripper_logits = self.gripper_head(decoded)
                gripper = torch.where(torch.argmax(gripper_logits, dim=-1, keepdim=True) == 0, -1.0, 1.0)
                result = {"action": torch.cat((arm, gripper), dim=-1), "arm": arm,
                          "arm_logits": arm_logits, "gripper_logits": gripper_logits}
                return result, decoded

            def forward(self, observations, state=None, *, return_state: bool = False):
                if observations.ndim != 3 or observations.shape[-1] != 55:
                    raise ValueError("G2 policy expects [batch,time,55]")
                encoded, _encoder_telemetry = self._encode(observations); next_states = []
                current_states = state if state is not None else (None,) * len(self.blocks)
                if len(current_states) != len(self.blocks):
                    raise ValueError("G2 recurrent-state layer count changed")
                for block, block_state in zip(self.blocks, current_states, strict=True):
                    encoded, next_state = block(encoded, block_state, return_state=True); next_states.append(next_state)
                result, _decoded = self._decode(encoded); result["state"] = tuple(next_states)
                return (result, tuple(next_states)) if return_state else result

            def step(self, observation, state=None, *, return_telemetry: bool = False, enforce_finite: bool = True):
                if observation.ndim != 2 or observation.shape[-1] != 55:
                    raise ValueError("G2 step expects [batch,55]")
                encoded, encoder_telemetry = self._encode(observation)
                current_states = state if state is not None else (None,) * len(self.blocks)
                if len(current_states) != len(self.blocks):
                    raise ValueError("G2 recurrent-state layer count changed")
                next_states = []; block_telemetry = []
                for block, block_state in zip(self.blocks, current_states, strict=True):
                    if return_telemetry:
                        encoded, next_state, telemetry = block.step(
                            encoded, block_state, return_telemetry=True,
                            enforce_finite=enforce_finite,
                        )
                        block_telemetry.append(telemetry)
                    else:
                        encoded, next_state = block.step(encoded, block_state)
                    next_states.append(next_state)
                result, decoded = self._decode(encoded); result["state"] = tuple(next_states)
                if not return_telemetry:
                    return result, tuple(next_states)
                telemetry = encoder_telemetry | {
                    "mamba_layers": block_telemetry, "decoder_activation": decoded,
                    "arm_logits": result["arm_logits"], "arm_action": result["arm"],
                    "gripper_logits": result["gripper_logits"], "final_action": result["action"],
                }
                tensors = [value for value in telemetry.values() if hasattr(value, "dtype")]
                tensors.extend(value for layer in block_telemetry for value in layer.values())
                if enforce_finite and any(not torch.isfinite(value).all() for value in tensors):
                    raise RuntimeError("G2 inference telemetry contains a non-finite value")
                return result, tuple(next_states), telemetry

        return Module()


def heterogeneous_policy_loss(output: dict[str, Any], actions: Any, mask: Any | None = None) -> dict[str, Any]:
    import torch
    import torch.nn.functional as functional

    target = torch.as_tensor(actions, device=output["arm"].device, dtype=output["arm"].dtype)
    if target.shape != output["action"].shape or not torch.isfinite(target).all():
        raise ValueError("G2 target action tensor is invalid")
    exact_gripper = (target[..., 6] == -1.0) | (target[..., 6] == 1.0)
    if torch.any(~exact_gripper) or torch.any(torch.abs(target[..., :6]) > 1.0):
        raise ValueError("G2 targets violate bounded arm or exact categorical gripper support")
    arm_per = functional.huber_loss(output["arm"], target[..., :6], delta=1.0, reduction="none").mean(-1)
    grip_per = functional.cross_entropy(output["gripper_logits"].reshape(-1, 2),
                                        (target[..., 6] > 0).long().reshape(-1), reduction="none").reshape(target.shape[:-1])
    weight = torch.ones_like(arm_per) if mask is None else torch.as_tensor(mask, device=arm_per.device, dtype=arm_per.dtype)
    if weight.shape != arm_per.shape or torch.sum(weight) <= 0:
        raise ValueError("G2 loss mask is empty or malformed")
    arm = torch.sum(arm_per * weight) / torch.sum(weight); gripper = torch.sum(grip_per * weight) / torch.sum(weight)
    return {"loss": arm + gripper, "arm_huber": arm, "gripper_cross_entropy": gripper}

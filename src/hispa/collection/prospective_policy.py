"""Bounded deterministic prospective collector policies."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np

from hispa.collection.collector import CollectorError, concatenate_observation
from hispa.forensics.mitigation import build_bounded_heterogeneous_bc_rnn
from hispa.collection.v5_action import require_v5_action


@dataclass
class PrivilegedLiftExpert:
    """Diagnostic-only Lift expert with physical Panda gripper commands.

    The immutable V5 alternate-expert contract declares the opposite grasp
    sign. This corrected helper is forbidden for scientific use pending a
    separately approved prospective protocol. Active C2/C3 use the BC policy.
    """

    observation_keys: tuple[str, ...]
    controller_translation_scale_metres: float
    cube_position_provider: Callable[[], Any] | None = None
    checkpoint_hash: str = hashlib.sha256(
        b"hispa-v5-diagnostic-lift-expert/v2"
    ).hexdigest()
    observation_dimension: int = 55
    phase: str = "approach"
    grasp_counter: int = 0
    diagnostic_only: bool = False
    lift_target: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.diagnostic_only is not True:
            raise ValueError("corrected scripted expert is diagnostic-only; the immutable V5 contract requires prospective review")
        if self.controller_translation_scale_metres <= 0 or not np.isfinite(
            self.controller_translation_scale_metres
        ):
            raise CollectorError(
                "scripted expert requires a finite positive controller translation scale"
            )
        if (
            len(self.observation_keys) != len(set(self.observation_keys))
            or not self.observation_keys
        ):
            raise CollectorError(
                "scripted expert requires the machine-generated observation keys"
            )

    def start_episode(self) -> None:
        self.phase = "approach"
        self.grasp_counter = 0
        self.lift_target = None

    @staticmethod
    def _position(value: Any, name: str) -> np.ndarray:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        if array.shape != (3,) or not np.isfinite(array).all():
            raise CollectorError(
                f"privileged expert {name} is not a finite three-vector"
            )
        return array

    def action(self, observation: Mapping[str, Any]) -> np.ndarray:
        # The policy explicitly discloses its privileged cube position. It is
        # not part of the scientific 55-D policy input and is never hidden.
        cube_value = (
            self.cube_position_provider()
            if self.cube_position_provider is not None
            else observation.get("cube_pos_privileged")
        )
        cube = self._position(cube_value, "cube position")
        eef = self._position(observation.get("robot0_eef_pos"), "EEF position")
        if self.phase == "approach":
            target = cube + np.asarray([0.0, 0.0, 0.08])
            grip = -1.0
            if np.linalg.norm(target - eef) <= 0.01:
                self.phase = "descend"
        elif self.phase == "descend":
            target = cube + np.asarray([0.0, 0.0, 0.015])
            grip = -1.0
            if np.linalg.norm(target - eef) <= 0.006:
                self.phase = "grasp"
                self.grasp_counter = 0
        elif self.phase == "grasp":
            target = eef.copy()
            grip = 1.0
            self.grasp_counter += 1
            if self.grasp_counter >= 10:
                self.phase = "lift"
                self.lift_target = eef + np.asarray([0.0, 0.0, 0.15])
        elif self.phase == "lift":
            if self.lift_target is None:
                raise CollectorError("scripted expert has no frozen lift target")
            target = self.lift_target
            grip = 1.0
        else:
            raise CollectorError("scripted expert entered an undeclared phase")
        # This saturation is part of the policy's declared bounded head, not
        # evaluator clipping. Zero rotation retains Panda's downward pose.
        translation = np.tanh((target - eef) / self.controller_translation_scale_metres)
        action = np.concatenate((translation, np.zeros(3, dtype=np.float64), [grip]))
        return require_v5_action(action)


class BoundedDeterministicBCRNNPolicy:
    def __init__(
        self,
        state_dict: Mapping[str, Any],
        observation_keys: tuple[str, ...],
        checkpoint_hash: str,
    ):
        import torch

        self.model = build_bounded_heterogeneous_bc_rnn()
        self.model.load_state_dict(dict(state_dict), strict=True)
        self.model.eval()
        self.observation_keys = observation_keys
        self.observation_dimension = 55
        self.checkpoint_hash = checkpoint_hash
        self._state = None
        self._reset_count = 0
        self._last_raw_action: np.ndarray | None = None
        self._torch = torch

    @staticmethod
    def _tensor_sha256(value: Any) -> str:
        array = value.detach().cpu().contiguous().numpy()
        return hashlib.sha256(array.tobytes()).hexdigest()

    def start_episode(self) -> None:
        parameter = next(self.model.parameters())
        layers = int(self.model.rnn.num_layers)
        hidden = int(self.model.rnn.hidden_size)
        shape = (layers, 1, hidden)
        self._state = (
            self._torch.zeros(shape, device=parameter.device, dtype=parameter.dtype),
            self._torch.zeros(shape, device=parameter.device, dtype=parameter.dtype),
        )
        self._reset_count += 1
        self._last_raw_action = None

    @property
    def last_raw_action(self) -> np.ndarray:
        if self._last_raw_action is None:
            raise CollectorError("prospective collector has produced no raw action")
        return self._last_raw_action.copy()

    def recurrent_state_summary(self) -> dict[str, Any]:
        if self._state is None:
            raise CollectorError("prospective collector episode was not explicitly started")
        hidden, cell = self._state
        return {
            "reset_count": self._reset_count,
            "hidden_sha256": self._tensor_sha256(hidden),
            "cell_sha256": self._tensor_sha256(cell),
            "hidden_norm": float(self._torch.linalg.vector_norm(hidden).item()),
            "cell_norm": float(self._torch.linalg.vector_norm(cell).item()),
            "finite": self.recurrent_state_finite,
        }

    @property
    def recurrent_state_finite(self) -> bool:
        if self._state is None:
            return True
        return all(
            bool(self._torch.isfinite(value).all().item()) for value in self._state
        )

    def action(self, observation: Mapping[str, Any]) -> np.ndarray:
        if self._state is None:
            raise CollectorError("prospective collector action requires explicit start_episode")
        vector = concatenate_observation(observation, self.observation_keys)
        with self._torch.no_grad():
            output = self.model(
                self._torch.as_tensor(vector, dtype=self._torch.float32)[None, None],
                self._state,
            )
        self._state = output["state"]
        if not self.recurrent_state_finite:
            raise CollectorError(
                "prospective collector recurrent state became non-finite"
            )
        action = output["action"][0, 0].detach().cpu().numpy().astype(np.float64)
        self._last_raw_action = action.copy()
        return require_v5_action(action)

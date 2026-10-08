"""Repair-only privileged oracle driven by observed, actually executed motion.

The caller supplies prospective geometry and contact rules. This implementation
has no V5 gate authority and does not change the original collector or expert.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError, digest


def action(value) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if (
        result.shape != (7,)
        or not np.isfinite(result).all()
        or np.any(np.abs(result[:6]) > 1)
        or result[6] not in (-1, 1)
    ):
        raise RepairError(
            "unsafe action: finite bounded arms and categorical grip required"
        )
    return result.copy()


def physical(value: dict) -> dict:
    if set(value) != {"eef", "cube", "grasp", "success", "aperture"} or any(
        type(value[k]) is not bool for k in ("grasp", "success")
    ):
        raise RepairError("physical oracle signals are incomplete")
    if (
        type(value["aperture"]) not in (int, float)
        or not np.isfinite(value["aperture"])
        or value["aperture"] < 0
    ):
        raise RepairError("measured finite nonnegative finger aperture required")
    result = {
        "grasp": value["grasp"],
        "success": value["success"],
        "aperture": value["aperture"],
    }
    for key in ("eef", "cube"):
        array = np.asarray(value[key], dtype=np.float64)
        if array.shape != (3,) or not np.isfinite(array).all():
            raise RepairError("physical position must be a finite three-vector")
        result[key] = array.copy()
    return result


@dataclass(frozen=True)
class OracleConfig:
    translation_scale: float
    approach_offset: float
    grasp_offset: float
    approach_tolerance: float
    grasp_tolerance: float
    lift_height: float
    close_contact_steps: int
    reopen_steps: int
    open_aperture: float
    close_attempt_cap: int

    def __post_init__(self):
        for name in (
            "translation_scale",
            "approach_offset",
            "approach_tolerance",
            "grasp_tolerance",
            "lift_height",
            "open_aperture",
        ):
            value = getattr(self, name)
            if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
                raise RepairError("positive finite oracle geometry required")
        if (
            type(self.grasp_offset) not in (float, int)
            or not np.isfinite(self.grasp_offset)
            or self.grasp_offset < 0
        ):
            raise RepairError("nonnegative finite grasp offset required")
        if self.grasp_offset >= self.approach_offset:
            raise RepairError("approach must be above grasp")
        if any(
            type(n) is not int or n <= 0
            for n in (
                self.close_contact_steps,
                self.reopen_steps,
                self.close_attempt_cap,
            )
        ):
            raise RepairError("positive integer physical transition counts required")
        if self.close_attempt_cap < self.close_contact_steps:
            raise RepairError("close attempt cap precedes contact acceptance")


class MotionOracle:
    def __init__(self, config: OracleConfig):
        self.config = config
        self.phase = "approach"
        self.counter = 0
        self.attempt_steps = 0
        self.lift_target = None
        self.last_transition_hash = None

    def propose(self, signals: dict) -> np.ndarray:
        """Pure proposal: calling twice or discarding a label changes no state."""
        p = physical(signals)
        if self.phase == "approach":
            target = p["cube"] + [0, 0, self.config.approach_offset]
            grip = -1
        elif self.phase == "descend":
            target = p["cube"] + [0, 0, self.config.grasp_offset]
            grip = -1
        elif self.phase == "close":
            target = p["cube"] + [0, 0, self.config.grasp_offset]
            grip = 1
        elif self.phase == "lift":
            if self.lift_target is None:
                raise RepairError("lift requires an observed contact transition")
            target, grip = self.lift_target, 1
        elif self.phase == "reopen":
            target = p["cube"] + [0, 0, self.config.approach_offset]
            grip = -1
        else:
            raise RepairError("unknown oracle phase")
        return action(
            np.r_[
                np.tanh((target - p["eef"]) / self.config.translation_scale),
                np.zeros(3),
                grip,
            ]
        )

    def observe(
        self, executed_action, before: dict, after: dict, *, transition_id: str
    ):
        """Advance only once for a real transition; contact, not proposals, lifts."""
        command = action(executed_action)
        p, q = physical(before), physical(after)
        if not isinstance(transition_id, str) or not transition_id:
            raise RepairError("actual transition identity required")
        # Caller IDs are monotonically numbered by the runner; snapshots bind it.
        expected = (
            0 if self.last_transition_hash is None else self.last_transition_hash[0] + 1
        )
        if transition_id != str(expected):
            raise RepairError("duplicate or out-of-order oracle transition")
        if self.phase in ("approach", "descend"):
            if command[6] > 0:
                self.phase, self.counter = "reopen", 0
            else:
                offset = (
                    self.config.approach_offset
                    if self.phase == "approach"
                    else self.config.grasp_offset
                )
                tolerance = (
                    self.config.approach_tolerance
                    if self.phase == "approach"
                    else self.config.grasp_tolerance
                )
                if (
                    q["aperture"] >= self.config.open_aperture
                    and np.linalg.norm(q["eef"] - (q["cube"] + [0, 0, offset]))
                    <= tolerance
                ):
                    self.phase = "descend" if self.phase == "approach" else "close"
                    self.counter = 0
        elif self.phase == "close":
            if command[6] < 0:
                self.phase, self.counter = "reopen", 0
                self.attempt_steps = 0
            else:
                self.attempt_steps += 1
                self.counter = self.counter + 1 if q["grasp"] else 0
                if self.counter >= self.config.close_contact_steps:
                    self.phase = "lift"
                    self.lift_target = q["eef"] + [0, 0, self.config.lift_height]
                elif self.attempt_steps >= self.config.close_attempt_cap:
                    self.phase, self.counter, self.attempt_steps = "reopen", 0, 0
        elif self.phase == "lift":
            if command[6] < 0 or not q["grasp"]:
                self.phase, self.counter, self.lift_target = "reopen", 0, None
                self.attempt_steps = 0
        elif self.phase == "reopen":
            self.counter = (
                self.counter + 1
                if command[6] < 0
                and not q["grasp"]
                and q["aperture"] >= self.config.open_aperture
                else 0
            )
            if self.counter >= self.config.reopen_steps:
                self.phase, self.counter = "approach", 0
        else:
            raise RepairError("unknown oracle phase")
        self.last_transition_hash = (
            expected,
            canonical_json_hash(
                {
                    "id": transition_id,
                    "action": command.tolist(),
                    "before": {
                        k: v.tolist() if isinstance(v, np.ndarray) else v
                        for k, v in p.items()
                    },
                    "after": {
                        k: v.tolist() if isinstance(v, np.ndarray) else v
                        for k, v in q.items()
                    },
                }
            ),
        )

    def export(self) -> dict:
        return {
            "config_hash": canonical_json_hash(self.config.__dict__),
            "phase": self.phase,
            "counter": self.counter,
            "attempt_steps": self.attempt_steps,
            "lift_target": None
            if self.lift_target is None
            else self.lift_target.tolist(),
            "last_transition": self.last_transition_hash,
        }

    def restore(self, state: dict):
        if set(state) != {
            "config_hash",
            "phase",
            "counter",
            "attempt_steps",
            "lift_target",
            "last_transition",
        } or (
            state["config_hash"] != canonical_json_hash(self.config.__dict__)
            or state["phase"] not in {"approach", "descend", "close", "lift", "reopen"}
            or type(state["counter"]) is not int
            or state["counter"] < 0
            or type(state["attempt_steps"]) is not int
            or state["attempt_steps"] < 0
        ):
            raise RepairError("oracle restoration identity differs")
        target = state["lift_target"]
        if (state["phase"] == "lift") != (target is not None):
            raise RepairError("oracle lift history is incomplete")
        if target is not None:
            target = physical(
                {
                    "eef": target,
                    "cube": target,
                    "grasp": True,
                    "success": False,
                    "aperture": 0.0,
                }
            )["eef"]
        last = state["last_transition"]
        if last is not None and (
            not isinstance(last, (list, tuple))
            or len(last) != 2
            or type(last[0]) is not int
            or last[0] < 0
            or not digest(last[1])
        ):
            raise RepairError("oracle transition history is incomplete")
        if last is None and (
            state["phase"] != "approach" or state["counter"] or state["attempt_steps"]
        ):
            raise RepairError("oracle phase lacks executed transition history")
        if (
            state["phase"] in ("approach", "descend", "reopen")
            and state["attempt_steps"] != 0
        ):
            raise RepairError("oracle close clock contradicts phase")
        if state["phase"] in ("approach", "descend") and state["counter"] != 0:
            raise RepairError("oracle contact count contradicts phase")
        if state["phase"] == "close" and not (
            state["counter"] < self.config.close_contact_steps
            and state["counter"]
            <= state["attempt_steps"]
            < self.config.close_attempt_cap
        ):
            raise RepairError("oracle close history exceeds its bounded phase")
        if state["phase"] == "reopen" and state["counter"] >= self.config.reopen_steps:
            raise RepairError("oracle reopen history exceeds its bounded phase")
        if state["phase"] == "lift" and not (
            state["counter"]
            == self.config.close_contact_steps
            <= state["attempt_steps"]
            <= self.config.close_attempt_cap
        ):
            raise RepairError("oracle lift has no accepted contact history")
        self.phase, self.counter, self.lift_target = (
            state["phase"],
            state["counter"],
            target,
        )
        self.last_transition_hash = None if last is None else tuple(last)
        self.attempt_steps = state["attempt_steps"]

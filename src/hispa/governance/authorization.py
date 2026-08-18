"""Configuration-backed, monotonic authorization state."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class AuthorizationError(PermissionError):
    pass


@dataclass(frozen=True)
class AuthorizationState:
    g0_authorized: bool = False
    g1_authorized: bool = False
    training_authorized: bool = False
    history_authorized: bool = False
    attack_validation_authorized: bool = False
    test_access_authorized: bool = False

    @classmethod
    def from_file(cls, path: Path) -> "AuthorizationState":
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = set(cls.__dataclass_fields__)
        if set(payload) != expected or not all(isinstance(value, bool) for value in payload.values()):
            raise ValueError("authorization state must contain exactly the six boolean flags")
        return cls(**payload)

    def require(self, activity: str) -> None:
        required = {
            "notebook_00": (), "g0": ("g0_authorized",), "g1": ("g0_authorized", "g1_authorized"),
            "training": ("g0_authorized", "g1_authorized", "training_authorized"),
            "history": ("training_authorized", "history_authorized"),
            "attack": ("history_authorized", "attack_validation_authorized"),
            "test": ("attack_validation_authorized", "test_access_authorized"),
        }
        if activity not in required:
            raise ValueError(f"unknown governed activity: {activity}")
        missing = [name for name in required[activity] if not getattr(self, name)]
        if missing:
            raise AuthorizationError(f"{activity} is unauthorized: {', '.join(missing)}")

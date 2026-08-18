"""Typed Phase 1 configuration and decisions."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DECISIONS = {"READY_FOR_KAGGLE_EXECUTION", "PASS", "FAIL", "INVALID", "PROTOCOL_MISMATCH"}


@dataclass(frozen=True)
class Phase1Config:
    raw: dict[str, Any]

    @classmethod
    def from_file(cls, path: Path) -> "Phase1Config":
        payload = json.loads(path.read_text(encoding="utf-8"))  # JSON is valid YAML and needs no extra parser.
        required = {"phase", "dataset", "split", "observation", "evidence"}
        if set(payload) != required or payload["phase"] != 1:
            raise ValueError("phase1 configuration has unknown or missing critical fields")
        expected = {
            "dataset": {"path_env", "read_only", "expected_task", "expected_demo_count"},
            "split": {"train_count", "validation_count", "test_count", "seed", "unit"},
            "observation": {"expected_dimension", "normalization_epsilon"},
            "evidence": {"require_clean_worktree_for_finalization", "overwrite_existing_run"},
        }
        for name, keys in expected.items():
            if set(payload[name]) != keys:
                raise ValueError(f"phase1 configuration has invalid {name} fields")
        if payload["dataset"]["path_env"] != "HISPA_DATASET_PATH" or not payload["dataset"]["read_only"]:
            raise ValueError("Phase 1 dataset access must be read-only via HISPA_DATASET_PATH")
        return cls(payload)

    @property
    def dataset(self) -> dict[str, Any]: return self.raw["dataset"]
    @property
    def split(self) -> dict[str, Any]: return self.raw["split"]
    @property
    def observation(self) -> dict[str, Any]: return self.raw["observation"]
    @property
    def evidence(self) -> dict[str, Any]: return self.raw["evidence"]

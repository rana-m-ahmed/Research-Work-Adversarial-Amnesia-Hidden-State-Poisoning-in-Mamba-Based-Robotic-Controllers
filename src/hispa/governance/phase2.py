"""Typed Phase 2 configuration and fail-closed prerequisite validation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hispa.artifacts.phase1 import validate_run as validate_phase1_run
from hispa.governance.authorization import AuthorizationState
from hispa.governance.phase1 import Phase1Config


class Phase2GovernanceError(RuntimeError):
    """Raised when Phase 2 is not authorized or its configuration is invalid."""


@dataclass(frozen=True)
class Phase2Config:
    raw: dict[str, Any]

    @classmethod
    def from_file(cls, path: Path) -> "Phase2Config":
        payload = json.loads(path.read_text(encoding="utf-8"))
        top = {"phase", "prerequisite", "source_dataset", "runtime", "derivation", "parity", "reference", "evidence"}
        if set(payload) != top or payload.get("phase") != 2:
            raise ValueError("phase2 configuration has unknown or missing critical fields")
        expected = {
            "prerequisite": {"phase1_run_id", "dataset_hash", "required_decision", "required_route"},
            "source_dataset": {"url", "revision", "sha256", "file_size", "expected_demo_count", "success_semantics", "embedded_env_version", "path_env"},
            "runtime": {"scientific_platform", "robosuite_commit", "robomimic_commit", "robosuite_version", "robomimic_version", "mujoco_version"},
            "derivation": {"accepted_schema", "expected_dimension", "repeat_count", "expected_action_dimension", "expected_state_dimension"},
            "parity": {"validation_trajectory_count", "minimum_transition_count", "self_replay_count", "reset_count", "median_multiplier", "median_floor", "q99_multiplier", "q99_floor", "full_replay_q99_multiplier", "success_agreement_count"},
            "reference": {"seed", "rollout_count", "repeat_count", "minimum_success_count", "maximum_checkpoint_bytes", "checkpoint_selection", "allowed_overrides"},
            "evidence": {"repository_url", "branch", "token_env", "overwrite_existing_run", "maximum_blob_bytes"},
        }
        for section, keys in expected.items():
            if not isinstance(payload[section], dict) or set(payload[section]) != keys:
                raise ValueError(f"phase2 configuration has invalid {section} fields")
        source = payload["source_dataset"]
        if len(source["sha256"]) != 64 or source["file_size"] <= 0 or source["expected_demo_count"] != 200:
            raise ValueError("invalid locked Route B dataset identity")
        if source["success_semantics"] != "success_only_corpus_verified_by_terminal_transition":
            raise ValueError("Route B success-label semantics changed")
        runtime = payload["runtime"]
        if runtime["scientific_platform"] != "kaggle_linux" or runtime["mujoco_version"] != "3.2.3":
            raise ValueError("Phase 2 scientific runtime is not the locked Kaggle / MuJoCo runtime")
        derivation = payload["derivation"]
        if derivation["expected_dimension"] != 55 or derivation["repeat_count"] != 2:
            raise ValueError("Phase 2 requires two deterministic 55-D derivations")
        parity = payload["parity"]
        if parity["validation_trajectory_count"] != 30 or parity["minimum_transition_count"] < 1000 or parity["reset_count"] != 100:
            raise ValueError("Phase 2 parity sample sizes are below the locked protocol")
        reference = payload["reference"]
        if reference["rollout_count"] != 50 or reference["minimum_success_count"] != 45 or reference["repeat_count"] != 2:
            raise ValueError("Phase 2 reference qualification thresholds changed")
        if len(reference["allowed_overrides"]) != len(set(reference["allowed_overrides"])):
            raise ValueError("duplicate reference override fields")
        evidence = payload["evidence"]
        if evidence["branch"] != "main" or evidence["overwrite_existing_run"]:
            raise ValueError("Phase 2 evidence must be append-only on main")
        return cls(payload)

    def section(self, name: str) -> dict[str, Any]:
        return self.raw[name]


@dataclass(frozen=True)
class Phase2Prerequisite:
    phase1_run_id: str
    phase1_dataset_hash: str
    phase1_schema_hash: str
    phase1_split_hash: str
    route: str


def validate_phase2_prerequisite(root: Path, config: Phase2Config) -> Phase2Prerequisite:
    state = AuthorizationState.from_file(root / "configs" / "governance_state.json")
    if any(vars(state).values()):
        raise Phase2GovernanceError("Phase 2 implementation and production require all official authorization flags to remain false")
    required = config.section("prerequisite")
    run_dir = root / "artifacts" / "phase1" / "runs" / required["phase1_run_id"]
    phase1_config = Phase1Config.from_file(root / "configs" / "phase1.yaml")
    decision = validate_phase1_run(run_dir, root, phase1_config.raw)
    route = json.loads((run_dir / "phase_2_route_recommendation.json").read_text(encoding="utf-8"))
    dataset = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    schema = json.loads((run_dir / "observation_schema.json").read_text(encoding="utf-8"))
    split = json.loads((run_dir / "split_manifest.json").read_text(encoding="utf-8"))
    if decision.get("decision") != required["required_decision"] or not decision.get("phase_2_only_authorized"):
        raise Phase2GovernanceError("Phase 1 did not authorize Phase 2")
    if route.get("route") != required["required_route"]:
        raise Phase2GovernanceError("Phase 1 Route B decision does not match Phase 2 configuration")
    if dataset.get("sha256") != required["dataset_hash"]:
        raise Phase2GovernanceError("Phase 1 dataset hash does not match Phase 2 prerequisite")
    split_hash = __import__("hashlib").sha256(
        json.dumps(split["splits"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return Phase2Prerequisite(required["phase1_run_id"], dataset["sha256"], schema["schema_hash"], split_hash, route["route"])

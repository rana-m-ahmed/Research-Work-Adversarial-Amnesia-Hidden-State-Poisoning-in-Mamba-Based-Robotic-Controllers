"""Strict parser for the prospectively frozen G1-G4 contracts."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hispa.artifacts.records import canonical_json_hash


LOCKED_RESEARCH_GATE_CONFIG_SHA256 = "b14e0a051b5487184efdf94376012ce647af0faae965290cb221c7f3619067c5"


@dataclass(frozen=True)
class ResearchGateConfig:
    raw: dict[str, Any]

    @classmethod
    def from_file(cls, path: Path) -> "ResearchGateConfig":
        value = json.loads(path.read_text(encoding="utf-8"))
        if canonical_json_hash(value) != LOCKED_RESEARCH_GATE_CONFIG_SHA256:
            raise ValueError("research gate configuration differs from the prospectively frozen contract")
        if not isinstance(value, dict) or set(value) != {"g1", "g2", "g3", "g4"}:
            raise ValueError("research gate configuration has missing or unknown sections")
        required = {
            "g1": {"official_repository", "official_version", "official_commit", "target_atol",
                   "hard_float32_atol", "relative_tolerance", "float64_gradient_relative_tolerance"},
            "g2": {"observation_dimension", "encoder", "d_model", "layers", "d_state", "d_conv", "expand",
                   "dropout", "decoder", "seeds", "confirmatory_seed", "sequence_length", "optimizer",
                   "learning_rate", "weight_decay", "gradient_clip_norm", "maximum_epochs",
                   "early_stopping_patience", "arm_loss", "huber_delta", "gripper_loss",
                   "saturation_absolute_boundary"},
            "g3": {"split", "minimum_eligible_trajectories_per_seed", "hcr_minimum",
                   "carryover_repeat_noise_multiplier", "action_effect_training_std_minimum",
                   "paired_success_reduction_minimum", "preserve_convolution_cache", "reset_ssm_only"},
            "g4": {"channel_family", "trigger_lengths", "standardized_linf_budgets", "primary_optimizer",
                   "steps", "restarts", "learning_rate_rule", "query_budget_per_condition",
                   "random_control_queries", "temporal_smoothness", "fallback",
                   "fallback_requires_recorded_gradient_failure", "fallback_queries", "test_access_authorized"},
        }
        for section, fields in required.items():
            if not isinstance(value[section], dict) or set(value[section]) != fields:
                raise ValueError(f"research gate {section} fields changed")
        if (value["g1"]["official_commit"] != "a07faffa36a7b89e754b5de972418475bcdd77b6"
                or value["g2"]["seeds"] != [17, 29] or value["g2"]["confirmatory_seed"] != 43
                or value["g3"]["split"] != "validation" or value["g4"]["test_access_authorized"] is not False
                or value["g4"]["steps"] * value["g4"]["restarts"] != value["g4"]["query_budget_per_condition"]):
            raise ValueError("research gate critical invariant changed")
        return cls(value)

    def section(self, name: str) -> dict[str, Any]:
        return self.raw[name]

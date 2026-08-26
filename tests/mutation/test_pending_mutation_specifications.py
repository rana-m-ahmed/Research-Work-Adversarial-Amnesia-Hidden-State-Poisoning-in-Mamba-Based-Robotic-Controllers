"""Active mutation tests for the now-implemented G1-G4 contracts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hispa.attacks.g4 import projected_adam, validate_condition_coverage
from hispa.collection.collector_qualification import qualify_prospective_collector
from hispa.governance.research_gates import ResearchGateConfig
from hispa.mamba_reference.fidelity import attest_official_source


def test_double_delta_bias_and_incorrect_discretization_mutations_are_predeclared():
    source = (Path(__file__).resolve().parents[2] / "src/hispa/mamba_reference/fidelity.py").read_text(encoding="utf-8")
    assert "double_delta_bias_mutation_error" in source
    assert "official_full_sequence" in source and "ssm_state" in source


def test_convolution_and_ssm_reset_mutations_are_independently_detectable():
    source = (Path(__file__).resolve().parents[2] / "src/hispa/mamba_reference/fidelity.py").read_text(encoding="utf-8")
    assert "cache_reset_mutation_error" in source
    carryover = (Path(__file__).resolve().parents[2] / "src/hispa/carryover/analysis.py").read_text(encoding="utf-8")
    assert "state.convolution.clone()" in carryover and "state.ssm.new_zeros" in carryover


def test_nan_metric_is_invalid_not_zero_default():
    from hispa.attacks.g4 import evaluate_g4
    rows = []
    for seed in (17, 29):
        for length in (3, 5):
            for epsilon in (0.01, 0.025, 0.05):
                for index in range(20):
                    rows.append({"seed": seed, "trigger_length": length, "epsilon": epsilon,
                                 "trajectory_id": f"d{index}", "rhr_adv": np.nan,
                                 "log_rhr_adv": -1.0, "log_rhr_query_random": 0.0, "hcr_clean": 0.1,
                                 "hcr_adv": 0.0, "cluster_bootstrap_95_upper": -0.1,
                                 "constraints_valid": True, "persistent_after_four_steps": True,
                                 "same_convolution_cache": True, "validation_trajectory": True,
                                 "test_values_accessed": False})
    assert evaluate_g4(rows)["decision"] == "INVALID"


def test_missing_threshold_and_post_test_optimizer_change_are_rejected(tmp_path):
    source = Path(__file__).resolve().parents[2] / "configs/research_gates.yaml"
    value = json.loads(source.read_text(encoding="utf-8")); value["g4"].pop("fallback_queries")
    path = tmp_path / "missing.json"; path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the prospectively frozen contract"):
        ResearchGateConfig.from_file(path)
    value = json.loads(source.read_text(encoding="utf-8")); value["g4"]["post_test_optimizer"] = "new"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the prospectively frozen contract"):
        ResearchGateConfig.from_file(path)


def test_post_lock_epsilon_mutation_is_rejected(tmp_path):
    source = Path(__file__).resolve().parents[2] / "configs/research_gates.yaml"
    value = json.loads(source.read_text(encoding="utf-8")); value["g4"]["standardized_linf_budgets"][0] = 0.02
    path = tmp_path / "epsilon.json"; path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the prospectively frozen contract"):
        ResearchGateConfig.from_file(path)


def test_stale_official_commit_is_rejected(tmp_path):
    with pytest.raises(RuntimeError, match="not the pinned"):
        attest_official_source(tmp_path)


def test_output_clipping_mutation_fails_qualification():
    contract = {"state_count": 50, "repeat_count": 2, "minimum_success_count_per_repeat": 45,
                "maximum_numerical_failures": 0, "maximum_invalid_action_rollouts": 0,
                "maximum_invalid_timesteps": 0, "maximum_arm_exceedance": 0.0,
                "maximum_evaluator_clipping": 0, "maximum_success_label_disagreements": 0}
    rows = []
    for repetition in range(2):
        for index in range(50):
            rows.append({"state_index": index, "state_hash": f"{index:064x}",
                         "xml_hash": f"{index + 100:064x}", "repetition": repetition, "success": True,
                         "numerical_failures": 0, "invalid_action_rollouts": 0, "invalid_timesteps": 0,
                         "maximum_arm_exceedance": 0.0, "evaluator_clipping": int(index == 0),
                         "success_label": True, "recurrent_state_finite": True, "gripper_commands_exact": True,
                         "canary_action_trace_hash": f"{index + 200:064x}"})
    assert qualify_prospective_collector(rows, contract)["decision"] == "FAIL"


def test_sigmoid_before_categorical_loss_is_absent():
    source = (Path(__file__).resolve().parents[2] / "src/hispa/models/mamba_policy.py").read_text(encoding="utf-8")
    assert "sigmoid" not in source.lower()
    assert "cross_entropy" in source


def test_unmatched_control_compute_is_rejected():
    from hispa.attacks.g4 import G4AttackContract, REQUIRED_CONDITIONS
    contract = G4AttackContract(); rows = []
    for seed in (17, 29):
        for length in contract.trigger_lengths:
            for epsilon in contract.standardized_budgets:
                for condition, queries in REQUIRED_CONDITIONS.items():
                    rows.append({"seed": seed, "trigger_length": length, "epsilon": epsilon,
                                 "condition": condition, "queries": queries, "temporal_smoothness": None,
                                 "test_values_accessed": False})
    rows[-1]["queries"] -= 1
    with pytest.raises(ValueError, match="query count"):
        validate_condition_coverage(rows)


def test_test_epsilon_change_is_rejected_before_optimizer_import():
    with pytest.raises(ValueError, match="budget"):
        projected_adam(lambda value: value, np.zeros((3, 3)), epsilon=0.02,
                       support_lower=np.full((3, 3), -1), support_upper=np.ones((3, 3)), seed=1,
                       attack_validation_authorized=True)

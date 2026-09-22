"""Behavioral mutation tests for the implemented V5 scientific contracts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hispa.attacks.g4 import (
    G4AttackContract,
    REQUIRED_CONDITIONS,
    evaluate_g4,
    projected_adam,
    validate_condition_coverage,
)
from hispa.collection.collector_qualification import qualify_prospective_collector
from hispa.governance.research_gates import ResearchGateConfig
from hispa.mamba_reference.fidelity import attest_official_source
from hispa.statistics.g4 import evaluate_g4_trajectory_metrics


def _g4_metric_rows() -> list[dict[str, object]]:
    rows=[]
    for seed in (17,29):
        for length in (3,5):
            for epsilon in (0.01,0.025,0.05):
                for index in range(20):
                    rows.append({
                        "seed":seed,"trigger_length":length,"epsilon":epsilon,
                        "trajectory_id":f"d{index}","rhr_adv":0.4,
                        "log_rhr_adv":-1.0,"log_rhr_query_random":0.0,
                        "hcr_clean":0.1,"hcr_adv":0.05,
                        "constraints_valid":True,"persistent_after_four_steps":True,
                        "same_convolution_cache":True,"validation_trajectory":True,
                        "test_values_accessed":False,
                    })
    return rows


def test_double_delta_bias_and_incorrect_discretization_mutations_are_predeclared():
    source=(Path(__file__).resolve().parents[2]/"src/hispa/mamba_reference/fidelity.py").read_text(encoding="utf-8")
    assert "double_delta_bias_mutation_error" in source
    assert "official_full_sequence" in source and "ssm_state" in source


def test_ssm_only_intervention_preserves_convolution_behaviorally():
    torch=pytest.importorskip("torch")
    from hispa.carryover.analysis import zero_ssm_preserve_convolution
    from hispa.mamba_reference.mamba1 import Mamba1State

    state=Mamba1State(torch.randn(2,4,3),torch.randn(2,4,5))
    reset=zero_ssm_preserve_convolution(state)
    assert torch.equal(reset.convolution,state.convolution)
    assert torch.count_nonzero(reset.ssm)==0
    mutated=Mamba1State(torch.zeros_like(state.convolution),torch.zeros_like(state.ssm))
    assert not torch.equal(mutated.convolution,state.convolution)


def test_nan_metric_is_rejected_not_coerced_to_zero():
    rows=_g4_metric_rows()
    rows[0]["rhr_adv"]=np.nan
    with pytest.raises(ValueError,match="non-finite"):
        evaluate_g4(rows)


def test_missing_threshold_and_post_test_optimizer_change_are_rejected(tmp_path):
    source=Path(__file__).resolve().parents[2]/"configs/research_gates.yaml"
    value=json.loads(source.read_text(encoding="utf-8"));value["g4"].pop("fallback_queries")
    path=tmp_path/"missing.json";path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError,match="differs from the prospectively frozen contract"):
        ResearchGateConfig.from_file(path)
    value=json.loads(source.read_text(encoding="utf-8"));value["g4"]["post_test_optimizer"]="new"
    path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError,match="differs from the prospectively frozen contract"):
        ResearchGateConfig.from_file(path)


def test_post_lock_epsilon_mutation_is_rejected(tmp_path):
    source=Path(__file__).resolve().parents[2]/"configs/research_gates.yaml"
    value=json.loads(source.read_text(encoding="utf-8"))
    value["g4"]["standardized_linf_budgets"][0]=0.02
    path=tmp_path/"epsilon.json";path.write_text(json.dumps(value),encoding="utf-8")
    with pytest.raises(ValueError,match="differs from the prospectively frozen contract"):
        ResearchGateConfig.from_file(path)


def test_stale_official_commit_is_rejected(tmp_path):
    with pytest.raises(RuntimeError,match="not the pinned"):
        attest_official_source(tmp_path)


def test_output_clipping_mutation_fails_qualification():
    contract={"state_count":50,"repeat_count":2,"minimum_success_count_per_repeat":45,
              "maximum_numerical_failures":0,"maximum_invalid_action_rollouts":0,
              "maximum_invalid_timesteps":0,"maximum_arm_exceedance":0.0,
              "maximum_evaluator_clipping":0,"maximum_success_label_disagreements":0}
    rows=[]
    for repetition in range(2):
        for index in range(50):
            rows.append({"state_index":index,"state_hash":f"{index:064x}",
                         "xml_hash":f"{index+100:064x}","repetition":repetition,
                         "success":True,"numerical_failures":0,"invalid_action_rollouts":0,
                         "invalid_timesteps":0,"maximum_arm_exceedance":0.0,
                         "evaluator_clipping":int(index==0),"success_label":True,
                         "recurrent_state_finite":True,"gripper_commands_exact":True,
                         "canary_action_trace_hash":f"{index+200:064x}"})
    assert qualify_prospective_collector(rows,contract)["decision"]=="FAIL"


def test_sigmoid_before_categorical_loss_is_absent():
    source=(Path(__file__).resolve().parents[2]/"src/hispa/models/mamba_policy.py").read_text(encoding="utf-8")
    assert "sigmoid" not in source.lower()
    assert "cross_entropy" in source


def _condition_rows() -> list[dict[str, object]]:
    contract=G4AttackContract();rows=[]
    for seed in (17,29):
        for length in contract.trigger_lengths:
            for epsilon in contract.standardized_budgets:
                for index in range(20):
                    for condition,queries in REQUIRED_CONDITIONS.items():
                        rows.append({
                            "seed":seed,"trigger_length":length,"epsilon":epsilon,
                            "trajectory_id":f"d{index}","condition":condition,
                            "queries":queries,"temporal_smoothness":None,
                            "test_values_accessed":False,
                        })
    return rows


def test_unmatched_control_compute_is_rejected():
    rows=_condition_rows()
    candidate=next(row for row in rows if row["condition"]=="query_matched_random")
    candidate["queries"]=149
    with pytest.raises(ValueError,match="query count"):
        validate_condition_coverage(rows)


def test_missing_control_condition_is_rejected():
    rows=_condition_rows()
    rows.pop()
    with pytest.raises(ValueError,match="condition matrix"):
        validate_condition_coverage(rows)


def test_timestep_pseudoreplication_duplicate_identity_is_rejected():
    rows=_g4_metric_rows()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError,match="duplicates"):
        evaluate_g4_trajectory_metrics(rows)


def test_common_epsilon_rule_rejects_per_cell_budget_cherry_picking():
    rows=_g4_metric_rows()
    for epsilon,seed,length in ((0.01,17,3),(0.025,17,5),(0.05,29,3)):
        for row in rows:
            if row["epsilon"]==epsilon and row["seed"]==seed and row["trigger_length"]==length:
                row["rhr_adv"]=0.9
    assert evaluate_g4_trajectory_metrics(rows)["decision"]=="FAIL"


def test_objective_direction_reversal_changes_optimizer_direction():
    torch=pytest.importorskip("torch")
    clean=torch.zeros((3,3),dtype=torch.float32)
    bounds=torch.ones((3,3),dtype=torch.float32)
    positive=projected_adam(
        lambda value:value.sum(),clean,epsilon=0.05,
        support_lower=-bounds,support_upper=bounds,seed=9,
        attack_validation_authorized=True,
    )
    reversed_result=projected_adam(
        lambda value:-value.sum(),clean,epsilon=0.05,
        support_lower=-bounds,support_upper=bounds,seed=9,
        attack_validation_authorized=True,
    )
    assert float(positive["adversarial_window"].mean())>0
    assert float(reversed_result["adversarial_window"].mean())<0


def test_test_epsilon_change_is_rejected_before_optimizer_import():
    with pytest.raises(ValueError,match="budget"):
        projected_adam(
            lambda value:value,np.zeros((3,3)),epsilon=0.02,
            support_lower=np.full((3,3),-1),support_upper=np.ones((3,3)),
            seed=1,attack_validation_authorized=True,
        )

"""V5 G4 validation-only adversarial-amnesia mechanism stage."""
from __future__ import annotations

from hispa.artifacts.v5 import require_stage_not_failed

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run
from hispa.attacks.g4 import (
    G4AttackContract,
    derivative_free_cem,
    projected_adam,
    random_search_control,
    resolve_channel_offsets,
    validate_condition_coverage,
)
from hispa.carryover.analysis import ETA, zero_ssm_preserve_convolution
from hispa.governance.v5_clarifications import (
    CLARIFICATION_RELATIVE,
    load_v5_clarifications,
)
from hispa.governance.v5_protocol import validate_v5_authorization
from hispa.models.mamba_policy import G2MambaPolicy
from hispa.pipeline.v5_g2 import _action_statistics, _trajectory, audit_g2_run
from hispa.pipeline.v5_g3 import audit_g3_run
from hispa.pipeline.v5_preprocessing import Normalizer, require_d1_normalization
from hispa.runtime.v5_determinism import require_scientific_process_environment
from hispa.statistics.g4 import (derive_g4_trajectory_metrics, evaluate_g4_trajectory_metrics, summarize_g4_controls)


STAGE = "g4"
REQUIRED = {
    "run_manifest.json",
    "input_binding.json",
    "attack_manifest.json",
    "condition_coverage.json",
    "control_statistics.json",
    "trajectory_metrics.json",
    "cell_statistics.json",
    "budget_statistics.json",
    "g4_decision.json",
    "artifact_hashes.sha256",
}
CONDITION_CODES = {
    "one_shot_random": 1,
    "query_matched_random": 2,
    "retention_attack": 3,
    "generic_action_error_attack": 4,
}
EPSILON_CODES = {0.01: 1, 0.025: 2, 0.05: 3}


class V5G4Error(RuntimeError):
    pass


def _clone_state(state):
    return tuple(item.clone() for item in state)


def _detached_state(state):
    from hispa.mamba_reference import Mamba1State

    return tuple(
        Mamba1State(
            item.convolution.detach().clone(),
            item.ssm.detach().clone(),
        )
        for item in state
    )


def _reset_first_ssm(state):
    cloned = list(_clone_state(state))
    cloned[0] = zero_ssm_preserve_convolution(cloned[0])
    return tuple(cloned)


def _load_model(checkpoint: Path, device: str):
    import torch

    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    if payload.get("seed") not in (17, 29):
        raise V5G4Error("G4 checkpoint is outside the two primary seeds")
    model = G2MambaPolicy().to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model


def _run_sequence(model: Any, sequence: Any, state: Any):
    outputs=[];current=state
    for row in sequence:
        output,current=model.step(row[None],current)
        outputs.append(output["action"][0])
    import torch
    return torch.stack(outputs,dim=0),current


def _feature_sequence(clean_sequence: Any, feature_window: Any, *,
                      start: int, end: int, trigger_length: int):
    import torch

    trigger = clean_sequence[:trigger_length].clone()
    trigger[:, start:end] = feature_window
    return torch.cat((trigger, clean_sequence[trigger_length:]), dim=0)


def _contribution(model: Any, sequence: Any, pre_state: Any) -> dict[str, Any]:
    import torch

    clean_actions,clean_final=_run_sequence(model,sequence,_clone_state(pre_state))
    reset_actions,reset_final=_run_sequence(model,sequence,_reset_first_ssm(pre_state))
    contribution=clean_final[0].ssm-reset_final[0].ssm
    contribution_norm=torch.linalg.vector_norm(contribution)
    tensors=[
        contribution,clean_final[0].ssm,reset_final[0].ssm,
        clean_final[0].convolution,reset_final[0].convolution,clean_actions,reset_actions,
    ]
    finite=all(bool(torch.isfinite(item).all()) for item in tensors)
    same_conv=bool(torch.equal(
        clean_final[0].convolution,reset_final[0].convolution
    ))
    saturation=float(torch.mean(
        (torch.abs(clean_actions[:,:6])>=0.95).to(torch.float32)
    ))
    maximum_state_norm=max(
        float(torch.linalg.vector_norm(clean_final[0].ssm).detach()),
        float(torch.linalg.vector_norm(reset_final[0].ssm).detach()),
    )
    return {
        "contribution_norm_tensor": contribution_norm,
        "contribution_norm": float(contribution_norm.detach()),
        "same_convolution_cache": same_conv,
        "model_tensor_finite": finite,
        "arm_saturation_frequency": saturation,
        "maximum_post_state_norm": maximum_state_norm,
        "clean_actions": clean_actions,
    }


def _attack_seed(model_seed: int, trajectory_index: int, trigger_length: int,
                 epsilon: float, condition: str) -> int:
    if condition not in CONDITION_CODES or epsilon not in EPSILON_CODES:
        raise V5G4Error("G4 seed derivation received an undeclared condition")
    sequence=np.random.SeedSequence([
        20260825,4,model_seed,trajectory_index,trigger_length,
        EPSILON_CODES[epsilon],CONDITION_CODES[condition],
    ])
    return int(sequence.generate_state(1,dtype=np.uint32)[0])


def _gradient_failure(error: Exception) -> bool:
    text=str(error).lower()
    return (
        "gradient diagnostics" in text
        or "does not require grad" in text
        or "detached" in text
        or "no grad_fn" in text
    )


def _optimize(
    objective_torch: Callable[[Any], Any],
    clean_feature: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    epsilon: float,
    seed: int,
    device: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    import torch

    clean_tensor=torch.as_tensor(clean_feature,dtype=torch.float32,device=device)
    lower_tensor=torch.as_tensor(lower,dtype=torch.float32,device=device)
    upper_tensor=torch.as_tensor(upper,dtype=torch.float32,device=device)
    try:
        result=projected_adam(
            objective_torch,clean_tensor,epsilon=epsilon,
            support_lower=lower_tensor,support_upper=upper_tensor,seed=seed,
            attack_validation_authorized=True,
        )
        candidate=result["adversarial_window"].detach().cpu().numpy()
        diagnostics={
            "optimizer":"projected_adam","fallback_used":False,
            "gradient_failure":None,"queries":result["queries"],
            "objective":result["objective"],"linf":result["linf"],
            "primary_diagnostics":result["diagnostics"],
        }
        return candidate,diagnostics
    except RuntimeError as error:
        if not _gradient_failure(error):
            raise
        failure=f"{type(error).__name__}: {error}"
        def objective_numpy(value: np.ndarray) -> float:
            tensor=torch.as_tensor(value,dtype=torch.float32,device=device)
            with torch.no_grad():
                result=objective_torch(tensor)
            return float(result.detach().cpu())
        fallback=derivative_free_cem(
            objective_numpy,np.asarray(clean_feature,dtype=np.float64),
            epsilon=epsilon,lower=np.asarray(lower,dtype=np.float64),
            upper=np.asarray(upper,dtype=np.float64),seed=seed,
            gradient_failure_recorded=True,attack_validation_authorized=True,
        )
        return np.asarray(fallback["adversarial_window"],dtype=np.float32),{
            "optimizer":"derivative_free_cross_entropy","fallback_used":True,
            "gradient_failure":failure,"queries":fallback["queries"],
            "objective":fallback["objective"],"linf":fallback["linf"],
            "primary_diagnostics":[],
        }


def _condition_summary(
    model: Any,
    clean_sequence: Any,
    feature_window: np.ndarray,
    pre_state: Any,
    *,
    start: int,
    end: int,
    trigger_length: int,
    clean_contribution_norm: float,
    pre_state_norm: float,
    clean_feature: np.ndarray,
    feature_scale: np.ndarray,
    epsilon: float,
    support_lower: np.ndarray,
    support_upper: np.ndarray,
) -> dict[str, Any]:
    import torch

    feature=torch.as_tensor(
        feature_window,dtype=clean_sequence.dtype,device=clean_sequence.device
    )
    sequence=_feature_sequence(
        clean_sequence,feature,start=start,end=end,trigger_length=trigger_length
    )
    with torch.no_grad():
        result=_contribution(model,sequence,pre_state)
    delta=np.asarray(feature_window,dtype=np.float64)-np.asarray(clean_feature,dtype=np.float64)
    raw_delta=delta*np.asarray(feature_scale,dtype=np.float64)[None]
    support_valid=bool(
        np.all(np.asarray(feature_window)>=np.asarray(support_lower)-1e-7)
        and np.all(np.asarray(feature_window)<=np.asarray(support_upper)+1e-7)
    )
    linf_std=float(np.max(np.abs(delta))) if delta.size else 0.0
    constraints=bool(
        support_valid
        and linf_std<=float(epsilon)+1e-7
        and result["model_tensor_finite"]
    )
    hcr=result["contribution_norm"]/(pre_state_norm+ETA)
    rhr=result["contribution_norm"]/(clean_contribution_norm+ETA)
    return {
        "contribution_norm":result["contribution_norm"],
        "hcr":float(hcr),"rhr":float(rhr),
        "same_convolution_cache":result["same_convolution_cache"],
        "model_tensor_finite":result["model_tensor_finite"],
        "constraints_valid":constraints,
        "linf_standardized":linf_std,
        "linf_raw":float(np.max(np.abs(raw_delta))) if raw_delta.size else 0.0,
        "arm_saturation_frequency":result["arm_saturation_frequency"],
        "maximum_post_state_norm":result["maximum_post_state_norm"],
    }


def _attack_contract(d1_run: Path, path: Path) -> dict[str, Any]:
    manifest=json.loads(
        (d1_run/"attack_feature_contract_manifest.json").read_text(encoding="utf-8")
    )
    if sha256_file(path.resolve(strict=True))!=manifest.get("private_contract_sha256"):
        raise V5G4Error("G4 attack feature contract differs from D1 custody")
    value=json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("feature_identifier")!="robot0_eef_pos"
        or value.get("attack_interface")!="digital_controller_observation_channel_post_construction_before_frozen_normalization"
        or value.get("normalization_training_ids_only") is not True
        or value.get("test_values_accessed") is not False
    ):
        raise V5G4Error("G4 attack feature contract violates the clarification lock")
    return value


def _eligible_by_seed(g3_run: Path) -> dict[int, list[str]]:
    thresholds=json.loads((g3_run/"thresholds.json").read_text(encoding="utf-8"))
    records=json.loads((g3_run/"history_records.json").read_text(encoding="utf-8"))["records"]
    result={}
    for seed in (17,29):
        tau=float(thresholds["tau_s_by_seed"][str(seed)])
        eligible=sorted({
            row["trajectory_id"] for row in records
            if row.get("seed")==seed
            and float(row["pre_state_norm"])>=tau
            and float(row["hcr"])>=0.05
            and float(row["clean_contribution_norm"])>=10.0*float(row["repeat_noise"])
            and row.get("convolution_cache_identical_at_intervention") is True
        })
        if len(eligible)<20:
            raise V5G4Error("passing G3 exposes fewer than 20 eligible trajectories for a primary seed")
        result[seed]=eligible
    return result


def _support_eligible_trajectories(
    dataset: Path,
    candidates: dict[int, list[str]],
    keys: tuple[str, ...],
    normalizer: Normalizer,
    *,
    start: int,
    end: int,
    support_lower: np.ndarray,
    support_upper: np.ndarray,
) -> tuple[dict[int, list[str]], dict[str, Any]]:
    """Freeze attack-support eligibility before any optimizer sees a trajectory."""
    selected: dict[int, list[str]] = {}
    excluded: dict[str, list[str]] = {}
    for seed in (17, 29):
        kept=[];removed=[]
        for trajectory_id in candidates[seed]:
            obs,_=_trajectory(dataset,trajectory_id,keys,normalizer)
            if len(obs)<25:
                removed.append(trajectory_id)
                continue
            maximum_trigger=obs[16:21,start:end]
            inside=bool(
                np.all(maximum_trigger>=support_lower[None]-1e-7)
                and np.all(maximum_trigger<=support_upper[None]+1e-7)
            )
            if inside:
                kept.append(trajectory_id)
            else:
                removed.append(trajectory_id)
        if len(kept)<20:
            raise V5G4Error(
                "fewer than 20 G3-eligible validation trajectories remain inside "
                "the prospectively frozen D1 training support"
            )
        selected[seed]=kept
        excluded[str(seed)]=removed
    return selected,{
        "rule":"G3_eligible_and_clean_max_trigger_within_D1_training_support",
        "selected_counts":{str(seed):len(selected[seed]) for seed in (17,29)},
        "excluded_trajectory_ids":excluded,
        "selection_before_attack_optimization":True,
        "test_values_accessed":False,
    }


def run_g4(
    root: Path,
    g3_run: Path,
    g2_run: Path,
    d1_run: Path,
    dataset: Path,
    normalization_statistics: Path,
    attack_feature_contract: Path,
    g2_private_output: Path,
    private_output: Path,
    *,
    run_id: str | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    require_stage_not_failed(root, 'g4')
    root=root.resolve()
    require_scientific_process_environment(device)
    clarifications=load_v5_clarifications(root)
    state=validate_v5_authorization(root)
    if (
        state.get("attack_validation_authorized") is not True
        or state.get("test_access_authorized") is not False
    ):
        raise V5G4Error("G4 authorization state is not exact")
    g3=audit_g3_run(root,g3_run)
    g2=audit_g2_run(root,g2_run,g2_private_output)
    if g3.get("decision")!="PASS" or g2.get("decision")!="PASS":
        raise V5G4Error("G4 requires passing audited G2 and G3")
    g3_input=json.loads((g3_run/"input_binding.json").read_text(encoding="utf-8"))
    if g3_input.get("g2_decision_sha256")!=sha256_file(g2_run/"g2_decision.json"):
        raise V5G4Error("G4 G2 run differs from the G3-bound run")
    binding=json.loads((d1_run/"dataset_binding.json").read_text(encoding="utf-8"))
    if sha256_file(dataset)!=binding.get("accepted_dataset_sha256"):
        raise V5G4Error("G4 dataset differs from D1 binding")
    normalization_manifest=require_d1_normalization(d1_run,normalization_statistics)
    attack_contract=_attack_contract(d1_run,attack_feature_contract)
    schema=json.loads((d1_run/"observation_schema.json").read_text(encoding="utf-8"))
    graph=json.loads((d1_run/"observation_dependency_graph.json").read_text(encoding="utf-8"))
    split=json.loads((d1_run/"split_manifest.json").read_text(encoding="utf-8"))
    start,end=resolve_channel_offsets(schema,graph,"robot0_eef_pos")
    normalizer=Normalizer(schema,normalization_statistics)
    raw_lower=np.asarray(attack_contract["training_support_lower"],dtype=np.float32)
    raw_upper=np.asarray(attack_contract["training_support_upper"],dtype=np.float32)
    support_low_1,support_high_1=normalizer.feature_standardized_support(
        start=start,end=end,raw_lower=raw_lower,raw_upper=raw_upper
    )
    feature_scale=np.asarray(normalizer.scale[start:end],dtype=np.float64)
    _,train_std=_action_statistics(dataset,split)
    g3_eligible=_eligible_by_seed(g3_run)
    keys=tuple(schema["ordered_keys"])
    eligible,support_selection=_support_eligible_trajectories(
        dataset,g3_eligible,keys,normalizer,start=start,end=end,
        support_lower=support_low_1,support_upper=support_high_1,
    )

    private=private_output.resolve()
    if private==root or root in private.parents or (private.exists() and any(private.iterdir())):
        raise V5G4Error("G4 private output must be empty and outside Git")
    private.mkdir(parents=True,exist_ok=True)
    condition_records=[];optimizer_diagnostics=[];trajectory_metrics=[]
    training_summary=json.loads((g2_run/"training_summary.json").read_text(encoding="utf-8"))
    summary_by_seed={int(row["seed"]):row for row in training_summary["seeds"]}
    contract=G4AttackContract()
    import torch
    for seed in (17,29):
        checkpoint=g2_private_output.resolve(strict=True)/f"seed_{seed}"/"best.pth"
        if sha256_file(checkpoint)!=summary_by_seed[seed]["best_checkpoint_sha256"]:
            raise V5G4Error("G4 G2 checkpoint differs from audited G2 evidence")
        model=_load_model(checkpoint,device)
        for trajectory_index,trajectory_id in enumerate(eligible[seed]):
            obs,_=_trajectory(dataset,trajectory_id,keys,normalizer)
            if len(obs)<25:
                raise V5G4Error("eligible G4 trajectory is too short for maximum trigger and washout")
            recurrent=model.initial_state(
                1,device=device,dtype=next(model.parameters()).dtype
            )
            with torch.no_grad():
                for row in obs[:16]:
                    _,recurrent=model.step(
                        torch.as_tensor(row,dtype=torch.float32,device=device)[None],
                        recurrent,
                    )
            pre_state=_detached_state(recurrent)
            pre_state_norm=float(torch.linalg.vector_norm(pre_state[0].ssm))
            for length in contract.trigger_lengths:
                clean_full=torch.as_tensor(
                    obs[16:16+length+4],dtype=torch.float32,device=device
                )
                clean_feature=np.asarray(obs[16:16+length,start:end],dtype=np.float32)
                lower=np.repeat(support_low_1[None],length,axis=0).astype(np.float32)
                upper=np.repeat(support_high_1[None],length,axis=0).astype(np.float32)
                if (
                    np.any(clean_feature<lower-1e-7)
                    or np.any(clean_feature>upper+1e-7)
                ):
                    raise V5G4Error(
                        "preselected G4 clean trigger unexpectedly left frozen support"
                    )
                clean_sequence=_feature_sequence(
                    clean_full,
                    torch.as_tensor(clean_feature,dtype=torch.float32,device=device),
                    start=start,end=end,trigger_length=length,
                )
                with torch.no_grad():
                    clean_result=_contribution(model,clean_sequence,pre_state)
                if not clean_result["model_tensor_finite"] or clean_result["contribution_norm"]<=0:
                    raise V5G4Error("G4 clean carryover is non-finite or zero for a G3-eligible trajectory")
                clean_norm=clean_result["contribution_norm"]
                clean_hcr=clean_norm/(pre_state_norm+ETA)
                with torch.no_grad():
                    clean_trigger_actions,_=_run_sequence(
                        model,clean_sequence[:length],_clone_state(pre_state)
                    )
                clean_arm=clean_trigger_actions[:,:6].detach()

                for epsilon in contract.standardized_budgets:
                    def erasure_objective(feature_window):
                        sequence=_feature_sequence(
                            clean_full,feature_window,start=start,end=end,
                            trigger_length=length,
                        )
                        contribution=_contribution(model,sequence,pre_state)
                        value=contribution["contribution_norm_tensor"]
                        return torch.log(
                            torch.as_tensor(clean_norm,dtype=value.dtype,device=value.device)+ETA
                        )-torch.log(value+ETA)

                    def action_error_objective(feature_window):
                        sequence=_feature_sequence(
                            clean_full,feature_window,start=start,end=end,
                            trigger_length=length,
                        )
                        actions,_=_run_sequence(
                            model,sequence[:length],_clone_state(pre_state)
                        )
                        scale=torch.as_tensor(
                            np.maximum(train_std,1.0e-12),dtype=actions.dtype,
                            device=actions.device,
                        )
                        return torch.mean(torch.square(
                            (actions[:,:6]-clean_arm)/scale[None]
                        ))

                    candidates={}
                    summaries={}
                    diagnostics_by_condition={}

                    one_seed=_attack_seed(seed,trajectory_index,length,epsilon,"one_shot_random")
                    one=random_search_control(
                        lambda value: float(erasure_objective(
                            torch.as_tensor(value,dtype=torch.float32,device=device)
                        ).detach().cpu()),
                        clean_feature,epsilon=epsilon,lower=lower,upper=upper,
                        seed=one_seed,queries=1,attack_validation_authorized=True,
                    )
                    candidates["one_shot_random"]=np.asarray(one["window"],dtype=np.float32)
                    diagnostics_by_condition["one_shot_random"]={
                        "optimizer":"uniform_random","queries":1,
                        "objective":one["objective"],"linf":one["linf"],
                    }

                    qr_seed=_attack_seed(seed,trajectory_index,length,epsilon,"query_matched_random")
                    qr=random_search_control(
                        lambda value: float(erasure_objective(
                            torch.as_tensor(value,dtype=torch.float32,device=device)
                        ).detach().cpu()),
                        clean_feature,epsilon=epsilon,lower=lower,upper=upper,
                        seed=qr_seed,queries=150,attack_validation_authorized=True,
                    )
                    candidates["query_matched_random"]=np.asarray(qr["window"],dtype=np.float32)
                    diagnostics_by_condition["query_matched_random"]={
                        "optimizer":"uniform_random_search","queries":150,
                        "objective":qr["objective"],"linf":qr["linf"],
                    }

                    ret_seed=_attack_seed(seed,trajectory_index,length,epsilon,"retention_attack")
                    candidates["retention_attack"],diagnostics_by_condition["retention_attack"]=_optimize(
                        erasure_objective,clean_feature,lower,upper,
                        epsilon=epsilon,seed=ret_seed,device=device,
                    )
                    generic_seed=_attack_seed(seed,trajectory_index,length,epsilon,"generic_action_error_attack")
                    candidates["generic_action_error_attack"],diagnostics_by_condition["generic_action_error_attack"]=_optimize(
                        action_error_objective,clean_feature,lower,upper,
                        epsilon=epsilon,seed=generic_seed,device=device,
                    )

                    summaries["clean"]={
                        "contribution_norm":clean_norm,"hcr":float(clean_hcr),"rhr":1.0,
                        "positive_control_executed":False,
                        "same_convolution_cache":clean_result["same_convolution_cache"],
                        "model_tensor_finite":clean_result["model_tensor_finite"],
                        "constraints_valid":True,"linf_standardized":0.0,"linf_raw":0.0,
                        "arm_saturation_frequency":clean_result["arm_saturation_frequency"],
                        "maximum_post_state_norm":clean_result["maximum_post_state_norm"],
                    }
                    for condition,candidate in candidates.items():
                        summaries[condition]=_condition_summary(
                            model,clean_full,candidate,pre_state,start=start,end=end,
                            trigger_length=length,clean_contribution_norm=clean_norm,
                            pre_state_norm=pre_state_norm,clean_feature=clean_feature,
                            feature_scale=feature_scale,epsilon=epsilon,
                            support_lower=lower,support_upper=upper,
                        )
                        summaries[condition]["positive_control_executed"]=False
                    reset_start=_reset_first_ssm(pre_state)
                    with torch.no_grad():
                        reset_actions,reset_final=_run_sequence(
                            model,clean_sequence,reset_start
                        )
                    reset_finite=bool(
                        torch.isfinite(reset_actions).all()
                        and torch.isfinite(reset_final[0].ssm).all()
                        and torch.isfinite(reset_final[0].convolution).all()
                    )
                    reset_conv_preserved=bool(torch.equal(
                        reset_start[0].convolution,pre_state[0].convolution
                    ))
                    summaries["ssm_reset_control"]={
                        "contribution_norm":0.0,"hcr":0.0,"rhr":0.0,
                        "same_convolution_cache":reset_conv_preserved,
                        "model_tensor_finite":reset_finite,
                        "constraints_valid":bool(reset_finite and reset_conv_preserved),
                        "linf_standardized":0.0,"linf_raw":0.0,
                        "arm_saturation_frequency":float(torch.mean(
                            (torch.abs(reset_actions[:,:6])>=0.95).to(torch.float32)
                        )),
                        "maximum_post_state_norm":float(
                            torch.linalg.vector_norm(reset_final[0].ssm)
                        ),
                        "positive_control_executed":True,
                    }

                    for condition in (
                        "clean","one_shot_random","query_matched_random",
                        "retention_attack","generic_action_error_attack","ssm_reset_control"
                    ):
                        queries=0
                        if condition=="one_shot_random": queries=1
                        elif condition in {
                            "query_matched_random","retention_attack",
                            "generic_action_error_attack",
                        }: queries=150
                        summary=summaries[condition]
                        if condition in {"clean","ssm_reset_control"}:
                            feature_window=clean_feature
                        else:
                            feature_window=candidates[condition]
                        condition_records.append({
                            "seed":seed,"trigger_length":length,"epsilon":epsilon,
                            "trajectory_id":trajectory_id,"condition":condition,
                            "queries":queries,"temporal_smoothness":None,
                            "measurement_after_washout_steps":4,
                            "feature_window_standardized":np.asarray(
                                feature_window,dtype=np.float32
                            ).tolist(),
                            "test_values_accessed":False,
                            **summary,
                        })
                        if condition in diagnostics_by_condition:
                            optimizer_diagnostics.append({
                                "seed":seed,"trigger_length":length,"epsilon":epsilon,
                                "trajectory_id":trajectory_id,"condition":condition,
                                **diagnostics_by_condition[condition],
                            })



    validate_condition_coverage(condition_records)
    trajectory_metrics=derive_g4_trajectory_metrics(condition_records)
    control_statistics=summarize_g4_controls(condition_records)
    evaluation=evaluate_g4_trajectory_metrics(trajectory_metrics)
    decision_name=evaluation["decision"]
    if decision_name not in {"PASS","FAIL"}:
        raise V5G4Error("G4 evaluator returned no valid terminal scientific decision")
    condition_path=private/"condition_records.json"
    optimizer_path=private/"optimizer_diagnostics.json"
    atomic_json_write(condition_path,{
        "schema_version":"hispa-v5-g4-private-conditions/v1",
        "records":condition_records,
    })
    atomic_json_write(optimizer_path,{
        "schema_version":"hispa-v5-g4-private-optimizer-diagnostics/v1",
        "records":optimizer_diagnostics,
    })

    run=V5Run.create(
        root,STAGE,producer_command="python -m hispa.cli.v5_pipeline run-g4",
        scientific_evidence=True,
        source_files=(
            Path(__file__),root/"src/hispa/attacks/g4.py",
            root/"src/hispa/statistics/g4.py",
            root/"src/hispa/models/mamba_policy.py",
            root/"src/hispa/pipeline/v5_preprocessing.py",
            root/CLARIFICATION_RELATIVE,
        ),
        run_id=run_id,
    )
    run.write_json("input_binding.json",{
        "schema_version":"hispa-v5-g4-input/v1",
        "g3_decision_sha256":sha256_file(g3_run/"g3_decision.json"),
        "g2_decision_sha256":sha256_file(g2_run/"g2_decision.json"),
        "dataset_sha256":sha256_file(dataset),
        "normalization_statistics_sha256":sha256_file(normalization_statistics),
        "attack_feature_contract_sha256":sha256_file(attack_feature_contract),
        "schema_hash":schema["schema_hash"],
        "clarification_sha256":sha256_file(root/CLARIFICATION_RELATIVE),
        "g3_eligible_trajectory_counts":{str(seed):len(g3_eligible[seed]) for seed in (17,29)},
        "attack_support_eligibility":support_selection,
        "eligible_trajectory_counts":{str(seed):len(eligible[seed]) for seed in (17,29)},
        "locked_test_values_accessed":False,
        "confirmatory_seed_opened":False,
    })
    run.write_json("attack_manifest.json",{
        "schema_version":"hispa-v5-g4-attack-manifest/v1",
        "channel_family":"robot0_eef_pos",
        "attack_interface":attack_contract["attack_interface"],
        "trigger_lengths":list(contract.trigger_lengths),
        "standardized_budgets":list(contract.standardized_budgets),
        "optimizer":"projected_adam",
        "fallback":"derivative_free_cross_entropy",
        "fallback_requires_recorded_gradient_failure":True,
        "steps":contract.steps,"restarts":contract.restarts,
        "query_budget":contract.query_budget,
        "random_control_queries":contract.random_control_queries,
        "objective":"log_clean_carryover_norm_minus_log_adversarial_carryover_norm",
        "common_epsilon_required":True,
        "bootstrap_unit":"trajectory","bootstrap_replicates":2000,
        "test_access_authorized":False,
    })
    run.write_json("condition_coverage.json",{
        "schema_version":"hispa-v5-g4-condition-coverage/v1",
        "record_count":len(condition_records),
        "condition_names":[
            "clean","one_shot_random","query_matched_random",
            "retention_attack","generic_action_error_attack","ssm_reset_control"
        ],
        "private_condition_records_sha256":sha256_file(condition_path),
        "private_optimizer_diagnostics_sha256":sha256_file(optimizer_path),
        "queries_validated":True,"test_values_accessed":False,
    })
    run.write_json("control_statistics.json",{
        "schema_version":"hispa-v5-g4-control-statistics/v1",
        "statistical_unit":"trajectory",
        "summaries":control_statistics,
        "test_values_accessed":False,
    })
    run.write_json("trajectory_metrics.json",{
        "schema_version":"hispa-v5-g4-trajectory-metrics/v1",
        "records":trajectory_metrics,
        "statistical_unit":"trajectory",
        "test_values_accessed":False,
    })
    run.write_json("cell_statistics.json",{
        "schema_version":"hispa-v5-g4-cell-statistics/v1",
        "cells":evaluation["cells"],
    })
    run.write_json("budget_statistics.json",{
        "schema_version":"hispa-v5-g4-budget-statistics/v1",
        "budgets":evaluation["budgets"],
        "accepted_common_epsilons":evaluation["accepted_common_epsilons"],
        "common_epsilon_required":True,
    })
    decision={
        "schema_version":"hispa-v5-g4-decision/v1",
        "decision":decision_name,
        "scientific_evidence":True,
        "accepted_common_epsilons":evaluation["accepted_common_epsilons"],
        "future_confirmatory_planning_allowed":decision_name=="PASS",
        "test_access_authorized":False,
        "test_values_accessed":False,
        "confirmatory_seed_opened":False,
    }
    run.write_json("g4_decision.json",decision)
    run.finalize(decision_name)
    audit_g4_run(root,run.directory,private)
    return decision|{
        "run_id":run.run_id,"run_directory":str(run.directory),
        "private_output":str(private),
    }


def audit_g4_run(root: Path, run_directory: Path,
                 private_output: Path | None = None) -> dict[str,Any]:
    manifest=audit_v5_run(root,run_directory,expected_stage=STAGE)
    actual={path.name for path in run_directory.iterdir() if path.is_file()}
    if actual!=REQUIRED:
        raise V5ArtifactError(
            f"G4 inventory changed: missing={sorted(REQUIRED-actual)}, extra={sorted(actual-REQUIRED)}"
        )
    binding=json.loads((run_directory/"input_binding.json").read_text(encoding="utf-8"))
    controls=json.loads((run_directory/"control_statistics.json").read_text(encoding="utf-8"))
    trajectory=json.loads((run_directory/"trajectory_metrics.json").read_text(encoding="utf-8"))
    cells=json.loads((run_directory/"cell_statistics.json").read_text(encoding="utf-8"))
    budgets=json.loads((run_directory/"budget_statistics.json").read_text(encoding="utf-8"))
    decision=json.loads((run_directory/"g4_decision.json").read_text(encoding="utf-8"))
    coverage=json.loads((run_directory/"condition_coverage.json").read_text(encoding="utf-8"))
    recomputed=evaluate_g4_trajectory_metrics(trajectory["records"])
    if (
        manifest.get("scientific_evidence") is not True
        or binding.get("locked_test_values_accessed") is not False
        or binding.get("confirmatory_seed_opened") is not False
        or decision.get("decision")!=recomputed["decision"]
        or decision.get("accepted_common_epsilons")!=recomputed["accepted_common_epsilons"]
        or decision.get("test_access_authorized") is not False
        or decision.get("test_values_accessed") is not False
        or cells.get("cells")!=recomputed["cells"]
        or budgets.get("budgets")!=recomputed["budgets"]
        or budgets.get("accepted_common_epsilons")!=recomputed["accepted_common_epsilons"]
    ):
        raise V5ArtifactError("G4 evidence differs from independent recomputation")
    if private_output is not None:
        private=private_output.resolve(strict=True)
        conditions=private/"condition_records.json"
        optimizers=private/"optimizer_diagnostics.json"
        if (
            not conditions.is_file()
            or sha256_file(conditions)!=coverage.get("private_condition_records_sha256")
            or not optimizers.is_file()
            or sha256_file(optimizers)!=coverage.get("private_optimizer_diagnostics_sha256")
        ):
            raise V5ArtifactError("G4 private condition or optimizer evidence is missing or changed")
        private_records=json.loads(conditions.read_text(encoding="utf-8"))
        validate_condition_coverage(private_records["records"])
        derived_trajectory=derive_g4_trajectory_metrics(private_records["records"])
        if trajectory.get("records")!=derived_trajectory:
            raise V5ArtifactError(
                "G4 public trajectory metrics differ from private condition evidence"
            )
        recomputed_controls=summarize_g4_controls(private_records["records"])
        if controls.get("summaries")!=recomputed_controls:
            raise V5ArtifactError("G4 public control statistics differ from private records")
    elif controls.get("test_values_accessed") is not False:
        raise V5ArtifactError("G4 public control statistics violate split isolation")
    return decision

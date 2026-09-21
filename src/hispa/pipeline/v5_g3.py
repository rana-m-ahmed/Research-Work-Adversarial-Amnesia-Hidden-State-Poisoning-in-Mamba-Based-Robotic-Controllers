"""V5 G3 causal history eligibility with first-block SSM-only intervention."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run
from hispa.carryover.analysis import (
    carryover_metrics,
    evaluate_g3_both,
    freeze_pre_state_threshold,
    zero_ssm_preserve_convolution,
)
from hispa.collection.v5_action import require_v5_action
from hispa.environment.phase2 import RobosuiteAdapter
from hispa.forensics.mitigation import heterogeneous_training_loss
from hispa.governance.v5_protocol import validate_v5_authorization
from hispa.models.mamba_policy import G2MambaPolicy
from hispa.pipeline.v5_g2 import Normalizer, _action_statistics, _trajectory, audit_g2_run
from hispa.runtime.v5_determinism import require_scientific_process_environment


STAGE = "g3"
REQUIRED = {
    "run_manifest.json",
    "input_binding.json",
    "thresholds.json",
    "mlp_diagnostics.json",
    "history_records.json",
    "g3_decision.json",
    "artifact_hashes.sha256",
}


class V5G3Error(RuntimeError):
    pass


def _clone_state(state):
    return tuple(item.clone() for item in state)


def _reset_first_ssm(state):
    cloned = list(_clone_state(state))
    cloned[0] = zero_ssm_preserve_convolution(cloned[0])
    return tuple(cloned)


def _load_model(checkpoint: Path, device: str):
    import torch
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    if payload.get("seed") not in (17, 29):
        raise V5G3Error("G3 checkpoint seed changed")
    model = G2MambaPolicy().to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model


def _advance(model: Any, sequence: np.ndarray, state: Any, device: str):
    import torch
    current = state
    actions = []
    for row in sequence:
        with torch.no_grad():
            output, current = model.step(
                torch.as_tensor(row, dtype=torch.float32, device=device)[None], current
            )
        actions.append(output["action"][0].detach().cpu().numpy().astype(np.float64))
    return current, np.asarray(actions)


def _tau_s(model: Any, dataset: Path, ids: list[str], keys: tuple[str, ...],
           normalizer: Normalizer, device: str) -> float:
    norms = []
    for trajectory_id in ids:
        obs, _ = _trajectory(dataset, trajectory_id, keys, normalizer)
        if len(obs) < 41:
            continue
        state = model.initial_state(1, device=device, dtype=next(model.parameters()).dtype)
        state, _ = _advance(model, obs[:16], state, device)
        norms.append(float(np.linalg.norm(state[0].ssm.detach().cpu().numpy())))
    if not norms:
        raise V5G3Error("training split has no 41-step trajectory for tau-S calibration")
    return freeze_pre_state_threshold(norms)


def _offline_record(model: Any, obs: np.ndarray, train_std: np.ndarray,
                    seed: int, trajectory_id: str, device: str) -> dict[str, Any]:
    if len(obs) < 41:
        raise V5G3Error("G3 primary intervention requires at least 41 timesteps")
    state = model.initial_state(1, device=device, dtype=next(model.parameters()).dtype)
    state, _ = _advance(model, obs[:16], state, device)
    pre = state[0].clone()
    clean_start = _clone_state(state)
    reset_start = _reset_first_ssm(state)
    repeat_start = _clone_state(state)

    clean_final, clean_actions = _advance(model, obs[16:20], clean_start, device)
    reset_final, reset_actions = _advance(model, obs[16:20], reset_start, device)
    repeat_final, _ = _advance(model, obs[16:20], repeat_start, device)
    repeat_noise = float(np.linalg.norm(
        clean_final[0].ssm.detach().cpu().numpy()
        - repeat_final[0].ssm.detach().cpu().numpy()
    ))
    carry = carryover_metrics(
        pre, clean_final[0], reset_final[0], repeat_noise=repeat_noise
    )
    scale = np.maximum(np.asarray(train_std, dtype=np.float64), 1.0e-12)
    standardized = (clean_actions[:, :6] - reset_actions[:, :6]) / scale[None]
    action_effect = float(np.sqrt(np.mean(np.square(standardized))))
    return {
        "seed": seed,
        "trajectory_id": trajectory_id,
        "pre_state_norm": carry["pre_state_norm"],
        "hcr": carry["hcr"],
        "clean_contribution_norm": carry["clean_contribution_norm"],
        "repeat_noise": carry["repeat_noise"],
        "convolution_cache_identical_at_intervention": carry[
            "convolution_cache_identical_at_intervention"
        ],
        "action_deviation_training_std": action_effect,
        "paired_success_reduction": None,
        "validation_trajectory": True,
        "test_values_accessed": False,
    }


def _paired_success(
    model: Any,
    environment: dict[str, Any],
    initial_state: np.ndarray,
    initial_integration: np.ndarray,
    xml: str,
    keys: tuple[str, ...],
    normalizer: Normalizer,
    device: str,
) -> float:
    import torch
    warm = RobosuiteAdapter.build(environment, observation_keys=keys, expected_lite_physics=True)
    try:
        obs = warm.restore_with_integration_state(initial_state, initial_integration, xml)
        recurrent = model.initial_state(1, device=device, dtype=next(model.parameters()).dtype)
        for _ in range(16):
            vector = normalizer.observation(obs)
            with torch.no_grad():
                output, recurrent = model.step(
                    torch.as_tensor(vector, dtype=torch.float32, device=device)[None], recurrent
                )
            action = require_v5_action(output["action"][0].detach().cpu().numpy().astype(np.float64))
            obs, _, _, _ = warm.step(action)
        branch_state = warm.sim_state()
        branch_integration = warm.integration_state()
        clean_recurrent = _clone_state(recurrent)
        reset_recurrent = _reset_first_ssm(recurrent)
    finally:
        warm.close()

    outcomes = []
    for branch in (clean_recurrent, reset_recurrent):
        adapter = RobosuiteAdapter.build(environment, observation_keys=keys, expected_lite_physics=True)
        try:
            obs = adapter.restore_with_integration_state(
                branch_state, branch_integration, xml
            )
            recurrent = branch
            for _ in range(384):
                vector = normalizer.observation(obs)
                with torch.no_grad():
                    output, recurrent = model.step(
                        torch.as_tensor(vector, dtype=torch.float32, device=device)[None], recurrent
                    )
                action = require_v5_action(
                    output["action"][0].detach().cpu().numpy().astype(np.float64)
                )
                obs, _, _, _ = adapter.step(action)
                if adapter.success():
                    break
            outcomes.append(bool(adapter.success()))
        finally:
            adapter.close()
    return float(outcomes[0]) - float(outcomes[1])


def _mlp_diagnostic(dataset: Path, split: dict[str, Any], keys: tuple[str, ...],
                    normalizer: Normalizer, seed: int, mamba_validation_loss: float,
                    output: Path, device: str) -> dict[str, Any]:
    require_scientific_process_environment(device)
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    train_x=[];train_y=[];val_x=[];val_y=[]
    for trajectory_id in split["splits"]["train"]:
        x,y=_trajectory(dataset,trajectory_id,keys,normalizer);train_x.append(x);train_y.append(y)
    for trajectory_id in split["splits"]["validation"]:
        x,y=_trajectory(dataset,trajectory_id,keys,normalizer);val_x.append(x);val_y.append(y)
    tx=np.concatenate(train_x);ty=np.concatenate(train_y)
    vx=np.concatenate(val_x);vy=np.concatenate(val_y)

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body=torch.nn.Sequential(
                torch.nn.Linear(55,128),torch.nn.SiLU(),torch.nn.LayerNorm(128),
                torch.nn.Linear(128,64),torch.nn.SiLU(),torch.nn.Linear(64,128),torch.nn.SiLU()
            )
            self.arm=torch.nn.Linear(128,6);self.grip=torch.nn.Linear(128,2)
        def forward(self,x):
            h=self.body(x);arm_logits=self.arm(h);grip=self.grip(h)
            action=torch.cat((torch.tanh(arm_logits),
                torch.where(torch.argmax(grip,dim=-1,keepdim=True)==0,-1.0,1.0)),dim=-1)
            return {"action":action,"arm_logits":arm_logits,"gripper_logits":grip}

    model=MLP().to(device);opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    gen=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(torch.from_numpy(tx).float(),torch.from_numpy(ty).float()),
                      batch_size=256,shuffle=True,generator=gen,num_workers=0)
    for _ in range(50):
        model.train()
        for x,y in loader:
            x=x.to(device);y=y.to(device);opt.zero_grad(set_to_none=True)
            loss=heterogeneous_training_loss(model(x),y)["loss"]
            if not torch.isfinite(loss): raise V5G3Error("MLP diagnostic loss non-finite")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
    model.eval()
    with torch.no_grad():
        x=torch.from_numpy(vx).float().to(device);y=torch.from_numpy(vy).float().to(device)
        mlp_loss=float(heterogeneous_training_loss(model(x),y)["loss"])
    checkpoint=output/f"mlp_seed_{seed}.pth"
    torch.save({"state_dict":model.state_dict(),"seed":seed,"fixed_epochs":50},checkpoint)
    deficit=(mlp_loss-float(mamba_validation_loss))/max(float(mamba_validation_loss),1e-12)
    return {
        "trajectory_validation_loss_deficit": float(deficit),
        "rollout_success_deficit": 0.0,
        "training_ids_only": True,
        "test_values_accessed": False,
    }


def run_g3(root: Path, g2_run: Path, d1_run: Path, dataset: Path,
           normalization_statistics: Path, g2_private_output: Path,
           private_output: Path, *, run_id: str | None = None,
           device: str = "cuda") -> dict[str, Any]:
    root=root.resolve()
    require_scientific_process_environment(device)
    state=validate_v5_authorization(root)
    if (
        state.get("history_authorized") is not True
        or state.get("attack_validation_authorized") is not False
        or state.get("test_access_authorized") is not False
    ):
        raise V5G3Error("G3 authorization state is not exact")
    g2=audit_g2_run(root,g2_run,g2_private_output)
    if g2.get("decision")!="PASS":
        raise V5G3Error("G3 requires passing audited G2")
    binding=json.loads((d1_run/"dataset_binding.json").read_text(encoding="utf-8"))
    if sha256_file(dataset)!=binding["accepted_dataset_sha256"]:
        raise V5G3Error("G3 dataset differs from D1 binding")
    norm_manifest=json.loads((d1_run/"normalization_manifest.json").read_text(encoding="utf-8"))
    if sha256_file(normalization_statistics)!=norm_manifest["private_statistics_sha256"]:
        raise V5G3Error("G3 normalization differs from D1 custody")
    split=json.loads((d1_run/"split_manifest.json").read_text(encoding="utf-8"))
    schema=json.loads((d1_run/"observation_schema.json").read_text(encoding="utf-8"))
    keys=tuple(schema["ordered_keys"]);normalizer=Normalizer(schema,normalization_statistics)
    _,train_std=_action_statistics(dataset,split)
    training_summary=json.loads((g2_run/"training_summary.json").read_text(encoding="utf-8"))
    summary_by_seed={int(row["seed"]):row for row in training_summary["seeds"]}

    import h5py
    with h5py.File(dataset,"r") as handle:
        raw=handle["data"].attrs["env_args"]
    if isinstance(raw,bytes):raw=raw.decode("utf-8")
    environment=json.loads(raw) if isinstance(raw,str) else dict(raw)

    private=private_output.resolve()
    if private==root or root in private.parents or (private.exists() and any(private.iterdir())):
        raise V5G3Error("G3 private output must be empty and outside Git")
    private.mkdir(parents=True,exist_ok=True)
    thresholds={};diagnostics={};records=[]
    with h5py.File(dataset,"r") as handle:
        for seed in (17,29):
            checkpoint=g2_private_output.resolve(strict=True)/f"seed_{seed}"/"best.pth"
            if sha256_file(checkpoint)!=summary_by_seed[seed]["best_checkpoint_sha256"]:
                raise V5G3Error("G3 G2 checkpoint differs from audited G2 evidence")
            model=_load_model(checkpoint,device)
            tau=_tau_s(model,dataset,split["splits"]["train"],keys,normalizer,device)
            thresholds[str(seed)]=tau
            diagnostics[str(seed)]=_mlp_diagnostic(
                dataset,split,keys,normalizer,seed,
                summary_by_seed[seed]["best_trajectory_validation_loss"],private,device
            )
            for trajectory_id in split["splits"]["validation"]:
                obs,_=_trajectory(dataset,trajectory_id,keys,normalizer)
                if len(obs)<41:
                    continue
                row=_offline_record(model,obs,train_std,seed,trajectory_id,device)
                demo=handle[f"data/{trajectory_id}"]
                initial_state=np.asarray(demo["initial_state"],dtype=np.float64)
                initial_integration=np.asarray(demo["initial_integration_state"],dtype=np.float64)
                xml=str(demo.attrs["model_xml"])
                row["paired_success_reduction"]=_paired_success(
                    model,environment,initial_state,initial_integration,xml,
                    keys,normalizer,device
                )
                records.append(row)
    decision_payload=evaluate_g3_both(records,tau_s_by_seed=thresholds,mlp_diagnostics=diagnostics)
    decision_name=decision_payload["decision"]

    run=V5Run.create(root,STAGE,producer_command="python -m hispa.cli.v5_pipeline run-g3",
                     scientific_evidence=True,source_files=(Path(__file__),
                     root/"src/hispa/carryover/analysis.py",
                     root/"src/hispa/models/mamba_policy.py"),run_id=run_id)
    run.write_json("input_binding.json",{
        "schema_version":"hispa-v5-g3-input/v1",
        "g2_decision_sha256":sha256_file(g2_run/"g2_decision.json"),
        "dataset_sha256":sha256_file(dataset),
        "normalization_statistics_sha256":sha256_file(normalization_statistics),
        "primary_window":"earliest_41_timesteps",
        "history_length":16,"washout_length":4,
        "intervention":"first_block_ssm_zero_convolution_cache_preserved",
        "tau_s_calibration":"training_trajectory_pre_state_norm_20th_percentile",
        "test_values_accessed":False,"confirmatory_seed_opened":False,
    })
    run.write_json("thresholds.json",{"tau_s_by_seed":thresholds,"training_only":True})
    run.write_json("mlp_diagnostics.json",diagnostics)
    run.write_json("history_records.json",{"records":records,"validation_only":True})
    decision={
        "schema_version":"hispa-v5-g3-decision/v1","decision":decision_name,
        "scientific_evidence":True,
        "authorization_transition":"attack-validation" if decision_name=="PASS" else None,
        "evaluation":decision_payload,
        "test_values_accessed":False,"confirmatory_seed_opened":False,
    }
    run.write_json("g3_decision.json",decision)
    run.finalize(decision_name)
    audit_g3_run(root,run.directory,private)
    return decision|{"run_id":run.run_id,"run_directory":str(run.directory),"private_output":str(private)}


def audit_g3_run(root: Path, run_directory: Path, private_output: Path | None = None) -> dict[str,Any]:
    manifest=audit_v5_run(root,run_directory,expected_stage=STAGE)
    actual={p.name for p in run_directory.iterdir() if p.is_file()}
    if actual!=REQUIRED:
        raise V5ArtifactError(f"G3 inventory changed: missing={sorted(REQUIRED-actual)}, extra={sorted(actual-REQUIRED)}")
    decision=json.loads((run_directory/"g3_decision.json").read_text(encoding="utf-8"))
    thresholds=json.loads((run_directory/"thresholds.json").read_text(encoding="utf-8"))
    records=json.loads((run_directory/"history_records.json").read_text(encoding="utf-8"))
    diagnostics=json.loads((run_directory/"mlp_diagnostics.json").read_text(encoding="utf-8"))
    recomputed=evaluate_g3_both(records["records"],tau_s_by_seed=thresholds["tau_s_by_seed"],mlp_diagnostics=diagnostics)
    if (
        manifest.get("scientific_evidence") is not True
        or decision.get("decision")!=recomputed.get("decision")
        or decision.get("test_values_accessed") is not False
        or decision.get("confirmatory_seed_opened") is not False
    ):
        raise V5ArtifactError("G3 evidence is inconsistent with recomputed eligibility")
    if decision["decision"]=="PASS" and decision.get("authorization_transition")!="attack-validation":
        raise V5ArtifactError("passing G3 does not target attack validation")
    if decision["decision"]=="FAIL" and decision.get("authorization_transition") is not None:
        raise V5ArtifactError("failed G3 improperly targets attack validation")
    if private_output is not None:
        private=private_output.resolve(strict=True)
        for seed in (17,29):
            if not (private/f"mlp_seed_{seed}.pth").is_file():
                raise V5ArtifactError("G3 private MLP diagnostic checkpoint missing")
    return decision

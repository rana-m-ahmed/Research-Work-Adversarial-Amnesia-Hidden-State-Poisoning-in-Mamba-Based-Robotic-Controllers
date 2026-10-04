"""V5 G2 two-seed clean Mamba competence stage."""

from __future__ import annotations

from hispa.artifacts.v5 import require_stage_not_failed

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.artifacts.v5 import V5ArtifactError, V5Run, audit_v5_run
from hispa.collection.v5_action import require_v5_action
from hispa.environment.phase2 import RobosuiteAdapter
from hispa.evaluation.research_gates import evaluate_g2
from hispa.governance.v5_protocol import validate_v5_authorization
from hispa.models.mamba_policy import G2MambaPolicy, G2TrainingContract
from hispa.pipeline.v5_g1 import audit_g1_run
from hispa.pipeline.v5_g0b import audit_g0b_run
from hispa.pipeline.v5_preprocessing import Normalizer, require_d1_normalization
from hispa.training.mamba import train_mamba_seed
from hispa.training.v5_continuation import EpochContinuation


STAGE = "g2"
REQUIRED = {
    "run_manifest.json",
    "input_binding.json",
    "training_summary.json",
    "competence_records.json",
    "g2_decision.json",
    "artifact_hashes.sha256",
}


class V5G2Error(RuntimeError):
    pass


def _trajectory(dataset: Path, trajectory_id: str, keys: tuple[str, ...],
                normalizer: Normalizer) -> tuple[np.ndarray, np.ndarray]:
    import h5py
    with h5py.File(dataset, "r") as handle:
        demo = handle[f"data/{trajectory_id}"]
        actions = np.asarray(demo["actions"], dtype=np.float32)
        raw = np.concatenate(
            [
                np.asarray(demo["obs"][key], dtype=np.float32).reshape(len(actions), -1)
                for key in keys
            ],
            axis=1,
        )
    if (
        raw.shape != (len(actions), 55)
        or actions.shape != (len(raw), 7)
        or len(raw) <= 0
        or not np.isfinite(actions).all()
        or np.any(np.abs(actions[:, :6]) > 1.0)
        or not np.isin(actions[:, 6], (-1.0, 1.0)).all()
    ):
        raise V5G2Error(f"G2 trajectory contract invalid: {trajectory_id}")
    return normalizer.matrix(raw), actions


class TrainChunks:
    """Non-overlapping 41-step chunks; every real training timestep appears once."""

    def __init__(self, dataset: Path, ids: list[str], keys: tuple[str, ...],
                 normalizer: Normalizer):
        self.trajectory_ids = tuple(ids)
        self.samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for trajectory_id in ids:
            obs, actions = _trajectory(dataset, trajectory_id, keys, normalizer)
            for start in range(0, len(actions), 41):
                stop = min(start + 41, len(actions))
                valid = stop - start
                ow = np.zeros((41, 55), dtype=np.float32)
                aw = np.zeros((41, 7), dtype=np.float32)
                mask = np.zeros(41, dtype=np.float32)
                ow[:valid] = obs[start:stop]
                aw[:valid] = actions[start:stop]
                mask[:valid] = 1.0
                self.samples.append((ow, aw, mask))
        if not self.samples:
            raise V5G2Error("G2 training sampler produced no chunks")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        obs, actions, mask = self.samples[index]
        return {"observations": obs, "actions": actions, "mask": mask}


class CompleteTrajectory:
    def __init__(self, dataset: Path, trajectory_id: str, keys: tuple[str, ...],
                 normalizer: Normalizer):
        self.trajectory_ids = (trajectory_id,)
        self.obs, self.actions = _trajectory(dataset, trajectory_id, keys, normalizer)

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        if index != 0:
            raise IndexError(index)
        return {"observations": self.obs, "actions": self.actions}


def make_loaders(dataset: Path, split: dict[str, Any], keys: tuple[str, ...],
                 normalizer: Normalizer, seed: int):
    import torch
    from torch.utils.data import DataLoader
    train = TrainChunks(dataset, split["splits"]["train"], keys, normalizer)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train, batch_size=64, shuffle=True, generator=generator,
        num_workers=0, drop_last=False,
    )
    validation = {
        trajectory_id: DataLoader(
            CompleteTrajectory(dataset, trajectory_id, keys, normalizer),
            batch_size=1, shuffle=False, num_workers=0, drop_last=False,
        )
        for trajectory_id in split["splits"]["validation"]
    }
    return train_loader, validation


def _action_statistics(dataset: Path, split: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    import h5py
    train_rows = []
    with h5py.File(dataset, "r") as handle:
        for trajectory_id in split["splits"]["train"]:
            train_rows.append(np.asarray(handle[f"data/{trajectory_id}/actions"], dtype=np.float64))
    matrix = np.concatenate(train_rows, axis=0)
    if matrix.ndim != 2 or matrix.shape[1] != 7 or not np.isfinite(matrix).all():
        raise V5G2Error("G2 training action statistics are invalid")
    return matrix[:, :6].mean(axis=0), matrix[:, :6].std(axis=0)


def _classification_metrics(target: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    if target.shape != predicted.shape or target.ndim != 1:
        raise V5G2Error("gripper metric arrays are malformed")
    recalls = []
    f1s = []
    for label in (-1.0, 1.0):
        positive = target == label
        if not np.any(positive):
            raise V5G2Error("validation split lacks one gripper class")
        tp = int(np.sum((predicted == label) & positive))
        fn = int(np.sum((predicted != label) & positive))
        fp = int(np.sum((predicted == label) & ~positive))
        recall = tp / max(tp + fn, 1)
        precision = tp / max(tp + fp, 1)
        f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        recalls.append(recall); f1s.append(f1)
    return {
        "gripper_recall_negative": float(recalls[0]),
        "gripper_recall_positive": float(recalls[1]),
        "gripper_balanced_accuracy": float(np.mean(recalls)),
        "gripper_macro_f1": float(np.mean(f1s)),
    }


def _empty_internal_telemetry() -> dict[str, float | int]:
    return {
        "encoder_nonfinite_count": 0,
        "convolution_cache_nonfinite_count": 0,
        "ssm_state_nonfinite_count": 0,
        "decoder_nonfinite_count": 0,
        "arm_output_nonfinite_count": 0,
        "gripper_logit_nonfinite_count": 0,
        "recurrent_state_max_norm": 0.0,
    }


def _merge_internal_telemetry(target: dict[str, float | int],
                              source: dict[str, float | int]) -> None:
    for key in target:
        if key == "recurrent_state_max_norm":
            target[key] = max(float(target[key]), float(source[key]))
        else:
            target[key] = int(target[key]) + int(source[key])


def _step_with_telemetry(model: Any, vector: np.ndarray, recurrent: Any,
                         device: str) -> tuple[Any, Any, dict[str, float | int]]:
    import torch

    with torch.no_grad():
        output, recurrent, telemetry = model.step(
            torch.as_tensor(vector, dtype=torch.float32, device=device)[None],
            recurrent,
            return_telemetry=True,
            enforce_finite=False,
        )
    counts = _empty_internal_telemetry()
    encoder_keys = (
        "model_input_normalized_observation",
        "first_hidden_activation",
        "normalized_hidden_activation",
        "final_embedding",
    )
    counts["encoder_nonfinite_count"] = sum(
        int(not bool(torch.isfinite(telemetry[key]).all())) for key in encoder_keys
    )
    counts["decoder_nonfinite_count"] = int(
        not bool(torch.isfinite(telemetry["decoder_activation"]).all())
    )
    counts["arm_output_nonfinite_count"] = int(
        not bool(torch.isfinite(telemetry["arm_logits"]).all())
        or not bool(torch.isfinite(telemetry["arm_action"]).all())
        or not bool(torch.isfinite(telemetry["final_action"]).all())
    )
    counts["gripper_logit_nonfinite_count"] = int(
        not bool(torch.isfinite(telemetry["gripper_logits"]).all())
    )
    maximum = 0.0
    for layer in telemetry["mamba_layers"]:
        counts["convolution_cache_nonfinite_count"] += int(
            not bool(torch.isfinite(layer["convolution_after"]).all())
        )
        counts["ssm_state_nonfinite_count"] += int(
            not bool(torch.isfinite(layer["ssm_after"]).all())
        )
        if bool(torch.isfinite(layer["convolution_after"]).all()):
            maximum = max(maximum, float(torch.linalg.vector_norm(layer["convolution_after"])))
        if bool(torch.isfinite(layer["ssm_after"]).all()):
            maximum = max(maximum, float(torch.linalg.vector_norm(layer["ssm_after"])))
    counts["recurrent_state_max_norm"] = maximum
    return output, recurrent, counts


def _validation_metrics(model: Any, dataset: Path, ids: list[str], keys: tuple[str, ...],
                        normalizer: Normalizer, train_mean: np.ndarray,
                        train_std: np.ndarray, device: str) -> dict[str, Any]:
    import torch

    predicted_arms=[];target_arms=[];predicted_grips=[];target_grips=[]
    telemetry_total=_empty_internal_telemetry()
    model.eval()
    for trajectory_id in ids:
        obs,actions=_trajectory(dataset,trajectory_id,keys,normalizer)
        recurrent=model.initial_state(
            1,device=device,dtype=next(model.parameters()).dtype
        )
        predictions=[]
        for vector in obs:
            output,recurrent,counts=_step_with_telemetry(
                model,vector,recurrent,device
            )
            _merge_internal_telemetry(telemetry_total,counts)
            predictions.append(
                output["action"][0].detach().cpu().numpy().astype(np.float64)
            )
        prediction=np.asarray(predictions,dtype=np.float64)
        if prediction.shape!=actions.shape:
            raise V5G2Error("G2 validation prediction shape changed")
        predicted_arms.append(prediction[:,:6])
        target_arms.append(actions[:,:6].astype(np.float64))
        predicted_grips.append(prediction[:,6])
        target_grips.append(actions[:,6].astype(np.float64))
    pa=np.concatenate(predicted_arms);ta=np.concatenate(target_arms)
    pg=np.concatenate(predicted_grips);tg=np.concatenate(target_grips)
    rmse=np.sqrt(np.mean((pa-ta)**2,axis=0))
    baseline=np.sqrt(np.mean((ta-train_mean[None])**2,axis=0))
    cls=_classification_metrics(tg,pg)
    detailed_nonfinite=sum(
        int(telemetry_total[key])
        for key in telemetry_total
        if key.endswith("_nonfinite_count")
    )
    return {
        "nonfinite_count": detailed_nonfinite,
        "arm_rmse": rmse.tolist(),
        "train_action_std": train_std.tolist(),
        "constant_baseline_arm_rmse": baseline.tolist(),
        **cls,
        "valid_gripper_rate": float(np.mean(np.isin(pg,(-1.0,1.0)))),
        "evaluator_clipping_events": 0,
        "arm_range_violations": int(np.sum(np.abs(pa)>1.0)),
        "gripper_exact_rate": float(np.mean(np.isin(pg,(-1.0,1.0)))),
        "model_saturation_frequency": float(np.mean(np.abs(pa)>=0.95)),
        "expert_saturation_frequency": float(np.mean(np.abs(ta)>=0.95)),
        **telemetry_total,
    }

def _rollouts(model: Any, environment: dict[str, Any], states: list[dict[str, Any]],
              keys: tuple[str, ...], normalizer: Normalizer, device: str) -> dict[str, Any]:
    adapter=RobosuiteAdapter.build(environment,observation_keys=keys,expected_lite_physics=True)
    successes=0
    telemetry_total=_empty_internal_telemetry()
    try:
        for item in states:
            obs=adapter.restore_with_integration_state(
                np.asarray(item["state"],dtype=np.float64),
                np.asarray(item["integration_state"],dtype=np.float64),
                item["model_xml"],
            )
            parameter=next(model.parameters())
            recurrent=model.initial_state(1,device=parameter.device,dtype=parameter.dtype)
            for _ in range(400):
                vector=normalizer.observation(obs)
                output,recurrent,counts=_step_with_telemetry(
                    model,vector,recurrent,device
                )
                _merge_internal_telemetry(telemetry_total,counts)
                action=require_v5_action(
                    output["action"][0].detach().cpu().numpy().astype(np.float64)
                )
                obs,_,_,_=adapter.step(action)
                if adapter.success():
                    break
            successes += int(adapter.success())
    finally:
        adapter.close()
    return {
        "success_rate": successes/len(states),
        "telemetry": telemetry_total,
    }

def _load_model(checkpoint: Path, device: str):
    import torch
    payload=torch.load(checkpoint,map_location=device,weights_only=True)
    if payload.get("seed") not in (17,29):
        raise V5G2Error("G2 checkpoint seed changed")
    model=G2MambaPolicy().to(device)
    model.load_state_dict(payload["state_dict"],strict=True)
    model.eval()
    return model


def run_g2(root: Path, g1_run: Path, reference_run: Path, d1_run: Path,
           dataset: Path, normalization_statistics: Path, reference_states: Path,
           private_output: Path, *, run_id: str | None = None,
           device: str = "cuda") -> dict[str, Any]:
    require_stage_not_failed(root, 'g2')
    root=root.resolve()
    state=validate_v5_authorization(root)
    if (
        state.get("training_authorized") is not True
        or state.get("history_authorized") is not False
        or state.get("test_access_authorized") is not False
    ):
        raise V5G2Error("G2 authorization state is not exact")
    g1=audit_g1_run(root,g1_run)
    reference=audit_g0b_run(root,reference_run)
    if g1.get("decision")!="PASS" or reference.get("decision")!="PASS":
        raise V5G2Error("G2 requires passing G1 and G0B")
    binding=json.loads((d1_run/"dataset_binding.json").read_text(encoding="utf-8"))
    if sha256_file(dataset)!=binding["accepted_dataset_sha256"]:
        raise V5G2Error("G2 dataset differs from D1-bound C3 dataset")
    norm_manifest=require_d1_normalization(d1_run, normalization_statistics)
    split=json.loads((d1_run/"split_manifest.json").read_text(encoding="utf-8"))
    schema=json.loads((d1_run/"observation_schema.json").read_text(encoding="utf-8"))
    keys=tuple(schema["ordered_keys"]); normalizer=Normalizer(schema,normalization_statistics)
    try:
        state_payload=json.loads(reference_states.read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError) as error:
        raise V5G2Error("G0B private paired states are missing or malformed") from error
    states=state_payload.get("states")
    if not isinstance(states,list) or len(states)!=50:
        raise V5G2Error("G2 requires exactly 50 G0B paired initial states")
    paired_manifest=json.loads((reference_run/"paired_state_manifest.json").read_text(encoding="utf-8"))
    if sha256_file(reference_states)!=paired_manifest["private_state_inventory_sha256"]:
        raise V5G2Error("G2 paired states differ from G0B custody")
    qualification=json.loads((reference_run/"reference_qualification.json").read_text(encoding="utf-8"))
    success_counts=[int(item["success_count"]) for item in qualification["repetitions"]]
    reference_success=min(success_counts)/50.0

    import h5py
    with h5py.File(dataset,"r") as handle:
        raw=handle["data"].attrs["env_args"]
    if isinstance(raw,bytes): raw=raw.decode("utf-8")
    environment=json.loads(raw) if isinstance(raw,str) else dict(raw)

    private=private_output.resolve()
    if private==root or root in private.parents or (private.exists() and any(private.iterdir())):
        raise V5G2Error("G2 private output must be empty and outside Git")
    private.mkdir(parents=True,exist_ok=True)
    run=V5Run.create(root,STAGE,producer_command="python -m hispa.cli.v5_pipeline run-g2",
                     scientific_evidence=True,source_files=(Path(__file__),
                     root/"src/hispa/training/mamba.py",
                     root/"src/hispa/training/v5_continuation.py",
                     root/"src/hispa/models/mamba_policy.py",
                     root/"src/hispa/evaluation/research_gates.py"),run_id=run_id)
    run.write_json("input_binding.json",{
        "schema_version":"hispa-v5-g2-input/v1",
        "g1_decision_sha256":sha256_file(g1_run/"g1_decision.json"),
        "reference_decision_sha256":sha256_file(reference_run/"reference_decision.json"),
        "dataset_sha256":sha256_file(dataset),
        "normalization_statistics_sha256":sha256_file(normalization_statistics),
        "reference_states_sha256":sha256_file(reference_states),
        "schema_hash":schema["schema_hash"],
        "training_sampler":"nonoverlapping_41_step_chunks_with_postpadded_tail",
        "validation_estimand":"complete_trajectory_continuous_recurrence_each_timestep_once",
        "normalization":"D1_train_only_zscore",
        "test_values_accessed":False,"confirmatory_seed_opened":False,
    })
    train_mean,train_std=_action_statistics(dataset,split)
    training_summaries=[]; competence=[]
    contract=G2TrainingContract()
    contract_hash=canonical_json_hash(dataclasses.asdict(contract))
    for seed in contract.seeds:
        train_loader,val_loaders=make_loaders(dataset,split,keys,normalizer,seed)
        seed_dir=private/f"seed_{seed}"
        continuation=EpochContinuation(root,private/"continuation"/str(seed),{
            "stage":STAGE,"run_id":run.run_id,"repository_commit":run.manifest["repository_commit"],
            "runtime_payload_hash":run.manifest["execution_runtime_payload_hash"],
            "protocol_hash":canonical_json_hash(run.manifest["contract_hashes"]),
            "input_hashes":{"dataset":sha256_file(dataset),"normalization":sha256_file(normalization_statistics),
                            "states":sha256_file(reference_states),"split":canonical_json_hash(split)},
            "seed":seed,"device":device,
            "training_contract":{"contract_hash":contract_hash,"producer_source_hash":run.manifest["producer_source_hash"]},
        })
        training=train_mamba_seed(
            train_loader=train_loader,validation_loaders=val_loaders,seed=seed,
            output_directory=seed_dir,training_authorized=True,
            training_ids=split["splits"]["train"],validation_ids=split["splits"]["validation"],
            locked_test_ids=split["splits"]["test_locked"],device=device,
            continuation=continuation,
        )
        checkpoint=seed_dir/"best.pth"
        if sha256_file(checkpoint)!=training["best_checkpoint_sha256"]:
            raise V5G2Error("G2 selected checkpoint changed before competence evaluation")
        model=_load_model(checkpoint,device)
        metrics=_validation_metrics(
            model,dataset,split["splits"]["validation"],keys,normalizer,
            train_mean,train_std,device,
        )
        rollout=_rollouts(model,environment,states,keys,normalizer,device)
        for key,value in rollout["telemetry"].items():
            if key == "recurrent_state_max_norm":
                metrics[key]=max(float(metrics[key]),float(value))
            else:
                metrics[key]=int(metrics[key])+int(value)
        metrics["nonfinite_count"]=sum(
            int(metrics[key]) for key in metrics if key.endswith("_nonfinite_count")
        )
        record={
            "seed":seed,"rollout_count":50,"rollout_success_rate":rollout["success_rate"],
            **metrics,
            "checkpoint_hash_valid":sha256_file(checkpoint)==training["best_checkpoint_sha256"],
            "configuration_hash_valid":contract==G2TrainingContract(),
            "mocked":False,"test_values_accessed":False,
        }
        competence.append(record)
        training_summaries.append({
            "seed":seed,"best_epoch":training["best_epoch"],
            "best_trajectory_validation_loss":training["best_trajectory_validation_loss"],
            "best_checkpoint_sha256":training["best_checkpoint_sha256"],
            "selection_rule":training["selection_rule"],
            "selection_uses_rollout_success":False,
            "contract_hash":contract_hash,
            "curve":training["curve"],
        })
    decision_payload=evaluate_g2(competence,reference_success=reference_success)
    decision_name=decision_payload["decision"]
    if decision_name not in {"PASS","FAIL"}:
        raise V5G2Error(f"G2 evaluator returned {decision_name}")

    run.write_json("training_summary.json",{"contract_hash":contract_hash,"seeds":training_summaries})
    run.write_json("competence_records.json",{
        "reference_success_rate":reference_success,"records":competence,
        "evaluator":decision_payload,
    })
    decision={
        "schema_version":"hispa-v5-g2-decision/v1","decision":decision_name,
        "scientific_evidence":True,
        "authorization_transition":"history" if decision_name=="PASS" else None,
        "both_primary_seeds_passed":decision_name=="PASS",
        "confirmatory_seed_opened":False,"test_values_accessed":False,
    }
    run.write_json("g2_decision.json",decision)
    run.finalize(decision_name)
    audit_g2_run(root,run.directory,private)
    return decision|{"run_id":run.run_id,"run_directory":str(run.directory),"private_output":str(private)}


def audit_g2_run(root: Path, run_directory: Path, private_output: Path | None = None) -> dict[str,Any]:
    manifest=audit_v5_run(root,run_directory,expected_stage=STAGE)
    actual={p.name for p in run_directory.iterdir() if p.is_file()}
    if actual!=REQUIRED:
        raise V5ArtifactError(f"G2 inventory changed: missing={sorted(REQUIRED-actual)}, extra={sorted(actual-REQUIRED)}")
    decision=json.loads((run_directory/"g2_decision.json").read_text(encoding="utf-8"))
    records=json.loads((run_directory/"competence_records.json").read_text(encoding="utf-8"))
    evaluator=records["evaluator"]
    if (
        manifest.get("scientific_evidence") is not True
        or decision.get("decision")!=evaluator.get("decision")
        or decision.get("confirmatory_seed_opened") is not False
        or decision.get("test_values_accessed") is not False
        or {row.get("seed") for row in records["records"]}!={17,29}
    ):
        raise V5ArtifactError("G2 evidence violates primary-seed or split contract")
    if decision["decision"]=="PASS" and decision.get("authorization_transition")!="history":
        raise V5ArtifactError("passing G2 does not target history authorization")
    if decision["decision"]=="FAIL" and decision.get("authorization_transition") is not None:
        raise V5ArtifactError("failed G2 improperly targets history")
    if private_output is not None:
        private=private_output.resolve(strict=True)
        summary=json.loads((run_directory/"training_summary.json").read_text(encoding="utf-8"))
        for row in summary["seeds"]:
            cp=private/f"seed_{row['seed']}"/"best.pth"
            if not cp.is_file() or sha256_file(cp)!=row["best_checkpoint_sha256"]:
                raise V5ArtifactError("G2 private checkpoint is missing or changed")
    return decision

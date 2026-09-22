from __future__ import annotations

import numpy as np
import pytest

from hispa.evaluation.research_gates import evaluate_g2
from hispa.models.mamba_policy import G2TrainingContract
from hispa.pipeline.v5_g2 import TrainChunks


def test_g2_confirmatory_seed_is_not_primary() -> None:
    contract=G2TrainingContract()
    assert contract.seeds==(17,29)
    assert contract.confirmatory_seed==43
    assert 43 not in contract.seeds


def test_g2_chunks_cover_each_real_timestep_once(tmp_path) -> None:
    h5py=pytest.importorskip("h5py")
    path=tmp_path/"x.hdf5"
    with h5py.File(path,"w") as h:
        d=h.create_group("data/demo_0");o=d.create_group("obs")
        o.create_dataset("x",data=np.arange(43*55,dtype=np.float32).reshape(43,55))
        actions=np.zeros((43,7),dtype=np.float32);actions[:,6]=1
        d.create_dataset("actions",data=actions)
    class N:
        def matrix(self,x): return x
    ds=TrainChunks(path,["demo_0"],("x",),N())
    assert len(ds)==2
    assert sum(float(ds[i]["mask"].sum()) for i in range(len(ds)))==43.0
    assert ds[0]["mask"].tolist()==[1.0]*41
    assert ds[1]["mask"].tolist()==[1.0,1.0]+[0.0]*39


def _record(seed: int) -> dict:
    return {
        "seed":seed,"rollout_count":50,"rollout_success_rate":0.9,"nonfinite_count":0,
        "arm_rmse":[0.1]*6,"train_action_std":[1.0]*6,
        "constant_baseline_arm_rmse":[0.2]*6,
        "gripper_balanced_accuracy":0.9,"gripper_macro_f1":0.9,
        "gripper_recall_negative":0.9,"gripper_recall_positive":0.9,
        "valid_gripper_rate":1.0,"evaluator_clipping_events":0,
        "arm_range_violations":0,"gripper_exact_rate":1.0,
        "model_saturation_frequency":0.0,"expert_saturation_frequency":0.0,
        "checkpoint_hash_valid":True,"configuration_hash_valid":True,
        "mocked":False,"test_values_accessed":False,
        "encoder_nonfinite_count":0,"convolution_cache_nonfinite_count":0,
        "ssm_state_nonfinite_count":0,"decoder_nonfinite_count":0,
        "arm_output_nonfinite_count":0,"gripper_logit_nonfinite_count":0,
        "recurrent_state_max_norm":1.0,
    }


def test_g2_internal_state_nonfinite_cannot_pass() -> None:
    rows=[_record(17),_record(29)]
    assert evaluate_g2(rows,reference_success=0.9)["decision"]=="PASS"
    rows[0]["ssm_state_nonfinite_count"]=1
    rows[0]["nonfinite_count"]=1
    assert evaluate_g2(rows,reference_success=0.9)["decision"]=="FAIL"

from __future__ import annotations

import numpy as np
import pytest

from hispa.carryover.analysis import evaluate_g3
from hispa.pipeline.v5_g4 import _support_eligible_trajectories


def test_g3_mlp_diagnostic_requires_real_paired_rollout_fields() -> None:
    records=[{
        "seed":17,"trajectory_id":f"t{i}","pre_state_norm":1.0,"hcr":0.1,
        "clean_contribution_norm":0.2,"repeat_noise":0.001,
        "convolution_cache_identical_at_intervention":True,
        "action_deviation_training_std":0.3,"paired_success_reduction":0.0,
        "validation_trajectory":True,"test_values_accessed":False,
    } for i in range(20)]
    diagnostic={
        "trajectory_validation_loss_deficit":0.11,"rollout_success_deficit":0.0,
        "mamba_rollout_success_rate":0.8,"mlp_rollout_success_rate":0.8,
        "paired_rollout_count":30,"training_ids_only":True,"test_values_accessed":False,
    }
    assert evaluate_g3(records,seed=17,tau_s=0.0,mlp_diagnostic=diagnostic)["decision"]=="PASS"
    broken=dict(diagnostic);broken.pop("paired_rollout_count")
    with pytest.raises(ValueError,match="MLP diagnostic"):
        evaluate_g3(records,seed=17,tau_s=0.0,mlp_diagnostic=broken)


def test_g4_support_eligibility_does_not_clip_clean_values(tmp_path) -> None:
    h5py=pytest.importorskip("h5py")
    path=tmp_path/"d.hdf5"
    candidates={17:[],29:[]}
    with h5py.File(path,"w") as h:
        data=h.create_group("data")
        for seed in (17,29):
            for index in range(21):
                trajectory_id=f"s{seed}_{index}"
                candidates[seed].append(trajectory_id)
                d=data.create_group(trajectory_id);o=d.create_group("obs")
                values=np.zeros((25,55),dtype=np.float32)
                if index==20:
                    values[16:21,0]=2.0
                o.create_dataset("x",data=values)
                actions=np.zeros((25,7),dtype=np.float32);actions[:,6]=1
                d.create_dataset("actions",data=actions)
    class N:
        def matrix(self,value): return value
    selected,record=_support_eligible_trajectories(
        path,candidates,("x",),N(),start=0,end=3,
        support_lower=np.asarray([-1,-1,-1],dtype=np.float32),
        support_upper=np.asarray([1,1,1],dtype=np.float32),
    )
    assert len(selected[17])==len(selected[29])==20
    assert "s17_20" in record["excluded_trajectory_ids"]["17"]
    assert record["selection_before_attack_optimization"] is True

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hispa.pipeline.v5_d1 import _attack_contract, _double_derivation, _resolve_schema_and_dependency


def _schema() -> dict:
    features=[];offset=0
    widths=[("robot0_eef_pos",3),("robot0_eef_quat",4),("robot0_gripper_qpos",2),
            ("robot0_gripper_qvel",2),("robot0_joint_pos",7),("robot0_joint_pos_cos",7),
            ("robot0_joint_pos_sin",7),("robot0_joint_vel",7),("robot0_eef_vel_lin",3),
            ("robot0_eef_vel_ang",3),("object",10)]
    for name,width in widths:
        features.append({"identifier":name,"width":width,"dtype":"float64",
            "source_dataset":f"data/demo_0/obs/{name}","start_offset":offset,
            "end_offset":offset+width,"normalization_rule":"training_only_zscore",
            "dependency_classification":"unresolved","raw_unit_interpretation":"UNRESOLVED"})
        offset+=width
    return {"schema_version":"phase1/v1","dataset_hash":"a"*64,
        "canonical_loader_identifier":"fixture","ordered_keys":[x["identifier"] for x in features],
        "features":features,"environment_metadata_hash":"b"*64,"final_dimension":55,
        "schema_hash":"c"*64}


def test_d1_separates_physical_source_from_digital_attack_interface() -> None:
    schema,graph=_resolve_schema_and_dependency(_schema())
    target=[x for x in graph["features"] if x["feature_identifier"]=="robot0_eef_pos"]
    assert len(target)==1 and target[0]["tm_sensor_attack_eligible"] is True
    assert target[0]["classification"]=="kinematically_derived_proprioceptive_observation"
    assert target[0]["recomputation_available"] is True
    assert target[0]["attack_interface"]=="digital_controller_observation_channel_post_construction_before_frozen_normalization"
    assert sum(x["tm_sensor_attack_eligible"] is True for x in graph["features"])==1
    assert schema["schema_hash"]==graph["schema_hash"]


def test_attack_contract_uses_training_only_normalization() -> None:
    schema,_=_resolve_schema_and_dependency(_schema())
    normalization={"features":{"robot0_eef_pos":{"mean":[0.1,0.2,0.3],"scale_used":[0.5,1.0,2.0],
        "minimum":[-1.0,-2.0,-3.0],"maximum":[1.0,2.0,3.0]}}}
    contract=_attack_contract(schema,normalization)
    assert contract["source_classification"]=="kinematically_derived_proprioceptive_observation"
    assert contract["threat_model"]=="digital_controller_observation_channel_post_construction_before_frozen_normalization"
    assert contract["raw_linf_budget_per_dimension"]["0.05"]==[0.025,0.05,0.1]
    assert contract["test_values_accessed"] is False


def test_double_derivation_detects_mutation(tmp_path: Path) -> None:
    h5py=pytest.importorskip("h5py");path=tmp_path/"dataset.hdf5";schema=_schema()
    with h5py.File(path,"w") as handle:
        demo=handle.create_group("data/demo_0");obs=demo.create_group("obs");rows=[]
        for index,feature in enumerate(schema["features"]):
            value=np.full((2,feature["width"]),index+1.0);obs.create_dataset(feature["identifier"],data=value);rows.append(value)
        demo.create_dataset("actions",data=np.zeros((2,7)))
        demo.create_dataset("derived_observations",data=np.concatenate(rows,axis=1))
    assert _double_derivation(path,("demo_0",),schema)["passed"] is True
    with h5py.File(path,"r+") as handle:
        handle["data/demo_0/derived_observations"][0,0]+=1.0
    assert _double_derivation(path,("demo_0",),schema)["passed"] is False

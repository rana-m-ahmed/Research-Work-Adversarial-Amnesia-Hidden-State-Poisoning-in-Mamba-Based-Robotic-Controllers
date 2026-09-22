from __future__ import annotations

import numpy as np

from hispa.statistics.g4 import summarize_g4_controls


def _condition_rows():
    rows=[]
    queries={"clean":0,"one_shot_random":1,"query_matched_random":150,
             "retention_attack":150,"generic_action_error_attack":150,
             "ssm_reset_control":0}
    for seed in (17,29):
        for length in (3,5):
            for epsilon in (0.01,0.025,0.05):
                for index in range(20):
                    for condition,count in queries.items():
                        rows.append({
                            "seed":seed,"trigger_length":length,"epsilon":epsilon,
                            "trajectory_id":f"d{index}","condition":condition,
                            "queries":count,"temporal_smoothness":None,
                            "measurement_after_washout_steps":4,
                            "feature_window_standardized":(
                                np.zeros((length,3),dtype=float).tolist()
                                if count==0
                                else np.full((length,3),epsilon,dtype=float).tolist()
                            ),
                            "test_values_accessed":False,
                            "contribution_norm":0.1,"hcr":0.1,
                            "rhr":0.4 if condition=="retention_attack" else 0.8,
                            "same_convolution_cache":True,
                            "model_tensor_finite":True,"constraints_valid":True,
                            "linf_standardized":0.0 if count==0 else epsilon,
                            "linf_raw":0.0 if count==0 else epsilon*0.1,
                            "arm_saturation_frequency":0.0,
                            "maximum_post_state_norm":1.0,
                            "positive_control_executed":condition=="ssm_reset_control",
                        })
    return rows


def test_g4_control_statistics_cover_every_declared_condition_and_cell() -> None:
    result=summarize_g4_controls(_condition_rows())
    assert len(result)==2*2*3*6
    retention=[row for row in result if row["condition"]=="retention_attack"]
    assert all(row["trajectory_count"]==20 for row in retention)
    assert all(row["queries_per_trajectory"]==150 for row in retention)
    assert all(row["all_constraints_valid"] is True for row in result)


def test_g4_private_conditions_derive_primary_trajectory_table() -> None:
    from hispa.statistics.g4 import derive_g4_trajectory_metrics
    rows=_condition_rows()
    for row in rows:
        if row["condition"]=="retention_attack":
            row["rhr"]=0.4; row["hcr"]=0.05
        elif row["condition"]=="query_matched_random":
            row["rhr"]=1.0; row["hcr"]=0.09
        elif row["condition"]=="clean":
            row["rhr"]=1.0; row["hcr"]=0.10
    metrics=derive_g4_trajectory_metrics(rows)
    assert len(metrics)==2*2*3*20
    assert all(item["persistent_after_four_steps"] is True for item in metrics)


def test_g4_unexecuted_ssm_reset_control_is_rejected() -> None:
    from hispa.statistics.g4 import derive_g4_trajectory_metrics
    rows=_condition_rows()
    reset=next(row for row in rows if row["condition"]=="ssm_reset_control")
    reset["positive_control_executed"]=False
    import pytest
    with pytest.raises(ValueError,match="positive control"):
        derive_g4_trajectory_metrics(rows)

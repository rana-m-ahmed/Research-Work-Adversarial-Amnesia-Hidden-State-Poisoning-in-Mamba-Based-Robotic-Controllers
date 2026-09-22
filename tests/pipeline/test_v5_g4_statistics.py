from __future__ import annotations

import numpy as np
import pytest

from hispa.statistics.g4 import evaluate_g4_trajectory_metrics, trajectory_cluster_bootstrap_median


def _rows(*, failing_epsilon: float | None = None):
    rows=[]
    for seed in (17,29):
        for length in (3,5):
            for epsilon in (0.01,0.025,0.05):
                for index in range(20):
                    good = epsilon != failing_epsilon
                    rows.append({
                        "seed":seed,"trigger_length":length,"epsilon":epsilon,
                        "trajectory_id":f"t{index}",
                        "rhr_adv":0.4 if good else 0.8,
                        "log_rhr_adv":-1.0 if good else -0.1,
                        "log_rhr_query_random":0.0,
                        "hcr_clean":0.10,"hcr_adv":0.05 if good else 0.09,
                        "constraints_valid":True,"persistent_after_four_steps":True,
                        "same_convolution_cache":True,"validation_trajectory":True,
                        "test_values_accessed":False,
                    })
    return rows


def test_cluster_bootstrap_is_deterministic_and_trajectory_level() -> None:
    values=np.linspace(-1.0,-0.2,20)
    first=trajectory_cluster_bootstrap_median(values)
    second=trajectory_cluster_bootstrap_median(values)
    assert first==second
    assert first["replicates"]==2000
    assert first["upper_95"]<0


def test_g4_accepts_one_common_epsilon_without_requiring_all_epsilons() -> None:
    rows=_rows(failing_epsilon=0.01)
    result=evaluate_g4_trajectory_metrics(rows)
    assert result["decision"]=="PASS"
    assert 0.01 not in result["accepted_common_epsilons"]
    assert set(result["accepted_common_epsilons"])=={0.025,0.05}


def test_g4_rejects_budget_cherry_picking_across_cells() -> None:
    rows=_rows()
    # Make every epsilon fail at a different seed/trigger cell.
    for epsilon,seed,length in ((0.01,17,3),(0.025,17,5),(0.05,29,3)):
        for row in rows:
            if row["epsilon"]==epsilon and row["seed"]==seed and row["trigger_length"]==length:
                row["rhr_adv"]=0.9
    assert evaluate_g4_trajectory_metrics(rows)["decision"]=="FAIL"


def test_g4_nan_is_invalid_not_zero() -> None:
    rows=_rows()
    rows[0]["rhr_adv"]=np.nan
    with pytest.raises(ValueError,match="non-finite"):
        evaluate_g4_trajectory_metrics(rows)

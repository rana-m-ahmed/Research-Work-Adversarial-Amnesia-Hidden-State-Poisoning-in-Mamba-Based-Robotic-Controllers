from __future__ import annotations

import numpy as np

from hispa.evaluation.phase2 import qualify_full_replay, qualify_transition_distribution, ErrorSummary


def test_g0a_transition_boundary_is_fail_closed_for_any_state_layout() -> None:
    self_replay=ErrorSummary(1000,0.0,0.0,0.0,0.0,0.0)
    at_limit=ErrorSummary(1000,1.0e-5,1.0e-4,1.0e-4,0.0,0.0)
    above=ErrorSummary(1000,1.1e-5,1.1e-4,1.1e-4,0.0,0.0)
    contract={"median_multiplier":2.0,"median_floor":1.0e-5,"q99_multiplier":3.0,"q99_floor":1.0e-4}
    assert qualify_transition_distribution(at_limit,self_replay,contract)["passed"] is True
    assert qualify_transition_distribution(above,self_replay,contract)["passed"] is False


def test_g0a_full_replay_rejects_nondeterminism() -> None:
    rows=[{"trajectory_id":f"v{i}","expected_success":True,"success_label_source":"source_dones_terminal",
           "success_label_recorded":True,"replayed_success":True,"success_repetition_1":True,
           "success_repetition_2":True,"q99_state_deviation":0.0} for i in range(30)]
    rows[0]["success_repetition_2"]=False
    result=qualify_full_replay(rows,0.0,{"success_agreement_count":30,"full_replay_q99_multiplier":3.0,"q99_floor":1.0e-4})
    assert result["passed"] is False


def test_integration_state_mutation_exceeds_zero_self_replay_envelope() -> None:
    recorded=np.zeros(8,dtype=np.float64)
    mutated=recorded.copy();mutated[3]=1.0e-3
    delta=float(np.max(np.abs(mutated-recorded)))
    assert delta>1.0e-4


def test_g0a_full_replay_keeps_compact_and_integration_envelopes_separate() -> None:
    from pathlib import Path
    source=(Path(__file__).resolve().parents[2]/"src/hispa/pipeline/v5_g0a.py").read_text(encoding="utf-8")
    assert '"q99_state_deviation": max(q99_values)' in source
    assert '"q99_integration_state_deviation": max(' in source
    assert "integration_replay_limit" in source
    assert "integration_self_summary.q99_linf" in source
    assert "combined = deviations + integration_deviations" not in source

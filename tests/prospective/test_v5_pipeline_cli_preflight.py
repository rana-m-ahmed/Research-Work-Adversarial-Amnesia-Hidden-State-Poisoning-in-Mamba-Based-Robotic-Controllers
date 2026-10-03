"""Direct scientific CLI launches must attest before invoking a stage."""
from argparse import Namespace
from pathlib import Path

import pytest

from hispa.cli import v5_pipeline

RUNS = [
    ("derive-phase1", "run_d1"), ("run-parity", "run_g0a"),
    ("run-reference", "run_g0b"), ("run-g1", "run_g1"),
    ("run-g2", "run_g2"), ("run-g3", "run_g3"), ("run-g4", "run_g4"),
]
AUDITS = [
    ("audit-phase1", "audit_d1_run"), ("audit-parity", "audit_g0a_run"),
    ("audit-reference", "audit_g0b_run"), ("audit-g1", "audit_g1_run"),
    ("audit-g2", "audit_g2_run"), ("audit-g3", "audit_g3_run"),
    ("audit-g4", "audit_g4_run"),
]

def arguments(command, root):
    fields = "collection_run d1_run dataset private_output g0a_run normalization_statistics reference_run official_source g1_run reference_states g2_run g2_private_output g3_run attack_feature_contract run_directory".split()
    return Namespace(command=command, root=root, run_id="guard-test", device="cuda", **{key: root / key for key in fields})

@pytest.mark.parametrize("command,function", RUNS)
@pytest.mark.parametrize("valid_runtime", [False, True])
def test_attestation_precedes_scientific_invocation(monkeypatch, tmp_path, capsys, command, function, valid_runtime):
    events = []
    monkeypatch.setattr(v5_pipeline.argparse.ArgumentParser, "parse_args", lambda *a, **kw: arguments(command, tmp_path))
    def attest(root):
        assert root == tmp_path.resolve()
        events.append("attest")
        if not valid_runtime:
            raise RuntimeError("runtime payload mismatch")
        return {"decision": "PASS"}
    def stage(*args, **kwargs):
        assert events == ["attest"]
        events.append("science")
        return {"decision": "PASS"}
    monkeypatch.setattr(v5_pipeline, "attest_execution_runtime", attest)
    monkeypatch.setattr(v5_pipeline, function, stage)
    assert v5_pipeline.main([]) == (0 if valid_runtime else 2)
    assert events == (["attest", "science"] if valid_runtime else ["attest"])
    if not valid_runtime:
        output = capsys.readouterr().out
        assert '"scientific_evidence":false' in output.replace(" ", "")
        assert "runtime payload mismatch" in output

@pytest.mark.parametrize("command,function", AUDITS)
def test_evidence_audit_does_not_require_current_gpu_runtime(monkeypatch, tmp_path, command, function):
    monkeypatch.setattr(v5_pipeline.argparse.ArgumentParser, "parse_args", lambda *a, **kw: arguments(command, tmp_path))
    def forbidden(root):
        pytest.fail("Read-only evidence audits must remain portable")
    monkeypatch.setattr(v5_pipeline, "attest_execution_runtime", forbidden)
    monkeypatch.setattr(v5_pipeline, function, lambda *a, **kw: {"decision": "PASS"})
    assert v5_pipeline.main([]) == 0

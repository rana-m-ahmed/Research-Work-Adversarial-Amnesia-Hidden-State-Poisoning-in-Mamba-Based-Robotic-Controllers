"""Resource telemetry retains unsupported and failed measurement boundaries."""

import json
import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.repair import resources as r
from hispa.repair.protocol import RepairError


def recorder(tmp_path):
    root = tmp_path / "private"
    root.mkdir()
    (root / "journal.json").write_bytes(b"preserved evidence")
    repo = tmp_path / "repo"
    repo.mkdir()
    binding = {
        "source_commit": "a" * 40,
        "runtime_hash": "b" * 64,
        "profile_hash": "c" * 64,
        "plan_hash": "d" * 64,
    }
    return r.ResourceRecorder(
        repository=repo,
        workspace=root,
        output=tmp_path / "measurements",
        binding=binding,
        expected_binding_hash=canonical_json_hash(binding),
    )


def test_resource_growth_recorded_without_capacity_approval(tmp_path, monkeypatch):
    rec = recorder(tmp_path)
    monkeypatch.setattr(
        r,
        "linux_cgroup_memory",
        lambda: {
            "available": False,
            "reason": "not qualified on this host",
        },
    )
    before = rec.sample("closed_journal", completed_steps=2)
    (rec.workspace / "closed-journal.bin").write_bytes(b"private transport bytes")
    after = rec.sample("bundle_ready", completed_steps=2)
    assert after["workspace"]["file_bytes"] > before["workspace"]["file_bytes"]
    assert after["workspace"]["file_count"] == 2
    assert after["memory"]["available"] is False
    assert after["capacity_qualified"] is False
    assert after["scientific_evidence"] is False
    assert after["successor_authorized"] is False
    assert json.loads((rec.output / "sample-000001.json").read_bytes()) == after


def test_failed_measurement_quarantines_and_keeps_prior_records(tmp_path, monkeypatch):
    rec = recorder(tmp_path)
    monkeypatch.setattr(r, "linux_cgroup_memory", lambda: {"available": False})
    rec.sample("closed_journal", completed_steps=2)
    original = (rec.output / "sample-000000.json").read_bytes()

    def unavailable():
        raise OSError("counter unavailable")

    monkeypatch.setattr(r, "linux_cgroup_memory", unavailable)
    with pytest.raises(OSError, match="counter unavailable"):
        rec.sample("bundle_ready", completed_steps=2)
    assert rec.poisoned
    assert (rec.output / "sample-000000.json").read_bytes() == original
    assert not (rec.output / "sample-000001.json").exists()
    with pytest.raises(RepairError, match="ownership or phase"):
        rec.sample("remote_verified", completed_steps=2)
    assert (rec.workspace / "journal.json").read_bytes() == b"preserved evidence"


def test_changed_binding_rejects_before_sampling(tmp_path, monkeypatch):
    rec = recorder(tmp_path)
    rec.binding["runtime_hash"] = "e" * 64
    monkeypatch.setattr(r, "tree_usage", lambda _: pytest.fail("private access"))
    with pytest.raises(RepairError, match="ownership or phase"):
        rec.sample("before_motion", completed_steps=0)
    assert not list(rec.output.glob("sample-*.json"))


@pytest.mark.parametrize(
    "counter,expected",
    [
        ({"available": False}, "memory_peak_unavailable"),
        ({"available": True, "memory.peak": 1001}, "memory_peak_bytes"),
        ({"available": True, "memory.peak": True}, "memory_peak_invalid"),
    ],
)
def test_resource_limit_failure_is_durable_before_next_operation(
    tmp_path, monkeypatch, counter, expected
):
    rec = recorder(tmp_path)
    # Explicit diagnostic ceilings; this fixture grants no runtime admission.
    rec.limits = {
        "max_workspace_bytes": 1000,
        "max_memory_peak_bytes": 1000,
        "max_elapsed_seconds": 60,
        "min_free_bytes": 1,
    }
    rec.limits_hash = canonical_json_hash(rec.limits)
    monkeypatch.setattr(r, "linux_cgroup_memory", lambda: counter)
    with pytest.raises(RepairError, match=expected):
        rec.sample("bundle_ready", completed_steps=2)
    assert rec.poisoned
    value = json.loads((rec.output / "sample-000000.json").read_bytes())
    assert value["limit_violations"] == [expected]
    assert value["capacity_qualified"] is False
    assert (rec.workspace / "journal.json").is_file()


def test_changed_resource_ceiling_rejects_before_private_access(tmp_path, monkeypatch):
    rec = recorder(tmp_path)
    rec.limits = {
        "max_workspace_bytes": 1000,
        "max_memory_peak_bytes": 1000,
        "max_elapsed_seconds": 60,
        "min_free_bytes": 1,
    }
    rec.limits_hash = canonical_json_hash(rec.limits)
    rec.limits["max_workspace_bytes"] = 1001
    monkeypatch.setattr(r, "tree_usage", lambda _: pytest.fail("private access"))
    with pytest.raises(RepairError, match="ownership or phase"):
        rec.sample("closed_journal", completed_steps=2)

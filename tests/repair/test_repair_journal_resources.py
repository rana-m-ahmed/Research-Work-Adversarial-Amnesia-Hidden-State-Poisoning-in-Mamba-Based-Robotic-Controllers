"""Mechanical per-action limit checks; no private study or cloud execution."""

import json
import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.repair import resources as resources_module
from hispa.repair.journal import JournalledEpisode
from hispa.repair.protocol import RepairError
from .test_repair_journal import binding
from .test_repair_runner import fixture
from .test_repair_continuation import (
    mechanical_cache_fixture as mechanical_cache_fixture,
)


@pytest.mark.parametrize("failure", ["before", "after", "none"])
def test_limits_precede_action_and_post_action_failure_keeps_boundary(
    tmp_path, monkeypatch, failure
):
    runner, _, env, _ = fixture()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    identity = binding(runner)
    rb = {k: identity[k] for k in ("source_commit", "runtime_hash", "profile_hash")}
    rb["plan_hash"] = "a" * 64
    limits = {
        "max_workspace_bytes": 100000000,
        "max_memory_peak_bytes": 1000,
        "max_elapsed_seconds": 120,
        "min_free_bytes": 1,
    }
    recorder = resources_module.ResourceRecorder(
        repository=tmp_path / "repo",
        workspace=workspace,
        output=tmp_path / "measurements",
        binding=rb,
        expected_binding_hash=canonical_json_hash(rb),
        limits=limits,
        expected_limits_hash=canonical_json_hash(limits),
    )

    def counter():
        return {
            "available": True,
            "memory.peak": 1001
            if (failure == "before" or failure == "after" and env.timestep == 1)
            else 100,
        }

    monkeypatch.setattr(resources_module, "linux_cgroup_memory", counter)
    with JournalledEpisode.create(
        workspace / "episode",
        repository=tmp_path / "repo",
        binding=identity,
        runner=runner,
        record_limit=4 * 1024 * 1024,
        resources=recorder,
    ) as journal:
        if failure == "none":
            journal.step("expert")
            assert env.timestep == journal.count == 1
            assert not journal.failed
        else:
            with pytest.raises(RepairError, match="memory_peak_bytes"):
                journal.step("expert")
            assert journal.failed and recorder.poisoned
            if failure == "before":
                assert env.timestep == 0
                assert not (journal.root / "intent-000001.json").exists()
            else:
                assert env.timestep == journal.count == 1
                assert (journal.root / "boundary-000001.json").is_file()
            with pytest.raises(RepairError):
                journal.step("expert")
    samples = [
        json.loads(p.read_bytes())
        for p in sorted(recorder.output.glob("sample-*.json"))
    ]
    assert samples[0]["phase"] == "before_motion"
    assert samples[0]["completed_steps"] == 0
    if failure != "before":
        assert samples[1]["phase"] == "after_motion"
        assert samples[1]["completed_steps"] == 1

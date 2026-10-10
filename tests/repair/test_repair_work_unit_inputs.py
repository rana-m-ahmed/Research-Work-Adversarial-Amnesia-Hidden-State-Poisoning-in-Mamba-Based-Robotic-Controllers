import copy
import json
from pathlib import Path
import subprocess

import pytest

from hispa.artifacts.records import canonical_json_hash
from hispa.repair import work_units as units
from hispa.repair.protocol import RepairError
from hispa.repair.workflow import (
    CONTRACTS,
    ancestor_steps,
    resolve_ancestry,
    resolve_inputs,
)


BINDING = {
    "study_id": "repair-fixture",
    "protocol_hash": "a" * 64,
    "source_commit": "b" * 40,
    "runtime_hash": "c" * 64,
}


def records():
    result = {}
    for name, (inputs, outputs) in CONTRACTS.items():
        result[name] = {
            "schema_version": "hispa-repair-work-unit/v1",
            **BINDING,
            "step": name,
            "status": "COMPLETE",
            "outputs": {key: canonical_json_hash([name, key]) for key in outputs},
            "input_records": {
                producer: canonical_json_hash(result[producer])
                for producer in set(inputs.values())
            },
            "successor_authorized": False,
        }
    return result


@pytest.mark.parametrize("step", list(CONTRACTS))
def test_complete_ancestry_preserves_exact_direct_artifacts_without_authority(step):
    complete = records()
    required = ancestor_steps(step)
    result = resolve_ancestry(
        step=step, binding=BINDING, records={name: complete[name] for name in required}
    )
    assert set(result["artifacts"]) == set(CONTRACTS[step][0])
    assert set(result["ancestor_records"]) == set(required)
    assert result["custody_verified"] is False
    assert result["execution_authorized"] is False


def test_changed_indirect_ancestor_rejected_even_when_direct_inputs_are_consistent():
    complete = records()
    required = ancestor_steps("corrective_round2")
    ancestors = {name: copy.deepcopy(complete[name]) for name in required}
    ancestors["physical_audit"]["outputs"]["physical_contract"] = "f" * 64
    direct = {
        name: ancestors[name]
        for name in set(CONTRACTS["corrective_round2"][0].values())
    }
    # Direct-only checks cannot see this historical mismatch.
    resolve_inputs(step="corrective_round2", binding=BINDING, predecessors=direct)
    with pytest.raises(RepairError, match="immutable history"):
        resolve_ancestry(step="corrective_round2", binding=BINDING, records=ancestors)


@pytest.mark.parametrize(
    "mutation", ["missing", "extra", "fail", "cross_runtime", "authorization"]
)
def test_transitive_predecessor_coverage_and_identity_are_strict(mutation):
    complete = records()
    ancestors = {name: complete[name] for name in ancestor_steps("qualification")}
    if mutation == "missing":
        ancestors.pop("physical_audit")
    elif mutation == "extra":
        ancestors["qualification"] = complete["qualification"]
    elif mutation == "fail":
        ancestors["physical_audit"]["status"] = "FAIL"
    elif mutation == "cross_runtime":
        ancestors["physical_audit"]["runtime_hash"] = "d" * 64
    else:
        ancestors["physical_audit"]["successor_authorized"] = True
    with pytest.raises(RepairError):
        resolve_ancestry(step="qualification", binding=BINDING, records=ancestors)


def test_empty_initial_unit_still_requires_resolved_binding():
    with pytest.raises(RepairError, match="identity"):
        resolve_ancestry(
            step="physical_audit", binding={**BINDING, "runtime_hash": None}, records={}
        )


def git(root, *args, raw=None):
    return subprocess.run(
        ["git", "-C", str(root), *args], input=raw, capture_output=True, check=True
    ).stdout


@pytest.fixture
def repository(tmp_path, monkeypatch):
    root = tmp_path / "repository"
    remote = tmp_path / "origin.git"
    root.mkdir()
    git(root, "init", "-b", "main")
    git(root, "config", "user.name", "Diagnostic Fixture")
    git(root, "config", "user.email", "diagnostic@example.invalid")
    base = root / "governance/repair/repair-fixture/work-units"
    base.mkdir(parents=True)
    for name, record in records().items():
        (base / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-m", "Synthetic metadata fixture, no admission")
    subprocess.run(
        ["git", "init", "--bare", str(remote)], check=True, capture_output=True
    )
    git(root, "remote", "add", "origin", str(remote))
    git(root, "push", "origin", "HEAD:main")
    calls = []
    monkeypatch.setattr(units, "preflight_stage", lambda *_: dict(BINDING))

    def network(args):
        calls.append(args)
        return git(root, *args).decode().strip()

    return root, base, network, calls


def reader(repository):
    root, _, network, _ = repository
    return units.RemoteWorkUnitInputs(
        repository=root,
        protocol_path=root / "unused.json",
        step="qualification",
        network_git=network,
    )


def test_real_git_snapshot_resolves_transitive_history_without_private_access(
    repository,
):
    root, _, _, calls = repository
    result = reader(repository).result
    assert result["evidence_commit"] == git(root, "rev-parse", "HEAD").decode().strip()
    assert len(result["ancestor_records"]) == len(CONTRACTS) - 1
    assert len(calls) == 1
    assert result["private_data_accessed"] is False
    assert result["custody_verified"] is False
    assert result["execution_authorized"] is False
    assert result["successor_authorized"] is False


@pytest.mark.parametrize(
    "mutation", ["missing", "oversized", "symlink_mode", "duplicate_field"]
)
def test_remote_metadata_rejects_missing_unbounded_nonregular_and_ambiguous_records(
    repository, mutation
):
    root, base, _, _ = repository
    path = base / "physical_audit.json"
    relative = path.relative_to(root).as_posix()
    if mutation == "missing":
        git(root, "rm", "--", relative)
    elif mutation == "symlink_mode":
        oid = (
            git(root, "hash-object", "-w", "--stdin", raw=b"../../private-state")
            .decode()
            .strip()
        )
        git(root, "update-index", "--cacheinfo", f"120000,{oid},{relative}")
    else:
        path.write_text(
            " " * 65537
            if mutation == "oversized"
            else '{"status":"COMPLETE","status":"FAIL"}',
            encoding="utf-8",
        )
        git(root, "add", "--", relative)
    git(root, "commit", "-m", "Malformed metadata fixture")
    git(root, "push", "origin", "HEAD:main")
    with pytest.raises(RepairError):
        reader(repository)


def test_remote_and_local_head_must_match(repository):
    root, _, _, _ = repository
    git(root, "commit", "--allow-empty", "-m", "Unpublished fixture")
    with pytest.raises(RepairError, match="current authenticated main"):
        reader(repository)


@pytest.mark.parametrize(
    "mutation", ["both_heads", "dirty_index", "dirty_worktree", "detached"]
)
def test_source_mutation_during_authenticated_fetch_rejected(repository, mutation):
    root, base, original_network, calls = repository

    def network(args):
        original_network(args)
        if mutation == "both_heads":
            git(
                root,
                "commit",
                "--allow-empty",
                "-m",
                "Advance both heads after preflight",
            )
            git(root, "push", "origin", "HEAD:main")
            return git(root, *args).decode().strip()
        if mutation == "dirty_index":
            (base / "unadmitted.json").write_text("{}", encoding="utf-8")
            git(root, "add", ".")
        elif mutation == "dirty_worktree":
            (base / "physical_audit.json").write_text("{}", encoding="utf-8")
        else:
            git(root, "checkout", "--detach", "HEAD")
        return ""

    changed = (root, base, network, calls)
    with pytest.raises(RepairError, match="admitted source changed"):
        reader(changed)


def test_source_changes_during_record_reads_rejected(repository, monkeypatch):
    root, _, _, _ = repository
    original_read = units.RemoteReservations._read
    calls = []

    def read(self, head, relative):
        payload = original_read(self, head, relative)
        if not calls:
            (root / "unadmitted.txt").write_text(
                "changed during audit", encoding="utf-8"
            )
        calls.append(relative)
        return payload

    monkeypatch.setattr(units.RemoteReservations, "_read", read)
    with pytest.raises(RepairError, match="admitted source changed"):
        reader(repository)


def test_unfrozen_study_rejected_before_network(tmp_path):
    root = Path(__file__).resolve().parents[2]
    with pytest.raises(RepairError):
        units.RemoteWorkUnitInputs(
            repository=root,
            protocol_path=root
            / "protocol/collector-repair/repair-20261008-protocol.json",
            step="confirmation",
            network_git=lambda _: pytest.fail("network before approval"),
        )

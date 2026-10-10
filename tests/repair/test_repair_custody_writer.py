"""Delivery integration with isolated real Git; no cloud write or motion."""

from copy import deepcopy
import pytest
from hispa.kaggle.storage import private_dataset_handle
from hispa.repair.custody_writer import ClosedEpisodeCustodian
from hispa.repair.protocol import RepairError
from .test_repair_custody_provider import delivered as delivered
from .test_repair_reservations import git, remote as remote
from .test_repair_continuation import (
    mechanical_cache_fixture as mechanical_cache_fixture,
)


@pytest.fixture
def writer(delivered, tmp_path):
    d = delivered
    p = d.provider
    initial = p.plan["binding"]["source_commit"]
    # Undo only the fixture's initial public receipt, in its isolated bare Git.
    bare = git(d.repo, "remote", "get-url", "origin")
    git(d.repo, "--git-dir", bare, "update-ref", "refs/heads/main", initial)
    calls = []
    dr = deepcopy(d.record["dataset_receipt"])
    handle = private_dataset_handle("testowner", "repair_closed", "20261010T000000Z")
    dr["stage"] = "repair_closed"
    dr["run_id"] = "20261010T000000Z"
    dr["dataset_handle"] = handle
    dr["remote_verification"]["dataset_handle"] = handle

    def transport(root, **kwargs):
        calls.append(kwargs["allow_create"])
        assert (root / "closed-journal.bin").is_file()
        return deepcopy(dr)

    w = ClosedEpisodeCustodian(provider=p, transport=transport)
    args = dict(
        original=d.original,
        state=tmp_path / "delivery-state",
        owner="testowner",
        stage="repair_closed",
        run_id="20261010T000000Z",
        expected_head=initial,
    )
    d.writer, d.args, d.transport_calls = w, args, calls
    return d


def test_pack_transfer_commit_readonly_recovery_keeps_original(writer):
    d = writer
    original = {p.name: p.read_bytes() for p in d.original.iterdir()}
    initial = git(d.provider.repository, "rev-parse", "HEAD")
    first = d.writer.deliver(d.entry, **d.args)
    second = d.writer.deliver(d.entry, **d.args)
    assert first == second
    assert d.transport_calls == [True, False]
    assert first["original_journal_released"] is False
    assert first["scientific_evidence"] is False
    assert first["successor_authorized"] is False
    assert git(d.provider.repository, "rev-parse", "HEAD") == initial
    assert git(d.provider.repository, "status", "--porcelain") == ""
    assert {p.name: p.read_bytes() for p in d.original.iterdir()} == original
    assert d.env.timestep == 2


def test_lost_push_ack_is_recovered_without_second_push(writer):
    d = writer
    network = d.provider.git.network_git
    pushes = []

    def lost_ack(args):
        result = network(args)
        if args[0] == "push":
            pushes.append(args)
            raise OSError("lost acknowledgement")
        return result

    d.provider.git.network_git = lost_ack
    with pytest.raises(RepairError, match="uncertain"):
        d.writer.deliver(d.entry, **d.args)
    result = d.writer.deliver(d.entry, **d.args)
    assert result["decision"] == "CLOSED_EPISODE_CUSTODY_PUBLICATION_VERIFIED"
    assert len(pushes) == 1
    assert d.transport_calls == [True, False]
    assert d.original.is_dir()


def test_missing_push_never_automatically_repeats(writer):
    d = writer
    network = d.provider.git.network_git
    pushes = []

    def rejected(args):
        if args[0] == "push":
            pushes.append(args)
            raise OSError("unconfirmed failure")
        return network(args)

    d.provider.git.network_git = rejected
    with pytest.raises(RepairError, match="uncertain"):
        d.writer.deliver(d.entry, **d.args)
    with pytest.raises(RepairError, match="read-only recovery"):
        d.writer.deliver(d.entry, **d.args)
    assert len(pushes) == 1
    assert d.transport_calls == [True, False]
    assert d.original.is_dir()


def test_transfer_failure_consumes_create_attempt(writer):
    d = writer
    allowed = []

    def uncertain(root, **kwargs):
        allowed.append(kwargs["allow_create"])
        raise RepairError("remote transfer uncertain")

    d.writer.transport = uncertain
    for _ in range(2):
        with pytest.raises(RepairError, match="transfer uncertain"):
            d.writer.deliver(d.entry, **d.args)
    assert allowed == [True, False]
    assert d.original.is_dir()
    assert not (d.args["state"] / "publication-intent.json").exists()


def test_recovery_changed_payload_rejects_before_remote_access(writer):
    d = writer
    d.writer.deliver(d.entry, **d.args)
    payload = d.args["state"] / "payload" / "closed-journal.bin"
    payload.write_bytes(payload.read_bytes() + b"changed")
    with pytest.raises(RepairError, match="payload changed"):
        d.writer.deliver(d.entry, **d.args)
    assert d.transport_calls == [True]
    assert d.original.is_dir()


def test_recovery_changed_handle_rejects_without_upload(writer):
    d = writer
    d.writer.deliver(d.entry, **d.args)
    with pytest.raises(RepairError, match="recovery identity"):
        d.writer.deliver(d.entry, **(d.args | {"run_id": "20261010T000001Z"}))
    assert d.transport_calls == [True]


def test_dirty_preparation_rejects_before_pack_and_transfer(writer):
    d = writer
    (d.provider.repository / "operator-change.txt").write_text("uncommitted")
    with pytest.raises(RepairError, match="current clean main"):
        d.writer.deliver(d.entry, **d.args)
    assert d.transport_calls == []
    assert not d.args["state"].exists()
    assert d.original.is_dir()


def test_delivery_records_resources_for_same_plan_and_actual_workspace(
    writer, tmp_path, monkeypatch
):
    import json
    from hispa.artifacts.records import canonical_json_hash
    from hispa.repair import resources as r

    d = writer
    workspace = tmp_path / "operational"
    workspace.mkdir()
    d.original.rename(workspace / "original")
    d.original = workspace / "original"
    d.args["original"] = d.original
    d.args["state"] = workspace / "delivery-state"
    p = d.provider
    binding = {
        "source_commit": p.plan["binding"]["source_commit"],
        "runtime_hash": p.plan["binding"]["runtime_hash"],
        "profile_hash": p.plan["profile_hash"],
        "plan_hash": p.plan_hash,
    }
    recorder = r.ResourceRecorder(
        repository=p.repository,
        workspace=workspace,
        output=tmp_path / "measurements",
        binding=binding,
        expected_binding_hash=canonical_json_hash(binding),
    )
    monkeypatch.setattr(r, "linux_cgroup_memory", lambda: {"available": False})
    d.writer.resources = recorder
    result = d.writer.deliver(d.entry, **d.args)
    samples = [
        json.loads(q.read_bytes())
        for q in sorted(recorder.output.glob("sample-*.json"))
    ]
    assert [q["phase"] for q in samples] == [
        "closed_journal",
        "bundle_ready",
        "remote_verified",
        "public_receipt_verified",
    ]
    assert all(
        q["completed_steps"] == 2 and not q["capacity_qualified"] for q in samples
    )
    assert samples[1]["workspace"]["file_bytes"] > samples[0]["workspace"]["file_bytes"]
    assert result["original_journal_released"] is False
    assert d.original.is_dir()


@pytest.mark.parametrize(
    "field,value", [("stage", "wrong_stage"), ("run_id", "20261010T000001Z")]
)
def test_returned_receipt_stage_and_run_must_match_exact_request(writer, field, value):
    d = writer
    transport = d.writer.transport

    def mismatch(root, **kwargs):
        receipt = transport(root, **kwargs)
        receipt[field] = value
        return receipt

    d.writer.transport = mismatch
    with pytest.raises(RepairError, match="exact immutable bundle"):
        d.writer.deliver(d.entry, **d.args)
    assert d.original.is_dir()
    assert not (d.args["state"] / "dataset-receipt.json").exists()
    assert not (d.args["state"] / "publication-intent.json").exists()

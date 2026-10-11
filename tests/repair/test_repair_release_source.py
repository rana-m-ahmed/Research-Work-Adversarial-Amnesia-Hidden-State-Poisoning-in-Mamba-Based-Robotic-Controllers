"""Real Git admission races; synthetic records confer no filesystem approval."""

import json
import subprocess
from types import SimpleNamespace

import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.repair import journal_release as n
from hispa.repair.protocol import RepairError


def git(root, *args):
    return (
        subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True)
        .stdout.decode()
        .strip()
    )


@pytest.fixture
def admission_repository(tmp_path, monkeypatch):
    monkeypatch.setattr(
        n,
        "sys",
        SimpleNamespace(platform="diagnostic-unsupported", version_info=(3, 12, 13)),
    )
    root = tmp_path / "repository"
    root.mkdir()
    git(root, "init", "-b", "main")
    git(root, "config", "user.name", "Diagnostic Fixture")
    git(root, "config", "user.email", "diagnostic@example.invalid")
    binding = {
        "study_id": "repair-fixture",
        "source_commit": "a" * 40,
        "protocol_hash": "b" * 64,
        "runtime_hash": "c" * 64,
    }
    record = {
        "schema_version": "hispa-repair-filesystem-admission/v1",
        "decision": "JOURNAL_RELEASE_FILESYSTEM_ADMITTED",
        **binding,
        "workspace": "/kaggle/working",
        "filesystem_type": "diagnostic",
        "sole_writer": True,
        "atomic_same_mount_rename": True,
        "directory_fsync": True,
        "posix_flock": True,
                "independent_review_hash": "1" * 64,
        "scientific_evidence": False,
        "successor_authorized": False,
    }
    path = root / "governance/repair/repair-fixture/filesystem_admission.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-m", "Synthetic admission race fixture, no approval")
    remote = tmp_path / "origin.git"
    subprocess.run(
        ["git", "init", "--bare", str(remote)], capture_output=True, check=True
    )
    git(root, "remote", "add", "origin", str(remote))
    git(root, "push", "origin", "HEAD:main")
    monkeypatch.setattr(
        n, "load_protocol", lambda *_args, **_kw: {"study_id": binding["study_id"]}
    )
    monkeypatch.setattr(n, "preflight_stage", lambda *_: dict(binding))
    monkeypatch.setattr(
        n,
        "private_root",
        lambda *_: pytest.fail("private journal access before rejected admission"),
    )
    return root, path, record, binding


def construct(fixture, network=None):
    root, _, record, _ = fixture
    return n.JournalRelease(
        repository=root,
        protocol_path=root / "unused.json",
        stage="physical_audit",
        workspace="/kaggle/working",
        expected_admission_hash=canonical_json_hash(record),
        network_git=network or (lambda args: git(root, *args)),
    )


def advance_both(root):
    git(root, "commit", "--allow-empty", "-m", "Source changed after initial audit")
    git(root, "push", "origin", "HEAD:main")


def test_valid_metadata_reaches_platform_barrier_without_private_access(
    admission_repository,
):
    with pytest.raises(RepairError, match="qualified Linux filesystem"):
        construct(admission_repository)


def test_preflight_cannot_rebind_initial_source(admission_repository, monkeypatch):
    root, _, _, binding = admission_repository

    def preflight(*_):
        advance_both(root)
        return dict(binding)

    monkeypatch.setattr(n, "preflight_stage", preflight)
    with pytest.raises(RepairError, match="admitted source changed"):
        construct(admission_repository)


@pytest.mark.parametrize(
    "mutation", ["both_heads", "worktree", "index", "untracked", "detached"]
)
def test_authenticated_fetch_cannot_change_admitted_checkout(
    admission_repository, mutation
):
    root, path, _, _ = admission_repository

    def network(args):
        git(root, *args)
        if mutation == "both_heads":
            advance_both(root)
            return git(root, *args)
        if mutation in ("worktree", "index"):
            path.write_text("{}", encoding="utf-8")
            if mutation == "index":
                git(root, "add", ".")
        elif mutation == "untracked":
            (root / "unadmitted.txt").write_text("untracked source")
        else:
            git(root, "checkout", "--detach", "HEAD")
        return ""

    with pytest.raises(RepairError, match="admitted source changed"):
        construct(admission_repository, network)


def test_record_read_cannot_change_source_before_platform_or_private_access(
    admission_repository, monkeypatch
):
    root, _, _, _ = admission_repository
    original = n.RemoteReservations._read

    def changed(reader, head, path):
        raw = original(reader, head, path)
        (root / "unadmitted.txt").write_text("changed during public metadata read")
        return raw

    monkeypatch.setattr(n.RemoteReservations, "_read", changed)
    with pytest.raises(RepairError, match="admitted source changed"):
        construct(admission_repository)


def test_unpublished_head_rejects_before_private_access(admission_repository):
    root, _, _, _ = admission_repository
    git(root, "commit", "--allow-empty", "-m", "Unpublished fixture")
    with pytest.raises(RepairError, match="authenticated current main"):
        construct(admission_repository)


@pytest.mark.parametrize("boundary", ["entry", "public_read", "remote_restore", "intent"])
def test_source_drift_preserves_original_at_release_boundaries(
    admission_repository, monkeypatch, tmp_path, boundary
):
    # Mechanical fixture only: no real admission, upload or journal retirement.
    import contextlib
    import threading
    from hispa.kaggle.storage import inventory

    root, _, _, binding = admission_repository
    workspace = tmp_path / "workspace"
    original = workspace / "original"
    state = workspace / "state"
    remote = workspace / "remote"
    for folder in (original, state, remote):
        folder.mkdir(parents=True)
    for folder in (original, remote):
        (folder / "owner.lock").write_bytes(b"0")
        (folder / "payload.json").write_bytes(b'{"diagnostic":true}')
    expected = inventory(original)
    original_identity = (original.stat().st_dev, original.stat().st_ino)

    def drift():
        (root / "unadmitted.txt").write_text("source changed at release boundary")

    calls = []

    class DiagnosticProvider:
        repository = root
        plan = {"binding": dict(binding)}
        plan_hash = "d" * 64

        def _record_contract(self):
            # Match the assessment provider interface; this grants no admission.
            return "hispa-repair-episode-custody/v1", "assessment_plan_hash"

        def _public(self, *_):
            calls.append("public")
            if boundary == "public_read":
                drift()
            return {"manifest": {"files": expected}}, None

        @contextlib.contextmanager
        def __call__(self, *_):
            calls.append("remote")
            yield {"root": remote}
            if boundary == "remote_restore":
                drift()

    monkeypatch.setattr(n, "RemoteEpisodeProvider", DiagnosticProvider)
    monkeypatch.setattr(n, "_mount_type", lambda *_: "diagnostic")
    # Source-boundary fixture only: Windows byte locks prevent inventory reads.
    # The actual Linux lock is exercised by the separate filesystem diagnostic.
    monkeypatch.setattr(n, "lock_file", lambda *_: None)
    # Undo constructor-test sentinel; the real path validator is safe on fixtures.
    from hispa.repair.artifacts import private_root
    monkeypatch.setattr(n, "private_root", private_root)
    original_write = n.write_once

    def write(path, proof):
        original_write(path, proof)
        if boundary == "intent":
            drift()

    monkeypatch.setattr(n, "write_once", write)
    monkeypatch.setattr(n.os, "rename", lambda *_: pytest.fail("unsafe retirement"))
    release = object.__new__(n.JournalRelease)
    release.repository, release.workspace = root, workspace
    release.record = {**binding, "filesystem_type": "diagnostic"}
    release.admission_hash = canonical_json_hash(release.record)
    release.owner = threading.current_thread()
    release.identity = (workspace.stat().st_dev, workspace.stat().st_ino)
    release.active = False
    release.git = n.RemoteReservations(root, lambda args: git(root, *args))
    release.audited_head = git(root, "rev-parse", "HEAD")
    if boundary == "entry":
        drift()
    with pytest.raises(RepairError, match="admitted source changed"):
        release.release(
            provider=DiagnosticProvider(), entry={"lineage_id": "diagnostic"},
            catalog="diagnostic", original=original, state=state,
        )
    assert inventory(original) == expected
    assert (original.stat().st_dev, original.stat().st_ino) == original_identity
    assert not (state / "retired-original").exists()
    assert not (state / "release-result.json").exists()
    assert (state / "release-intent.json").exists() is (boundary == "intent")
    assert release.active is False
    if boundary == "entry":
        assert calls == []
    elif boundary == "public_read":
        assert calls == ["public"]

"""Real Git remote concurrency and interrupted-publication regression checks."""

import subprocess

import pytest

from hispa.repair.protocol import RepairError
from hispa.repair.reservations import RemoteReservations, reservation_path


def git(root, *args):
    p = subprocess.run(["git", *args], cwd=root, text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr)
    return p.stdout.rstrip()


@pytest.fixture
def remote(tmp_path):
    bare = tmp_path / "remote.git"
    git(tmp_path, "init", "--bare", str(bare))
    first = tmp_path / "first"
    git(tmp_path, "clone", str(bare), str(first))
    git(first, "checkout", "-b", "main")
    git(first, "config", "user.name", "Test")
    git(first, "config", "user.email", "test@example.invalid")
    (first / "source.txt").write_text("source")
    git(first, "add", "source.txt")
    git(first, "commit", "-m", "initial")
    git(first, "push", "origin", "main")
    head = git(first, "rev-parse", "HEAD")
    second = tmp_path / "second"
    git(tmp_path, "clone", "--branch", "main", str(bare), str(second))
    git(second, "config", "user.name", "Test")
    git(second, "config", "user.email", "test@example.invalid")
    return first, second, head


def identity(head, **changes):
    value = {
        "study_id": "repair-test",
        "run_id": "run1",
        "source_commit": head,
        "role": "confirmation",
    }
    for key in (
        "session_hash",
        "protocol_hash",
        "runtime_hash",
        "bank_hash",
        "checkpoint_hash",
        "approval_hash",
        "prerequisite_custody_hash",
    ):
        value[key] = "a" * 64
    return value | changes


def client(root):
    return RemoteReservations(root, lambda args: git(root, *args))


def test_remote_sealed_bank_single_consumption(remote):
    a, b, head = remote
    value = identity(head)
    result = client(a).reserve(value, expected_head=head)
    assert result["execution_authorized"] is False
    assert git(a, "rev-parse", "HEAD") == head
    assert git(a, "status", "--porcelain") == ""
    assert client(b).recover(value)["claim_hash"] == result["claim_hash"]
    with pytest.raises(RepairError, match="moved"):
        client(b).reserve(identity(head, checkpoint_hash="b" * 64), expected_head=head)
    git(b, "merge", "--ff-only", "FETCH_HEAD")
    new_head = git(b, "rev-parse", "HEAD")
    with pytest.raises(RepairError, match="already reserved"):
        client(b).reserve(
            identity(head, checkpoint_hash="b" * 64), expected_head=new_head
        )
    names = git(b, "diff-tree", "--no-commit-id", "--name-only", "-r", new_head)
    assert names == reservation_path(value)
    assert "Co-Authored-By: Codex <codex@openai.com>" in git(
        b, "log", "-1", "--format=%B"
    )


def test_push_response_lost_never_reuploads(remote):
    a, b, head = remote
    calls = []

    def network(args):
        calls.append(args[0])
        output = git(a, *args)
        if args[0] == "push":
            raise TimeoutError("response lost")
        return output

    value = identity(head)
    guard = RemoteReservations(a, network)
    with pytest.raises(RepairError, match="uncertain"):
        guard.reserve(value, expected_head=head)
    receipt = guard.recover(value)
    assert receipt["execution_authorized"] is False
    assert calls.count("push") == 1
    with pytest.raises(RepairError, match="another identity"):
        client(b).recover(identity(head, session_hash="b" * 64))


def test_competing_push_rejected_without_local_commit(remote):
    a, b, head = remote

    def network(args):
        if args[0] == "push":
            client(b).reserve(identity(head, session_hash="b" * 64), expected_head=head)
        return git(a, *args)

    with pytest.raises(RepairError, match="uncertain"):
        RemoteReservations(a, network).reserve(identity(head), expected_head=head)
    assert git(a, "rev-parse", "HEAD") == head
    with pytest.raises(RepairError, match="another identity"):
        client(a).recover(identity(head))


def test_development_checkpoints_have_distinct_claims(remote):
    a, _, head = remote
    first = identity(head, role="development")
    client(a).reserve(first, expected_head=head)
    git(a, "merge", "--ff-only", "FETCH_HEAD")
    current = git(a, "rev-parse", "HEAD")
    second = first | {"checkpoint_hash": "b" * 64}
    client(a).reserve(second, expected_head=current)
    assert reservation_path(first) != reservation_path(second)


@pytest.mark.parametrize(
    "changes",
    [
        {"study_id": "../unsafe"},
        {"run_id": "a/b"},
        {"bank_hash": "bad"},
        {"role": "training"},
        {"private_path": "/private"},
    ],
)
def test_invalid_identity_never_contacts_remote(remote, changes):
    a, _, head = remote

    def forbidden(args):
        raise AssertionError("network accessed")

    with pytest.raises(RepairError):
        RemoteReservations(a, forbidden).reserve(
            identity(head, **changes), expected_head=head
        )


def test_dirty_checkout_no_network(remote):
    a, _, head = remote
    (a / "untracked").write_text("private")

    def forbidden(args):
        raise AssertionError("network accessed")

    with pytest.raises(RepairError, match="clean main"):
        RemoteReservations(a, forbidden).reserve(identity(head), expected_head=head)


def test_deleted_claim_stays_consumed(remote):
    a, _, head = remote
    value = identity(head)
    client(a).reserve(value, expected_head=head)
    git(a, "merge", "--ff-only", "FETCH_HEAD")
    path = reservation_path(value)
    git(a, "rm", path)
    git(a, "commit", "-m", "delete claim")
    git(a, "push", "origin", "main")
    current = git(a, "rev-parse", "HEAD")
    with pytest.raises(RepairError, match="already reserved"):
        client(a).reserve(
            identity(head, checkpoint_hash="b" * 64), expected_head=current
        )


def test_network_cannot_mutate_validated_identity(remote):
    a, _, head = remote
    value = identity(head)
    original = value.copy()
    def network(args):
        value["bank_hash"] = "b" * 64
        return git(a, *args)
    result = RemoteReservations(a, network).reserve(value, expected_head=head)
    assert result["path"] == reservation_path(original)
    assert client(a).recover(original)["claim_hash"] == result["claim_hash"]

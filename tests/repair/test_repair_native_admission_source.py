"""Real Git admission races; synthetic records confer no native approval."""

import json
import subprocess
import sys
from hispa.repair import interpreter_owner as owner_module
from types import SimpleNamespace

import pytest
from hispa.artifacts.records import canonical_json_hash
from hispa.repair import native_reader as n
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
        SimpleNamespace(
            platform="diagnostic-unsupported",
            version_info=(3, 12, 13),
            modules=sys.modules,
        ),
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
        "schema_version": "hispa-repair-native-inspector-admission/v1",
        "decision": "NATIVE_DISPATCH_INSPECTOR_ADMITTED",
        **binding,
        "python": [3, 12, 13],
        "numpy_version": "2.0.2",
        "inspector_source_sha256": "d" * 64,
        "inspector_binary_sha256": "e" * 64,
        "numpy_native_sha256": "f" * 64,
        "independent_review_hash": "1" * 64,
        "scientific_evidence": False,
        "successor_authorized": False,
    }
    path = root / "governance/repair/repair-fixture/native_inspector_admission.json"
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
        lambda *_: pytest.fail("private binary access before rejected admission"),
    )
    monkeypatch.setattr(
        n,
        "_load_once",
        lambda *_: pytest.fail("native initialization before rejected admission"),
    )
    return root, path, record, binding


def construct(fixture, network=None):
    root, _, record, _ = fixture
    return n.NativeDispatchReader(
        repository=root,
        protocol_path=root / "unused.json",
        stage="physical_audit",
        artifact=root.parent / "private.so",
        expected_admission_hash=canonical_json_hash(record),
        network_git=network or (lambda args: git(root, *args)),
    )


def advance_both(root):
    git(root, "commit", "--allow-empty", "-m", "Source changed after initial audit")
    git(root, "push", "origin", "HEAD:main")


def test_valid_metadata_reaches_platform_barrier_without_private_access(
    admission_repository,
):
    with pytest.raises(RepairError, match="pinned Linux Python"):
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
    with pytest.raises(RepairError, match="current authenticated main"):
        construct(admission_repository)


@pytest.mark.parametrize(
    "mutation",
    ["valid", "missing_hash", "bad_hash", "foreign_library", "relative_path"],
)
def test_v2_interpreter_metadata_checked_before_private_payload(
    admission_repository, mutation
):
    root, path, record, _ = admission_repository
    record["schema_version"] = "hispa-repair-native-inspector-admission/v2"
    record["interpreter_library_path"] = "/qualified/python/lib/libpython3.12.so.1.0"
    record["interpreter_library_sha256"] = "2" * 64
    if mutation == "missing_hash":
        del record["interpreter_library_sha256"]
    elif mutation == "bad_hash":
        record["interpreter_library_sha256"] = "invalid"
    elif mutation == "foreign_library":
        record["interpreter_library_path"] = "/qualified/foreign.so"
    elif mutation == "relative_path":
        record["interpreter_library_path"] = "libpython3.12.so.1.0"
    path.write_text(json.dumps(record), encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-m", "Synthetic v2 fields, no interpreter admission")
    git(root, "push", "origin", "HEAD:main")
    error = "pinned Linux Python" if mutation == "valid" else "admission"
    with pytest.raises(RepairError, match=error):
        construct(admission_repository)


@pytest.mark.parametrize(
    "operations",
    [
        ["numpy_dispatch", "io_types", "io_exception"],
        ["numpy_dispatch"],
        ["io_types", "numpy_dispatch", "io_exception"],
        ["numpy_dispatch", "io_types", "io_exception", "numba"],
        ["numpy_dispatch", "io_types", False],
        None,
    ],
)
def test_v3_io_operations_are_explicit_before_private_access(
    admission_repository, operations
):
    root, path, record, _ = admission_repository
    record.update(
        schema_version="hispa-repair-native-inspector-admission/v3",
        interpreter_payload_kind="standalone_executable",
        interpreter_payload_path="/qualified/python/bin/python3.12",
        interpreter_payload_sha256="2" * 64,
        interpreter_owner_paths=[
            "/qualified/python/bin/python3",
            "/qualified/python/bin/python3.12",
        ],
        allowed_operations=operations,
    )
    path.write_text(json.dumps(record), encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-m", "Syntheticv3 declaration test, no admission")
    git(root, "push", "origin", "HEAD:main")
    message = (
        "pinned Linux Python 3.12.13"
        if operations == ["numpy_dispatch", "io_types", "io_exception"]
        else "native IO operation declarations differ"
    )
    with pytest.raises(RepairError, match=message):
        construct(admission_repository)


@pytest.mark.parametrize(
    "schema",
    [
        "hispa-repair-native-inspector-admission/v1",
        "hispa-repair-native-inspector-admission/v2",
    ],
)
def test_previous_admission_cannot_gain_io_through_new_method(schema):
    reader = object.__new__(n.NativeDispatchReader)
    reader.admission = {"schema_version": schema}
    with pytest.raises(
        RepairError, match="explicit sealed native IO inspection admission required"
    ):
        reader.read_io_bindings(object)


@pytest.mark.parametrize(
    "mutation",
    [
        "valid",
        "missing_aliases",
        "unknown_kind",
        "relative",
        "parent_alias",
        "duplicate_alias",
        "unlisted_canonical",
        "path_kind_mismatch",
    ],
)
def test_interpreter_owner_declaration_before_private_access(
    admission_repository, mutation
):
    root, path, record, _ = admission_repository
    record.update(
        schema_version="hispa-repair-native-inspector-admission/v3",
        allowed_operations=["numpy_dispatch", "io_types", "io_exception"],
        interpreter_payload_kind="standalone_executable",
        interpreter_payload_path="/qualified/python/bin/python3.12",
        interpreter_payload_sha256="2" * 64,
        interpreter_owner_paths=[
            "/qualified/python/bin/python3",
            "/qualified/python/bin/python3.12",
        ],
    )
    if mutation == "missing_aliases":
        del record["interpreter_owner_paths"]
    elif mutation == "unknown_kind":
        record["interpreter_payload_kind"] = "observed_anything"
    elif mutation == "relative":
        record["interpreter_payload_path"] = "python3.12"
    elif mutation == "parent_alias":
        record["interpreter_owner_paths"] = [
            "/other/python3",
            "/qualified/python/bin/python3.12",
        ]
    elif mutation == "duplicate_alias":
        record["interpreter_owner_paths"].append(record["interpreter_owner_paths"][-1])
    elif mutation == "unlisted_canonical":
        record["interpreter_owner_paths"] = ["/qualified/python/bin/python3"]
    elif mutation == "path_kind_mismatch":
        record["interpreter_payload_kind"] = "shared_library"
    path.write_text(json.dumps(record))
    git(root, "add", ".")
    git(root, "commit", "-m", "Synthetic executable declaration; no native admission")
    git(root, "push", "origin", "HEAD:main")
    with pytest.raises(
        RepairError,
        match="pinned Linux" if mutation == "valid" else "admission|interpreter",
    ):
        construct(admission_repository)


@pytest.mark.parametrize(
    "mutation",
    [
        "helper",
        "mapped_global",
        "method_code",
        "method_default",
        "class_shadow",
        "metaclass_name",
        "module_slot",
    ],
)
def test_owner_inspection_implementation_tampering_rejected(monkeypatch, mutation):
    if mutation == "helper":
        monkeypatch.setattr(owner_module, "validate_declaration", lambda *a: None)
    elif mutation == "mapped_global":
        monkeypatch.setattr(owner_module, "MAPPED_TYPE", object)
    elif mutation == "method_code":
        monkeypatch.setattr(
            owner_module.CAPTURE, "__code__", (lambda self: ()).__code__
        )
    elif mutation == "method_default":
        monkeypatch.setattr(owner_module.CAPTURE, "__defaults__", (None,))
    elif mutation == "class_shadow":
        monkeypatch.setattr(
            owner_module.OWNER_TYPE,
            "foreign",
            property(lambda self: pytest.fail("unsafe getter executed")),
            raising=False,
        )
    elif mutation == "metaclass_name":
        original = owner_module.OWNER_TYPE.__name__
        owner_module.OWNER_TYPE.__name__ = "Foreign"
        try:
            with pytest.raises(RepairError, match="interpreter owner"):
                n.NativeDispatchReader._owner_methods_unchanged()
        finally:
            owner_module.OWNER_TYPE.__name__ = original
        return
    elif mutation == "module_slot":
        monkeypatch.setitem(sys.modules, "hispa.repair.interpreter_owner", object())
    with pytest.raises(RepairError, match="interpreter owner"):
        n.NativeDispatchReader._owner_methods_unchanged()


def test_owner_inspection_anchor_baseline():
    n.NativeDispatchReader._owner_methods_unchanged()

"""Original-journal retirement after independent filesystem and remote admission.

An interrupted intent is quarantined; this module never automatically retries
partial deletion. Remote opaque payload, delivery state and receipts survive.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import os
from pathlib import Path
import stat
import sys
import threading

from hispa.artifacts.records import canonical_json_hash
from hispa.kaggle.storage import inventory
from hispa.repair.artifacts import private_root, write_once
from hispa.repair.custody_provider import RemoteEpisodeProvider
from hispa.repair.collection_delivery import CollectionEpisodeProvider
from hispa.repair.journal import _flush_directory, lock_file
from hispa.repair.preflight import preflight_stage
from hispa.repair.protocol import RepairError, digest, load_protocol
from hispa.repair.record_codec import JSON_CODEC, decode_record
from hispa.repair.reservations import RemoteReservations


def _mount_type(root):
    """Resolve the actual Linux mount; reject escaped mount names."""
    found = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields, native = left.split(), right.split()
        mount = fields[4]
        if "\\" in mount:
            continue
        path = Path(mount)
        if root == path or path in root.parents:
            found.append((len(path.parts), native[0], set(fields[5].split(","))))
    if not found:
        raise RepairError("release workspace has no unambiguous Linux mount")
    _, filesystem, options = max(found, key=lambda value: value[0])
    if "rw" not in options:
        raise RepairError("release workspace is not writable")
    return filesystem


class JournalRelease:
    """A supervisor-only capability, never an approval of scientific execution."""

    def __init__(
        self,
        *,
        repository,
        protocol_path,
        stage,
        workspace,
        expected_admission_hash,
        network_git,
    ):
        repository = Path(repository).resolve()
        git = RemoteReservations(repository, network_git)
        audited_head = git._git("rev-parse", "HEAD")
        protocol = load_protocol(Path(protocol_path), frozen=True)
        preflight = preflight_stage(repository, Path(protocol_path), stage)
        self._source_unchanged(git, audited_head)
        head = git._head()
        self._source_unchanged(git, audited_head)
        if audited_head != head:
            raise RepairError("release requires authenticated current main")
        relative = f"governance/repair/{protocol['study_id']}/filesystem_admission.json"
        if not git._git("ls-tree", head, "--", relative).startswith("100644 blob "):
            raise RepairError("tracked independent filesystem admission required")
        size = git._git("cat-file", "-s", f"{head}:{relative}")
        if not size.isdigit() or not 1 <= int(size) <= 65536:
            raise RepairError("filesystem admission exceeds metadata bound")
        record = decode_record(git._read(head, relative), limit=65536, codec=JSON_CODEC)
        fields = {
            "schema_version",
            "decision",
            "study_id",
            "protocol_hash",
            "source_commit",
            "runtime_hash",
            "workspace",
            "filesystem_type",
            "sole_writer",
            "atomic_same_mount_rename",
            "directory_fsync",
            "posix_flock",
            "independent_review_hash",
            "scientific_evidence",
            "successor_authorized",
        }
        if (
            type(record) is not dict
            or set(record) != fields
            or not digest(expected_admission_hash)
            or canonical_json_hash(record) != expected_admission_hash
            or record["schema_version"] != "hispa-repair-filesystem-admission/v1"
            or record["decision"] != "JOURNAL_RELEASE_FILESYSTEM_ADMITTED"
            or record["study_id"] != protocol["study_id"]
            or any(
                record[k] != preflight[k]
                for k in ("protocol_hash", "source_commit", "runtime_hash")
            )
            or record["workspace"] != "/kaggle/working"
            or type(record["filesystem_type"]) is not str
            or not record["filesystem_type"]
            or not digest(record["independent_review_hash"])
            or any(
                record[k] is not True
                for k in (
                    "sole_writer",
                    "atomic_same_mount_rename",
                    "directory_fsync",
                    "posix_flock",
                )
            )
            or record["scientific_evidence"] is not False
            or record["successor_authorized"] is not False
        ):
            raise RepairError("independent filesystem admission differs")
        self._source_unchanged(git, audited_head)
        if sys.platform != "linux":
            raise RepairError("journal release requires qualified Linux filesystem")
        root = private_root(Path(workspace), repository)
        if root != Path("/kaggle/working") or not root.is_dir():
            raise RepairError("release workspace differs from admitted mount")
        if _mount_type(root) != record["filesystem_type"]:
            raise RepairError(
                "live filesystem differs from independently qualified mount"
            )
        self._source_unchanged(git, audited_head)
        self.git, self.audited_head = git, audited_head
        self.repository, self.workspace = repository, root
        self.record, self.admission_hash = record, expected_admission_hash
        self.owner = threading.current_thread()
        self.identity = (root.stat().st_dev, root.stat().st_ino)
        self.active = False

    @staticmethod
    def _source_unchanged(git, audited_head):
        if (
            git._git("rev-parse", "HEAD") != audited_head
            or git._git("branch", "--show-current") != "main"
            or git._git("status", "--porcelain")
        ):
            raise RepairError("admitted source changed during journal release")

    @contextmanager
    def _collection_lock(self, provider, original):
        """Exclude a live collection owner before remote reads or retirement."""
        root = provider.collection_root
        if (
            root.is_symlink() or not root.is_dir()
            or original != root / f"episode-{provider.index:04d}"
            or (root / "owner.lock").is_symlink()
        ):
            raise RepairError("collection release root or attempt differs")
        from hispa.repair.collection_delivery import delivery_plan
        from hispa.repair.journal import MAX_RECORD_BYTES, _read
        with (root / "owner.lock").open("r+b") as owner:
            lock_file(owner)
            identity = (root.stat().st_dev, root.stat().st_ino)
            lock_identity = (os.fstat(owner.fileno()).st_dev, os.fstat(owner.fileno()).st_ino)
            if canonical_json_hash(_read(root / "plan.json", MAX_RECORD_BYTES)) != provider.collection_plan_hash:
                raise RepairError("collection release durable plan differs")
            result = _read(root / f"result-{provider.index:04d}.json", MAX_RECORD_BYTES)
            projected = delivery_plan(provider.collection_plan, provider.index, result,
                                      expected_plan_hash=provider.collection_plan_hash)
            if projected != provider.plan:
                raise RepairError("collection release durable result differs")
            result_hash = canonical_json_hash(result)
            def unchanged():
                lock = root / "owner.lock"
                if (
                    root.is_symlink() or (root.stat().st_dev, root.stat().st_ino) != identity
                    or lock.is_symlink() or not lock.is_file()
                    or (lock.stat().st_dev, lock.stat().st_ino) != lock_identity
                    or canonical_json_hash(_read(root / "plan.json", MAX_RECORD_BYTES)) != provider.collection_plan_hash
                    or canonical_json_hash(_read(root / f"result-{provider.index:04d}.json", MAX_RECORD_BYTES)) != result_hash
                ):
                    raise RepairError("collection release owner directory, lock or durable ledger changed")
            unchanged()
            yield unchanged
            unchanged()

    def preflight_collection(self, *, provider, original, state):
        """Reject unsupported retirement before a custodian uploads any bytes."""
        required = {"owner", "record", "admission_hash", "workspace", "repository",
                    "identity", "git", "audited_head", "active"}
        if (
            type(provider) is not CollectionEpisodeProvider
            or not required.issubset(vars(self)) or self.active
            or threading.current_thread() is not self.owner
            or self.repository != provider.repository
            or canonical_json_hash(self.record) != self.admission_hash
            or any(provider.plan["binding"][k] != self.record.get(k)
                   for k in ("study_id", "protocol_hash", "source_commit", "runtime_hash"))
            or (self.workspace.stat().st_dev, self.workspace.stat().st_ino) != self.identity
            or _mount_type(self.workspace) != self.record.get("filesystem_type")
        ):
            raise RepairError("collection retirement requires intact admitted release capability")
        self._source_unchanged(self.git, self.audited_head)
        original = private_root(Path(original), self.repository)
        state = private_root(Path(state), self.repository)
        if (
            any(self.workspace not in p.parents for p in (original, state))
            or original == state or original in state.parents or state in original.parents
            or (state / "release-intent.json").exists() or (state / "retired-original").exists()
        ):
            raise RepairError("collection retirement paths or prior intent differ")
        with self._collection_lock(provider, original):
            if not original.is_dir() or original.is_symlink():
                raise RepairError("collection retirement requires preserved closed original")
            self._source_unchanged(self.git, self.audited_head)

    def release(self, *, provider, entry, catalog, original, state):
        """Re-download and audit before moving/unlinking only exact journal files."""
        if (
            type(provider) not in (RemoteEpisodeProvider, CollectionEpisodeProvider)
            or self.active
            or threading.current_thread() is not self.owner
            or canonical_json_hash(self.record) != self.admission_hash
            or provider.repository != self.repository
            or any(
                provider.plan["binding"][k] != self.record[k]
                for k in ("study_id", "protocol_hash", "source_commit", "runtime_hash")
            )
            or (self.workspace.stat().st_dev, self.workspace.stat().st_ino)
            != self.identity
            or _mount_type(self.workspace) != self.record["filesystem_type"]
        ):
            raise RepairError("release ownership, runtime or filesystem differs")
        self._source_unchanged(self.git, self.audited_head)
        original = private_root(Path(original), self.repository)
        state = private_root(Path(state), self.repository)
        if (
            any(self.workspace not in p.parents for p in (original, state))
            or original == state
            or original in state.parents
            or state in original.parents
        ):
            raise RepairError(
                "release paths must be separate inside admitted workspace"
            )
        intent = state / "release-intent.json"
        quarantine = state / "retired-original"
        if intent.exists() or quarantine.exists():
            raise RepairError(
                "release already attempted; preserve quarantine for independent recovery"
            )
        ownership = (
            self._collection_lock(provider, original)
            if type(provider) is CollectionEpisodeProvider else nullcontext()
        )
        with ownership as collection_guard:
            self.active = True
            try:
                br, _ = provider._public(entry, catalog)
                expected = br["manifest"]["files"]
                self._source_unchanged(self.git, self.audited_head)
                # A full freshly downloaded, restored, chain-audited copy must match.
                with provider(entry, catalog) as remote:
                    if inventory(remote["root"]) != expected:
                        raise RepairError(
                            "fresh remote restoration differs; retain original"
                        )
                if collection_guard is not None:
                    collection_guard()
                self._source_unchanged(self.git, self.audited_head)
                if (
                    not original.is_dir()
                    or original.is_symlink()
                    or original.stat().st_dev != state.stat().st_dev
                    or not expected
                    or any("/" in n or n in {".", ".."} for n in expected)
                ):
                    raise RepairError("flat same-mount original journal required")
                ident = (original.stat().st_dev, original.stat().st_ino)
                for path in original.iterdir():
                    info = path.lstat()
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise RepairError(
                            "release original contains a link or nonregular entry"
                        )
                # No lock is initialized or repaired here. A live journal excludes release.
                with (original / "owner.lock").open("r+b") as lock:
                    lock_file(lock)
                    if inventory(original) != expected:
                        raise RepairError("locked original differs from remote manifest")
                    proof = {
                        "schema_version": "hispa-repair-journal-release-intent/v1",
                        "admission_hash": self.admission_hash,
                        provider._record_contract()[1]: provider.plan_hash,
                        "lineage_id": entry["lineage_id"],
                        "catalog": catalog,
                        "original": str(original),
                        "directory_identity": list(ident),
                        "inventory_hash": canonical_json_hash(expected),
                        "scientific_evidence": False,
                        "successor_authorized": False,
                    }
                    self._source_unchanged(self.git, self.audited_head)
                    write_once(intent, proof)
                    _flush_directory(state)
                    if (original.stat().st_dev, original.stat().st_ino) != ident:
                        raise RepairError(
                            "original identity changed; preserve release intent"
                        )
                    self._source_unchanged(self.git, self.audited_head)
                    if collection_guard is not None:
                        collection_guard()
                    os.rename(original, quarantine)
                    _flush_directory(original.parent)
                    _flush_directory(state)
                    if inventory(quarantine) != expected:
                        raise RepairError(
                            "quarantined original differs; preserve all remaining files"
                        )
                    directory = os.open(
                        quarantine, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                    )
                    try:
                        if (
                            os.fstat(directory).st_dev,
                            os.fstat(directory).st_ino,
                        ) != ident:
                            raise RepairError("quarantine identity changed")
                        for name in sorted(expected):
                            if collection_guard is not None:
                                collection_guard()
                            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
                            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                                raise RepairError("quarantine file identity unsafe")
                            os.unlink(name, dir_fd=directory)
                        os.fsync(directory)
                    finally:
                        os.close(directory)
                    quarantine.rmdir()
                    _flush_directory(state)
                result = {
                    "decision": "ORIGINAL_JOURNAL_RELEASED",
                    "release_intent_hash": canonical_json_hash(proof),
                    "original_journal_released": True,
                    "scientific_evidence": False,
                    "successor_authorized": False,
                }
                write_once(state / "release-result.json", result)
                _flush_directory(state)
                return result
            finally:
                self.active = False

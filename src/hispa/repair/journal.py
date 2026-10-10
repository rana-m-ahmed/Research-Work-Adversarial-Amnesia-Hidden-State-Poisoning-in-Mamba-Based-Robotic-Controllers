"""Private completed-step custody, not stage or bank authorization.

An intent is durable before action; a complete boundary is durable afterwards.
An unmatched intent is uncertain and cannot automatically resume or retry.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import threading
from hispa.artifacts.records import canonical_json_hash
from hispa.repair.artifacts import private_root
from hispa.repair.protocol import RepairError, digest
from hispa.repair.record_codec import (
    JSON_CODEC,
    ZLIB_CODEC,
    read_record,
    write_record,
    validate_codec,
)
from hispa.repair.runner import EpisodeRunner

MAX_RECORD_BYTES = 64 * 1024 * 1024
BINDING_FIELDS = {
    "study_id",
    "run_id",
    "protocol_hash",
    "source_commit",
    "runtime_hash",
    "bank_hash",
    "lineage_id",
    "role",
    "checkpoint_hash",
    "stop_contract_hash",
    "profile_hash",
    "storage_review_hash",
}


def _binding(value):
    if type(value) is not dict or set(value) != BINDING_FIELDS:
        raise RepairError("episode journal binding fields differ")
    for key, item in value.items():
        if type(item) is not str or not item:
            raise RepairError("episode journal binding is unresolved")
        if key.endswith("_hash") and not digest(item):
            raise RepairError("episode journal hash is unresolved")
    if not digest(value["source_commit"], 40):
        raise RepairError("episode journal source is unresolved")
    return json.loads(json.dumps(value))


def _read(path, limit, codec=JSON_CODEC):
    return read_record(path, limit=limit, codec=codec)


def _flush_directory(root):
    # POSIX directory fsync preserves newly created entries across power loss.
    # Windows file fsync + byte lock cover process failure; power-loss durability
    # requires a separately qualified filesystem/platform contract.
    if os.name != "nt":
        descriptor = os.open(root, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


class JournalledEpisode:
    """Exclusive mechanical episode continuation; caller supplies governance."""

    @classmethod
    def create(
        cls,
        root,
        *,
        repository,
        binding,
        runner,
        record_limit,
        record_codec=JSON_CODEC,
        resources=None,
    ):
        obj = cls(
            root,
            repository,
            binding,
            runner,
            record_limit,
            create=True,
            record_codec=record_codec,
            resources=resources,
        )
        try:
            if runner.state.completed_steps != 0 or runner.state.terminal:
                raise RepairError("new journal requires a pristine episode")
            snapshot = runner.snapshot()
            obj._record_budget(snapshot)
            obj._space()
            header = {
                "schema_version": "hispa-repair-episode-journal/v1",
                "binding": obj.binding,
                "record_limit": record_limit,
                "initial_snapshot_hash": canonical_json_hash(snapshot),
            }
            if obj.codec == ZLIB_CODEC:
                header["schema_version"] = "hispa-repair-episode-journal/v2"
                header["record_codec"] = obj.codec
            obj._publish("header.json", header)
            boundary = obj._boundary(0, None, None, snapshot, False)
            obj._publish("boundary-000000.json", boundary)
            obj.header_hash = canonical_json_hash(header)
            obj.latest = boundary
            obj.latest_hash = canonical_json_hash(boundary)
            obj.count = 0
            obj.known = {"owner.lock", "header.json", "boundary-000000.json"}
            obj.file_stamps = obj._file_stamps()
            return obj
        except BaseException:
            obj.close()
            raise

    @classmethod
    def resume(
        cls,
        root,
        *,
        repository,
        binding,
        runner,
        record_limit,
        expected_header_hash,
        expected_boundary_hash,
        record_codec=JSON_CODEC,
        resources=None,
    ):
        if not digest(expected_header_hash) or not digest(expected_boundary_hash):
            raise RepairError("reviewed journal header hash required")
        obj = cls(
            root,
            repository,
            binding,
            runner,
            record_limit,
            create=False,
            record_codec=record_codec,
            resources=resources,
        )
        try:
            obj._audit(expected_header_hash)
            if obj.latest_hash != expected_boundary_hash:
                raise RepairError(
                    "journal tip differs from externally verified checkpoint"
                )
            if obj.latest["terminal"]:
                raise RepairError("finalized episode cannot resume")
            if runner.state.completed_steps != 0 or runner.state.terminal:
                raise RepairError("recovery requires a fresh receiver")
            runner.restore(
                obj.latest["snapshot"], expected_hash=obj.latest["snapshot_hash"]
            )
            obj._live()
            return obj
        except BaseException:
            obj.close()
            raise

    def __init__(
        self,
        root,
        repository,
        binding,
        runner,
        record_limit,
        *,
        create,
        record_codec=JSON_CODEC,
        resources=None,
    ):
        self.codec = validate_codec(record_codec)
        if (
            type(runner) is not EpisodeRunner
            or type(record_limit) is not int
            or not 1024 <= record_limit <= MAX_RECORD_BYTES
        ):
            raise RepairError(
                "explicit runner and bounded journal record limit required"
            )
        self.binding = _binding(binding)
        if self.binding["stop_contract_hash"] != runner.contract.hash:
            raise RepairError("journal stop contract differs")
        self.root = private_root(Path(root), Path(repository))
        if (
            self.binding["source_commit"] != runner.binding.identity["source_commit"]
            or self.binding["runtime_hash"] != runner.binding.identity["runtime_hash"]
            or self.binding["checkpoint_hash"] != runner.binding.policy.checkpoint_hash
            or self.binding["profile_hash"] != runner.binding.profile_hash
        ):
            raise RepairError(
                "journal source/runtime/checkpoint/profile differs from live runner"
            )
        from hispa.repair.resources import ResourceRecorder

        if resources is not None and (
            type(resources) is not ResourceRecorder
            or resources.workspace not in self.root.parents
            or any(
                resources.binding[k] != self.binding[k]
                for k in ("source_commit", "runtime_hash", "profile_hash")
            )
        ):
            raise RepairError("journal resource recorder identity or workspace differs")
        self.resources = resources
        self.runner, self.limit = runner, record_limit
        self.horizon = runner.contract.horizon
        self.owner = threading.get_ident()
        self.closed = False
        self.failed = False
        self.lock = None
        if create:
            self.root.mkdir(parents=True, exist_ok=False)
        if not self.root.is_dir() or any(
            path.is_symlink() for path in self.root.iterdir()
        ):
            raise RepairError("unsafe journal directory")
        self.lock = (self.root / "owner.lock").open("a+b" if create else "r+b")
        try:
            lock_file(self.lock, initialize=create)
        except BaseException:
            self.lock.close()
            self.closed = True
            raise RepairError("episode journal already owned or lock unavailable")

    def _publish(self, name, value):
        write_record(self.root / name, value, limit=self.limit, codec=self.codec)
        _flush_directory(self.root)

    def _record_budget(self, snapshot):
        # Layout qualification must establish the true maximum. This conservative
        # preflight additionally rejects buffers that only fit the initial state.
        size = len(
            json.dumps(snapshot, sort_keys=True, indent=2, allow_nan=False).encode(
                "utf-8"
            )
        )
        if 4 * size + 65536 > self.limit:
            raise RepairError(
                "record budget cannot safely accommodate continuation growth before action"
            )

    def _space(self):
        if shutil.disk_usage(self.root).free < 2 * self.limit:
            raise RepairError(
                "insufficient storage before action; prior boundary preserved"
            )

    def _boundary(self, count, parent, intent, snapshot, terminal, transition=None):
        return {
            "schema_version": "hispa-repair-durable-boundary/v1",
            "binding_hash": canonical_json_hash(self.binding),
            "completed_steps": count,
            "parent_hash": parent,
            "intent_hash": intent,
            "snapshot": snapshot,
            "snapshot_hash": canonical_json_hash(snapshot),
            "transition": transition,
            "transition_hash": None
            if transition is None
            else canonical_json_hash(transition),
            "terminal": terminal,
        }

    def _file_stamps(self):
        stamps = {}
        for path in self.root.iterdir():
            if path.is_symlink() or not path.is_file():
                raise RepairError("unsafe journal entry")
            stat = path.stat()
            stamps[path.name] = (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
                stat.st_nlink,
            )
        return stamps

    def _audit(self, expected_header_hash):
        stamps = self._file_stamps()
        header = _read(self.root / "header.json", self.limit, self.codec)
        fields = {"schema_version", "binding", "record_limit", "initial_snapshot_hash"}
        schema = "hispa-repair-episode-journal/v1"
        if self.codec == ZLIB_CODEC:
            fields.add("record_codec")
            schema = "hispa-repair-episode-journal/v2"
        if (
            type(header) is not dict
            or set(header) != fields
            or header["schema_version"] != schema
            or (self.codec == ZLIB_CODEC and header.get("record_codec") != self.codec)
            or header["binding"] != self.binding
            or header["record_limit"] != self.limit
            or not digest(header["initial_snapshot_hash"])
            or canonical_json_hash(header) != expected_header_hash
        ):
            raise RepairError("journal header or reviewed identity differs")
        self.header_hash = expected_header_hash
        names = {p.name for p in self.root.iterdir()}
        known = {"owner.lock", "header.json", "boundary-000000.json"}
        count = 0
        previous = None
        last = None
        while f"boundary-{count:06d}.json" in names:
            current = _read(
                self.root / f"boundary-{count:06d}.json", self.limit, self.codec
            )
            intent = None
            transition = None
            if count:
                name = f"intent-{count:06d}.json"
                known.add(name)
                intent = _read(self.root / name, self.limit, self.codec)
                if intent != {
                    "schema_version": "hispa-repair-action-intent/v1",
                    "binding_hash": canonical_json_hash(self.binding),
                    "step": count,
                    "parent_hash": previous,
                    "source": intent.get("source"),
                } or intent["source"] not in ("learner", "expert"):
                    raise RepairError("journal intent identity differs")
                transition = current.get("transition")
                if (
                    type(transition) is not dict
                    or transition.get("completed_steps") != count
                    or transition.get("source") != intent["source"]
                    or transition.get("stop_contract_hash")
                    != self.binding["stop_contract_hash"]
                    or transition.get("previous_transition_hash")
                    != ("" if count == 1 else last["transition_hash"])
                ):
                    raise RepairError("journal transition chain differs")
            expected = self._boundary(
                count,
                previous,
                None if intent is None else canonical_json_hash(intent),
                current.get("snapshot"),
                current.get("terminal"),
                transition,
            )
            if (
                current != expected
                or type(current.get("terminal")) is not bool
                or (last is not None and last["terminal"])
            ):
                raise RepairError("journal boundary chain or checksum differs")
            if (
                count == 0
                and current["snapshot_hash"] != header["initial_snapshot_hash"]
            ):
                raise RepairError("initial boundary differs from reviewed header")
            if count == 0 and current["terminal"]:
                raise RepairError("initial boundary cannot be terminal")
            known.add(f"boundary-{count:06d}.json")
            previous = canonical_json_hash(current)
            last = current
            count += 1
            if count > self.horizon + 1:
                raise RepairError("journal exceeds declared horizon")
        if last is None:
            raise RepairError("initial boundary missing")
        unmatched = names - known
        if unmatched:
            raise RepairError(
                "uncertain action or extra journal files; preserve and adjudicate without automatic retry"
            )
        self.count = count - 1
        self.latest = last
        self.latest_hash = previous
        self.known = known
        if self._file_stamps() != stamps:
            raise RepairError("journal files changed during audit")
        self.file_stamps = stamps

    def _live(self):
        if self.closed or self.failed or threading.get_ident() != self.owner:
            raise RepairError("journal is closed, failed or on another thread")
        if self._file_stamps() != self.file_stamps:
            raise RepairError("journal file identity or metadata changed outside owner")
        stat = (self.root / "owner.lock").stat()
        owned = os.fstat(self.lock.fileno())
        if (stat.st_ino, stat.st_dev) != (owned.st_ino, owned.st_dev):
            raise RepairError("journal lock file changed outside owner")
        if (
            canonical_json_hash(
                _read(self.root / "header.json", self.limit, self.codec)
            )
            != self.header_hash
        ):
            raise RepairError("journal header changed outside owner")
        if {p.name for p in self.root.iterdir()} != self.known or canonical_json_hash(
            _read(self.root / f"boundary-{self.count:06d}.json", self.limit, self.codec)
        ) != self.latest_hash:
            raise RepairError("journal history changed outside owner")
        if (
            self.runner.state.completed_steps != self.count
            or self.runner.state.terminal != self.latest["terminal"]
            or self.runner.state.last_transition_hash
            != (self.latest["transition_hash"] or "")
            or canonical_json_hash(self.runner.snapshot())
            != self.latest["snapshot_hash"]
        ):
            raise RepairError(
                "runner differs from durable boundary; rewind is prohibited"
            )

    def step(self, source):
        if type(source) is not str or source not in ("learner", "expert"):
            raise RepairError("explicit action source required")
        try:
            self._live()
        except BaseException:
            self.failed = True
            self.runner._poison()
            raise
        if self.latest["terminal"]:
            raise RepairError("finalized episode cannot execute")
        self._record_budget(self.latest["snapshot"])
        self._space()
        count = self.count + 1
        intent = {
            "schema_version": "hispa-repair-action-intent/v1",
            "binding_hash": canonical_json_hash(self.binding),
            "step": count,
            "parent_hash": self.latest_hash,
            "source": source,
        }
        try:
            if self.resources is not None:
                self.resources.sample("before_motion", completed_steps=self.count)
            self._publish(f"intent-{count:06d}.json", intent)
            transition = self.runner.step(source)
            snapshot = self.runner.snapshot()
            boundary = self._boundary(
                count,
                self.latest_hash,
                canonical_json_hash(intent),
                snapshot,
                self.runner.state.terminal,
                transition,
            )
            self._publish(f"boundary-{count:06d}.json", boundary)
        except BaseException:
            self.failed = True
            self.runner._poison()
            raise
        self.count = count
        self.latest = boundary
        self.latest_hash = canonical_json_hash(boundary)
        self.known.update((f"intent-{count:06d}.json", f"boundary-{count:06d}.json"))
        self.file_stamps = self._file_stamps()
        try:
            if self.resources is not None:
                self.resources.sample("after_motion", completed_steps=self.count)
        except BaseException:
            self.failed = True
            self.runner._poison()
            raise
        return transition

    def verify(self):
        """Audit the complete chain before custody; this grants no next stage."""
        try:
            self._live()
            tip = self.latest_hash
            self._audit(self.header_hash)
            if self.latest_hash != tip:
                self.failed = True
                self.runner._poison()
                raise RepairError("journal tip changed during custody audit")
            return {
                "decision": "EPISODE_JOURNAL_CHAIN_VERIFIED",
                "header_hash": self.header_hash,
                "boundary_hash": tip,
                "completed_steps": self.count,
                "terminal": self.latest["terminal"],
                "scientific_evidence": False,
                "successor_authorized": False,
            }
        except BaseException:
            self.failed = True
            self.runner._poison()
            raise

    def close(self):
        if self.closed:
            return
        if threading.get_ident() != self.owner:
            raise RepairError("journal close requires owner thread")
        if self.lock is not None:
            self.lock.close()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def lock_file(handle, *, initialize=False):
    """Nonblocking cooperative ownership of an existing private file handle."""
    if handle.seek(0, 2) == 0:
        if not initialize:
            raise RepairError("existing ownership file is empty; preserve it")
        handle.write(b"0")
        handle.flush()
        os.fsync(handle.fileno())
    handle.seek(0)
    if handle.read() != b"0":
        raise RepairError("ownership file bytes differ; preserve them")
    handle.seek(0)
    if os.name == "nt":
        import msvcrt

        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def audit_closed_episode(
    root,
    *,
    repository,
    binding,
    contract,
    record_limit,
    expected_header_hash,
    expected_boundary_hash,
    record_codec=JSON_CODEC,
):
    """Read-only completed journal audit; no receiver, action or authorization.

    Externally verified header/tip protect the full chain. The cooperative lock
    excludes a concurrent writer on this directory, not copies or other sessions.
    Full snapshots are audited one at a time; only transitions are returned.
    """
    from hispa.repair.runner import StopContract

    if (
        type(contract) is not StopContract
        or type(record_limit) is not int
        or not 1024 <= record_limit <= MAX_RECORD_BYTES
    ):
        raise RepairError("explicit closed-journal stop/record budget required")
    if not digest(expected_header_hash) or not digest(expected_boundary_hash):
        raise RepairError("externally verified closed-journal header/tip required")
    value = object.__new__(JournalledEpisode)
    value.codec = validate_codec(record_codec)
    value.binding = _binding(binding)
    if value.binding["stop_contract_hash"] != contract.hash:
        raise RepairError("closed-journal stop contract differs")
    value.root = private_root(Path(root), Path(repository))
    value.limit, value.horizon = record_limit, contract.horizon
    if (
        not value.root.is_dir()
        or value.root.is_symlink()
        or (value.root / "owner.lock").is_symlink()
    ):
        raise RepairError("closed journal directory or owner is unsafe")
    with (value.root / "owner.lock").open("r+b") as handle:
        try:
            lock_file(handle)
        except BaseException as exc:
            raise RepairError("closed journal is owned or lock unavailable") from exc
        value._audit(expected_header_hash)
        if not value.latest["terminal"] or value.latest_hash != expected_boundary_hash:
            raise RepairError("completed journal terminal/tip differs")
        initial = _read(value.root / "boundary-000000.json", record_limit, value.codec)
        records, recurrent_records = [], []
        for index in range(1, value.count + 1):
            boundary = _read(
                value.root / f"boundary-{index:06d}.json", record_limit, value.codec
            )
            records.append(boundary["transition"])
            recurrent_records.append(boundary["snapshot"]["recurrent"])
        if value._file_stamps() != value.file_stamps:
            raise RepairError("completed journal changed during read")
        return {
            "header_hash": value.header_hash,
            "boundary_hash": value.latest_hash,
            "initial_snapshot_hash": initial["snapshot_hash"],
            "reset_hash": canonical_json_hash(initial["snapshot"]["cache"]),
            "initial_oracle": initial["snapshot"]["oracle"],
            "initial_recurrent": initial["snapshot"]["recurrent"],
            "recurrent_records": recurrent_records,
            "records": records,
            "completed_steps": value.count,
            "terminal": True,
            "scientific_evidence": False,
            "successor_authorized": False,
        }

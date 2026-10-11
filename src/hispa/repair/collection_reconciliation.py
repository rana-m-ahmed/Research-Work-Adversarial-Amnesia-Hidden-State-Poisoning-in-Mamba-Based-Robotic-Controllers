"""Credential-separated collection replay witness from authenticated public Git.

This is transport reconciliation, not scientific approval. Only the qualified
CPU supervisor may publish a witness after completed release and fresh remote
full journal/result audit. Workers receive no Kaggle provider or credential.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
import threading

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError, digest
from hispa.repair.record_codec import JSON_CODEC, decode_record
from hispa.repair.reservations import RemoteReservations

SCHEMA = "hispa-repair-collection-reconciliation/v1"
LIMIT = 2 * 1024 * 1024


def prepare_reconciliation(*, release, release_states, **audit_arguments):
    """Freshly restore the complete retired prefix before constructing metadata.

    This function does not delete, upload, push, or authorize execution. A pending
    release cannot be promoted merely because its original directory is absent.
    """
    from hispa.repair.collection_delivery import audit_remote_collection, delivery_plan
    from hispa.repair.artifacts import private_root
    from hispa.repair.record_codec import read_record
    from hispa.repair.journal_release import JournalRelease

    plan = deepcopy(audit_arguments["plan"])
    plan_hash = audit_arguments["expected_plan_hash"]
    root = private_root(Path(audit_arguments["root"]), audit_arguments["repository"])
    providers, catalogs = audit_arguments["providers"], audit_arguments["catalogs"]
    if (
        type(release) is not JournalRelease
        or not {
            "owner",
            "active",
            "record",
            "admission_hash",
            "git",
            "audited_head",
            "repository",
        }.issubset(vars(release))
        or release.owner is not threading.current_thread()
        or release.active
        or canonical_json_hash(release.record) != release.admission_hash
        or release.repository != Path(audit_arguments["repository"]).resolve()
        or any(
            plan["binding"][k] != release.record.get(k)
            for k in ("study_id", "protocol_hash", "source_commit", "runtime_hash")
        )
    ):
        raise RepairError(
            "authenticated filesystem release admission required for reconciliation"
        )
    JournalRelease._source_unchanged(release.git, release.audited_head)
    if (
        type(release_states) is not dict
        or not release_states
        or set(release_states) != set(providers)
    ):
        raise RepairError(
            "release state coverage differs from completed collection prefix"
        )
    rows, anchors = [], []
    for index in range(len(release_states)):
        state = private_root(Path(release_states[index]), audit_arguments["repository"])
        original = root / f"episode-{index:04d}"
        if (
            original.exists()
            or original.is_symlink()
            or (state / "retired-original").exists()
            or (state / "retired-original").is_symlink()
        ):
            raise RepairError("retirement incomplete; preserve original or quarantine")
        values = []
        for name in ("release-intent.json", "release-result.json"):
            path = state / name
            if path.is_symlink() or not path.is_file():
                raise RepairError("completed durable release proof required")
            values.append(read_record(path, limit=LIMIT, codec=JSON_CODEC))
            anchors.append((path, path.read_bytes()))
        intent, completed = values
        result = read_record(
            root / f"result-{index:04d}.json",
            limit=plan["record_limit"],
            codec=JSON_CODEC,
        )
        projected = delivery_plan(plan, index, result, expected_plan_hash=plan_hash)
        provider = providers[index]
        if (
            type(intent) is not dict
            or set(intent)
            != {
                "schema_version",
                "admission_hash",
                "collection_delivery_plan_hash",
                "lineage_id",
                "catalog",
                "original",
                "directory_identity",
                "inventory_hash",
                "scientific_evidence",
                "successor_authorized",
            }
            or intent["schema_version"] != "hispa-repair-journal-release-intent/v1"
            or intent["collection_delivery_plan_hash"] != canonical_json_hash(projected)
            or intent["lineage_id"] != plan["attempts"][index]["lineage_id"]
            or intent["catalog"] != catalogs[index]
            or intent["original"] != str(original)
            or intent["admission_hash"] != release.admission_hash
            or not digest(intent["inventory_hash"])
            or type(intent["directory_identity"]) is not list
            or len(intent["directory_identity"]) != 2
            or any(type(v) is not int or v < 0 for v in intent["directory_identity"])
            or intent["scientific_evidence"] is not False
            or intent["successor_authorized"] is not False
            or type(completed) is not dict
            or set(completed)
            != {
                "decision",
                "release_intent_hash",
                "original_journal_released",
                "scientific_evidence",
                "successor_authorized",
            }
            or completed["decision"] != "ORIGINAL_JOURNAL_RELEASED"
            or completed["release_intent_hash"] != canonical_json_hash(intent)
            or completed["original_journal_released"] is not True
            or completed["scientific_evidence"] is not False
            or completed["successor_authorized"] is not False
            or provider.collection_root != root
        ):
            raise RepairError("collection release proof or immutable identity differs")
        bundle, _ = provider._public(projected["episodes"][0], catalogs[index])
        if canonical_json_hash(bundle["manifest"]["files"]) != intent["inventory_hash"]:
            raise RepairError("release inventory differs from authenticated custody")
        rows.append(
            dict(
                index=index,
                lineage_id=intent["lineage_id"],
                episode_hash=result["episode_hash"],
                episode_result_hash=canonical_json_hash(result),
                delivery_plan_hash=canonical_json_hash(projected),
                catalog=deepcopy(catalogs[index]),
                release_result_hash=canonical_json_hash(completed),
                release_intent_hash=canonical_json_hash(intent),
                filesystem_admission_hash=intent["admission_hash"],
            )
        )
    checked = audit_remote_collection(**audit_arguments)
    JournalRelease._source_unchanged(release.git, release.audited_head)
    if checked["completed_attempts"] != len(rows):
        raise RepairError("retired prefix does not cover completed collection")
    for path, raw in anchors:
        if path.is_symlink() or not path.is_file() or path.read_bytes() != raw:
            raise RepairError("release proof changed during fresh remote audit")
    for index in range(len(rows)):
        original = root / f"episode-{index:04d}"
        state = Path(release_states[index])
        if (
            original.exists()
            or original.is_symlink()
            or (state / "retired-original").exists()
            or (state / "retired-original").is_symlink()
        ):
            raise RepairError("retirement coverage changed during remote audit")
    record = dict(
        schema_version=SCHEMA,
        binding=deepcopy(plan["binding"]),
        collection_plan_hash=plan_hash,
        ledger_hash=checked["ledger_hash"],
        retired=rows,
        scientific_evidence=False,
        successor_authorized=False,
    )
    validate_reconciliation(
        record, plan=plan, expected_hash=canonical_json_hash(record)
    )
    return record


def reconciliation_path(study_id, plan_hash, ledger_hash):
    if (
        type(study_id) is not str
        or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", study_id) is None
        or not digest(plan_hash)
        or not digest(ledger_hash)
    ):
        raise RepairError("unsafe collection reconciliation identity")
    return f"governance/repair/{study_id}/collection-reconciliations/{plan_hash}/{ledger_hash}.json"


def validate_reconciliation(record, *, plan, expected_hash):
    from hispa.repair.collection import validate_plan

    plan_hash = canonical_json_hash(plan)
    validate_plan(plan, expected_hash=plan_hash)
    if (
        type(record) is not dict
        or set(record)
        != {
            "schema_version",
            "binding",
            "collection_plan_hash",
            "ledger_hash",
            "retired",
            "scientific_evidence",
            "successor_authorized",
        }
        or not digest(expected_hash)
        or canonical_json_hash(record) != expected_hash
        or record["schema_version"] != SCHEMA
        or record["binding"] != plan["binding"]
        or record["collection_plan_hash"] != plan_hash
        or not digest(record["ledger_hash"])
        or type(record["retired"]) is not list
        or not 1 <= len(record["retired"]) <= len(plan["attempts"])
        or record["scientific_evidence"] is not False
        or record["successor_authorized"] is not False
    ):
        raise RepairError("collection reconciliation contract or identity differs")
    for index, row in enumerate(record["retired"]):
        if (
            type(row) is not dict
            or set(row)
            != {
                "index",
                "lineage_id",
                "episode_hash",
                "episode_result_hash",
                "delivery_plan_hash",
                "catalog",
                "release_result_hash",
                "release_intent_hash",
                "filesystem_admission_hash",
            }
            or type(row["index"]) is not int
            or row["index"] != index
            or row["lineage_id"] != plan["attempts"][index]["lineage_id"]
            or any(not digest(row[k]) for k in row if k not in {"index", "catalog"})
            or type(row["catalog"]) is not dict
            or set(row["catalog"])
            != {
                "lineage_id",
                "bundle_receipt_hash",
                "remote_receipt_hash",
                "evidence_commit",
            }
            or row["catalog"]["lineage_id"] != row["lineage_id"]
            or any(
                not digest(row["catalog"][k], 40 if k == "evidence_commit" else 64)
                for k in row["catalog"]
            )
        ):
            raise RepairError("collection retired prefix is incomplete or substituted")
    if record["retired"][-1]["episode_result_hash"] != record["ledger_hash"]:
        raise RepairError("collection reconciliation tip differs from retired prefix")


def publish_reconciliation(
    *, release, release_states, state, expected_head, **audit_arguments
):
    """Publish one freshly checked public witness; uncertainty permits reads only."""
    import json
    import os
    import tempfile
    from hispa.repair.artifacts import private_root, write_once
    from hispa.repair.journal import _flush_directory
    from hispa.repair.record_codec import read_record

    record = prepare_reconciliation(
        release=release, release_states=release_states, **audit_arguments
    )
    record_hash = canonical_json_hash(record)
    provider = audit_arguments["providers"][0]
    git = provider.git
    state = private_root(Path(state), audit_arguments["repository"])
    state.mkdir(parents=True, exist_ok=True)
    path = reconciliation_path(
        record["binding"]["study_id"],
        record["collection_plan_hash"],
        record["ledger_hash"],
    )
    raw = (
        json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    if len(raw) > LIMIT:
        raise RepairError("reconciliation exceeds public metadata budget")
    head = git._head()
    pending = state / "reconciliation-publication-intent.json"
    existing = git._read(head, path)
    if pending.exists():
        if pending.is_symlink() or not pending.is_file():
            raise RepairError("unsafe reconciliation publication intent")
        intent = read_record(pending, limit=LIMIT, codec=JSON_CODEC)
        if (
            type(intent) is not dict
            or set(intent)
            != {
                "schema_version",
                "record_hash",
                "path",
                "parent_commit",
                "publication_commit",
            }
            or intent["schema_version"]
            != "hispa-repair-reconciliation-publication-intent/v1"
            or intent["record_hash"] != record_hash
            or intent["path"] != path
            or not digest(intent["parent_commit"], 40)
            or not digest(intent["publication_commit"], 40)
        ):
            raise RepairError("reconciliation publication recovery identity differs")
        commit = intent["publication_commit"]
        if (
            existing != raw
            or git._read(commit, path) != raw
            or git._git("merge-base", commit, head) != commit
        ):
            raise RepairError(
                "reconciliation publication pending; automatic repeat push prohibited"
            )
        return dict(
            record_hash=record_hash,
            ledger_hash=record["ledger_hash"],
            evidence_commit=commit,
            scientific_evidence=False,
            successor_authorized=False,
        )
    if existing is not None or git._git(
        "log", "--full-history", "-1", "--format=%H", head, "--", path
    ):
        raise RepairError("reconciliation path already consumed; preserve provenance")
    if (
        not digest(expected_head, 40)
        or expected_head != head
        or git._git("rev-parse", "HEAD") != head
        or git._git("branch", "--show-current") != "main"
        or git._git("status", "--porcelain")
        or git._git("rev-parse", "--is-shallow-repository") != "false"
        or git._git("merge-base", record["binding"]["source_commit"], head)
        != record["binding"]["source_commit"]
    ):
        raise RepairError(
            "reconciliation publication requires authenticated clean current main"
        )
    with tempfile.TemporaryDirectory(prefix="hispa-reconciliation-index-") as temporary:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temporary) / "index"))
        git._git("read-tree", head, env=env)
        blob = git._git("hash-object", "-w", "--stdin", raw=raw)
        git._git("update-index", "--add", "--cacheinfo", "100644", blob, path, env=env)
        tree = git._git("write-tree", env=env)
        commit = git._git(
            "commit-tree",
            tree,
            "-p",
            head,
            raw=b"Publish verified collection retirement reconciliation\n\nCo-Authored-By: Codex <codex@openai.com>\n",
        )
    write_once(
        pending,
        dict(
            schema_version="hispa-repair-reconciliation-publication-intent/v1",
            record_hash=record_hash,
            path=path,
            parent_commit=head,
            publication_commit=commit,
        ),
    )
    _flush_directory(state)
    try:
        git.network_git(["push", "origin", f"{commit}:refs/heads/main"])
    except Exception:
        raise RepairError(
            "reconciliation push uncertain; preserve intent and recover read-only"
        ) from None
    remote = git._head()
    if (
        git._read(remote, path) != raw
        or git._git("merge-base", commit, remote) != commit
    ):
        raise RepairError("reconciliation push unverified; preserve intent")
    return dict(
        record_hash=record_hash,
        ledger_hash=record["ledger_hash"],
        evidence_commit=commit,
        scientific_evidence=False,
        successor_authorized=False,
    )


class CollectionReconciliation:
    """Public read-only worker witness; no transport or science capability."""

    def __init__(
        self, *, repository, plan, expected_record_hash, ledger_hash, network_git
    ):
        self.repository = Path(repository).resolve()
        self.plan = deepcopy(plan)
        self.plan_hash = canonical_json_hash(plan)
        self.record_hash = expected_record_hash
        self.owner = threading.current_thread()
        self.git = RemoteReservations(self.repository, network_git)
        before = self._source()
        head = self.git._head()
        if self._source() != before:
            raise RepairError("collection source changed during reconciliation")
        path = reconciliation_path(
            plan["binding"]["study_id"], self.plan_hash, ledger_hash
        )
        if not self.git._git("ls-tree", head, "--", path).startswith("100644 blob "):
            raise RepairError("tracked public collection reconciliation required")
        size = self.git._git("cat-file", "-s", f"{head}:{path}")
        if not size.isdigit() or not 1 <= int(size) <= LIMIT:
            raise RepairError("collection reconciliation exceeds metadata bound")
        raw = self.git._read(head, path)
        record = decode_record(raw, limit=LIMIT, codec=JSON_CODEC)
        validate_reconciliation(record, plan=plan, expected_hash=expected_record_hash)
        if record["ledger_hash"] != ledger_hash:
            raise RepairError("collection reconciliation path and tip differ")
        source = plan["binding"]["source_commit"]
        if (
            not digest(source, 40)
            or self.git._git("merge-base", source, head) != source
        ):
            raise RepairError(
                "collection reconciliation does not descend from execution source"
            )
        first = self.git._git(
            "log", "--reverse", "--format=%H", head, "--", path
        ).splitlines()
        if not first or any(
            self.git._read(revision, path) != raw for revision in first
        ):
            raise RepairError("collection reconciliation was changed after publication")
        # Each referenced custody record must predate the reconciliation witness.
        for row in record["retired"]:
            commit = row["catalog"]["evidence_commit"]
            if self.git._git("merge-base", commit, first[0]) != commit:
                raise RepairError("reconciliation precedes referenced custody evidence")
        if self._source() != before:
            raise RepairError("collection source changed during reconciliation")
        self.record = record
        self.source_baseline = before

    def _source(self):
        status = self.git._git("status", "--porcelain")
        branch = self.git._git("branch", "--show-current")
        if status or branch != "main":
            raise RepairError("collection reconciliation requires unchanged clean main")
        return self.git._git("rev-parse", "HEAD"), branch

    def guard(self, plan_hash):
        if (
            threading.current_thread() is not self.owner
            or self.plan_hash != plan_hash
            or canonical_json_hash(self.plan) != self.plan_hash
            or canonical_json_hash(self.record) != self.record_hash
            or self._source() != self.source_baseline
        ):
            raise RepairError("collection reconciliation ownership or source changed")

    def retired_episode(self, index, result):
        from hispa.repair.collection_delivery import delivery_plan

        CollectionReconciliation.guard(self, self.plan_hash)
        if type(index) is not int or not 0 <= index < len(self.record["retired"]):
            return None
        row = self.record["retired"][index]
        projected = delivery_plan(
            self.plan, index, result, expected_plan_hash=self.plan_hash
        )
        if (
            canonical_json_hash(result) != row["episode_result_hash"]
            or result["episode_hash"] != row["episode_hash"]
            or canonical_json_hash(projected) != row["delivery_plan_hash"]
        ):
            raise RepairError(
                "collection result differs from authenticated retirement audit"
            )
        return deepcopy(result["episode"])

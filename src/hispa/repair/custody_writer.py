"""Durable closed-episode delivery supervisor; no motion or gate authority.

Intent files precede external writes. Recovery never repeats a Dataset create or
Git push. Interrupted writes remain visible; originals are retained by default.
"""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import threading

from hispa.artifacts.records import canonical_json_hash
from hispa.kaggle.storage import (
    create_once_and_verify,
    inventory,
    private_dataset_handle,
    validate_dataset_receipt,
)
from hispa.repair.artifacts import private_root, write_once
from hispa.repair.closed_bundle import (
    pack_closed_episode,
    validate_closed_bundle_receipt,
)
from hispa.repair.custody_provider import RemoteEpisodeProvider, custody_path
from hispa.repair.journal import _flush_directory, audit_closed_episode
from hispa.repair.protocol import RepairError, digest
from hispa.repair.record_codec import JSON_CODEC, read_record
from hispa.repair.resources import ResourceRecorder
from hispa.repair.journal_release import JournalRelease


class ClosedEpisodeCustodian:
    """Own the pack/upload/publication barriers in one qualified supervisor.

    The transport callable must perform actual private version-one byte
    verification; injection supports tests and separately qualified transports.
    This object is never supplied to scientific workers. It retains journals by default. Explicit retirement requires the separately
    admitted filesystem capability and a fresh remote restoration audit.
    """

    def __init__(
        self,
        *,
        provider: RemoteEpisodeProvider,
        transport=create_once_and_verify,
        resources=None,
        release=None,
    ):
        if resources is not None and type(resources) is not ResourceRecorder:
            raise RepairError("explicit resource recorder required")
        if release is not None and type(release) is not JournalRelease:
            raise RepairError("explicit admitted journal release capability required")
        self.release = release
        self.provider = provider
        self.transport = transport
        self.resources = resources
        self.owner_thread = threading.current_thread()
        self.active = False

    @staticmethod
    def _read(path):
        if path.is_symlink() or not path.is_file():
            raise RepairError("custody state must be a regular private file")
        return read_record(path, limit=2 * 1024 * 1024, codec=JSON_CODEC)

    @staticmethod
    def _persist(path, value):
        write_once(path, value)
        _flush_directory(path.parent)

    def _sample(self, phase, count):
        if self.resources is not None:
            self.resources.sample(phase, completed_steps=count)

    def _catalog(self, entry, record, commit):
        return {
            "lineage_id": entry["lineage_id"],
            "bundle_receipt_hash": canonical_json_hash(record["bundle_receipt"]),
            "remote_receipt_hash": canonical_json_hash(record["dataset_receipt"]),
            "evidence_commit": commit,
        }

    def _publish(self, entry, record, state, expected_head):
        p = self.provider
        g = p.git
        path = custody_path(p.plan["binding"]["study_id"], entry["lineage_id"])
        raw = (
            json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode()
        if len(raw) > 2 * 1024 * 1024:
            raise RepairError("public custody exceeds metadata budget")
        head = g._head()
        existing = g._read(head, path)
        intent_path = state / "publication-intent.json"
        if existing is not None:
            if existing != raw:
                raise RepairError("public custody collision; retain original journal")
            evidence = head
            if intent_path.exists():
                intent = self._read(intent_path)
                if (
                    intent.get("record_hash") != canonical_json_hash(record)
                    or intent.get("path") != path
                    or not digest(intent.get("publication_commit"), 40)
                ):
                    raise RepairError("publication recovery identity differs")
                evidence = intent["publication_commit"]
            catalog = self._catalog(entry, record, evidence)
            p._public(entry, catalog)
            return catalog
        if intent_path.exists():
            # Even interruption before push consumes this attempt. Only a
            # separately reviewed repair can resolve absent remote evidence.
            intent = self._read(intent_path)
            if intent.get("record_hash") != canonical_json_hash(record):
                raise RepairError("publication recovery identity differs")
            raise RepairError(
                "publication pending; read-only recovery cannot repeat push"
            )
        if (
            not digest(expected_head, 40)
            or head != expected_head
            or g._git("rev-parse", "HEAD") != head
            or g._git("symbolic-ref", "--short", "HEAD") != "main"
            or g._git("status", "--porcelain")
            or g._git("rev-parse", "--is-shallow-repository") != "false"
        ):
            raise RepairError("publication requires authenticated current clean main")
        source = p.plan["binding"]["source_commit"]
        if g._git("merge-base", source, head) != source:
            raise RepairError("execution source is not an ancestor of public main")
        if g._git("log", "--full-history", "-1", "--format=%H", head, "--", path):
            raise RepairError("removed custody path cannot be republished")
        with tempfile.TemporaryDirectory(prefix="hispa-custody-index-") as temp:
            env = os.environ.copy()
            env["GIT_INDEX_FILE"] = str(Path(temp) / "index")
            g._git("read-tree", head, env=env)
            blob = g._git("hash-object", "-w", "--stdin", raw=raw)
            g._git(
                "update-index", "--add", "--cacheinfo", "100644", blob, path, env=env
            )
            tree = g._git("write-tree", env=env)
            commit = g._git(
                "commit-tree",
                tree,
                "-p",
                head,
                raw=b"Publish verified closed-episode custody\n\nCo-Authored-By: Codex <codex@openai.com>\n",
            )
        self._persist(
            intent_path,
            {
                "schema_version": "hispa-repair-custody-publication-intent/v1",
                "record_hash": canonical_json_hash(record),
                "path": path,
                "parent_commit": head,
                "publication_commit": commit,
                "scientific_evidence": False,
                "successor_authorized": False,
            },
        )
        try:
            g.network_git(["push", "origin", f"{commit}:refs/heads/main"])
        except Exception:
            raise RepairError(
                "custody push uncertain; retain journal and recover read-only"
            ) from None
        catalog = self._catalog(entry, record, commit)
        p._public(entry, catalog)
        return catalog

    def deliver(
        self,
        entry,
        *,
        original,
        state,
        owner,
        stage,
        run_id,
        expected_head,
        release_original=False,
    ):
        """Verify closure, create once, commit once; optionally release admitted originals.

        A new supervisor can recover the SAME state directory and identity. An
        existing transfer intent permits read-only remote verification only.
        """
        p = self.provider
        if type(release_original) is not bool or (
            release_original and self.release is None
        ):
            raise RepairError(
                "original release requires independently admitted capability"
            )
        if release_original and type(p) is not RemoteEpisodeProvider:
            JournalRelease.preflight_collection(self.release, provider=p, original=original, state=state)
        if (
            threading.current_thread() is not self.owner_thread
            or threading.current_thread() is not p._owner_thread
            or self.active
            or p.active
            or p.poisoned
            or canonical_json_hash(p.plan) != p.plan_hash
            or type(entry) is not dict
            or entry not in p.plan["episodes"]
        ):
            raise RepairError("custody supervisor ownership or plan differs")
        entry = deepcopy(entry)
        original = private_root(Path(original), p.repository)
        requested_state = Path(state)
        if any(v.is_symlink() for v in (requested_state, *requested_state.parents)):
            raise RepairError("persistent custody state cannot traverse symlinks")
        state = private_root(requested_state, p.repository)
        if not state.parent.is_dir():
            raise RepairError(
                "persistent custody state requires an existing qualified parent"
            )
        if state == original or original in state.parents or state in original.parents:
            raise RepairError("separate persistent custody state required")
        handle = private_dataset_handle(owner, stage, run_id)
        contract, binding = p._episode_contract(entry)
        if self.resources is not None:
            r = self.resources
            if r.binding != {
                "source_commit": p.plan["binding"]["source_commit"],
                "runtime_hash": p.plan["binding"]["runtime_hash"],
                "profile_hash": p.plan["profile_hash"],
                "plan_hash": p.plan_hash,
            } or any(r.workspace not in value.parents for value in (original, state)):
                raise RepairError(
                    "resource recorder does not cover exact custody identity and workspace"
                )
        self.active = True
        try:
            # Authenticate source and a clean publication base before first
            # private pack/upload. Recovery may read a later remote main.
            head = p.git._head()
            source = p.plan["binding"]["source_commit"]
            if (
                not digest(source, 40)
                or p.git._git("merge-base", source, head) != source
            ):
                raise RepairError("execution source is not an ancestor of public main")
            if not (state / "transfer-intent.json").exists() and (
                not digest(expected_head, 40)
                or head != expected_head
                or p.git._git("rev-parse", "HEAD") != head
                or p.git._git("symbolic-ref", "--short", "HEAD") != "main"
                or p.git._git("status", "--porcelain")
                or p.git._git("rev-parse", "--is-shallow-repository") != "false"
            ):
                raise RepairError(
                    "custody preparation requires authenticated current clean main"
                )
            state.mkdir(exist_ok=True)
            _flush_directory(state)
            _flush_directory(state.parent)
            audit = audit_closed_episode(
                original,
                repository=p.repository,
                binding=binding,
                contract=contract,
                record_limit=p.plan["record_limit"],
                record_codec=p.plan.get("record_codec", JSON_CODEC),
                expected_header_hash=entry["header_hash"],
                expected_boundary_hash=entry["boundary_hash"],
            )
            self._sample("closed_journal", audit["completed_steps"])
            payload = state / "payload"
            receipt_path = state / "bundle-receipt.json"
            if not receipt_path.exists():
                # A partial pack is preserved and cannot silently be replaced.
                br = pack_closed_episode(
                    original,
                    payload / "closed-journal.bin",
                    repository=p.repository,
                    binding=binding,
                    contract=contract,
                    record_limit=p.plan["record_limit"],
                    record_codec=p.plan.get("record_codec", JSON_CODEC),
                    expected_header_hash=entry["header_hash"],
                    expected_boundary_hash=entry["boundary_hash"],
                    episode_byte_budget=p.budget,
                )
                self._persist(receipt_path, br)
            br = self._read(receipt_path)
            validate_closed_bundle_receipt(
                br,
                expected_receipt_hash=canonical_json_hash(br),
                binding=binding,
                contract=contract,
                record_limit=p.plan["record_limit"],
                record_codec=p.plan.get("record_codec", JSON_CODEC),
                expected_header_hash=entry["header_hash"],
                expected_boundary_hash=entry["boundary_hash"],
                episode_byte_budget=p.budget,
            )
            expected_inventory = {
                "closed-journal.bin": {
                    "sha256": br["bundle_sha256"],
                    "size_bytes": br["bundle_size_bytes"],
                }
            }
            if inventory(payload) != expected_inventory:
                raise RepairError("custody payload changed; no external write")
            if (
                audit["completed_steps"] != br["manifest"]["completed_steps"]
                or inventory(original) != br["manifest"]["files"]
            ):
                raise RepairError(
                    "original journal differs from preserved closed bundle"
                )
            self._sample("bundle_ready", audit["completed_steps"])
            transfer_intent = {
                "schema_version": (
                    "hispa-repair-custody-transfer-intent/v1"
                    if p._record_contract()[1] == "assessment_plan_hash"
                    else "hispa-repair-collection-custody-transfer-intent/v1"
                ),
                p._record_contract()[1]: p.plan_hash,
                "lineage_id": entry["lineage_id"],
                "bundle_receipt_hash": canonical_json_hash(br),
                "dataset_handle": handle,
                "stage": stage,
                "run_id": run_id,
                "scientific_evidence": False,
                "successor_authorized": False,
            }
            intent_path = state / "transfer-intent.json"
            fresh = not intent_path.exists()
            if fresh:
                self._persist(intent_path, transfer_intent)
            elif self._read(intent_path) != transfer_intent:
                raise RepairError(
                    "transfer recovery identity differs; no remote access"
                )
            dr = validate_dataset_receipt(
                self.transport(
                    payload,
                    stage=stage,
                    run_id=run_id,
                    owner=owner,
                    allow_create=fresh,
                )
            )
            if (
                type(dr["dataset_version"]) is not int
                or dr["dataset_handle"] != handle
                or dr["stage"] != stage
                or dr["run_id"] != run_id
                or dr["dataset_inventory"] != expected_inventory
            ):
                raise RepairError("transport did not verify exact immutable bundle")
            p._ready(handle)
            remote_path = state / "dataset-receipt.json"
            if not remote_path.exists():
                self._persist(remote_path, dr)
            dr = validate_dataset_receipt(self._read(remote_path))
            if (
                type(dr["dataset_version"]) is not int
                or dr["dataset_handle"] != handle
                or dr["stage"] != stage
                or dr["run_id"] != run_id
                or dr["dataset_inventory"] != expected_inventory
            ):
                raise RepairError(
                    "preserved Dataset receipt differs from verified transfer"
                )
            self._sample("remote_verified", audit["completed_steps"])
            schema, plan_field = p._record_contract()
            record = {
                "schema_version": schema,
                plan_field: p.plan_hash,
                "lineage_id": entry["lineage_id"],
                "bundle_receipt": br,
                "dataset_receipt": dr,
                "scientific_evidence": False,
                "successor_authorized": False,
            }
            catalog = self._publish(entry, record, state, expected_head)
            self._sample("public_receipt_verified", audit["completed_steps"])
            result = {
                "decision": "CLOSED_EPISODE_CUSTODY_PUBLICATION_VERIFIED",
                "catalog_entry": catalog,
                "original_journal_released": False,
                "scientific_evidence": False,
                "successor_authorized": False,
            }
            outcome = state / "publication-result.json"
            if not outcome.exists():
                self._persist(outcome, result)
            if release_original:
                released = JournalRelease.release(
                    self.release,
                    provider=p,
                    entry=entry,
                    catalog=catalog,
                    original=original,
                    state=state,
                )
                self._sample("after_release", audit["completed_steps"])
                return result | {
                    "original_journal_released": True,
                    "release_result": released,
                }
            return result
        finally:
            self.active = False

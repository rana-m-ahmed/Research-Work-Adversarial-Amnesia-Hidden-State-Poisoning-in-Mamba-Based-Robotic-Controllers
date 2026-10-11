"""Authenticated read-only closed-episode delivery; never a scientific approval.

The transport supervisor owns this object and its credentials. Scientific workers
must not receive it. Production resource admission and filesystem qualification
are prerequisites, not established by this component's receipt checks.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import re
import shutil
import tempfile
import threading
from pathlib import Path

from hispa.artifacts.records import canonical_json_hash
from hispa.kaggle.storage import (
    _download_exact_version,
    _READY,
    dataset_status,
    inventory,
    validate_dataset_receipt,
)
from hispa.repair.artifacts import private_root
from hispa.repair.closed_bundle import (
    _budget,
    restore_closed_episode,
    validate_closed_bundle_receipt,
)
from hispa.repair.protocol import RepairError, digest
from hispa.repair.record_codec import JSON_CODEC
from hispa.repair.reservations import RemoteReservations
from hispa.repair.runner import StopContract

SCHEMA = "hispa-repair-closed-episode-custody/v1"


def custody_path(study_id, lineage_id):
    if (
        type(study_id) is not str
        or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", study_id) is None
        or not digest(lineage_id)
    ):
        raise RepairError("unsafe closed custody identity")
    return f"governance/repair/{study_id}/closed-episodes/{lineage_id}.json"


class RemoteEpisodeProvider:
    """Fetch/read only; original journal and remote payload are never removed.

    network_git authenticates configured origin/main and redacts credentials.
    downloader defaults to the pinned transport. Injection is for qualified
    transports/testing only, not admission of arbitrary callbacks. No uploads,
    execution, retries or authorization transitions occur here.
    """

    def __init__(
        self,
        *,
        repository,
        workspace,
        plan,
        expected_plan_hash,
        episode_byte_budget,
        network_git,
        downloader=_download_exact_version,
        status_loader=dataset_status,
    ):
        _budget(episode_byte_budget)
        self.plan = deepcopy(plan)
        if (
            not digest(expected_plan_hash)
            or canonical_json_hash(self.plan) != expected_plan_hash
        ):
            raise RepairError("provider assessment plan differs")
        self.plan_hash = expected_plan_hash
        self.repository = Path(repository).resolve()
        self.workspace = private_root(Path(workspace), self.repository)
        self.budget = episode_byte_budget
        self.git = RemoteReservations(self.repository, network_git)
        self.downloader = downloader
        self.status_loader = status_loader
        self._owner_thread = threading.current_thread()
        self.active = False
        self.poisoned = False
        self.last_directory = None

    def _episode_contract(self, entry):
        contract = StopContract(**self.plan["stop_contract"])
        binding = {
            **self.plan["binding"],
            "bank_hash": self.plan["bank_hash"],
            "lineage_id": entry["lineage_id"],
            "role": self.plan["role"],
            "checkpoint_hash": self.plan["checkpoint_hash"],
            "stop_contract_hash": contract.hash,
            "profile_hash": self.plan["profile_hash"],
            "storage_review_hash": self.plan["storage_review_hash"],
        }
        return contract, binding

    def _record_contract(self):
        return SCHEMA, "assessment_plan_hash"

    def _public(self, entry, custody):
        schema, plan_field = self._record_contract()
        if (
            type(entry) is not dict
            or entry not in self.plan["episodes"]
            or type(custody) is not dict
            or set(custody)
            != {
                "lineage_id",
                "bundle_receipt_hash",
                "remote_receipt_hash",
                "evidence_commit",
            }
            or custody["lineage_id"] != entry["lineage_id"]
            or not all(
                digest(custody[k], 40 if k == "evidence_commit" else 64)
                for k in (
                    "bundle_receipt_hash",
                    "remote_receipt_hash",
                    "evidence_commit",
                )
            )
        ):
            raise RepairError("provider catalog identity differs")
        path = custody_path(self.plan["binding"]["study_id"], entry["lineage_id"])
        head = self.git._head()
        commit = custody["evidence_commit"]
        if self.git._git("merge-base", commit, head) != commit:
            raise RepairError("custody commit is not reachable from remote main")
        source = self.plan["binding"]["source_commit"]
        if (
            not digest(source, 40)
            or self.git._git("merge-base", source, commit) != source
        ):
            raise RepairError("custody commit does not descend from execution source")
        for revision in (commit, head):
            if not self.git._git("ls-tree", revision, "--", path).startswith(
                "100644 blob "
            ):
                raise RepairError("public custody must be a regular Git file")
            size = self.git._git("cat-file", "-s", f"{revision}:{path}")
            if not size.isdigit() or not 1 <= int(size) <= 2 * 1024 * 1024:
                raise RepairError("public custody blob exceeds read budget")
        raw = self.git._read(commit, path)
        if (
            raw is None
            or raw != self.git._read(head, path)
            or len(raw) > 2 * 1024 * 1024
        ):
            raise RepairError("public custody absent, changed or oversized")
        # Reject duplicate keys/nonfinite numbers before authenticating records.
        from hispa.repair.record_codec import decode_record

        record = decode_record(raw, limit=2 * 1024 * 1024, codec=JSON_CODEC)
        if (
            type(record) is not dict
            or set(record)
            != {
                "schema_version",
                plan_field,
                "lineage_id",
                "bundle_receipt",
                "dataset_receipt",
                "scientific_evidence",
                "successor_authorized",
            }
            or record["schema_version"] != schema
            or record[plan_field] != self.plan_hash
            or record["lineage_id"] != entry["lineage_id"]
            or record["scientific_evidence"] is not False
            or record["successor_authorized"] is not False
            or canonical_json_hash(record["bundle_receipt"])
            != custody["bundle_receipt_hash"]
            or canonical_json_hash(record["dataset_receipt"])
            != custody["remote_receipt_hash"]
        ):
            raise RepairError("public closed custody record differs")
        bundle = record["bundle_receipt"]
        if type(bundle) is not dict:
            raise RepairError("public bundle receipt is not a dictionary")
        contract, binding = self._episode_contract(entry)
        validate_closed_bundle_receipt(
            bundle,
            expected_receipt_hash=custody["bundle_receipt_hash"],
            binding=binding,
            contract=contract,
            record_limit=self.plan["record_limit"],
            record_codec=self.plan.get("record_codec", JSON_CODEC),
            expected_header_hash=entry["header_hash"],
            expected_boundary_hash=entry["boundary_hash"],
            episode_byte_budget=self.budget,
        )
        remote = validate_dataset_receipt(record["dataset_receipt"])
        if type(remote["dataset_version"]) is not int:
            raise RepairError("Dataset version must be an exact integer")
        expected = {
            "closed-journal.bin": {
                "sha256": bundle.get("bundle_sha256"),
                "size_bytes": bundle.get("bundle_size_bytes"),
            }
        }
        if (
            type(bundle.get("bundle_size_bytes")) is not int
            or not 1
            <= bundle["bundle_size_bytes"]
            <= self.budget + self.budget // 1000 + 2 * 1024 * 1024
            or not digest(bundle.get("bundle_sha256"))
            or remote["dataset_inventory"] != expected
        ):
            raise RepairError("Dataset inventory does not bind the exact closed bundle")
        return bundle, remote

    def _ready(self, handle):
        state = self.status_loader(handle)
        if (
            type(state) is not dict
            or type(state.get("current_version_number")) is not int
            or state["current_version_number"] != 1
            or state.get("status") not in _READY
        ):
            raise RepairError("remote Dataset not ready at immutable version one")

    @contextmanager
    def __call__(self, entry, custody):
        if threading.current_thread() is not self._owner_thread:
            raise RepairError("provider requires its sole owner thread")
        if canonical_json_hash(self.plan) != self.plan_hash:
            raise RepairError("provider assessment plan changed after binding")
        if self.active or self.poisoned:
            raise RepairError("provider active or quarantined; preserve diagnostics")
        self.active = True
        completed = False
        owned = None
        try:
            entry, custody = deepcopy(entry), deepcopy(custody)
            bundle_receipt, remote = self._public(entry, custody)
            self._ready(remote["dataset_handle"])
            self.workspace.mkdir(parents=True, exist_ok=True)
            if (
                shutil.disk_usage(self.workspace).free
                < self.budget * 3 + 4 * 1024 * 1024
            ):
                raise RepairError("insufficient provider storage before download")
            owned = Path(tempfile.mkdtemp(prefix="closed-episode-", dir=self.workspace))
            self.last_directory = owned
            identity = (owned.stat().st_dev, owned.stat().st_ino)
            download = owned / "download"
            download.mkdir()
            actual = Path(
                self.downloader(f"{remote['dataset_handle']}/versions/1", download)
            )
            if actual.is_symlink() or actual.resolve() != download.resolve():
                raise RepairError("download escaped provider-owned directory")
            found = inventory(actual)
            marker = f".complete/datasets/{remote['dataset_handle']}/1/bundle.complete"
            empty = {"sha256": hashlib.sha256(b"").hexdigest(), "size_bytes": 0}
            if (
                self.downloader is _download_exact_version
                and found.get(marker) == empty
            ):
                del found[marker]
            if found != remote["dataset_inventory"]:
                raise RepairError("downloaded remote inventory differs")
            self._ready(remote["dataset_handle"])
            contract, binding = self._episode_contract(entry)
            restored = owned / "restored"
            restore_closed_episode(
                actual / "closed-journal.bin",
                restored,
                repository=self.repository,
                receipt=bundle_receipt,
                expected_receipt_hash=custody["bundle_receipt_hash"],
                binding=binding,
                contract=contract,
                record_limit=self.plan["record_limit"],
                record_codec=self.plan.get("record_codec", JSON_CODEC),
                expected_header_hash=entry["header_hash"],
                expected_boundary_hash=entry["boundary_hash"],
                episode_byte_budget=self.budget,
            )
            yield {
                "root": restored,
                **{
                    k: custody[k]
                    for k in (
                        "bundle_receipt_hash",
                        "remote_receipt_hash",
                        "evidence_commit",
                    )
                },
            }
            # Only a completed consumer may release this freshly owned scratch copy.
            # Original journal, receipt and remote Dataset remain untouched.
            if (
                owned.is_symlink()
                or owned.resolve().parent != self.workspace.resolve()
                or (owned.stat().st_dev, owned.stat().st_ino) != identity
                or any(
                    p.is_symlink() or owned.resolve() not in p.resolve().parents
                    for p in owned.rglob("*")
                )
            ):
                raise RepairError(
                    "scratch identity changed; preserve provider directory"
                )
            shutil.rmtree(owned)
            completed = True
        finally:
            self.active = False
            if not completed:
                self.poisoned = True

"""Typed collection custody audit in a credential-owning CPU supervisor.

No factory, policy, reset or step entry point exists here. A fresh remote full
journal audit validates the existing result payload before corpus export. This
does not admit collection continuation or original-journal retirement.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.artifacts import private_root
from hispa.repair.collection import (
    _episode,
    _export_corpus,
    _journal_binding,
    validate_plan,
)
from hispa.repair.custody_provider import RemoteEpisodeProvider
from hispa.repair.journal import MAX_RECORD_BYTES, _read, audit_closed_episode, lock_file
from hispa.repair.protocol import RepairError, digest
from hispa.repair.record_codec import JSON_CODEC

SCHEMA = "hispa-repair-collection-episode-custody/v1"


def delivery_plan(plan, index, result, *, expected_plan_hash):
    """Derive transport identity from the exact collection attempt and result."""
    validate_plan(plan, expected_hash=expected_plan_hash)
    if (
        type(index) is not int
        or not 0 <= index < len(plan["attempts"])
        or type(result) is not dict
        or set(result) != {
            "schema_version", "claim_hash", "episode_hash", "previous_ledger_hash", "episode"
        }
        or result["schema_version"] != "hispa-repair-collection-result/v1"
        or not digest(result["claim_hash"])
        or result["previous_ledger_hash"] != result["claim_hash"]
        or type(result["episode"]) is not dict
        or canonical_json_hash(result["episode"]) != result["episode_hash"]
    ):
        raise RepairError("collection delivery requires the exact completed result")
    episode, attempt = result["episode"], plan["attempts"][index]
    if (
        episode.get("attempt") != attempt
        or episode.get("plan_hash") != expected_plan_hash
        or not digest(attempt["lineage_id"])
        or not digest(episode.get("journal_header_hash"))
        or not digest(episode.get("journal_boundary_hash"))
    ):
        raise RepairError("collection delivery result/attempt binding differs")
    entry = {
        "index": index,
        "lineage_id": attempt["lineage_id"],
        "initial_snapshot_hash": attempt["initial_snapshot_hash"],
        "header_hash": episode["journal_header_hash"],
        "boundary_hash": episode["journal_boundary_hash"],
        "episode_result_hash": canonical_json_hash(result),
    }
    return {
        "schema_version": "hispa-repair-collection-delivery-plan/v1",
        "collection_plan_hash": expected_plan_hash,
        "binding": deepcopy(plan["binding"]),
        "profile_hash": plan["profile_hash"],
        "stop_contract": deepcopy(plan["stop_contract"]),
        "record_limit": plan["record_limit"],
        "record_codec": plan.get("record_codec", JSON_CODEC),
        "episodes": [entry],
    }


class CollectionEpisodeProvider(RemoteEpisodeProvider):
    """Collection-bound transport, distinct from assessment-bank custody.

    Only the supervisor owns this provider and its transport credentials.
    Original v1 assessment records cannot satisfy its public record contract.
    Qualified transport injections remain subject to production admission.
    """

    def __init__(
        self, *, collection_plan, index, result, expected_collection_plan_hash,
        expected_delivery_plan_hash, collection_root, **transport
    ):
        plan = delivery_plan(
            collection_plan, index, result, expected_plan_hash=expected_collection_plan_hash
        )
        if canonical_json_hash(plan) != expected_delivery_plan_hash:
            raise RepairError("externally anchored collection delivery plan differs")
        self.collection_plan = deepcopy(collection_plan)
        self.collection_plan_hash = expected_collection_plan_hash
        self.index = index
        super().__init__(plan=plan, expected_plan_hash=expected_delivery_plan_hash, **transport)
        self.collection_root = private_root(Path(collection_root), self.repository)

    def _record_contract(self):
        return SCHEMA, "collection_delivery_plan_hash"

    def _episode_contract(self, entry):
        if (
            canonical_json_hash(self.collection_plan) != self.collection_plan_hash
            or canonical_json_hash(self.plan) != self.plan_hash
            or type(entry) is not dict
            or entry not in self.plan["episodes"]
            or entry["index"] != self.index
        ):
            raise RepairError("collection provider plan or attempt changed")
        contract = validate_plan(self.collection_plan, expected_hash=self.collection_plan_hash)
        return contract, _journal_binding(self.collection_plan, self.collection_plan["attempts"][self.index])


def audit_remote_collection(
    root, *, repository, plan, expected_plan_hash, expected_ledger_hash,
    providers, catalogs
):
    """Audit a closed prefix one remote journal at a time; no physical execution.

    The externally anchored ledger is independently checked, including failed
    attempts. Missing local originals never trigger regeneration. This method
    does not certify a retirement manifest or permit a scientific worker reopen.
    """
    validate_plan(plan, expected_hash=expected_plan_hash)
    if (
        not digest(expected_ledger_hash)
        or type(providers) is not dict or type(catalogs) is not dict
        or any(type(key) is not int for key in (*providers, *catalogs))
    ):
        raise RepairError("explicit anchored collection ledger and custody maps required")
    original_providers, original_catalogs = providers, catalogs
    providers, catalogs = dict(providers), dict(catalogs)
    for index, catalog in catalogs.items():
        if (
            type(catalog) is not dict
            or set(catalog) != {"lineage_id", "bundle_receipt_hash", "remote_receipt_hash", "evidence_commit"}
            or any(not digest(catalog[k], 40 if k == "evidence_commit" else 64) for k in catalog)
        ):
            raise RepairError("exact immutable collection custody catalog required")
        catalogs[index] = dict(catalog)
    catalog_hash = canonical_json_hash({str(k): v for k, v in catalogs.items()})
    root = private_root(Path(root), Path(repository))
    if not root.is_dir() or root.is_symlink():
        raise RepairError("regular private collection root required")
    for path in root.iterdir():
        if path.is_symlink():
            raise RepairError("unsafe collection custody entry")
    with (root / "owner.lock").open("r+b") as lock:
        lock_file(lock)
        root_identity = (root.stat().st_dev, root.stat().st_ino)
        def unchanged():
            if (
                root.is_symlink()
                or (root.stat().st_dev, root.stat().st_ino) != root_identity
                or (os.fstat(lock.fileno()).st_dev, os.fstat(lock.fileno()).st_ino)
                != ((root / "owner.lock").stat().st_dev, (root / "owner.lock").stat().st_ino)
                or canonical_json_hash(plan) != expected_plan_hash
                or canonical_json_hash(_read(root / "plan.json", MAX_RECORD_BYTES)) != expected_plan_hash
                or set(original_providers) != set(providers)
                or any(original_providers[k] is not v for k, v in providers.items())
                or canonical_json_hash({str(k): v for k, v in original_catalogs.items()}) != catalog_hash
            ):
                raise RepairError("collection audit ownership or plan changed")
            for name, expected in ledger_records.items():
                if canonical_json_hash(_read(root / name, MAX_RECORD_BYTES)) != expected:
                    raise RepairError("collection ledger changed during custody audit")
        if canonical_json_hash(_read(root / "plan.json", MAX_RECORD_BYTES)) != expected_plan_hash:
            raise RepairError("durable collection plan differs")
        tip, results, work, ledger_records = expected_plan_hash, [], [], {}
        known = {"plan.json", "owner.lock"}
        for index, attempt in enumerate(plan["attempts"]):
            claim_name, result_name = f"claim-{index:04d}.json", f"result-{index:04d}.json"
            if not (root / claim_name).exists():
                break
            claim = _read(root / claim_name, MAX_RECORD_BYTES)
            if claim != {
                "schema_version": "hispa-repair-collection-attempt/v1",
                "plan_hash": expected_plan_hash, "previous_ledger_hash": tip, "attempt": attempt,
            }:
                raise RepairError("collection claim order/identity differs")
            if not (root / result_name).exists():
                raise RepairError("pending collection claim cannot be remotely finalized here")
            claim_hash = canonical_json_hash(claim)
            ledger_records[claim_name] = claim_hash
            result = _read(root / result_name, MAX_RECORD_BYTES)
            transport_plan = delivery_plan(plan, index, result, expected_plan_hash=expected_plan_hash)
            if result["claim_hash"] != claim_hash:
                raise RepairError("collection result chain differs")
            provider = providers.get(index)
            if (
                type(provider) is not CollectionEpisodeProvider
                or provider.repository != Path(repository).resolve()
                or provider.collection_plan_hash != expected_plan_hash
                or provider.plan != transport_plan
                or provider.plan_hash != canonical_json_hash(transport_plan)
                or index not in catalogs
            ):
                raise RepairError("exact collection-bound provider and custody required")
            entry = transport_plan["episodes"][0]
            work.append((index, attempt, result, provider, entry))
            tip = canonical_json_hash(result)
            ledger_records[result_name] = tip
            known.update((claim_name, result_name))
            local = root / f"episode-{index:04d}"
            if local.exists():
                if not local.is_dir() or local.is_symlink():
                    raise RepairError("unsafe retained collection journal")
                known.add(local.name)
        if (
            tip != expected_ledger_hash
            or set(providers) != set(range(len(work)))
            or set(catalogs) != set(range(len(work)))
            or {p.name for p in root.iterdir()} != known
        ):
            raise RepairError("collection custody coverage, files or anchored tip differs")
        unchanged()
        # Validate every authenticated public receipt before any private download.
        for index, _, _, provider, entry in work:
            CollectionEpisodeProvider._public(provider, entry, catalogs[index])
            unchanged()
        # Authenticate complete coverage and the ledger before the first download.
        for index, attempt, result, provider, entry in work:
            with provider(entry, catalogs[index]) as remote:
                contract, binding = CollectionEpisodeProvider._episode_contract(provider, entry)
                checked = audit_closed_episode(
                    remote["root"], repository=repository, binding=binding, contract=contract,
                    record_limit=plan["record_limit"], record_codec=plan.get("record_codec", JSON_CODEC),
                    expected_header_hash=entry["header_hash"], expected_boundary_hash=entry["boundary_hash"],
                )
                episode = _episode(plan, attempt, checked)
                if canonical_json_hash(episode) != result["episode_hash"]:
                    raise RepairError("collection result differs from freshly audited remote journal")
                results.append(episode)
                unchanged()
            unchanged()
        if {p.name for p in root.iterdir()} != known or any(p.is_symlink() for p in root.iterdir()):
            raise RepairError("collection file coverage changed during custody audit")
        return {
            "plan_hash": expected_plan_hash, "ledger_hash": tip, "results": results,
            "completed_attempts": len(results), "scientific_evidence": False,
            "successor_authorized": False, "scientific_reopen_authorized": False,
        }


def export_remote_collection(destination, *, predecessor=None, **audit_arguments):
    """Export the unchanged corpus only after complete fresh streamed custody audit."""
    checked = audit_remote_collection(**audit_arguments)
    plan = audit_arguments["plan"]
    if checked["completed_attempts"] != len(plan["attempts"]):
        raise RepairError("partial remote collection cannot export corpus")
    return _export_corpus(
        plan, checked["results"], checked["ledger_hash"], destination,
        repository=audit_arguments["repository"], predecessor=predecessor,
    )

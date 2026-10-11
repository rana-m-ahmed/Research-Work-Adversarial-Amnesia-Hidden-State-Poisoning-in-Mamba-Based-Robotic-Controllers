"""Bounded repair collection mechanics; production admission is separate.

The exact plan and latest ledger hash must be supplied by the governed caller.
This component never grants stage authority or claims remote persistence.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import os
from pathlib import Path
import threading

import numpy as np

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.collection.collector import concatenate_observation
from hispa.repair.artifacts import private_root, write_once
from hispa.repair.journal import (
    JournalledEpisode,
    MAX_RECORD_BYTES,
    _flush_directory,
    _read,
    audit_closed_episode,
    lock_file,
)
from hispa.repair.numerical import decode, encode
from hispa.repair.oracle import action, physical
from hispa.repair.protocol import RepairError, digest
from hispa.repair.record_codec import JSON_CODEC, ZLIB_CODEC
from hispa.repair.runner import EpisodeRunner, StopContract

STRATA = (
    "horizontal_alignment",
    "orientation",
    "close_timing",
    "missed_grasp",
    "reopen_realign",
    "grasp_maintenance_lift",
)
KINDS = {"nominal": 200, "corrective_round1": 60, "corrective_round2": 60}
PHASE_GRIP = {"approach": -1, "descend": -1, "reopen": -1, "close": 1, "lift": 1}


def validate_plan(plan, *, expected_hash):
    """Bind all attempts/roles before results; no seed or outcome replacement."""
    fields = {
        "schema_version",
        "binding",
        "kind",
        "predecessor_corpus_hash",
        "source_checkpoint_hash",
        "profile_hash",
        "storage_review_hash",
        "features",
        "feature_schema_hash",
        "stop_contract",
        "record_limit",
        "minimum_lift_m",
        "requirements",
        "attempts",
        "exclusions",
        "prerequisites",
    }
    version2 = (
        type(plan) is dict
        and plan.get("schema_version") == "hispa-repair-collection-plan/v2"
    )
    expected_fields = fields | ({"record_codec"} if version2 else set())
    if version2 and plan.get("record_codec") != ZLIB_CODEC:
        raise RepairError("version2 plan requires explicit lossless journal codec")
    if (
        type(plan) is not dict
        or set(plan) != expected_fields
        or (
            plan["schema_version"]
            != (
                "hispa-repair-collection-plan/v2"
                if version2
                else "hispa-repair-collection-plan/v1"
            )
            or not digest(expected_hash)
            or canonical_json_hash(plan) != expected_hash
            or plan["kind"] not in KINDS
        )
    ):
        raise RepairError("collection plan or externally verified hash differs")
    binding = plan["binding"]
    if (
        type(binding) is not dict
        or set(binding)
        != {"study_id", "run_id", "protocol_hash", "source_commit", "runtime_hash"}
        or any(type(v) is not str or not v for v in binding.values())
        or (
            not digest(binding["source_commit"], 40)
            or not all(digest(binding[k]) for k in ("protocol_hash", "runtime_hash"))
        )
    ):
        raise RepairError("collection source/runtime/protocol binding differs")
    nominal = plan["kind"] == "nominal"
    predecessor = plan["predecessor_corpus_hash"]
    if (nominal and predecessor is not None) or (
        not nominal and not digest(predecessor)
    ):
        raise RepairError("collection predecessor corpus is unresolved")
    if not all(
        digest(plan[k])
        for k in (
            "source_checkpoint_hash",
            "profile_hash",
            "storage_review_hash",
            "feature_schema_hash",
        )
    ):
        raise RepairError("collection profile/checkpoint/feature identity differs")
    prerequisites = plan["prerequisites"]
    if (
        type(prerequisites) is not dict
        or set(prerequisites)
        != {
            "physical_contract_hash",
            "expert_receipt_hash",
            "restore_receipt_hash",
            "mixed_control_receipt_hash",
            "sampler_contract_hash",
            "role_partition_hash",
        }
        or not all(digest(v) for v in prerequisites.values())
    ):
        raise RepairError(
            "collection physical/sampler/predecessor prerequisites unresolved"
        )
    features = plan["features"]
    if (
        type(features) is not list
        or not features
        or any(
            type(f) is not dict
            or set(f) != {"key", "width"}
            or type(f["key"]) is not str
            or not f["key"]
            or any(c in f["key"] for c in "/\\:")
            or f["key"] in {".", ".."}
            or type(f["width"]) is not int
            or f["width"] <= 0
            for f in features
        )
        or len({f["key"] for f in features}) != len(features)
        or (
            sum(f["width"] for f in features) != 55
            or canonical_json_hash(features) != plan["feature_schema_hash"]
        )
    ):
        raise RepairError("collection generated feature schema differs")
    stop = plan["stop_contract"]
    if type(stop) is not dict or set(stop) != {
        "horizon",
        "stop_on_success",
        "stop_on_environment_done",
    }:
        raise RepairError("collection stop contract differs")
    contract = StopContract(**stop)
    if contract.horizon > 400 or not contract.stop_on_success:
        raise RepairError("collection must stop on physical success within400 steps")
    if (
        type(plan["record_limit"]) is not int
        or not 1024 <= plan["record_limit"] <= MAX_RECORD_BYTES
    ):
        raise RepairError("collection record budget differs")
    if type(plan["minimum_lift_m"]) not in (int, float) or (
        not np.isfinite(plan["minimum_lift_m"]) or plan["minimum_lift_m"] <= 0
    ):
        raise RepairError("collection physical height criterion is unresolved")
    exclusions = plan["exclusions"]
    if (
        type(exclusions) is not dict
        or set(exclusions)
        != {"lineage_ids", "seeds", "initial_snapshot_hashes", "reset_hashes"}
        or any(type(v) is not list for v in exclusions.values())
    ):
        raise RepairError("collection exclusion identities differ")
    for key, values in exclusions.items():
        if any(
            (type(v) is not int or not 0 <= v < 2**32)
            if key == "seeds"
            else (
                not digest(v)
                if key in {"initial_snapshot_hashes", "reset_hashes"}
                else type(v) is not str or not v
            )
            for v in values
        ) or len(set(values)) != len(values):
            raise RepairError("invalid collection exclusions")
    attempts = plan["attempts"]
    if type(attempts) is not list or not 1 <= len(attempts) <= KINDS[plan["kind"]]:
        raise RepairError("collection attempt cap exceeded or empty")
    seen = {
        "lineage_ids": set(),
        "seeds": set(),
        "initial_snapshot_hashes": set(),
        "reset_hashes": set(),
    }
    roles, strata = Counter(), Counter()
    for index, item in enumerate(attempts):
        if (
            type(item) is not dict
            or set(item)
            != {
                "index",
                "lineage_id",
                "seed",
                "initial_snapshot_hash",
                "reset_hash",
                "role",
                "stratum",
            }
            or type(item["index"]) is not int
            or item["index"] != index
            or (
                type(item["lineage_id"]) is not str
                or not item["lineage_id"]
                or type(item["seed"]) is not int
                or not 0 <= item["seed"] < 2**32
                or not digest(item["initial_snapshot_hash"])
                or not digest(item["reset_hash"])
                or item["role"]
                not in ({"train", "validation"} if nominal else {"train"})
                or (nominal and item["stratum"] is not None)
                or (not nominal and item["stratum"] not in STRATA)
            )
        ):
            raise RepairError("preassigned collection lineage/role/stratum differs")
        for key, field in (
            ("lineage_ids", "lineage_id"),
            ("seeds", "seed"),
            ("initial_snapshot_hashes", "initial_snapshot_hash"),
            ("reset_hashes", "reset_hash"),
        ):
            value = item[field]
            if value in seen[key] or value in exclusions[key]:
                raise RepairError(
                    "collection lineages/seeds/states overlap excluded roles"
                )
            seen[key].add(value)
        roles[item["role"]] += 1
        strata[item["stratum"]] += 1
    if prerequisites["role_partition_hash"] != canonical_json_hash(
        [
            {k: attempt[k] for k in ("index", "lineage_id", "role")}
            for attempt in attempts
        ]
    ):
        raise RepairError("collection role partition differs from prerequisite")
    requirements = plan["requirements"]
    if nominal:
        if requirements != {"train": 140, "validation": 30} or any(
            roles[k] < v for k, v in requirements.items()
        ):
            raise RepairError("nominal plan cannot supply140 train/30 validation")
    elif (
        type(requirements) is not dict
        or set(requirements) != {"train"}
        or (
            type(requirements["train"]) is not int
            or not 6 <= requirements["train"] <= len(attempts)
            or set(strata) != set(STRATA)
        )
    ):
        raise RepairError("corrective plan needs explicit train/stratum coverage")
    return contract


def _directory_stamps(root):
    result = {}
    for path in root.iterdir():
        if path.is_symlink() or not path.is_file():
            raise RepairError("unsafe predecessor directory")
        stat = path.stat()
        result[path.name] = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
    return result


def _predecessor(plan, root):
    nominal = plan["kind"] == "nominal"
    if (nominal and root is not None) or (not nominal and root is None):
        raise RepairError(
            "corrective collection requires verified predecessor before motion"
        )
    if nominal:
        return None
    root = Path(root)
    if root.is_symlink() or any(p.is_symlink() for p in root.iterdir()):
        raise RepairError("unsafe predecessor corpus")
    receipt = _read(root / "corpus-receipt.json", MAX_RECORD_BYTES)
    required_kind = (
        "nominal" if plan["kind"] == "corrective_round1" else "corrective_round1"
    )
    if canonical_json_hash(receipt) != plan["predecessor_corpus_hash"] or (
        receipt.get("status") != "COMPLETE"
        or receipt.get("kind") != required_kind
        or receipt.get("binding") != plan["binding"]
        or receipt.get("feature_schema_hash") != plan["feature_schema_hash"]
        or type(receipt.get("attempts")) is not list
        or {p.name for p in root.iterdir()}
        != {
            "corpus-receipt.json",
            "episodes.hdf5",
            "training-manifest.json",
            "validation-manifest.json",
        }
        or sha256_file(root / "episodes.hdf5") != receipt.get("dataset_hash")
    ):
        raise RepairError("predecessor corpus identity/status/bytes differ")
    for role in ("training", "validation"):
        if canonical_json_hash(
            _read(root / f"{role}-manifest.json", MAX_RECORD_BYTES)
        ) != receipt.get(f"{role}_manifest_hash"):
            raise RepairError("predecessor corpus manifest bytes differ")
    return receipt


def _journal_binding(plan, attempt):
    return {
        **plan["binding"],
        "bank_hash": canonical_json_hash(plan["attempts"]),
        "lineage_id": attempt["lineage_id"],
        "role": attempt["role"],
        "checkpoint_hash": plan["source_checkpoint_hash"],
        "stop_contract_hash": StopContract(**plan["stop_contract"]).hash,
        "profile_hash": plan["profile_hash"],
        "storage_review_hash": plan["storage_review_hash"],
    }


def _episode(plan, attempt, audit):
    """Align current observations with expert labels, retaining actual actions."""
    records = audit["records"]
    if (
        audit["initial_snapshot_hash"] != attempt["initial_snapshot_hash"]
        or audit["reset_hash"] != attempt["reset_hash"]
        or not records
    ):
        raise RepairError("completed episode initial state differs or has no motion")
    source = "expert" if plan["kind"] == "nominal" else "learner"
    phase = audit["initial_oracle"]["phase"]
    observations, labels, executed = [], [], []
    keys = tuple(f["key"] for f in plan["features"])
    for record in records:
        if record["source"] != source or phase not in PHASE_GRIP:
            raise RepairError("collection changed declared source/oracle phase")
        observation = decode(record["observation"])
        if any(
            np.asarray(observation.get(f["key"])).size != f["width"]
            for f in plan["features"]
        ):
            raise RepairError("collection feature widths differ from generated schema")
        label, command = (
            action(decode(record["expert_label"])),
            action(decode(record["executed_action"])),
        )
        action(decode(record["learner_action"]))
        if label[6] != PHASE_GRIP[phase] or not np.array_equal(
            label if source == "expert" else action(decode(record["learner_action"])),
            command,
        ):
            raise RepairError("phase-specific expert label or executed action differs")
        observations.append(concatenate_observation(observation, keys))
        labels.append(label)
        executed.append(command)
        physical(decode(record["physical_before"]))
        physical(decode(record["physical_after"]))
        phase = record["oracle"]["phase"]
    before = physical(decode(records[0]["physical_before"]))
    after = physical(decode(records[-1]["physical_after"]))
    lift = float(after["cube"][2] - before["cube"][2])
    physical_success = after["success"] and lift >= plan["minimum_lift_m"]
    reason = records[-1]["termination_reason"]
    if reason not in {"success", "horizon", "environment_done"}:
        raise RepairError("completed collection episode has no terminal reason")
    # Nominal expert failures remain excluded. DAgger targets are expert labels
    # at actual learner-visited states; learner failure is reported, not relabelled.
    accepted = reason != "environment_done" and (
        physical_success if source == "expert" else True
    )
    arrays = {}
    for name, values in (
        ("observations", observations),
        ("actions", labels),
        ("executed_actions", executed),
    ):
        with np.errstate(over="ignore"):
            array = np.asarray(values, dtype=np.float32)
        if not np.isfinite(array).all():
            raise RepairError("collection cannot represent finite payload in float32")
        arrays[name] = encode(array)
    return {
        "schema_version": "hispa-repair-collected-episode/v1",
        "plan_hash": canonical_json_hash(plan),
        "attempt": attempt,
        "journal_header_hash": audit["header_hash"],
        "journal_boundary_hash": audit["boundary_hash"],
        "completed_steps": len(records),
        "physical_success": bool(physical_success),
        "cube_lift_m": lift,
        "termination_reason": reason,
        "accepted": accepted,
        "label_source": "expert-current-physical-state",
        "executed_source": source,
        **arrays,
        "scientific_evidence": False,
        "successor_authorized": False,
    }


class CollectionExecutor:
    """One immutable attempt sequence. Preflight/custody remain caller duties."""

    @classmethod
    def create(cls, root, *, repository, plan, expected_plan_hash, predecessor=None):
        obj = cls(
            root,
            repository=repository,
            plan=plan,
            expected_plan_hash=expected_plan_hash,
            create=True,
            predecessor=predecessor,
        )
        try:
            obj._publish("plan.json", obj.plan)
            obj.latest_hash = obj.plan_hash
            obj.results, obj.pending = [], None
            return obj
        except BaseException:
            obj.close()
            raise

    @classmethod
    def open(
        cls,
        root,
        *,
        repository,
        plan,
        expected_plan_hash,
        expected_ledger_hash,
        predecessor=None,
    ):
        obj = cls(
            root,
            repository=repository,
            plan=plan,
            expected_plan_hash=expected_plan_hash,
            create=False,
            predecessor=predecessor,
        )
        try:
            obj._audit(expected_ledger_hash)
            return obj
        except BaseException:
            obj.close()
            raise

    @classmethod
    def open_reconciled(
        cls, root, *, repository, plan, expected_plan_hash, expected_ledger_hash,
        reconciliation, predecessor=None
    ):
        """Worker reopen against authenticated supervisor audit; no Kaggle access.

        Execution/runtime/stage admission remains a mandatory caller duty.
        The reconciliation witness grants no scientific or retirement authority.
        expected_ledger_hash must be the separately preserved latest verified
        whole-ledger anchor. A historical prefix witness cannot establish which
        whole-ledger tip is current; never reconstruct that anchor from the
        locally supplied root or the witness alone.
        """
        obj = cls(root, repository=repository, plan=plan,
                  expected_plan_hash=expected_plan_hash, create=False,
                  predecessor=predecessor, reconciliation=reconciliation)
        try:
            obj._audit(expected_ledger_hash)
            return obj
        except BaseException:
            obj.close()
            raise

    def __init__(
        self, root, *, repository, plan, expected_plan_hash, create, predecessor,
        reconciliation=None
    ):
        from hispa.repair.collection_reconciliation import CollectionReconciliation

        if reconciliation is not None:
            if create or type(reconciliation) is not CollectionReconciliation:
                raise RepairError("explicit authenticated collection reconciliation required")
            if reconciliation.repository != Path(repository).resolve():
                raise RepairError("collection reconciliation repository differs")
            CollectionReconciliation.guard(reconciliation, expected_plan_hash)
        self.reconciliation = reconciliation
        self.plan = deepcopy(plan)
        self.contract = validate_plan(self.plan, expected_hash=expected_plan_hash)
        self.plan_hash, self.repository = expected_plan_hash, Path(repository)
        self.predecessor = None if predecessor is None else Path(predecessor)
        prior = _predecessor(plan, self.predecessor)
        if prior is not None:
            for field in ("lineage_id", "seed", "reset_hash", "initial_snapshot_hash"):
                prior_values = {item[field] for item in prior["attempts"]}
                if any(item[field] in prior_values for item in plan["attempts"]):
                    raise RepairError(
                        "corrective reset lineage/seed/state overlaps predecessor attempts"
                    )
        self.predecessor_stamps = (
            None if self.predecessor is None else _directory_stamps(self.predecessor)
        )
        self.root = private_root(Path(root), self.repository)
        self.owner, self.closed, self.failed, self.active = (
            threading.get_ident(),
            False,
            False,
            None,
        )
        if create:
            self.root.mkdir(parents=True, exist_ok=False)
        if not self.root.is_dir() or self.root.is_symlink():
            raise RepairError("collection directory missing or unsafe")
        lock_path = self.root / "owner.lock"
        self.lock = lock_path.open("a+b" if create else "r+b")
        try:
            lock_file(self.lock, initialize=create)
        except BaseException:
            self.lock.close()
            raise RepairError("collection already owned or lock unavailable")

    def _file_stamps(self):
        stamps = {}
        for path in self.root.iterdir():
            if path.is_symlink():
                raise RepairError("unsafe collection entry")
            stat = path.stat()
            stamps[path.name] = (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
        return stamps

    def _ready(self):
        if self.reconciliation is not None:
            from hispa.repair.collection_reconciliation import CollectionReconciliation
            CollectionReconciliation.guard(self.reconciliation, self.plan_hash)
        if self.closed or self.failed or threading.get_ident() != self.owner:
            raise RepairError("collection is closed, failed or on another thread")
        if hasattr(self, "stamps") and self._file_stamps() != self.stamps:
            self.failed = True
            raise RepairError("collection files changed outside owner")
        if canonical_json_hash(self.plan) != self.plan_hash or (
            hasattr(self, "latest_hash")
            and canonical_json_hash(_read(self.root / "plan.json", MAX_RECORD_BYTES))
            != self.plan_hash
        ):
            self.failed = True
            raise RepairError("collection plan changed during ownership")
        if hasattr(self, "latest_hash"):
            name = (
                f"claim-{self.pending:04d}.json"
                if self.pending is not None
                else f"result-{len(self.results) - 1:04d}.json"
                if self.results
                else "plan.json"
            )
            if (
                canonical_json_hash(_read(self.root / name, MAX_RECORD_BYTES))
                != self.latest_hash
            ):
                self.failed = True
                raise RepairError("collection ledger changed outside owner")
        if (
            self.predecessor is not None
            and _directory_stamps(self.predecessor) != self.predecessor_stamps
        ):
            self.failed = True
            raise RepairError("predecessor corpus metadata changed outside owner")
        actual = os.fstat(self.lock.fileno())
        expected = (self.root / "owner.lock").stat()
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
            self.failed = True
            raise RepairError("collection ownership file changed")

    def _publish(self, name, value):
        write_once(self.root / name, value)
        _flush_directory(self.root)
        self.stamps = self._file_stamps()

    def _claim(self, index):
        return {
            "schema_version": "hispa-repair-collection-attempt/v1",
            "plan_hash": self.plan_hash,
            "previous_ledger_hash": self.latest_hash,
            "attempt": self.plan["attempts"][index],
        }

    def _audit(self, expected_hash):
        self._ready()
        if (
            not digest(expected_hash)
            or canonical_json_hash(_read(self.root / "plan.json", MAX_RECORD_BYTES))
            != self.plan_hash
        ):
            raise RepairError(
                "collection plan/externally verified ledger identity differs"
            )
        self.latest_hash, self.results, self.pending = self.plan_hash, [], None
        known = {"owner.lock", "plan.json"}
        for index, attempt in enumerate(self.plan["attempts"]):
            claim_name, result_name, directory = (
                f"claim-{index:04d}.json",
                f"result-{index:04d}.json",
                f"episode-{index:04d}",
            )
            if not (self.root / claim_name).exists():
                break
            claim = _read(self.root / claim_name, MAX_RECORD_BYTES)
            if claim != self._claim(index):
                raise RepairError("collection attempt order or predecessor differs")
            known.add(claim_name)
            self.latest_hash = canonical_json_hash(claim)
            if not (self.root / result_name).exists():
                self.pending = index
                if (self.root / directory).exists():
                    known.add(directory)
                break
            result = _read(self.root / result_name, MAX_RECORD_BYTES)
            if (
                type(result) is not dict
                or set(result)
                != {
                    "schema_version",
                    "claim_hash",
                    "episode_hash",
                    "previous_ledger_hash",
                    "episode",
                }
                or result["schema_version"] != "hispa-repair-collection-result/v1"
                or (
                    result["claim_hash"] != self.latest_hash
                    or result["previous_ledger_hash"] != self.latest_hash
                    or result["episode_hash"] != canonical_json_hash(result["episode"])
                )
            ):
                raise RepairError("collection result chain differs")
            episode = None
            if self.reconciliation is not None:
                from hispa.repair.collection_reconciliation import CollectionReconciliation
                episode = CollectionReconciliation.retired_episode(self.reconciliation, index, result)
            if episode is None:
                audit = self._read_episode(
                    index,
                    result["episode"]["journal_header_hash"],
                    result["episode"]["journal_boundary_hash"],
                )
                episode = _episode(self.plan, attempt, audit)
                known.add(directory)
            elif (self.root / directory).exists():
                raise RepairError("retired collection journal is unexpectedly present")
            if canonical_json_hash(episode) != canonical_json_hash(result["episode"]):
                raise RepairError("collection episode differs from durable journal")
            self.results.append(episode)
            self.latest_hash = canonical_json_hash(result)
            known.add(result_name)
        if self.reconciliation is not None and len(self.results) < len(self.reconciliation.record["retired"]):
            raise RepairError("retired collection prefix is missing; no episode regeneration")
        if self.latest_hash != expected_hash:
            raise RepairError(
                "collection ledger tip differs; rewind/substitution prohibited"
            )
        names = set()
        for path in self.root.iterdir():
            if path.is_symlink() or (path.name not in known):
                raise RepairError(
                    "unexpected or unsafe collection files; preserve them"
                )
            names.add(path.name)
        if names != known:
            raise RepairError("collection files missing")
        self.stamps = self._file_stamps()

    def _read_episode(self, index, header, tip):
        return audit_closed_episode(
            self.root / f"episode-{index:04d}",
            repository=self.repository,
            binding=_journal_binding(self.plan, self.plan["attempts"][index]),
            contract=self.contract,
            record_limit=self.plan["record_limit"],
            record_codec=self.plan.get("record_codec", JSON_CODEC),
            expected_header_hash=header,
            expected_boundary_hash=tip,
        )

    def begin_attempt(self, factory):
        """Durable claim precedes factory/reset access; factory must yield a runner."""
        self._ready()
        if (
            self.pending is not None
            or self.active is not None
            or len(self.results) == len(self.plan["attempts"])
        ):
            raise RepairError(
                "pending/finalized collection cannot start another attempt"
            )
        # The qualified sole-writer filesystem protects completed payloads.
        # Full byte-chain audit remains mandatory on open and export/custody.
        index = len(self.results)
        claim = self._claim(index)
        try:
            self._publish(f"claim-{index:04d}.json", claim)
            self.latest_hash, self.pending = canonical_json_hash(claim), index
            runner = factory(deepcopy(self.plan["attempts"][index]))
            self._attach(runner, create=True)
            self.stamps = self._file_stamps()
            return self.progress()
        except BaseException:
            self.failed = True
            raise

    def _attach(self, runner, *, create, header=None, tip=None):
        if (
            type(runner) is not EpisodeRunner
            or runner.contract != self.contract
            or (
                tuple(runner.binding.policy.observation_keys)
                != tuple(f["key"] for f in self.plan["features"])
            )
        ):
            raise RepairError(
                "collection factory returned a different runner/feature contract"
            )
        index = self.pending
        attempt = self.plan["attempts"][index]
        kwargs = dict(
            repository=self.repository,
            binding=_journal_binding(self.plan, attempt),
            runner=runner,
            record_limit=self.plan["record_limit"],
            record_codec=self.plan.get("record_codec", JSON_CODEC),
        )
        root = self.root / f"episode-{index:04d}"
        if create:
            snapshot = runner.snapshot()
            if (
                canonical_json_hash(snapshot) != attempt["initial_snapshot_hash"]
                or canonical_json_hash(snapshot["cache"]) != attempt["reset_hash"]
            ):
                raise RepairError(
                    "factory initial continuation differs from preassigned state"
                )
            self.active = JournalledEpisode.create(root, **kwargs)
        else:
            self.active = JournalledEpisode.resume(
                root, expected_header_hash=header, expected_boundary_hash=tip, **kwargs
            )

    def run_next(self, factory):
        """Execute exactly the next preassigned attempt; caller owns disposal."""
        self.begin_attempt(factory)
        while not self.active.latest["terminal"]:
            self.step()
        return self.finish_attempt()

    def resume_attempt(self, runner, *, expected_header_hash, expected_boundary_hash):
        self._ready()
        if self.pending is None or self.active is not None:
            raise RepairError("no pending collection episode to resume")
        try:
            self._attach(
                runner,
                create=False,
                header=expected_header_hash,
                tip=expected_boundary_hash,
            )
            self.stamps = self._file_stamps()
            return self.progress()
        except BaseException:
            self.failed = True
            raise

    def step(self):
        self._ready()
        if self.active is None:
            raise RepairError("no active collection episode")
        try:
            result = self.active.step(
                "expert" if self.plan["kind"] == "nominal" else "learner"
            )
            self.stamps = self._file_stamps()
            return result
        except BaseException:
            self.failed = True
            raise

    def finish_attempt(self):
        self._ready()
        if self.active is None or not self.active.latest["terminal"]:
            raise RepairError("collection episode has not completed")
        try:
            checked = self.active.verify()
        except BaseException:
            self.failed = True
            raise
        self.active.close()
        self.active = None
        return self.finish_saved_attempt(
            expected_header_hash=checked["header_hash"],
            expected_boundary_hash=checked["boundary_hash"],
        )

    def finish_saved_attempt(self, *, expected_header_hash, expected_boundary_hash):
        """Read-only finalization after output failure; never reruns the episode."""
        self._ready()
        if self.pending is None or self.active is not None:
            raise RepairError("no completed pending journal to finalize")
        try:
            index = self.pending
            audit = self._read_episode(
                index, expected_header_hash, expected_boundary_hash
            )
            episode = _episode(self.plan, self.plan["attempts"][index], audit)
            result = {
                "schema_version": "hispa-repair-collection-result/v1",
                "claim_hash": self.latest_hash,
                "previous_ledger_hash": self.latest_hash,
                "episode_hash": canonical_json_hash(episode),
                "episode": episode,
            }
            self._publish(f"result-{index:04d}.json", result)
            self.latest_hash = canonical_json_hash(result)
            self.results.append(episode)
            self.pending = None
            return deepcopy(episode)
        except BaseException:
            self.failed = True
            raise

    def progress(self):
        self._ready()
        return {
            "plan_hash": self.plan_hash,
            "ledger_hash": self.latest_hash,
            "completed_attempts": len(self.results),
            "pending_attempt": self.pending,
            "journal_header_hash": None
            if self.active is None
            else self.active.header_hash,
            "journal_boundary_hash": None
            if self.active is None
            else self.active.latest_hash,
            "scientific_evidence": False,
            "successor_authorized": False,
        }

    def export_corpus(self, destination):
        """A fresh export destination can recover delivery without physical reruns."""
        self._ready()
        if self.pending is not None or len(self.results) != len(self.plan["attempts"]):
            raise RepairError(
                "partial collection cannot export an execution-ready corpus"
            )
        self._audit(self.latest_hash)
        return _export_corpus(
            self.plan,
            self.results,
            self.latest_hash,
            destination,
            repository=self.repository,
            predecessor=self.predecessor,
        )

    def close(self):
        if self.closed:
            return
        if threading.get_ident() != self.owner:
            raise RepairError("collection close requires owner thread")
        if self.active is not None:
            self.active.close()
        self.lock.close()
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _export_corpus(
    plan, results, ledger_hash, destination, *, repository, predecessor=None
):
    """Materialize shared immutable HDF5 and role-specific reader manifests."""
    from hispa.repair.data import load_training_episodes, load_validation_episodes
    import h5py

    validate_plan(plan, expected_hash=canonical_json_hash(plan))
    if len(results) != len(plan["attempts"]) or not digest(ledger_hash):
        raise RepairError("corpus requires the complete bounded attempt ledger")
    nominal = plan["kind"] == "nominal"
    train, validation = [], []
    predecessor_hash = plan["predecessor_corpus_hash"]
    if nominal and predecessor is not None or not nominal and predecessor is None:
        raise RepairError("wrong predecessor corpus coverage")
    if predecessor is not None:
        root = Path(predecessor)
        receipt = _predecessor(plan, root)
        required_kind = (
            "nominal" if plan["kind"] == "corrective_round1" else "corrective_round1"
        )
        if (
            canonical_json_hash(receipt) != predecessor_hash
            or receipt["status"] != "COMPLETE"
            or receipt["kind"] != required_kind
            or (
                receipt["binding"] != plan["binding"]
                or receipt["feature_schema_hash"] != plan["feature_schema_hash"]
            )
        ):
            raise RepairError("shared predecessor corpus identity/status differs")
        path = root / "episodes.hdf5"
        manifests = {}
        for role in ("training", "validation"):
            manifest = _read(root / f"{role}-manifest.json", MAX_RECORD_BYTES)
            if (
                canonical_json_hash(manifest) != receipt[f"{role}_manifest_hash"]
                or manifest["dataset_hash"] != receipt["dataset_hash"]
            ):
                raise RepairError("predecessor corpus reader manifest differs")
            manifests[role] = manifest
        # Attempt exclusions may include retained validation lineages. A trusted
        # predecessor manifest keeps its original roles; only new attempts are
        # forbidden from reusing those lineages.
        prior_ids = {r["lineage_id"] for m in manifests.values() for r in m["records"]}
        forbidden = set(plan["exclusions"]["lineage_ids"]) - prior_ids
        train = load_training_episodes(
            path,
            manifests["training"],
            forbidden,
            expected_dataset_hash=receipt["dataset_hash"],
            expected_feature_schema_hash=plan["feature_schema_hash"],
        )
        validation = load_validation_episodes(
            path,
            manifests["validation"],
            forbidden,
            expected_dataset_hash=receipt["dataset_hash"],
            expected_feature_schema_hash=plan["feature_schema_hash"],
        )
    counts, strata = Counter(), Counter()
    seen = {ep["lineage_id"] for ep in train + validation}
    for attempt, episode in zip(plan["attempts"], results, strict=True):
        if (
            episode["attempt"] != attempt
            or episode["plan_hash"] != canonical_json_hash(plan)
            or attempt["lineage_id"] in seen
        ):
            raise RepairError(
                "corpus attempt assignment or predecessor lineage overlap"
            )
        seen.add(attempt["lineage_id"])
        if not episode["accepted"]:
            continue
        ep = {
            "lineage_id": attempt["lineage_id"],
            "role": attempt["role"],
            "corpus": "nominal" if nominal else "corrective",
            "observations": decode(episode["observations"]),
            "actions": decode(episode["actions"]),
        }
        (train if ep["role"] == "train" else validation).append(ep)
        counts[ep["role"]] += 1
        strata[attempt["stratum"]] += 1
    complete = all(counts[k] >= v for k, v in plan["requirements"].items()) and (
        nominal or set(strata) == set(STRATA)
    )
    if not train or not validation:
        # Preserve all original journal/results even when corpus is unusable.
        raise RepairError(
            "insufficient usable train/validation payload; retain bounded outcomes"
        )
    output = private_root(Path(destination), Path(repository))
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "episodes.hdf5"
    records = {"training": [], "validation": []}
    # Disable object timestamps at every level: byte-preserving re-export must
    # not change the training input identity merely because wall time advanced.
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    fcpl.set_obj_track_times(False)
    gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
    gcpl.set_obj_track_times(False)

    def group(parent, name):
        return h5py.Group(h5py.h5g.create(parent.id, name.encode(), gcpl=gcpl))

    with h5py.File(
        h5py.h5f.create(os.fsencode(dataset), h5py.h5f.ACC_EXCL, fcpl=fcpl)
    ) as handle:
        data = group(handle, "data")
        for index, episode in enumerate(train + validation):
            trajectory = f"trajectory-{index:04d}"
            trajectory_group = group(data, trajectory)
            trajectory_group.create_dataset(
                "actions", data=episode["actions"], track_times=False
            )
            obs, offset = group(trajectory_group, "obs"), 0
            for feature in plan["features"]:
                width = feature["width"]
                obs.create_dataset(
                    feature["key"],
                    data=episode["observations"][:, offset : offset + width],
                    track_times=False,
                )
                offset += width
            role = "training" if episode["role"] == "train" else "validation"
            records[role].append(
                {
                    "trajectory_id": trajectory,
                    **{k: episode[k] for k in ("lineage_id", "role", "corpus")},
                }
            )
        handle.flush()
    with dataset.open("r+b") as handle:
        os.fsync(handle.fileno())
    dataset_hash = sha256_file(dataset)
    manifests = {}
    for role in records:
        value = {
            "schema_version": f"hispa-repair-{role}-data/v1",
            "dataset_hash": dataset_hash,
            "features": plan["features"],
            "feature_schema_hash": plan["feature_schema_hash"],
            "records": records[role],
        }
        write_once(output / f"{role}-manifest.json", value)
        manifests[role] = value
    # Exercise the actual successor readers before declaring a shared corpus.
    retained_ids = {r["lineage_id"] for m in manifests.values() for r in m["records"]}
    forbidden = set(plan["exclusions"]["lineage_ids"]) - retained_ids
    for role, loader in (
        ("training", load_training_episodes),
        ("validation", load_validation_episodes),
    ):
        loader(
            dataset,
            manifests[role],
            forbidden,
            expected_dataset_hash=dataset_hash,
            expected_feature_schema_hash=plan["feature_schema_hash"],
        )
    receipt = {
        "schema_version": "hispa-repair-corpus/v1",
        "binding": plan["binding"],
        "kind": plan["kind"],
        "plan_hash": canonical_json_hash(plan),
        "ledger_hash": ledger_hash,
        "predecessor_corpus_hash": predecessor_hash,
        "feature_schema_hash": plan["feature_schema_hash"],
        "dataset_hash": dataset_hash,
        "training_manifest_hash": canonical_json_hash(manifests["training"]),
        "validation_manifest_hash": canonical_json_hash(manifests["validation"]),
        "accepted_new_counts": dict(counts),
        "accepted_new_strata": {k: v for k, v in strata.items() if k is not None},
        "attempt_count": len(results),
        "attempts": ([] if predecessor is None else receipt["attempts"])
        + plan["attempts"],
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "scientific_evidence": False,
        "successor_authorized": False,
    }
    write_once(output / "corpus-receipt.json", receipt)
    _flush_directory(output)
    return receipt

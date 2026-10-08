"""Coordinated continuation component; robot admission and authority are external.

Only an in-memory prepared transaction can commit. Portable records contain
numerical history, never executable objects. Callers must qualify their complete
root/reference profile and serialize access to the bound simulator and RNGs.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import numpy as np

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.cache import _active_arrays, export_cache, prepare_cache
from hispa.repair.graph import export_graph, prepare_graph, apply_prepared_graph
from hispa.repair.history import (
    export_recurrent,
    prepare_recurrent,
    apply_prepared_recurrent,
    export_rng,
    prepare_rng,
    apply_prepared_rng,
)
from hispa.repair.numerical import decode
from hispa.repair.oracle import MotionOracle
from hispa.repair.protocol import RepairError, digest


def _mutable_identity(binding):
    """Hold strong references so same-byte replacement cannot evade staleness."""
    identities, anchors, seen = [], [], set()

    def walk(value):
        if isinstance(value, (dict, list, tuple, np.ndarray)):
            identities.append(id(value))
            anchors.append(value)
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, dict):
                for key, child in value.items():
                    identities.append(key)
                    walk(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    walk(child)
        elif hasattr(value, "__dict__"):
            identities.append(id(value))
            anchors.append(value)
            if id(value) in seen:
                return
            seen.add(id(value))
            if type(value).__module__ == "robosuite.utils.buffers":
                walk(vars(value))
        else:
            # Scalars are immutable and protected by the numerical fingerprint.
            # Tensors have no suitable attribute graph; their identity is below.
            pass

    walk(binding.roots)
    for name, obj in binding.roots.items():
        identities.extend((name, id(obj)))
        anchors.append(obj)
        walk(vars(obj))
    walk(binding.references)
    walk(binding.identity)
    walk(vars(binding.oracle))
    walk(binding.policy._state)
    walk(binding.policy._last_raw_action)
    walk(binding.policy.observation_keys)
    for obj in (
        binding.tracker,
        binding.tracker.sim,
        binding.tracker.sim.model,
        binding.tracker.sim.model._model,
        binding.tracker.sim.data,
        binding.policy,
        binding.oracle,
        binding.policy.model,
        binding.generator,
        binding.generator.bit_generator,
        binding.oracle.config,
        *binding.policy._state,
        *binding.policy.model.parameters(),
        *binding.policy.model.buffers(),
    ):
        identities.append(id(obj))
        anchors.append(obj)
    return tuple(identities), tuple(anchors)


@dataclass(frozen=True)
class Binding:
    tracker: object
    roots: dict
    references: dict
    policy: object
    oracle: MotionOracle
    generator: object
    identity: dict
    profile_hash: str


def _check(binding):
    if type(binding) is not Binding:
        raise RepairError("continuation binding type differs")
    if getattr(binding.tracker.sim, "_hispa_repair_restore_poisoned", False):
        raise RepairError("bound session is poisoned; discard it")
    if (
        not digest(binding.profile_hash)
        or set(binding.identity) != {"model_xml", "source_commit", "runtime_hash"}
        or not digest(binding.identity["source_commit"], 40)
        or not digest(binding.identity["runtime_hash"])
        or type(binding.identity["model_xml"]) is not str
        or not binding.identity["model_xml"]
        or type(binding.oracle) is not MotionOracle
        or set(vars(binding.oracle))
        != {
            "config",
            "phase",
            "counter",
            "attempt_steps",
            "lift_target",
            "last_transition_hash",
        }
    ):
        raise RepairError("continuation binding or oracle profile differs")
    if any(
        value is binding.policy or value is binding.oracle
        for value in binding.roots.values()
    ):
        raise RepairError("policy/oracle cannot also be numerical graph roots")


def capture(binding: Binding) -> dict:
    _check(binding)
    return {
        "schema_version": "hispa-repair-coordinated-continuation/v1",
        "profile_hash": binding.profile_hash,
        "cache": export_cache(binding.tracker, **binding.identity),
        "graph": export_graph(
            binding.roots,
            references=binding.references,
            native_arrays=_active_arrays(binding.tracker.sim.data._data),
        ),
        "recurrent": export_recurrent(binding.policy),
        "oracle": binding.oracle.export(),
        "rng": export_rng(binding.generator),
    }


class PreparedRestore:
    """One-shot transaction; a rollback failure poisons it permanently.

    Preparation/commit must run on one thread with exclusive simulator/RNG
    access. This guards changed numerical history, not arbitrary changes to
    external immutable references; the independently qualified caller owns those.
    """

    def __init__(self, binding, record, expected_hash):
        _check(binding)
        if (
            not digest(expected_hash)
            or canonical_json_hash(record) != expected_hash
            or set(record)
            != {
                "schema_version",
                "profile_hash",
                "cache",
                "graph",
                "recurrent",
                "oracle",
                "rng",
            }
            or record["schema_version"] != "hispa-repair-coordinated-continuation/v1"
            or record["profile_hash"] != binding.profile_hash
        ):
            raise RepairError("coordinated snapshot identity or checksum differs")
        self.binding, self.thread = binding, threading.get_ident()
        self.state = "PREPARING"
        self.expected_hash = expected_hash
        self.before_hash = canonical_json_hash(capture(binding))
        self.identities, self.identity_anchors = _mutable_identity(binding)
        self.old_data, self.old_seed = (
            binding.tracker.sim.data._data,
            binding.tracker.seed,
        )
        self.new_data = prepare_cache(
            binding.tracker.sim.model._model,
            record["cache"],
            expected_hash=canonical_json_hash(record["cache"]),
            **binding.identity,
        )
        self.graph = prepare_graph(
            binding.roots,
            record["graph"],
            references=binding.references,
            native_arrays=_active_arrays(self.new_data),
            expected_hash=canonical_json_hash(record["graph"]),
        )
        self.recurrent = prepare_recurrent(
            binding.policy,
            record["recurrent"],
            expected_hash=canonical_json_hash(record["recurrent"]),
        )
        trial_oracle = MotionOracle(binding.oracle.config)
        trial_oracle.restore(record["oracle"])
        self.oracle = vars(trial_oracle).copy()
        self.rng = prepare_rng(
            binding.generator,
            record["rng"],
            expected_hash=canonical_json_hash(record["rng"]),
        )
        self.seed = decode(record["cache"]["evaluation_seed"])
        # Preserve exact original objects/views for rollback, not reconstructed
        # approximations that could silently break external aliases.
        self.old_graph = [(obj, vars(obj).copy()) for obj, _ in self.graph]
        self.old_policy = (
            binding.policy._state,
            binding.policy._reset_count,
            binding.policy._last_raw_action,
        )
        self.old_oracle = vars(binding.oracle).copy()
        old_rng = export_rng(binding.generator)
        self.old_rng = prepare_rng(
            binding.generator, old_rng, expected_hash=canonical_json_hash(old_rng)
        )
        if (
            canonical_json_hash(capture(binding)) != self.before_hash
            or _mutable_identity(binding)[0] != self.identities
        ):
            raise RepairError("live continuation changed during preparation")
        self.state = "PREPARED"

    def commit(self):
        if self.state != "PREPARED" or threading.get_ident() != self.thread:
            raise RepairError(
                "restore transaction is consumed or on a different thread"
            )
        binding = self.binding
        if (
            binding.tracker.sim.data._data is not self.old_data
            or binding.tracker.seed is not self.old_seed
            or _mutable_identity(binding)[0] != self.identities
            or canonical_json_hash(capture(binding)) != self.before_hash
        ):
            self.state = "STALE"
            raise RepairError("live continuation changed after preparation")
        self.state = "COMMITTING"
        try:
            binding.tracker.sim.data._data = self.new_data
            binding.tracker.seed = self.seed
            apply_prepared_graph(self.graph)
            apply_prepared_recurrent(binding.policy, self.recurrent)
            vars(binding.oracle).update(self.oracle)
            apply_prepared_rng(binding.generator, self.rng)
            if canonical_json_hash(capture(binding)) != self.expected_hash:
                raise RepairError("coordinated restore readback differs")
        except BaseException as original:
            self.state = "ROLLING_BACK"
            try:
                binding.tracker.sim.data._data = self.old_data
                binding.tracker.seed = self.old_seed
                for obj, values in self.old_graph:
                    vars(obj).clear()
                    vars(obj).update(values)
                apply_prepared_recurrent(binding.policy, self.old_policy)
                vars(binding.oracle).clear()
                vars(binding.oracle).update(self.old_oracle)
                apply_prepared_rng(binding.generator, self.old_rng)
                if canonical_json_hash(capture(binding)) != self.before_hash:
                    raise RepairError("rollback readback differs")
            except BaseException as rollback_error:
                self.state = "POISONED"
                binding.tracker.sim._hispa_repair_restore_poisoned = True
                raise RepairError(
                    "restore rollback failed; bound session must be discarded"
                ) from rollback_error
            self.state = "ROLLED_BACK"
            raise original
        self.state = "COMMITTED"


def prepare(binding: Binding, record: dict, *, expected_hash: str) -> PreparedRestore:
    return PreparedRestore(binding, record, expected_hash)

"""Serialized completed-step runner; external profile admission is required.

All cooperating repair runners share one process lock because RNG history is
process-global. Direct adapter/RNG access outside this owner remains forbidden
by the caller's qualified execution profile. This library grants no authority.
"""

from __future__ import annotations
from dataclasses import dataclass
from contextlib import contextmanager
import threading
import numpy as np
from hispa.artifacts.records import canonical_json_hash
from hispa.collection.collector import concatenate_observation
from hispa.repair.continuation import capture, prepare, _mutable_identity
from hispa.repair.numerical import encode, decode
from hispa.repair.oracle import action, physical
from hispa.repair.protocol import RepairError, digest

_PROCESS_LOCK = threading.RLock()
_ACTIVE_OWNER = None


@dataclass(frozen=True)
class StopContract:
    horizon: int
    stop_on_success: bool
    stop_on_environment_done: bool

    def __post_init__(self):
        if (
            type(self.horizon) is not int
            or self.horizon <= 0
            or any(
                type(value) is not bool
                for value in (self.stop_on_success, self.stop_on_environment_done)
            )
        ):
            raise RepairError(
                "explicit positive horizon and boolean stop predicates required"
            )

    @property
    def hash(self):
        return canonical_json_hash(vars(self))


@dataclass
class EpisodeState:
    completed_steps: int
    last_observation: dict
    terminal: bool
    termination_reason: str
    last_transition_hash: str
    stop_contract_hash: str
    phase: str = "READY"


def _observation(value, keys):
    if type(value) is not dict or not set(keys).issubset(value):
        raise RepairError("runner observation coverage differs from generated keys")
    result = decode(encode(value))
    if any(type(item) is not np.ndarray for item in result.values()):
        raise RepairError("runner observations must be numerical arrays")
    concatenate_observation(result, keys)
    return result


def initial_state(observation, keys, contract):
    if type(contract) is not StopContract:
        raise RepairError("runner stop contract type differs")
    return EpisodeState(
        0, _observation(observation, keys), False, "", "", contract.hash
    )


class EpisodeRunner:
    def __init__(self, adapter, binding, contract, *, read_physical, check_profile):
        if (
            type(contract) is not StopContract
            or not callable(read_physical)
            or not callable(check_profile)
        ):
            raise RepairError(
                "runner requires explicit stop/profile/physical dependencies"
            )
        if (
            binding.roots.get("adapter") is not adapter
            or type(binding.roots.get("runner")) is not EpisodeState
        ):
            raise RepairError(
                "runner roots must bind the actual adapter and episode state"
            )
        self.adapter, self.binding, self.contract = adapter, binding, contract
        self.state = binding.roots["runner"]
        self.read_physical, self.check_profile = read_physical, check_profile
        self.owner = threading.get_ident()
        self.phase = "BOUNDARY"
        with self._owned():
            self._validate_live()
            before = canonical_json_hash(capture(binding))
            self._check_profile()
            if canonical_json_hash(capture(binding)) != before:
                self._poison()
                raise RepairError("profile check changed live history")
            self._set_boundary()

    @contextmanager
    def _owned(self):
        global _ACTIVE_OWNER
        with _PROCESS_LOCK:
            if _ACTIVE_OWNER is not None:
                raise RepairError("another repair operation is in flight")
            _ACTIVE_OWNER = self
            try:
                yield
            finally:
                _ACTIVE_OWNER = None

    def _check_profile(self):
        previous = self.phase
        before = canonical_json_hash(capture(self.binding))
        identities, anchors = _mutable_identity(self.binding)
        native = self.binding.tracker.sim.data._data
        self.phase = "CHECKING_PROFILE"
        try:
            self.check_profile()
            if (
                canonical_json_hash(capture(self.binding)) != before
                or _mutable_identity(self.binding)[0] != identities
                or self.binding.tracker.sim.data._data is not native
            ):
                raise RepairError("profile check changed live history or objects")
        except BaseException:
            self._poison()
            raise
        finally:
            if self.phase != "POISONED":
                self.phase = previous

    def _poison(self):
        self.phase = "POISONED"
        self.state.phase = "POISONED"
        self.binding.tracker.sim._hispa_repair_restore_poisoned = True

    def _validate_values(self, values, timestep, oracle_last, last_raw):
        if set(values) != set(EpisodeState.__dataclass_fields__) or (
            type(values["completed_steps"]) is not int
            or not 0 <= values["completed_steps"] <= self.contract.horizon
            or type(timestep) is not int
            or timestep != values["completed_steps"]
            or values["phase"] != "READY"
            or type(values["terminal"]) is not bool
            or values["stop_contract_hash"] != self.contract.hash
        ):
            raise RepairError("runner completed-step boundary or stop contract differs")
        count = values["completed_steps"]
        reason = values["termination_reason"]
        terminal = values["terminal"]
        if reason not in (
            "",
            "success",
            "environment_done",
            "horizon",
        ) or terminal != (reason != ""):
            raise RepairError("runner termination history differs")
        if (
            (count == self.contract.horizon and not terminal)
            or (reason == "horizon" and count != self.contract.horizon)
            or (reason == "success" and not self.contract.stop_on_success)
            or (
                reason == "environment_done"
                and not self.contract.stop_on_environment_done
            )
            or (count == 0 and terminal)
        ):
            raise RepairError("runner stop predicate contradicts history")
        if count == 0:
            if (
                values["last_transition_hash"] != ""
                or oracle_last is not None
                or last_raw is not None
            ):
                raise RepairError("initial runner contains transition history")
        elif (
            not digest(values["last_transition_hash"])
            or type(oracle_last) is not tuple
            or len(oracle_last) != 2
            or oracle_last[0] != count - 1
            or not digest(oracle_last[1])
            or last_raw is None
        ):
            raise RepairError("runner/policy/oracle transition histories disagree")
        _observation(values["last_observation"], self.binding.policy.observation_keys)

    def _validate_live(self):
        if (
            self.binding.roots.get("runner") is not self.state
            or self.binding.roots.get("adapter") is not self.adapter
        ):
            raise RepairError("runner owner bindings changed")
        if self.binding.tracker.sim is not self.adapter.environment.env.sim:
            raise RepairError("runner simulator binding differs")
        self._validate_values(
            vars(self.state),
            self.adapter.environment.env.timestep,
            self.binding.oracle.last_transition_hash,
            self.binding.policy._last_raw_action,
        )

    def _set_boundary(self):
        self.boundary_hash = canonical_json_hash(capture(self.binding))
        self.boundary_identities, self.boundary_anchors = _mutable_identity(
            self.binding
        )
        self.boundary_native = self.binding.tracker.sim.data._data

    def _ready(self):
        if threading.get_ident() != self.owner or self.phase != "BOUNDARY":
            raise RepairError("runner is in flight, discarded, or on another thread")
        try:
            self._validate_live()
        except BaseException:
            self._poison()
            raise
        if (
            canonical_json_hash(capture(self.binding)) != self.boundary_hash
            or _mutable_identity(self.binding)[0] != self.boundary_identities
            or self.binding.tracker.sim.data._data is not self.boundary_native
        ):
            self._poison()
            raise RepairError("history changed outside the runner owner")
        self._check_profile()
        if canonical_json_hash(capture(self.binding)) != self.boundary_hash:
            self._poison()
            raise RepairError("profile check changed live history")

    def snapshot(self):
        with self._owned():
            self._ready()
            return capture(self.binding)

    def restore(self, record, *, expected_hash):
        with self._owned():
            self._ready()
            plan = prepare(self.binding, record, expected_hash=expected_hash)
            values = next(values for obj, values in plan.graph if obj is self.state)
            env_values = next(
                values
                for obj, values in plan.graph
                if obj is self.adapter.environment.env
            )
            self._validate_values(
                values,
                env_values["timestep"],
                plan.oracle["last_transition_hash"],
                plan.recurrent[2],
            )
            self.phase = "RESTORING"
            try:
                plan.commit()
                self._validate_live()
                self._check_profile()
                self._set_boundary()
            except BaseException:
                # A component rollback may succeed, but an owner must not guess
                # that callbacks/publication also completed. Discard this run.
                self._poison()
                raise
            self.phase = "BOUNDARY"

    def step(self, source):
        if type(source) is not str or source not in ("learner", "expert"):
            raise RepairError("explicit learner/expert action source required")
        with self._owned():
            self._ready()
            if self.state.terminal:
                raise RepairError(
                    "episode already terminated; no further action allowed"
                )
            self.phase = "STEPPING"
            self.state.phase = "IN_FLIGHT"
            try:
                before = physical(self.read_physical())
                observation = _observation(
                    self.state.last_observation, self.binding.policy.observation_keys
                )
                label = action(self.binding.oracle.propose(before))
                # Whole-episode recurrence consumes every observation, including
                # expert-controlled transitions; the oracle only observes motion.
                learner = action(self.binding.policy.action(observation))
                executed = (learner if source == "learner" else label).copy()
                sent = executed.copy()
                returned, reward, done, info = self.adapter.step(sent)
                if not np.array_equal(sent, executed):
                    raise RepairError("adapter modified the supplied action")
                returned = _observation(returned, self.binding.policy.observation_keys)
                if tuple(returned) != tuple(observation) or any(
                    returned[key].dtype != value.dtype
                    or returned[key].shape != value.shape
                    for key, value in observation.items()
                ):
                    raise RepairError("returned observation layout changed")
                after = physical(self.read_physical())
                if (
                    type(done) not in (bool, np.bool_)
                    or type(reward) not in (int, float, np.float64, np.float32)
                    or not np.isfinite(reward)
                ):
                    raise RepairError("runner reward/termination return is invalid")
                self.binding.oracle.observe(
                    executed,
                    before,
                    after,
                    transition_id=str(self.state.completed_steps),
                )
                count = self.state.completed_steps + 1
                reason = (
                    "success"
                    if self.contract.stop_on_success and after["success"]
                    else "environment_done"
                    if self.contract.stop_on_environment_done and done
                    else "horizon"
                    if count == self.contract.horizon
                    else None
                )
                record = {
                    "schema_version": "hispa-repair-control-transition/v1",
                    "completed_steps": count,
                    "previous_transition_hash": self.state.last_transition_hash,
                    "stop_contract_hash": self.contract.hash,
                    "source": source,
                    "observation": encode(observation),
                    "next_observation": encode(returned),
                    "learner_action": encode(learner),
                    "expert_label": encode(label),
                    "executed_action": encode(executed),
                    "physical_before": encode(before),
                    "physical_after": encode(after),
                    "reward": float(reward),
                    "environment_done": bool(done),
                    "termination_reason": reason,
                    "oracle": self.binding.oracle.export(),
                }
                self.state.completed_steps = count
                self.state.last_observation = returned
                self.state.terminal = reason is not None
                self.state.termination_reason = reason or ""
                self.state.last_transition_hash = canonical_json_hash(record)
                self.state.phase = "READY"
                self._validate_live()
                self._check_profile()
                self._set_boundary()
            except BaseException:
                self._poison()
                raise
            self.phase = "BOUNDARY"
            return record

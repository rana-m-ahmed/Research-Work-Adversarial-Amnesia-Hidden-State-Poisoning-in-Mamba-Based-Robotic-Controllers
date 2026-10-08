"""Preserve MuJoCo caches at a completed control-step boundary.

Robosuite's split stepping can retain kinematics from the start of its last
physics substep. A forward at the final qpos is not an equivalent restoration.
This reader rebuilds the allocation layout from the recorded evaluation seed,
then restores finite caches into scratch data. It never writes native pointers.
Robot/Python history is a separate required component.
"""

from __future__ import annotations

import functools

import numpy as np

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.numerical import decode, encode
from hispa.repair.physics import _mujoco, export_integration, restore_integration
from hispa.repair.protocol import RepairError, digest


LAYOUT = ("ncon", "ne", "nf", "nl", "nefc", "nnzJ", "nisland", "nplugin")
INACTIVE = frozenset(
    {
        # mjdata.h: AR is computed by mj_projectConstraint for the dual solver.
        "efc_AR",
        "efc_AR_colind",
        "efc_AR_rowadr",
        "efc_AR_rownnz",
        # Dense Jacobians do not initialize sparse indexing or the sparse transpose.
        "efc_J_colind",
        "efc_J_rowadr",
        "efc_J_rownnz",
        "efc_J_rowsuper",
        "efc_JT",
        "efc_JT_colind",
        "efc_JT_rowadr",
        "efc_JT_rownnz",
        "efc_JT_rowsuper",
        # These derivative/LU workspaces belong to the implicit integrators.
        "qDeriv",
        "qLU",
        # This qualified profile has enableflags=0; island workspace is unused.
        "dof_island",
        "dof_islandind",
        "efc_island",
        "island_dofadr",
        "island_dofind",
        "island_dofnum",
        "island_efcadr",
        "island_efcind",
        "island_efcnum",
    }
)


def _profile(model):
    mj = _mujoco(model)
    if (
        model.opt.solver != mj.mjtSolver.mjSOL_NEWTON
        or model.opt.integrator != mj.mjtIntegrator.mjINT_EULER
        or mj.mj_isSparse(model)
        or model.opt.enableflags != 0
        or np.any(model.sensor_noise)
    ):
        raise RepairError(
            "cache reader requires dense Newton/Euler without optional state"
        )
    return mj


def _arrays(obj):
    return {
        name: value
        for name in dir(obj)
        if not name.startswith("_")
        and isinstance(value := getattr(obj, name), np.ndarray)
        and value.dtype.kind in "biuf"
    }


def _active_arrays(obj):
    arrays = _arrays(obj)
    if hasattr(obj, "qpos"):
        return {name: value for name, value in arrays.items() if name not in INACTIVE}
    return arrays


def _encode_arrays(obj):
    result = {}
    for name, value in _active_arrays(obj).items():
        try:
            result[name] = encode(value)
        except RepairError as error:
            raise RepairError("unqualified physics cache field: " + name) from error
    return result


class EvaluationSeedTracker:
    """Instrument an MjSim without changing its numerical operations.

    Install again after a hard reset replaces the MjSim. Export only between
    complete control steps; this tracker does not authorize or schedule them.
    """

    def __init__(self, sim):
        if hasattr(sim, "_hispa_cache_tracker"):
            raise RepairError("duplicate physics evaluation tracker")
        self.sim = sim
        self.mj = _profile(sim.model._model)
        self.seed = self._state()
        for name in ("forward", "step", "step1"):
            original = getattr(sim, name)

            @functools.wraps(original)
            def tracked(*args, _original=original, **kwargs):
                self.seed = self._state()
                return _original(*args, **kwargs)

            setattr(sim, name, tracked)
        sim._hispa_cache_tracker = self

    def _state(self):
        model, data = self.sim.model._model, self.sim.data._data
        if data.model is not model:
            raise RepairError("tracked model/data pairing differs")
        spec = self.mj.mjtState.mjSTATE_INTEGRATION
        value = np.empty(self.mj.mj_stateSize(model, spec), dtype=np.float64)
        self.mj.mj_getState(model, data, value, spec)
        return value


def export_cache(tracker, **identity):
    model, data = tracker.sim.model._model, tracker.sim.data._data
    mj = _profile(model)
    if data.threadpool or any(w.number for w in data.warning):
        raise RepairError(
            "threadpool or warned dynamics have no qualified cache reader"
        )
    return {
        "schema_version": "hispa-repair-mujoco-cache/v1",
        "integration": export_integration(model, data, **identity),
        "evaluation_seed": encode(tracker.seed),
        "layout": {name: int(getattr(data, name)) for name in LAYOUT},
        "arrays": _encode_arrays(data),
        "contacts": _encode_arrays(data.contact),
        "mujoco_version": mj.__version__,
    }


def prepare_cache(model, snapshot, *, expected_hash, **identity):
    """Return verified scratch data; leave every live destination untouched."""
    mj = _profile(model)
    if (
        not digest(expected_hash)
        or not isinstance(snapshot, dict)
        or canonical_json_hash(snapshot) != expected_hash
        or set(snapshot)
        != {
            "schema_version",
            "integration",
            "evaluation_seed",
            "layout",
            "arrays",
            "contacts",
            "mujoco_version",
        }
        or snapshot["schema_version"] != "hispa-repair-mujoco-cache/v1"
        or snapshot["mujoco_version"] != mj.__version__
        or np.any(model.sensor_noise)
    ):
        raise RepairError("physics cache identity or checksum differs")
    scratch = mj.MjData(model)
    # Reuse integration's model/runtime/byte and finite-dynamics validation.
    restore_integration(
        model,
        scratch,
        snapshot["integration"],
        expected_hash=canonical_json_hash(snapshot["integration"]),
        **identity,
    )
    seed = decode(snapshot["evaluation_seed"])
    spec = mj.mjtState.mjSTATE_INTEGRATION
    if (
        not isinstance(seed, np.ndarray)
        or seed.dtype != np.dtype("float64")
        or seed.shape != (mj.mj_stateSize(model, spec),)
    ):
        raise RepairError("physics evaluation seed shape or dtype differs")
    mj.mj_setState(model, scratch, seed, spec)
    mj.mj_forward(model, scratch)
    if any(w.number for w in scratch.warning):
        raise RepairError("evaluation seed dynamics issued a warning")
    layout = {name: int(getattr(scratch, name)) for name in LAYOUT}
    if (
        not isinstance(snapshot["layout"], dict)
        or any(type(v) is not int for v in snapshot["layout"].values())
        or snapshot["layout"] != layout
    ):
        raise RepairError("physics cache allocation layout differs")
    prepared = []
    for section, target in (("arrays", scratch), ("contacts", scratch.contact)):
        arrays = _active_arrays(target)
        records = snapshot[section]
        if not isinstance(records, dict) or set(records) != set(arrays):
            raise RepairError("physics cache field coverage differs")
        for name, destination in arrays.items():
            value = decode(records[name])
            if (
                not isinstance(value, np.ndarray)
                or value.dtype != destination.dtype
                or value.shape != destination.shape
                or not np.isfinite(value).all()
            ):
                raise RepairError("physics cache field shape/dtype differs: " + name)
            if value.dtype.kind in "biu" and not np.array_equal(value, destination):
                # Never feed arbitrary native indices, arena layouts or pointers
                # to C. Only bounded solver status and integration flags vary.
                if section == "arrays" and name == "efc_state":
                    if np.any((value < 0) | (value > 4)):
                        raise RepairError("invalid constraint solver state")
                elif section == "arrays" and name == "eq_active":
                    if not np.array_equal(
                        value, decode(snapshot["integration"]["fields"][name])
                    ):
                        raise RepairError("equality flags contradict integration")
                elif section == "arrays" and name in {"solver_niter", "solver_nnz"}:
                    if np.any(value < 0):
                        raise RepairError("invalid solver diagnostic counter")
                else:
                    raise RepairError("native cache topology differs: " + name)
            prepared.append((destination, value))
    for destination, value in prepared:
        destination[...] = value
    # Cached floats must not contradict the independently checked live inputs.
    for name, value in snapshot["integration"]["fields"].items():
        if name == "time":
            scratch.time = decode(value)
        elif encode(getattr(scratch, name)) != value:
            raise RepairError("cache contradicts integration input: " + name)
    return scratch


def restore_cache(tracker, snapshot, *, expected_hash, **identity):
    scratch = prepare_cache(
        tracker.sim.model._model, snapshot, expected_hash=expected_hash, **identity
    )
    tracker.sim.data._data = scratch
    tracker.seed = decode(snapshot["evaluation_seed"])

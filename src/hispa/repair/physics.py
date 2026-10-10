"""Pinned MuJoCo integration state, including controls and warmstart.

This component does not stand in for robot controllers, observation caches,
policy history or runtime attestation. No physical gate decision is issued.
"""

from __future__ import annotations

import hashlib

import numpy as np

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.numerical import decode, encode
from hispa.repair.protocol import RepairError, digest


FIELDS = (
    "time",
    "qpos",
    "qvel",
    "act",
    "ctrl",
    "qacc_warmstart",
    "mocap_pos",
    "mocap_quat",
    "qfrc_applied",
    "xfrc_applied",
    "eq_active",
    "userdata",
    "plugin_state",
)


def inactive_workspace(model):
    """Pinned mjdata.h solver workspaces not initialized for these options.

    This concerns transient MjData only, never model/package payload hashing.
    Native state read by the active solver/integrator is always retained.
    """
    mj = _mujoco(model)
    names = set()
    if model.opt.solver != mj.mjtSolver.mjSOL_PGS:
        names.update({"efc_AR", "efc_AR_colind", "efc_AR_rowadr", "efc_AR_rownnz"})
    if not mj.mj_isSparse(model):
        names.update(
            {
                "efc_J_colind",
                "efc_J_rowadr",
                "efc_J_rownnz",
                "efc_J_rowsuper",
                "efc_JT",
                "efc_JT_colind",
                "efc_JT_rowadr",
                "efc_JT_rownnz",
                "efc_JT_rowsuper",
            }
        )
    if model.opt.integrator == mj.mjtIntegrator.mjINT_EULER:
        names.update({"qDeriv", "qLU"})
    return names


def _mujoco(model):
    import mujoco

    if mujoco.__version__ != "3.2.3":
        raise RepairError("integration exporter requires mujoco==3.2.3")
    if model.nplugin:
        raise RepairError("plugin internal state has no qualified exporter")
    for name in (
        "control",
        "passive",
        "sensor",
        "time",
        "act_dyn",
        "act_gain",
        "act_bias",
        "contactfilter",
    ):
        getter = getattr(mujoco, "get_mjcb_" + name)
        if getter() is not None:
            raise RepairError("custom MuJoCo callback state is unsupported: " + name)
    return mujoco


def _model_records_hash(records):
    """Preserve legacy canonical JSON bytes without escaping large known hex.

    Values originate solely from numerical.encode or bytes.hex above. No digest
    cache, field exclusion, quantization or executable-payload exclusion occurs.
    """
    import json

    result = hashlib.sha256()

    def small(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()

    def value(record):
        if type(record) is dict and set(record) == {"scalar"}:
            result.update(b'{"scalar":')
            value(record["scalar"])
            result.update(b'}')
        elif type(record) is dict and set(record) == {"array"}:
            array = record["array"]
            result.update(b'{"array":{"dtype":')
            result.update(small(array["dtype"]))
            result.update(b',"hex":"')
            # encode() generated this exact lowercase hex. It contains no JSON
            # escapes; update its UTF-8 bytes without JSON's second full scan.
            result.update(array["hex"].encode("ascii"))
            result.update(b'","shape":')
            result.update(small(array["shape"]))
            result.update(b'}}')
        else:
            result.update(small(record))

    result.update(b'{')
    for index, key in enumerate(sorted(records)):
        if index:
            result.update(b',')
        result.update(small(key))
        result.update(b':')
        value(records[key])
    result.update(b'}')
    return result.hexdigest()


def model_fingerprint(model) -> str:
    """Hash compiled numerical model and options, not just its source XML."""
    _mujoco(model)
    records = {}
    for prefix, obj in (("model", model), ("options", model.opt)):
        for name in dir(obj):
            if name.startswith("_"):
                continue
            value = getattr(obj, name)
            if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
                records[prefix + "." + name] = encode(value)
            elif isinstance(value, (int, float, np.integer, np.floating)):
                records[prefix + "." + name] = encode(value)
            elif isinstance(value, bytes):
                records[prefix + "." + name] = value.hex()
    return _model_records_hash(records)


def export_integration(
    model, data, *, model_xml: str, source_commit: str, runtime_hash: str
) -> dict:
    if (
        not digest(source_commit, 40)
        or not digest(runtime_hash)
        or not isinstance(model_xml, str)
        or not model_xml
    ):
        raise RepairError("integration identity is unresolved")
    mj = _mujoco(model)
    if data.model is not model:
        raise RepairError("MuJoCo model/data pairing differs")
    spec = mj.mjtState.mjSTATE_INTEGRATION
    vector = np.empty(mj.mj_stateSize(model, spec), dtype=np.float64)
    mj.mj_getState(model, data, vector, spec)
    return {
        "schema_version": "hispa-repair-mujoco-integration/v1",
        "mujoco_version": mj.__version__,
        "source_commit": source_commit,
        "runtime_hash": runtime_hash,
        "model_xml_hash": hashlib.sha256(model_xml.encode()).hexdigest(),
        "compiled_model_hash": model_fingerprint(model),
        "state_spec": int(spec),
        "integration": encode(vector),
        "fields": {name: encode(getattr(data, name)) for name in FIELDS},
    }


def restore_integration(
    model,
    data,
    snapshot: dict,
    *,
    expected_hash: str,
    model_xml: str,
    source_commit: str,
    runtime_hash: str,
) -> None:
    """Validate all bytes in scratch data before mutating the destination.

    Forward rebuilds derived quantities. Reapply integration inputs afterwards,
    because forward may overwrite solver warmstart. Do not update observations.
    """
    if not digest(expected_hash) or canonical_json_hash(snapshot) != expected_hash:
        raise RepairError("integration payload checksum differs")
    fields = {
        "schema_version",
        "mujoco_version",
        "source_commit",
        "runtime_hash",
        "model_xml_hash",
        "compiled_model_hash",
        "state_spec",
        "integration",
        "fields",
    }
    mj = _mujoco(model)
    if data.model is not model:
        raise RepairError("MuJoCo model/data pairing differs")
    if set(snapshot) != fields or (
        snapshot["schema_version"] != "hispa-repair-mujoco-integration/v1"
        or snapshot["mujoco_version"] != mj.__version__
        or snapshot["source_commit"] != source_commit
        or snapshot["runtime_hash"] != runtime_hash
        or not digest(source_commit, 40)
        or not digest(runtime_hash)
        or snapshot["model_xml_hash"] != hashlib.sha256(model_xml.encode()).hexdigest()
        or snapshot["compiled_model_hash"] != model_fingerprint(model)
        or type(snapshot["state_spec"]) is not int
        or snapshot["state_spec"] != int(mj.mjtState.mjSTATE_INTEGRATION)
        or not isinstance(snapshot["fields"], dict)
        or set(snapshot["fields"]) != set(FIELDS)
    ):
        raise RepairError("integration source, model or runtime identity differs")
    vector = decode(snapshot["integration"])
    if (
        not isinstance(vector, np.ndarray)
        or vector.dtype != np.dtype("float64")
        or vector.shape != (mj.mj_stateSize(model, snapshot["state_spec"]),)
    ):
        raise RepairError("integration vector shape or dtype differs")
    scratch = mj.MjData(model)
    mj.mj_setState(model, scratch, vector, snapshot["state_spec"])
    for name in FIELDS:
        if encode(getattr(scratch, name)) != snapshot["fields"][name]:
            raise RepairError("named integration field contradicts vector: " + name)
    mj.mj_forward(model, scratch)
    inactive = inactive_workspace(model)
    for name in dir(scratch):
        if name.startswith("_") or name in inactive:
            continue
        value = getattr(scratch, name)
        if (
            isinstance(value, np.ndarray)
            and value.dtype.kind in "biuf"
            and not np.isfinite(value).all()
        ):
            raise RepairError("rebuilt dynamics are non-finite: " + name)
    if any(warning.number for warning in scratch.warning):
        raise RepairError("rebuilt dynamics issued a MuJoCo warning")
    mj.mj_setState(model, scratch, vector, snapshot["state_spec"])
    # Python 3.2.3 exposes no mj_copyData. Rebuild the verified destination too.
    mj.mj_setState(model, data, vector, snapshot["state_spec"])
    mj.mj_forward(model, data)
    mj.mj_setState(model, data, vector, snapshot["state_spec"])

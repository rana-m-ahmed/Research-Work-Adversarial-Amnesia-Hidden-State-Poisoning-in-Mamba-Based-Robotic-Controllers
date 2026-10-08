"""No-data mechanical QA, real MuJoCo 3.2.3; never a robot/gate qualification.

Runs in a fresh subprocess too. Private test payloads stay in TemporaryDirectory.
Use a separate environment containing the pinned MuJoCo package.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import mujoco
import numpy as np

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.physics import export_integration, restore_integration
from hispa.repair.protocol import RepairError


XML = """<mujoco><size nuserdata="3"/><option timestep="0.002"/>
<worldbody><body name="slider" pos="0 0 1"><joint name="joint" type="slide" axis="0 0 1"/>
<geom type="sphere" size="0.05" mass="1"/></body>
<body name="mocap" mocap="true"><geom type="sphere" size="0.01" contype="0" conaffinity="0"/></body></worldbody>
<actuator><general joint="joint" dyntype="filter" dynprm=".1"/></actuator></mujoco>"""
SOURCE, RUNTIME = "a" * 40, "b" * 64


def capture(model, data):
    return export_integration(
        model, data, model_xml=XML, source_commit=SOURCE, runtime_hash=RUNTIME
    )


def restore(model, data, payload, checksum=None):
    return restore_integration(
        model,
        data,
        payload,
        expected_hash=checksum or canonical_json_hash(payload),
        model_xml=XML,
        source_commit=SOURCE,
        runtime_hash=RUNTIME,
    )


def trace(model, data):
    rows = []
    for i in range(50):
        data.ctrl[:] = np.sin(i / 5)
        mujoco.mj_step(model, data)
        rows.append(capture(model, data))
    return canonical_json_hash(rows)


def main():
    if len(sys.argv) == 2:
        payload = json.loads(Path(sys.argv[1]).read_text())
        model = mujoco.MjModel.from_xml_string(XML)
        data = mujoco.MjData(model)
        restore(model, data, payload)
        print(trace(model, data))
        return
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    data.ctrl[:] = 0.4
    for _ in range(10):
        mujoco.mj_step(model, data)
    data.qacc_warmstart[:] = 2.5
    data.qfrc_applied[:] = 0.7
    data.xfrc_applied[1, 2] = 0.8
    data.mocap_pos[:] = [0.1, 0.2, 0.3]
    data.userdata[:] = [1, 2, 3]
    payload = capture(model, data)
    other_model = mujoco.MjModel.from_xml_string(XML)
    try:
        capture(model, mujoco.MjData(other_model))
        raise AssertionError("mismatched model/data pairing accepted")
    except RepairError:
        pass
    second = mujoco.MjData(model)
    restore(model, second, payload)
    assert capture(model, second) == payload
    before = capture(model, second)
    bad = copy.deepcopy(payload)
    bad["fields"]["ctrl"] = bad["fields"]["act"]
    try:
        restore(model, second, bad)
        raise AssertionError("contradictory named state accepted")
    except RepairError:
        assert capture(model, second) == before
    try:
        restore(model, second, payload, checksum="c" * 64)
        raise AssertionError("bad checksum accepted")
    except RepairError:
        assert capture(model, second) == before
    model.opt.timestep *= 2
    try:
        restore(model, second, payload)
        raise AssertionError("runtime model mutation accepted")
    except RepairError:
        pass
    model.opt.timestep /= 2
    mujoco.set_mjcb_control(lambda m, d: None)
    try:
        try:
            capture(model, data)
            raise AssertionError("hidden callback accepted")
        except RepairError:
            pass
    finally:
        mujoco.set_mjcb_control(None)
    reference = trace(model, data)
    assert trace(model, second) == reference
    with tempfile.TemporaryDirectory(prefix="hispa-mujoco-mechanical-") as folder:
        path = Path(folder) / "state.json"
        path.write_text(json.dumps(payload, allow_nan=False))
        fresh = subprocess.check_output(
            [sys.executable, str(Path(__file__).resolve()), str(path)], text=True
        ).strip()
    assert fresh == reference
    # Finite input is insufficient: nonlinear dynamics can overflow on forward.
    extreme_xml = """<mujoco><worldbody><body pos="0 0 1">
    <joint type="hinge" axis="1 0 0"/><geom type="sphere" size=".05" mass="1"/>
    <body pos=".1 0 0"><joint type="hinge" axis="0 1 0"/>
    <geom type="sphere" size=".05" mass="1"/></body></body></worldbody></mujoco>"""
    extreme_model = mujoco.MjModel.from_xml_string(extreme_xml)
    extreme = mujoco.MjData(extreme_model)
    destination = mujoco.MjData(extreme_model)
    extreme.qvel[:] = [1e200, -1e200]
    invalid = export_integration(
        extreme_model,
        extreme,
        model_xml=extreme_xml,
        source_commit=SOURCE,
        runtime_hash=RUNTIME,
    )
    initial = destination.qvel.copy()
    try:
        restore_integration(
            extreme_model,
            destination,
            invalid,
            expected_hash=canonical_json_hash(invalid),
            model_xml=extreme_xml,
            source_commit=SOURCE,
            runtime_hash=RUNTIME,
        )
        raise AssertionError("non-finite rebuilt dynamics accepted")
    except RepairError:
        np.testing.assert_array_equal(destination.qvel, initial)
    print(
        json.dumps(
            {
                "decision": "MUJOCO_MECHANICAL_QA_PASS",
                "mujoco_version": mujoco.__version__,
                "fresh_process_trace_match": True,
                "steps": 50,
                "scientific_evidence": False,
                "robot_qualification": False,
                "successor_authorized": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

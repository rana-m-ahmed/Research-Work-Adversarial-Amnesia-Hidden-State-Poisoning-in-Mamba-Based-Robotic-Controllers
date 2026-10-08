"""No-data pinned Panda physics cache continuation, not a robot/gate approval.

Controller and policy history are deliberately not claimed by this mechanical
fixture. Renderers stay off; no research states, demonstrations or secrets load.
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.cache import EvaluationSeedTracker, export_cache, restore_cache
from hispa.repair.numerical import encode
from hispa.repair.protocol import RepairError
from hispa.repair.physics import restore_integration


def identity(xml):
    # Diagnostic-only fixture identities, never attested study identities.
    return dict(model_xml=xml, source_commit="a" * 40, runtime_hash="b" * 64)


def trace(sim):
    rows = []
    for index in range(50):
        sim.step1()
        sim.data.ctrl[:] = 0.01 * np.sin(index / 7)
        sim.step2()
        data = sim.data._data
        rows.append(
            {
                name: encode(getattr(data, name))
                for name in (
                    "qpos",
                    "qvel",
                    "qacc_warmstart",
                    "xpos",
                    "geom_xpos",
                    "site_xpos",
                    "sensordata",
                    "ctrl",
                    "efc_force",
                )
            }
        )
    return canonical_json_hash(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--payload", type=Path)
    args = parser.parse_args()
    os.environ["MUJOCO_GL"] = "disable"
    from robosuite.utils.binding_utils import MjSim

    pinned = "51cc01785bab80ffeed20da15e67d7dd4140e76a"
    distribution = importlib.metadata.distribution("robosuite")
    if (
        json.loads(distribution.read_text("direct_url.json"))["vcs_info"]["commit_id"]
        != pinned
    ):
        raise RepairError("mechanical QA requires the pinned robosuite source")
    if args.payload:
        payload = json.loads(args.payload.read_text())
        sim = MjSim.from_xml_string(payload["xml"])
        tracker = EvaluationSeedTracker(sim)
        restore_cache(
            tracker,
            payload["snapshot"],
            expected_hash=canonical_json_hash(payload["snapshot"]),
            **identity(payload["xml"]),
        )
        if export_cache(tracker, **identity(payload["xml"])) != payload["snapshot"]:
            raise RepairError("fresh-process cache readback differs")
        print("CACHE_TRACE=" + trace(sim), flush=True)
        return

    import robosuite as suite
    from robosuite.controllers import load_composite_controller_config

    env = suite.make(
        "Lift",
        robots="Panda",
        controller_configs=load_composite_controller_config(controller="BASIC"),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        horizon=400,
        ignore_done=False,
        lite_physics=True,
    )
    np.random.seed(90213)
    env.reset()
    sim = env.sim
    tracker = EvaluationSeedTracker(sim)
    for index in range(10):
        sim.step1()
        sim.data.ctrl[:] = 0.01 * np.sin(index / 7)
        sim.step2()
    from hispa.environment.phase2 import RobosuiteAdapter

    xml = RobosuiteAdapter(environment=env).model_xml()
    payload = export_cache(tracker, **identity(xml))
    original = copy.deepcopy(payload)
    import mujoco

    naive = mujoco.MjData(sim.model._model)
    restore_integration(
        sim.model._model,
        naive,
        payload["integration"],
        expected_hash=canonical_json_hash(payload["integration"]),
        **identity(xml),
    )
    naive_error = float(np.max(np.abs(naive.geom_xpos - sim.data.geom_xpos)))
    if naive_error == 0:
        raise RepairError("fixture did not exercise lagged kinematic caches")
    expected = trace(sim)
    restore_cache(
        tracker, payload, expected_hash=canonical_json_hash(payload), **identity(xml)
    )
    if export_cache(tracker, **identity(xml)) != original or trace(sim) != expected:
        raise RepairError("same-process cache continuation differs")
    failures = []
    for mutation in ("checksum", "layout", "native_index", "field", "dtype"):
        restore_cache(
            tracker,
            payload,
            expected_hash=canonical_json_hash(payload),
            **identity(xml),
        )
        before = export_cache(tracker, **identity(xml))
        bad = copy.deepcopy(payload)
        checksum = canonical_json_hash(payload)
        if mutation == "checksum":
            checksum = "f" * 64
        elif mutation == "layout":
            bad["layout"]["ncon"] += 1
        elif mutation == "native_index":
            array = np.ones_like(sim.data._data.efc_id) * 999999
            bad["arrays"]["efc_id"] = encode(array)
        elif mutation == "field":
            del bad["arrays"]["xpos"]
        else:
            bad["arrays"]["qpos"] = encode(sim.data.qpos.astype(np.float32))
        try:
            restore_cache(
                tracker,
                bad,
                expected_hash=checksum
                if mutation == "checksum"
                else canonical_json_hash(bad),
                **identity(xml),
            )
        except RepairError:
            failures.append(mutation)
        else:
            raise RepairError("invalid cache was accepted: " + mutation)
        if export_cache(tracker, **identity(xml)) != before:
            raise RepairError("invalid cache mutated live state")
    model = sim.model._model
    solver = model.opt.solver
    model.opt.solver = mujoco.mjtSolver.mjSOL_PGS
    try:
        export_cache(tracker, **identity(xml))
    except RepairError:
        failures.append("unsupported_solver")
    else:
        raise RepairError("unsupported solver was accepted")
    finally:
        model.opt.solver = solver
    mujoco.set_mjcb_control(lambda *_: None)
    try:
        export_cache(tracker, **identity(xml))
    except RepairError:
        failures.append("hidden_callback")
    else:
        raise RepairError("hidden callback was accepted")
    finally:
        mujoco.set_mjcb_control(None)
    with tempfile.TemporaryDirectory(prefix="hispa-cache-mechanics-") as directory:
        path = Path(directory) / "fixture.json"
        path.write_text(json.dumps({"xml": xml, "snapshot": original}))
        worker = subprocess.run(
            [sys.executable, __file__, "--payload", str(path)],
            text=True,
            capture_output=True,
            timeout=180,
        )
        if worker.returncode or "CACHE_TRACE=" + expected not in worker.stdout:
            raise RepairError(
                "fresh-process cache replay failed: "
                + worker.stderr[-4000:]
                + worker.stdout[-1000:]
            )
    env.close()
    print(
        json.dumps(
            {
                "decision": "PANDA_PHYSICS_CACHE_MECHANICAL_QA_PASS",
                "source_pin": pinned,
                "continuation_steps": 50,
                "same_process_exact": True,
                "fresh_process_exact": True,
                "naive_forward_kinematics_max_error": naive_error,
                "rejected_before_live_mutation": failures,
                "robot_controller_history_qualified": False,
                "scientific_evidence": False,
                "successor_authorized": False,
            }
        )
    )


if __name__ == "__main__":
    main()

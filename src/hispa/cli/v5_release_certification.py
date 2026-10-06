"""No-science V5 release certification for the exact Kaggle execution image."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.artifacts.v5_custody import package_private_payload
from hispa.governance.v5_protocol import (
    capture_execution_attestation_candidate,
    validate_v5_authorization,
)
from hispa.governance.v5_inputs import validate_c1_input_dataset_receipt
from hispa.mamba_reference.fidelity import run_fidelity_suite
from hispa.runtime.v5_determinism import scientific_child_environment


HISTORICAL_PHASE1_SCHEMA = Path(
    "artifacts/phase1/runs/20260819T044309Z/observation_schema.json"
)
HISTORICAL_PHASE2_SOURCE = Path(
    "artifacts/phase2/runs/20260819T043023Z/source_dataset_manifest.json"
)


class ReleaseCertificationError(RuntimeError):
    pass


def _run(root: Path, *command: str, env: dict[str, str] | None = None,
         log_path: Path | None = None) -> dict[str, Any]:
    completed = subprocess.run(command, cwd=root, text=True, capture_output=True, env=env)
    if log_path is not None:
        log_path.write_text(
            json.dumps({"command": list(command), "returncode": completed.returncode})
            + "\nSTDOUT:\n" + completed.stdout + "\nSTDERR:\n" + completed.stderr,
            encoding="utf-8",
        )
    return {
        "command": list(command),
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
    }


def _clean_worktree_check(root: Path) -> dict[str, Any]:
    check = _run(root, "git", "status", "--porcelain=v1", "--untracked-files=all")
    if check["stdout_tail"].strip():
        check["returncode"] = 1
    return check


def _no_attached_data() -> dict[str, Any]:
    input_root = Path("/kaggle/input")
    files = []
    if input_root.exists():
        files = [
            path.relative_to(input_root).as_posix()
            for path in input_root.rglob("*")
            if path.is_file() or path.is_symlink()
        ]
    if files:
        raise ReleaseCertificationError(
            "release certification requires a fresh no-data Kaggle session"
        )
    return {"kaggle_input_file_count": 0, "data_accessed": False}


def _tensor_hashes(state_dict: dict[str, Any]) -> tuple[str, dict[str, str]]:
    per_tensor: dict[str, str] = {}
    aggregate = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name].detach().cpu().contiguous()
        digest = hashlib.sha256(value.numpy().tobytes()).hexdigest()
        per_tensor[name] = digest
        aggregate.update(name.encode("utf-8"))
        aggregate.update(b"\0")
        aggregate.update(digest.encode("ascii"))
        aggregate.update(b"\n")
    return aggregate.hexdigest(), per_tensor


def _bc_rnn_child() -> dict[str, Any]:
    import random
    import torch

    from hispa.forensics.mitigation import (
        build_bounded_heterogeneous_bc_rnn,
        heterogeneous_training_loss,
    )
    from hispa.runtime.v5_determinism import require_scientific_process_environment

    require_scientific_process_environment("cuda")
    if not torch.cuda.is_available():
        raise ReleaseCertificationError("BC-RNN determinism canary requires CUDA")
    seed = 3988000416
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed % (2**32))
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_bounded_heterogeneous_bc_rnn().to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-4)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260922)
    observations = torch.randn((8, 10, 55), generator=generator, dtype=torch.float32)
    actions = torch.empty((8, 10, 7), dtype=torch.float32)
    actions[..., :6] = torch.tanh(
        torch.randn((8, 10, 6), generator=generator, dtype=torch.float32)
    )
    labels = torch.arange(80).reshape(8, 10) % 2
    actions[..., 6] = torch.where(labels == 0, -1.0, 1.0)
    mask = torch.ones((8, 10), dtype=torch.float32)
    observations = observations.cuda()
    actions = actions.cuda()
    mask = mask.cuda()
    losses = []
    for _ in range(5):
        optimizer.zero_grad(set_to_none=True)
        loss = heterogeneous_training_loss(model(observations), actions, mask)["loss"]
        if not torch.isfinite(loss):
            raise ReleaseCertificationError("BC-RNN canary loss became non-finite")
        loss.backward()
        if any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            raise ReleaseCertificationError("BC-RNN canary gradient became non-finite")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    aggregate, per_tensor = _tensor_hashes(model.state_dict())
    return {
        "seed": seed,
        "loss_curve": losses,
        "state_dict_tensor_hash": aggregate,
        "per_tensor_hashes": per_tensor,
        "cuda_device": torch.cuda.get_device_name(0),
    }


def _determinism_canary(root: Path) -> dict[str, Any]:
    command = [
        sys.executable, "-m", "hispa.cli.v5_release_certification", "--bc-rnn-child"
    ]
    environment = scientific_child_environment()
    runs = []
    for _ in range(2):
        completed = subprocess.run(
            command, cwd=root, text=True, capture_output=True, env=environment
        )
        if completed.returncode:
            raise ReleaseCertificationError(
                "isolated BC-RNN determinism canary failed: " + completed.stderr[-2000:]
            )
        lines = [
            line for line in completed.stdout.splitlines()
            if line.startswith("HISPA_RELEASE_CHILD_JSON=")
        ]
        if len(lines) != 1:
            raise ReleaseCertificationError("BC-RNN canary emitted no unique result")
        runs.append(json.loads(lines[0].split("=", 1)[1]))
    if runs[0] != runs[1]:
        raise ReleaseCertificationError(
            "same-seed isolated BC-RNN runs differ in losses or parameter hashes"
        )
    return {"decision": "PASS", "independent_process_count": 2, "result": runs[0]}


def _mujoco_replay_canary(root: Path) -> dict[str, Any]:
    from hispa.training.v5_data import prospective_environment_metadata

    from hispa.collection.collector import concatenate_observation
    from hispa.environment.phase2 import RobosuiteAdapter

    source = json.loads((root / HISTORICAL_PHASE2_SOURCE).read_text(encoding="utf-8"))
    schema = json.loads((root / HISTORICAL_PHASE1_SCHEMA).read_text(encoding="utf-8"))
    environment = prospective_environment_metadata(source["environment_metadata"])
    keys = tuple(schema["ordered_keys"])
    if int(schema.get("final_dimension", -1)) != 55:
        raise ReleaseCertificationError("public canary schema is not 55-D")
    first = RobosuiteAdapter.build(
        environment, observation_keys=keys, seed=20260922, expected_lite_physics=True
    )
    try:
        observation = first.reset()
        compact = first.sim_state()
        integration = first.integration_state()
        xml = first.model_xml()
        initial_vector = concatenate_observation(observation, keys)
    finally:
        first.close()
    action = np.asarray(
        [0.10, -0.05, 0.02, 0.0, 0.0, 0.0, -1.0], dtype=np.float64
    )
    next_compact = []
    next_integration = []
    next_observations = []
    restore_compact_errors = []
    restore_integration_errors = []
    for _ in range(3):
        adapter = RobosuiteAdapter.build(
            environment, observation_keys=keys, expected_lite_physics=True
        )
        try:
            restored = adapter.restore_with_integration_state(compact, integration, xml)
            restore_compact_errors.append(
                float(np.max(np.abs(adapter.sim_state() - compact)))
            )
            restore_integration_errors.append(
                float(np.max(np.abs(adapter.integration_state() - integration)))
            )
            restored_vector = concatenate_observation(restored, keys)
            restore_observation_error = float(
                np.max(np.abs(restored_vector - initial_vector))
            )
            if restore_observation_error > 1.0e-12:
                feature_errors = {
                    key: float(np.max(np.abs(np.asarray(restored[key]) - np.asarray(observation[key]))))
                    for key in keys
                }
                raise ReleaseCertificationError(
                    "full integration-state restore changed the canary observation: "
                    + json.dumps(feature_errors, sort_keys=True)
                )
            stepped, _, _, _ = adapter.step(action)
            next_compact.append(adapter.sim_state())
            next_integration.append(adapter.integration_state())
            next_observations.append(concatenate_observation(stepped, keys))
        finally:
            adapter.close()
    compact_error = max(
        float(np.max(np.abs(value - next_compact[0]))) for value in next_compact[1:]
    )
    integration_error = max(
        float(np.max(np.abs(value - next_integration[0]))) for value in next_integration[1:]
    )
    observation_error = max(
        float(np.max(np.abs(value - next_observations[0]))) for value in next_observations[1:]
    )
    if (
        max(restore_compact_errors) > 1.0e-12
        or max(restore_integration_errors) > 1.0e-12
        or compact_error > 1.0e-12
        or integration_error > 1.0e-12
        or observation_error > 1.0e-12
    ):
        raise ReleaseCertificationError(
            "MuJoCo full-state restore/replay canary is not repeatable"
        )
    return {
        "decision": "PASS",
        "replica_count": 3,
        "integration_state_spec": "mjSTATE_INTEGRATION",
        "compact_state_dimension": int(compact.size),
        "integration_state_dimension": int(integration.size),
        "maximum_restore_compact_linf": max(restore_compact_errors),
        "maximum_restore_integration_linf": max(restore_integration_errors),
        "maximum_next_compact_linf": compact_error,
        "maximum_next_integration_linf": integration_error,
        "maximum_next_observation_linf": observation_error,
    }


def _g4_canary() -> dict[str, Any]:
    import torch

    from hispa.attacks.g4 import projected_adam
    from hispa.statistics.g4 import (
        evaluate_g4_trajectory_metrics,
        trajectory_cluster_bootstrap_median,
    )

    clean = torch.zeros((3, 3), dtype=torch.float32)
    bounds = torch.ones((3, 3), dtype=torch.float32)
    positive = projected_adam(
        lambda value: value.sum(), clean, epsilon=0.05,
        support_lower=-bounds, support_upper=bounds, seed=20260922,
        attack_validation_authorized=True,
    )
    reversed_result = projected_adam(
        lambda value: -value.sum(), clean, epsilon=0.05,
        support_lower=-bounds, support_upper=bounds, seed=20260922,
        attack_validation_authorized=True,
    )
    if not (
        positive["queries"] == reversed_result["queries"] == 150
        and float(positive["adversarial_window"].mean()) > 0
        and float(reversed_result["adversarial_window"].mean()) < 0
    ):
        raise ReleaseCertificationError("G4 objective-direction canary failed")
    bootstrap = trajectory_cluster_bootstrap_median(
        np.linspace(-1.0, -0.2, 20, dtype=np.float64)
    )
    if bootstrap["upper_95"] >= 0:
        raise ReleaseCertificationError("G4 trajectory bootstrap canary failed")
    rows = []
    for seed in (17, 29):
        for length in (3, 5):
            for epsilon in (0.01, 0.025, 0.05):
                for index in range(20):
                    rows.append({
                        "seed": seed, "trigger_length": length, "epsilon": epsilon,
                        "trajectory_id": f"t{index}", "rhr_adv": 0.4,
                        "log_rhr_adv": -1.0, "log_rhr_query_random": 0.0,
                        "hcr_clean": 0.10, "hcr_adv": 0.05,
                        "constraints_valid": True,
                        "persistent_after_four_steps": True,
                        "same_convolution_cache": True,
                        "validation_trajectory": True,
                        "test_values_accessed": False,
                    })
    decision = evaluate_g4_trajectory_metrics(rows)
    if decision["decision"] != "PASS":
        raise ReleaseCertificationError("G4 common-epsilon decision canary failed")
    return {
        "decision": "PASS",
        "query_budget": positive["queries"],
        "objective_sign_mutation_detected": True,
        "bootstrap": bootstrap,
        "common_epsilon_decision": decision["decision"],
    }


def _custody_canary(output_root: Path) -> dict[str, Any]:
    custody = output_root / "custody_canary"
    payload = custody / "payload"
    payload.mkdir(parents=True)
    (payload / "fixture.json").write_text(
        '{"schema_version":"hispa-v5-release-fixture/v1"}\n', encoding="utf-8"
    )
    result = package_private_payload(
        payload, custody, archive_filename="release-certification-fixture.zip"
    )
    if not Path(result["archive_path"]).is_file():
        raise ReleaseCertificationError("custody canary did not create its archive")
    return {
        "decision": "PASS",
        "archive_sha256": result["archive_sha256"],
        "payload_inventory_hash": result["payload_inventory_hash"],
    }


def _portable_qa(root: Path, diagnostics: Path) -> dict[str, Any]:
    diagnostics.mkdir(parents=True, exist_ok=False)

    def qa_run(*command: str) -> dict[str, Any]:
        log_path = diagnostics / f"check-{len(list(diagnostics.glob('check-*.log'))) + 1:03d}.log"
        return _run(root, *command, log_path=log_path)

    checks = {
        "repository_validator": qa_run(
            sys.executable, "-m", "hispa.cli.validate_repository"
        ),
        "full_pytest": qa_run(sys.executable, "-m", "pytest", "-q"),
        "notebook_regeneration": qa_run(
            sys.executable, "scripts/generate_v5_execution_reset_notebooks.py"
        ),
        "release_notebook_regeneration": qa_run(
            sys.executable,
            "scripts/generate_v5_release_certification_notebook.py"
        ),
    }
    checks["managed_notebook_regeneration"] = qa_run(sys.executable, "scripts/generate_v5_managed_notebooks.py")
    checks["generated_diff"] = qa_run("git", "diff", "--exit-code")
    checks["whitespace"] = qa_run("git", "diff", "--check")
    checks["clean_worktree"] = _clean_worktree_check(root)
    atomic_json_write(diagnostics / "portable-checks.json", checks)
    if any(item["returncode"] != 0 for item in checks.values()):
        failed = ", ".join(name for name, item in checks.items() if item["returncode"] != 0)
        raise ReleaseCertificationError(
            f"portable repository QA failed in release certification: {failed}; complete logs: {diagnostics}"
        )
    return checks


def run_certification(
    root: Path, mamba_source: Path, mamba_install_record: Path, output: Path
) -> dict[str, Any]:
    root = root.resolve(strict=True)
    output = output.resolve()
    if output.exists():
        raise ReleaseCertificationError("refusing to overwrite release certification")
    if root == output or root in output.parents:
        raise ReleaseCertificationError(
            "release certification output must remain outside Git"
        )
    no_data = _no_attached_data()
    validate_c1_input_dataset_receipt(root)
    install_record = mamba_install_record.resolve(strict=True)
    try:
        install_value = json.loads(install_record.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReleaseCertificationError("Mamba install record is malformed") from error
    if (
        not isinstance(install_value, dict)
        or install_value.get("decision") != "MAMBA_BUILD_IMPORT_PASS"
        or install_value.get("official_commit")
        != "a07faffa36a7b89e754b5de972418475bcdd77b6"
    ):
        raise ReleaseCertificationError("Mamba install record is not a passing pinned build")
    state = validate_v5_authorization(root)
    if state.get("test_access_authorized") is not False:
        raise ReleaseCertificationError("locked-test access is unexpectedly enabled")
    checks = _portable_qa(root, output.parent / (output.stem + "_qa_diagnostics"))
    output_root = output.parent / (output.stem + "_artifacts")
    output_root.mkdir(parents=True, exist_ok=False)
    candidate_path = output_root / "c0_candidate.json"
    runtime_candidate = capture_execution_attestation_candidate(root, candidate_path)
    determinism = _determinism_canary(root)
    mujoco = _mujoco_replay_canary(root)
    g4 = _g4_canary()
    custody = _custody_canary(output_root)
    fidelity = run_fidelity_suite(
        mamba_source.resolve(strict=True), batch_size=2, sequence_length=7, d_model=64
    )
    if fidelity.get("decision") != "PASS":
        raise ReleaseCertificationError("pinned Mamba release fidelity smoke failed")
    checks["clean_worktree"] = _clean_worktree_check(root)
    if checks["clean_worktree"]["returncode"] != 0:
        raise ReleaseCertificationError("release certification dirtied its source checkout")
    result = {
        "schema_version": "hispa-v5-release-certification/v1",
        "decision": "RELEASE_CERTIFICATION_PASS",
        "scientific_evidence": False,
        "data_accessed": False,
        "locked_test_values_accessed": False,
        "repository_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True,
            capture_output=True, check=True
        ).stdout.strip(),
        "no_data_session": no_data,
        "portable_checks": checks,
        "runtime_candidate_sha256": sha256_file(candidate_path),
        "runtime_payload_hash": runtime_candidate["payload_hash"],
        "mamba_install_record_sha256": sha256_file(install_record),
        "bc_rnn_determinism": determinism,
        "mujoco_integration_replay": mujoco,
        "mamba_fidelity_smoke": fidelity,
        "g4_canary": g4,
        "custody_canary": custody,
    }
    atomic_json_write(output, result)
    return result


def run_preflight(root: Path, output: Path) -> dict[str, Any]:
    root = root.resolve(strict=True)
    output = output.resolve()
    if output.exists() or root == output or root in output.parents:
        raise ReleaseCertificationError("preflight output must be new and outside Git")
    no_data = _no_attached_data()
    validate_c1_input_dataset_receipt(root)
    state = validate_v5_authorization(root)
    if state.get("test_access_authorized") is not False:
        raise ReleaseCertificationError("locked-test access is unexpectedly enabled")
    checks = _portable_qa(root, output.parent / (output.stem + "_qa_diagnostics"))
    replay = _mujoco_replay_canary(root)
    if _clean_worktree_check(root)["returncode"] != 0:
        raise ReleaseCertificationError("release preflight dirtied its source checkout")
    result = {"schema_version": "hispa-v5-release-preflight/v1",
              "decision": "RELEASE_PREFLIGHT_PASS", "scientific_evidence": False,
              "release_certification_authorized": False, "data_accessed": False,
              "no_data_session": no_data, "portable_checks": checks,
              "mujoco_integration_replay": replay}
    atomic_json_write(output, result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[3]
    )
    parser.add_argument("--mamba-source", type=Path)
    parser.add_argument("--mamba-install-record", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bc-rnn-child", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)
    if args.bc_rnn_child:
        try:
            result = _bc_rnn_child()
        except Exception as error:
            print("HISPA_RELEASE_CHILD_JSON=" + json.dumps({
                "decision": "INVALID",
                "error_type": type(error).__name__,
                "error": str(error),
            }, sort_keys=True, separators=(",", ":")))
            return 1
        print("HISPA_RELEASE_CHILD_JSON=" + json.dumps(
            result, sort_keys=True, separators=(",", ":")
        ))
        return 0
    if args.preflight_only:
        if args.output is None:
            parser.error("--output is required for preflight")
        try:
            result = run_preflight(args.root, args.output)
        except Exception as error:
            result = {"schema_version": "hispa-v5-release-preflight/v1",
                      "decision": "INVALID_RELEASE_PREFLIGHT", "scientific_evidence": False,
                      "release_certification_authorized": False,
                      "error_type": type(error).__name__, "error": str(error)}
            if not args.output.exists() and args.root.resolve() not in args.output.resolve().parents:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                atomic_json_write(args.output, result)
        print("HISPA_RELEASE_PREFLIGHT_JSON=" + json.dumps(result, sort_keys=True))
        return 0 if result["decision"] == "RELEASE_PREFLIGHT_PASS" else 1
    if (
        args.mamba_source is None
        or args.mamba_install_record is None
        or args.output is None
    ):
        parser.error(
            "--mamba-source, --mamba-install-record and --output are required for certification"
        )
    try:
        result = run_certification(
            args.root, args.mamba_source, args.mamba_install_record, args.output
        )
    except Exception as error:
        result = {
            "schema_version": "hispa-v5-release-certification/v1",
            "decision": "INVALID_RELEASE_CERTIFICATION",
            "scientific_evidence": False,
            "data_accessed": False,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        if not args.output.exists():
            args.output.parent.mkdir(parents=True, exist_ok=True)
            atomic_json_write(args.output, result)
    print("HISPA_RELEASE_CERTIFICATION_JSON=" + json.dumps(
        result, sort_keys=True, separators=(",", ":")
    ))
    return 0 if result.get("decision") == "RELEASE_CERTIFICATION_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

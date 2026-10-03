"""Construct the reviewed V5 project-controlled Kaggle runtime deterministically.

This script intentionally does not rebuild Kaggle's CUDA / PyTorch base. It
constrains dependencies to the versions recorded in the reviewed V5 runtime
manifest, installs the source-pinned robotics packages, installs HiSPA with
--no-deps, and verifies dependency consistency.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import uuid
from pathlib import Path


ROBOSUITE = (
    "git+https://github.com/ARISE-Initiative/robosuite.git@"
    "51cc01785bab80ffeed20da15e67d7dd4140e76a"
)
ROBOMIMIC = (
    "git+https://github.com/ARISE-Initiative/robomimic.git@"
    "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9"
)


def _run(root: Path, command: list[str], stage: str) -> None:
    completed = subprocess.run(command, text=True, capture_output=True, errors="replace")
    log_root = root.parent / "hispa-v5-bootstrap-logs"
    log_root.mkdir(parents=True, exist_ok=True)
    log_path = log_root / (stage + "-" + uuid.uuid4().hex + ".log")
    log_path.write_text(
        "Python: " + sys.version + "\nCommand: " + json.dumps(command)
        + "\nSTDOUT:\n" + completed.stdout + "\nSTDERR:\n" + completed.stderr,
        encoding="utf-8",
    )
    print("BOOTSTRAP_LOG=" + str(log_path), flush=True)
    if completed.returncode:
        raise RuntimeError(
            stage + " failed; preserve the full installer log at " + str(log_path)
            + "\n" + (completed.stdout + "\n" + completed.stderr)[-12000:]
        )


def _validate_base_image(root: Path) -> None:
    import torch

    manifest = json.loads((root / "governance/v5/runtime_manifest.json").read_text(encoding="utf-8"))
    if str(torch.__version__) != manifest["pytorch_version"] or torch.version.cuda != manifest["cuda_runtime"]:
        raise RuntimeError(
            "Kaggle base PyTorch/CUDA differs from the reviewed runtime: detected "
            + str(torch.__version__) + "/" + str(torch.version.cuda)
            + ", required " + manifest["pytorch_version"] + "/" + manifest["cuda_runtime"]
            + ". Select a compatible original image; bootstrap will not replace the CUDA/PyTorch base."
        )
    if torch.cuda.device_count() != 2 or any(torch.cuda.get_device_name(index) != "Tesla T4" for index in range(2)):
        raise RuntimeError("V5 runtime setup requires exactly two Tesla T4 GPUs.")


def run(root: Path) -> None:
    root = root.resolve(strict=True)
    sys.path.insert(0, str(root / "src"))
    from hispa.runtime.v5_image import require_v5_python

    require_v5_python()
    constraints = root / "requirements/v5-kaggle.constraints.txt"
    if not constraints.is_file():
        raise RuntimeError("reviewed V5 Kaggle constraints are missing")
    _validate_base_image(root)
    _run(root,
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--constraint",
            str(constraints),
            "h5py==3.16.0",
            "mujoco==3.2.3",
            ROBOSUITE,
            ROBOMIMIC,
        ],
        "robotics-install",
    )
    _run(root,
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "-e",
            str(root),
        ],
        "hispa-install",
    )
    _run(root, [sys.executable, "-m", "pip", "check"], "dependency-check")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        run(args.root)
    except Exception as error:
        print("HISPA_V5_BOOTSTRAP_JSON=" + json.dumps({
            "decision": "INVALID_BOOTSTRAP", "scientific_evidence": False,
            "error_type": type(error).__name__, "error": str(error),
            "python_version": sys.version, "python_executable": sys.executable,
        }, sort_keys=True))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

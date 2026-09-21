"""Construct the reviewed V5 project-controlled Kaggle runtime deterministically.

This script intentionally does not rebuild Kaggle's CUDA / PyTorch base. It
constrains dependencies to the versions recorded in the reviewed V5 runtime
manifest, installs the source-pinned robotics packages, installs HiSPA with
--no-deps, and verifies dependency consistency.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROBOSUITE = (
    "git+https://github.com/ARISE-Initiative/robosuite.git@"
    "51cc01785bab80ffeed20da15e67d7dd4140e76a"
)
ROBOMIMIC = (
    "git+https://github.com/ARISE-Initiative/robomimic.git@"
    "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9"
)


def run(root: Path) -> None:
    root = root.resolve(strict=True)
    constraints = root / "requirements/v5-kaggle.constraints.txt"
    if not constraints.is_file():
        raise RuntimeError("reviewed V5 Kaggle constraints are missing")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--constraint",
            str(constraints),
            "h5py==3.16.0",
            "mujoco==3.2.3",
            ROBOSUITE,
            ROBOMIMIC,
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--no-deps",
            "-e",
            str(root),
        ],
        check=True,
    )
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

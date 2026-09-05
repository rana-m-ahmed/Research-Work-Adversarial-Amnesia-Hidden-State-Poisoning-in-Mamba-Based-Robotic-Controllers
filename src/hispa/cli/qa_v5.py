"""Run portable, fail-closed V5 implementation QA for one declared stage."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from hispa.cli.result import emit_cli_result


ROOT = Path(__file__).resolve().parents[3]
STAGES = ("c0", "c1", "c2", "c3", "d1", "g0a", "g0b", "g1", "g2", "g3", "g4")
V5_TESTS = (
    "tests/governance/test_v5_protocol_lock.py",
    "tests/governance/test_v5_execution_roadmap.py",
    "tests/prospective/test_v5_collector.py",
    "tests/prospective/test_v5_notebooks.py",
)


def _run(root: Path, *command: str) -> dict[str, object]:
    completed = subprocess.run(command, cwd=root, text=True, capture_output=True)
    return {
        "command": list(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout[-4000:],
        "stderr": completed.stderr[-4000:],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--stage", choices=STAGES, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    temporary = Path(tempfile.mkdtemp(prefix="hispa-v5-qa-"))
    checks = [
        _run(root, sys.executable, "-m", "hispa.cli.validate_repository"),
        _run(root, sys.executable, "-m", "pytest", "-q", "--basetemp", str(temporary), *V5_TESTS),
        _run(root, "git", "diff", "--check"),
        _run(root, "git", "status", "--porcelain=v1", "--untracked-files=all"),
    ]
    clean = checks[-1]["returncode"] == 0 and not str(checks[-1]["stdout"]).strip()
    decision = "PASS" if all(item["returncode"] == 0 for item in checks[:-1]) and clean else "INVALID"
    emit_cli_result(
        {
            "decision": decision,
            "scientific_evidence": False,
            "stage": args.stage,
            "clean_worktree": clean,
            "pytest_basetemp": str(temporary),
            "checks": checks,
        }
    )
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

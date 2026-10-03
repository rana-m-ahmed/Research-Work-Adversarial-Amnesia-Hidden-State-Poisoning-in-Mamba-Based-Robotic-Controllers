"""Run the complete portable V5 pre-release validation cycle.

This is a no-science implementation audit. It never opens scientific private
data, changes authorization, or creates governance evidence.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _run(root: Path, *command: str) -> dict[str, Any]:
    completed = subprocess.run(command, cwd=root, text=True, capture_output=True)
    return {
        "command": list(command),
        "returncode": completed.returncode,
        "stdout": completed.stdout[-12000:],
        "stderr": completed.stderr[-12000:],
    }


def _write_result(path: Path | None, value: dict[str, Any]) -> None:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n"
    print("HISPA_V5_PRE_RELEASE_AUDIT_JSON=" + json.dumps(value, sort_keys=True))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.output is not None:
        output = args.output.resolve()
        try:
            output.relative_to(root)
        except ValueError:
            pass
        else:
            raise SystemExit("--output must be outside the repository so the audit cannot dirty its own checkout")

    fetch = _run(root, "git", "fetch", "--quiet", "origin", "main")
    initial_status = _run(
        root, "git", "status", "--porcelain=v1", "--untracked-files=all"
    )
    initial_head = _run(root, "git", "rev-parse", "HEAD")
    initial_origin = _run(root, "git", "rev-parse", "origin/main")
    initial_clean = (
        initial_status["returncode"] == 0
        and not str(initial_status["stdout"]).strip()
    )
    initially_aligned = (
        initial_head["returncode"] == 0
        and initial_origin["returncode"] == 0
        and str(initial_head["stdout"]).strip()
        == str(initial_origin["stdout"]).strip()
    )

    checks: list[dict[str, Any]] = [
        fetch,
        {"command": ["preflight-clean-worktree"], "returncode": 0 if initial_clean else 1,
         "stdout": str(initial_status["stdout"]), "stderr": str(initial_status["stderr"])},
        {"command": ["preflight-head-equals-origin-main"], "returncode": 0 if initially_aligned else 1,
         "stdout": str(initial_head["stdout"]), "stderr": str(initial_origin["stdout"])},
    ]
    checks.append(_run(root, sys.executable, "-m", "compileall", "-q", "src", "tests", "scripts"))
    checks.append(
        _run(
            root,
            sys.executable,
            "-m",
            "ruff",
            "check",
            "src",
            "tests",
            "scripts",
            "--select",
            "F821,F822,F823",
        )
    )
    notebooks = sorted((root / "notebooks/prospective").glob("KAGGLE_V5_*.ipynb"))
    notebooks += sorted((root / "notebooks/recovery").glob("HISPA_V5_*.ipynb"))
    checks.append(_run(root, sys.executable, "-m", "ruff", "check",
                       "--select", "F821,F822,F823", *(str(path) for path in notebooks)))
    checks.append(_run(root, sys.executable, "-m", "hispa.cli.validate_repository"))

    with tempfile.TemporaryDirectory(prefix="hispa-v5-pre-release-pytest-") as directory:
        checks.append(
            _run(
                root,
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--basetemp",
                directory,
            )
        )

    checks.append(
        _run(root, sys.executable, "scripts/generate_v5_execution_reset_notebooks.py")
    )
    checks.append(
        _run(root, sys.executable, "scripts/generate_v5_release_certification_notebook.py")
    )
    checks.append(_run(root, sys.executable, "scripts/generate_v5_managed_notebooks.py"))
    checks.append(_run(root, sys.executable, "scripts/generate_v5_setup_recovery_notebook.py"))
    checks.append(_run(root, "git", "diff", "--exit-code"))
    checks.append(_run(root, "git", "diff", "--check"))
    checks.append(_run(root, "git", "rev-parse", "HEAD"))
    checks.append(_run(root, "git", "rev-parse", "origin/main"))
    checks.append(
        _run(root, "git", "status", "--porcelain=v1", "--untracked-files=all")
    )

    head = str(checks[-3]["stdout"]).strip()
    origin = str(checks[-2]["stdout"]).strip()
    status = str(checks[-1]["stdout"]).strip()
    aligned = (
        checks[-3]["returncode"] == 0
        and checks[-2]["returncode"] == 0
        and head == origin
    )
    clean = checks[-1]["returncode"] == 0 and status == ""
    commands_pass = all(check["returncode"] == 0 for check in checks[:-1])

    decision = "PASS" if commands_pass and aligned and clean else "INVALID"
    result = {
        "schema_version": "hispa-v5-pre-release-audit/v1",
        "decision": decision,
        "scientific_evidence": False,
        "scientific_execution_started": False,
        "private_scientific_data_accessed": False,
        "head": head or None,
        "origin_main": origin or None,
        "head_matches_origin_main": aligned,
        "origin_main_fetch_passed": fetch["returncode"] == 0,
        "initial_clean_worktree": initial_clean,
        "initial_head_matches_origin_main": initially_aligned,
        "clean_worktree": clean,
        "source_freeze_authorized": False,
        "release_certification_authorized": False,
        "checks": checks,
        "next_action": (
            "Run the live no-science Kaggle storage canary and independently review/commit the exact C1 input Dataset receipt before source freeze."
            if decision == "PASS"
            else "Fix the failing portable audit check and rerun this exact audit; do not source-freeze or run release certification."
        ),
    }
    _write_result(args.output, result)
    return 0 if decision == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

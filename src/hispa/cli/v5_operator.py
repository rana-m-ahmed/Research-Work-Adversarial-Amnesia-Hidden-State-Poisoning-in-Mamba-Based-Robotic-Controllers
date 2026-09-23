"""Inspect the fail-closed V5 operator plan without executing science."""

from __future__ import annotations

import argparse
from pathlib import Path

from hispa.cli.result import emit_cli_result
from hispa.operator.planner import plan_next_stage


ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("command", choices=("plan",))
    args = parser.parse_args(argv)
    try:
        result = plan_next_stage(args.root)
    except Exception as error:
        emit_cli_result(
            {
                "decision": "INVALID",
                "scientific_evidence": False,
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
        return 1
    emit_cli_result(result)
    return 0 if result.get("decision") in {"READY", "C0_REQUIRED", "RELEASE_CERTIFICATION_REQUIRED", "PRE_RELEASE_STORAGE_REQUIRED", "AWAITING_REVIEW"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

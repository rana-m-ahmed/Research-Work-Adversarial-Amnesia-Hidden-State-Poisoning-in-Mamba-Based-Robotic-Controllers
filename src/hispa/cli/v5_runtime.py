"""C0 runtime payload-baseline capture, comparison, and approval."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from hispa.cli.result import emit_cli_result
from hispa.governance.v5_delivery import push_v5_governance
from hispa.governance.v5_protocol import (
    approve_execution_attestation,
    attest_execution_runtime,
    capture_execution_attestation_candidate,
    compare_execution_attestation_candidates,
)


ROOT = Path(__file__).resolve().parents[3]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture-candidate")
    capture.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--first", type=Path, required=True)
    compare.add_argument("--second", type=Path, required=True)
    approve = commands.add_parser("approve")
    approve.add_argument("--first", type=Path, required=True)
    approve.add_argument("--second", type=Path, required=True)
    push = commands.add_parser("push-approved")
    push.add_argument("--base-commit", required=True)
    commands.add_parser("attest")
    return parser


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    root = args.root.resolve()
    if args.command == "capture-candidate":
        return capture_execution_attestation_candidate(root, args.output)
    if args.command == "compare":
        return compare_execution_attestation_candidates(root, args.first, args.second)
    if args.command == "approve":
        return approve_execution_attestation(root, args.first, args.second)
    if args.command == "push-approved":
        commit = push_v5_governance(
            root, stage="execution-runtime-amendment", base_commit=args.base_commit
        )
        return {
            "decision": "EXECUTION_RUNTIME_ATTESTATION_PUSHED",
            "scientific_evidence": False,
            "commit": commit,
        }
    if args.command == "attest":
        return attest_execution_runtime(root)
    raise AssertionError(args.command)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = _execute(args)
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
    return 0 if result["decision"] in {
        "RUNTIME_EXECUTION_CANDIDATE",
        "RUNTIME_EXECUTION_BASELINE_MATCH",
        "EXECUTION_RUNTIME_APPROVED",
        "EXECUTION_RUNTIME_ATTESTATION_PUSHED",
        "EXECUTION_RUNTIME_ATTESTED",
    } else 2


if __name__ == "__main__":
    raise SystemExit(main())

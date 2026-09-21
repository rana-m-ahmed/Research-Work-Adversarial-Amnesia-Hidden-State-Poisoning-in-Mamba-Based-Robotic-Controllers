"""Dedicated V5 downstream pipeline entry points."""

from __future__ import annotations

import argparse
from pathlib import Path

from hispa.cli.result import emit_cli_result
from hispa.pipeline.v5_d1 import audit_d1_run, run_d1
from hispa.pipeline.v5_g0a import audit_g0a_run, run_g0a


ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    d1 = sub.add_parser("derive-phase1")
    d1.add_argument("--root", type=Path, default=ROOT)
    d1.add_argument("--collection-run", type=Path, required=True)
    d1.add_argument("--dataset", type=Path, required=True)
    d1.add_argument("--private-output", type=Path, required=True)
    d1.add_argument("--run-id")

    parity = sub.add_parser("run-parity")
    parity.add_argument("--root", type=Path, default=ROOT)
    parity.add_argument("--d1-run", type=Path, required=True)
    parity.add_argument("--dataset", type=Path, required=True)
    parity.add_argument("--private-output", type=Path, required=True)
    parity.add_argument("--run-id")

    parity_audit = sub.add_parser("audit-parity")
    parity_audit.add_argument("--root", type=Path, default=ROOT)
    parity_audit.add_argument("--run-directory", type=Path, required=True)
    parity_audit.add_argument("--private-output", type=Path)

    audit = sub.add_parser("audit-phase1")
    audit.add_argument("--root", type=Path, default=ROOT)
    audit.add_argument("--run-directory", type=Path, required=True)
    audit.add_argument("--private-output", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "derive-phase1":
            result = run_d1(
                args.root,
                args.collection_run.resolve(),
                args.dataset.resolve(),
                args.private_output,
                run_id=args.run_id,
            )
        elif args.command == "run-parity":
            result = run_g0a(
                args.root,
                args.d1_run.resolve(),
                args.dataset.resolve(),
                args.private_output,
                run_id=args.run_id,
            )
        elif args.command == "audit-parity":
            result = audit_g0a_run(
                args.root, args.run_directory.resolve(), args.private_output
            )
        elif args.command == "audit-phase1":
            result = audit_d1_run(
                args.root, args.run_directory.resolve(), args.private_output
            )
        else:
            raise AssertionError(args.command)
    except Exception as error:
        emit_cli_result(
            {
                "decision": "INVALID",
                "scientific_evidence": False,
                "error_type": type(error).__name__,
                "error": str(error),
            }
        )
        return 2
    emit_cli_result(result)
    return 0 if result.get("decision") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Dedicated V5 downstream pipeline entry points."""

from __future__ import annotations

import argparse
from pathlib import Path

from hispa.cli.result import emit_cli_result
from hispa.governance.v5_protocol import attest_execution_runtime
from hispa.pipeline.v5_d1 import audit_d1_run, run_d1
from hispa.pipeline.v5_g0a import audit_g0a_run, run_g0a
from hispa.pipeline.v5_g0b import audit_g0b_run, run_g0b
from hispa.pipeline.v5_g1 import audit_g1_run, run_g1
from hispa.pipeline.v5_g2 import audit_g2_run, run_g2
from hispa.pipeline.v5_g3 import audit_g3_run, run_g3
from hispa.pipeline.v5_g4 import audit_g4_run, run_g4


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

    reference = sub.add_parser("run-reference")
    reference.add_argument("--root", type=Path, default=ROOT)
    reference.add_argument("--g0a-run", type=Path, required=True)
    reference.add_argument("--d1-run", type=Path, required=True)
    reference.add_argument("--dataset", type=Path, required=True)
    reference.add_argument("--normalization-statistics", type=Path, required=True)
    reference.add_argument("--private-output", type=Path, required=True)
    reference.add_argument("--run-id")
    reference.add_argument("--device", default="cuda")

    g1 = sub.add_parser("run-g1")
    g1.add_argument("--root", type=Path, default=ROOT)
    g1.add_argument("--reference-run", type=Path, required=True)
    g1.add_argument("--official-source", type=Path, required=True)
    g1.add_argument("--private-output", type=Path, required=True)
    g1.add_argument("--run-id")

    g2 = sub.add_parser("run-g2")
    g2.add_argument("--root", type=Path, default=ROOT)
    g2.add_argument("--g1-run", type=Path, required=True)
    g2.add_argument("--reference-run", type=Path, required=True)
    g2.add_argument("--d1-run", type=Path, required=True)
    g2.add_argument("--dataset", type=Path, required=True)
    g2.add_argument("--normalization-statistics", type=Path, required=True)
    g2.add_argument("--reference-states", type=Path, required=True)
    g2.add_argument("--private-output", type=Path, required=True)
    g2.add_argument("--run-id")
    g2.add_argument("--device", default="cuda")

    g3 = sub.add_parser("run-g3")
    g3.add_argument("--root", type=Path, default=ROOT)
    g3.add_argument("--g2-run", type=Path, required=True)
    g3.add_argument("--d1-run", type=Path, required=True)
    g3.add_argument("--dataset", type=Path, required=True)
    g3.add_argument("--normalization-statistics", type=Path, required=True)
    g3.add_argument("--g2-private-output", type=Path, required=True)
    g3.add_argument("--private-output", type=Path, required=True)
    g3.add_argument("--run-id")
    g3.add_argument("--device", default="cuda")

    g4 = sub.add_parser("run-g4")
    g4.add_argument("--root", type=Path, default=ROOT)
    g4.add_argument("--g3-run", type=Path, required=True)
    g4.add_argument("--g2-run", type=Path, required=True)
    g4.add_argument("--d1-run", type=Path, required=True)
    g4.add_argument("--dataset", type=Path, required=True)
    g4.add_argument("--normalization-statistics", type=Path, required=True)
    g4.add_argument("--attack-feature-contract", type=Path, required=True)
    g4.add_argument("--g2-private-output", type=Path, required=True)
    g4.add_argument("--private-output", type=Path, required=True)
    g4.add_argument("--run-id")
    g4.add_argument("--device", default="cuda")

    g4_audit = sub.add_parser("audit-g4")
    g4_audit.add_argument("--root", type=Path, default=ROOT)
    g4_audit.add_argument("--run-directory", type=Path, required=True)
    g4_audit.add_argument("--private-output", type=Path)

    g3_audit = sub.add_parser("audit-g3")
    g3_audit.add_argument("--root", type=Path, default=ROOT)
    g3_audit.add_argument("--run-directory", type=Path, required=True)
    g3_audit.add_argument("--private-output", type=Path)

    g2_audit = sub.add_parser("audit-g2")
    g2_audit.add_argument("--root", type=Path, default=ROOT)
    g2_audit.add_argument("--run-directory", type=Path, required=True)
    g2_audit.add_argument("--private-output", type=Path)

    g1_audit = sub.add_parser("audit-g1")
    g1_audit.add_argument("--root", type=Path, default=ROOT)
    g1_audit.add_argument("--run-directory", type=Path, required=True)
    g1_audit.add_argument("--private-output", type=Path)

    reference_audit = sub.add_parser("audit-reference")
    reference_audit.add_argument("--root", type=Path, default=ROOT)
    reference_audit.add_argument("--run-directory", type=Path, required=True)
    reference_audit.add_argument("--private-output", type=Path)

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
        if not args.command.startswith("audit-"):
            # Match notebook preflight before any stage can access private data.
            attest_execution_runtime(args.root.resolve())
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
        elif args.command == "run-reference":
            result = run_g0b(
                args.root, args.g0a_run.resolve(), args.d1_run.resolve(),
                args.dataset.resolve(), args.normalization_statistics.resolve(), args.private_output,
                run_id=args.run_id, device=args.device,
            )
        elif args.command == "run-g1":
            result = run_g1(
                args.root, args.reference_run.resolve(), args.official_source.resolve(),
                args.private_output, run_id=args.run_id,
            )
        elif args.command == "run-g2":
            result = run_g2(
                args.root, args.g1_run.resolve(), args.reference_run.resolve(),
                args.d1_run.resolve(), args.dataset.resolve(),
                args.normalization_statistics.resolve(), args.reference_states.resolve(),
                args.private_output, run_id=args.run_id, device=args.device,
            )
        elif args.command == "run-g3":
            result = run_g3(
                args.root, args.g2_run.resolve(), args.d1_run.resolve(),
                args.dataset.resolve(), args.normalization_statistics.resolve(),
                args.g2_private_output.resolve(), args.private_output,
                run_id=args.run_id, device=args.device,
            )
        elif args.command == "run-g4":
            result = run_g4(
                args.root, args.g3_run.resolve(), args.g2_run.resolve(),
                args.d1_run.resolve(), args.dataset.resolve(),
                args.normalization_statistics.resolve(),
                args.attack_feature_contract.resolve(),
                args.g2_private_output.resolve(), args.private_output,
                run_id=args.run_id, device=args.device,
            )
        elif args.command == "audit-g4":
            result = audit_g4_run(
                args.root, args.run_directory.resolve(), args.private_output
            )
        elif args.command == "audit-g3":
            result = audit_g3_run(args.root, args.run_directory.resolve(), args.private_output)
        elif args.command == "audit-g2":
            result = audit_g2_run(args.root, args.run_directory.resolve(), args.private_output)
        elif args.command == "audit-g1":
            result = audit_g1_run(args.root, args.run_directory.resolve(), args.private_output)
        elif args.command == "audit-reference":
            result = audit_g0b_run(args.root, args.run_directory.resolve(), args.private_output)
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

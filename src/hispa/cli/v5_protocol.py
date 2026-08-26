"""Audit and explicitly authorize prospective Route B v5 transitions."""
from __future__ import annotations

import argparse
from pathlib import Path

from hispa.artifacts.records import atomic_json_write
from hispa.cli.result import emit_cli_result
from hispa.governance.v5_protocol import (
    PROTOCOL_LOCK_AUDIT_RELATIVE, RUNTIME_MANIFEST_RELATIVE,
    V5ProtocolError, audit_lock, authorize_transition, capture_runtime_manifest,
)


ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture-runtime")
    capture.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("audit-lock")
    audit.add_argument("--f05-run", type=Path, required=True)
    audit.add_argument("--runtime-manifest", type=Path, required=True)
    audit.add_argument("--output", type=Path)
    authorize = commands.add_parser("authorize")
    authorize.add_argument("transition", choices=("protocol-lock", "collector-training", "collector-qualification",
                                                   "collection", "phase1", "parity", "reference", "g0",
                                                   "mamba-training", "history",
                                                   "attack-validation", "test-access"))
    authorize.add_argument("--evidence", type=Path, required=True)
    authorize.add_argument("--f05-run", type=Path)
    authorize.add_argument("--runtime-manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "capture-runtime":
            output = args.output.resolve()
            if output != (args.root.resolve() / RUNTIME_MANIFEST_RELATIVE).resolve():
                raise V5ProtocolError(
                    f"runtime capture must use {RUNTIME_MANIFEST_RELATIVE.as_posix()}"
                )
            captured = capture_runtime_manifest(output)
            result = {"decision": "RUNTIME_CAPTURED", "scientific_evidence": False,
                      "runtime_hash": captured["runtime_hash"], "package_count": len(captured["packages"]),
                      "output": str(output)}
        elif args.command == "audit-lock":
            result = audit_lock(args.root.resolve(), args.f05_run, args.runtime_manifest)
            if args.output is not None:
                output = args.output.resolve()
                resolved_root = args.root.resolve()
                if output == resolved_root or resolved_root in output.parents:
                    raise V5ProtocolError(
                        "dry-run lock audit output must stay outside the repository; "
                        f"authorize protocol-lock atomically creates {PROTOCOL_LOCK_AUDIT_RELATIVE.as_posix()}"
                    )
                if output.exists():
                    raise V5ProtocolError("refusing to overwrite a protocol-lock audit")
                output.parent.mkdir(parents=True, exist_ok=True)
                atomic_json_write(output, result)
        else:
            result = authorize_transition(args.root.resolve(), args.transition, args.evidence,
                                          f05_run=args.f05_run, runtime_manifest=args.runtime_manifest)
    except (V5ProtocolError, RuntimeError, ValueError) as error:
        print(f"INVALID: {error}")
        return 1
    emit_cli_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

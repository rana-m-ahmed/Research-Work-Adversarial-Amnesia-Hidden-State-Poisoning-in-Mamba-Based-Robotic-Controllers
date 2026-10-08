"""Read-only prospective repair QA. This command cannot launch science."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hispa.cli.result import emit_cli_result
from hispa.repair.protocol import load_protocol, validate_protocol, audit_banks
from hispa.repair.artifacts import audit_handoff


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("protocol", "banks", "handoff", "preflight", "sequence")
    )
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--forbidden-lineages", type=Path)
    parser.add_argument("--stage")
    parser.add_argument("--binding", type=Path)
    parser.add_argument("--predecessor-hash")
    parser.add_argument("--require-frozen", action="store_true")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    try:
        p = load_protocol(args.protocol, frozen=args.require_frozen)
        result = {
            "decision": "REPAIR_PROTOCOL_AUDITED_NOT_EXECUTION_APPROVAL",
            "protocol_hash": validate_protocol(p),
            "status": p["status"],
            "pending_fields": [k for k, v in p["specification"].items() if v is None],
        }
        if args.command == "banks":
            if args.input is None or args.forbidden_lineages is None:
                parser.error("banks requires --input and --forbidden-lineages")
            result["bank_hash"] = audit_banks(
                p,
                json.loads(args.input.read_text()),
                set(json.loads(args.forbidden_lineages.read_text())),
            )
        if args.command == "handoff":
            if args.input is None or args.binding is None or args.stage is None:
                parser.error(
                    "handoff requires --input directory, --binding and --stage"
                )
            receipt = audit_handoff(
                args.input,
                json.loads(args.binding.read_text()),
                stage=args.stage,
                predecessor=args.predecessor_hash,
            )
            result["verified_stage"] = receipt["stage"]
        if args.command == "preflight":
            from hispa.repair.preflight import preflight_stage

            if args.stage is None:
                parser.error("preflight requires --stage")
            result = preflight_stage(args.root, args.protocol, args.stage)
        if args.command == "sequence":
            from hispa.repair.workflow import execution_sequence

            result["execution_sequence"] = execution_sequence()
        result.update({"scientific_evidence": False, "successor_authorized": False})
    except Exception as error:
        emit_cli_result(
            {
                "decision": "REPAIR_QA_INCOMPLETE",
                "error_type": type(error).__name__,
                "error": str(error),
                "scientific_evidence": False,
                "successor_authorized": False,
            }
        )
        return 1
    emit_cli_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

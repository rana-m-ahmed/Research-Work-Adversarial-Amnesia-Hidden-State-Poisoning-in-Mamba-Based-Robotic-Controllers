"""Audit v5 draft readiness without granting any authorization."""
from __future__ import annotations

import argparse
from pathlib import Path

from hispa.cli.result import emit_cli_result
from hispa.governance.v5_review import V5ReviewError, assess_lock_readiness


ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--intake-json", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = assess_lock_readiness(ROOT, args.intake_json)
    except V5ReviewError as error:
        print(f"INVALID: {error}")
        return 1
    emit_cli_result(result)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

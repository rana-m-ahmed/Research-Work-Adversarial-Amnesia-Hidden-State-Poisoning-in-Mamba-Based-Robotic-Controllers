"""Create a non-scientific, unauthorized record for a prospective Route B cohort."""
from __future__ import annotations

import argparse
from pathlib import Path

from hispa.cli.result import emit_cli_result
from hispa.forensics.prospective import ProspectiveCohortError, intake


ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("intake")
    command.add_argument("--collector-bundle", type=Path, required=True)
    command.add_argument("--derived-hdf5", type=Path, required=True)
    command.add_argument("--bootstrap-manifest", type=Path, required=True)
    command.add_argument("--legacy-hdf5", type=Path, required=True)
    command.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = intake(ROOT, args.collector_bundle, args.derived_hdf5, args.bootstrap_manifest,
                        args.legacy_hdf5, args.output_directory)
    except (ProspectiveCohortError, RuntimeError) as error:
        print(f"INVALID: {error}")
        return 1
    emit_cli_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Create and independently verify immutable private Kaggle custody Datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hispa.artifacts.records import atomic_json_write
from hispa.cli.result import emit_cli_result
from hispa.kaggle.storage import (
    create_once_and_verify,
    validate_dataset_receipt,
    verify_remote_version,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create")
    create.add_argument("--custody-root", type=Path, required=True)
    create.add_argument("--stage", required=True)
    create.add_argument("--run-id", required=True)
    create.add_argument("--receipt", type=Path, required=True)

    verify = commands.add_parser("verify")
    verify.add_argument("--receipt", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            if args.receipt.exists():
                raise RuntimeError("refusing to overwrite Kaggle Dataset receipt")
            result = create_once_and_verify(
                args.custody_root,
                stage=args.stage,
                run_id=args.run_id,
            )
            atomic_json_write(args.receipt, result)
        else:
            value = json.loads(
                args.receipt.resolve(strict=True).read_text(encoding="utf-8")
            )
            receipt = validate_dataset_receipt(value)
            remote = verify_remote_version(
                receipt["dataset_handle"],
                version=receipt["dataset_version"],
                expected_inventory=receipt["dataset_inventory"],
            )
            result = {
                "decision": "KAGGLE_DATASET_RECEIPT_AUDITED",
                "scientific_evidence": False,
                "stage": receipt["stage"],
                "run_id": receipt["run_id"],
                "dataset_handle": receipt["dataset_handle"],
                "dataset_version": receipt["dataset_version"],
                "dataset_inventory_hash": remote["dataset_inventory_hash"],
            }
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

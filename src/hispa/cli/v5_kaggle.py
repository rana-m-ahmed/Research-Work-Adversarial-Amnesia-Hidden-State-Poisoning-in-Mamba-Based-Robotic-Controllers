"""Create and independently verify immutable private Kaggle custody Datasets."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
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

    canary = commands.add_parser("canary")
    canary.add_argument("--run-id", required=True)
    canary.add_argument("--receipt", type=Path, required=True)

    c1 = commands.add_parser("provision-c1-inputs")
    c1.add_argument("--dataset", type=Path, required=True)
    c1.add_argument("--bootstrap-manifest", type=Path, required=True)
    c1.add_argument("--run-id", required=True)
    c1.add_argument("--receipt", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            if args.receipt.exists():
                receipt = validate_dataset_receipt(
                    json.loads(args.receipt.read_text(encoding="utf-8"))
                )
                if receipt["stage"] != args.stage or receipt["run_id"] != args.run_id:
                    raise RuntimeError(
                        "existing Kaggle Dataset receipt belongs to another stage/run"
                    )
                remote = verify_remote_version(
                    receipt["dataset_handle"],
                    version=receipt["dataset_version"],
                    expected_inventory=receipt["dataset_inventory"],
                )
                result = receipt | {
                    "decision": "KAGGLE_DATASET_VERIFIED",
                    "remote_verification": remote,
                }
            else:
                result = create_once_and_verify(
                    args.custody_root,
                    stage=args.stage,
                    run_id=args.run_id,
                )
                atomic_json_write(args.receipt, result)
        elif args.command == "verify":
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
        elif args.command == "canary":
            if args.receipt.exists():
                raise RuntimeError("refusing to overwrite Kaggle canary receipt")
            with tempfile.TemporaryDirectory(
                prefix="hispa-v5-storage-canary-"
            ) as directory:
                root = Path(directory)
                (root / "nested" / "deeper").mkdir(parents=True)
                (root / "root.txt").write_text(
                    "hispa-v5-storage-canary\n", encoding="utf-8"
                )
                (root / "nested" / "payload.bin").write_bytes(
                    bytes(range(64))
                )
                (root / "nested" / "deeper" / "sentinel.json").write_text(
                    json.dumps(
                        {"schema": "hispa-v5-storage-canary/v1"},
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                receipt_value = create_once_and_verify(
                    root,
                    stage="storage_canary",
                    run_id=args.run_id,
                )
            atomic_json_write(args.receipt, receipt_value)
            result = {
                "decision": "KAGGLE_STORAGE_CANARY_PASS",
                "scientific_evidence": False,
                "dataset_handle": receipt_value["dataset_handle"],
                "dataset_version": receipt_value["dataset_version"],
                "dataset_inventory_hash": receipt_value["dataset_inventory_hash"],
                "nested_directory_verified": True,
                "automatic_version_retry": False,
                "privacy_requires_authenticated_metadata_or_UI_review": True,
                "receipt": str(args.receipt),
            }
        else:
            from hispa.artifacts.records import sha256_file
            from hispa.training.v5_data import (
                BOOTSTRAP_MANIFEST_SHA256,
                DERIVED_DATASET_SHA256,
            )

            if args.receipt.exists():
                raise RuntimeError("refusing to overwrite C1 input Dataset receipt")
            dataset = args.dataset.resolve(strict=True)
            manifest = args.bootstrap_manifest.resolve(strict=True)
            if (
                dataset.name != "collector_training_derived.hdf5"
                or sha256_file(dataset) != DERIVED_DATASET_SHA256
                or manifest.name != "bootstrap_training_manifest.json"
                or sha256_file(manifest) != BOOTSTRAP_MANIFEST_SHA256
            ):
                raise RuntimeError(
                    "C1 bootstrap inputs do not match the locked filename/hash contract"
                )
            with tempfile.TemporaryDirectory(
                prefix="hispa-v5-c1-inputs-"
            ) as directory:
                root = Path(directory)
                shutil.copyfile(dataset, root / dataset.name)
                shutil.copyfile(manifest, root / manifest.name)
                receipt_value = create_once_and_verify(
                    root,
                    stage="c1_input",
                    run_id=args.run_id,
                )
            atomic_json_write(args.receipt, receipt_value)
            result = {
                "decision": "C1_INPUT_DATASET_VERIFIED",
                "scientific_evidence": False,
                "dataset_handle": receipt_value["dataset_handle"],
                "dataset_version": receipt_value["dataset_version"],
                "dataset_inventory_hash": receipt_value["dataset_inventory_hash"],
                "locked_input_hashes": {
                    dataset.name: DERIVED_DATASET_SHA256,
                    manifest.name: BOOTSTRAP_MANIFEST_SHA256,
                },
                "receipt": str(args.receipt),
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

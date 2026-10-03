"""Create and independently verify immutable private Kaggle custody Datasets."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from hispa.artifacts.records import atomic_json_write
from hispa.cli.result import emit_cli_result
from hispa.kaggle.storage import (
    create_once_and_verify,
    private_dataset_handle,
    require_storage_credentials,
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
    create.add_argument("--recover-existing", action="store_true")

    verify = commands.add_parser("verify")
    verify.add_argument("--receipt", type=Path, required=True)

    canary = commands.add_parser("canary")
    canary.add_argument("--run-id", required=True)
    canary.add_argument("--receipt", type=Path, required=True)
    canary.add_argument("--recover-existing", action="store_true",
                        help="Read-only recovery of this exact run; never upload or create a Dataset")

    c1 = commands.add_parser("provision-c1-inputs")
    c1.add_argument("--dataset", type=Path, required=True)
    c1.add_argument("--bootstrap-manifest", type=Path, required=True)
    c1.add_argument("--run-id", required=True)
    c1.add_argument("--receipt", type=Path, required=True)

    c0a = commands.add_parser("finalize-c0-a")
    c0a.add_argument("--root", type=Path, required=True)
    c0a.add_argument("--candidate", type=Path, required=True)
    c0a.add_argument("--run-id", required=True)
    c0a.add_argument("--receipt", type=Path, required=True)

    c0r = commands.add_parser("finalize-c0-review")
    c0r.add_argument("--root", type=Path, required=True)
    c0r.add_argument("--bundle", type=Path, required=True)
    c0r.add_argument("--sidecar", type=Path, required=True)
    c0r.add_argument("--run-id", required=True)
    c0r.add_argument("--receipt", type=Path, required=True)

    args = parser.parse_args(argv)
    diagnostic_context = {}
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
                    allow_create=not args.recover_existing,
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
            _, owner = require_storage_credentials()
            private_dataset_handle(owner, "storage_canary", args.run_id)
            root = args.receipt.parent / f"hispa-v5-storage-canary-{args.run_id}"
            root.mkdir(parents=True, exist_ok=True)
            diagnostic_context["preserved_canary_root"] = str(root)
            fixtures = {
                "root.txt": b"hispa-v5-storage-canary\n",
                "nested/payload.bin": bytes(range(64)),
                "nested/deeper/sentinel.json": (json.dumps({"schema": "hispa-v5-storage-canary/v1"}, sort_keys=True) + "\n").encode(),
            }
            for name, data in fixtures.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.is_symlink() or (path.exists() and (not path.is_file() or path.read_bytes() != data)):
                    raise RuntimeError("preserved canary file changed; refusing to overwrite: " + str(path))
                if not path.exists():
                    path.write_bytes(data)
            receipt_value = create_once_and_verify(
                root,
                stage="storage_canary",
                run_id=args.run_id,
                allow_create=not args.recover_existing,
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
                "recovery_read_only": args.recover_existing,
            }
        elif args.command == "provision-c1-inputs":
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
        elif args.command == "finalize-c0-a":
            from hispa.governance.v5_protocol import (
                validate_execution_attestation_candidate,
            )

            if args.receipt.exists():
                raise RuntimeError("refusing to overwrite C0-A Dataset receipt")
            candidate = args.candidate.resolve(strict=True)
            validate_execution_attestation_candidate(args.root.resolve(), candidate)
            with tempfile.TemporaryDirectory(
                prefix="hispa-v5-c0-a-recovery-"
            ) as directory:
                upload_root = Path(directory)
                shutil.copyfile(
                    candidate,
                    upload_root / "hispa-v5-execution-runtime-candidate-a.json",
                )
                receipt_value = create_once_and_verify(
                    upload_root,
                    stage="c0_a",
                    run_id=args.run_id,
                )
            atomic_json_write(args.receipt, receipt_value)
            result = {
                "decision": "C0_A_STORAGE_VERIFIED",
                "scientific_evidence": False,
                "runtime_recaptured": False,
                "dataset_handle": receipt_value["dataset_handle"],
                "dataset_version": receipt_value["dataset_version"],
                "dataset_inventory_hash": receipt_value["dataset_inventory_hash"],
                "receipt": str(args.receipt),
            }
        else:
            from hispa.artifacts.records import sha256_file
            from hispa.governance.v5_protocol import (
                compare_execution_attestation_candidates,
            )

            if args.receipt.exists():
                raise RuntimeError("refusing to overwrite C0 review Dataset receipt")
            bundle = args.bundle.resolve(strict=True)
            sidecar = args.sidecar.resolve(strict=True)
            expected_sidecar = f"{sha256_file(bundle)}  {bundle.name}"
            if sidecar.read_text(encoding="utf-8").strip() != expected_sidecar:
                raise RuntimeError("C0 review bundle sidecar does not bind the bundle")
            with tempfile.TemporaryDirectory(
                prefix="hispa-v5-c0-review-recovery-"
            ) as directory:
                work = Path(directory)
                extracted = work / "review"
                extracted.mkdir()
                with zipfile.ZipFile(bundle, "r") as archive:
                    if archive.testzip() is not None:
                        raise RuntimeError("C0 review ZIP failed CRC validation")
                    names = sorted(archive.namelist())
                    expected_names = sorted(
                        [
                            "hispa-v5-execution-runtime-candidate-a.json",
                            "hispa-v5-execution-runtime-candidate-b.json",
                            "comparison.json",
                        ]
                    )
                    if names != expected_names:
                        raise RuntimeError(
                            "C0 review ZIP inventory differs from the exact three-file contract"
                        )
                    archive.extractall(extracted)
                first = extracted / "hispa-v5-execution-runtime-candidate-a.json"
                second = extracted / "hispa-v5-execution-runtime-candidate-b.json"
                comparison = json.loads(
                    (extracted / "comparison.json").read_text(encoding="utf-8")
                )
                recomputed = compare_execution_attestation_candidates(
                    args.root.resolve(), first, second
                )
                if comparison != recomputed or recomputed.get("decision") != "RUNTIME_EXECUTION_BASELINE_MATCH":
                    raise RuntimeError(
                        "C0 review comparison does not reproduce the preserved PASS"
                    )
                upload_root = work / "custody"
                shutil.copytree(extracted, upload_root / "review")
                shutil.copyfile(bundle, upload_root / bundle.name)
                shutil.copyfile(sidecar, upload_root / sidecar.name)
                receipt_value = create_once_and_verify(
                    upload_root,
                    stage="c0_review",
                    run_id=args.run_id,
                )
            atomic_json_write(args.receipt, receipt_value)
            result = {
                "decision": "C0_REVIEW_STORAGE_VERIFIED",
                "scientific_evidence": False,
                "runtime_recaptured": False,
                "runtime_recompared": True,
                "dataset_handle": receipt_value["dataset_handle"],
                "dataset_version": receipt_value["dataset_version"],
                "dataset_inventory_hash": receipt_value["dataset_inventory_hash"],
                "receipt": str(args.receipt),
            }
    except Exception as error:
        emit_cli_result(
            {
                "decision": "INVALID",
                "scientific_evidence": False,
                "error_type": type(error).__name__,
                "error": str(error),
                **diagnostic_context,
            }
        )
        return 1
    emit_cli_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

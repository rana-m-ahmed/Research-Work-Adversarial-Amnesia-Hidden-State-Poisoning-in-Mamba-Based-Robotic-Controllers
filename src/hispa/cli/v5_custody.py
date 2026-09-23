"""Record and fresh-clone-audit V5 private Kaggle artifact custody."""

from __future__ import annotations

import argparse
from pathlib import Path

from hispa.artifacts.v5_custody import audit_custody_receipt, complete_custody, create_custody_receipt, restore_saved_custody
from hispa.kaggle.storage import inventory, validate_dataset_receipt, verify_remote_version
from hispa.cli.result import emit_cli_result
from hispa.governance.v5_delivery import push_v5_custody


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record")
    record.add_argument("--root", type=Path, required=True)
    record.add_argument("--private-dataset-root", type=Path, required=True)
    record.add_argument("--private-payload-root", type=Path, required=True)
    record.add_argument("--archive", type=Path, required=True)
    record.add_argument("--archive-sidecar", type=Path, required=True)
    record.add_argument("--executed-notebook", type=Path, required=True)
    record.add_argument("--private-handoff", type=Path, required=True)
    record.add_argument("--output", type=Path, required=True)
    record.add_argument("--stage", required=True)
    record.add_argument("--run-id", required=True)
    record.add_argument("--public-evidence-commit", required=True)
    record.add_argument("--public-decision", type=Path, required=True)
    record.add_argument("--kaggle-dataset-receipt", type=Path, required=True)
    record.add_argument("--executed-notebook-sha256", required=True)
    complete = commands.add_parser("complete")
    complete.add_argument("--root", type=Path, required=True)
    complete.add_argument("--custody-root", type=Path, required=True)
    complete.add_argument("--saved-custody-root", type=Path)
    complete.add_argument("--stage", required=True)
    complete.add_argument("--run-id", required=True)
    complete.add_argument("--public-evidence-commit", required=True)
    complete.add_argument("--public-decision", type=Path, required=True)
    complete.add_argument("--archive-filename", required=True)
    complete.add_argument("--executed-notebook", type=Path, required=True)
    complete.add_argument("--executed-notebook-sha256", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--root", type=Path, required=True)
    audit.add_argument("--receipt", type=Path, required=True)
    audit.add_argument("--private-dataset-root", type=Path, required=True)
    push = commands.add_parser("push")
    push.add_argument("--root", type=Path, required=True)
    push.add_argument("--stage", required=True)
    push.add_argument("--run-id", required=True)
    push.add_argument("--decision-sha256", required=True)
    push.add_argument("--base-commit", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            import json
            import shutil

            dataset_receipt = validate_dataset_receipt(
                json.loads(
                    args.kaggle_dataset_receipt.resolve(strict=True).read_text(
                        encoding="utf-8"
                    )
                )
            )
            if (
                dataset_receipt["stage"] != args.stage
                or dataset_receipt["run_id"] != args.run_id
            ):
                raise RuntimeError(
                    "Kaggle Dataset receipt stage/run differs from custody record"
                )
            if inventory(args.private_dataset_root) != dataset_receipt["dataset_inventory"]:
                raise RuntimeError(
                    "mounted private Dataset differs from verified Kaggle Dataset receipt"
                )
            verify_remote_version(
                dataset_receipt["dataset_handle"],
                version=dataset_receipt["dataset_version"],
                expected_inventory=dataset_receipt["dataset_inventory"],
            )
            public_dataset_receipt = args.output.parent / "kaggle_dataset_receipt.json"
            public_dataset_receipt.parent.mkdir(parents=True, exist_ok=True)
            source_receipt_bytes = args.kaggle_dataset_receipt.resolve(strict=True).read_bytes()
            if public_dataset_receipt.exists():
                if public_dataset_receipt.read_bytes() != source_receipt_bytes:
                    raise RuntimeError(
                        "existing public Kaggle Dataset receipt differs from verified input"
                    )
            else:
                public_dataset_receipt.write_bytes(source_receipt_bytes)
            if args.output.exists():
                existing = audit_custody_receipt(
                    args.output, args.private_dataset_root, args.root
                )
                if (
                    existing["private_dataset_slug"]
                    != dataset_receipt["dataset_handle"]
                    or str(existing["private_dataset_version"])
                    != str(dataset_receipt["dataset_version"])
                ):
                    raise RuntimeError(
                        "existing custody receipt differs from verified Kaggle Dataset"
                    )
                result = existing
            else:
                result = create_custody_receipt(
                    args.root, args.private_dataset_root, args.private_payload_root, args.archive,
                    args.archive_sidecar, args.executed_notebook, args.private_handoff, args.output, stage=args.stage,
                    run_id=args.run_id, public_evidence_commit=args.public_evidence_commit,
                    public_decision=args.public_decision,
                    private_dataset_slug=dataset_receipt["dataset_handle"],
                    private_dataset_version=str(dataset_receipt["dataset_version"]),
                    executed_notebook_sha256=args.executed_notebook_sha256,
                )
            result = result | {
                "kaggle_dataset_receipt": str(public_dataset_receipt)
            }
        elif args.command == "complete":
            if args.saved_custody_root is not None:
                restore_saved_custody(args.saved_custody_root, args.custody_root,
                                      archive_filename=args.archive_filename)
            result = complete_custody(
                args.root, args.custody_root, stage=args.stage, run_id=args.run_id,
                public_evidence_commit=args.public_evidence_commit, public_decision=args.public_decision,
                archive_filename=args.archive_filename, executed_notebook=args.executed_notebook,
                executed_notebook_sha256=args.executed_notebook_sha256,
            )
        elif args.command == "audit":
            result = audit_custody_receipt(args.receipt, args.private_dataset_root, args.root)
        else:
            commit = push_v5_custody(
                args.root, stage=args.stage, run_id=args.run_id,
                decision_sha256=args.decision_sha256, base_commit=args.base_commit,
            )
            result = {"decision": "CUSTODY_PUSHED", "scientific_evidence": False,
                      "commit": commit, "stage": args.stage, "run_id": args.run_id}
    except Exception as error:
        emit_cli_result({"decision": "INVALID", "scientific_evidence": False,
                         "error_type": type(error).__name__, "error": str(error)})
        return 1
    emit_cli_result(result)
    return 0 if result.get("decision") != "CUSTODY_INCOMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())

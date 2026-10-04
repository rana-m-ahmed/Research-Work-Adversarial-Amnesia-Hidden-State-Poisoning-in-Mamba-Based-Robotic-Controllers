"""Execute and audit the prospectively locked V5 collector workflow."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from hispa.cli.result import emit_cli_result
from hispa.collection.v5_collection import audit_collection_run, collect_v5_dataset
from hispa.collection.v5_qualification import (
    audit_qualification_run,
    qualify_v5_collector,
)
from hispa.training.v5_collector import audit_training_run, train_v5_collector


ROOT = Path(__file__).resolve().parents[3]


def _path(value: str) -> Path:
    return Path(value)


def _common_input(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", type=_path, required=True)
    parser.add_argument("--bootstrap-manifest", type=_path, required=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=_path, default=ROOT)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    _common_input(train)
    train.add_argument("--private-output", type=_path, required=True)
    train.add_argument("--run-id")
    train.add_argument("--device", default="cuda")
    train.add_argument("--resume",action="store_true",help="Continue the exact preserved IN_PROGRESS run; requires --run-id")
    train.add_argument("--finalize-only", action="store_true", help="Verify completed original attempts and finish evidence only; requires --resume")
    audit_training = commands.add_parser("audit-training")
    audit_training.add_argument("run_directory", type=_path)
    qualify = commands.add_parser("qualify")
    _common_input(qualify)
    qualify.add_argument("--checkpoint", type=_path, required=True)
    qualify.add_argument("--training-run", type=_path, required=True)
    qualify.add_argument("--training-private-dataset", type=_path, required=True)
    qualify.add_argument("--private-output", type=_path, required=True)
    qualify.add_argument("--run-id")
    audit_qualification = commands.add_parser("audit-qualification")
    audit_qualification.add_argument("run_directory", type=_path)
    collect = commands.add_parser("collect")
    _common_input(collect)
    collect.add_argument("--checkpoint", type=_path, required=True)
    collect.add_argument("--training-run", type=_path, required=True)
    collect.add_argument("--training-private-dataset", type=_path, required=True)
    collect.add_argument("--qualification-run", type=_path, required=True)
    collect.add_argument("--qualification-private-dataset", type=_path, required=True)
    collect.add_argument("--private-output", type=_path, required=True)
    collect.add_argument("--run-id")
    audit_collection = commands.add_parser("audit-collection")
    audit_collection.add_argument("run_directory", type=_path)
    audit_collection.add_argument("--private-output", type=_path)
    return parser


def _execute(args: argparse.Namespace) -> dict[str, Any]:
    root = args.root.resolve()
    if args.command == "train":
        return train_v5_collector(
            root,
            args.dataset,
            args.bootstrap_manifest,
            args.private_output,
            run_id=args.run_id,
            device=args.device,
            resume=args.resume,
            finalize_only=args.finalize_only,
        )
    if args.command == "audit-training":
        return audit_training_run(root, args.run_directory.resolve(strict=True))
    if args.command == "qualify":
        return qualify_v5_collector(
            root,
            args.checkpoint,
            args.training_run,
            args.training_private_dataset,
            args.dataset,
            args.bootstrap_manifest,
            args.private_output,
            run_id=args.run_id,
        )
    if args.command == "audit-qualification":
        return audit_qualification_run(root, args.run_directory.resolve(strict=True))
    if args.command == "collect":
        return collect_v5_dataset(
            root,
            args.checkpoint,
            args.training_run,
            args.training_private_dataset,
            args.qualification_run,
            args.qualification_private_dataset,
            args.dataset,
            args.bootstrap_manifest,
            args.private_output,
            run_id=args.run_id,
        )
    if args.command == "audit-collection":
        private = (
            None
            if args.private_output is None
            else args.private_output.resolve(strict=True)
        )
        return audit_collection_run(
            root, args.run_directory.resolve(strict=True), private
        )
    raise AssertionError(args.command)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = _execute(args)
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
    return 0 if result.get("decision") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

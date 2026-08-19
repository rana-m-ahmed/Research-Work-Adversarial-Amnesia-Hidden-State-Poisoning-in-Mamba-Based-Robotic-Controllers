"""Command-line entry point for the non-scientific Route B bootstrap collector."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hispa.training.bootstrap_collector import BootstrapCollectorTrainingError, train_bootstrap_collector


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subcommands = parser.add_subparsers(dest="command", required=True)
    train = subcommands.add_parser("train")
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-dataset", type=Path)
    source.add_argument("--download-cache", type=Path)
    train.add_argument("--output-root", type=Path, required=True)
    train.add_argument("--work-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = train_bootstrap_collector(
            args.raw_dataset, args.output_root, args.work_root, download_cache=args.download_cache,
        )
    except (BootstrapCollectorTrainingError, RuntimeError) as error:
        print(f"INVALID: {error}")
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

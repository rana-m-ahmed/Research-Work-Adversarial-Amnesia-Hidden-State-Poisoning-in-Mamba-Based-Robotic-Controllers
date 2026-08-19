"""Audit an imported same-runtime collection run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hispa.collection.audit import audit_collection

ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--external-data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = audit_collection(ROOT, args.run_dir.resolve(), args.external_data_root.resolve())
    except Exception as error:
        print(f"INVALID: {error}")
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("decision") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

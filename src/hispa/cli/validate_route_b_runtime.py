"""Attest the live Kaggle runtime against the Route B lock."""
from __future__ import annotations

import json
from pathlib import Path

from hispa.collection.runtime_guard import attest_runtime
from hispa.governance.repilot import load_locked_json, validate_protocol_lock

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    try:
        validate_protocol_lock(ROOT)
        result = attest_runtime(load_locked_json(ROOT, "runtime_lock.json"))
    except Exception as error:
        print(f"BLOCKED: {error}")
        return 2
    print(json.dumps({"decision": "PASS", "runtime_hash": result["runtime_hash"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

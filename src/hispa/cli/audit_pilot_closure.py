"""Audit the immutable historical G0 failure closure."""
from __future__ import annotations

import json
from pathlib import Path

from hispa.artifacts.repilot import audit_pilot_closure

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    try:
        manifest = audit_pilot_closure(ROOT)
    except Exception as error:
        print(f"INVALID: {error}")
        return 1
    print(json.dumps({"decision": "PASS", "historical_run_id": manifest["historical_run_id"],
                      "historical_decision": manifest["historical_decision"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Validate the complete v4.0 protocol and configuration lock."""
from __future__ import annotations

import json
from pathlib import Path

from hispa.artifacts.repilot import audit_pilot_closure, refresh_clean_historical_evidence_checkout
from hispa.governance.repilot import (
    RePilotAuthorizationState,
    validate_protocol_lock,
    validate_seed_namespaces,
)

ROOT = Path(__file__).resolve().parents[3]


def validate(root: Path = ROOT) -> dict[str, object]:
    lock = validate_protocol_lock(root)
    refresh_clean_historical_evidence_checkout(root)
    closure = audit_pilot_closure(root)
    authorization = RePilotAuthorizationState.from_file(root / "config" / "route_b" / "authorization_state.json")
    seeds = json.loads((root / "config" / "route_b" / "seed_namespace_manifest.json").read_text(encoding="utf-8"))
    generated = validate_seed_namespaces(seeds)
    if authorization.collection_authorized or any((authorization.g0_authorized, authorization.g1_authorized,
                                                     authorization.training_authorized, authorization.test_access_authorized)):
        raise RuntimeError("v4.0 implementation lock contains premature scientific authorization")
    return {
        "decision": "PASS",
        "protocol_id": lock["protocol_id"],
        "historical_run_id": closure["historical_run_id"],
        "authorization": authorization.as_dict(),
        "seed_role_counts": {name: len(values) for name, values in generated.items()},
    }


def main() -> int:
    try:
        result = validate()
    except Exception as error:
        print(f"INVALID: {error}")
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

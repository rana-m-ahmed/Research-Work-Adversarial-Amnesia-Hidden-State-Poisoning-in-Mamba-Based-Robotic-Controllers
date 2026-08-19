"""Audit a re-pilot parity run before scientific reference training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hispa.artifacts.repilot import audit_hash_ledger
from hispa.governance.repilot import validate_protocol_lock

ROOT = Path(__file__).resolve().parents[3]
REQUIRED = {
    "runtime_attestation.json", "controller_attestation.json", "canary_metrics.json",
    "transition_metrics.json", "self_replay_metrics.json", "full_replay_metrics.json",
    "success_determinism.json", "parity_decision.json", "artifact_hashes.sha256",
}


def audit(run_dir: Path, root: Path = ROOT) -> dict[str, object]:
    validate_protocol_lock(root)
    actual = {path.name for path in run_dir.iterdir() if path.is_file()}
    if actual != REQUIRED:
        raise RuntimeError(f"parity artifact file set mismatch: {sorted(actual ^ REQUIRED)}")
    audit_hash_ledger(run_dir)
    canary = json.loads((run_dir / "canary_metrics.json").read_text(encoding="utf-8"))
    transition = json.loads((run_dir / "transition_metrics.json").read_text(encoding="utf-8"))
    replay = json.loads((run_dir / "full_replay_metrics.json").read_text(encoding="utf-8"))
    deterministic = json.loads((run_dir / "success_determinism.json").read_text(encoding="utf-8"))
    decision = json.loads((run_dir / "parity_decision.json").read_text(encoding="utf-8"))
    expected = "PASS" if all((canary.get("passed") is True, transition.get("passed") is True,
                              replay.get("passed") is True, deterministic.get("passed") is True)) else "FAIL"
    if decision.get("decision") != expected or decision.get("g0_authorized") is not False:
        raise RuntimeError("parity decision is not the conjunction of its evidence")
    if transition.get("candidate", {}).get("count", 0) < 1000 or replay.get("trajectory_count") != 30:
        raise RuntimeError("parity coverage is incomplete")
    return decision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        result = audit(args.run_dir.resolve())
    except Exception as error:
        print(f"INVALID: {error}")
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("decision") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

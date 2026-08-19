"""Independent final G0 conjunction audit for the v4 Route B re-pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hispa.artifacts.phase1 import working_tree_clean
from hispa.artifacts.repilot import audit_pilot_closure
from hispa.cli.audit_parity import audit as audit_parity
from hispa.cli.audit_phase1 import audit as audit_phase1
from hispa.cli.audit_reference import audit as audit_reference
from hispa.collection.audit import audit_collection, audit_collector_qualification
from hispa.governance.repilot import validate_protocol_lock

ROOT = Path(__file__).resolve().parents[3]


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(
    *,
    collector_run: Path,
    collection_run: Path,
    external_data_root: Path,
    phase1_run: Path,
    parity_run: Path,
    reference_run: Path,
    root: Path = ROOT,
) -> dict[str, Any]:
    lock = validate_protocol_lock(root)
    closure = audit_pilot_closure(root)
    collector = audit_collector_qualification(root, collector_run.resolve(), external_data_root.resolve())
    collection = audit_collection(root, collection_run.resolve(), external_data_root.resolve())
    phase1 = audit_phase1(phase1_run.resolve(), root=root)
    parity = audit_parity(parity_run.resolve(), root)
    reference = audit_reference(reference_run.resolve(), root, external_data_root.resolve())
    decisions = {
        "collector_qualification": collector.get("decision"),
        "collection": collection.get("decision"),
        "phase1": phase1.get("decision"),
        "parity": parity.get("decision"),
        "scientific_reference": reference.get("decision"),
    }
    accepted = _json(collection_run / "accepted_dataset_manifest.json")
    phase1_dataset = _json(phase1_run / "dataset_manifest.json")
    parity_runtime = _json(parity_run / "runtime_attestation.json")
    reference_runtime = _json(reference_run / "runtime_attestation.json")
    parity_decision = _json(parity_run / "parity_decision.json")
    reference_decision = _json(reference_run / "reference_decision.json")
    identity_passed = (
        accepted.get("sha256") == phase1_dataset.get("sha256")
        and parity_decision.get("provenance", {}).get("dataset_hash") == accepted.get("sha256")
        and reference_decision.get("provenance", {}).get("dataset_hash") == accepted.get("sha256")
        and parity_runtime.get("runtime_hash") == reference_runtime.get("runtime_hash") == accepted.get("runtime_hash")
    )
    clean = working_tree_clean(root)
    passed = all(value == "PASS" for value in decisions.values()) and identity_passed and clean
    authorization = {
        "g0_authorized": passed,
        "g1_authorized": passed,
        "training_authorized": False,
        "history_authorized": False,
        "attack_validation_authorized": False,
        "test_access_authorized": False,
    }
    return {
        "decision": "PASS" if passed else "FAIL",
        "protocol_id": lock["protocol_id"],
        "historical_run_id": closure["historical_run_id"],
        "historical_g0_decision": closure["historical_decision"],
        "component_decisions": decisions,
        "dataset_runtime_identity_conjunction": identity_passed,
        "repository_clean": clean,
        "authorization": authorization,
        "claim_boundary": "G0 PASS authorizes G1 recurrence fidelity only; Mamba training remains prohibited.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collector-run", type=Path, required=True)
    parser.add_argument("--collection-run", type=Path, required=True)
    parser.add_argument("--external-data-root", type=Path, required=True)
    parser.add_argument("--phase1-run", type=Path, required=True)
    parser.add_argument("--parity-run", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(
            collector_run=args.collector_run,
            collection_run=args.collection_run,
            external_data_root=args.external_data_root,
            phase1_run=args.phase1_run,
            parity_run=args.parity_run,
            reference_run=args.reference_run,
        )
    except Exception as error:
        print(f"INVALID: {error}")
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0 if result["decision"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

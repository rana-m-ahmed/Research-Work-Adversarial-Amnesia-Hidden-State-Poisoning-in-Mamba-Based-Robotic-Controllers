"""Audit a v4 same-runtime scientific reference qualification run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.artifacts.repilot import audit_hash_ledger
from hispa.governance.repilot import load_locked_json, validate_protocol_lock

ROOT = Path(__file__).resolve().parents[3]
REQUIRED = {
    "runtime_attestation.json", "canary_metrics.json", "training_view_manifest.json",
    "upstream_bc_rnn_config.json", "bc_rnn_override_patch.json", "frozen_bc_rnn_config.json",
    "reference_recipe_manifest.json", "reference_training_curves.json", "checkpoint_manifest.json",
    "paired_state_manifest.json", "reference_qualification.json", "reference_decision.json",
    "reference_policy.pth", "artifact_hashes.sha256",
}


def audit(run_dir: Path, root: Path = ROOT, external_data_root: Path | None = None) -> dict[str, Any]:
    validate_protocol_lock(root)
    actual = {path.name for path in run_dir.iterdir() if path.is_file()}
    if actual != REQUIRED:
        raise RuntimeError(f"reference artifact file set mismatch: {sorted(actual ^ REQUIRED)}")
    audit_hash_ledger(run_dir)
    lock = load_locked_json(root, "reference_lock.json")
    recipe = json.loads((run_dir / "reference_recipe_manifest.json").read_text(encoding="utf-8"))
    upstream = json.loads((run_dir / "upstream_bc_rnn_config.json").read_text(encoding="utf-8"))
    patch = json.loads((run_dir / "bc_rnn_override_patch.json").read_text(encoding="utf-8"))
    frozen = json.loads((run_dir / "frozen_bc_rnn_config.json").read_text(encoding="utf-8"))
    if recipe.get("upstream_config_hash") != canonical_json_hash(upstream):
        raise RuntimeError("upstream reference recipe changed")
    if recipe.get("override_patch_hash") != canonical_json_hash(patch):
        raise RuntimeError("reference override patch changed")
    if recipe.get("frozen_config_hash") != canonical_json_hash(frozen):
        raise RuntimeError("frozen reference recipe changed")
    if recipe.get("allowed_overrides") != lock["allowed_overrides"] or set(patch) != set(lock["allowed_overrides"]):
        raise RuntimeError("reference recipe used undeclared or missing overrides")
    checkpoint = json.loads((run_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    if sha256_file(run_dir / "reference_policy.pth") != checkpoint.get("sha256"):
        raise RuntimeError("reference checkpoint changed")
    if (run_dir / "reference_policy.pth").stat().st_size > int(lock["maximum_checkpoint_bytes"]):
        raise RuntimeError("reference checkpoint exceeds the frozen repository limit")
    paired = json.loads((run_dir / "paired_state_manifest.json").read_text(encoding="utf-8"))
    if paired.get("seed_role") != lock["paired_state_seed_role"] or len(paired.get("states", ())) != 50:
        raise RuntimeError("paired scientific reference states differ from the lock")
    if len({item.get("state_hash") for item in paired["states"]}) != 50:
        raise RuntimeError("paired scientific reference states are duplicated")
    if paired.get("independent_of_dataset_test_trajectories") is not True:
        raise RuntimeError("reference states are not isolated from locked test trajectories")
    if external_data_root is not None:
        private = external_data_root / paired["private_state_relative_path"]
        if not private.is_file() or sha256_file(private) != paired.get("private_state_sha256"):
            raise RuntimeError("private paired-state evidence is missing or changed")
    view = json.loads((run_dir / "training_view_manifest.json").read_text(encoding="utf-8"))
    if [view.get("train_count"), view.get("validation_count"), view.get("locked_test_count")] != [140, 30, 30]:
        raise RuntimeError("reference training-view split counts changed")
    if view.get("locked_test_mask_written") is not False:
        raise RuntimeError("reference training view exposed a locked-test mask")
    qualification = json.loads((run_dir / "reference_qualification.json").read_text(encoding="utf-8"))
    decision = json.loads((run_dir / "reference_decision.json").read_text(encoding="utf-8"))
    success_counts = qualification.get("success_counts", ())
    expected = "PASS" if (
        qualification.get("passed") is True
        and len(success_counts) == 2
        and all(int(value) >= int(lock["minimum_success_count_per_repeat"]) for value in success_counts)
        and qualification.get("invalid_action_count") == 0
        and qualification.get("numerical_failure_count") == 0
        and qualification.get("paired_success_labels_identical") is True
        and checkpoint.get("identity_separate_from_collector") is True
    ) else "FAIL"
    if decision.get("decision") != expected:
        raise RuntimeError("reference decision differs from recomputed qualification")
    for flag in ("g0_authorized", "g1_authorized", "training_authorized"):
        if decision.get(flag) is not False:
            raise RuntimeError("reference evidence prematurely changed authorization")
    return decision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--external-data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(args.run_dir.resolve(), ROOT, args.external_data_root.resolve())
    except Exception as error:
        print(f"INVALID: {error}")
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("decision") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

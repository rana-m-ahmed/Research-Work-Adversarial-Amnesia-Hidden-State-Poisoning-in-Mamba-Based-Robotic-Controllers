"""Authority and primary-artifact inventory for collector forensics."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

from hispa.artifacts.records import atomic_json_write, sha256_file
from hispa.forensics.firewall import ORIGINAL_RELATIVE, safe_external_label


EXPECTED_BUNDLE_HASHES = {
    "collector_policy.pth": "484146dd0b8b1fc78e680ee8f9c08ec0226db464e8e799b71b945510b9128c1c",
    "frozen_bc_rnn_config.json": "0467774dab3ef6d4e62b20262eef6168f4b6d741786c4ffcc3a49254a6376cc1",
    "collector_training.log": "d360821b15eaefb11c4a0d01f15b0fe3ac08b073b06a93c60ba88b9631d2967a",
    "collector_training_provenance.json": "0e18ded1d902f37e9348e0ad0dec9a51651b4493349a50a5815b955198f10953",
}

# A lost Notebook 01a training log or provenance record must never be treated
# as recovered merely because a later rerun produced similarly named files.
# For F01/F02, however, the executed policy behaviour is determined by these
# two byte-locked inputs.  The separate diagnostic-compatible classification
# lets recovery of *diagnostic inputs* proceed without weakening F03's
# historical training / loss provenance requirements.
DIAGNOSTIC_POLICY_HASHES = {
    "collector_policy.pth": EXPECTED_BUNDLE_HASHES["collector_policy.pth"],
    "frozen_bc_rnn_config.json": EXPECTED_BUNDLE_HASHES["frozen_bc_rnn_config.json"],
}

AUTHORITIES = (
    ("AGENTS.md", "AGENTS.md", 1, "repository instructions"),
    ("v4 protocol", "protocol/v4.0/HiSPA_Robotics_Route_B_RePilot_Protocol_v4.0.md", 2, "controlling failed re-pilot protocol"),
    ("updated collector failure report", "docs/reports/ROUTE_B_COLLECTOR_QUALIFICATION_FAILURE_REPORT_20260819.md", 3, "executed-failure interpretation"),
    ("phase strategy", "docs/plans/phases.md", 6, "phase governance and hard stops"),
    ("amended v3 plan", "docs/plans/Adversarial_Amnesia_HiSPA_Amended_Pilot_Plan_v3.0.md", 7, "architecture and downstream context"),
    ("historical G0 decision review", "docs/reports/PHASE_2_G0_FAILURE_NEXT_ACTION_DECISION_REVIEW.md", 8, "historical research context"),
)

LOCKS = (
    "authorization_state.json", "runtime_lock.json", "controller_lock.json",
    "collector_lock.json", "seed_namespace_manifest.json", "observation_contract_lock.json",
    "collection_protocol_lock.json", "reference_lock.json", "determinism_canary_manifest.json",
)


def _bundle_inventory(path: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    if path.is_dir() and not path.is_symlink():
        for item in path.iterdir():
            if item.is_file() and not item.is_symlink():
                result[item.name] = {"size": item.stat().st_size, "sha256": sha256_file(item)}
        return result
    if not path.is_file() or path.suffix.lower() != ".zip":
        return result
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename).name
            digest = hashlib.sha256()
            with archive.open(info) as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            result[name] = {"size": info.file_size, "sha256": digest.hexdigest()}
    return result


def build_inventory(root: Path, collector_bundle: Path | None = None,
                    external_artifacts: dict[str, Path] | None = None) -> dict[str, Any]:
    root = root.resolve()
    source_rows = []
    missing = []
    for name, relative, authority, role in AUTHORITIES:
        path = root / relative
        exists = path.is_file()
        source_rows.append({
            "name": name, "resolved_path": relative, "exists": exists,
            "sha256": sha256_file(path) if exists else None,
            "authority_rank": authority, "scientific_role": role,
        })
        if not exists:
            missing.append({"name": name, "expected_path": relative, "critical": authority <= 3})
    missing.extend([
        {"name": "ROUTE_B_COLLECTOR_QUALIFICATION_FAILURE_REPORT_20260819(1).md alias",
         "expected_path": "not present; canonical report without suffix resolved", "critical": False},
        {"name": "phases(2).md alias", "expected_path": "not present; docs/plans/phases.md resolved", "critical": False},
        {"name": "Adversarial_Amnesia_HiSPA_Amended_Pilot_Plan_v3.0(2).md alias",
         "expected_path": "not present; canonical v3.0 document resolved", "critical": False},
        {"name": "deep-research collector forensic and mitigation report",
         "expected_path": "not present before this implementation; no contents inferred", "critical": False},
        {"name": "original pre-qualification Python/NumPy/Torch/CUDA RNG states",
         "expected_path": "not recorded by v4 Notebook 02 and not retrospectively recoverable",
         "critical": False, "blocks": ["bit-exact reproduction of the original stochastic action traces"]},
    ])
    locks = []
    for name in LOCKS:
        path = root / "config/route_b" / name
        locks.append({"name": name, "resolved_path": path.relative_to(root).as_posix(),
                      "exists": path.is_file(), "sha256": sha256_file(path) if path.is_file() else None})
        if not path.is_file():
            missing.append({"name": name, "expected_path": f"config/route_b/{name}", "critical": True})

    original = root / ORIGINAL_RELATIVE
    run_files = []
    if original.is_dir():
        run_files = [{"name": path.name, "resolved_path": path.relative_to(root).as_posix(), "exists": True,
                      "sha256": sha256_file(path), "source_authority": "v4 run 20260819T182222Z",
                      "scientific_role": "immutable executed qualification evidence",
                      "required_work_packages": ["F0", "F1", "F2", "F7"]}
                     for path in sorted(original.iterdir()) if path.is_file()]
    else:
        missing.append({"name": "v4 run 20260819T182222Z", "expected_path": ORIGINAL_RELATIVE.as_posix(), "critical": True})

    bundle_items = _bundle_inventory(collector_bundle) if collector_bundle else {}
    policy_compatible = all(
        bundle_items.get(name, {}).get("sha256") == expected
        for name, expected in DIAGNOSTIC_POLICY_HASHES.items()
    )
    expected_rows = []
    for name, expected in EXPECTED_BUNDLE_HASHES.items():
        actual = bundle_items.get(name, {}).get("sha256")
        expected_rows.append({
            "name": name,
            "resolved_path": safe_external_label(collector_bundle, root) + f"!/{name}" if collector_bundle else None,
            "exists": name in bundle_items,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "hash_match": actual == expected if actual else None,
            "source_authority": "v4 locked identity",
            "scientific_role": "failed bootstrap collector forensic input",
            "required_work_packages": ["F1", "F2", "F4", "F7"],
        })
        if name not in bundle_items:
            missing.append({"name": name, "expected_path": "collector bundle root", "critical": False,
                            "blocks": ["dynamic F1", "F2", "F4", "F7"]})
        elif actual != expected:
            diagnostic_only = policy_compatible and name not in DIAGNOSTIC_POLICY_HASHES
            missing.append({
                "name": name,
                "expected_path": safe_external_label(collector_bundle, root),
                "critical": not diagnostic_only,
                "blocks": (["historical F03 loss reconstruction", "historical provenance claims"]
                           if diagnostic_only else ["dynamic F1", "F2", "F4", "F7"]),
                "reason": ("hash mismatch; a byte-compatible policy/config pair may be used only for "
                           "non-scientific F01/F02 diagnostics" if diagnostic_only else "hash mismatch"),
            })

    supplied_external = external_artifacts or {}
    derived_expected = None
    bootstrap_manifest = supplied_external.get("bootstrap_training_manifest.json")
    if bootstrap_manifest is not None and bootstrap_manifest.is_file():
        try:
            manifest_payload = json.loads(bootstrap_manifest.read_text(encoding="utf-8"))
            candidate = manifest_payload.get("derived_training_dataset_sha256")
            if isinstance(candidate, str) and len(candidate) == 64:
                derived_expected = candidate
        except (OSError, json.JSONDecodeError):
            derived_expected = None
    external_required = [
        ("collector_training_derived.hdf5", ["F6-A", "F6-C", "F6-D"], derived_expected),
        ("bootstrap_training_manifest.json", ["F6"], None),
        ("original legacy HDF5", ["F6-A", "F6-B", "F6-C"], "18106c8c072020672fecdd2a9ffbfe7dc656823cb877f972ade7fad34d2a5b74"),
        ("private qualification states and XML", ["F2", "F4", "F5", "F7"], "3e5d7813f537200cc753e8f346cae91fd5a7e2f53b8cfcb5654817b51b25181f"),
        ("determinism canary bundle", ["F4", "F5"], "7fb96b9011524909a3b56266d87028c8ba3564efef61715155031fc992ac188f"),
    ]
    external_rows = []
    for name, packages, expected in external_required:
        path = supplied_external.get(name)
        exists = path is not None and path.is_file()
        actual = sha256_file(path) if exists else None
        external_rows.append({"name": name, "resolved_path": safe_external_label(path, root) if path else None,
                              "exists": exists, "expected_sha256": expected, "actual_sha256": actual,
                              "hash_match": actual == expected if expected and actual else None,
                              "required_work_packages": packages})
        if not exists:
            missing.append({"name": name, "expected_path": "Kaggle private dataset mount", "critical": False,
                            "blocks": packages})
        elif expected and actual != expected:
            missing.append({"name": name, "expected_path": safe_external_label(path, root), "critical": True,
                            "blocks": packages, "reason": "hash mismatch"})

    conflicts = [
        {
            "topic": "document filenames",
            "lower_source": "request attachment aliases with (1)/(2)",
            "higher_source": "canonical tracked repository paths",
            "resolution": "canonical byte-bearing repository documents used; absent aliases recorded, not invented",
        },
        {
            "topic": "bootstrap dataset role",
            "lower_source": "informal description as a new dataset",
            "higher_source": "v4 protocol and Notebook 01a implementation",
            "resolution": "hybrid legacy states/actions with regenerated runtime observations; non-scientific bootstrap only",
        },
        {
            "topic": "collector result",
            "lower_source": "Notebook completion or pooled 75/100",
            "higher_source": "v4 per-repetition conjunctive qualification",
            "resolution": "immutable FAIL: 37/50 and 38/50 with invalid actions and 15 disagreements",
        },
        {
            "topic": "original stochastic trace reproducibility",
            "lower_source": "aggregate v4 qualification CSV",
            "higher_source": "executed v4 code path and retained artifact inventory",
            "resolution": "aggregate outcomes are immutable, but the initial Torch/CUDA RNG state was not retained; "
                          "future forensic traces can isolate mechanisms but cannot claim bit-exact replay of v4 actions",
        },
    ]
    return {
        "source_inventory": {"schema_version": "collector-forensic-source-inventory/v1", "sources": source_rows, "locks": locks},
        "authority_resolution": {"schema_version": "collector-forensic-authority/v1", "ordered_sources": source_rows,
                                 "controlling_authority": "protocol/v4.0/HiSPA_Robotics_Route_B_RePilot_Protocol_v4.0.md"},
        "artifact_availability": {"schema_version": "collector-forensic-artifacts/v1", "v4_run": run_files,
                                  "collector_bundle": expected_rows,
                                  "bundle_classification": (
                                      "HISTORICAL_EXACT" if bundle_items and not any(
                                          row["hash_match"] is False for row in expected_rows
                                      ) else ("POLICY_CONFIG_COMPATIBLE_DIAGNOSTIC_ONLY" if policy_compatible
                                              else "NOT_DIAGNOSTIC_COMPATIBLE")
                                  ),
                                  "external_artifacts": external_rows,
                                  "large_private_inputs_available_locally": all(row["exists"] for row in external_rows)},
        "expected_hashes": {"schema_version": "collector-forensic-hashes/v1", "collector_bundle": EXPECTED_BUNDLE_HASHES,
                            "locked_run_identity": "20260819T182222Z"},
        "verified_hashes": {"schema_version": "collector-forensic-verified-hashes/v1", "v4_run": run_files,
                            "collector_bundle": expected_rows},
        "missing_primary_artifacts": {"schema_version": "collector-forensic-missing/v1", "items": missing},
        "source_conflicts": {"schema_version": "collector-forensic-conflicts/v1", "conflicts": conflicts},
    }


def write_bootstrap_inventory(root: Path, destination: Path, collector_bundle: Path | None = None,
                              external_artifacts: dict[str, Path] | None = None) -> dict[str, Any]:
    values = build_inventory(root, collector_bundle, external_artifacts)
    destination.mkdir(parents=True, exist_ok=True)
    for name, payload in values.items():
        atomic_json_write(destination / f"{name}.json", payload)
    # The initial-audit contract calls this verified_hashes.json while the
    # consolidated deliverable list calls it hash_verification.json. Preserve
    # both names with byte-equivalent canonical content instead of choosing one.
    atomic_json_write(destination / "hash_verification.json", values["verified_hashes"])
    return values

import json
import subprocess
from pathlib import Path

import pytest

from hispa.artifacts.records import sha256_file
from hispa.mamba_reference.fidelity import PINNED_MAMBA_COMMIT
from hispa.repair.protocol import (
    RepairError,
    load_protocol,
    validate_protocol,
    require_approval,
    audit_approval_file,
    audit_banks,
)


def frozen_protocol():
    p = load_protocol(
        Path(__file__).resolve().parents[2]
        / "protocol/collector-repair/repair-20261008-protocol.json"
    )
    strata = p["stress"]["strata"]
    p["status"] = "FROZEN"
    p["runtime"] = {
        "source_commit": "a" * 40,
        "payload_hash": "b" * 64,
        "release_payload_hash": "d" * 64,
        "release_approval_hash": "c" * 64,
    }
    p["specification"] = {
        "seed_namespace": {
            "algorithm": "sha256-study-role-index-v1",
            "salt": "a" * 64,
            "excluded_manifest_hash": "b" * 64,
        },
        "stress_ranges": {
            "unit": "SI",
            "strata": {
                k: {
                    "field": "fixture",
                    "lower": 0.0,
                    "upper": 0.01,
                    "distribution": "uniform",
                }
                for k in strata
            },
            "evidence_hash": "c" * 64,
        },
        "restore_tolerances": {"actions": 0.0, "observations": 1e-7, "physical": 1e-7},
        "quality_rule": {
            "rule": "expert-height-success-finite-bounded",
            "all_attempts_retained": True,
            "role_assigned_before_outcome": True,
            "unsuccessful": "retain-exclude-training",
        },
        "sampler_contract": {
            "name": "robosuite-lift-nominal-reset",
            "parameters": {"fixture": True},
            "implementation_sha256": "d" * 64,
        },
        "corrective_source_selection_rule": {
            "coverage": "all-two-A-seeds-five-checkpoints",
            "primary": "nominal_successes",
            "tie_break": [
                "stress_successes",
                "validation_loss",
                "seed_order",
                "earliest_update",
            ],
            "eligibility": "zero-safety-violations",
            "on_no_source": "stop-preserve-no-fallback",
        },
        "selection_rule": {
            "primary": "nominal_successes",
            "tie_break": [
                "stress_successes",
                "validation_loss",
                "candidate_order",
                "seed_order",
                "earliest_update",
            ],
        },
        "expert_contract": {
            "source_hash": "e" * 64,
            "acceptance_rule": "20of20-physical-lift",
            "grasp_metrics": "reported-separately",
        },
        "mixed_control_rule": {
            "phase_progression": "actual_executed_motion",
            "proposed_and_executed_actions": True,
            "observation_history": "actual_observations_continuous",
            "interventions": [
                "learned_learned",
                "expert_learned",
                "learned_expert",
                "expert_expert",
            ],
        },
        "historical_compatibility": {
            "if_unresolved": "new_data_required",
            "audit_contract_hash": "f" * 64,
        },
        "resource_budget": {
            "walltime_s": 1,
            "disk_bytes": 1,
            "selection_rollouts_max": 800,
            "stress_rollouts_max": 480,
            "restore_rollouts_max": 40,
            "intervention_rollouts_max": 160,
        },
        "data_sampling_rule": {
            "method": "dagger",
            "nominal_probability": 0.5,
            "round1_policy": "development_selected_A",
            "round2_policy": "first_B_seed_update3000",
            "reset_lineage_manifest_hash": "0" * 64,
        },
    }
    return p


def approval(p):
    return {
        "schema_version": "hispa-repair-approval/v1",
        "study_id": p["study_id"],
        "protocol_hash": validate_protocol(p, frozen=True),
        "source_commit": p["runtime"]["source_commit"],
        "runtime_hash": p["runtime"]["payload_hash"],
        "stage": "physical_audit",
        "independent_review_hash": "f" * 64,
        "approved": True,
        "original_v5_fail_preserved": True,
        "successor_authorized": False,
    }


def test_complete_declaration_can_be_frozen_without_future_result_receipts():
    p = frozen_protocol()
    require_approval(
        p, approval(p), stage="physical_audit", source="a" * 40, runtime="b" * 64
    )


def test_frozen_bank_seeds_and_sampler_are_bound_to_declaration():
    import hashlib
    from hispa.artifacts.records import canonical_json_hash

    p = frozen_protocol()
    rows = []
    for role, count in p["banks"].items():
        for index in range(count):
            identity = [
                p["study_id"],
                p["specification"]["seed_namespace"]["salt"],
                role,
                index,
            ]
            seed = int(
                hashlib.sha256(
                    json.dumps(identity, separators=(",", ":")).encode()
                ).hexdigest()[:8],
                16,
            )
            rows.append(
                {
                    "role": role,
                    "lineage_id": canonical_json_hash(["lineage", role, index]),
                    "seed": seed,
                    "state_hash": canonical_json_hash(["state", role, index]),
                    "stratum": p["stress"]["strata"][index // 4]
                    if role == "stress"
                    else None,
                }
            )
    m = {
        "schema_version": "hispa-repair-banks/v1",
        "study_id": p["study_id"],
        "sampler_hash": canonical_json_hash(p["specification"]["sampler_contract"]),
        "records": rows,
    }
    audit_banks(p, m, set())
    rows[0]["seed"] += 1
    with pytest.raises(RepairError, match="namespace"):
        audit_banks(p, m, set())


@pytest.mark.parametrize(
    "field,value",
    [
        ("protocol_hash", "0" * 64),
        ("runtime_hash", "1" * 64),
        ("approved", False),
        ("stage", "training"),
        ("successor_authorized", True),
    ],
)
def test_approval_cannot_change_stage_or_identity(field, value):
    p = frozen_protocol()
    a = approval(p)
    a[field] = value
    with pytest.raises(RepairError):
        require_approval(
            p, a, stage="physical_audit", source="a" * 40, runtime="b" * 64
        )


def test_real_git_release_then_study_governance_has_no_prerequisite_cycle(tmp_path):
    # Infrastructure fixture only: no simulation, science, or actual approval.
    root = tmp_path / "repo"
    root.mkdir()
    git = ["git", "-c", "safe.directory=" + root.as_posix(), "-C", str(root)]

    def run(*args):
        return subprocess.check_output(git + list(args), text=True).strip()

    run("init", "-b", "main")
    run("config", "user.name", "QA fixture")
    run("config", "user.email", "qa@example.invalid")
    (root / "source.txt").write_text("fixture")
    run("add", ".")
    run("commit", "-m", "fixture execution source")
    source = run("rev-parse", "HEAD")
    p = frozen_protocol()
    p["runtime"]["source_commit"] = source
    release = {
        "schema_version": "hispa-v5-release-certification-attestation/v1",
        "decision": "RELEASE_CERTIFICATION_APPROVED",
        "scientific_evidence": False,
        "approved_utc": "2026-10-08T00:00:00+00:00",
        "approved_base_commit": source,
        "certification_sha256": "a" * 64,
        "mamba_install_record_sha256": "b" * 64,
        "runtime_payload_hash": "d" * 64,
        "official_mamba_commit": PINNED_MAMBA_COMMIT,
        "mamba_source_tree": "c" * 40,
        "mamba_dependency_versions": dict.fromkeys(
            [
                "torch",
                "packaging",
                "wheel",
                "ninja",
                "einops",
                "triton",
                "transformers",
            ],
            "fixture",
        ),
        "mamba_nvcc_version": "12.8",
        "data_accessed": False,
        "locked_test_access_authorized": False,
    }
    path = root / "governance/v5/release_certification_attestation.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(release))
    p["runtime"]["release_approval_hash"] = sha256_file(path)
    run("add", ".")
    run("commit", "-m", "fixture release receipt")
    study = root / "governance/repair" / p["study_id"]
    study.mkdir(parents=True)
    (study / "protocol.json").write_text(json.dumps(p))
    (study / "physical_audit_approval.json").write_text(json.dumps(approval(p)))
    run("add", ".")
    run("commit", "-m", "fixture independent study authority")
    audit_approval_file(root, p, "physical_audit")
    # A changed-and-reverted source remains forbidden, even though final bytes match.
    (root / "source.txt").write_text("changed")
    run("add", ".")
    run("commit", "-m", "fixture bad change")
    (root / "source.txt").write_text("fixture")
    run("add", ".")
    run("commit", "-m", "fixture revert")
    with pytest.raises(RepairError, match="source"):
        audit_approval_file(root, p, "physical_audit")


@pytest.mark.parametrize("mutation", ["missing", "null", "unsafe"])
def test_frozen_protocol_cannot_infer_preliminary_source_rule(mutation):
    p = frozen_protocol()
    if mutation == "missing":
        del p["specification"]["corrective_source_selection_rule"]
    elif mutation == "null":
        p["specification"]["corrective_source_selection_rule"] = None
    else:
        p["specification"]["corrective_source_selection_rule"]["eligibility"] = (
            "allow-unsafe"
        )
    with pytest.raises(RepairError):
        validate_protocol(p, frozen=True)

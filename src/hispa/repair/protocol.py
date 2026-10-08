"""Fail-closed protocol and role identities for a separately approved study."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from hispa.artifacts.records import canonical_json_hash, sha256_file


class RepairError(RuntimeError):
    """A repair contract, input or continuation invariant failed."""


ROLES = {
    "expert_smoke": 20,
    "development": 40,
    "stress": 24,
    "confirmation": 1000,
    "qualification": 50,
}
STAGES = (
    "physical_audit",
    "expert_smoke",
    "restore",
    "mixed_control",
    "data",
    "training",
    "development",
    "confirmation",
    "qualification",
)
CHECKPOINT_UPDATES = [50, 250, 1000, 3000, 6000]


def validate_source_selection_rule(rule: dict) -> None:
    """Preliminary learner selection is distinct from final competence gates."""
    if (
        not isinstance(rule, dict)
        or set(rule)
        != {"coverage", "primary", "tie_break", "eligibility", "on_no_source"}
        or (
            rule["coverage"] != "all-two-A-seeds-five-checkpoints"
            or rule["primary"] != "nominal_successes"
            or rule["tie_break"]
            != ["stress_successes", "validation_loss", "seed_order", "earliest_update"]
            or rule["eligibility"]
            not in {"zero-safety-violations", "final-stress-and-zero-safety-violations"}
            or rule["on_no_source"] != "stop-preserve-no-fallback"
        )
    ):
        raise RepairError("preliminary A source-selection rule is unresolved")


def digest(value: str, length: int = 64) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch("[0-9a-f]{" + str(length) + "}", value) is not None
    )


def _complete_specification(spec: dict, strata: list[str]) -> None:
    """Typed prospective declarations: non-null alone must never mean frozen."""

    def exact(name, fields):
        value = spec[name]
        if not isinstance(value, dict) or set(value) != set(fields):
            raise RepairError("incomplete typed specification: " + name)
        return value

    namespace = exact("seed_namespace", {"algorithm", "salt", "excluded_manifest_hash"})
    if namespace["algorithm"] != "sha256-study-role-index-v1" or not all(
        digest(namespace[k]) for k in ("salt", "excluded_manifest_hash")
    ):
        raise RepairError("seed namespace is unresolved")
    ranges = exact("stress_ranges", {"unit", "strata", "evidence_hash"})
    if (
        ranges["unit"] != "SI"
        or not digest(ranges["evidence_hash"])
        or not isinstance(ranges["strata"], dict)
        or set(ranges["strata"]) != set(strata)
    ):
        raise RepairError("physical stress range identity differs")
    for r in ranges["strata"].values():
        if (
            not isinstance(r, dict)
            or set(r) != {"field", "lower", "upper", "distribution"}
            or (
                not isinstance(r["field"], str)
                or not r["field"]
                or r["distribution"] not in {"uniform", "fixed"}
                or any(
                    type(r[k]) not in (float, int) or not math.isfinite(r[k])
                    for k in ("lower", "upper")
                )
                or r["lower"] > r["upper"]
            )
        ):
            raise RepairError("stress ranges must be declared physical values")
    tolerances = exact("restore_tolerances", {"actions", "observations", "physical"})
    if any(
        type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1e-5
        for v in tolerances.values()
    ):
        raise RepairError("restore tolerance is unresolved or materially permissive")
    quality = exact(
        "quality_rule",
        {
            "rule",
            "all_attempts_retained",
            "role_assigned_before_outcome",
            "unsuccessful",
        },
    )
    if quality != {
        "rule": "expert-height-success-finite-bounded",
        "all_attempts_retained": True,
        "role_assigned_before_outcome": True,
        "unsuccessful": "retain-exclude-training",
    }:
        raise RepairError("nominal quality/replacement rule differs")
    sampler = exact("sampler_contract", {"name", "parameters", "implementation_sha256"})
    if (
        sampler["name"] != "robosuite-lift-nominal-reset"
        or not isinstance(sampler["parameters"], dict)
        or not sampler["parameters"]
        or not digest(sampler["implementation_sha256"])
    ):
        raise RepairError("nominal sampler is unresolved")
    selection = exact("selection_rule", {"primary", "tie_break"})
    if selection != {
        "primary": "nominal_successes",
        "tie_break": [
            "stress_successes",
            "validation_loss",
            "candidate_order",
            "seed_order",
            "earliest_update",
        ],
    }:
        raise RepairError("development selection rule differs")
    source_selection = exact(
        "corrective_source_selection_rule",
        {"coverage", "primary", "tie_break", "eligibility", "on_no_source"},
    )
    validate_source_selection_rule(source_selection)
    expert = exact(
        "expert_contract", {"source_hash", "acceptance_rule", "grasp_metrics"}
    )
    if (
        not digest(expert["source_hash"])
        or expert["acceptance_rule"] != "20of20-physical-lift"
        or expert["grasp_metrics"] != "reported-separately"
    ):
        raise RepairError("expert prospective acceptance declaration is unresolved")
    mixed = exact(
        "mixed_control_rule",
        {
            "phase_progression",
            "proposed_and_executed_actions",
            "observation_history",
            "interventions",
        },
    )
    if (
        mixed["phase_progression"] != "actual_executed_motion"
        or mixed["proposed_and_executed_actions"] is not True
        or mixed["observation_history"] != "actual_observations_continuous"
        or mixed["interventions"]
        != ["learned_learned", "expert_learned", "learned_expert", "expert_expert"]
    ):
        raise RepairError("mixed-control oracle is unresolved")
    history = exact(
        "historical_compatibility", {"if_unresolved", "audit_contract_hash"}
    )
    if history["if_unresolved"] != "new_data_required" or not digest(
        history["audit_contract_hash"]
    ):
        raise RepairError(
            "historical compatibility audit/fallback declaration is unresolved"
        )
    budget = exact(
        "resource_budget",
        {
            "walltime_s",
            "disk_bytes",
            "selection_rollouts_max",
            "stress_rollouts_max",
            "restore_rollouts_max",
            "intervention_rollouts_max",
        },
    )
    if (
        any(type(v) is not int or v <= 0 for v in budget.values())
        or budget["selection_rollouts_max"] != 800
    ):
        raise RepairError("resource/rollout budgets are unresolved")
    sampling = exact(
        "data_sampling_rule",
        {
            "method",
            "nominal_probability",
            "round1_policy",
            "round2_policy",
            "reset_lineage_manifest_hash",
        },
    )
    if (
        sampling["method"] != "dagger"
        or sampling["nominal_probability"] != 0.5
        or sampling["round1_policy"] != "development_selected_A"
        or sampling["round2_policy"] != "first_B_seed_update3000"
        or not digest(sampling["reset_lineage_manifest_hash"])
    ):
        raise RepairError("corrective collection/sampling rule is unresolved")


def validate_protocol(p: dict, *, frozen: bool = False) -> str:
    required = {
        "schema_version",
        "study_id",
        "status",
        "original_fail",
        "banks",
        "training",
        "confirmation",
        "stress",
        "specification",
        "runtime",
        "scientific_evidence",
        "successor_authorized",
    }
    if set(p) != required or p["schema_version"] != "hispa-collector-repair/v1":
        raise RepairError("repair protocol exact schema differs")
    if p["scientific_evidence"] is not False or p["successor_authorized"] is not False:
        raise RepairError("protocol cannot contain gate evidence or successor approval")
    if not re.fullmatch(r"repair-[0-9]{8}-[a-z0-9-]+", p["study_id"]):
        raise RepairError("unsafe study identity")
    fail = p["original_fail"]
    if fail != {
        "run_id": "20261007T034826Z",
        "decision": "FAIL",
        "evidence_commit": "318cd19df252ffd49982987345d0b60c35c1ee48",
    }:
        raise RepairError("original failed study binding differs")
    if p["banks"] != ROLES:
        raise RepairError("bank sizes must remain exactly the reviewed envelope")
    training = p["training"]
    if training != {
        "candidates": ["A", "B"],
        "candidate_C_enabled": False,
        "seeds": [2026100801, 2026100802],
        "max_updates": 6000,
        "checkpoint_updates": CHECKPOINT_UPDATES,
        "batch_episodes": 8,
        "learning_rate": 0.0001,
        "weight_decay": 0.0,
        "loss_reduction": "valid_timestep_mean",
        "arm_weight": 1.0,
        "gripper_weight": 1.0,
        "recurrence": "whole_episode",
        "max_episode_steps": 400,
        "nominal_attempt_cap": 200,
        "corrective_round_attempt_cap": 60,
        "corrective_rounds": 2,
        "B_round_boundary": 3000,
        "nominal_sampling_probability": 0.5,
    }:
        raise RepairError("training envelope changed; explicit revised review required")
    if p["confirmation"] != {
        "states": 1000,
        "minimum_successes": 962,
        "safety_violations_max": 0,
        "evaluate_selected_once": True,
    }:
        raise RepairError("confirmation rule changed")
    if p["stress"] != {
        "minimum_successes": 20,
        "per_stratum_minimum": 3,
        "strata": [
            "horizontal_alignment",
            "orientation",
            "close_timing",
            "missed_grasp",
            "reopen_realign",
            "grasp_maintenance_lift",
        ],
    }:
        raise RepairError("stress rule changed")
    fields = {
        "seed_namespace",
        "stress_ranges",
        "restore_tolerances",
        "quality_rule",
        "sampler_contract",
        "selection_rule",
        "corrective_source_selection_rule",
        "expert_contract",
        "mixed_control_rule",
        "historical_compatibility",
        "resource_budget",
        "data_sampling_rule",
    }
    if set(p["specification"]) != fields:
        raise RepairError("specification fields differ")
    if p["status"] not in {"IMPLEMENTATION_DRAFT", "FROZEN"}:
        raise RepairError("protocol status is invalid")
    if frozen or p["status"] == "FROZEN":
        if p["status"] != "FROZEN" or any(
            v is None for v in p["specification"].values()
        ):
            raise RepairError("protocol specification is incomplete or not frozen")
        _complete_specification(p["specification"], p["stress"]["strata"])
        if set(p["runtime"]) != {
            "source_commit",
            "payload_hash",
            "release_approval_hash",
            "release_payload_hash",
        } or not all(
            digest(v, 40 if k == "source_commit" else 64)
            for k, v in p["runtime"].items()
        ):
            raise RepairError("source/runtime/release bindings remain unresolved")
    return canonical_json_hash(p)


def load_protocol(path: Path, *, frozen: bool = False) -> dict:
    p = json.loads(path.read_text(encoding="utf-8"))
    validate_protocol(p, frozen=frozen)
    return p


def require_approval(
    p: dict, approval: dict, *, stage: str, source: str, runtime: str
) -> None:
    """Validate a caller-supplied independently committed authority binding.

    The caller must authenticate the tracked approval with its clean repository
    review; arbitrary private JSON is not an execution authority.
    """
    protocol_hash = validate_protocol(p, frozen=True)
    required = {
        "schema_version",
        "study_id",
        "protocol_hash",
        "source_commit",
        "runtime_hash",
        "stage",
        "independent_review_hash",
        "approved",
        "original_v5_fail_preserved",
        "successor_authorized",
    }
    if (
        set(approval) != required
        or approval["schema_version"] != "hispa-repair-approval/v1"
        or stage not in STAGES
        or approval["stage"] != stage
        or approval["study_id"] != p["study_id"]
        or approval["protocol_hash"] != protocol_hash
        or approval["source_commit"] != source
        or source != p["runtime"]["source_commit"]
        or approval["runtime_hash"] != runtime
        or runtime != p["runtime"]["payload_hash"]
        or not digest(approval["independent_review_hash"])
        or approval["approved"] is not True
        or approval["original_v5_fail_preserved"] is not True
        or approval["successor_authorized"] is not False
    ):
        raise RepairError(
            "separate independent stage approval is missing or inconsistent"
        )


def audit_banks(p: dict, manifest: dict, forbidden_lineages: set[str]) -> str:
    """Validate reset-lineage isolation without opening observations or states."""
    if set(manifest) != {"schema_version", "study_id", "sampler_hash", "records"} or (
        manifest["schema_version"] != "hispa-repair-banks/v1"
        or manifest["study_id"] != p["study_id"]
        or not digest(manifest["sampler_hash"])
    ):
        raise RepairError("bank manifest contract differs")
    if p["status"] == "FROZEN" and manifest["sampler_hash"] != canonical_json_hash(
        p["specification"]["sampler_contract"]
    ):
        raise RepairError("bank sampler differs from frozen specification")
    seen, seeds, state_hashes, counts = set(), set(), set(), {k: 0 for k in ROLES}
    stress = {k: 0 for k in p["stress"]["strata"]}
    for record in manifest["records"]:
        if set(record) != {"role", "lineage_id", "seed", "state_hash", "stratum"}:
            raise RepairError("bank record fields differ")
        role, lineage, seed = record["role"], record["lineage_id"], record["seed"]
        if (
            role not in ROLES
            or not digest(lineage)
            or lineage in seen
            or lineage in forbidden_lineages
            or type(seed) is not int
            or not 0 <= seed < 2**32
            or seed in seeds
            or seed == 43
            or not digest(record["state_hash"])
            or record["state_hash"] in state_hashes
        ):
            raise RepairError(
                "bank roles, seeds or reset lineages overlap or are invalid"
            )
        if p["status"] == "FROZEN":
            import hashlib

            namespace = p["specification"]["seed_namespace"]
            seed_identity = [p["study_id"], namespace["salt"], role, counts[role]]
            generated = int(
                hashlib.sha256(
                    json.dumps(seed_identity, separators=(",", ":")).encode()
                ).hexdigest()[:8],
                16,
            )
            if seed != generated:
                raise RepairError(
                    "bank seed does not match frozen role/index namespace"
                )
        if role == "stress":
            if record["stratum"] not in stress:
                raise RepairError("stress stratum is missing")
            stress[record["stratum"]] += 1
        elif record["stratum"] is not None:
            raise RepairError("nominal bank cannot contain stress labels")
        seen.add(lineage)
        seeds.add(seed)
        state_hashes.add(record["state_hash"])
        counts[role] += 1
    if counts != ROLES or any(v != 4 for v in stress.values()):
        raise RepairError("bank population or stratum counts differ")
    return canonical_json_hash(manifest)


def audit_approval_file(root: Path, p: dict, stage: str) -> dict:
    """Require an exact tracked main-tree approval; refuse an untracked bypass."""
    import subprocess

    relative = f"governance/repair/{p['study_id']}/{stage}_approval.json"
    git = ["git", "-c", "safe.directory=" + root.resolve().as_posix(), "-C", str(root)]
    if (
        subprocess.check_output(git + ["branch", "--show-current"], text=True).strip()
        != "main"
    ):
        raise RepairError("repair execution requires main")
    if subprocess.check_output(git + ["status", "--porcelain"], text=True).strip():
        raise RepairError("repair execution requires a clean checkout")
    source = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    # The approved execution source is an ancestor of linear governance commits.
    if subprocess.run(
        git + ["merge-base", "--is-ancestor", p["runtime"]["source_commit"], source],
        capture_output=True,
    ).returncode:
        raise RepairError("approved execution source is not an ancestor")
    release_relative = "governance/v5/release_certification_attestation.json"
    study_prefix = f"governance/repair/{p['study_id']}/"
    commits = subprocess.check_output(
        git + ["rev-list", "--reverse", p["runtime"]["source_commit"] + "..HEAD"],
        text=True,
    ).splitlines()
    if not commits:
        raise RepairError("fresh release and repair approval commits are absent")
    parent = p["runtime"]["source_commit"]
    for index, commit in enumerate(commits):
        ancestry = subprocess.check_output(
            git + ["rev-list", "--parents", "-n", "1", commit], text=True
        ).split()
        changed = subprocess.check_output(
            git + ["diff-tree", "--no-commit-id", "--name-only", "-r", commit],
            text=True,
        ).splitlines()
        if (
            ancestry != [commit, parent]
            or (index == 0 and changed != [release_relative])
            or (
                index > 0 and any(not name.startswith(study_prefix) for name in changed)
            )
        ):
            raise RepairError(
                "execution source or release approval changed after certification"
            )
        parent = commit
    release_path = root / release_relative
    if (
        release_path.is_symlink()
        or sha256_file(release_path) != p["runtime"]["release_approval_hash"]
    ):
        raise RepairError("fresh release approval bytes differ")
    # The existing V5 validator deliberately excludes this separate study's
    # governance descendants. Do not weaken it; validate this linear history.
    release = json.loads(release_path.read_text())
    from hispa.mamba_reference.fidelity import PINNED_MAMBA_COMMIT

    release_fields = {
        "schema_version",
        "decision",
        "scientific_evidence",
        "approved_utc",
        "approved_base_commit",
        "certification_sha256",
        "mamba_install_record_sha256",
        "runtime_payload_hash",
        "official_mamba_commit",
        "mamba_source_tree",
        "mamba_dependency_versions",
        "mamba_nvcc_version",
        "data_accessed",
        "locked_test_access_authorized",
    }
    if (
        set(release) != release_fields
        or release.get("schema_version")
        != "hispa-v5-release-certification-attestation/v1"
        or release.get("decision") != "RELEASE_CERTIFICATION_APPROVED"
        or release.get("scientific_evidence") is not False
        or release.get("data_accessed") is not False
        or release.get("locked_test_access_authorized") is not False
        or not all(
            digest(release.get(k))
            for k in (
                "certification_sha256",
                "mamba_install_record_sha256",
                "runtime_payload_hash",
            )
        )
        or release.get("approved_base_commit") != p["runtime"]["source_commit"]
        or release.get("runtime_payload_hash") != p["runtime"]["release_payload_hash"]
        or release.get("official_mamba_commit") != PINNED_MAMBA_COMMIT
        or not digest(release.get("mamba_source_tree"), 40)
        or not isinstance(release.get("mamba_dependency_versions"), dict)
        or set(release["mamba_dependency_versions"])
        != {"torch", "packaging", "wheel", "ninja", "einops", "triton", "transformers"}
        or any(
            not isinstance(v, str) or not v
            for v in release["mamba_dependency_versions"].values()
        )
        or not isinstance(release.get("mamba_nvcc_version"), str)
        or not release["mamba_nvcc_version"]
    ):
        raise RepairError("release approval does not certify this execution source")
    import datetime as dt

    if dt.datetime.fromisoformat(release["approved_utc"]).tzinfo is None:
        raise RepairError("release approval date lacks a timezone")
    frozen_protocol = json.loads(
        subprocess.check_output(
            git + ["show", "HEAD:" + study_prefix + "protocol.json"]
        )
    )
    if canonical_json_hash(frozen_protocol) != validate_protocol(p, frozen=True):
        raise RepairError("frozen protocol is not the exact committed study file")
    tracked = subprocess.check_output(git + ["show", f"HEAD:{relative}"])
    path = root / relative
    if not path.is_file() or path.read_bytes() != tracked:
        raise RepairError("approval is not the exact committed file")
    approval = json.loads(tracked)
    require_approval(
        p,
        approval,
        stage=stage,
        source=p["runtime"]["source_commit"],
        runtime=p["runtime"]["payload_hash"],
    )
    return approval

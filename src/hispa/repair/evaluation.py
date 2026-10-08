"""Full-bank counting and fixed-weight recurrent inference regression helpers."""

from __future__ import annotations

from collections import Counter

from hispa.repair.protocol import RepairError, digest


def assess_bank(
    records: list[dict],
    expected_ids: list[str],
    *,
    role: str,
    checkpoint_hash: str,
    protocol_hash: str,
    bank_hash: str,
) -> dict:
    sizes = {
        "expert_smoke": 20,
        "development": 40,
        "stress": 24,
        "confirmation": 1000,
        "qualification": 50,
    }
    if (
        role not in sizes
        or len(expected_ids) != sizes[role]
        or len(set(expected_ids)) != len(expected_ids)
    ):
        raise RepairError("evaluation bank is not the complete declared population")
    if not all(digest(v) for v in (checkpoint_hash, protocol_hash, bank_hash)):
        raise RepairError("selected-policy evaluation identity unresolved")
    if len(records) != len(expected_ids) or {r["lineage_id"] for r in records} != set(
        expected_ids
    ):
        raise RepairError("partial, duplicate or substituted evaluation states")
    safety = successes = 0
    strata = Counter()
    stratum_success = Counter()
    for r in records:
        if set(r) != {
            "lineage_id",
            "success",
            "safety_violations",
            "stratum",
            "checkpoint_hash",
            "protocol_hash",
            "bank_hash",
            "termination_reason",
        }:
            raise RepairError("rollout fields differ")
        if (
            type(r["success"]) is not bool
            or type(r["safety_violations"]) is not int
            or r["safety_violations"] < 0
            or r["checkpoint_hash"] != checkpoint_hash
            or r["protocol_hash"] != protocol_hash
            or r["bank_hash"] != bank_hash
            or r["termination_reason"]
            not in {"success", "horizon", "safety", "runtime_error"}
        ):
            raise RepairError("rollout identity or termination is invalid")
        if r["termination_reason"] == "runtime_error":
            raise RepairError(
                "runtime-incomplete bank cannot issue a competence result"
            )
        if r["termination_reason"] == "safety" and r["safety_violations"] == 0:
            raise RepairError("safety termination without violation")
        if r["success"] != (r["termination_reason"] == "success"):
            raise RepairError("task success and termination contradict")
        if role == "stress":
            strata[r["stratum"]] += 1
            stratum_success[r["stratum"]] += r["success"]
        elif r["stratum"] is not None:
            raise RepairError("nominal result has stress label")
        successes += r["success"]
        safety += r["safety_violations"]
    minimum = {
        "expert_smoke": 20,
        "confirmation": 962,
        "qualification": 45,
        "stress": 20,
    }
    passed = safety == 0 and successes >= minimum.get(role, 0)
    if role == "stress":
        # Fixed stratum identities rather than accepting arbitrary labels.
        names = {
            "horizontal_alignment",
            "orientation",
            "close_timing",
            "missed_grasp",
            "reopen_realign",
            "grasp_maintenance_lift",
        }
        if set(strata) != names or any(n != 4 for n in strata.values()):
            raise RepairError("stress coverage differs")
        passed = passed and all(stratum_success[k] >= 3 for k in names)
    return {
        "schema_version": "hispa-repair-bank-assessment/v1",
        "role": role,
        "decision": "CRITERION_MET_REQUIRES_REVIEW" if passed else "FAIL",
        "states": len(records),
        "successes": successes,
        "safety_violations": safety,
        "checkpoint_hash": checkpoint_hash,
        "protocol_hash": protocol_hash,
        "bank_hash": bank_hash,
        "stratum_successes": dict(stratum_success),
        "scientific_evidence": False,
        "successor_authorized": False,
    }


def chunked_inference(model, observations, chunk_size: int):
    """Fixed weights, continuous state; reset only at episode start."""
    import torch

    if type(chunk_size) is not int or chunk_size <= 0 or observations.ndim != 3:
        raise RepairError("invalid recurrent inference chunk")
    model.eval()
    state = None
    actions = []
    with torch.no_grad():
        for start in range(0, observations.shape[1], chunk_size):
            out = model(observations[:, start : start + chunk_size], state)
            state = out["state"]
            actions.append(out["action"])
    return torch.cat(actions, dim=1), state

"""Bounded development-only selection before a sealed bank is revealed."""

from __future__ import annotations

import math

from hispa.repair.protocol import RepairError, CHECKPOINT_UPDATES, digest


def select_development(
    records: list[dict], *, development_bank_hash: str, stress_bank_hash: str
) -> dict:
    """Select deterministically; no confirmation or qualification scores accepted.

    Caller must first authenticate complete physical bank-assessment receipts.
    Every planned run/checkpoint must be present; unsuccessful models cannot be
    silently dropped. One selected policy proceeds to separate confirmation.
    """
    if not digest(development_bank_hash) or not digest(stress_bank_hash):
        raise RepairError("selection bank identities unresolved")
    expected = {
        (c, s, u)
        for c in ("A", "B")
        for s in (2026100801, 2026100802)
        for u in CHECKPOINT_UPDATES
    }
    seen = set()
    eligible = []
    for r in records:
        if set(r) != {
            "candidate",
            "seed",
            "update",
            "checkpoint_hash",
            "development_bank_hash",
            "stress_bank_hash",
            "nominal_successes",
            "stress_successes",
            "stratum_successes",
            "safety_violations",
            "validation_loss",
        }:
            raise RepairError("selection accepts only declared development fields")
        identity = (r["candidate"], r["seed"], r["update"])
        strata = {
            "horizontal_alignment",
            "orientation",
            "close_timing",
            "missed_grasp",
            "reopen_realign",
            "grasp_maintenance_lift",
        }
        if (
            identity not in expected
            or identity in seen
            or not digest(r["checkpoint_hash"])
            or r["development_bank_hash"] != development_bank_hash
            or r["stress_bank_hash"] != stress_bank_hash
            or type(r["nominal_successes"]) is not int
            or not 0 <= r["nominal_successes"] <= 40
            or type(r["stress_successes"]) is not int
            or not 0 <= r["stress_successes"] <= 24
            or type(r["safety_violations"]) is not int
            or r["safety_violations"] < 0
            or not isinstance(r["stratum_successes"], dict)
            or set(r["stratum_successes"]) != strata
            or any(
                type(v) is not int or not 0 <= v <= 4
                for v in r["stratum_successes"].values()
            )
            or sum(r["stratum_successes"].values()) != r["stress_successes"]
            or type(r["validation_loss"]) not in (int, float)
            or not math.isfinite(r["validation_loss"])
            or r["validation_loss"] < 0
        ):
            raise RepairError(
                "development selection identity, coverage or metrics differ"
            )
        seen.add(identity)
        if (
            r["safety_violations"] == 0
            and r["stress_successes"] >= 20
            and min(r["stratum_successes"].values()) >= 3
        ):
            eligible.append(r)
    if seen != expected:
        raise RepairError(
            "selection requires all fixed candidate/seed/checkpoint results"
        )
    if not eligible:
        return {
            "decision": "FAIL",
            "selected": None,
            "scientific_evidence": False,
            "successor_authorized": False,
        }
    selected = min(
        eligible,
        key=lambda r: (
            -r["nominal_successes"],
            -r["stress_successes"],
            r["validation_loss"],
            r["candidate"],
            r["seed"],
            r["update"],
        ),
    )
    return {
        "decision": "DEVELOPMENT_SELECTED_REQUIRES_REVIEW",
        "selected": selected,
        "evaluated_checkpoints": len(records),
        "scientific_evidence": False,
        "successor_authorized": False,
    }

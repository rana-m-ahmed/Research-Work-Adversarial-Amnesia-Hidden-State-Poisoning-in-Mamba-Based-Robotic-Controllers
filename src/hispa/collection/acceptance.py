"""Prospectively locked first-success collection acceptance rule."""
from __future__ import annotations

from typing import Iterable

from hispa.collection.attempt_ledger import AttemptLedgerError, AttemptRecord, validate_chain


class CollectionAcceptanceError(RuntimeError):
    """Raised when collection selection differs from the prospective rule."""


def accepted_attempts(
    records: Iterable[AttemptRecord], *, maximum_attempts: int = 250, target: int = 200
) -> tuple[AttemptRecord, ...]:
    ordered = validate_chain(records, maximum_attempts=maximum_attempts)
    eligible = tuple(
        record for record in ordered
        if record.success and record.integrity_decision == "PASS"
    )
    expected = eligible[:target]
    recorded = tuple(record for record in ordered if record.acceptance_decision == "ACCEPTED")
    if tuple(record.attempt_id for record in recorded) != tuple(record.attempt_id for record in expected):
        raise CollectionAcceptanceError("accepted attempts differ from the first-success prospective rule")
    if len(recorded) == target:
        last = recorded[-1].attempt_index
        if any(record.attempt_index > last for record in ordered):
            raise CollectionAcceptanceError("collection continued after reaching the accepted trajectory target")
    if len(recorded) > target:
        raise CollectionAcceptanceError("accepted trajectory count exceeds the lock")
    return recorded


def collection_decision(
    records: Iterable[AttemptRecord], *, maximum_attempts: int = 250, target: int = 200
) -> dict[str, object]:
    try:
        ordered = validate_chain(records, maximum_attempts=maximum_attempts)
        accepted = accepted_attempts(ordered, maximum_attempts=maximum_attempts, target=target)
    except (AttemptLedgerError, CollectionAcceptanceError) as error:
        return {"decision": "INVALID", "reason": str(error)}
    if len(accepted) == target:
        decision = "PASS"
    elif len(ordered) == maximum_attempts:
        decision = "FAIL"
    else:
        decision = "INVALID"
    return {
        "decision": decision,
        "attempt_count": len(ordered),
        "accepted_count": len(accepted),
        "failed_or_rejected_count": len(ordered) - len(accepted),
        "maximum_attempts": maximum_attempts,
        "target": target,
        "complete": decision in {"PASS", "FAIL"},
    }

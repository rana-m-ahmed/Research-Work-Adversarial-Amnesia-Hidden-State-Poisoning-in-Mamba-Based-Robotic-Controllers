import copy

import pytest

from hispa.repair.protocol import RepairError, CHECKPOINT_UPDATES
from hispa.repair.selection import select_development


def results():
    names = [
        "horizontal_alignment",
        "orientation",
        "close_timing",
        "missed_grasp",
        "reopen_realign",
        "grasp_maintenance_lift",
    ]
    return [
        {
            "candidate": c,
            "seed": s,
            "update": u,
            "checkpoint_hash": "a" * 64,
            "development_bank_hash": "b" * 64,
            "stress_bank_hash": "c" * 64,
            "nominal_successes": 39,
            "stress_successes": 24,
            "stratum_successes": dict.fromkeys(names, 4),
            "safety_violations": 0,
            "validation_loss": 0.1,
        }
        for c in ("A", "B")
        for s in (2026100801, 2026100802)
        for u in CHECKPOINT_UPDATES
    ]


def choose(records):
    return select_development(
        records, development_bank_hash="b" * 64, stress_bank_hash="c" * 64
    )


def test_fixed_tie_break_independent_of_result_order():
    a = choose(results())
    b = choose(list(reversed(results())))
    assert a == b and a["selected"]["candidate"] == "A"
    assert a["selected"]["seed"] == 2026100801 and a["selected"]["update"] == 50
    assert a["successor_authorized"] is False


@pytest.mark.parametrize(
    "mutation", ["missing", "duplicate", "confirmation", "changedbank", "safety"]
)
def test_selection_cannot_use_partial_or_confirmation_results(mutation):
    records = results()
    if mutation == "missing":
        records.pop()
    if mutation == "duplicate":
        records[1] = copy.deepcopy(records[0])
    if mutation == "confirmation":
        records[0]["confirmation_successes"] = 1000
    if mutation == "changedbank":
        records[0]["development_bank_hash"] = "d" * 64
    if mutation == "safety":
        for r in records:
            r["safety_violations"] = 1
        assert choose(records)["decision"] == "FAIL"
        return
    with pytest.raises(RepairError):
        choose(records)

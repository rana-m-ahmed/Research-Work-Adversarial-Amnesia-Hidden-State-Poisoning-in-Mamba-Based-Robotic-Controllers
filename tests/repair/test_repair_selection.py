import copy

import pytest

from hispa.repair.protocol import RepairError, CHECKPOINT_UPDATES
from hispa.repair.selection import select_development
from hispa.repair.selection import select_a_for_corrections, select_final_reusing_a
from hispa.artifacts.records import canonical_json_hash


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


def test_round1_a_selection_precedes_b_and_final_reuses_original_a():
    rows = results()
    a, b = (
        [r for r in rows if r["candidate"] == "A"],
        [r for r in rows if r["candidate"] == "B"],
    )
    a[4]["nominal_successes"] = 40
    selected = choose_a(a, development_bank_hash="b" * 64, stress_bank_hash="c" * 64)
    assert selected["selected"] == a[4]
    assert selected["evaluated_checkpoints"] == 10
    assert selected["successor_authorized"] is False
    final = select_final_reusing_a(
        a,
        b,
        expected_a_hash=canonical_json_hash(a),
        development_bank_hash="b" * 64,
        stress_bank_hash="c" * 64,
    )
    assert final == choose(a + b)
    assert final["evaluated_checkpoints"] == 20


@pytest.mark.parametrize(
    "mutation", ["missing_a", "b_in_a", "all_unsafe", "changed_reuse", "duplicate_b"]
)
def test_two_phase_selection_rejects_incomplete_or_changed_evidence(mutation):
    rows = results()
    a, b = (
        [r for r in rows if r["candidate"] == "A"],
        [r for r in rows if r["candidate"] == "B"],
    )
    original_hash = canonical_json_hash(a)
    if mutation == "missing_a":
        a.pop()
    elif mutation == "b_in_a":
        a[0] = b[0]
    elif mutation == "all_unsafe":
        for r in a:
            r["safety_violations"] = 1
        assert (
            choose_a(a, development_bank_hash="b" * 64, stress_bank_hash="c" * 64)[
                "decision"
            ]
            == "FAIL"
        )
        return
    elif mutation == "changed_reuse":
        a[0]["nominal_successes"] = 40
    else:
        b[0] = b[1]
    with pytest.raises(RepairError):
        if mutation in {"missing_a", "b_in_a"}:
            choose_a(a, development_bank_hash="b" * 64, stress_bank_hash="c" * 64)
        else:
            select_final_reusing_a(
                a,
                b,
                expected_a_hash=original_hash,
                development_bank_hash="b" * 64,
                stress_bank_hash="c" * 64,
            )


def source_rule(eligibility="zero-safety-violations"):
    return {
        "coverage": "all-two-A-seeds-five-checkpoints",
        "primary": "nominal_successes",
        "tie_break": [
            "stress_successes",
            "validation_loss",
            "seed_order",
            "earliest_update",
        ],
        "eligibility": eligibility,
        "on_no_source": "stop-preserve-no-fallback",
    }


def choose_a(records, **kwargs):
    return select_a_for_corrections(records, source_rule=source_rule(), **kwargs)


def test_preliminary_stress_eligibility_is_explicit_and_final_gate_unchanged():
    rows = results()
    a = [r for r in rows if r["candidate"] == "A"]
    for r in rows:
        r["stress_successes"] = 12
        r["stratum_successes"] = dict.fromkeys(r["stratum_successes"], 2)
    preliminary = select_a_for_corrections(
        a,
        source_rule=source_rule(),
        development_bank_hash="b" * 64,
        stress_bank_hash="c" * 64,
    )
    assert preliminary["selected"]["candidate"] == "A"
    assert preliminary["source_rule_hash"] == canonical_json_hash(source_rule())
    assert preliminary["successor_authorized"] is False
    restricted = select_a_for_corrections(
        a,
        source_rule=source_rule("final-stress-and-zero-safety-violations"),
        development_bank_hash="b" * 64,
        stress_bank_hash="c" * 64,
    )
    assert restricted["decision"] == "FAIL"
    assert choose(rows)["decision"] == "FAIL"


@pytest.mark.parametrize(
    "mutation", ["missing", "coverage", "ranking", "eligibility", "fallback"]
)
def test_preliminary_selection_rejects_undeclared_or_ambiguous_rule(mutation):
    rule = source_rule()
    if mutation == "missing":
        rule = None
    elif mutation == "coverage":
        rule["coverage"] = "best-epoch-only"
    elif mutation == "ranking":
        rule["tie_break"] = ["confirmation_successes"]
    elif mutation == "eligibility":
        rule["eligibility"] = "allow-unsafe"
    else:
        rule["on_no_source"] = "rerun-training"
    with pytest.raises(RepairError):
        select_a_for_corrections(
            [r for r in results() if r["candidate"] == "A"],
            source_rule=rule,
            development_bank_hash="b" * 64,
            stress_bank_hash="c" * 64,
        )

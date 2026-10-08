import copy

import pytest

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError
from hispa.repair.workflow import (
    CONTRACTS,
    execution_sequence,
    resolve_inputs,
    validate_step_record,
)


BINDING = {
    "study_id": "repair-fixture",
    "protocol_hash": "a" * 64,
    "source_commit": "b" * 40,
    "runtime_hash": "c" * 64,
}


def records():
    result = {}
    for name, (inputs, outputs) in CONTRACTS.items():
        result[name] = {
            "schema_version": "hispa-repair-work-unit/v1",
            **BINDING,
            "step": name,
            "status": "COMPLETE",
            "outputs": {
                artifact: canonical_json_hash([name, artifact]) for artifact in outputs
            },
            "input_records": {
                producer: canonical_json_hash(result[producer])
                for producer in set(inputs.values())
            },
            "successor_authorized": False,
        }
    return result


def test_dagger_dependencies_have_no_cycle_or_missing_producer():
    plan = execution_sequence()
    names = [step["step"] for step in plan["steps"]]
    assert names.index("development_a") < names.index("corrective_round1")
    assert names.index("training_b_round1") < names.index("corrective_round2")
    assert plan["science_authorized"] is False
    assert (
        sum(row["nominal"] for row in plan["new_development_rollouts"].values()) == 800
    )
    assert (
        sum(row["stress"] for row in plan["new_development_rollouts"].values()) == 480
    )
    assert plan["final_selection_reuses_a_assessments"] is True
    complete = records()
    for step, (inputs, _) in CONTRACTS.items():
        resolved = resolve_inputs(
            step=step,
            binding=BINDING,
            predecessors={name: complete[name] for name in set(inputs.values())},
        )
        assert set(resolved["artifacts"]) == set(inputs)
        assert resolved["execution_authorized"] is False
        assert resolved["custody_verified"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "extra",
        "fail",
        "corpus",
        "cross_study",
        "approval",
        "output",
        "bool_hash",
    ],
)
def test_round2_rejects_ambiguous_changed_or_failed_upstream(mutation):
    complete = records()
    predecessors = {
        name: copy.deepcopy(complete[name])
        for name in set(CONTRACTS["corrective_round2"][0].values())
    }
    if mutation == "missing":
        del predecessors["training_b_round1"]
    elif mutation == "extra":
        predecessors["development_a"] = complete["development_a"]
    elif mutation == "fail":
        predecessors["training_b_round1"]["status"] = "FAIL"
    elif mutation == "corpus":
        predecessors["corrective_round1"]["outputs"]["round1_corpus"] = "f" * 64
    elif mutation == "cross_study":
        predecessors["training_b_round1"]["study_id"] = "other-study"
    elif mutation == "approval":
        predecessors["training_b_round1"]["successor_authorized"] = True
    elif mutation == "output":
        del predecessors["training_b_round1"]["outputs"]["round2_source_checkpoint"]
    else:
        predecessors["training_b_round1"]["outputs"]["round2_source_checkpoint"] = True
    with pytest.raises(RepairError):
        resolve_inputs(
            step="corrective_round2", binding=BINDING, predecessors=predecessors
        )


def test_every_work_unit_binding_is_strict_and_not_custody():
    record = records()["physical_audit"]
    assert validate_step_record(
        record, binding=BINDING, step="physical_audit"
    ) == canonical_json_hash(record)
    with pytest.raises(RepairError):
        validate_step_record(
            record, binding={**BINDING, "runtime_hash": None}, step="physical_audit"
        )
    with pytest.raises(RepairError):
        resolve_inputs(step="unknown", binding=BINDING, predecessors={})

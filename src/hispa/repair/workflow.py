"""Prospective execution dependencies; these contracts do not authorize runs.

The coarse governance stages remain unchanged. These finer work units resolve
the two-round DAgger dependency inside those stages without creating a cycle.
"""

from __future__ import annotations

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError, digest


# Each input names the one producer and the producer's exact output name.
# Corpus versions are immutable: both B seeds consume the same version.
CONTRACTS = {
    "physical_audit": ({}, ("physical_contract",)),
    "expert_smoke": ({"physical_contract": "physical_audit"}, ("expert_receipt",)),
    "restore": (
        {"physical_contract": "physical_audit", "expert_receipt": "expert_smoke"},
        ("restore_receipt",),
    ),
    "mixed_control": (
        {"expert_receipt": "expert_smoke", "restore_receipt": "restore"},
        ("mixed_control_receipt",),
    ),
    "nominal_data": (
        {"mixed_control_receipt": "mixed_control"},
        ("nominal_corpus", "attempt_ledger", "role_partition"),
    ),
    "training_a": (
        {"nominal_corpus": "nominal_data", "role_partition": "nominal_data"},
        ("a_checkpoints",),
    ),
    "development_a": (
        {"a_checkpoints": "training_a"},
        ("a_assessments", "selected_a"),
    ),
    "corrective_round1": (
        {
            "selected_a": "development_a",
            "nominal_corpus": "nominal_data",
            "role_partition": "nominal_data",
            "mixed_control_receipt": "mixed_control",
        },
        ("round1_corpus", "round1_attempt_ledger"),
    ),
    "training_b_round1": (
        {"round1_corpus": "corrective_round1"},
        ("b_round1_checkpoints", "round2_source_checkpoint"),
    ),
    "corrective_round2": (
        {
            "round2_source_checkpoint": "training_b_round1",
            "round1_corpus": "corrective_round1",
            "role_partition": "nominal_data",
            "mixed_control_receipt": "mixed_control",
        },
        ("round2_corpus", "round2_attempt_ledger"),
    ),
    "training_b_round2": (
        {
            "round2_corpus": "corrective_round2",
            "b_round1_checkpoints": "training_b_round1",
        },
        ("b_checkpoints",),
    ),
    "development_final": (
        {
            "a_assessments": "development_a",
            "b_checkpoints": "training_b_round2",
        },
        ("final_assessments", "selected_policy"),
    ),
    "confirmation": (
        {"selected_policy": "development_final"},
        ("confirmation_receipt",),
    ),
    "qualification": (
        {
            "selected_policy": "development_final",
            "confirmation_receipt": "confirmation",
        },
        ("qualification_receipt",),
    ),
}


def execution_sequence() -> dict:
    """Check every producer and topological edge before publishing the plan."""
    seen = set()
    for name, (inputs, outputs) in CONTRACTS.items():
        if len(set(outputs)) != len(outputs):
            raise RepairError("duplicate workflow output")
        for artifact, producer in inputs.items():
            if producer not in seen or artifact not in CONTRACTS[producer][1]:
                raise RepairError("missing producer or cyclic workflow dependency")
        seen.add(name)
    return {
        "schema_version": "hispa-repair-execution-sequence/v1",
        "steps": [
            {"step": name, "inputs": inputs, "outputs": list(outputs)}
            for name, (inputs, outputs) in CONTRACTS.items()
        ],
        "new_development_rollouts": {
            "development_a": {"nominal": 400, "stress": 240},
            "development_final": {"nominal": 400, "stress": 240},
        },
        "final_selection_reuses_a_assessments": True,
        "corrective_states": "fresh-training-lineages-only",
        "science_authorized": False,
        "successor_authorized": False,
    }


def _validate_binding(binding):
    if type(binding) is not dict or set(binding) != {
        "study_id",
        "protocol_hash",
        "source_commit",
        "runtime_hash",
    }:
        raise RepairError("workflow binding fields differ")
    if (
        type(binding["study_id"]) is not str
        or not binding["study_id"]
        or not digest(binding["protocol_hash"])
        or not digest(binding["source_commit"], 40)
        or not digest(binding["runtime_hash"])
    ):
        raise RepairError("workflow identity is unresolved")


def validate_step_record(record: dict, *, binding: dict, step: str) -> str:
    """Validate a COMPLETE immutable record, not its private payload custody.

    A trusted reader must independently audit the bytes named by every digest.
    A syntactically valid record is never proof of execution or authorization.
    """
    _validate_binding(binding)
    if type(step) is not str or step not in CONTRACTS:
        raise RepairError("workflow binding or step differs")
    if not isinstance(record, dict) or set(record) != {
        "schema_version",
        *binding,
        "step",
        "status",
        "outputs",
        "input_records",
        "successor_authorized",
    }:
        raise RepairError("workflow record fields differ")
    inputs, outputs = CONTRACTS[step]
    if (
        record["schema_version"] != "hispa-repair-work-unit/v1"
        or any(record[k] != v for k, v in binding.items())
        or record["step"] != step
        or record["status"] != "COMPLETE"
        or record["successor_authorized"] is not False
        or not isinstance(record["outputs"], dict)
        or set(record["outputs"]) != set(outputs)
        or any(not digest(v) for v in record["outputs"].values())
        or not isinstance(record["input_records"], dict)
        or set(record["input_records"]) != set(inputs.values())
        or any(not digest(v) for v in record["input_records"].values())
    ):
        raise RepairError("workflow identity, status or artifact coverage differs")
    return canonical_json_hash(record)


def resolve_inputs(*, step: str, binding: dict, predecessors: dict) -> dict:
    """Require exact upstream records and return their bound artifact hashes."""
    _validate_binding(binding)
    if type(step) is not str or step not in CONTRACTS:
        raise RepairError("unknown workflow step")
    inputs = CONTRACTS[step][0]
    if not isinstance(predecessors, dict) or set(predecessors) != set(inputs.values()):
        raise RepairError("missing or extra workflow predecessor")
    hashes = {
        name: validate_step_record(value, binding=binding, step=name)
        for name, value in predecessors.items()
    }
    # Direct dependencies must agree when another direct predecessor embeds them.
    for record in predecessors.values():
        for producer, recorded_hash in record["input_records"].items():
            if producer in hashes and hashes[producer] != recorded_hash:
                raise RepairError("predecessors disagree on immutable upstream record")
    return {
        "input_records": hashes,
        "artifacts": {
            artifact: predecessors[producer]["outputs"][artifact]
            for artifact, producer in inputs.items()
        },
        "custody_verified": False,
        "execution_authorized": False,
    }


def ancestor_steps(step: str) -> tuple[str, ...]:
    """Return the complete fixed dependency closure in execution order."""
    execution_sequence()  # Refuse a changed graph with cycles/missing producers.
    if type(step) is not str or step not in CONTRACTS:
        raise RepairError("unknown workflow step")
    required = set()

    def visit(name):
        for producer in CONTRACTS[name][0].values():
            if producer not in required:
                required.add(producer)
                visit(producer)

    visit(step)
    return tuple(name for name in CONTRACTS if name in required)


def resolve_ancestry(*, step: str, binding: dict, records: dict) -> dict:
    """Verify every ancestor and every embedded edge, not only direct inputs.

    Callers must authenticate these records from one immutable public snapshot.
    Artifact hashes remain declarations until private byte custody is audited.
    """
    required = ancestor_steps(step)
    if type(records) is not dict or set(records) != set(required):
        raise RepairError("missing or extra workflow ancestor")
    hashes = {
        name: validate_step_record(records[name], binding=binding, step=name)
        for name in required
    }
    for name in required:
        for producer, expected in records[name]["input_records"].items():
            if hashes[producer] != expected:
                raise RepairError("workflow ancestors disagree on immutable history")
    direct = set(CONTRACTS[step][0].values())
    result = resolve_inputs(
        step=step,
        binding=binding,
        predecessors={name: records[name] for name in direct},
    )
    return result | {"ancestor_records": hashes}

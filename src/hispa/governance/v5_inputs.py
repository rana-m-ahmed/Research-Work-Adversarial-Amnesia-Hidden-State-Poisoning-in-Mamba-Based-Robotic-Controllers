"""Validate the immutable externally provisioned inputs used by V5 execution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hispa.kaggle.storage import validate_dataset_receipt
from hispa.training.v5_data import BOOTSTRAP_MANIFEST_SHA256, DERIVED_DATASET_SHA256


C1_INPUT_RECEIPT_RELATIVE = Path("governance/v5/c1_input_dataset_receipt.json")
_C1_HASHES = {
    "collector_training_derived.hdf5": DERIVED_DATASET_SHA256,
    "bootstrap_training_manifest.json": BOOTSTRAP_MANIFEST_SHA256,
}


class V5InputCustodyError(RuntimeError):
    """Raised when a provisioned immutable V5 input Dataset is not exact."""


def validate_c1_input_dataset_receipt(root: Path) -> dict[str, Any]:
    """Validate the exact version-1 Kaggle Dataset receipt for locked C1 inputs."""
    path = root.resolve() / C1_INPUT_RECEIPT_RELATIVE
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        receipt = validate_dataset_receipt(value)
    except (OSError, json.JSONDecodeError, RuntimeError) as error:
        raise V5InputCustodyError(
            "C1 input Dataset receipt is absent, malformed, or unaudited"
        ) from error
    if receipt["stage"] != "c1_input" or receipt["dataset_version"] != 1:
        raise V5InputCustodyError(
            "C1 input Dataset receipt is not the immutable c1_input version 1"
        )
    inventory = receipt["dataset_inventory"]
    if set(inventory) != set(_C1_HASHES):
        raise V5InputCustodyError(
            "C1 input Dataset contains files outside the two-file locked substrate"
        )
    for name, expected in _C1_HASHES.items():
        record = inventory.get(name)
        if (
            not isinstance(record, dict)
            or record.get("sha256") != expected
            or not isinstance(record.get("size_bytes"), int)
            or record["size_bytes"] <= 0
        ):
            raise V5InputCustodyError(
                f"C1 input Dataset receipt does not bind locked bytes: {name}"
            )
    return receipt

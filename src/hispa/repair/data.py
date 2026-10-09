"""Explicit role-isolated episode reader; no implicit split or test traversal."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.repair.protocol import RepairError, digest
from hispa.repair.training import validate_episodes


def _load_role_episodes(
    dataset: Path,
    manifest: dict,
    forbidden: set[str],
    *,
    expected_dataset_hash: str,
    expected_feature_schema_hash: str,
    role: str,
) -> list[dict]:
    """Read only explicit approved train IDs, using a generated feature contract.

    Governed caller must establish independent stage authorization beforehand.
    Does not traverse any held-out trajectory values or recompute splits.
    """
    import h5py

    if role not in {"train", "validation"}:
        raise RepairError("unsupported corpus role")
    schema_role = "training" if role == "train" else "validation"

    if set(manifest) != {
        "schema_version",
        "dataset_hash",
        "features",
        "feature_schema_hash",
        "records",
    } or (
        manifest["schema_version"] != f"hispa-repair-{schema_role}-data/v1"
        or dataset.is_symlink()
        or not digest(manifest["dataset_hash"])
        or manifest["dataset_hash"] != expected_dataset_hash
        or manifest["feature_schema_hash"] != expected_feature_schema_hash
        or sha256_file(dataset) != manifest["dataset_hash"]
        or canonical_json_hash(manifest["features"]) != manifest["feature_schema_hash"]
    ):
        raise RepairError("training input bytes or generated feature schema differ")
    features = manifest["features"]
    keys = [f["key"] for f in features]
    if (
        not keys
        or len(set(keys)) != len(keys)
        or any(
            not isinstance(k, str) or not k or "/" in k or "\\" in k or k in {".", ".."}
            for k in keys
        )
        or any(
            set(f) != {"key", "width"} or type(f["width"]) is not int or f["width"] <= 0
            for f in features
        )
        or sum(f["width"] for f in features) != 55
    ):
        raise RepairError("generated observation feature widths differ")
    records = manifest["records"]
    seen = set()
    paths = set()
    for r in records:
        if set(r) != {"trajectory_id", "lineage_id", "role", "corpus"} or (
            r["role"] != role
            or (role == "validation" and r["corpus"] != "nominal")
            or r["lineage_id"] in forbidden
            or r["lineage_id"] in seen
            or r["trajectory_id"] in paths
            or not isinstance(r["trajectory_id"], str)
            or not r["trajectory_id"]
            or "/" in r["trajectory_id"]
            or "\\" in r["trajectory_id"]
            or r["trajectory_id"] in {".", ".."}
        ):
            raise RepairError(
                "training reset lineage or role is forbidden or duplicated"
            )
        seen.add(r["lineage_id"])
        paths.add(r["trajectory_id"])
    episodes = []
    with h5py.File(dataset, "r") as h:
        if not isinstance(h.get("data", getlink=True), h5py.HardLink):
            raise RepairError("linked data ancestor is forbidden")
        for r in records:
            # HDF5 external/soft links can bypass the verified file identity.
            for path in [
                f"data/{r['trajectory_id']}",
                f"data/{r['trajectory_id']}/obs",
                *[f"data/{r['trajectory_id']}/obs/{k}" for k in keys],
                f"data/{r['trajectory_id']}/actions",
            ]:
                if not isinstance(h.get(path, getlink=True), h5py.HardLink):
                    raise RepairError("linked dataset values are forbidden")
            group = h["data"][r["trajectory_id"]]
            selected = [group["actions"], *[group["obs"][k] for k in keys]]
            if any(
                not isinstance(value, h5py.Dataset)
                or value.is_virtual
                or value.external
                for value in selected
            ):
                raise RepairError(
                    "virtual or externally stored dataset values are forbidden"
                )
            a = np.asarray(group["actions"], dtype=np.float32)
            arrays = [
                np.asarray(group["obs"][f["key"]], dtype=np.float32) for f in features
            ]
            if any(
                v.shape != (len(a), f["width"])
                for v, f in zip(arrays, features, strict=True)
            ):
                raise RepairError("observation/action alignment differs")
            episodes.append(
                {k: r[k] for k in ("lineage_id", "role", "corpus")}
                | {"observations": np.concatenate(arrays, axis=1), "actions": a}
            )
    # Apply common numerical/support validation without changing returned roles.
    # Validation trajectories remain isolated and are never returned as train.
    validate_episodes([{**ep, "role": "train"} for ep in episodes])
    if sha256_file(dataset) != expected_dataset_hash:
        raise RepairError("dataset changed during role-isolated read")
    return episodes


def load_training_episodes(
    dataset, manifest, forbidden, *, expected_dataset_hash, expected_feature_schema_hash
):
    """Read only explicitly approved train lineages using trusted schema/bytes."""
    return _load_role_episodes(
        dataset,
        manifest,
        forbidden,
        expected_dataset_hash=expected_dataset_hash,
        expected_feature_schema_hash=expected_feature_schema_hash,
        role="train",
    )


def load_validation_episodes(
    dataset, manifest, forbidden, *, expected_dataset_hash, expected_feature_schema_hash
):
    """Read preassigned nominal validation only; never relabel as training."""
    return _load_role_episodes(
        dataset,
        manifest,
        forbidden,
        expected_dataset_hash=expected_dataset_hash,
        expected_feature_schema_hash=expected_feature_schema_hash,
        role="validation",
    )

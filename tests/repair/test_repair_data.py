import numpy as np
import pytest

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.repair.data import load_training_episodes
from hispa.repair.protocol import RepairError

h5py = pytest.importorskip("h5py")


def manifest(path):
    features = [{"key": "feature", "width": 55}]
    return {
        "schema_version": "hispa-repair-training-data/v1",
        "dataset_hash": sha256_file(path),
        "features": features,
        "feature_schema_hash": canonical_json_hash(features),
        "records": [
            {
                "trajectory_id": "train",
                "lineage_id": "fixture",
                "role": "train",
                "corpus": "nominal",
            }
        ],
    }


def load(path, m, forbidden=None):
    return load_training_episodes(
        path,
        m,
        forbidden or set(),
        expected_dataset_hash=m["dataset_hash"],
        expected_feature_schema_hash=m["feature_schema_hash"],
    )


def create(path):
    with h5py.File(path, "w") as h:
        train = h.create_group("data/train")
        train["obs/feature"] = np.zeros((2, 55), dtype=np.float32)
        train["actions"] = np.column_stack([np.zeros((2, 6)), [-1.0, 1.0]])
        # Deliberately invalid held-out values must never be read by train loader.
        h["data/test_locked/actions"] = np.full((1, 7), np.nan)


def test_role_isolated_reader_does_not_read_heldout_values(tmp_path):
    path = tmp_path / "input.h5"
    create(path)
    eps = load(path, manifest(path))
    assert len(eps) == 1 and eps[0]["observations"].shape == (2, 55)


@pytest.mark.parametrize("ancestor", ["data", "data/train", "data/train/obs"])
def test_hdf_ancestor_links_rejected(tmp_path, ancestor):
    backing = tmp_path / "backing.h5"
    create(backing)
    path = tmp_path / "input.h5"
    with h5py.File(path, "w") as h:
        h[ancestor] = h5py.ExternalLink(str(backing), ancestor)
    with pytest.raises(RepairError, match="link"):
        load(path, manifest(path))


@pytest.mark.parametrize("storage", ["virtual", "external"])
def test_hdf_external_backing_rejected(tmp_path, storage):
    backing = tmp_path / "backing.h5"
    create(backing)
    path = tmp_path / "input.h5"
    create(path)
    with h5py.File(path, "a") as h:
        del h["data/train/obs/feature"]
        if storage == "virtual":
            layout = h5py.VirtualLayout(shape=(2, 55), dtype="f4")
            layout[:] = h5py.VirtualSource(
                str(backing), "data/train/obs/feature", shape=(2, 55)
            )
            h.create_virtual_dataset("data/train/obs/feature", layout)
        else:
            h.create_dataset(
                "data/train/obs/feature",
                shape=(2, 55),
                dtype="f4",
                external=[(str(tmp_path / "external.bin"), 0, h5py.h5f.UNLIMITED)],
            )
    with pytest.raises(RepairError, match="stored"):
        load(path, manifest(path))


def test_self_hashed_reordered_schema_cannot_replace_trusted_schema(tmp_path):
    path = tmp_path / "input.h5"
    create(path)
    m = manifest(path)
    trusted_hash = m["feature_schema_hash"]
    m["features"][0]["key"] = "changed"
    m["feature_schema_hash"] = canonical_json_hash(m["features"])
    with pytest.raises(RepairError, match="schema"):
        load_training_episodes(
            path,
            m,
            set(),
            expected_dataset_hash=m["dataset_hash"],
            expected_feature_schema_hash=trusted_hash,
        )


def test_forbidden_lineage_rejected_before_dataset_values(tmp_path):
    path = tmp_path / "input.h5"
    create(path)
    with pytest.raises(RepairError, match="forbidden"):
        load(path, manifest(path), {"fixture"})

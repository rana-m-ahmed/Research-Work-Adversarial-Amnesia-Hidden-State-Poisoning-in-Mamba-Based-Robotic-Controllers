import pytest
import json
import zipfile
from pathlib import Path

from hispa.artifacts.phase1 import package_evidence_bundle, repository_commit, repository_commit_is_ancestor
from hispa.data.phase1 import DatasetAccess, Phase1DataError, create_split, inspect_dataset, resolve_dataset_path, validate_finite_samples
from hispa.observations.phase1 import canonical_loader_spec, validate_schema


def test_dataset_path_is_required(monkeypatch):
    monkeypatch.delenv("HISPA_DATASET_PATH", raising=False)
    with pytest.raises(Phase1DataError, match="HISPA_DATASET_PATH"):
        resolve_dataset_path()


def test_non_hdf5_input_is_rejected(monkeypatch, tmp_path):
    candidate = tmp_path / "not-hdf5.txt"
    candidate.write_text("not HDF5")
    monkeypatch.setenv("HISPA_DATASET_PATH", str(candidate))
    with pytest.raises(Phase1DataError, match="HDF5"):
        resolve_dataset_path()


def test_split_is_stable_disjoint_and_complete():
    split = create_split([f"demo_{i:03d}" for i in range(200)], seed=20260724, train_count=140, validation_count=30, test_count=30)
    assert len(split["splits"]["train"]) == 140
    assert set(split["splits"]["train"]).isdisjoint(split["splits"]["validation"])
    assert len(set().union(*map(set, split["splits"].values()))) == 200


def test_non_200_split_is_protocol_mismatch():
    with pytest.raises(Phase1DataError, match="PROTOCOL_MISMATCH"):
        create_split(["one"], seed=1, train_count=140, validation_count=30, test_count=30)


@pytest.mark.parametrize("bad_schema", [
    {"features": [{"identifier": "a", "start_offset": 0, "end_offset": 54, "source_dataset": "x"}]},
    {"features": [{"identifier": "a", "start_offset": 0, "end_offset": 56, "source_dataset": "x"}]},
    {"features": [{"identifier": "a", "start_offset": 1, "end_offset": 55, "source_dataset": "x"}]},
    {"features": [{"identifier": "a", "start_offset": 0, "end_offset": 20, "source_dataset": "x"}, {"identifier": "a", "start_offset": 20, "end_offset": 55, "source_dataset": "y"}]},
])
def test_invalid_schema_is_rejected(bad_schema):
    with pytest.raises(Phase1DataError):
        validate_schema(bad_schema, 55)


def test_test_ids_do_not_overlap_training_ids():
    split = create_split([str(i) for i in range(200)], seed=1, train_count=140, validation_count=30, test_count=30)
    assert not set(split["splits"]["train"]).intersection(split["splits"]["test_locked"])


def test_finite_validation_does_not_require_locked_test_values(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "fixture.hdf5"
    with h5py.File(path, "w") as handle:
        demo = handle.create_group("data/demo_0")
        demo.create_dataset("actions", data=[[0.0] * 7])
        obs = demo.create_group("obs")
        obs.create_dataset("fixture_feature", data=[[0.0, 1.0]])
    validate_finite_samples(path, ["demo_0"])


def test_nonfinite_unlocked_data_is_rejected(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "fixture.hdf5"
    with h5py.File(path, "w") as handle:
        demo = handle.create_group("data/demo_0")
        demo.create_dataset("actions", data=[[float("nan")] * 7])
        obs = demo.create_group("obs")
        obs.create_dataset("fixture_feature", data=[[0.0]])
    with pytest.raises(Phase1DataError, match="non-finite"):
        validate_finite_samples(path, ["demo_0"])


def test_canonical_order_uses_direct_hdf5_group_iteration(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "fixture.hdf5"
    with h5py.File(path, "w") as handle:
        obs = handle.create_group("data/demo_0/obs")
        obs.create_dataset("x", data=[[1.0]])
    fields, source = canonical_loader_spec(path, "demo_0", {})
    assert [field["identifier"] for field in fields] == ["x"]
    assert source == "hdf5_observation_group_key_iteration"


def test_robomimic_env_args_are_read_from_data_group(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "fixture.hdf5"
    with h5py.File(path, "w") as handle:
        data = handle.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "Lift", "env_kwargs": {"robots": ["Panda"], "controller_configs": {"type": "OSC_POSE"}}})
        demo = data.create_group("demo_0")
        demo.create_dataset("actions", data=[[0.0] * 7])
        demo.create_dataset("states", data=[[0.0]])
        obs = demo.create_group("obs")
        obs.create_dataset("fixture_feature", data=[[0.0]])
    access = DatasetAccess(path, path.name, path.stat().st_size, "fixture-hash", str(h5py.version.version))
    metadata, inventory = inspect_dataset(access)
    assert metadata["task_name"] == "Lift"
    assert metadata["controller_configuration"] == {"type": "OSC_POSE"}
    assert metadata["environment_metadata_source"] == "/data.attrs"
    assert len(inventory) == 1


def test_evidence_bundle_is_valid_and_contains_manifest(tmp_path):
    (tmp_path / "artifact_hashes.sha256").write_text("abc  input.json\n")
    (tmp_path / "input.json").write_text("{}")
    bundle = package_evidence_bundle(tmp_path)
    assert zipfile.is_zipfile(bundle)
    with zipfile.ZipFile(bundle) as archive:
        assert {"artifact_hashes.sha256", "input.json"}.issubset(archive.namelist())


def test_evidence_commit_must_be_in_current_repository_history():
    root = Path(__file__).parents[2]
    assert repository_commit_is_ancestor(root, repository_commit(root))
    assert not repository_commit_is_ancestor(root, "0" * 40)
    assert not repository_commit_is_ancestor(root, "not-a-commit")


def test_notebook_has_clean_clickable_bundle_cell():
    notebook = json.loads((Path(__file__).parents[2] / "notebooks/00_dataset_lineage_and_schema.ipynb").read_text(encoding="utf-8"))
    assert all(cell.get("execution_count") is None and not cell.get("outputs") for cell in notebook["cells"] if cell["cell_type"] == "code")
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"notebook-cell-{index}", "exec")
    all_code = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    assert "FileLink" in "".join(notebook["cells"][-1]["source"])
    assert "'clone'" in all_code
    assert "--depth" not in all_code  # provenance ancestry must remain available in Kaggle clones
    assert "/kaggle/input/datasets/sabahatabbas/robomimic-lift-dataset" in all_code
    assert "GITHUB_TOKEN" in all_code
    assert "http.extraHeader" in all_code
    assert "'pull'" in all_code and "'--ff-only'" in all_code
    assert "HISPA_REPOSITORY_URL" not in all_code
    assert "Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git" in all_code

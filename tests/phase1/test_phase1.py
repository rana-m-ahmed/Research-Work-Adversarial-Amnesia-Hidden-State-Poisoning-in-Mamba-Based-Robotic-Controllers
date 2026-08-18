import pytest

from hispa.data.phase1 import Phase1DataError, create_split, resolve_dataset_path
from hispa.observations.phase1 import validate_schema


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

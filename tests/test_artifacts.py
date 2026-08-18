from hispa.artifacts.records import ArtifactRecord, canonical_json_hash


def test_configuration_hash_is_deterministic():
    assert canonical_json_hash({"b": 2, "a": 1}) == canonical_json_hash({"a": 1, "b": 2})


def test_stale_artifact_is_detected():
    record = ArtifactRecord("x", "h", "old", "old", "test")
    assert record.is_stale("new", "old")

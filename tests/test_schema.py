import pytest
from hispa.observations.schema import FeatureSpec, generate_schema, known_vector_reconstruction


def test_schema_is_derived_and_reconstructs_known_vector():
    schema = generate_schema([FeatureSpec("b", 2, "primitive_sensor"), FeatureSpec("a", 1, "relative_feature")])
    assert schema["width"] == 3
    assert known_vector_reconstruction(schema, {"b": [1.0, 2.0], "a": [3.0]}) == [1.0, 2.0, 3.0]


def test_invalid_feature_or_missing_value_fails_closed():
    with pytest.raises(ValueError):
        generate_schema([FeatureSpec("x", 0, "primitive_sensor")])

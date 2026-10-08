import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError
from hispa.repair.training import seeded_model

from hispa.repair import history


def policy():
    model = seeded_model(37)
    model.eval()
    shape = (model.rnn.num_layers, 1, model.rnn.hidden_size)
    return SimpleNamespace(
        model=model,
        checkpoint_hash="a" * 64,
        observation_keys=("fixture_generated_feature",),
        _state=(torch.zeros(shape), torch.zeros(shape)),
        _reset_count=1,
        _last_raw_action=None,
    )


def test_prepared_recurrent_does_not_mutate_and_resumes_exactly():
    source, target = policy(), policy()
    vector = torch.randn(1, 3, 55)
    with torch.no_grad():
        source._state = source.model(vector, source._state)["state"]
    record = history.export_recurrent(source)
    before = history.export_recurrent(target)
    prepared = history.prepare_recurrent(
        target, record, expected_hash=canonical_json_hash(record)
    )
    assert history.export_recurrent(target) == before
    history.apply_prepared_recurrent(target, prepared)
    assert history.export_recurrent(target) == record
    with torch.no_grad():
        torch.testing.assert_close(
            source.model(vector, source._state)["action"],
            target.model(vector, target._state)["action"],
            rtol=0,
            atol=0,
        )


def test_prepared_rng_does_not_mutate_and_can_restore_later():
    generator = np.random.default_rng(78)
    record = history.export_rng(generator)
    prepared = history.prepare_rng(
        generator, record, expected_hash=canonical_json_hash(record)
    )
    assert history.export_rng(generator) == record
    expected = (generator.random(), torch.rand(4))
    history.apply_prepared_rng(generator, prepared)
    assert generator.random() == expected[0]
    torch.testing.assert_close(torch.rand(4), expected[1], rtol=0, atol=0)


@pytest.mark.parametrize("bad_component", ["rng", "recurrent"])
def test_late_validation_failure_leaves_policy_and_rng_unchanged(bad_component):
    p = policy()
    generator = np.random.default_rng(9)
    recurrent, rng = history.export_recurrent(p), history.export_rng(generator)
    bad_recurrent, bad_rng = copy.deepcopy(recurrent), copy.deepcopy(rng)
    if bad_component == "rng":
        bad_rng["environment"] = {"dict": {"bit_generator": "unknown"}}
    else:
        bad_recurrent["device"] = "cuda:0"
    with pytest.raises(RepairError):
        history.prepare_recurrent(
            p, bad_recurrent, expected_hash=canonical_json_hash(bad_recurrent)
        )
        history.prepare_rng(
            generator, bad_rng, expected_hash=canonical_json_hash(bad_rng)
        )
    assert history.export_recurrent(p) == recurrent
    assert history.export_rng(generator) == rng

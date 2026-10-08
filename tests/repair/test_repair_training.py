import copy

import numpy as np
import pytest

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.forensics.mitigation import build_bounded_heterogeneous_bc_rnn
from hispa.repair.protocol import RepairError
from hispa.repair.training import (
    train_episodes,
    validate_episodes,
    episode_batch,
    train_update,
)
from hispa.repair.evaluation import chunked_inference

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def single_cpu_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def episodes():
    rng = np.random.default_rng(2)
    return [
        {
            "lineage_id": str(i),
            "role": "train",
            "corpus": "nominal",
            "observations": rng.normal(size=(n, 55)).astype(np.float32),
            "actions": np.column_stack([rng.uniform(-1, 1, (n, 6)), np.ones(n)]).astype(
                np.float32
            ),
        }
        for i, n in enumerate([4, 6, 3])
    ]


def model():
    torch.manual_seed(7)
    return build_bounded_heterogeneous_bc_rnn(hidden_dimension=8)


def binding(eps):
    return {
        "study_id": "fixture",
        "run_id": "fixture",
        "protocol_hash": "a" * 64,
        "source_commit": "b" * 40,
        "runtime_hash": "c" * 64,
        "phase": "A",
        "candidate": "A",
        "seed": 5,
        "corpus_hash": validate_episodes(eps),
        "phase_parent_checkpoint_hash": None,
        "training_config_hash": canonical_json_hash(
            {
                "seed": 5,
                "batch_size": 2,
                "device": "cpu",
                "checkpoint_interval": 1,
                "corrective": False,
                "learning_rate": 0.0001,
                "recurrence": "whole_episode",
            }
        ),
    }


def test_fixed_weights_whole_and_chunked_inference_agree():
    m = model()
    observation = torch.randn(1, 13, 55)
    whole, state = chunked_inference(m, observation, 13)
    chunks, next_state = chunked_inference(m, observation, 3)
    torch.testing.assert_close(whole, chunks, atol=1e-7, rtol=1e-6)
    for a, b in zip(state, next_state, strict=True):
        torch.testing.assert_close(a, b)


def test_padding_cannot_change_valid_episode_gradient():
    eps = episodes()
    a, b = model(), model()
    opta = torch.optim.Adam(a.parameters(), lr=1e-4)
    optb = torch.optim.Adam(b.parameters(), lr=1e-4)
    batch = episode_batch(eps, [0, 1])
    obs, target, mask = batch
    pad_obs = torch.cat([obs, torch.zeros(2, 3, 55)], 1)
    pad_target = torch.cat([target, torch.zeros(2, 3, 7)], 1)
    pad_target[:, -3:, 6] = -1
    pad_mask = torch.cat([mask, torch.zeros(2, 3)], 1)
    ma = train_update(a, opta, batch)
    mb = train_update(b, optb, (pad_obs, pad_target, pad_mask))
    assert ma["valid_timesteps"] == mb["valid_timesteps"] == 10
    for k in a.state_dict():
        torch.testing.assert_close(
            a.state_dict()[k], b.state_dict()[k], atol=1e-7, rtol=1e-6
        )


def test_exact_interruption_resume_matches_uninterrupted(tmp_path):
    eps = episodes()
    bind = binding(eps)
    full = tmp_path / "full"
    broken = tmp_path / "broken"
    a, b = model(), model()
    train_episodes(
        a, eps, full, bind, seed=5, stop_update=4, batch_size=2, checkpoint_interval=1
    )
    # Actual injected failure after update2 checkpoint publication, no finalized result.
    import hispa.repair.training as training

    original = training.save_checkpoint

    def interruption(path, *args, **kwargs):
        value = original(path, *args, **kwargs)
        if path.name == "update-000002.pth":
            raise RuntimeError("injected interruption")
        return value

    from unittest.mock import patch

    with (
        patch.object(training, "save_checkpoint", interruption),
        pytest.raises(RuntimeError, match="injected"),
    ):
        train_episodes(
            b,
            eps,
            broken,
            bind,
            seed=5,
            stop_update=4,
            batch_size=2,
            checkpoint_interval=1,
        )
    c = model()
    cp = broken / "update-000002.pth"
    train_episodes(
        c,
        eps,
        broken,
        bind,
        seed=5,
        stop_update=4,
        batch_size=2,
        checkpoint_interval=1,
        resume=cp,
        resume_hash=sha256_file(cp),
    )
    af = torch.load(full / "completed.pth", weights_only=True)
    cf = torch.load(broken / "completed.pth", weights_only=True)
    assert af["metrics"] == cf["metrics"]
    for k in af["model"]:
        assert torch.equal(af["model"][k], cf["model"][k])
    for key in af["optimizer"]["state"]:
        for field in af["optimizer"]["state"][key]:
            assert torch.equal(
                af["optimizer"]["state"][key][field],
                cf["optimizer"]["state"][key][field],
            )


@pytest.mark.parametrize("mutation", ["role", "nan", "gripper", "arm", "duplicate"])
def test_invalid_training_corpus_rejected(mutation):
    eps = episodes()
    if mutation == "role":
        eps[0]["role"] = "confirmation"
    if mutation == "nan":
        eps[0]["observations"][0, 0] = np.nan
    if mutation == "gripper":
        eps[0]["actions"][0, 6] = 0
    if mutation == "arm":
        eps[0]["actions"][0, 0] = 1.1
    if mutation == "duplicate":
        eps[1]["lineage_id"] = eps[0]["lineage_id"]
    with pytest.raises(RepairError):
        validate_episodes(eps)


def test_completed_and_changed_corpus_cannot_resume(tmp_path):
    eps = episodes()
    bind = binding(eps)
    m = model()
    train_episodes(
        m,
        eps,
        tmp_path / "run",
        bind,
        seed=5,
        stop_update=1,
        batch_size=2,
        checkpoint_interval=1,
    )
    cp = tmp_path / "run" / "update-000001.pth"
    with pytest.raises(RepairError, match="completed"):
        train_episodes(
            model(),
            eps,
            tmp_path / "run",
            bind,
            seed=5,
            stop_update=2,
            batch_size=2,
            checkpoint_interval=1,
            resume=cp,
            resume_hash=sha256_file(cp),
        )
    eps[0]["observations"][0, 0] += 1
    with pytest.raises(RepairError, match="binding"):
        train_episodes(
            model(),
            eps,
            tmp_path / "changed",
            bind,
            seed=5,
            stop_update=2,
            batch_size=2,
            checkpoint_interval=1,
        )


@pytest.mark.parametrize(
    "phase,endpoint,parent",
    [
        ("B_round1", 6000, None),
        ("B_round2", 6000, None),
        ("B_round2", 3000, "a" * 64),
        ("B_round2", 6000, "a" * 64),
    ],
)
def test_B_curriculum_cannot_skip_boundary(tmp_path, phase, endpoint, parent):
    eps = episodes()
    recovery = copy.deepcopy(eps[0])
    recovery["lineage_id"] = "recovery"
    recovery["corpus"] = "corrective"
    eps.append(recovery)
    bind = binding(eps)
    bind.update(candidate="B", phase=phase, phase_parent_checkpoint_hash=parent)
    bind["training_config_hash"] = canonical_json_hash(
        {
            "seed": 5,
            "batch_size": 2,
            "device": "cpu",
            "checkpoint_interval": 1,
            "corrective": True,
            "learning_rate": 0.0001,
            "recurrence": "whole_episode",
        }
    )
    with pytest.raises(RepairError):
        train_episodes(
            model(),
            eps,
            tmp_path / "invalid",
            bind,
            seed=5,
            stop_update=endpoint,
            batch_size=2,
            checkpoint_interval=1,
            corrective=True,
        )
    assert not (tmp_path / "invalid").exists()

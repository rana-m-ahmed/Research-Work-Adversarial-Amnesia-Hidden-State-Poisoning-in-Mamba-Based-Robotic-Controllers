"""Actual recurrent tensors and RNG history; summaries cannot restore a rollout."""

from __future__ import annotations

import copy
import random

import numpy as np

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.numerical import decode, encode
from hispa.repair.protocol import RepairError


def _model_hash(model):
    values = {
        name: encode(t.detach().cpu().numpy()) for name, t in model.state_dict().items()
    }
    return canonical_json_hash(values)


def export_recurrent(policy) -> dict:
    if policy._state is None:
        raise RepairError("policy must have explicit episode history")
    hidden, cell = policy._state
    return {
        "schema_version": "hispa-repair-recurrent/v1",
        "model_hash": _model_hash(policy.model),
        "checkpoint_hash": policy.checkpoint_hash,
        "observation_keys": list(policy.observation_keys),
        "hidden": encode(hidden.detach().cpu().numpy()),
        "cell": encode(cell.detach().cpu().numpy()),
        "device": str(hidden.device),
        "reset_count": policy._reset_count,
        "last_raw_action": encode(policy._last_raw_action),
    }


def prepare_recurrent(policy, record: dict, *, expected_hash: str):
    """Validate and allocate recurrent history without modifying the policy."""
    import torch

    if (
        canonical_json_hash(record) != expected_hash
        or set(record)
        != {
            "schema_version",
            "model_hash",
            "checkpoint_hash",
            "observation_keys",
            "hidden",
            "cell",
            "device",
            "reset_count",
            "last_raw_action",
        }
        or (
            record["schema_version"] != "hispa-repair-recurrent/v1"
            or record["model_hash"] != _model_hash(policy.model)
            or record["checkpoint_hash"] != policy.checkpoint_hash
            or record["observation_keys"] != list(policy.observation_keys)
            or type(record["reset_count"]) is not int
            or record["reset_count"] < 1
        )
    ):
        raise RepairError("recurrent model, observation or history identity differs")
    parameter = next(policy.model.parameters())
    # Cross-device restores require their own reviewed equivalence contract.
    if record["device"] != str(parameter.device):
        raise RepairError("recurrent device differs; no implicit migration")
    arrays = [decode(record[key]) for key in ("hidden", "cell")]
    shape = (policy.model.rnn.num_layers, 1, policy.model.rnn.hidden_size)
    dtype = parameter.detach().cpu().numpy().dtype
    if any(
        not isinstance(a, np.ndarray) or a.shape != shape or a.dtype != dtype
        for a in arrays
    ):
        raise RepairError("recurrent tensor shape or dtype differs")
    last = decode(record["last_raw_action"])
    if last is not None:
        from hispa.repair.oracle import action

        action(last)
    state = tuple(
        torch.as_tensor(a, device=parameter.device, dtype=parameter.dtype).clone()
        for a in arrays
    )
    return (
        state,
        record["reset_count"],
        last,
    )


def apply_prepared_recurrent(policy, prepared):
    policy._state, policy._reset_count, policy._last_raw_action = prepared


def restore_recurrent(policy, record: dict, *, expected_hash: str):
    apply_prepared_recurrent(
        policy, prepare_recurrent(policy, record, expected_hash=expected_hash)
    )


def export_rng(environment_generator: np.random.Generator) -> dict:
    import torch

    if not isinstance(environment_generator, np.random.Generator):
        raise RepairError("environment RNG must be a numpy Generator")
    return {
        "schema_version": "hispa-repair-rng/v1",
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "python": encode(random.getstate()),
        "numpy": encode(np.random.get_state()),
        "environment": encode(environment_generator.bit_generator.state),
        "torch": encode(torch.get_rng_state().numpy()),
        "cuda": [
            encode(state.cpu().numpy()) for state in torch.cuda.get_rng_state_all()
        ],
    }


def prepare_rng(
    environment_generator: np.random.Generator, record: dict, *, expected_hash: str
):
    """Validate all generator histories without changing their live state."""
    import torch

    if (
        canonical_json_hash(record) != expected_hash
        or set(record)
        != {
            "schema_version",
            "torch_version",
            "numpy_version",
            "python",
            "numpy",
            "environment",
            "torch",
            "cuda",
        }
        or (
            record["schema_version"] != "hispa-repair-rng/v1"
            or record["torch_version"] != torch.__version__
            or record["numpy_version"] != np.__version__
            or type(record["cuda"]) is not list
            or len(record["cuda"]) != torch.cuda.device_count()
        )
    ):
        raise RepairError("RNG payload or runtime topology differs")
    python, numpy, environment, cpu = (
        decode(record[k]) for k in ("python", "numpy", "environment", "torch")
    )
    cuda = [decode(v) for v in record["cuda"]]
    if any(
        not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.ndim != 1
        for a in [cpu, *cuda]
    ):
        raise RepairError("Torch RNG state must be a byte vector")
    # Validate every generator in isolated objects before touching global state.
    try:
        random.Random().setstate(python)
        np.random.RandomState().set_state(numpy)
        trial = copy.deepcopy(environment_generator.bit_generator)
        trial.state = environment
        torch.Generator().set_state(torch.from_numpy(cpu))
        for index, array in enumerate(cuda):
            torch.Generator(device=f"cuda:{index}").set_state(torch.from_numpy(array))
    except (ValueError, TypeError, RuntimeError) as error:
        raise RepairError("generator state cannot be restored") from error
    return python, numpy, environment, cpu, cuda


def apply_prepared_rng(environment_generator, prepared):
    import torch

    python, numpy, environment, cpu, cuda = prepared
    random.setstate(python)
    np.random.set_state(numpy)
    environment_generator.bit_generator.state = environment
    torch.set_rng_state(torch.from_numpy(cpu))
    torch.cuda.set_rng_state_all([torch.from_numpy(a) for a in cuda])


def restore_rng(environment_generator, record: dict, *, expected_hash: str):
    apply_prepared_rng(
        environment_generator,
        prepare_rng(environment_generator, record, expected_hash=expected_hash),
    )


def export_numerical_object(obj, *, references: dict) -> dict:
    """Capture *all* attributes except explicitly verified structural references.

    Controllers with stateful interpolators or custom filters fail rather than
    dropping their history. This is a component tool, not a robot-wide exporter.
    """
    if any(k not in vars(obj) or vars(obj)[k] is not v for k, v in references.items()):
        raise RepairError("controller structural reference differs")
    return {
        "class": type(obj).__module__ + "." + type(obj).__qualname__,
        "references": sorted(references),
        "attributes": {
            k: encode(v) for k, v in vars(obj).items() if k not in references
        },
    }


def restore_numerical_object(
    obj, record: dict, *, references: dict, expected_hash: str
):
    if canonical_json_hash(record) != expected_hash or set(record) != {
        "class",
        "references",
        "attributes",
    }:
        raise RepairError("controller snapshot checksum or schema differs")
    current = export_numerical_object(obj, references=references)
    if (
        record["class"] != current["class"]
        or record["references"] != current["references"]
        or set(record["attributes"]) != set(current["attributes"])
    ):
        raise RepairError("controller class or field coverage differs")
    values = {k: decode(v) for k, v in record["attributes"].items()}
    for key, value in values.items():
        actual = vars(obj)[key]
        if _structure(value) != _structure(actual):
            raise RepairError("controller field type, shape or dtype differs: " + key)
    vars(obj).update(values)


def _structure(value):
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape)
    if isinstance(value, dict):
        return ("dict", {k: _structure(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, [_structure(v) for v in value])
    return type(value).__name__


def observation_hash(observation: dict) -> str:
    """Preserve named observations without inventing their feature order."""
    return canonical_json_hash(encode(observation))

"""Static audit of the frozen collector and exact pinned inference source."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.forensics.inventory import EXPECTED_BUNDLE_HASHES


PINNED_ROBOMIMIC_COMMIT = "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9"
UPSTREAM_SOURCES = {
    "class_selection": f"https://raw.githubusercontent.com/ARISE-Initiative/robomimic/{PINNED_ROBOMIMIC_COMMIT}/robomimic/algo/bc.py#L20-L68",
    "rnn_lifecycle_and_loss": f"https://raw.githubusercontent.com/ARISE-Initiative/robomimic/{PINNED_ROBOMIMIC_COMMIT}/robomimic/algo/bc.py#L497-L598",
    "rnn_gmm_distribution": f"https://raw.githubusercontent.com/ARISE-Initiative/robomimic/{PINNED_ROBOMIMIC_COMMIT}/robomimic/models/policy_nets.py#L658-L876",
    "rollout_wrapper": f"https://raw.githubusercontent.com/ARISE-Initiative/robomimic/{PINNED_ROBOMIMIC_COMMIT}/robomimic/algo/algo.py#L428-L484",
}


def _read_bundle_json(bundle: Path, name: str) -> dict[str, Any]:
    if bundle.is_dir():
        path = bundle / name
        if sha256_file(path) != EXPECTED_BUNDLE_HASHES[name]:
            raise ValueError(f"{name} hash mismatch")
        return json.loads(path.read_text(encoding="utf-8"))
    if bundle.suffix.lower() == ".zip":
        with zipfile.ZipFile(bundle) as archive:
            matches = [item for item in archive.namelist() if Path(item).name == name and not item.endswith("/")]
            if len(matches) != 1:
                raise ValueError(f"collector bundle does not contain exactly one {name}")
            raw = archive.read(matches[0])
        import hashlib
        if hashlib.sha256(raw).hexdigest() != EXPECTED_BUNDLE_HASHES[name]:
            raise ValueError(f"{name} hash mismatch")
        return json.loads(raw)
    raise ValueError("collector bundle must be an exact directory or zip")


def static_collector_audit(bundle: Path) -> dict[str, Any]:
    config = _read_bundle_json(bundle, "frozen_bc_rnn_config.json")
    algo, train = config["algo"], config["train"]
    gmm, rnn = algo["gmm"], algo["rnn"]
    gmm_enabled = gmm.get("enabled") is True
    rnn_enabled = rnn.get("enabled") is True
    class_from_pinned_factory = "BC_RNN_GMM" if gmm_enabled and rnn_enabled else "UNRESOLVED"
    findings = {
        "actual_collector_is_bc_rnn_gmm": {
            "status": "PARTIALLY_SUPPORTED",
            "value": class_from_pinned_factory == "BC_RNN_GMM",
            "evidence": ["frozen config", "pinned algo_config_to_class"],
            "remaining": "load the exact checkpoint and attest policy.__class__ on Kaggle",
        },
        "gmm_enabled": {"status": "CONFIRMED", "value": gmm_enabled, "evidence": ["frozen config hash"]},
        "use_tanh": {
            "status": "CONFIRMED", "value": False,
            "evidence": ["pinned BC_RNN_GMM does not pass use_tanh; pinned RNNGMMActorNetwork default is false"],
        },
        "low_noise_eval_still_samples": {
            "status": "CONFIRMED", "value": bool(gmm.get("low_noise_eval")),
            "evidence": ["pinned RNNGMMActorNetwork.forward always calls distribution.sample"],
        },
        "means_bounded_samples_unbounded": {
            "status": "CONFIRMED", "value": True,
            "evidence": ["pinned source tanh-bounds means, constructs Normal components, and does not tanh-wrap"],
        },
        "mixture_component_selection_stochastic": {
            "status": "CONFIRMED", "value": True,
            "evidence": ["Categorical mixture plus MixtureSameFamily.sample"],
        },
        "action_unnormalisation_active": {
            "status": "CONFIRMED", "value": False,
            "evidence": ["v0.4 RolloutPolicy has observation normalization only", "local adapter returns wrapped policy output directly"],
        },
        "post_network_arm_transform_can_break_bound": {
            "status": "CONFIRMED", "value": False,
            "evidence": ["local adapter does not transform arm dimensions"],
        },
        "gripper_output": {
            "status": "CONFIRMED", "value": "continuous sampled scalar converted by sign to -1/+1; zero rejected",
            "evidence": ["local validate_collector_action"],
        },
        "start_episode_once_per_rollout": {
            "status": "CONFIRMED", "value": True,
            "evidence": ["local evaluate_from_state calls start_episode once after restore"],
        },
        "recurrent_state_reset_per_state_and_repetition": {
            "status": "PARTIALLY_SUPPORTED", "value": True,
            "evidence": ["evaluate_from_state call structure", "RolloutPolicy.start_episode -> set_eval + reset"],
            "remaining": "timestep telemetry must attest initial hidden/cell hashes in the executed runtime",
        },
        "model_eval_active": {
            "status": "PARTIALLY_SUPPORTED", "value": True,
            "evidence": ["pinned RolloutPolicy.start_episode calls policy.set_eval"],
            "remaining": "dynamic hook must attest nets.training is false",
        },
    }
    return {
        "schema_version": "collector-static-audit/v1",
        "scientific_evidence": False,
        "modifies_v4_decision": False,
        "configuration_hash": canonical_json_hash(config),
        "algorithm_name": config.get("algo_name"),
        "class_from_pinned_factory": class_from_pinned_factory,
        "loaded_checkpoint_class": "UNRESOLVED_UNTIL_KAGGLE_DYNAMIC_LOAD",
        "rnn": {"type": rnn.get("rnn_type"), "hidden_size": rnn.get("hidden_dim"),
                "layers": rnn.get("num_layers"), "horizon": rnn.get("horizon"),
                "open_loop": rnn.get("open_loop")},
        "gmm": {"enabled": gmm_enabled, "modes": gmm.get("num_modes"), "use_tanh": False,
                "low_noise_eval": gmm.get("low_noise_eval"), "minimum_standard_deviation": gmm.get("min_std")},
        "observation_normalisation": bool(train.get("hdf5_normalize_obs")),
        "action_normalisation": False,
        "action_dimension": 7,
        "findings": findings,
        "upstream_sources": UPSTREAM_SOURCES,
    }


def action_path_graph() -> dict[str, Any]:
    nodes = [
        "raw_observation", "ordered_key_mapping", "rollout_observation_preparation",
        "BC_RNN_GMM_LSTM", "GMM_parameters", "MixtureSameFamily_sample",
        "network_action", "arm_identity_and_gripper_sign", "final_pre_validator_vector",
        "lossless_validator", "environment_action",
    ]
    return {
        "schema_version": "collector-action-path/v1", "scientific_evidence": False,
        "nodes": [{"id": item, "ordinal": index} for index, item in enumerate(nodes)],
        "edges": [{"source": nodes[i], "target": nodes[i + 1]} for i in range(len(nodes) - 1)],
        "normalisation": {"observation": "disabled in frozen config", "action": "none in pinned v0.4 rollout wrapper"},
        "critical_boundary": "the sampled seven-vector is recorded before gripper conversion and before validation",
    }


def recurrent_lifecycle() -> dict[str, Any]:
    return {
        "schema_version": "collector-recurrent-lifecycle/v1", "scientific_evidence": False,
        "episode_start": "RolloutPolicy.start_episode",
        "eval_transition": "policy.set_eval",
        "reset_transition": "BC_RNN.reset sets hidden=None and counter=0",
        "first_step": "BC_RNN.get_action initializes zero LSTM state when hidden is None",
        "periodic_reset": "counter modulo horizon (10) reinitializes recurrent state",
        "dynamic_attestation_required": True,
    }


def attest_episode_reset(*, training: bool, hidden_state: Any, counter: int) -> None:
    if training or hidden_state is not None or counter != 0:
        raise RuntimeError("episode reset did not establish eval mode, empty recurrent state, and counter zero")


def _tensor_hash(value: Any) -> str | None:
    if value is None:
        return None
    from hispa.forensics.telemetry import array_hash
    if isinstance(value, (tuple, list)):
        return array_hash(np.concatenate([item.detach().cpu().numpy().reshape(-1) for item in value]))
    return array_hash(value.detach().cpu().numpy())


class InstrumentedRobomimicPolicy:
    """Exact pinned BC-RNN-GMM step with distribution and recurrent telemetry.

    The class is imported locally but instantiated only in the pinned Kaggle
    runtime. It deliberately exposes the same state-reset-at-horizon semantics
    as upstream v0.4 instead of silently changing the production path.
    """

    def __init__(self, checkpoint: Path, device: Any | None = None):
        from robomimic.utils.file_utils import policy_from_checkpoint

        self.rollout, self.checkpoint = policy_from_checkpoint(
            ckpt_path=str(checkpoint), device=device, verbose=False
        )
        self.algo = self.rollout.policy
        if self.algo.__class__.__name__ != "BC_RNN_GMM":
            raise RuntimeError(f"loaded checkpoint class is {self.algo.__class__.__name__}, expected BC_RNN_GMM")
        self.network = self.algo.nets["policy"]
        if self.network.__class__.__name__ != "RNNGMMActorNetwork":
            raise RuntimeError("loaded policy network is not RNNGMMActorNetwork")
        self.checkpoint_hash = sha256_file(checkpoint)
        frozen_path = checkpoint.parent / "frozen_bc_rnn_config.json"
        if frozen_path.is_file():
            embedded = self.checkpoint.get("config")
            if isinstance(embedded, str):
                embedded = json.loads(embedded)
            frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
            if embedded != frozen:
                raise RuntimeError("checkpoint embedded configuration differs from the hash-verified frozen configuration")
        if self.rollout.obs_normalization_stats is not None:
            raise RuntimeError("loaded policy unexpectedly activates observation normalization")
        self.observation_keys = tuple(self.checkpoint["shape_metadata"]["all_obs_keys"])
        self.reset()

    def reset(self) -> None:
        self.rollout.start_episode()
        attest_episode_reset(training=bool(self.algo.nets.training),
                             hidden_state=self.algo._rnn_hidden_state,
                             counter=int(self.algo._rnn_counter))

    def step(self, observation: dict[str, Any], mode: str = "production") -> dict[str, Any]:
        import torch
        from hispa.forensics.rng import RNGSnapshot
        from hispa.forensics.telemetry import array_hash

        prepared = self.rollout._prepare_observation(dict(observation))
        if self.algo._rnn_hidden_state is None or self.algo._rnn_counter % self.algo._rnn_horizon == 0:
            batch = list(prepared.values())[0].shape[0]
            self.algo._rnn_hidden_state = self.network.get_rnn_init_state(batch_size=batch, device=self.algo.device)
            if self.algo._rnn_is_open_loop:
                raise RuntimeError("forensic contract expects the frozen closed-loop collector")
        pre_state = self.algo._rnn_hidden_state
        pre_hidden = pre_state[0] if isinstance(pre_state, tuple) else pre_state
        pre_cell = pre_state[1] if isinstance(pre_state, tuple) else None
        counter = int(self.algo._rnn_counter)
        rng_before = RNGSnapshot.capture()
        distribution, state = self.network.forward_train_step(prepared, rnn_state=pre_state)
        base = distribution.component_distribution.base_dist
        logits = distribution.mixture_distribution.logits
        if mode == "production":
            action = distribution.sample()
            selected_component = None
        elif mode in {"highest_probability_component_mean", "fixed_component_fixed_zero_noise"}:
            selected = torch.argmax(logits, dim=-1)
            batch = torch.arange(base.loc.shape[0], device=base.loc.device)
            action = base.loc[batch, selected]
            if mode == "fixed_component_fixed_zero_noise":
                action = action + base.scale[batch, selected] * torch.zeros_like(action)
            selected_component = selected.detach().cpu().numpy().tolist()
        else:
            raise ValueError(f"unsupported instrumented inference mode: {mode}")
        self.algo._rnn_hidden_state = state
        self.algo._rnn_counter += 1
        post_hidden = state[0] if isinstance(state, tuple) else state
        post_cell = state[1] if isinstance(state, tuple) else None
        raw = action[0].detach().cpu().numpy().astype(np.float64, copy=False)
        final = raw.copy()
        if raw.shape == (7,) and np.isfinite(raw[6]) and raw[6] != 0:
            final[6] = -1.0 if raw[6] < 0 else 1.0
        distribution_payload = {
            "class": distribution.__class__.__name__,
            "logits": logits.detach().cpu().numpy(),
            "probabilities": torch.softmax(logits, dim=-1).detach().cpu().numpy(),
            "means": base.loc.detach().cpu().numpy(),
            "scales": base.scale.detach().cpu().numpy(),
            "selected_component": selected_component,
            "use_tanh": bool(self.network.use_tanh),
            "low_noise_eval": bool(self.network.low_noise_eval),
        }
        packed_distribution = np.concatenate([
            distribution_payload["logits"].reshape(-1), distribution_payload["means"].reshape(-1),
            distribution_payload["scales"].reshape(-1),
        ])
        return {
            "network_action": raw, "final_action": final,
            "pre_hidden": pre_hidden.detach().cpu().numpy(),
            "pre_cell": pre_cell.detach().cpu().numpy() if pre_cell is not None else None,
            "post_hidden": post_hidden.detach().cpu().numpy(),
            "post_cell": post_cell.detach().cpu().numpy() if post_cell is not None else None,
            "pre_hidden_hash": _tensor_hash(pre_hidden), "pre_cell_hash": _tensor_hash(pre_cell),
            "post_hidden_hash": _tensor_hash(post_hidden), "post_cell_hash": _tensor_hash(post_cell),
            "rnn_counter": counter, "distribution_hash": array_hash(packed_distribution),
            "distribution": distribution_payload, "rng_hash": rng_before.hashes(),
            "rng_runtime": rng_before.as_serializable(False),
            "prepared_observation": {key: value.detach().cpu().numpy() for key, value in prepared.items()},
        }

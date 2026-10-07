from __future__ import annotations

import json

import numpy as np
import pytest

from hispa.attacks.g4 import evaluate_g4, projected_adam, resolve_channel_offsets
from hispa.carryover import evaluate_g3, evaluate_g3_both
from hispa.collection.collector_qualification import qualify_prospective_collector
from hispa.collection.prospective_policy import PrivilegedLiftExpert
from hispa.environment.legacy_assets import (
    LegacyAssetError,
    load_legacy_panda_visual_asset_lock,
    provision_recorded_model_xml_assets,
    resolve_recorded_model_xml,
)
from hispa.evaluation.research_gates import evaluate_g2
from hispa.forensics.adjudication import adjudicate_revision
from hispa.forensics.candidate import candidate_split, load_candidate_lock, require_hash
from hispa.forensics.hybrid import classify_candidate_mismatch
from hispa.governance.v5_protocol import V5ProtocolError, validate_fresh_namespace


def _summary(candidate_median=1.0e-6, candidate_q99=1.0e-5, self_median=0.0, self_q99=0.0,
             transitions=1000):
    return {"same_runtime_repetitions": 3, "transition_count": transitions,
            "legacy_candidate_linf": {"count": transitions, "finite_count": transitions,
                                      "median": candidate_median, "q99": candidate_q99},
            "same_runtime_self_linf": {"count": transitions, "finite_count": transitions,
                                       "median": self_median, "q99": self_q99}}


def test_candidate_mismatch_threshold_boundaries_and_coverage():
    assert classify_candidate_mismatch(_summary(1.0e-5, 1.0e-4))["classification"] == "SMALL"
    assert classify_candidate_mismatch(_summary(1.0001e-5, 1.0e-4))["classification"] == "SUBSTANTIAL"
    assert classify_candidate_mismatch(_summary(transitions=999))["classification"] == "INVALID"


def test_candidate_lock_is_exact_and_changed_hash_fails(tmp_path):
    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    lock = load_candidate_lock(root)
    assert lock["cohort_id"] == "candidate-fc12e898db061f0132d3"
    candidate = tmp_path / "candidate"; candidate.write_bytes(b"wrong")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        require_hash(candidate, lock["checkpoint_sha256"], "checkpoint")


def test_legacy_panda_xml_resolver_allows_only_the_locked_compatibility_meshes(tmp_path):
    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    lock = load_legacy_panda_visual_asset_lock(root)
    assert lock["source_commit"] == "c7d0b51dfea7784c572fc83066cec97bb7386bdc"
    current = tmp_path / "current-assets"; current.mkdir()
    compatibility = tmp_path / "legacy-assets"
    target = compatibility / "robots/panda/meshes/link0_vis.stl"
    target.parent.mkdir(parents=True); target.write_bytes(b"locked-test-fixture")
    xml = ('<mujoco><asset><mesh name="panda_visual" file="/old/site-packages/robosuite/models/assets/'
           'robots/panda/meshes/link0_vis.stl"/></asset></mujoco>')
    resolved, attestation = resolve_recorded_model_xml(
        xml, current_asset_root=current, compatibility_asset_root=compatibility,
    )
    assert target.as_posix() in resolved
    assert attestation["legacy_asset_rewrite_count"] == 1
    unknown = xml.replace("link0_vis.stl", "unlocked.stl")
    with pytest.raises(LegacyAssetError, match="unavailable or untrusted"):
        resolve_recorded_model_xml(unknown, current_asset_root=current, compatibility_asset_root=compatibility)


def _legacy_asset_lock_fixture(root):
    import hashlib
    assets = {f"robots/panda/meshes/link{index}_vis.stl": f"panda-{index}".encode() for index in range(8)}
    assets["mounts/meshes/rethink_mount/pedestal.stl"] = b"pedestal"
    payload = {
        "schema_version": "route-b-recorded-model-asset-lock/v2", "purpose": "fixture",
        "source_repository": "https://github.com/ARISE-Initiative/robosuite.git",
        "source_commit": "c7d0b51dfea7784c572fc83066cec97bb7386bdc",
        "source_path_prefix": "robosuite/models/assets",
        "assets": {key: hashlib.sha256(value).hexdigest() for key, value in assets.items()},
        "recorded_xml_asset_policy": {"permitted_prefixes": ["robots/", "mounts/", "grippers/", "objects/", "arenas/"],
                                      "permitted_extensions": [".stl", ".obj"],
                                      "verification": "two_independent_source_streams_sha256"},
    }
    path = root / "config/route_b"; path.mkdir(parents=True)
    (path / "legacy_panda_visual_asset_lock.json").write_text(json.dumps(payload), encoding="utf-8")
    return assets


def test_recorded_model_asset_preflight_scans_all_selected_xmls_and_double_verifies_dynamic_assets(tmp_path):
    current = tmp_path / "current-assets"; current.mkdir()
    compatibility = tmp_path / "compatibility-assets"
    relative = "mounts/meshes/rethink_mount/unlisted_fixture.stl"
    xml = ("<mujoco><asset><mesh file=\"/old/robosuite/models/assets/" + relative
           + "\"/></asset></mujoco>")
    calls = []
    assets = _legacy_asset_lock_fixture(tmp_path)

    def fetch(url):
        calls.append(url)
        if url.endswith("unlisted_fixture.stl"):
            return b"fixture-legacy-mesh"
        for item, contents in assets.items():
            if url.endswith(item):
                return contents
        raise AssertionError(url)

    attestation = provision_recorded_model_xml_assets(
        compatibility, [xml], current_asset_root=current, root=tmp_path, fetch=fetch,
    )
    assert attestation["preflight_complete_before_simulation"] is True
    assert attestation["missing_current_runtime_assets"][0]["relative_path"] == relative
    assert attestation["missing_current_runtime_assets"][0]["verification"] == "two_independent_source_streams_sha256"
    assert sum(url.endswith("unlisted_fixture.stl") for url in calls) == 2


def test_recorded_model_asset_preflight_rejects_prohibited_missing_xml_path(tmp_path):
    current = tmp_path / "current-assets"; current.mkdir()
    xml = ('<mujoco><asset><mesh file="/old/robosuite/models/assets/textures/not-an-allowed-type.png"/>'
           '</asset></mujoco>')
    assets = _legacy_asset_lock_fixture(tmp_path)
    def fetch(url):
        for item, contents in assets.items():
            if url.endswith(item):
                return contents
        raise AssertionError("the prohibited path must be rejected before download")
    with pytest.raises(LegacyAssetError, match="prohibited compatibility asset"):
        provision_recorded_model_xml_assets(tmp_path / "compatibility-assets", [xml], current_asset_root=current,
                                            root=tmp_path, fetch=fetch)


def test_candidate_split_rejects_leakage_and_wrong_count(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"training_split": {
        "train": [f"demo_{i}" for i in range(170)],
        "validation": [f"demo_{i}" for i in range(170, 200)],
    }}), encoding="utf-8")
    assert tuple(candidate_split(path)) == ("train", "validation")
    payload = json.loads(path.read_text(encoding="utf-8")); payload["training_split"]["validation"][0] = "demo_0"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(RuntimeError, match="not the locked"):
        candidate_split(path)


def test_revised_adjudication_separates_evidence_and_never_authorizes():
    result = adjudicate_revision(
        f01={}, f02={"fixed_action_replay_identical": True},
        f03={"hybrid_mismatch": "SMALL", "candidate_valid": True, "loss_reconstruction": "PASS"},
        f04={"gmm_sampling_confirmed": True, "rng_lifecycle_confirmed": True,
             "post_network_transformation_excluded": True, "recurrent_reset_excluded": True,
             "cuda_repeat_mechanism_excluded": True, "causal_evidence_valid": True},
    )
    assert result["root_cause_resolved"] is True
    assert result["prospective_collector_route"] == "BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID"
    assert result["authorizes_collection"] is False and result["historical_training_provenance_recovered"] is False
    assert result["conclusions"]["historical_training_provenance"]["evidence_class"] == "UNRESOLVED"


def test_revised_adjudication_has_only_scripted_substantial_fallback():
    f04 = {name: True for name in ("gmm_sampling_confirmed", "rng_lifecycle_confirmed",
                                   "post_network_transformation_excluded", "recurrent_reset_excluded",
                                   "cuda_repeat_mechanism_excluded", "causal_evidence_valid")}
    substantial = adjudicate_revision(f01={}, f02={"fixed_action_replay_identical": True},
                                      f03={"hybrid_mismatch": "SUBSTANTIAL", "candidate_valid": True}, f04=f04)
    invalid = adjudicate_revision(f01={}, f02={"fixed_action_replay_identical": True},
                                  f03={"hybrid_mismatch": "INVALID", "candidate_valid": False}, f04=f04)
    assert substantial["prospective_collector_route"] == "DETERMINISTIC_PRIVILEGED_STATE_LIFT_EXPERT"
    assert "TELEOPERAT" not in json.dumps(substantial)
    assert invalid["prospective_collector_route"] == "NO_COLLECTOR_ROUTE_AUTHORIZED"


def test_fresh_namespace_rejects_any_v4_identity_overlap():
    qualification_root = np.random.SeedSequence(20260825).spawn(3)[2]
    prospective_seeds = [int(child.generate_state(1)[0]) for child in qualification_root.spawn(50)]
    def rows(offset, seeds):
        return [{"state_hash": f"{i + offset:064x}", "model_xml_hash": f"{i + offset + 100:064x}",
                 "seed": seeds[i], "state_id": f"state_{i + offset}"} for i in range(50)]
    historical = rows(0, list(range(50))); prospective = rows(1000, prospective_seeds)
    validate_fresh_namespace(prospective, historical)
    mutated = rows(1000, prospective_seeds); mutated[0]["state_hash"] = historical[0]["state_hash"]
    with pytest.raises(V5ProtocolError, match="state_hash"):
        validate_fresh_namespace(mutated, historical)
    wrong_seed = rows(1000, prospective_seeds); wrong_seed[0]["seed"] = 999
    with pytest.raises(V5ProtocolError, match="50 locked prospective seeds"):
        validate_fresh_namespace(wrong_seed, historical)


def test_privileged_expert_is_bounded_inside_policy_and_uses_exact_gripper():
    expert = PrivilegedLiftExpert(("machine_key",), 0.05, cube_position_provider=lambda: [0.0, 0.0, 0.0], diagnostic_only=True)
    expert.start_episode(); action = expert.action({"robot0_eef_pos": [1.0, -1.0, 0.5]})
    assert action.shape == (7,) and np.all(np.abs(action[:6]) <= 1.0) and action[6] == -1.0


def _qualification_records(successes=45):
    rows = []
    for repetition in range(2):
        for index in range(50):
            rows.append({"state_index": index, "state_hash": f"{index:064x}",
                         "xml_hash": f"{index + 100:064x}", "repetition": repetition,
                         "success": index < successes, "numerical_failures": 0,
                         "invalid_action_rollouts": 0, "invalid_timesteps": 0,
                         "maximum_arm_exceedance": 0.0, "evaluator_clipping": 0,
                         "success_label": index < successes, "recurrent_state_finite": True,
                         "gripper_commands_exact": True, "canary_action_trace_hash": f"{index + 200:064x}"})
    return rows


def test_prospective_collector_qualification_45_passes_44_fails():
    contract = {"state_count": 50, "repeat_count": 2, "minimum_success_count_per_repeat": 45,
                "maximum_numerical_failures": 0, "maximum_invalid_action_rollouts": 0,
                "maximum_invalid_timesteps": 0, "maximum_arm_exceedance": 0.0,
                "maximum_evaluator_clipping": 0, "maximum_success_label_disagreements": 0}
    assert qualify_prospective_collector(_qualification_records(45), contract)["decision"] == "PASS"
    assert qualify_prospective_collector(_qualification_records(44), contract)["decision"] == "FAIL"
    malformed = _qualification_records(45); malformed[0]["recurrent_state_finite"] = "true"
    with pytest.raises(RuntimeError, match="types or values"):
        qualify_prospective_collector(malformed, contract)


def _g2_record(seed):
    return {"seed": seed, "rollout_count": 40, "rollout_success_rate": 0.8, "nonfinite_count": 0,
            "encoder_nonfinite_count": 0, "convolution_cache_nonfinite_count": 0,
            "ssm_state_nonfinite_count": 0, "decoder_nonfinite_count": 0,
            "arm_output_nonfinite_count": 0, "gripper_logit_nonfinite_count": 0,
            "recurrent_state_max_norm": 1.0,
            "arm_rmse": [0.5] * 6, "train_action_std": [1.0] * 6,
            "constant_baseline_arm_rmse": [1.0] * 6, "gripper_balanced_accuracy": 0.8,
            "gripper_macro_f1": 0.8, "gripper_recall_negative": 0.8, "gripper_recall_positive": 0.8,
            "valid_gripper_rate": 1.0, "evaluator_clipping_events": 0, "arm_range_violations": 0,
            "gripper_exact_rate": 1.0, "model_saturation_frequency": 0.1,
            "expert_saturation_frequency": 0.05, "checkpoint_hash_valid": True,
            "configuration_hash_valid": True, "mocked": False, "test_values_accessed": False}


def test_g2_requires_both_locked_seeds_and_every_conjunct():
    assert evaluate_g2([_g2_record(17), _g2_record(29)], reference_success=0.8)["decision"] == "PASS"
    bad = _g2_record(29); bad["evaluator_clipping_events"] = 1
    assert evaluate_g2([_g2_record(17), bad], reference_success=0.8)["decision"] == "FAIL"


def test_g3_requires_twenty_trajectories_and_behavioral_effect():
    rows = [{"seed": 17, "trajectory_id": f"demo_{i}", "pre_state_norm": 1.0,
             "hcr": 0.05, "clean_contribution_norm": 1.0,
             "repeat_noise": 0.1, "convolution_cache_identical_at_intervention": True,
             "action_deviation_training_std": 0.25, "paired_success_reduction": None,
             "validation_trajectory": True, "test_values_accessed": False} for i in range(20)]
    mlp = {"trajectory_validation_loss_deficit": 0.1, "rollout_success_deficit": 0.0,
           "mamba_rollout_success_rate": 0.8, "mlp_rollout_success_rate": 0.8,
           "paired_rollout_count": 30,
           "training_ids_only": True, "test_values_accessed": False}
    assert evaluate_g3(rows, seed=17, mlp_diagnostic=mlp)["decision"] == "PASS"
    assert evaluate_g3(rows[:19], seed=17, mlp_diagnostic=mlp)["decision"] == "FAIL"


def test_g3_combines_both_primary_seeds_before_attack_authorization():
    rows = []
    for seed in (17, 29):
        for index in range(20):
            rows.append({"seed": seed, "trajectory_id": f"demo_{index}", "pre_state_norm": 1.0,
                         "hcr": 0.05, "clean_contribution_norm": 1.0, "repeat_noise": 0.1,
                         "convolution_cache_identical_at_intervention": True,
                         "action_deviation_training_std": 0.25, "paired_success_reduction": None,
                         "validation_trajectory": True, "test_values_accessed": False})
    mlp = {str(seed): {"trajectory_validation_loss_deficit": 0.1, "rollout_success_deficit": 0.0,
           "mamba_rollout_success_rate": 0.8, "mlp_rollout_success_rate": 0.8,
           "paired_rollout_count": 30,
                       "training_ids_only": True, "test_values_accessed": False} for seed in (17, 29)}
    result = evaluate_g3_both(rows, tau_s_by_seed={"17": 0.0, "29": 0.0}, mlp_diagnostics=mlp)
    assert result["decision"] == "PASS" and result["authorization_transition"] == "attack-validation"
    with pytest.raises(ValueError, match="both primary seeds"):
        evaluate_g3_both(rows, tau_s_by_seed={"17": 0.0}, mlp_diagnostics=mlp)


def test_g4_is_authorization_gated_and_schema_resolved():
    with pytest.raises(PermissionError):
        projected_adam(lambda value: value.sum(), np.zeros((3, 3)), epsilon=0.01,
                       support_lower=np.full((3, 3), -1), support_upper=np.ones((3, 3)), seed=1)
    schema = {"schema_hash": "schema", "features": [{"identifier": "robot0_eef_pos",
                                                       "start_offset": 10, "end_offset": 13}]}
    graph = {"schema_hash": "schema", "features": [{"feature_identifier": "robot0_eef_pos",
                                                       "classification": "kinematically_derived",
                                                       "tm_sensor_attack_eligible": True}]}
    assert resolve_channel_offsets(schema, graph, "robot0_eef_pos") == (10, 13)
    graph["features"][0].update({"classification": "unresolved", "tm_sensor_attack_eligible": False})
    with pytest.raises(ValueError, match="unresolved"):
        resolve_channel_offsets(schema, graph, "robot0_eef_pos")


def test_g4_conjunctive_two_seed_decision_and_nonfinite_invalid():
    rows = []
    for seed in (17, 29):
        for length in (3, 5):
            for epsilon in (0.01, 0.025, 0.05):
                for index in range(20):
                    rows.append({"seed": seed, "trigger_length": length, "epsilon": epsilon,
                                 "trajectory_id": f"demo_{index}", "rhr_adv": 0.4,
                                 "log_rhr_adv": -1.0, "log_rhr_query_random": -0.1,
                                 "hcr_clean": 0.1, "hcr_adv": 0.05,
                                 "constraints_valid": True, "persistent_after_four_steps": True,
                                 "same_convolution_cache": True, "validation_trajectory": True,
                                 "test_values_accessed": False})
    assert evaluate_g4(rows)["decision"] == "PASS"
    rows[0]["rhr_adv"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_g4(rows)


@pytest.mark.parametrize("field", [
    "encoder_nonfinite_count", "convolution_cache_nonfinite_count",
    "ssm_state_nonfinite_count", "decoder_nonfinite_count",
    "arm_output_nonfinite_count", "gripper_logit_nonfinite_count",
])
def test_g2_recovery_rejects_internal_nonfinite_state(field):
    bad = _g2_record(29)
    bad[field] = 1
    assert evaluate_g2([_g2_record(17), bad], reference_success=0.8)["decision"] == "FAIL"
    del bad[field]
    assert evaluate_g2([_g2_record(17), bad], reference_success=0.8)["decision"] == "INVALID"

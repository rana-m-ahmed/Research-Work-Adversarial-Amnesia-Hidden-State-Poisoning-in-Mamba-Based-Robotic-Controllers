"""Required mutation specifications; xfail until the governed components exist."""
import pytest


@pytest.mark.parametrize("defect", [
    "mock_simulator", "zero_step_rollout", "synthetic_fallback", "observation_permutation",
    "observation_width_54_or_56", "controller_scaling_change", "gripper_speed_reversion",
    "double_delta_bias", "incorrect_discretization", "convolution_cache_corruption",
    "wrong_ssm_reset", "joint_conv_ssm_reset", "nan_metric", "missing_threshold",
    "stale_commit", "output_clipping", "sigmoid_before_bce_logits", "unmatched_control_compute",
    "test_epsilon_change", "post_test_optimizer_change",
])
@pytest.mark.xfail(strict=True, reason="not_implemented_expected_failure: scientific component absent by clean-start design")
def test_required_mutation_specification(defect):
    raise NotImplementedError(defect)

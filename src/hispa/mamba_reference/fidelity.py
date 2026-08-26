"""G1 comparison harness for pinned official Mamba v1.2.2."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from hispa.mamba_reference.mamba1 import Mamba1Config, Mamba1State, TransparentMamba1, compare_tensors


PINNED_MAMBA_COMMIT = "a07faffa36a7b89e754b5de972418475bcdd77b6"


def _compare_gradients(left: Any, right: Any) -> dict[str, Any]:
    import torch

    if left is None or right is None:
        return {"passed": False, "reason": "missing gradient", "relative_l2_error": None}
    if left.shape != right.shape or not torch.isfinite(left).all() or not torch.isfinite(right).all():
        return {"passed": False, "reason": "gradient shape or finiteness mismatch", "relative_l2_error": None}
    difference = torch.linalg.vector_norm(left - right)
    denominator = torch.maximum(torch.linalg.vector_norm(left), torch.linalg.vector_norm(right))
    denominator = denominator.clamp_min(torch.finfo(left.dtype).tiny)
    relative = float(difference / denominator)
    return {"passed": relative <= 1.0e-3, "relative_l2_error": relative,
            "maximum_absolute_error": float(torch.max(torch.abs(left - right))),
            "relative_tolerance": 1.0e-3}


def attest_official_source(source_root: Path) -> None:
    import subprocess

    resolved = source_root.resolve(strict=True)
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=resolved, text=True, capture_output=True)
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=resolved,
                            text=True, capture_output=True)
    if (result.returncode or status.returncode or status.stdout.strip()
            or result.stdout.strip() != PINNED_MAMBA_COMMIT):
        raise RuntimeError("official Mamba source is not the pinned v1.2.2 commit")
    import mamba_ssm
    imported = Path(mamba_ssm.__file__).resolve(strict=True)
    expected_package = (resolved / "mamba_ssm").resolve(strict=True)
    if expected_package != imported.parent and expected_package not in imported.parents:
        raise RuntimeError("imported mamba_ssm is not loaded from the attested pinned source tree")


def _official_step_scan(module: Any, values: Any):
    import torch
    from mamba_ssm.modules import mamba_simple

    convolution, ssm = module.allocate_inference_cache(values.shape[0], values.shape[1], dtype=values.dtype)
    outputs = []
    old_conv, old_ssm = mamba_simple.causal_conv1d_update, mamba_simple.selective_state_update
    mamba_simple.causal_conv1d_update = None; mamba_simple.selective_state_update = None
    try:
        for timestep in range(values.shape[1]):
            output, convolution, ssm = module.step(values[:, timestep:timestep + 1], convolution, ssm)
            outputs.append(output)
    finally:
        mamba_simple.causal_conv1d_update, mamba_simple.selective_state_update = old_conv, old_ssm
    return torch.cat(outputs, dim=1), convolution, ssm


def _official_full_sequence(module: Any, values: Any):
    """Run the pinned module through its differentiable PyTorch reference path.

    The official ``step`` method updates inference caches in place.  It is the
    right oracle for cache parity, but it is deliberately not used as a
    gradient oracle.  Replacing only the optional fused functions with the
    official ``selective_scan_ref`` keeps the parameterization and forward
    implementation from the pinned module while making the comparison usable
    on CPU and differentiable in float64.
    """
    from mamba_ssm.modules import mamba_simple
    from mamba_ssm.ops.selective_scan_interface import selective_scan_ref

    old_conv, old_scan = mamba_simple.causal_conv1d_fn, mamba_simple.selective_scan_fn
    mamba_simple.causal_conv1d_fn = None
    mamba_simple.selective_scan_fn = selective_scan_ref
    try:
        return module(values)
    finally:
        mamba_simple.causal_conv1d_fn, mamba_simple.selective_scan_fn = old_conv, old_scan


def run_fidelity_suite(source_root: Path, *, seed: int = 20260825,
                       batch_size: int = 3, sequence_length: int = 11, d_model: int = 64) -> dict[str, Any]:
    attest_official_source(source_root)
    import torch
    from mamba_ssm.modules.mamba_simple import Mamba

    torch.manual_seed(seed)
    spec = Mamba1Config(d_model=d_model, d_state=16, d_conv=4, expand=2)
    official = Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2, use_fast_path=False,
                     device="cpu", dtype=torch.float64)
    transparent = TransparentMamba1(spec).to(dtype=torch.float64)
    transparent.load_official_state_dict(official.state_dict())
    values = torch.randn(batch_size, sequence_length, d_model, dtype=torch.float64, requires_grad=True)
    official_values = values.detach().clone().requires_grad_(True)
    official_full_output = _official_full_sequence(official, official_values)
    transparent_output, transparent_state = transparent(values, return_state=True)
    output_comparison = compare_tensors(official_full_output, transparent_output)
    with torch.no_grad():
        official_step_output, official_conv, official_ssm = _official_step_scan(official, values.detach())
    official_step_comparison = compare_tensors(official_step_output, transparent_output.detach())
    conv_comparison = compare_tensors(official_conv, transparent_state.convolution)
    ssm_comparison = compare_tensors(official_ssm, transparent_state.ssm)
    official_loss = official_full_output.square().mean(); transparent_loss = transparent_output.square().mean()
    official_loss.backward(); transparent_loss.backward()
    gradient_rows = [{"parameter": "input", **_compare_gradients(official_values.grad, values.grad)}]
    for name, parameter in transparent.named_parameters():
        reference = dict(official.named_parameters())[name]
        gradient_rows.append({"parameter": name, **_compare_gradients(reference.grad, parameter.grad)})
    # Step and scan are distinct invocations and must be state-identical.
    state = transparent.initial_state(batch_size, dtype=torch.float64); pieces = []
    for timestep in range(sequence_length):
        item, state = transparent.step(values.detach()[:, timestep], state); pieces.append(item)
    step_output = torch.stack(pieces, dim=1)
    step_comparison = compare_tensors(step_output, transparent_output.detach())
    serialization = TransparentMamba1(spec).to(dtype=torch.float64)
    serialization.load_state_dict(transparent.state_dict(), strict=True)
    serialization_output = serialization(values.detach())
    serialization_comparison = compare_tensors(serialization_output, transparent_output.detach())
    import io
    buffer = io.BytesIO(); torch.save({"convolution": transparent_state.convolution,
                                      "ssm": transparent_state.ssm}, buffer)
    buffer.seek(0); restored_state = torch.load(buffer, map_location="cpu", weights_only=True)
    state_serialization = {
        "convolution": compare_tensors(restored_state["convolution"], transparent_state.convolution),
        "ssm": compare_tensors(restored_state["ssm"], transparent_state.ssm),
    }
    individual_output = torch.cat([transparent(values.detach()[index:index + 1])
                                   for index in range(batch_size)], dim=0)
    batch_comparison = compare_tensors(individual_output, transparent_output.detach())
    official32 = Mamba(d_model=d_model, d_state=16, d_conv=4, expand=2, use_fast_path=False,
                       device="cpu", dtype=torch.float32)
    official32.load_state_dict({name: value.detach().float() for name, value in official.state_dict().items()}, strict=True)
    transparent32 = TransparentMamba1(spec).to(dtype=torch.float32)
    transparent32.load_official_state_dict(official32.state_dict())
    values32 = values.detach().float()
    official_full_output32 = _official_full_sequence(official32, values32)
    full_sequence_comparison = compare_tensors(official_full_output32, transparent32(values32))
    with torch.no_grad():
        bias = transparent.dt_proj.bias.clone(); transparent.dt_proj.bias.copy_(2.0 * bias)
        double_bias_error = float(torch.max(torch.abs(transparent(values.detach()) - transparent_output.detach())))
        transparent.dt_proj.bias.copy_(bias)
        wrong = []
        for timestep in range(sequence_length):
            item, _ = transparent.step(values.detach()[:, timestep], transparent.initial_state(batch_size, dtype=torch.float64))
            wrong.append(item)
        cache_reset_error = float(torch.max(torch.abs(torch.stack(wrong, dim=1) - transparent_output.detach())))
    checks = (output_comparison, official_step_comparison, conv_comparison, ssm_comparison, step_comparison,
              serialization_comparison, state_serialization["convolution"], state_serialization["ssm"],
              batch_comparison, full_sequence_comparison, *gradient_rows)
    passed = (all(item.get("passed") is True for item in checks)
              and all(item.get("passed") is True for item in state_serialization.values())
              and double_bias_error > 1.0e-6 and cache_reset_error > 1.0e-6)
    return {"decision": "PASS" if passed else "FAIL", "scientific_evidence": True,
            "authorization_transition": "mamba-training",
            "official_commit": PINNED_MAMBA_COMMIT, "output": output_comparison,
            "official_step_output": official_step_comparison,
            "convolution_state": conv_comparison, "ssm_state": ssm_comparison,
            "step_scan": step_comparison, "official_full_sequence": full_sequence_comparison,
            "serialization": serialization_comparison,
            "state_serialization": state_serialization,
            "batch_equivalence": batch_comparison,
            "gradient_checks": gradient_rows, "double_delta_bias_mutation_error": double_bias_error,
            "cache_reset_mutation_error": cache_reset_error, "batch_size": batch_size,
            "sequence_length": sequence_length}

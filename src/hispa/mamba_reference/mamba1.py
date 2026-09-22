"""Auditable Mamba-1 recurrence compatible with the pinned v1.2.2 block."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class Mamba1Config:
    d_model: int
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    dt_rank: int | None = None
    bias: bool = False
    conv_bias: bool = True

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def resolved_dt_rank(self) -> int:
        return self.dt_rank if self.dt_rank is not None else (self.d_model + 15) // 16


@dataclass
class Mamba1State:
    convolution: Any
    ssm: Any

    def clone(self) -> "Mamba1State":
        return Mamba1State(self.convolution.clone(), self.ssm.clone())


def _torch():
    import torch
    return torch


class TransparentMamba1:
    """Factory returning a torch module with official Mamba parameter names."""

    def __new__(cls, config: Mamba1Config):
        torch = _torch()

        class Module(torch.nn.Module):
            def __init__(self, spec: Mamba1Config) -> None:
                super().__init__()
                self.config = spec
                inner, rank = spec.d_inner, spec.resolved_dt_rank
                self.in_proj = torch.nn.Linear(spec.d_model, inner * 2, bias=spec.bias)
                self.conv1d = torch.nn.Conv1d(inner, inner, spec.d_conv, groups=inner,
                                              padding=spec.d_conv - 1, bias=spec.conv_bias)
                self.x_proj = torch.nn.Linear(inner, rank + 2 * spec.d_state, bias=False)
                self.dt_proj = torch.nn.Linear(rank, inner, bias=True)
                self.A_log = torch.nn.Parameter(torch.empty(inner, spec.d_state))
                self.D = torch.nn.Parameter(torch.ones(inner))
                self.out_proj = torch.nn.Linear(inner, spec.d_model, bias=spec.bias)
                self.reset_parameters()

            def reset_parameters(self) -> None:
                torch.nn.init.xavier_uniform_(self.in_proj.weight)
                if self.in_proj.bias is not None: torch.nn.init.zeros_(self.in_proj.bias)
                torch.nn.init.xavier_uniform_(self.x_proj.weight)
                torch.nn.init.xavier_uniform_(self.dt_proj.weight); torch.nn.init.zeros_(self.dt_proj.bias)
                torch.nn.init.xavier_uniform_(self.out_proj.weight)
                if self.out_proj.bias is not None: torch.nn.init.zeros_(self.out_proj.bias)
                with torch.no_grad():
                    values = torch.arange(1, self.config.d_state + 1, dtype=self.A_log.dtype)
                    self.A_log.copy_(torch.log(values)[None].expand(self.config.d_inner, -1))

            def initial_state(self, batch_size: int, *, device=None, dtype=None) -> Mamba1State:
                reference = self.in_proj.weight; device = device or reference.device; dtype = dtype or reference.dtype
                return Mamba1State(
                    torch.zeros(batch_size, self.config.d_inner, self.config.d_conv, device=device, dtype=dtype),
                    torch.zeros(batch_size, self.config.d_inner, self.config.d_state, device=device, dtype=dtype),
                )

            def _validate_state(self, state: Mamba1State, batch: int) -> None:
                if state.convolution.shape != (batch, self.config.d_inner, self.config.d_conv):
                    raise ValueError("Mamba convolution cache shape mismatch")
                if state.ssm.shape != (batch, self.config.d_inner, self.config.d_state):
                    raise ValueError("Mamba SSM state shape mismatch")

            def step(self, value, state: Mamba1State | None = None, *, return_telemetry: bool = False, enforce_finite: bool = True):
                if value.ndim != 2 or value.shape[-1] != self.config.d_model:
                    raise ValueError("Mamba step input must have shape [batch,d_model]")
                state = self.initial_state(value.shape[0], device=value.device, dtype=value.dtype) if state is None else state
                self._validate_state(state, value.shape[0])
                x, z = self.in_proj(value).chunk(2, dim=-1)
                convolution = torch.roll(state.convolution, shifts=-1, dims=-1).clone()
                convolution[:, :, -1] = x
                u = torch.sum(convolution * self.conv1d.weight[:, 0, :][None], dim=-1)
                if self.conv1d.bias is not None: u = u + self.conv1d.bias
                u = torch.nn.functional.silu(u)
                selective = self.x_proj(u); rank = self.config.resolved_dt_rank
                dt_features, B, C = torch.split(selective, [rank, self.config.d_state, self.config.d_state], dim=-1)
                delta = torch.nn.functional.softplus(torch.nn.functional.linear(
                    dt_features, self.dt_proj.weight, self.dt_proj.bias
                ))
                A = -torch.exp(self.A_log.float()).to(dtype=value.dtype)
                delta_A = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0))
                delta_B = delta.unsqueeze(-1) * B.unsqueeze(1)
                ssm = delta_A * state.ssm + delta_B * u.unsqueeze(-1)
                pre_gate = torch.sum(ssm * C.unsqueeze(1), dim=-1) + self.D.to(dtype=value.dtype) * u
                post_gate = pre_gate * torch.nn.functional.silu(z)
                output = self.out_proj(post_gate); next_state = Mamba1State(convolution, ssm)
                if not return_telemetry:
                    return output, next_state
                telemetry = {
                    "convolution_before": state.convolution, "convolution_after": convolution,
                    "ssm_before": state.ssm, "ssm_after": ssm, "delta": delta,
                    "B": B, "C": C, "dA": delta_A, "dB": delta_B,
                    "pre_gate_output": pre_gate, "post_gate_output": post_gate,
                }
                if enforce_finite and any(not torch.isfinite(item).all() for item in telemetry.values()):
                    raise RuntimeError("transparent Mamba telemetry contains a non-finite value")
                return output, next_state, telemetry

            def scan(self, values, state: Mamba1State | None = None):
                if values.ndim != 3 or values.shape[-1] != self.config.d_model or values.shape[1] == 0:
                    raise ValueError("Mamba scan input must be nonempty [batch,time,d_model]")
                outputs = []; current = state
                for timestep in range(values.shape[1]):
                    output, current = self.step(values[:, timestep], current); outputs.append(output)
                return torch.stack(outputs, dim=1), current

            def forward(self, values, state: Mamba1State | None = None, *, return_state: bool = False):
                output, next_state = self.scan(values, state)
                return (output, next_state) if return_state else output

            def load_official_state_dict(self, state_dict: Mapping[str, Any]) -> None:
                if set(state_dict) != set(self.state_dict()):
                    raise ValueError("official Mamba weight set differs from the transparent block")
                self.load_state_dict(dict(state_dict), strict=True)

        return Module(config)


def compare_tensors(left: Any, right: Any, *, target: float = 1.0e-6,
                    hard_absolute: float = 1.0e-5, relative: float = 1.0e-4) -> dict[str, Any]:
    torch = _torch(); a, b = torch.as_tensor(left), torch.as_tensor(right)
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        return {"passed": False, "reason": "shape or finiteness mismatch"}
    error = torch.abs(a - b); maximum = float(error.max()) if error.numel() else 0.0
    denominator = torch.maximum(torch.abs(a), torch.abs(b)).clamp_min(torch.finfo(a.dtype).tiny)
    maximum_relative = float((error / denominator).max()) if error.numel() else 0.0
    return {"passed": maximum <= hard_absolute and (maximum <= target or maximum_relative <= relative),
            "maximum_absolute_error": maximum, "maximum_relative_error": maximum_relative,
            "target": target, "hard_absolute_limit": hard_absolute, "relative_limit": relative}

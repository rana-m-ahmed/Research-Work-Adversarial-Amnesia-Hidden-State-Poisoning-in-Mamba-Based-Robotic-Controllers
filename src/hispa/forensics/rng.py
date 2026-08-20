"""Capture and exact restoration of inference RNG and deterministic-runtime state."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import pickle
import platform
import random
import subprocess
from dataclasses import dataclass
from typing import Any

import numpy as np


def _pack(value: Any) -> str:
    return base64.b64encode(pickle.dumps(value, protocol=5)).decode("ascii")


def _unpack(value: str) -> Any:
    return pickle.loads(base64.b64decode(value.encode("ascii")))


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("ascii")).hexdigest()


@dataclass(frozen=True)
class RNGSnapshot:
    python_state: str
    numpy_global_state: str
    torch_cpu_state: str | None
    torch_cuda_states: tuple[str, ...]
    deterministic_algorithms: bool | None
    deterministic_debug_mode: int | None
    cudnn_benchmark: bool | None
    cudnn_deterministic: bool | None
    cublas_workspace_config: str | None

    @classmethod
    def capture(cls) -> "RNGSnapshot":
        torch_cpu: str | None = None
        cuda: tuple[str, ...] = ()
        deterministic: bool | None = None
        debug: int | None = None
        benchmark: bool | None = None
        cudnn: bool | None = None
        try:
            import torch

            torch_cpu = _pack(torch.get_rng_state().cpu().numpy())
            if torch.cuda.is_available():
                cuda = tuple(_pack(state.cpu().numpy()) for state in torch.cuda.get_rng_state_all())
            deterministic = bool(torch.are_deterministic_algorithms_enabled())
            debug = int(torch.get_deterministic_debug_mode())
            benchmark = bool(torch.backends.cudnn.benchmark)
            cudnn = bool(torch.backends.cudnn.deterministic)
        except ImportError:
            pass
        return cls(
            python_state=_pack(random.getstate()),
            numpy_global_state=_pack(np.random.get_state()),
            torch_cpu_state=torch_cpu,
            torch_cuda_states=cuda,
            deterministic_algorithms=deterministic,
            deterministic_debug_mode=debug,
            cudnn_benchmark=benchmark,
            cudnn_deterministic=cudnn,
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        )

    def restore(self) -> None:
        random.setstate(_unpack(self.python_state))
        np.random.set_state(_unpack(self.numpy_global_state))
        if self.torch_cpu_state is not None:
            try:
                import torch
            except ImportError as error:
                raise RuntimeError("Torch RNG state cannot be restored because torch is unavailable") from error
            torch.set_rng_state(torch.as_tensor(_unpack(self.torch_cpu_state), dtype=torch.uint8))
            if self.torch_cuda_states:
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA RNG state cannot be restored because CUDA is unavailable")
                states = [torch.as_tensor(_unpack(value), dtype=torch.uint8, device="cpu") for value in self.torch_cuda_states]
                torch.cuda.set_rng_state_all(states)
            if self.deterministic_algorithms is not None:
                torch.use_deterministic_algorithms(self.deterministic_algorithms)
            if self.deterministic_debug_mode is not None:
                torch.set_deterministic_debug_mode(self.deterministic_debug_mode)
            if self.cudnn_benchmark is not None:
                torch.backends.cudnn.benchmark = self.cudnn_benchmark
            if self.cudnn_deterministic is not None:
                torch.backends.cudnn.deterministic = self.cudnn_deterministic
        if self.cublas_workspace_config is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = self.cublas_workspace_config

    def hashes(self) -> dict[str, Any]:
        return {
            "python_rng_hash": _hash(self.python_state),
            "numpy_global_rng_hash": _hash(self.numpy_global_state),
            "torch_cpu_rng_hash": _hash(self.torch_cpu_state) if self.torch_cpu_state else None,
            "torch_cuda_rng_hashes": [_hash(value) for value in self.torch_cuda_states],
        }

    def as_serializable(self, include_states: bool = False) -> dict[str, Any]:
        result = self.hashes() | {
            "torch_deterministic_algorithms": self.deterministic_algorithms,
            "deterministic_debug_mode": self.deterministic_debug_mode,
            "cudnn_benchmark": self.cudnn_benchmark,
            "cudnn_deterministic": self.cudnn_deterministic,
            "cublas_workspace_config": self.cublas_workspace_config,
        }
        if include_states:
            result["restorable_states"] = {
                "python": self.python_state,
                "numpy_global": self.numpy_global_state,
                "torch_cpu": self.torch_cpu_state,
                "torch_cuda": list(self.torch_cuda_states),
            }
        return result


def generator_state(generator: np.random.Generator) -> dict[str, Any]:
    payload = json.dumps(generator.bit_generator.state, sort_keys=True, separators=(",", ":"))
    return {"bit_generator": generator.bit_generator.__class__.__name__, "state_hash": hashlib.sha256(payload.encode()).hexdigest()}


def runtime_determinism_identity() -> dict[str, Any]:
    result: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch

        result.update({
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cuda_available": torch.cuda.is_available(),
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "gpu_models": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available() else [],
        })
        if torch.cuda.is_available():
            try:
                query = subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
                    text=True, capture_output=True, timeout=10,
                )
                result["gpu_driver_inventory"] = query.stdout.strip().splitlines() if query.returncode == 0 else []
            except (OSError, subprocess.SubprocessError):
                result["gpu_driver_inventory"] = []
            result["active_gpu_index"] = torch.cuda.current_device()
    except ImportError:
        result["torch"] = "UNAVAILABLE"
    return result

"""Dataset identity and HDF5 metadata inspection; never a synthetic fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from hispa.artifacts.records import sha256_file


def inspect_hdf5(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"candidate dataset does not exist: {path}")
    try:
        import h5py  # type: ignore
    except ImportError as error:
        raise RuntimeError("h5py is required for HDF5 inspection; install requirements/kaggle.in") from error
    datasets: dict[str, dict[str, Any]] = {}
    with h5py.File(path, "r") as handle:
        def visit(name: str, node: Any) -> None:
            if isinstance(node, h5py.Dataset):
                datasets[name] = {"shape": list(node.shape), "dtype": str(node.dtype)}
        handle.visititems(visit)
        attributes = {key: str(value) for key, value in handle.attrs.items()}
    trajectories = sorted({name.split("/")[1] for name in datasets if name.startswith("data/") and len(name.split("/")) > 2})
    return {"path": str(path), "sha256": sha256_file(path), "attributes": attributes,
            "datasets": datasets, "trajectory_ids": trajectories, "trajectory_count": len(trajectories)}

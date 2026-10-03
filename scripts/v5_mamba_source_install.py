"""Fail-closed installation of the exact official Mamba source used by V5 G1."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from hispa.runtime.v5_build import build_environment, run_logged

PINNED_MAMBA_COMMIT = "a07faffa36a7b89e754b5de972418475bcdd77b6"
_REQUIRED_MODULES = {
    "torch": "torch",
    "packaging": "packaging",
    "wheel": "wheel",
    "ninja": "ninja",
    "einops": "einops",
    "triton": "triton",
    "transformers": "transformers",
}


class MambaInstallError(RuntimeError):
    pass


def _git(source: Path, *args: str) -> str:
    result = subprocess.run(["git", *args], cwd=source, text=True, capture_output=True)
    if result.returncode:
        raise MambaInstallError((result.stderr or result.stdout).strip())
    return result.stdout.strip()


def _module_inventory() -> dict[str, str]:
    missing = [module for module in _REQUIRED_MODULES if importlib.util.find_spec(module) is None]
    if missing:
        raise MambaInstallError(
            "accepted runtime is missing pinned-Mamba build/import prerequisites: "
            + ", ".join(sorted(missing))
        )
    inventory: dict[str, str] = {}
    for module, distribution in _REQUIRED_MODULES.items():
        try:
            inventory[module] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError as error:
            raise MambaInstallError(f"distribution metadata is missing for {module}") from error
    return inventory


def _nvcc() -> dict[str, Any]:
    executable = shutil.which("nvcc")
    if executable is None:
        raise MambaInstallError(
            "forced pinned-Mamba source build requires nvcc in the accepted Kaggle image"
        )
    result = subprocess.run([executable, "-V"], text=True, capture_output=True)
    if result.returncode:
        raise MambaInstallError("nvcc version query failed")
    text = result.stdout or result.stderr
    match = re.search(r"release\s+(\d+)\.(\d+)", text)
    if match is None:
        raise MambaInstallError("nvcc version output is unrecognized")
    major, minor = int(match.group(1)), int(match.group(2))
    if (major, minor) < (11, 6):
        raise MambaInstallError("pinned Mamba requires CUDA toolkit 11.6 or newer")
    return {
        "path": executable,
        "version": f"{major}.{minor}",
        "version_output": text.strip(),
    }


def install_pinned_mamba(source: Path) -> dict[str, Any]:
    source = source.resolve(strict=True)
    if _git(source, "rev-parse", "HEAD") != PINNED_MAMBA_COMMIT:
        raise MambaInstallError("Mamba source is not the exact pinned commit")
    if _git(source, "status", "--porcelain=v1", "--untracked-files=all"):
        raise MambaInstallError("Mamba source tree is dirty before installation")
    before_tree = _git(source, "rev-parse", "HEAD^{tree}")
    dependencies = _module_inventory()
    nvcc = _nvcc()
    diagnostics = source.parent / 'hispa-v5-mamba-build-logs'
    diagnostics.mkdir(parents=True, exist_ok=True)
    environment, toolchain = build_environment(Path(sys.executable), diagnostics, cuda=True)
    (diagnostics/('toolchain-'+uuid.uuid4().hex+'.json')).write_text(json.dumps(toolchain,indent=2)+'\n',encoding='utf-8')
    environment["MAMBA_FORCE_BUILD"] = "TRUE"
    environment["MAX_JOBS"] = "2"
    command = [
        sys.executable, "-m", "pip", "install",
        "--verbose", "--disable-pip-version-check",
        "--no-deps", "--no-build-isolation", "-e", str(source),
    ]
    # Full diagnostics live outside both Git trees; certification schema stays exact.
    completed = run_logged(diagnostics, 'mamba-source', command, environment)
    result = {
        "schema_version": "hispa-v5-mamba-source-install/v1",
        "scientific_evidence": False,
        "official_commit": PINNED_MAMBA_COMMIT,
        "source_tree": before_tree,
        "dependency_versions": dependencies,
        "nvcc": nvcc,
        "pip_returncode": completed.returncode,
    }
    if completed.returncode:
        result["decision"] = "INVALID_MAMBA_BUILD"
        result["stdout_tail"] = completed.stdout[-2000:]
        result["stderr_tail"] = completed.stderr[-4000:]
        return result
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, pathlib, mamba_ssm, selective_scan_cuda;"
                "print(json.dumps({"
                "'mamba_version':mamba_ssm.__version__,"
                "'mamba_file':str(pathlib.Path(mamba_ssm.__file__).resolve()),"
                "'selective_scan_cuda_file':str(pathlib.Path(selective_scan_cuda.__file__).resolve())"
                "},sort_keys=True))"
            ),
        ],
        text=True,
        capture_output=True,
    )
    if probe.returncode:
        result["decision"] = "INVALID_MAMBA_IMPORT"
        result["probe_stderr_tail"] = probe.stderr[-4000:]
        return result
    try:
        import_probe = json.loads(probe.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as error:
        raise MambaInstallError("Mamba import probe emitted malformed output") from error
    expected_package = (source / "mamba_ssm").resolve()
    imported = Path(import_probe["mamba_file"]).resolve()
    if expected_package != imported.parent and expected_package not in imported.parents:
        raise MambaInstallError("installed mamba_ssm does not import from the pinned source tree")
    if import_probe.get("mamba_version") != "1.2.2":
        raise MambaInstallError("pinned Mamba import reports the wrong package version")
    if _git(source, "rev-parse", "HEAD^{tree}") != before_tree:
        raise MambaInstallError("Mamba tracked source tree changed during installation")
    if _git(source, "status", "--porcelain=v1", "--untracked-files=all"):
        raise MambaInstallError("Mamba source tree became dirty during installation")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    return result | {
        "decision": "MAMBA_BUILD_IMPORT_PASS",
        "import_probe": import_probe,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = install_pinned_mamba(args.source)
    except Exception as error:
        result = {
            "schema_version": "hispa-v5-mamba-source-install/v1",
            "decision": "INVALID_MAMBA_BUILD",
            "scientific_evidence": False,
            "error_type": type(error).__name__,
            "error": str(error),
        }
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        if args.output.exists():
            raise FileExistsError("refusing to overwrite Mamba install result")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print("HISPA_MAMBA_INSTALL_JSON=" + json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result.get("decision") == "MAMBA_BUILD_IMPORT_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

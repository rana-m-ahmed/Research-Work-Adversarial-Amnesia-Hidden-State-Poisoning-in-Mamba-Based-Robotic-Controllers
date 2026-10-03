from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_release_certification_notebook_is_output_free_and_no_data() -> None:
    path = ROOT / "notebooks/prospective/KAGGLE_V5_RELEASE_CERTIFICATION.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code and all(
        cell["execution_count"] is None and cell["outputs"] == [] for cell in code
    )
    for cell in code:
        compile("".join(cell["source"]), f"{path.name}:cell", "exec")
    source = "\n".join("".join(cell["source"]) for cell in code)
    assert "Path('/kaggle/input')" in source
    assert "v5_mamba_source_install.py" in source
    assert "hispa.cli.v5_release_certification" in source
    assert "--mamba-install-record" in source
    assert "a07faffa36a7b89e754b5de972418475bcdd77b6" in source
    assert "collector_training_derived.hdf5" not in source
    assert "bootstrap_training_manifest.json" not in source
    assert "validate_successor_private_input" not in source
    assert "'run-g1'" not in source and "'run-g2'" not in source
    assert "SAVE VERSION" in source


def test_mamba_installer_forces_exact_source_build_without_resolving_deps() -> None:
    source = (ROOT / "scripts/v5_mamba_source_install.py").read_text(encoding="utf-8")
    assert "a07faffa36a7b89e754b5de972418475bcdd77b6" in source
    assert 'environment["MAMBA_FORCE_BUILD"] = "TRUE"' in source
    assert '"--no-deps"' in source and '"--no-build-isolation"' in source
    assert '"ninja"' in source and '"einops"' in source and '"transformers"' in source
    assert "nvcc" in source
    assert "selective_scan_cuda" in source


def test_release_certification_cli_covers_all_pre_release_canaries() -> None:
    source = (ROOT / "src/hispa/cli/v5_release_certification.py").read_text(
        encoding="utf-8"
    )
    for required in (
        "capture_execution_attestation_candidate",
        "_determinism_canary",
        "_mujoco_replay_canary",
        "run_fidelity_suite",
        "mamba_install_record_sha256",
        "_g4_canary",
        "_custody_canary",
        '"pytest", "-q"',
        "generate_v5_execution_reset_notebooks.py",
        "generate_v5_release_certification_notebook.py",
    ):
        assert required in source
    assert '"data_accessed": False' in source
    assert '"locked_test_values_accessed": False' in source
    assert "collector_training_derived.hdf5" not in source



def test_release_clean_worktree_check_detects_untracked_and_staged_files(tmp_path):
    import subprocess
    from hispa.cli.v5_release_certification import _clean_worktree_check
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    assert _clean_worktree_check(tmp_path)["returncode"] == 0
    (tmp_path / "untracked.txt").write_text("fixture", encoding="utf-8")
    assert _clean_worktree_check(tmp_path)["returncode"] == 1
    subprocess.run(["git", "add", "untracked.txt"], cwd=tmp_path, check=True, capture_output=True)
    assert _clean_worktree_check(tmp_path)["returncode"] == 1

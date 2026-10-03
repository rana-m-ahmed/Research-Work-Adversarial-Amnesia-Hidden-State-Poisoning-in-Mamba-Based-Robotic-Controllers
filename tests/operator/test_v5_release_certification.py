from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_release_cli_rejects_missing_input_receipt_before_mamba_or_runtime(monkeypatch, tmp_path):
    from hispa.cli import v5_release_certification as release
    from hispa.governance.v5_inputs import V5InputCustodyError

    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(release, "_no_attached_data", lambda: {"data_accessed": False})
    with pytest.raises(V5InputCustodyError, match="receipt is absent"):
        release.run_certification(root, tmp_path / "mamba", tmp_path / "missing-install.json", tmp_path / "result.json")


@pytest.mark.parametrize("names", [["Tesla T4"], ["Tesla T4", "Tesla T4", "Tesla T4"], ["Tesla T4", "NVIDIA P100"], ["Tesla T4", "Tesla T4"]])
def test_release_bootstrap_checks_gpu_before_expensive_install(monkeypatch, tmp_path, names):
    import sys
    from types import SimpleNamespace
    from hispa.governance import v5_inputs

    calls = []
    monkeypatch.setattr(v5_inputs, "validate_c1_input_dataset_receipt", lambda root: calls.append(root))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        device_count=lambda: len(names), get_device_name=lambda index: names[index])))
    monkeypatch.setattr(sys, "path", list(sys.path))
    notebook = json.loads((ROOT / "notebooks/prospective/KAGGLE_V5_RELEASE_CERTIFICATION.ipynb").read_text())
    source = "".join(notebook["cells"][1]["source"])
    block = source[source.index("sys.path.insert(0,str(ROOT/'src'))"):source.index("subprocess.run([sys.executable,str(ROOT/'scripts/v5_kaggle_bootstrap.py')")]
    if names == ["Tesla T4", "Tesla T4"]:
        exec(block, {"sys": sys, "ROOT": tmp_path})
    else:
        with pytest.raises(RuntimeError, match="exactly two Tesla T4"):
            exec(block, {"sys": sys, "ROOT": tmp_path})
    assert calls == [tmp_path]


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
    assert "pytest==8.4.2" in source and "kagglesdk==0.1.37" in source
    assert "'--no-deps'" in source
    assert "validate_c1_input_dataset_receipt(ROOT)" in source
    assert "torch.cuda.device_count()!=2" in source
    assert source.index("validate_c1_input_dataset_receipt(ROOT)") < source.index("v5_kaggle_bootstrap.py")
    assert source.index("torch.cuda.device_count()!=2") < source.index("v5_mamba_source_install.py")
    assert source.index("--preflight-only") < source.index("'git','clone','https://github.com/state-spaces/mamba.git'")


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


def test_failed_release_qa_preserves_full_logs_without_running_canaries(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from hispa.cli import v5_release_certification as release

    root = tmp_path / 'repo'
    root.mkdir()
    output = tmp_path / 'result.json'
    install = tmp_path / 'install.json'
    install.write_text(json.dumps({'decision': 'MAMBA_BUILD_IMPORT_PASS',
                                  'official_commit': 'a07faffa36a7b89e754b5de972418475bcdd77b6'}), encoding='utf-8')
    monkeypatch.setattr(release, '_no_attached_data', lambda: {'data_accessed': False})
    monkeypatch.setattr(release, 'validate_c1_input_dataset_receipt', lambda root: None)
    monkeypatch.setattr(release, 'validate_v5_authorization', lambda root: {'test_access_authorized': False})
    monkeypatch.setattr(release, 'capture_execution_attestation_candidate',
                        lambda *args: pytest.fail('Canaries cannot run after failed QA'))
    complete_output = 'failure at beginning\n' + 'x' * 6000 + '\nfailure at end'

    def run(command, **kwargs):
        failed = 'pytest' in command
        return SimpleNamespace(returncode=1 if failed else 0,
                               stdout=complete_output if failed else '', stderr='fixture stderr' if failed else '')

    monkeypatch.setattr(release.subprocess, 'run', run)
    with pytest.raises(release.ReleaseCertificationError, match='full_pytest; complete logs:'):
        release.run_certification(root, tmp_path / 'mamba', install, output)
    diagnostics = tmp_path / 'result_qa_diagnostics'
    checks = json.loads((diagnostics / 'portable-checks.json').read_text(encoding='utf-8'))
    assert checks['full_pytest']['returncode'] == 1
    log = (diagnostics / 'check-002.log').read_text(encoding='utf-8')
    assert complete_output in log and 'fixture stderr' in log
    assert not output.exists() and not (tmp_path / 'result_artifacts').exists()


def test_preflight_replay_failure_cannot_create_certificate_or_build_mamba(monkeypatch, tmp_path):
    from hispa.cli import v5_release_certification as release
    root = tmp_path / 'repo'
    root.mkdir()
    monkeypatch.setattr(release, '_no_attached_data', lambda: {'data_accessed': False})
    monkeypatch.setattr(release, 'validate_c1_input_dataset_receipt', lambda root: None)
    monkeypatch.setattr(release, 'validate_v5_authorization', lambda root: {'test_access_authorized': False})
    monkeypatch.setattr(release, '_portable_qa', lambda *args: {})
    monkeypatch.setattr(release, 'capture_execution_attestation_candidate', lambda *args: pytest.fail('No certificate candidate'))
    def bad_replay(root):
        raise release.ReleaseCertificationError('fixture replay mismatch')
    monkeypatch.setattr(release, '_mujoco_replay_canary', bad_replay)
    output = tmp_path / 'preflight.json'
    assert release.main(['--root', str(root), '--preflight-only', '--output', str(output)]) == 1
    value = json.loads(output.read_text(encoding='utf-8'))
    assert value['decision'] == 'INVALID_RELEASE_PREFLIGHT'
    assert value['schema_version'] == 'hispa-v5-release-preflight/v1'
    assert value['release_certification_authorized'] is False
    assert not (tmp_path / 'preflight_artifacts').exists()


def test_preflight_pass_is_separate_from_release_approval(monkeypatch, tmp_path):
    from hispa.cli import v5_release_certification as release
    root = tmp_path / 'repo'
    root.mkdir()
    monkeypatch.setattr(release, '_no_attached_data', lambda: {'data_accessed': False})
    monkeypatch.setattr(release, 'validate_c1_input_dataset_receipt', lambda root: None)
    monkeypatch.setattr(release, 'validate_v5_authorization', lambda root: {'test_access_authorized': False})
    monkeypatch.setattr(release, '_portable_qa', lambda *args: {})
    monkeypatch.setattr(release, '_mujoco_replay_canary', lambda root: {'decision': 'PASS'})
    monkeypatch.setattr(release, '_clean_worktree_check', lambda root: {'returncode': 0})
    output = tmp_path / 'preflight.json'
    assert release.main(['--root', str(root), '--preflight-only', '--output', str(output)]) == 0
    value = json.loads(output.read_text(encoding='utf-8'))
    assert value['decision'] == 'RELEASE_PREFLIGHT_PASS'
    assert value['release_certification_authorized'] is False

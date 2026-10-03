from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hispa.runtime.v5_image import require_v5_python

ROOT = Path(__file__).resolve().parents[2]
SCIENTIFIC_NOTEBOOKS = (
    'RELEASE_CERTIFICATION', 'RUNTIME_BASELINE', 'COLLECTOR_TRAINING',
    'COLLECTOR_QUALIFICATION', 'DATASET_COLLECTION', 'D1_PHASE1', 'G0A_PARITY',
    'G0B_REFERENCE', 'G1_MAMBA_FIDELITY', 'G2_MAMBA_COMPETENCE', 'G3_HISTORY', 'G4_ATTACK',
)


@pytest.mark.parametrize('minor', [11, 12, 13, 14])
def test_python_image_guard_rejects_other_interpreters(monkeypatch, minor):
    monkeypatch.setattr(sys, 'version_info', (3, minor, 0))
    if minor == 12:
        require_v5_python()
    else:
        with pytest.raises(RuntimeError, match='Python 3.12 Kaggle image'):
            require_v5_python()


@pytest.mark.parametrize('name', SCIENTIFIC_NOTEBOOKS)
def test_every_scientific_notebook_stops_on_python_313_before_secrets_or_clone(monkeypatch, name):
    notebook = json.loads((ROOT / 'notebooks/prospective' / ('KAGGLE_V5_' + name + '.ipynb')).read_text())
    source = ''.join(next(cell for cell in notebook['cells'] if cell['cell_type'] == 'code')['source'])
    monkeypatch.setattr(sys, 'version_info', (3, 13, 0))
    monkeypatch.setattr(sys, 'version', '3.13.0')
    with pytest.raises(RuntimeError, match='detected 3.13.0'):
        exec(compile(source, name, 'exec'), {})


def test_direct_bootstrap_rejects_python_313_without_invoking_pip(monkeypatch):
    script = runpy.run_path(str(ROOT / 'scripts/v5_kaggle_bootstrap.py'))
    calls = []
    monkeypatch.setattr(script['subprocess'], 'run', lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setattr(sys, 'version_info', (3, 13, 0))
    with pytest.raises(RuntimeError, match='Python 3.12 Kaggle image'):
        script['run'](ROOT)
    assert calls == []


def test_bootstrap_preserves_full_package_error_and_never_overwrites_logs(monkeypatch, tmp_path):
    script = runpy.run_path(str(ROOT / 'scripts/v5_kaggle_bootstrap.py'))
    root = tmp_path / 'repo'
    root.mkdir()
    output = 'Collecting numba==0.60.0\n' + ('x' * 13000)
    error = 'Cannot install on Python version 3.13; only versions <3.13 are supported.'
    from hispa.runtime import v5_build
    import os
    monkeypatch.setattr(v5_build, 'build_environment', lambda *args, **kwargs: (dict(os.environ), {}))
    command = [sys.executable, '-c', f'import sys;print({output!r});print({error!r},file=sys.stderr);sys.exit(1)']
    for _ in range(2):
        with pytest.raises(RuntimeError, match='only versions <3.13'):
            script['_run'](root, command, 'robotics-install')
    logs = list((tmp_path / 'hispa-v5-bootstrap-logs').glob('*.log'))
    assert len(logs) == 2
    assert all(output in log.read_text() and error in log.read_text() for log in logs)
    assert not list(root.rglob('*.log'))


def test_storage_and_custody_notebooks_do_not_require_scientific_python():
    for name in ('STORAGE_CANARY', 'CUSTODY_COMPLETION'):
        source = (ROOT / 'notebooks/prospective' / ('KAGGLE_V5_' + name + '.ipynb')).read_text()
        assert 'require_v5_python' not in source


@pytest.mark.parametrize('torch_version,cuda,names', [
    ('2.10.0+cu128', '12.8', ['Tesla T4', 'Tesla T4']),
    ('2.11.0+cu128', '12.8', ['Tesla T4', 'Tesla T4']),
    ('2.10.0+cpu', None, []),
    ('2.10.0+cu128', '12.8', ['Tesla T4']),
])
def test_base_image_preflight_detects_torch_cuda_and_gpu_drift(monkeypatch, torch_version, cuda, names):
    script = runpy.run_path(str(ROOT / 'scripts/v5_kaggle_bootstrap.py'))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        __version__=torch_version, version=SimpleNamespace(cuda=cuda),
        cuda=SimpleNamespace(device_count=lambda: len(names), get_device_name=lambda index: names[index])))
    if torch_version == '2.10.0+cu128' and len(names) == 2:
        script['_validate_base_image'](ROOT)
    else:
        with pytest.raises(RuntimeError, match='reviewed runtime|two Tesla T4'):
            script['_validate_base_image'](ROOT)

"""Provision an isolated, checksum-pinned V5 interpreter on current Kaggle images.

No host interpreter, CUDA driver, scientific lock or authorization is changed.
The managed executable payload must pass release certification and fresh C0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

PYTHON_URL = 'https://github.com/astral-sh/python-build-standalone/releases/download/20260320/cpython-3.12.13%2B20260320-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz'
PYTHON_SHA256 = 'bdabcacc426ab3f04dc65ff26dffb4abaddd16ae8797f8aa50479de0c566245e'
DEFAULT_HOME = Path('/kaggle/working/hispa-v5-managed')


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def clean_environment() -> dict[str, str]:
    env = dict(os.environ)
    for name in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'GITHUB_TOKEN', 'KAGGLE_API_TOKEN'):
        env.pop(name, None)
    env.update(PYTHONNOUSERSITE='1', PIP_NO_CACHE_DIR='1', PIP_DISABLE_PIP_VERSION_CHECK='1')
    return env


def command(home: Path, name: str, args: list[str]) -> None:
    print('MANAGED_SETUP_STEP=' + name, flush=True)
    logs = home / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / (name + '.log')
    if path.exists():
        raise RuntimeError('Refusing to overwrite setup log; use a fresh session: ' + str(path))
    # Logs are written while pip/builds run, including when a process is interrupted.
    env = clean_environment()
    env['PATH'] = str(home / 'env/bin') + os.pathsep + env.get('PATH', '')
    with path.open('w', encoding='utf-8') as output:
        result = subprocess.run(args, env=env, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(name + ' failed; preserve ' + str(path) + '\n' + path.read_text(errors='replace')[-16000:])
    print('MANAGED_SETUP_LOG=' + str(path), flush=True)


def download_python(destination: Path) -> None:
    with urllib.request.urlopen(PYTHON_URL, timeout=120) as response, destination.open('xb') as output:
        shutil.copyfileobj(response, output)
    if digest(destination) != PYTHON_SHA256:
        raise RuntimeError('Standalone Python checksum mismatch; interpreter was not extracted or executed.')


def hardware() -> None:
    result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True, capture_output=True)
    if result.returncode or [x.strip() for x in result.stdout.splitlines() if x.strip()] != ['Tesla T4', 'Tesla T4']:
        raise RuntimeError('Select exactly GPU T4 x2 in Kaggle before managed setup.')
    if shutil.which('nvcc') is None:
        raise RuntimeError('Kaggle CUDA compiler nvcc is absent; Mamba source certification cannot proceed.')


def prepare(root: Path, home: Path, mode: str = 'full') -> Path:
    root = root.resolve(strict=True)
    home = home.resolve()
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'AMD64'):
        raise RuntimeError('Managed Kaggle runtime requires Linux x86_64.')
    if home == root or root in home.parents:
        raise RuntimeError('Managed runtime must remain outside Git.')
    if home.exists():
        raise RuntimeError('Managed setup requires a fresh session; existing runtime is preserved: ' + str(home))
    if mode == 'full':
        hardware()
        if shutil.disk_usage(home.parent).free < 12 * 1024**3:
            raise RuntimeError('Managed CUDA runtime setup requires at least 12 GiB free working space.')
    home.mkdir(parents=True)
    archive = home / 'python.tar.gz'
    download_python(archive)
    with tarfile.open(archive) as source:
        source.extractall(home / 'interpreter', filter='data')
    interpreter = home / 'interpreter/python/bin/python3.12'
    command(home, 'create-venv', [str(interpreter), '-m', 'venv', str(home / 'env')])
    python = home / 'env/bin/python'
    command(home, 'verify-python', [str(python), '-c', "import sys; assert sys.version_info[:3]==(3,12,13); print(sys.version)"])
    if mode == 'interpreter-only':
        return python
    command(home, 'build-tools', [str(python), '-m', 'pip', 'install', 'pip==25.3', 'setuptools==80.9.0', 'wheel==0.48.0'])
    requirements = root / 'requirements/v5-managed.install.txt'
    constraints = root / 'requirements/v5-managed.constraints.txt'
    args = [str(python), '-m', 'pip', 'install', '--no-build-isolation', '--extra-index-url',
            'https://download.pytorch.org/whl/cu128', '--constraint', str(constraints), '--requirement', str(requirements)]
    if mode == 'resolve-only':
        command(home, 'dependency-plan', args + ['--dry-run', '--report', str(home / 'dependency-plan.json')])
        return python
    # Install heavy wheels separately so pip does not retain the entire CUDA
    # download set while simultaneously unpacking it (Kaggle working-space cap).
    for pin in requirements.read_text(encoding='utf-8').splitlines():
        if '==' in pin and pin.split('==')[0].startswith(('nvidia-', 'torch', 'triton')):
            name = pin.split('==')[0]
            command(home, 'wheel-' + name, [str(python), '-m', 'pip', 'install', '--no-deps',
                '--extra-index-url', 'https://download.pytorch.org/whl/cu128',
                '--constraint', str(constraints), pin,
                '--report', str(home / ('wheel-' + name + '.json'))])
    command(home, 'dependencies', args + ['--report', str(home / 'dependency-plan.json')])
    command(home, 'project', [str(python), '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', '-e', str(root)])
    command(home, 'dependency-check', [str(python), '-m', 'pip', 'check'])
    command(home, 'robotics-imports', [str(python), '-c', 'import h5py, mujoco, numba, robosuite, robomimic, torch; from transformers.generation import GreedySearchDecoderOnlyOutput, SampleDecoderOnlyOutput, TextStreamer; assert torch.__version__=="2.10.0+cu128"; assert torch.version.cuda=="12.8"; print("MANAGED_IMPORTS_PASS")'])
    if mode == 'install-only':
        return python
    command(home, 'mamba-import-prerequisites', [str(python), '-c',
        'from transformers.generation import GreedySearchDecoderOnlyOutput, SampleDecoderOnlyOutput, TextStreamer; import ninja, einops, torch; assert torch.__version__=="2.10.0+cu128"; assert torch.version.cuda=="12.8"; assert torch.cuda.device_count()==2; assert all(torch.cuda.get_device_name(i)=="Tesla T4" for i in range(2)); print("MANAGED_PREREQUISITES_PASS")'])
    record = {'schema_version': 'hispa-v5-managed-runtime/v1', 'decision': 'MANAGED_RUNTIME_PREPARED',
              'scientific_evidence': False, 'python_archive_sha256': PYTHON_SHA256,
              'constraints_sha256': digest(constraints), 'requirements_sha256': digest(requirements),
              'python': str(python), 'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()}
    (home / 'prepared.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return python


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--home', type=Path, default=DEFAULT_HOME)
    parser.add_argument('--mode', choices=('full', 'interpreter-only', 'resolve-only', 'install-only'), default='full')
    args = parser.parse_args()
    try:
        python = prepare(args.root, args.home, args.mode)
        print('MANAGED_PYTHON=' + str(python))
        return 0
    except Exception as error:
        print('HISPA_MANAGED_SETUP_JSON=' + json.dumps({'decision': 'INVALID_MANAGED_SETUP',
            'scientific_evidence': False, 'error_type': type(error).__name__, 'error': str(error),
            'preserved_runtime_root': str(args.home)}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

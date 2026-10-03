"""Execute a tracked notebook in one managed process; secrets arrive via stdin only."""
from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path

STAGES = ('RELEASE_CERTIFICATION', 'RUNTIME_BASELINE', 'COLLECTOR_TRAINING',
          'COLLECTOR_QUALIFICATION', 'DATASET_COLLECTION', 'D1_PHASE1', 'G0A_PARITY',
          'G0B_REFERENCE', 'G1_MAMBA_FIDELITY', 'G2_MAMBA_COMPETENCE', 'G3_HISTORY', 'G4_ATTACK')


def execute(root: Path, stage: str, secrets: dict[str, str]) -> None:
    if stage not in STAGES:
        raise ValueError('Unknown managed stage')
    if sys.version_info[:3] != (3, 12, 13):
        raise RuntimeError('Managed worker requires the checksum-pinned Python 3.12.13 interpreter')
    allowed = {'GITHUB_TOKEN'} | ({'KAGGLE_API_TOKEN', 'HISPA_KAGGLE_OWNER'} if stage == 'RUNTIME_BASELINE' else set())
    if set(secrets) != allowed or not all(isinstance(v, str) and v for v in secrets.values()):
        raise ValueError('Managed worker received an incorrect secret set')
    module = types.ModuleType('kaggle_secrets')
    class UserSecretsClient:
        def get_secret(self, name):
            if name not in allowed:
                raise ValueError('Secret is not allowed for this stage')
            return secrets[name]
    module.UserSecretsClient = UserSecretsClient
    sys.modules['kaggle_secrets'] = module
    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get('PATH', '')
    os.environ['HISPA_V5_MANAGED'] = '1'
    sys.path.insert(0, str(root / 'src'))
    os.environ['PYTHONPATH'] = str(root / 'src')
    from IPython import display as display_module
    def display(*objects, **kwargs):
        for obj in objects:
            if isinstance(obj, display_module.FileLink):
                value = {'type': 'file', 'path': obj.path}
            elif isinstance(obj, display_module.HTML):
                value = {'type': 'html', 'data': obj.data}
            else:
                print(str(obj), flush=True)
                continue
            print('HISPA_MANAGED_DISPLAY=' + json.dumps(value), flush=True)
    display_module.display = display
    path = root / 'notebooks/prospective' / ('KAGGLE_V5_' + stage + '.ipynb')
    notebook = json.loads(path.read_text(encoding='utf-8'))
    namespace = {'__name__': '__main__'}
    try:
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                print('MANAGED_CELL_START=' + str(index), flush=True)
                exec(compile(''.join(cell['source']), str(path) + ':cell-' + str(index), 'exec'), namespace)
    finally:
        secrets.clear()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    sys.path.insert(0, str(root/'src'))
    from hispa.runtime.v5_build import build_environment
    home = Path(sys.prefix).parent
    marker = json.loads((home/'prepared.json').read_text(encoding='utf-8'))
    if marker.get('decision')!='MANAGED_RUNTIME_PREPARED' or (home/'recovery-001.json').exists():
        raise RuntimeError('A setup-only recovery cannot execute a stage; use fresh release certification')
    env, record = build_environment(Path(sys.executable), home, cuda=True)
    os.environ.update(env)
    secrets = json.loads(sys.stdin.readline())
    execute(root, args.stage, secrets)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

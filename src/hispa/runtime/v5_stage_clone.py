"""Reuse only the clean clone prepared by a fresh managed launcher."""
from pathlib import Path


def reuse_managed_stage_clone(root: Path) -> bool:
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    if not root.exists():
        return False
    if os.environ.get('HISPA_V5_MANAGED') != '1':
        raise RuntimeError('Stage requires a fresh session; existing native clone is preserved.')
    if not (root / '.git').is_dir():
        raise RuntimeError('Managed stage clone is not a repository.')
    def git_value(*arguments):
        return subprocess.check_output(['git', *arguments], cwd=root, text=True).strip()
    if git_value('status', '--porcelain=v1', '--untracked-files=all'):
        raise RuntimeError('Managed stage clone is dirty; preserve outputs.')
    expected = 'https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git'
    if git_value('remote', 'get-url', 'origin') != expected or git_value('branch', '--show-current') != 'main':
        raise RuntimeError('Managed stage repository identity or branch differs.')
    home = Path(sys.prefix).parent
    record = json.loads((home / 'prepared.json').read_text(encoding='utf-8'))
    if (record.get('decision') != 'MANAGED_RUNTIME_PREPARED'
            or record.get('python') != sys.executable
            or record.get('source_commit') != git_value('rev-parse', 'HEAD')
            or list(home.glob('recovery-*.json'))):
        raise RuntimeError('Managed stage preparation is stale or recovery-only; preserve outputs.')
    return True

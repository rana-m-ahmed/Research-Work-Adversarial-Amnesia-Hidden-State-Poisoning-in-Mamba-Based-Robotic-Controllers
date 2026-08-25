"""Generate the output-free Kaggle notebook for v5 draft cohort intake."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks" / "prospective" / "KAGGLE_V5_DRAFT_COHORT_INTAKE.ipynb"
REPOSITORY_URL = "https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git"


def cell(source: str) -> dict[str, object]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [line + "\n" for line in source.splitlines()]}


def markdown(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.splitlines()]}


def main() -> None:
    bootstrap = f'''import base64, os, subprocess, sys
from pathlib import Path
from kaggle_secrets import UserSecretsClient

REPOSITORY_URL = {REPOSITORY_URL!r}
BRANCH = 'main'
ROOT = Path('/kaggle/working/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers')

def git(token, arguments):
    header = 'AUTHORIZATION: basic ' + base64.b64encode(f'x-access-token:{{token}}'.encode()).decode()
    try:
        result = subprocess.run(['git', '-c', f'http.extraHeader={{header}}', *arguments], text=True, capture_output=True)
        if result.returncode: raise RuntimeError((result.stderr or result.stdout).replace(header, '[REDACTED]')[-1500:])
        return result.stdout
    finally:
        del header

token = UserSecretsClient().get_secret('GITHUB_TOKEN')
if not token: raise RuntimeError('Enable the GITHUB_TOKEN Kaggle Secret with repository read access.')
try:
    if ROOT.exists():
        if not (ROOT / '.git').is_dir(): raise RuntimeError('Kaggle working path is not the expected repository clone')
        if subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True, capture_output=True, check=True).stdout.strip(): raise RuntimeError('existing clone is dirty; start a fresh session')
        origin = subprocess.run(['git', '-C', str(ROOT), 'remote', 'get-url', 'origin'], text=True, capture_output=True, check=True).stdout.strip()
        if origin.rstrip('/').removesuffix('.git') != REPOSITORY_URL.rstrip('/').removesuffix('.git'): raise RuntimeError('existing clone origin differs from the fixed repository')
        git(token, ['-C', str(ROOT), 'fetch', 'origin', BRANCH])
        git(token, ['-C', str(ROOT), 'checkout', BRANCH])
        git(token, ['-C', str(ROOT), 'merge', '--ff-only', f'origin/{{BRANCH}}'])
    else:
        git(token, ['clone', '--branch', BRANCH, REPOSITORY_URL, str(ROOT)])
finally:
    del token
subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '-e', f'{{ROOT}}[kaggle,dev]'], check=True)
os.chdir(ROOT); sys.path.insert(0, str(ROOT / 'src'))'''
    resolve = '''from hispa.artifacts.records import sha256_file
from hispa.cli.validate_repository import main as validate_repository
from hispa.collection.collector import resolve_collector_bundle

assert validate_repository() == 0
COLLECTOR_BUNDLE = resolve_collector_bundle(Path('/kaggle/input'))

def exact_file(name):
    matches = sorted(path for path in Path('/kaggle/input').rglob(name) if path.is_file() and not path.is_symlink())
    if len(matches) != 1: raise RuntimeError(f'expected exactly one {name} in attached private Kaggle Datasets, found {len(matches)}')
    return matches[0]

DERIVED = exact_file('collector_training_derived.hdf5')
MANIFEST = exact_file('bootstrap_training_manifest.json')
LEGACY = exact_file('low_dim.hdf5')
OUTPUT = Path('/kaggle/working/hispa-v5-draft-candidate-intake')
if OUTPUT.exists(): raise RuntimeError(f'refusing to overwrite a prior candidate intake: {OUTPUT}')
print('COLLECTOR_BUNDLE', COLLECTOR_BUNDLE)
print('DERIVED_SHA256', sha256_file(DERIVED))
print('LEGACY_SHA256', sha256_file(LEGACY))'''
    execute = '''import json
from hispa.cli.result import parse_cli_result

command = [sys.executable, '-m', 'hispa.cli.prospective_cohort', 'intake',
           '--collector-bundle', str(COLLECTOR_BUNDLE), '--derived-hdf5', str(DERIVED),
           '--bootstrap-manifest', str(MANIFEST), '--legacy-hdf5', str(LEGACY),
           '--output-directory', str(OUTPUT)]
completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
print(completed.stdout)
if completed.returncode != 0: raise RuntimeError(completed.stderr or completed.stdout)
result = parse_cli_result(completed.stdout)
if result['status'] != 'DRAFT_INTAKE_COMPLETE_UNAUTHORIZED' or result['scientific_evidence'] is not False:
    raise RuntimeError(result)
result'''
    finalize = '''from IPython.display import Markdown, display
payload = json.loads((OUTPUT / 'prospective_cohort_intake.json').read_text(encoding='utf-8'))
assert payload['historical_v4_substitution_prohibited'] is True
assert payload['eligible_for_historical_forensics'] is False
assert payload['eligible_for_v5_training'] is False
assert payload['eligible_for_v5_qualification'] is False
assert payload['collection_authorized'] is False and payload['g0_authorized'] is False
display(Markdown(
    f"### Draft intake retained\\n"
    f"Cohort ID: `{{payload['cohort_id']}}`  \\n"
    f"Saved metadata: `{{OUTPUT / 'prospective_cohort_intake.json'}}`\\n\\n"
    "Save this notebook version and retain its Output metadata. This is not evidence, approval, training, qualification, or authorization. Do not run historical F00--F05 with this new cohort."
))'''
    payload = {
        "cells": [
            markdown("# V5 draft prospective-cohort intake\n\nThis notebook preserves a new 01a cohort without treating it as historical v4 evidence. It has no Git delivery and cannot authorize activity."),
            cell(bootstrap), cell(resolve), cell(execute), cell(finalize),
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.12"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

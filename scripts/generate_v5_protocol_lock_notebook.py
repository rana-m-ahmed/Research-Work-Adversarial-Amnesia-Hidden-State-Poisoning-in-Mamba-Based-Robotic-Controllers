"""Generate the output-free, self-contained Kaggle v5 protocol-lock notebook."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks/prospective/KAGGLE_V5_PROTOCOL_LOCK.ipynb"
REPOSITORY_URL = (
    "https://github.com/rana-m-ahmed/"
    "Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git"
)
ROBOSUITE_COMMIT = "51cc01785bab80ffeed20da15e67d7dd4140e76a"
ROBOMIMIC_COMMIT = "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9"
F05_RUN_ID = "20260826T124813Z"


def code(source: str) -> dict[str, object]:
    return {
        "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


def markdown(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.splitlines()]}


def main() -> None:
    bootstrap = f'''import base64, os, subprocess, sys
from pathlib import Path
from kaggle_secrets import UserSecretsClient

REPOSITORY_URL = {REPOSITORY_URL!r}
BRANCH = 'main'
ROOT = Path('/kaggle/working/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers')
F05_RUN = ROOT / 'diagnostics/collector_forensics/runs/{F05_RUN_ID}'
RUNTIME_MANIFEST = ROOT / 'governance/v5/runtime_manifest.json'
LOCK_AUDIT = ROOT / 'governance/v5/protocol_lock_audit.json'

def git(secret, arguments):
    header = 'AUTHORIZATION: basic ' + base64.b64encode(f'x-access-token:{{secret}}'.encode()).decode()
    try:
        result = subprocess.run(['git', '-c', f'http.extraHeader={{header}}', *arguments], text=True, capture_output=True)
        if result.returncode: raise RuntimeError((result.stderr or result.stdout).replace(header, '[REDACTED]')[-1500:])
        return result.stdout.strip()
    finally:
        header = None

secret = UserSecretsClient().get_secret('GITHUB_TOKEN')
if not secret: raise RuntimeError('Enable the GITHUB_TOKEN Kaggle Secret with repository read/write access.')
try:
    if ROOT.exists():
        if not (ROOT / '.git').is_dir(): raise RuntimeError('Kaggle working path is not the expected repository clone')
        status = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True, capture_output=True, check=True).stdout.strip()
        if status: raise RuntimeError('existing clone is dirty; start a fresh Kaggle session')
        origin = subprocess.run(['git', '-C', str(ROOT), 'remote', 'get-url', 'origin'], text=True, capture_output=True, check=True).stdout.strip()
        if origin.rstrip('/').removesuffix('.git') != REPOSITORY_URL.rstrip('/').removesuffix('.git'): raise RuntimeError('existing clone origin differs from the fixed repository')
        git(secret, ['-C', str(ROOT), 'fetch', 'origin', BRANCH])
        git(secret, ['-C', str(ROOT), 'checkout', BRANCH])
        git(secret, ['-C', str(ROOT), 'merge', '--ff-only', f'origin/{{BRANCH}}'])
    else:
        git(secret, ['clone', '--branch', BRANCH, REPOSITORY_URL, str(ROOT)])
finally:
    secret = None

subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '-e', f'{{ROOT}}[kaggle,dev]'], check=True)
subprocess.run([
    sys.executable, '-m', 'pip', 'install', '--quiet', 'mujoco==3.2.3',
    'git+https://github.com/ARISE-Initiative/robosuite.git@{ROBOSUITE_COMMIT}',
    'git+https://github.com/ARISE-Initiative/robomimic.git@{ROBOMIMIC_COMMIT}',
], check=True)
os.chdir(ROOT); sys.path.insert(0, str(ROOT / 'src'))
import hispa
try:
    Path(hispa.__file__).resolve().relative_to((ROOT / 'src').resolve())
except ValueError as error:
    raise RuntimeError('hispa must import from the cloned repository source') from error
SOURCE_COMMIT = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, capture_output=True, check=True).stdout.strip()'''

    preflight = '''from hispa.cli.validate_repository import main as validate_repository
from hispa.governance.v5_protocol import load_authorization
from hispa.governance.v5_review import review_disposition

assert validate_repository() == 0
review = review_disposition(ROOT)
if review['decision'] != 'APPROVE_FOR_PROSPECTIVE_LOCK' or any(value != 'VERIFIED' for value in review['findings'].values()):
    raise RuntimeError('independent review is not an all-VERIFIED approval for prospective lock')
state = load_authorization(ROOT)
if state['protocol_locked'] or any(value is True for key, value in state.items() if key.endswith('_authorized')):
    raise RuntimeError('v5 state is not the required clean pre-lock state')
if not F05_RUN.is_dir(): raise RuntimeError(f'the reviewed F05 run is absent: {F05_RUN}')
print('PASS: reviewed F05 and independent approval verified; runtime capture is the only permitted action.')'''

    capture = '''from hispa.governance.v5_delivery import push_v5_governance
from hispa.governance.v5_protocol import capture_runtime_manifest, validate_runtime_manifest

if RUNTIME_MANIFEST.exists():
    tracked = subprocess.run(
        ['git', 'ls-files', '--error-unmatch', 'governance/v5/runtime_manifest.json'],
        cwd=ROOT, text=True, capture_output=True,
    )
    if tracked.returncode: raise RuntimeError('an uncommitted runtime manifest exists; start a fresh session')
    captured = validate_runtime_manifest(RUNTIME_MANIFEST)
    runtime_commit = SOURCE_COMMIT
    print('RESUME: using the already committed, hash-valid prospective runtime', runtime_commit)
else:
    captured = capture_runtime_manifest(RUNTIME_MANIFEST)
    if captured['decision'] != 'RUNTIME_CAPTURED' or captured['scientific_evidence'] is not False:
        raise RuntimeError('prospective runtime capture returned an invalid decision')
    secret = UserSecretsClient().get_secret('GITHUB_TOKEN')
    if not secret: raise RuntimeError('GITHUB_TOKEN disappeared before runtime-manifest delivery')
    os.environ['GITHUB_TOKEN'] = secret
    try:
        runtime_commit = push_v5_governance(ROOT, stage='runtime-capture', base_commit=SOURCE_COMMIT)
    finally:
        os.environ.pop('GITHUB_TOKEN', None); secret = None
    print('PASS: exact prospective runtime captured and committed', runtime_commit)'''

    lock = '''from hispa.governance.v5_protocol import audit_lock, authorize_transition, load_authorization, validate_v5_authorization

readiness = audit_lock(ROOT, F05_RUN, RUNTIME_MANIFEST)
if (readiness['decision'] != 'READY_FOR_PROSPECTIVE_LOCK'
        or readiness['prospective_collector_route'] != 'BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID'
        or readiness['authorizes_collection'] is not False
        or readiness['authorizes_training'] is not False):
    raise RuntimeError(f'prospective lock audit did not produce the reviewed route: {readiness}')
locked = authorize_transition(
    ROOT, 'protocol-lock', LOCK_AUDIT, f05_run=F05_RUN, runtime_manifest=RUNTIME_MANIFEST,
)
state = load_authorization(ROOT)
if (locked['decision'] != 'AUTHORIZED' or state['protocol_locked'] is not True
        or state['forensics_complete'] is not True or state['independent_review_approved'] is not True
        or any(value is True for key, value in state.items() if key.endswith('_authorized'))):
    raise RuntimeError('atomic protocol lock changed a downstream authorization')
validate_v5_authorization(ROOT)
if validate_repository() != 0: raise RuntimeError('repository validation failed before protocol-lock delivery')
secret = UserSecretsClient().get_secret('GITHUB_TOKEN')
if not secret: raise RuntimeError('GITHUB_TOKEN disappeared before protocol-lock delivery')
os.environ['GITHUB_TOKEN'] = secret
try:
    lock_commit = push_v5_governance(ROOT, stage='protocol-lock', base_commit=runtime_commit)
finally:
    os.environ.pop('GITHUB_TOKEN', None); secret = None
print('PASS: prospective v5 protocol locked; collector training and collection remain unauthorized', lock_commit)'''

    verify = '''from hispa.governance.v5_protocol import validate_v5_authorization

assert validate_repository() == 0
verified = validate_v5_authorization(ROOT)
if (verified['protocol_locked'] is not True
        or verified['collector_training_authorized'] is not False
        or verified['collector_qualification_authorized'] is not False
        or verified['collection_authorized'] is not False
        or verified['g0_authorized'] is not False
        or verified['training_authorized'] is not False
        or verified['test_access_authorized'] is not False):
    raise RuntimeError('post-push authorization verification failed closed')
from IPython.display import HTML, display
web = REPOSITORY_URL.removesuffix('.git')
display(HTML(
    f"<a href='{web}/commit/{runtime_commit}' target='_blank'>Verified runtime-capture commit</a><br>"
    f"<a href='{web}/commit/{lock_commit}' target='_blank'>Verified prospective protocol-lock commit</a><br>"
    f"<a href='{web}/blob/{lock_commit}/governance/v5/runtime_manifest.json' target='_blank'>Runtime manifest</a><br>"
    f"<a href='{web}/blob/{lock_commit}/governance/v5/protocol_lock_audit.json' target='_blank'>Protocol-lock audit</a><br>"
    f"<a href='{web}/blob/{lock_commit}/config/route_b/v5_authorization_state.json' target='_blank'>Authorization state</a>"
))
print('STOP: protocol lock only. Do not train until a separate collector-training authorization commit is audited.')'''

    payload = {
        "cells": [
            markdown(
                "# V5 prospective runtime capture and protocol lock\n\n"
                "Run in a fresh private Kaggle session with Internet and a **T4 x2 GPU**. No Dataset attachment is required. "
                "The notebook auto-pulls `main`, installs pinned simulator sources, captures the complete runtime, and makes "
                "two fast-forward governance commits. It authorizes no training, qualification, collection, scientific gate, attack, or test access."
            ),
            code(bootstrap), code(preflight), code(capture), code(lock), code(verify),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

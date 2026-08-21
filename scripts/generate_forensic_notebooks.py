"""Generate output-free, self-contained Route B forensic Kaggle notebooks."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks" / "collector_forensics"
REPOSITORY_URL = "https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git"


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [line + "\n" for line in text.splitlines()]}


COMMON = f'''import base64, hashlib, json, os, subprocess, sys
from pathlib import Path

REPOSITORY_URL = {REPOSITORY_URL!r}
REPOSITORY_WEB_URL = REPOSITORY_URL.removesuffix('.git')
BRANCH = 'main'
ROOT = Path('/kaggle/working/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers')
ROBOSUITE_COMMIT = '51cc01785bab80ffeed20da15e67d7dd4140e76a'
ROBOMIMIC_COMMIT = '7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9'
EXPECTED_PROTOCOL_SHA256 = '7a84cde2f4590335c335eda951adfd1b292777ea7147d789097ab34e2cd685c1'

def _token():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret('GITHUB_TOKEN')
    except Exception:
        return None

def _git(arguments, token=None):
    command = ['git']
    header = None
    if token:
        header = 'AUTHORIZATION: basic ' + base64.b64encode(f'x-access-token:{{token}}'.encode()).decode()
        command += ['-c', f'http.extraHeader={{header}}']
    result = subprocess.run(command + arguments, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout).replace(header or '', '[REDACTED]')[-2000:])
    return result.stdout.strip()

token = _token()
try:
    if ROOT.exists():
        if not (ROOT / '.git').is_dir(): raise RuntimeError('Kaggle working path is not the fixed repository clone')
        if _git(['-C', str(ROOT), 'status', '--porcelain']): raise RuntimeError('existing clone is dirty; use a fresh session')
        if _git(['-C', str(ROOT), 'remote', 'get-url', 'origin']).rstrip('/').removesuffix('.git') != REPOSITORY_URL.rstrip('/').removesuffix('.git'): raise RuntimeError('origin mismatch')
        _git(['-C', str(ROOT), 'fetch', 'origin', BRANCH], token)
        _git(['-C', str(ROOT), 'checkout', BRANCH])
        _git(['-C', str(ROOT), 'merge', '--ff-only', f'origin/{{BRANCH}}'])
    else:
        _git(['clone', '--branch', BRANCH, REPOSITORY_URL, str(ROOT)], token)
finally:
    token = None

subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '-e', f'{{ROOT}}[kaggle,dev]'], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', 'mujoco==3.2.3', f'git+https://github.com/ARISE-Initiative/robosuite.git@{{ROBOSUITE_COMMIT}}', f'git+https://github.com/ARISE-Initiative/robomimic.git@{{ROBOMIMIC_COMMIT}}'], check=True)
os.chdir(ROOT); sys.path.insert(0, str(ROOT / 'src'))
SOURCE_COMMIT = _git(['-C', str(ROOT), 'rev-parse', 'HEAD'])
protocol = ROOT / 'protocol/v4.0/HiSPA_Robotics_Route_B_RePilot_Protocol_v4.0.md'
actual_protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
if actual_protocol_hash != EXPECTED_PROTOCOL_SHA256: raise RuntimeError(f'v4 protocol hash mismatch: {{actual_protocol_hash}}')
print('SOURCE_COMMIT', SOURCE_COMMIT)

def exact_file(name, expected_sha256=None):
    matches = sorted(path for path in Path('/kaggle/input').rglob(name) if path.is_file() and not path.is_symlink())
    if len(matches) != 1: raise RuntimeError(f'expected exactly one {{name}} in /kaggle/input, found {{len(matches)}}')
    path = matches[0]; digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''): digest.update(block)
    digest = digest.hexdigest()
    if expected_sha256 and digest != expected_sha256: raise RuntimeError(f'hash mismatch for {{name}}')
    return path

def optional_file(name, expected_sha256=None):
    matches = sorted(path for path in Path('/kaggle/input').rglob(name) if path.is_file() and not path.is_symlink())
    if not matches: return None
    if len(matches) != 1: raise RuntimeError(f'expected at most one {{name}} in /kaggle/input, found {{len(matches)}}')
    path = matches[0]; digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''): digest.update(block)
    if expected_sha256 and digest.hexdigest() != expected_sha256: raise RuntimeError(f'hash mismatch for {{name}}')
    return path

from hispa.collection.collector import resolve_collector_bundle
COLLECTOR_BUNDLE = resolve_collector_bundle(Path('/kaggle/input'))
print('COLLECTOR_BUNDLE', COLLECTOR_BUNDLE)'''


VALIDATE = '''from hispa.cli.validate_repository import main as validate_repository
assert validate_repository() == 0
checked = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/forensics'], cwd=ROOT, text=True, capture_output=True)
print(checked.stdout); assert checked.returncode == 0, checked.stderr
checked = subprocess.run(['git', 'diff', '--check'], cwd=ROOT, text=True, capture_output=True)
assert checked.returncode == 0, checked.stderr'''


def command_cell(arguments: str, accepted: str = "{'COMPLETE'}") -> str:
    return f'''from hispa.cli.result import parse_cli_result
command = [sys.executable, '-m', 'hispa.cli.collector_forensics', {arguments}]
process = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
print(process.stdout)
if process.returncode not in (0, 2): raise RuntimeError(process.stderr or process.stdout)
result = parse_cli_result(process.stdout)
if result['status'] not in {accepted}: raise RuntimeError(result)
RUN_DIRECTORY = Path(result.get('run_directory', ROOT / 'diagnostics/collector_forensics/bootstrap'))
result'''


DELIVERY = '''from IPython.display import HTML, display
if os.environ.get('ALLOW_FORENSIC_PUSH') == '1':
    expected_command = globals().get('EXPECTED_FORENSIC_COMMAND')
    if expected_command is not None:
        manifest = json.loads((RUN_DIRECTORY / 'manifest.json').read_text(encoding='utf-8'))
        actual_command = manifest.get('producer_command')
        required_command = f'python -m hispa.cli.collector_forensics {expected_command}'
        if actual_command != required_command:
            raise RuntimeError(f'refusing to deliver stale or wrong forensic run: {actual_command!r} != {required_command!r}')
    token = _token()
    if not token: raise RuntimeError('GITHUB_TOKEN is required for explicitly enabled delivery')
    os.environ['GITHUB_TOKEN'] = token
    try:
        from hispa.forensics.delivery import push_forensic_run
        commit = push_forensic_run(ROOT, RUN_DIRECTORY, repository_url=REPOSITORY_URL, base_commit=SOURCE_COMMIT)
    finally:
        os.environ.pop('GITHUB_TOKEN', None); token = None
    relative = RUN_DIRECTORY.relative_to(ROOT).as_posix()
    display(HTML(f"<a href='{REPOSITORY_WEB_URL}/commit/{commit}' target='_blank'>Verified forensic commit</a><br><a href='{REPOSITORY_WEB_URL}/tree/{commit}/{relative}' target='_blank'>Forensic evidence directory</a>"))
else:
    print('Forensic push disabled (default). Set ALLOW_FORENSIC_PUSH=1 only after reviewing the run ledger.')'''


NOTEBOOKS = {
    "KAGGLE_F00_FORENSIC_PREFLIGHT.ipynb": [
        markdown("# F00 — Forensic preflight\n\nNon-scientific. Preserves the immutable v4 FAIL and touches no authorization."),
        code(COMMON), code(VALIDATE),
        code("F00_ARGS = ['bootstrap', '--collector-bundle', str(COLLECTOR_BUNDLE)]\nfor flag, path in [\n    ('--private-states', optional_file('qualification_states.json', '3e5d7813f537200cc753e8f346cae91fd5a7e2f53b8cfcb5654817b51b25181f')),\n    ('--canary-bundle', optional_file('determinism_canary.hdf5', '7fb96b9011524909a3b56266d87028c8ba3564efef61715155031fc992ac188f')),\n    ('--derived-hdf5', optional_file('collector_training_derived.hdf5')),\n    ('--legacy-hdf5', optional_file('low_dim.hdf5', '18106c8c072020672fecdd2a9ffbfe7dc656823cb877f972ade7fad34d2a5b74')),\n    ('--bootstrap-manifest', optional_file('bootstrap_training_manifest.json')),\n]:\n    if path is not None: F00_ARGS.extend([flag, str(path)])"),
        code(command_cell("*F00_ARGS", "{'COMPLETE', 'COMPLETE_WITH_BLOCKERS'}")),
        code("assert json.loads((ROOT/'config/route_b/authorization_state.json').read_text())['collection_authorized'] is False\nprint('F00 complete: inspect missing_primary_artifacts.json before F01.')"),
        markdown("## Optional recovery of lost v4 diagnostic inputs\n\nRun this cell **only** when the original private `qualification_states.json` and `determinism_canary.hdf5` are unavailable. Use a fresh T4 x2 session. It recreates no policy rollouts or qualification and accepts output only when both hashes byte-match the immutable v4 manifests. The archive is private diagnostic material: upload it as a private Kaggle Dataset; do not push it to GitHub."),
        code('''RECOVER_LOST_V4_DIAGNOSTIC_INPUTS = False
if RECOVER_LOST_V4_DIAGNOSTIC_INPUTS:
    import torch, zipfile
    from hispa.cli.result import parse_cli_result
    from IPython.display import FileLink, display
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError('Exact recovery requires the locked Kaggle T4 x2 runtime')
    command = [sys.executable, '-m', 'hispa.cli.collector_forensics', 'recover-v4-inputs',
               '--collector-bundle', str(COLLECTOR_BUNDLE)]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    print(completed.stdout)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr or completed.stdout)
    recovered = parse_cli_result(completed.stdout)
    if recovered['status'] != 'COMPLETE' or recovered['git_delivery_prohibited'] is not True:
        raise RuntimeError(recovered)
    recovered_directory = Path(recovered['recovered_inputs_directory'])
    names = ('qualification_states.json', 'determinism_canary.hdf5', 'recovery_manifest.json')
    inputs = [recovered_directory / name for name in names]
    if any(not item.is_file() for item in inputs):
        raise RuntimeError('recovery output is incomplete')
    archive = Path('/kaggle/working/hispa-v4-diagnostic-inputs.zip')
    if archive.exists():
        raise RuntimeError(f'refusing to overwrite existing archive: {archive}')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as output:
        for item in inputs:
            output.write(item, arcname=item.name)
    if not archive.is_file() or archive.stat().st_size == 0:
        raise RuntimeError('diagnostic archive was not created')
    print(f'Created private archive: {archive} ({archive.stat().st_size} bytes)')
    print("Download it from Kaggle's right-hand Output pane, then create a private Kaggle Dataset from its extracted three files.")
    display(FileLink(str(archive), result_html_prefix='If your Kaggle session serves file links, download: '))
else:
    print('Recovery disabled. Leave it disabled unless the two original private v4 diagnostic inputs are unavailable.')'''),
    ],
    "KAGGLE_F01_STATIC_AND_INFERENCE_FORENSICS.ipynb": [
        markdown("# F01 — Static and inference forensics\n\nUses exposed v4 states for diagnosis only. GPU recommended."),
        code(COMMON), code(VALIDATE),
        code("import torch\nif not torch.cuda.is_available(): raise RuntimeError('F01 requires a Kaggle GPU accelerator for the CPU/GPU determinism ladder')"),
        code("PRIVATE_STATES = exact_file('qualification_states.json', '3e5d7813f537200cc753e8f346cae91fd5a7e2f53b8cfcb5654817b51b25181f')"),
        code(command_cell("'inference-forensics', '--collector-bundle', str(COLLECTOR_BUNDLE), '--private-states', str(PRIVATE_STATES)")),
        code("EXPECTED_FORENSIC_COMMAND = 'inference-forensics'"),
        code("os.environ['ALLOW_FORENSIC_PUSH'] = '1'\nprint('F01 forensic delivery is enabled; it will use GITHUB_TOKEN only for the verified allowlisted push.')"),
        code(DELIVERY),
    ],
    "KAGGLE_F02_SIMULATOR_FIRST_DIVERGENCE.ipynb": [
        markdown("# F02 — Simulator first-divergence isolation\n\nRemoves policy sampling and repeats the exact canary actions."),
        code(COMMON), code(VALIDATE),
        code("import torch\nif not torch.cuda.is_available() or torch.cuda.device_count() != 2: raise RuntimeError('F02 requires the locked Kaggle T4 x2 runtime')"),
        code("CANARY = exact_file('determinism_canary.hdf5', '7fb96b9011524909a3b56266d87028c8ba3564efef61715155031fc992ac188f')"),
        code("PRIVATE_STATES = exact_file('qualification_states.json', '3e5d7813f537200cc753e8f346cae91fd5a7e2f53b8cfcb5654817b51b25181f')"),
        code(command_cell("'simulator-forensics', '--canary-bundle', str(CANARY), '--collector-bundle', str(COLLECTOR_BUNDLE), '--private-states', str(PRIVATE_STATES)")),
        code("EXPECTED_FORENSIC_COMMAND = 'simulator-forensics'"),
        code("os.environ['ALLOW_FORENSIC_PUSH'] = '1'\nprint('F02 forensic delivery is enabled; it will use GITHUB_TOKEN only for the verified allowlisted push.')"),
        code(DELIVERY),
    ],
    "KAGGLE_F03_HYBRID_DATASET_AND_LOSS_AUDIT.ipynb": [
        markdown("# F03 — Hybrid dataset and validation-loss audit\n\nLarge HDF5 inputs remain private and are never committed."),
        code(COMMON), code(VALIDATE),
        code("import torch\nif not torch.cuda.is_available() or torch.cuda.device_count() != 2: raise RuntimeError('F03 requires the locked Kaggle T4 x2 runtime')"),
        code("LEGACY = exact_file('low_dim.hdf5', '18106c8c072020672fecdd2a9ffbfe7dc656823cb877f972ade7fad34d2a5b74')\nDERIVED = exact_file('collector_training_derived.hdf5')\nBOOTSTRAP_MANIFEST = exact_file('bootstrap_training_manifest.json')\nmanifest = json.loads(BOOTSTRAP_MANIFEST.read_text())\ndigest = hashlib.sha256()\nwith DERIVED.open('rb') as handle:\n    for block in iter(lambda: handle.read(1024 * 1024), b''): digest.update(block)\nif digest.hexdigest() != manifest['derived_training_dataset_sha256']: raise RuntimeError('derived HDF5 differs from Notebook 01a manifest')\nTRAINING_LOG = COLLECTOR_BUNDLE/'collector_training.log'\nSCHEMA = ROOT/'artifacts/phase1/runs/20260818T153413Z/observation_schema.json'"),
        code(command_cell("'hybrid-audit', '--legacy-hdf5', str(LEGACY), '--derived-hdf5', str(DERIVED), '--training-log', str(TRAINING_LOG), '--schema', str(SCHEMA), '--collector-bundle', str(COLLECTOR_BUNDLE)")),
        code(DELIVERY),
    ],
    "KAGGLE_F04_MITIGATION_ABLATIONS.ipynb": [
        markdown("# F04 — Controlled mitigation ablations\n\nDo not run until F01–F03 identify the causal mechanism. All conditions are non-scientific."),
        code(COMMON), code(VALIDATE),
        code(command_cell("'mitigation-ablations'", "{'BLOCKED', 'COMPLETE'}")),
        code("assert result['scientific_evidence'] is False\nprint('A blocked result is the correct hard stop while root-cause evidence is incomplete.')"),
        code(DELIVERY),
    ],
    "KAGGLE_F05_FORENSIC_ADJUDICATION.ipynb": [
        markdown("# F05 — Forensic adjudication\n\nSelects no collector unless the evidence-complete hypothesis ledger resolves the root cause."),
        code(COMMON), code(VALIDATE),
        code("HYPOTHESES = exact_file('root_cause_hypotheses.json')"),
        code(command_cell("'adjudicate', '--hypotheses', str(HYPOTHESES)", "{'BLOCKED', 'COMPLETE'}")),
        code("assert result['scientific_evidence'] is False\nprint('This result does not approve or lock protocol v5 and does not authorize collection.')"),
        code(DELIVERY),
    ],
}


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        payload = {
            "cells": cells,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python", "version": "3.12"}},
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        (DESTINATION / name).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

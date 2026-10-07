"""Bootstrap authentication failures must stop before clone, install or data access."""

import ast
import base64
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hispa.governance.github_auth import git
from hispa.governance import v5_delivery

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = v5_delivery.REPOSITORY_URL


def test_all_v5_notebooks_embed_the_reviewed_helper():
    expected = ast.dump(ast.parse((ROOT / 'src/hispa/governance/github_auth.py').read_text()).body[1])
    checked = []
    for path in sorted((ROOT / 'notebooks/prospective').glob('KAGGLE_V5_*.ipynb')):
        notebook = json.loads(path.read_text())
        helpers = [node for cell in notebook['cells'] if cell['cell_type'] == 'code'
                   for node in ast.parse(''.join(cell['source'])).body
                   if isinstance(node, ast.FunctionDef) and node.name == 'git']
        assert len(helpers) == 1, path.name
        assert ast.dump(helpers[0]) == expected, path.name
        checked.append(path.name)
    assert len(checked) == 29
    recovery=json.loads((ROOT/'notebooks/recovery/HISPA_V5_SETUP_RECOVERY.ipynb').read_text())
    helpers=[node for cell in recovery['cells'] if cell['cell_type']=='code'
             for node in ast.parse(''.join(cell['source'])).body
             if isinstance(node,ast.FunctionDef) and node.name=='git']
    assert len(helpers)==1 and ast.dump(helpers[0])==expected


@pytest.mark.parametrize('secret', [None, '', '   ', 'fixture\nsecret', 'fixture secret'])
def test_invalid_secret_never_launches_git(monkeypatch, secret):
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: pytest.fail('Git must not start'))
    with pytest.raises(RuntimeError, match='GITHUB_TOKEN'):
        git(secret, ['clone', REPOSITORY, 'unused'])


def test_clone_checks_access_and_normalizes_secret_without_prompts(monkeypatch):
    calls = []
    monkeypatch.setenv('GIT_TRACE', '1')
    monkeypatch.setenv('GIT_CURL_VERBOSE', '1')
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout='fixture-main\n', stderr='')
    monkeypatch.setattr(subprocess, 'run', run)
    assert git('  fixture-token\n', ['clone', '--branch', 'main', REPOSITORY, 'unused']) == 'fixture-main'
    assert len(calls) == 2
    assert calls[0][0][-4:] == ['ls-remote', '--exit-code', REPOSITORY, 'refs/heads/main']
    assert calls[1][0][-5:] == ['clone', '--branch', 'main', REPOSITORY, 'unused']
    for command, kwargs in calls:
        assert 'credential.helper=' in command
        assert 'http.extraHeader=' in command
        encoded = base64.b64encode(b'x-access-token:fixture-token').decode()
        assert f'http.https://github.com/.extraHeader=AUTHORIZATION: basic {encoded}' in command
        assert kwargs['env']['GIT_TERMINAL_PROMPT'] == '0'
        assert kwargs['env']['GCM_INTERACTIVE'] == 'Never'
        assert 'GIT_TRACE' not in kwargs['env']
        assert 'GIT_CURL_VERBOSE' not in kwargs['env']
        assert kwargs['timeout'] == 300


def _storage_bootstrap_for_clone(clone_path):
    """Execute the real cell with only its clone destination isolated."""
    notebook = json.loads((ROOT / 'notebooks/prospective/KAGGLE_V5_STORAGE_CANARY.ipynb').read_text())
    source = next(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code' and 'def git(' in ''.join(cell['source']))
    tree = ast.parse(source)
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == 'ROOT' for target in node.targets)]
    assert len(assignments) == 1
    assignments[0].value = ast.Call(func=ast.Name(id='Path', ctx=ast.Load()),
                                    args=[ast.Constant(str(clone_path))], keywords=[])
    return compile(ast.fix_missing_locations(tree), '<storage-bootstrap>', 'exec')


def test_storage_cell_rejected_token_stops_before_install_or_data(monkeypatch, tmp_path):
    token = 'fixture-secret-never-real'
    encoded = base64.b64encode(f'x-access-token:{token}'.encode()).decode()
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=128, stdout='', stderr=f'could not read Username {token} AUTHORIZATION: basic {encoded}')
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setitem(sys.modules, 'kaggle_secrets', SimpleNamespace(UserSecretsClient=lambda: SimpleNamespace(get_secret=lambda name: token)))
    with pytest.raises(RuntimeError, match='repository access preflight failed') as error:
        exec(_storage_bootstrap_for_clone(tmp_path / 'absent-clone'), {})
    assert len(calls) == 1 and 'ls-remote' in calls[0]
    assert token not in str(error.value) and encoded not in str(error.value)
    assert 'Contents: Read' in str(error.value)


def test_storage_cell_existing_clone_stops_before_git_or_install(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, 'run', lambda *a, **kw: pytest.fail('No subprocess may start'))
    monkeypatch.setitem(sys.modules, 'kaggle_secrets', SimpleNamespace(UserSecretsClient=lambda: SimpleNamespace(get_secret=lambda name: 'fixture-token')))
    clone = tmp_path / 'existing-clone'
    clone.mkdir()
    with pytest.raises(RuntimeError, match='Start a fresh session; clone path already exists'):
        exec(_storage_bootstrap_for_clone(clone), {})


def test_timeout_never_exposes_secret_command(monkeypatch):
    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 300)
    monkeypatch.setattr(subprocess, 'run', timeout)
    with pytest.raises(RuntimeError, match='timed out') as error:
        git('fixture-secret', ['clone', REPOSITORY, 'unused'])
    assert 'fixture-secret' not in str(error.value)
    assert error.value.__suppress_context__


def test_delivery_redacts_header_encoded_and_raw_token(monkeypatch, tmp_path):
    token = 'fixture-secret-never-real'
    header = v5_delivery._authorization_header('  ' + token + '\n')
    encoded = header.rsplit(' ', 1)[-1]
    def run(command, **kwargs):
        assert kwargs['env']['GIT_TERMINAL_PROMPT'] == '0'
        assert 'credential.helper=' in command
        return SimpleNamespace(returncode=128, stdout='', stderr=f'{header} {encoded} {token}')
    monkeypatch.setattr(subprocess, 'run', run)
    with pytest.raises(v5_delivery.V5ProtocolError) as error:
        v5_delivery._git(tmp_path, ['push', 'origin', 'main'], header=header)
    assert token not in str(error.value) and encoded not in str(error.value)

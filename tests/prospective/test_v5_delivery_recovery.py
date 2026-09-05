"""Real temporary Git remotes; no scientific artifacts or real network writes."""

import json
import os
import subprocess

import pytest

from hispa.governance import v5_delivery as delivery


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, text=True, stderr=subprocess.PIPE).strip()


@pytest.fixture
def evidence_repo(tmp_path, monkeypatch):
    remote = tmp_path / 'remote.git'
    subprocess.run(['git', 'init', '--bare', str(remote)], check=True, capture_output=True)
    root = tmp_path / 'local'
    root.mkdir()
    git(root, 'init', '-b', 'main')
    git(root, 'config', 'user.name', 'Fixture')
    git(root, 'config', 'user.email', 'fixture@example.invalid')
    (root / '.gitignore').write_text('evidence/\n')
    git(root, 'add', '.')
    git(root, 'commit', '-m', 'fixture baseline')
    git(root, 'remote', 'add', 'origin', str(remote))
    git(root, 'push', '-u', 'origin', 'main')
    base = git(root, 'rev-parse', 'HEAD')
    run = root / 'evidence/v5/collector_training/runs/20260905T010203Z'
    run.mkdir(parents=True)
    (run / 'training_decision.json').write_text(json.dumps({'synthetic_fixture': True, 'scientific_evidence': False, 'decision': 'FAIL'}))
    monkeypatch.setenv('GITHUB_TOKEN', 'fixture-only-no-credential')
    # Isolate transport recovery; real artifact auditing has its own suite.
    monkeypatch.setattr(delivery, 'audit_v5_run', lambda *a, **kw: {'decision': 'FAIL', 'repository_commit': base})
    return root, remote, run, base


@pytest.mark.parametrize('failure', ['before_commit', 'before_push', 'after_push'])
def test_delivery_retry_uses_one_commit(evidence_repo, monkeypatch, failure):
    root, remote, run, base = evidence_repo
    original = delivery._git
    fired = False
    def interrupted(root, args, **kwargs):
        nonlocal fired
        trigger = 'commit' if failure == 'before_commit' else 'push'
        if not fired and args[0] == trigger:
            fired = True
            if failure == 'after_push':
                original(root, args, **kwargs)
            raise delivery.V5ProtocolError('injected delivery interruption')
        return original(root, args, **kwargs)
    monkeypatch.setattr(delivery, '_git', interrupted)
    kwargs = dict(stage='collector_training', run_directory=run, base_commit=base, repository_url=str(remote))
    with pytest.raises(delivery.V5ProtocolError, match='interruption'):
        delivery.push_v5_evidence(root, **kwargs)
    result = delivery.push_v5_evidence(root, **kwargs)
    assert delivery.push_v5_evidence(root, **kwargs) == result
    assert git(root, 'rev-list', '--count', f'{base}..HEAD') == '1'
    assert git(root, 'rev-parse', 'origin/main') == result
    assert git(root, 'status', '--porcelain') == ''


def test_unrelated_remote_advance_preserves_local_evidence(evidence_repo):
    root, remote, run, base = evidence_repo
    other = root.parent / 'other'
    subprocess.run(['git', 'clone', '--branch', 'main', str(remote), str(other)], check=True, capture_output=True)
    git(other, 'config', 'user.name', 'Fixture')
    git(other, 'config', 'user.email', 'fixture@example.invalid')
    (other / 'unrelated.txt').write_text('fixture')
    git(other, 'add', '.')
    git(other, 'commit', '-m', 'unrelated fixture')
    git(other, 'push', 'origin', 'main')
    with pytest.raises(delivery.V5ProtocolError, match='DELIVERY_PENDING'):
        delivery.push_v5_evidence(root, stage='collector_training', run_directory=run,
                                  base_commit=base, repository_url=str(remote))
    assert git(root, 'rev-parse', 'HEAD') == base
    assert (run / 'training_decision.json').is_file()


def test_notebook_delivery_does_not_echo_secret_or_hide_science(tmp_path, monkeypatch):
    from hispa.artifacts.v5_notebook import deliver_evidence
    from hispa.training import v5_collector
    monkeypatch.setattr(v5_collector, 'audit_training_run', lambda *args: {'decision': 'FAIL'})
    def failed(*args, **kwargs):
        raise RuntimeError('fixture-private-token')
    monkeypatch.setattr(delivery, 'push_v5_evidence', failed)
    result = deliver_evidence(tmp_path, stage='collector_training', run_directory=tmp_path,
                              base_commit='a' * 40, private_output=tmp_path,
                              get_token=lambda: 'fixture-private-token')
    assert result['delivery_status'] == 'DELIVERY_PENDING'
    assert result['audited_decision'] == 'FAIL'
    assert 'fixture-private-token' not in json.dumps(result)
    assert 'GITHUB_TOKEN' not in os.environ

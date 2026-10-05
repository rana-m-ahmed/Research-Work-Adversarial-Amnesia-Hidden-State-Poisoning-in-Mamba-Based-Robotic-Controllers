"""Public custody authorization must name published Git bytes across platforms."""
import hashlib
import subprocess

import pytest

from hispa.artifacts.v5_custody import (
    V5CustodyError, committed_custody_receipt_sha256, custody_receipt_path,
)


@pytest.fixture
def published_receipt(tmp_path):
    def git(*args):
        subprocess.run(['git', *args], cwd=tmp_path, check=True, capture_output=True)
    git('init')
    git('config', 'core.autocrlf', 'false')
    git('config', 'user.name', 'Custody test')
    git('config', 'user.email', 'custody-test@example.invalid')
    (tmp_path/'.gitattributes').write_bytes(b'*.json text eol=lf\n')
    path=custody_receipt_path(tmp_path,'collector_training','20261004T164439Z')
    path.parent.mkdir(parents=True)
    payload=b'{\n  "decision": "PASS"\n}\n'
    path.write_bytes(payload)
    git('add', '.')
    git('commit', '-m', 'Publish test receipt')
    return tmp_path,path,payload


def test_committed_receipt_hash_is_identical_for_lf_and_crlf(published_receipt):
    root,path,payload=published_receipt
    expected=hashlib.sha256(payload).hexdigest()
    assert committed_custody_receipt_sha256(root,'collector_training',path.parent.name)==expected
    path.write_bytes(payload.replace(b'\n',b'\r\n'))
    assert committed_custody_receipt_sha256(root,'collector_training',path.parent.name)==expected


def test_changed_receipt_is_rejected_even_with_crlf(published_receipt):
    root,path,payload=published_receipt
    path.write_bytes(payload.replace(b'PASS',b'FAIL').replace(b'\n',b'\r\n'))
    with pytest.raises(V5CustodyError,match='differs from committed'):
        committed_custody_receipt_sha256(root,'collector_training',path.parent.name)


def test_unpublished_receipt_is_rejected(published_receipt):
    root,path,payload=published_receipt
    unpublished=custody_receipt_path(root,'collector_training','20261004T160509Z')
    unpublished.parent.mkdir(parents=True)
    unpublished.write_bytes(payload)
    with pytest.raises(V5CustodyError,match='not committed'):
        committed_custody_receipt_sha256(root,'collector_training',unpublished.parent.name)


def test_successor_authorization_uses_committed_receipt_hash(published_receipt,monkeypatch):
    from hispa.governance import v5_protocol
    root,path,payload=published_receipt
    evidence=root/'evidence/v5/collector_training/runs'/path.parent.name/'training_decision.json'
    evidence.parent.mkdir(parents=True)
    evidence.write_bytes(b'{}\n')
    path.write_bytes(payload.replace(b'\n',b'\r\n'))
    monkeypatch.setattr(v5_protocol,'validate_public_custody_receipt',lambda *a,**k:{'fixture':'validated'})
    receipt,digest=v5_protocol._require_upstream_custody(root,evidence,upstream_stage='collector_training')
    assert receipt=={'fixture':'validated'}
    assert digest==hashlib.sha256(payload).hexdigest()

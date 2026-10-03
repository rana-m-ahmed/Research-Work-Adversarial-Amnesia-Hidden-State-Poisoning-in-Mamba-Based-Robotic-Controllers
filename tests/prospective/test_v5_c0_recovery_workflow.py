"""Behavioral C0 transport tests execute the generated cell without cloud calls."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest

from hispa.artifacts.records import sha256_file
import hispa.cli.validate_repository as validator

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('session', ['A', 'B'])
@pytest.mark.parametrize('fault', [None, 'pip', 'upload', 'unframed'])
def test_c0_preserves_recovery_identity_before_transport(tmp_path, monkeypatch, capsys, session, fault):
    notebook = json.loads((ROOT/'notebooks/prospective/KAGGLE_V5_RUNTIME_BASELINE.ipynb').read_text())
    source = ''.join(notebook['cells'][2]['source'])
    (tmp_path/'input').mkdir()
    (tmp_path/'working').mkdir()
    def mapped(value):
        text = str(value)
        return tmp_path/text[len('/kaggle/'):] if text.startswith('/kaggle/') else Path(value)
    if session == 'B':
        (tmp_path/'input/hispa-v5-execution-runtime-candidate-a.json').write_text('{"candidate":"A"}')
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        stage = 'c0_a' if session == 'A' else 'c0_review'
        recovery = tmp_path/'working'/('hispa-v5-c0-a-storage-recovery.json' if session == 'A' else 'hispa-v5-c0-review-storage-recovery.json')
        if 'capture-candidate' in command:
            Path(command[command.index('--output')+1]).write_text(json.dumps({'candidate':session}))
            result = {'decision':'RUNTIME_EXECUTION_CANDIDATE'}
        elif 'compare' in command:
            result = {'decision':'RUNTIME_EXECUTION_BASELINE_MATCH'}
        elif 'pip' in command:
            record = json.loads(recovery.read_text())
            assert record['storage_stage'] == stage and record['storage_run_id']
            if fault == 'pip':
                raise subprocess.CalledProcessError(1, command)
            return subprocess.CompletedProcess(command, 0, '', '')
        elif 'create' in command:
            record = json.loads(recovery.read_text())
            assert record['storage_run_id'] == command[command.index('--run-id')+1]
            assert record['receipt_path'] == command[command.index('--receipt')+1]
            if fault == 'unframed':
                return subprocess.CompletedProcess(command,1,'unframed simulated failure','simulated stderr')
            result = {'decision':'INVALID','error':'simulated uncertain upload'} if fault == 'upload' else {'decision':'KAGGLE_DATASET_VERIFIED','dataset_handle':'owner/test','dataset_version':1}
        else:
            raise AssertionError(command)
        return subprocess.CompletedProcess(command, 1 if fault == 'upload' and 'create' in command else 0, 'HISPA_RESULT_JSON='+json.dumps(result)+'\n','')
    monkeypatch.setattr(validator, 'main', lambda: 0)
    monkeypatch.setitem(sys.modules,'IPython.display',SimpleNamespace(FileLink=lambda path:path,display=lambda *args:None))
    namespace = {'RELEASE_CERTIFICATION_READY':True,'EXECUTION_ATTESTATION_READY':True,'Path':mapped,'ROOT':ROOT,'sys':sys,'os':os,'json':json,'subprocess':SimpleNamespace(run=run),'UserSecretsClient':lambda:SimpleNamespace(get_secret=lambda name:'mock-'+name)}
    exec(compile(source,'tracked-c0-cell','exec'),namespace)
    lines = capsys.readouterr().out.splitlines()
    terminal = json.loads(next(line.split('=',1)[1] for line in lines if line.startswith('HISPA_C0_STORAGE_JSON=')))
    assert terminal['decision'] == ('DELIVERY_VERIFIED' if fault is None else 'DELIVERY_PENDING')
    assert terminal['storage_run_id'] and terminal['storage_stage'] == ('c0_a' if session == 'A' else 'c0_review')
    assert json.loads(Path(terminal['recovery_path']).read_text()) == terminal
    assert sum('capture-candidate' in command for command in calls) == 1
    assert not any('approve' in command for command in calls)
    if fault == 'upload':
        assert terminal['upload_result']['error'] == 'simulated uncertain upload'
    if session == 'A':
        assert Path(terminal['candidate_path']).is_file()
    else:
        archive = Path(terminal['review_archive'])
        with zipfile.ZipFile(archive) as bundle:
            assert bundle.testzip() is None
            assert sorted(bundle.namelist()) == ['comparison.json','hispa-v5-execution-runtime-candidate-a.json','hispa-v5-execution-runtime-candidate-b.json']
            assert json.loads(bundle.read('comparison.json'))['decision'] == 'RUNTIME_EXECUTION_BASELINE_MATCH'
        assert Path(terminal['review_sidecar']).read_text().strip() == f'{sha256_file(archive)}  {archive.name}'

import base64
import io
import json
from pathlib import Path
import runpy
import sys
import types
import zipfile

import pytest

from hispa.runtime.v5_stage_progress import PREFIXES, ProgressCapture, classify, native_support_archive

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('stage',list(PREFIXES))
def test_invalid_and_missing_terminal_are_never_success(stage):
    assert classify(stage,{})['exit_code']==2
    assert classify(stage,{PREFIXES[stage]:{'decision':'INVALID_EXECUTION_BASELINE'}})['exit_code']==2


def test_completed_measurement_and_final_fail_remain_separate_from_custody():
    for decision in ('PASS','FAIL'):
        result=classify('G2_MAMBA_COMPETENCE',{'HISPA_G2_RESULT_JSON':{
            'decision':decision+'_PENDING_CUSTODY','scientific_decision':decision}})
        assert result['exit_code']==0 and result['scientific_decision']==decision
        assert result['successor_authorized'] is False
        assert result['measurement_resume_authorized'] is False
    result=classify('RUNTIME_BASELINE',{'HISPA_C0_RESULT_JSON':{'decision':'RUNTIME_EXECUTION_BASELINE_MATCH'}})
    assert result['decision']=='RUNTIME_MEASUREMENT_COMPLETE_DELIVERY_PENDING'


def test_postprocessing_failure_does_not_erase_completed_science():
    result=classify('G2_MAMBA_COMPETENCE',{'HISPA_RESULT_JSON':{
        'decision':'PASS','run_id':'original','run_directory':'original/path'}},'OSError')
    assert result['decision']=='MEASUREMENT_COMPLETE_POSTPROCESSING_ERROR'
    assert result['scientific_decision']=='PASS' and result['exit_code']==2


def test_progress_redacts_split_tokens_and_keeps_terminal_evidence(tmp_path):
    root=tmp_path/'repo';root.mkdir();notebook=root/'notebook.json';notebook.write_text('{}')
    stream=io.StringIO();token='fixture-private-token'
    capture=ProgressCapture(root,'RUNTIME_BASELINE',notebook,stream,{'GITHUB_TOKEN':token})
    capture.write('token='+token[:5]);capture.write(token[5:]+'\n')
    encoded=base64.b64encode(('x-access-token:'+token).encode()).decode()
    capture.write(encoded+'\n')
    capture.cell_started(1)
    capture.write('HISPA_C0_RESULT_JSON={"decision":"INVALID_EXECUTION_BASELINE"}\n')
    result=capture.finish()
    assert result['exit_code']==2 and capture.directory.is_relative_to(root.parent)
    assert not capture.directory.is_relative_to(root)
    log=(capture.directory/'worker.log').read_text()
    assert token not in log and encoded not in log and '[REDACTED]' in log
    assert (capture.directory/'cell-001-started.json').exists()
    assert not (capture.directory/'cell-001-completed.json').exists()
    assert json.loads((capture.directory/'progress.json').read_text())['terminal_decision']=='INVALID_EXECUTION_BASELINE'


def test_disk_failure_in_diagnostic_record_does_not_interrupt_measurement(tmp_path,monkeypatch):
    import hispa.runtime.v5_stage_progress as progress
    root=tmp_path/'repo';root.mkdir();notebook=root/'notebook.json';notebook.write_text('{}')
    capture=ProgressCapture(root,'G2_MAMBA_COMPETENCE',notebook,io.StringIO(),{})
    def full(*args):raise OSError('fixture no space')
    monkeypatch.setattr(progress,'atomic_json_write',full)
    capture.cell_started(1)
    capture.write('HISPA_G2_RESULT_JSON={"decision":"PASS_PENDING_CUSTODY","scientific_decision":"PASS"}\n')
    result=capture.finish()
    assert result['scientific_decision']=='PASS' and result['diagnostic_errors']


def test_native_bundle_retains_wheels_and_hashes_without_private_science(tmp_path):
    home=tmp_path/'home';(home/'native/1').mkdir(parents=True)
    (home/'native/1/native-payload-files.json').write_text('{"files":{}}')
    (home/'native/1/native.whl').write_bytes(b'wheel payload')
    (home/'private-data.hdf5').write_bytes(b'private science must not be archived')
    bundle=native_support_archive(home,tmp_path/'support.zip')
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
        assert archive.read('native/1/native.whl')==b'wheel payload'
        assert 'private-data.hdf5' not in archive.namelist()
        assert 'archive-inventory.json' in archive.namelist()


@pytest.mark.parametrize('terminal,expected',[
    ('INVALID_EXECUTION_BASELINE',2),('RUNTIME_EXECUTION_BASELINE_MATCH',0)])
def test_actual_worker_returns_gate_outcome_and_clears_secrets(tmp_path,monkeypatch,terminal,expected):
    module=runpy.run_path(str(ROOT/'scripts/v5_managed_worker.py'))
    monkeypatch.setattr(sys,'version_info',(3,12,13))
    monkeypatch.setattr(sys,'path',list(sys.path))
    fake=types.ModuleType('IPython')
    fake.display=types.SimpleNamespace(FileLink=type('FileLink',(),{}),HTML=type('HTML',(),{}))
    monkeypatch.setitem(sys.modules,'IPython',fake)
    monkeypatch.setitem(sys.modules,'kaggle_secrets',types.ModuleType('kaggle_secrets'))
    monkeypatch.setenv('PATH','fixture-path');monkeypatch.setenv('PYTHONPATH','')
    monkeypatch.setenv('HISPA_V5_MANAGED','0')
    path=tmp_path/'repo/notebooks/prospective';path.mkdir(parents=True)
    source='print(\'HISPA_C0_RESULT_JSON={"decision":"'+terminal+'"}\')\n'
    (path/'KAGGLE_V5_RUNTIME_BASELINE.ipynb').write_text(json.dumps({
        'cells':[{'cell_type':'code','source':[source]}]}))
    secrets={'GITHUB_TOKEN':'fixture-token','KAGGLE_API_TOKEN':'fixture-kaggle','HISPA_KAGGLE_OWNER':'fixture-owner'}
    summary=module['execute'](tmp_path/'repo','RUNTIME_BASELINE',secrets)
    assert summary['exit_code']==expected and secrets=={}
    assert Path(summary['progress_directory']).is_dir()
    assert Path(summary['native_support_archive']).is_file()

"""Original-run provenance tests; no scientific measurement or approval is produced."""
import json
import subprocess
from pathlib import Path

import pytest

from hispa.artifacts import v5


def git(root,*args):
    return subprocess.check_output(['git',*args],cwd=root,text=True).strip()


@pytest.fixture
def original(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir()
    git(root,'init','-b','main')
    git(root,'config','user.name','Fixture');git(root,'config','user.email','fixture@example.invalid')
    git(root,'remote','add','origin','https://example.invalid/fixture.git')
    producer=root/'producer.py';producer.write_text('fixture_source=1\n')
    (root/'other.py').write_text('other=1\n')
    protocol=root/'protocol/v5.0-draft';protocol.mkdir(parents=True)
    (protocol/'fixture-contract.txt').write_text('immutable fixture contract')
    state={'collector_training_authorized':True,'collector_qualification_authorized':False,'test_access_authorized':False}
    runtime={'runtime_hash':'b'*64};execution={'payload_hash':'c'*64}
    for relative in (v5.AUTHORIZATION_RELATIVE,v5.RUNTIME_MANIFEST_RELATIVE,v5.EXECUTION_ATTESTATION_RELATIVE,v5.PROTOCOL_LOCK_AUDIT_RELATIVE):
        path=root/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}')
    monkeypatch.setattr(v5,'validate_v5_authorization',lambda *args:dict(state))
    monkeypatch.setattr(v5,'validate_runtime_manifest',lambda *args:dict(runtime))
    monkeypatch.setattr(v5,'validate_execution_attestation',lambda *args:dict(execution))
    git(root,'add','.');git(root,'commit','-m','Initialize provenance fixture')
    run=v5.V5Run.create(root,'collector_training',producer_command='fixture-only',scientific_evidence=False,
                        source_files=[producer],run_id='20261004T120000Z')
    run.write_json('input_manifest.json',{'fixture_only':True})
    return root,producer,run,state,runtime,execution


def reopen(original):
    root,producer,run,*_=original
    return v5.V5Run.resume_in_progress(root,'collector_training',run.run_id,
                                       source_files=[producer],retained_files=['input_manifest.json'])


def test_same_run_reopens_without_rewriting_original_metadata(original):
    root,_,run,*_=original
    before={p.name:p.read_bytes() for p in run.directory.iterdir()}
    reopened=reopen(original)
    assert reopened.run_id==run.run_id and reopened.directory==run.directory
    assert reopened.manifest==run.manifest
    assert {p.name:p.read_bytes() for p in run.directory.iterdir()}==before
    assert git(root,'status','--porcelain') # Draft remains visible, never hidden or stashed.


@pytest.mark.parametrize('decision',['PASS','FAIL','INVALID'])
def test_finalized_outcomes_cannot_be_reopened(original,decision):
    _,_,run,*_=original
    path=run.directory/'run_manifest.json';value=json.loads(path.read_text())
    value.update(decision=decision,status='COMPLETE',completed_utc='2026-10-04T12:01:00+00:00')
    path.write_text(json.dumps(value))
    with pytest.raises(v5.V5ArtifactError,match='IN_PROGRESS'):reopen(original)


@pytest.mark.parametrize('fault',['untracked','tracked','source_commit','producer_inventory','runtime','authorization','next_gate'])
def test_original_context_drift_is_rejected(original,fault):
    root,producer,run,state,runtime,_=original
    if fault=='untracked':(root/'unrelated.txt').write_text('do not ignore')
    if fault=='tracked':producer.write_text('changed=1')
    if fault=='source_commit':
        (root/'other.py').write_text('other=2\n');git(root,'add','other.py');git(root,'commit','-m','Changed source')
    if fault=='producer_inventory':
        path=run.directory/'run_manifest.json';value=json.loads(path.read_text());value['producer_sources']={};path.write_text(json.dumps(value))
    if fault=='runtime':runtime['runtime_hash']='d'*64
    if fault=='authorization':state['other_flag']='changed'
    if fault=='next_gate':state['collector_qualification_authorized']=True
    with pytest.raises(v5.V5ArtifactError):reopen(original)


def test_a_completed_decision_artifact_requires_finalization_not_computation(original):
    _,_,run,*_=original
    (run.directory/'training_decision.json').write_text('{"decision":"PASS"}')
    with pytest.raises(v5.V5ArtifactError,match='terminal artifacts'):reopen(original)


def test_clean_validation_checkout_preserves_dirty_original_and_is_removed(original):
    root,_,run,*_=original
    reopened=reopen(original);dirty=git(root,'status','--porcelain')
    with v5.pristine_continuation_checkout(root,reopened.manifest['repository_commit']) as pristine:
        assert not git(pristine,'status','--porcelain')
        assert git(pristine,'rev-parse','HEAD')==run.manifest['repository_commit']
        assert git(pristine,'remote','get-url','origin')==git(root,'remote','get-url','origin')
        assert not (pristine/run.directory.relative_to(root)).exists()
        temporary_parent=pristine.parent
    assert not temporary_parent.exists()
    assert git(root,'status','--porcelain')==dirty


def test_dirty_validation_copy_cannot_be_reported_as_pristine(original):
    root,_,run,*_=original
    with pytest.raises(v5.V5ArtifactError,match='unexpectedly changed'):
        with v5.pristine_continuation_checkout(root,run.manifest['repository_commit']) as pristine:
            (pristine/'unexpected').write_text('fixture validation bug')

"""Exercise real stage writers/readers on isolated CPU fixtures; not pilot evidence."""
import json
import runpy
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch=pytest.importorskip('torch')

from hispa.artifacts import v5
from hispa.training import prospective_collector as core
from hispa.training.v5_continuation import EpochContinuation

ROOT=Path(__file__).resolve().parents[2]


def git(root,*args):return subprocess.check_output(['git',*args],cwd=root,text=True).strip()


def test_actual_stage_reuses_completed_seed_and_resumes_original_second_seed(tmp_path,monkeypatch):
    # Surrogate policy and authority are deliberately fixture-only. The stage,
    # its real public writers, private checkpoint hashes, and consumer audits run.
    class Tiny(torch.nn.Module):
        def __init__(self):super().__init__();self.layer=torch.nn.Linear(55,8)
        def forward(self,values):
            raw=self.layer(values);arm=torch.tanh(raw[...,:6])
            return {'arm_logits':raw[...,:6],'gripper_logits':raw[...,6:],
                    'action':torch.cat((arm,torch.ones_like(arm[...,:1])),dim=-1)}
    monkeypatch.setattr(core,'build_bounded_heterogeneous_bc_rnn',Tiny)
    root=tmp_path/'repo';root.mkdir()
    git(root,'init','-b','main');git(root,'config','user.name','Fixture');git(root,'config','user.email','fixture@example.invalid')
    git(root,'remote','add','origin','https://example.invalid/cpu-fixture.git')
    sources=['src/hispa/training/v5_collector.py','src/hispa/training/prospective_collector.py',
             'src/hispa/training/v5_data.py','src/hispa/training/v5_continuation.py',
             'src/hispa/forensics/mitigation.py','src/hispa/artifacts/v5.py','src/hispa/governance/v5_protocol.py']
    for name in sources:
        target=root/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    state={'collector_training_authorized':True,'collector_qualification_authorized':False,
           'collection_authorized':False,'test_access_authorized':False}
    for relative in (v5.AUTHORIZATION_RELATIVE,v5.RUNTIME_MANIFEST_RELATIVE,v5.EXECUTION_ATTESTATION_RELATIVE,v5.PROTOCOL_LOCK_AUDIT_RELATIVE):
        path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(state,indent=2,sort_keys=True)+'\n' if relative==v5.AUTHORIZATION_RELATIVE else '{}',encoding='utf-8',newline='')
    protocol=root/'protocol/v5.0-draft';protocol.mkdir(parents=True);(protocol/'fixture.txt').write_text('fixture only')
    git(root,'add','.');git(root,'commit','-m','Initialize isolated stage fixture')
    monkeypatch.setattr(v5,'validate_v5_authorization',lambda *args:state)
    monkeypatch.setattr(v5,'validate_runtime_manifest',lambda *args:{'runtime_hash':'b'*64})
    monkeypatch.setattr(v5,'validate_execution_attestation',lambda *args:{'payload_hash':'c'*64})
    module=runpy.run_path(str(root/'src/hispa/training/v5_collector.py'))
    globals_=module['train_v5_collector'].__globals__
    monkeypatch.setitem(globals_,'validate_v5_authorization',lambda *args:state)
    def attest(location):
        assert not git(location,'status','--porcelain'), 'Runtime validation must see pristine original source'
        return {'schema_version':'route-b-v5-execution-runtime-attestation/v2','decision':'EXECUTION_RUNTIME_APPROVED',
                'scientific_evidence':False,'payload_hash':'c'*64,'execution_attestation_result':{'decision':'EXECUTION_RUNTIME_ATTESTED'}}
    monkeypatch.setitem(globals_,'_execution_attestation_record',attest)
    fixture=runpy.run_path(str(ROOT/'tests/prospective/test_v5_collector.py'))['_candidate_fixture']
    data_directory=tmp_path/'input';data_directory.mkdir();dataset,bootstrap=fixture(data_directory,monkeypatch)
    original_threads=torch.get_num_threads();torch.set_num_threads(1)
    try:
        reference=module['train_v5_collector'](root,dataset,bootstrap,tmp_path/'reference',run_id='20261004T120000Z',device='cpu')
        assert module['audit_training_run'](root,Path(reference['run_directory']))['decision']=='PASS'
        git(root,'add','evidence');git(root,'commit','-m','Record fixture reference for comparison')
        save=EpochContinuation.save;events=[]
        def interrupt(packet,epoch,*args):
            events.append((packet.binding['seed'],epoch));value=save(packet,epoch,*args)
            if packet.binding['seed']==core.LOCKED_TRAINING_SEEDS[1] and epoch==25:raise KeyboardInterrupt('fixture interrupted')
            return value
        monkeypatch.setattr(EpochContinuation,'save',interrupt)
        with pytest.raises(KeyboardInterrupt):
            module['train_v5_collector'](root,dataset,bootstrap,tmp_path/'interrupted',run_id='20261004T130000Z',device='cpu')
        completed_first=list(events);events.clear()
        def observe(packet,epoch,*args):events.append((packet.binding['seed'],epoch));return save(packet,epoch,*args)
        monkeypatch.setattr(EpochContinuation,'save',observe)
        finalize=v5.V5Run.finalize
        def interrupted_finalization(run,*args,**kwargs):
            raise KeyboardInterrupt('fixture stops after decision and private manifest were saved')
        monkeypatch.setattr(v5.V5Run,'finalize',interrupted_finalization)
        with pytest.raises(KeyboardInterrupt):
            module['train_v5_collector'](root,dataset,bootstrap,tmp_path/'interrupted',run_id='20261004T130000Z',device='cpu',resume=True)
        assert events==[(core.LOCKED_TRAINING_SEEDS[1],i) for i in range(26,501)]
        events.clear()
        monkeypatch.setattr(v5.V5Run,'finalize',finalize)
        def prohibited_training(*args,**kwargs):
            raise AssertionError('finalization-only must never train')
        monkeypatch.setitem(globals_,'train_bounded_collector',prohibited_training)
        checkpoint=tmp_path/'interrupted/selected_collector.pth'
        original_checkpoint=checkpoint.read_bytes()
        checkpoint.write_bytes(b'fixture corrupt selected checkpoint')
        with pytest.raises(module['V5CollectorTrainingError'],match='existing selected checkpoint differs'):
            module['train_v5_collector'](root,dataset,bootstrap,tmp_path/'interrupted',run_id='20261004T130000Z',device='cpu',resume=True,finalize_only=True)
        assert checkpoint.read_bytes()==b'fixture corrupt selected checkpoint'
        checkpoint.write_bytes(original_checkpoint)
        decision_path=root/'evidence/v5/collector_training/runs/20261004T130000Z/training_decision.json'
        decision_before=decision_path.read_bytes()
        private_manifest=tmp_path/'interrupted/private_training_manifest.json'
        manifest_before=private_manifest.read_bytes()
        result=module['train_v5_collector'](root,dataset,bootstrap,tmp_path/'interrupted',run_id='20261004T130000Z',device='cpu',resume=True,finalize_only=True)
        assert events==[]
        assert decision_path.read_bytes()==decision_before
        assert private_manifest.read_bytes()==manifest_before
        assert checkpoint.read_bytes()==original_checkpoint
        assert result['run_id']=='20261004T130000Z'
        assert module['audit_training_run'](root,Path(result['run_directory']))['decision']=='PASS'
        assert completed_first[:501]==[(core.LOCKED_TRAINING_SEEDS[0],i) for i in range(501)]
        assert events==[]
        exclude={'run_id','run_directory','private_output'}
        assert {k:v for k,v in result.items() if k not in exclude}=={k:v for k,v in reference.items() if k not in exclude}
        assert (tmp_path/'interrupted/selected_collector.pth').read_bytes()==(tmp_path/'reference/selected_collector.pth').read_bytes()
    finally:torch.set_num_threads(original_threads)

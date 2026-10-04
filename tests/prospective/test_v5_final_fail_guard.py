"""A finalized bounded FAIL stops real producers, but remains auditable."""
import importlib
import inspect
import json
import subprocess

import pytest

from hispa.artifacts import v5

STAGES=[('collector_training','hispa.training.v5_collector','train_v5_collector'),
('collector_qualification','hispa.collection.v5_qualification','qualify_v5_collector'),
('collection','hispa.collection.v5_collection','collect_v5_dataset'),
('phase1','hispa.pipeline.v5_d1','run_d1'),('parity','hispa.pipeline.v5_g0a','run_g0a'),
('reference','hispa.pipeline.v5_g0b','run_g0b'),('g1','hispa.pipeline.v5_g1','run_g1'),
('g2','hispa.pipeline.v5_g2','run_g2'),('g3','hispa.pipeline.v5_g3','run_g3'),
('g4','hispa.pipeline.v5_g4','run_g4')]


def git(root,*args):
    subprocess.run(['git',*args],cwd=root,check=True,capture_output=True)


@pytest.fixture
def failed_run(tmp_path,monkeypatch):
    def create(stage):
        root=tmp_path/'repo';root.mkdir()
        git(root,'init','-b','main');git(root,'config','user.name','Fixture');git(root,'config','user.email','fixture@example.invalid')
        source=root/'fixture.py';source.write_text('fixture_only=True\n')
        protocol=root/'protocol/v5.0-draft';protocol.mkdir(parents=True);(protocol/'fixture').write_text('fixture')
        gates={'collector_training':('collector_training_authorized','collector_qualification_authorized'),
               'collector_qualification':('collector_qualification_authorized','collection_authorized'),
               'collection':('collection_authorized','phase1_authorized'),
               'phase1':('phase1_authorized','parity_authorized'), 'parity':('parity_authorized','reference_authorized'),
               'reference':('reference_authorized','g0_authorized'), 'g1':('g1_authorized','training_authorized'),
               'g2':('training_authorized','history_authorized'), 'g3':('history_authorized','attack_validation_authorized'),
               'g4':('attack_validation_authorized','test_access_authorized')}
        current,next_gate=gates[stage]
        state={current:True,next_gate:False,'test_access_authorized':False}
        for relative in (v5.AUTHORIZATION_RELATIVE,v5.RUNTIME_MANIFEST_RELATIVE,v5.EXECUTION_ATTESTATION_RELATIVE,v5.PROTOCOL_LOCK_AUDIT_RELATIVE):
            path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(state,indent=2,sort_keys=True)+'\n' if relative==v5.AUTHORIZATION_RELATIVE else '{}',encoding='utf-8',newline='')
        monkeypatch.setattr(v5,'validate_v5_authorization',lambda *args:state)
        monkeypatch.setattr(v5,'validate_runtime_manifest',lambda *args:{'runtime_hash':'b'*64})
        monkeypatch.setattr(v5,'validate_execution_attestation',lambda *args:{'payload_hash':'c'*64})
        git(root,'add','.');git(root,'commit','-m','Initialize isolated failure fixture')
        run=v5.V5Run.create(root,stage,producer_command='fixture-only',scientific_evidence=False,
                            source_files=[source],run_id='20261004T120000Z')
        run.finalize('FAIL')
        return root,run,source
    return create


@pytest.mark.parametrize('stage,module,function',STAGES)
def test_real_producer_stops_before_private_inputs_or_computation(failed_run,stage,module,function):
    root,run,_=failed_run(stage)
    producer=getattr(importlib.import_module(module),function)
    arguments={'root':root}
    for name,parameter in inspect.signature(producer).parameters.items():
        if name!='root' and parameter.default is inspect.Parameter.empty:
            arguments[name]=root/'deliberately_missing_private_input'
    before={p.name:p.read_bytes() for p in run.directory.iterdir()}
    with pytest.raises(v5.V5ArtifactError,match='finalized scientific FAIL'):
        producer(**arguments)
    assert v5.audit_v5_run(root,run.directory,expected_stage=stage)['decision']=='FAIL'
    assert {p.name:p.read_bytes() for p in run.directory.iterdir()}==before


def test_new_run_cannot_bypass_entry_point_guard(failed_run):
    root,_,source=failed_run('g2')
    with pytest.raises(v5.V5ArtifactError,match='finalized scientific FAIL'):
        v5.V5Run.create(root,'g2',producer_command='fixture-only',scientific_evidence=False,
                        source_files=[source],run_id='20261004T130000Z')
    assert not (root/'evidence/v5/g2/runs/20261004T130000Z').exists()
"""No-science behavioral tests for every prospective stage's operational shell."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from hispa.artifacts import v5_custody
from hispa.artifacts.v5_notebook_operations import preserve_private_payload, scientific_notebook_result
from hispa.runtime.v5_stage_clone import reuse_managed_stage_clone

ROOT=Path(__file__).resolve().parents[2]
STAGES=(('COLLECTOR_TRAINING','collector_training','C1'),('COLLECTOR_QUALIFICATION','collector_qualification','C2'),('DATASET_COLLECTION','collection','C3'),('D1_PHASE1','phase1','D1'),('G0A_PARITY','parity','G0A'),('G0B_REFERENCE','reference','G0B'),('G1_MAMBA_FIDELITY','g1','G1'),('G2_MAMBA_COMPETENCE','g2','G2'),('G3_HISTORY','g3','G3'),('G4_ATTACK','g4','G4'))


@pytest.fixture
def managed_clone(tmp_path,monkeypatch):
    root=tmp_path/'repo';(root/'.git').mkdir(parents=True)
    home=tmp_path/'managed';(home/'env').mkdir(parents=True)
    monkeypatch.setattr(sys,'prefix',str(home/'env'))
    monkeypatch.setenv('HISPA_V5_MANAGED','1')
    record={'decision':'MANAGED_RUNTIME_PREPARED','python':sys.executable,'source_commit':'a'*40}
    (home/'prepared.json').write_text(json.dumps(record))
    values={('status','--porcelain=v1','--untracked-files=all'):'',('remote','get-url','origin'):'https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git',('branch','--show-current'):'main',('rev-parse','HEAD'):'a'*40}
    def check_output(command,**kwargs):
        assert command[0]=='git'
        return values[tuple(command[1:])]+'\n'
    monkeypatch.setattr(subprocess,'check_output',check_output)
    return root,home,record,values


@pytest.mark.parametrize('fault',[None,'native','dirty','branch','remote','source','recovery'])
def test_managed_clone_identity_is_checked(managed_clone,monkeypatch,fault):
    root,home,record,values=managed_clone
    if fault=='native':monkeypatch.delenv('HISPA_V5_MANAGED')
    if fault=='dirty':values[('status','--porcelain=v1','--untracked-files=all')]='?? unrelated'
    if fault=='branch':values[('branch','--show-current')]='wrong'
    if fault=='remote':values[('remote','get-url','origin')]='https://example.invalid/wrong'
    if fault=='source':record['source_commit']='b'*40;(home/'prepared.json').write_text(json.dumps(record))
    if fault=='recovery':(home/'recovery-002.json').write_text('{}')
    if fault is None:assert reuse_managed_stage_clone(root) is True
    else:
        with pytest.raises(RuntimeError):reuse_managed_stage_clone(root)
    assert reuse_managed_stage_clone(root.parent/'absent') is False


@pytest.mark.parametrize('suffix',[s[0] for s in STAGES[3:]])
def test_actual_downstream_bootstrap_accepts_launcher_clone(managed_clone,monkeypatch,suffix):
    root,home,_,_=managed_clone
    class BeforeScience(Exception):pass
    def mapped(value):
        if str(value).startswith('/kaggle/working/Research-Work-'):return root
        if str(value).startswith('/kaggle/working/'):return home/Path(value).name
        return Path(value)
    def run(command,**kwargs):
        assert any('v5_kaggle_bootstrap.py' in str(part) for part in command),command
        raise BeforeScience
    monkeypatch.setattr(subprocess,'run',run)
    monkeypatch.setitem(sys.modules,'pathlib',SimpleNamespace(Path=mapped))
    monkeypatch.setitem(sys.modules,'IPython.display',SimpleNamespace(FileLink=lambda path:path,display=lambda *args:None))
    monkeypatch.setitem(sys.modules,'kaggle_secrets',SimpleNamespace(UserSecretsClient=lambda:SimpleNamespace(get_secret=lambda name:'fixture-only')))
    notebook=json.loads((ROOT/'notebooks/prospective'/f'KAGGLE_V5_{suffix}.ipynb').read_text())
    source=next(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    with pytest.raises(BeforeScience):exec(compile(source,suffix,'exec'),{})


@pytest.mark.parametrize('suffix,stage,label',STAGES)
@pytest.mark.parametrize('fault',[None,'science_fail','packaging','delivery','audit'])
def test_each_notebook_terminal_preserves_science(tmp_path,monkeypatch,capsys,suffix,stage,label,fault):
    root=tmp_path/'repo';run=root/'evidence/v5'/stage/'runs/20261004T010203Z';run.mkdir(parents=True)
    custody=tmp_path/f'custody-{stage}';payload=custody/'payload';payload.mkdir(parents=True)
    checkpoint=payload/'checkpoint.pth';checkpoint.write_bytes(b'fixture immutable payload')
    if fault=='packaging':
        def broken(*args,**kwargs):raise OSError('fixture disk full')
        monkeypatch.setattr(v5_custody,'package_private_payload',broken)
    preservation=preserve_private_payload(payload,custody,archive_filename='fixture.zip')
    delivery={'delivery_status':'INVALID_EVIDENCE' if fault=='audit' else 'DELIVERY_PENDING' if fault=='delivery' else 'VERIFIED','public_evidence_commit':None if fault in ('audit','delivery') else 'b'*40}
    scientific='FAIL' if fault=='science_fail' else 'PASS'
    result=scientific_notebook_result(root,stage=stage,run_directory=run,scientific_decision=scientific,delivery=delivery,preservation=preservation,source_commit='a'*40)
    assert result['decision']==('INVALID' if fault=='audit' else scientific+'_PENDING_CUSTODY')
    assert result['scientific_decision']==scientific and result['successor_authorized'] is False
    assert result['public_decision_path'].startswith(f'evidence/v5/{stage}/runs/')
    assert result['custody_status']==('CUSTODY_INCOMPLETE' if fault=='packaging' else 'AWAITING_FINAL_EXPORT_AND_DATASET')
    assert checkpoint.read_bytes()==b'fixture immutable payload'
    assert json.loads(Path(result['operator_result_path']).read_text())==result
    monkeypatch.setitem(sys.modules,'IPython.display',SimpleNamespace(FileLink=lambda path:path,display=lambda *args:None))
    # Execute the actual generated terminal, rather than only checking source strings.
    nb=json.loads((ROOT/'notebooks/prospective'/f'KAGGLE_V5_{suffix}.ipynb').read_text())
    cell_source=''.join(nb['cells'][-1]['source'])
    marker='# V5_RECOVERABLE_TERMINAL_RESULT'
    tail=cell_source[cell_source.index(marker):]
    import textwrap
    # The C1 cell is indented by its prerequisite guard.
    lines=tail.splitlines();tail=lines[0]+'\n'+textwrap.dedent('\n'.join(lines[1:]))
    exec(compile(tail,label,'exec'),{'ROOT':root,'RUN_DIRECTORY':run,'RESULT':{'decision':scientific},'DELIVERY':delivery,'PRESERVATION':preservation,'SOURCE_COMMIT':'a'*40,'json':json})
    terminal=next(line for line in capsys.readouterr().out.splitlines() if line.startswith(f'HISPA_{label}_RESULT_JSON='))
    assert json.loads(terminal.split('=',1)[1])==result


@pytest.mark.parametrize('duplicate',[False,True])
def test_c3_private_handoff_ambiguity_is_not_silently_overwritten(tmp_path,monkeypatch,duplicate):
    from hispa.artifacts.records import sha256_file
    from hispa.governance import v5_protocol
    from hispa.training import v5_collector
    from hispa.collection import v5_qualification
    import hispa.cli.validate_repository as validator
    root=tmp_path/'repo';inputs=tmp_path/'input';inputs.mkdir()
    decisions={}
    for stage,name in [('collector_training','training'),('collector_qualification','qualification')]:
        run=root/'evidence/v5'/stage/'runs/20261004T010203Z';run.mkdir(parents=True)
        p=run/(name+'_decision.json');p.write_text('{}');decisions[stage]=p
        folder=inputs/stage;folder.mkdir()
        (folder/'private_handoff.json').write_text(json.dumps({'schema_version':'hispa-v5-private-handoff/v2','stage':stage,'run_id':run.name}))
    if duplicate:
        folder=inputs/'duplicate';folder.mkdir();(folder/'private_handoff.json').write_bytes((inputs/'collector_training/private_handoff.json').read_bytes())
    state={'collection_authorized':True,'phase1_authorized':False,'test_access_authorized':False,'collector_qualification_evidence_sha256':sha256_file(decisions['collector_training']),'collection_evidence_sha256':sha256_file(decisions['collector_qualification'])}
    for stage,decision in decisions.items():
        receipt=v5_custody.custody_receipt_path(root,stage,decision.parent.name)
        receipt.parent.mkdir(parents=True,exist_ok=True)
        receipt.write_text(json.dumps({'public_decision_path':decision.relative_to(root).as_posix()}))
        state[stage+'_custody_sha256']=sha256_file(receipt)
    # This fixture tests mounted handoff ambiguity; the real hash/run resolver
    # still runs, while the unrelated Git publication audit is isolated.
    monkeypatch.setattr(v5_custody,'validate_public_custody_receipt',lambda root,**kwargs:{'public_decision_path':decisions[kwargs['stage']].relative_to(root).as_posix()})
    monkeypatch.setattr(v5_custody,'committed_custody_receipt_sha256',lambda root,stage,run_id:sha256_file(v5_custody.custody_receipt_path(root,stage,run_id)))
    monkeypatch.setattr(validator,'main',lambda:0)
    monkeypatch.setattr(v5_protocol,'validate_v5_authorization',lambda root:state)
    monkeypatch.setattr(v5_protocol,'attest_execution_runtime',lambda root:{})
    monkeypatch.setattr(v5_collector,'audit_training_run',lambda *args:{'selected':{'checkpoint_sha256':'a'*64}})
    monkeypatch.setattr(v5_qualification,'audit_qualification_run',lambda *args:{'decision':'PASS'})
    called=[]
    def validate(*args,**kwargs):called.append(kwargs['stage']);return {'required_private_input':str(tmp_path/'selected_collector.pth')}
    monkeypatch.setattr(v5_custody,'validate_successor_private_input',validate)
    def mapped(value):return inputs if str(value)=='/kaggle/input' else Path(value)
    nb=json.loads((ROOT/'notebooks/prospective/KAGGLE_V5_DATASET_COLLECTION.ipynb').read_text())
    namespace={'ROOT':root,'Path':mapped,'EXPECTED':{},'json':json}
    if duplicate:
        with pytest.raises(RuntimeError,match='ambiguous'):exec(''.join(nb['cells'][2]['source']),namespace)
        assert called==[]
    else:
        exec(''.join(nb['cells'][2]['source']),namespace)
        assert called==['collector_training','collector_qualification']


@pytest.mark.parametrize('fault',['wrong_normalization','ambiguous'])
def test_g3_rejects_unbound_or_ambiguous_d1_before_inputs(tmp_path,monkeypatch,fault):
    from hispa.artifacts.records import sha256_file
    from hispa.governance import v5_protocol
    root=tmp_path/'repo';run=root/'evidence/v5/g2/runs/20261004T010203Z';run.mkdir(parents=True)
    decision=run/'g2_decision.json';decision.write_text('{}')
    (run/'input_binding.json').write_text(json.dumps({'dataset_sha256':'a'*64,'normalization_statistics_sha256':'b'*64}))
    for index in range(2 if fault=='ambiguous' else 1):
        d1=root/'evidence/v5/phase1/runs'/f'20261004T01020{index}Z';d1.mkdir(parents=True)
        (d1/'phase1_decision.json').write_text('{}')
        (d1/'dataset_binding.json').write_text(json.dumps({'accepted_dataset_sha256':'a'*64}))
        (d1/'normalization_manifest.json').write_text(json.dumps({'private_statistics_sha256':'b'*64 if fault=='ambiguous' else 'c'*64}))
    monkeypatch.setattr(v5_protocol,'validate_v5_authorization',lambda root:{'history_authorized':True,'attack_validation_authorized':False,'test_access_authorized':False,'history_evidence_sha256':sha256_file(decision)})
    def rejected(*args,**kwargs):raise AssertionError('private data must not be opened')
    monkeypatch.setattr(v5_custody,'validate_successor_private_input',rejected)
    nb=json.loads((ROOT/'notebooks/prospective/KAGGLE_V5_G3_HISTORY.ipynb').read_text())
    with pytest.raises(RuntimeError,match='missing or ambiguous'):
        exec(''.join(nb['cells'][2]['source']),{'ROOT':root,'Path':Path,'json':json})


def test_all_scientific_notebook_arguments_match_real_cli_parsers(monkeypatch):
    import argparse
    import ast
    from hispa.cli import v5_collector, v5_pipeline
    collector=v5_collector.build_parser()
    class CapturedParser(Exception):pass
    parsers=[]
    def capture(self,*args,**kwargs):parsers.append(self);raise CapturedParser
    monkeypatch.setattr(argparse.ArgumentParser,'parse_args',capture)
    with pytest.raises(CapturedParser):v5_pipeline.main([])
    def commands(parser):return next(a.choices for a in parser._actions if isinstance(a,argparse._SubParsersAction))
    cli={'hispa.cli.v5_collector':commands(collector),'hispa.cli.v5_pipeline':commands(parsers[0])}
    verified=0
    for suffix,_,_ in STAGES:
        nb=json.loads((ROOT/'notebooks/prospective'/f'KAGGLE_V5_{suffix}.ipynb').read_text())
        source='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        for node in ast.walk(ast.parse(source)):
            if not (isinstance(node,ast.Assign) and isinstance(node.value,ast.List) and any(isinstance(t,ast.Name) and t.id=='command' for t in node.targets)):continue
            strings=[x.value for x in node.value.elts if isinstance(x,ast.Constant) and isinstance(x.value,str)]
            modules=[x for x in strings if x in cli]
            if not modules:continue
            commands_for_module=cli[modules[0]]
            sub=next(x for x in strings if x in commands_for_module)
            options={o for action in commands_for_module[sub]._actions for o in action.option_strings}|{'--root'}
            assert {x for x in strings if x.startswith('--')}<=options,suffix
            required={a.option_strings[0] for a in commands_for_module[sub]._actions if a.required}
            assert required<=set(strings),suffix
            verified+=1
    assert verified==10

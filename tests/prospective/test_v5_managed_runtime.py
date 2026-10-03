import io,json,runpy,sys,types
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[2]

def runtime():
    return runpy.run_path(str(ROOT/'scripts/v5_managed_runtime.py'))

def test_download_checksum_blocks_extraction(tmp_path,monkeypatch):
    m=runtime()
    monkeypatch.setattr(m['urllib'].request,'urlopen',lambda *a,**k:io.BytesIO(b'corrupt archive'))
    with pytest.raises(RuntimeError,match='checksum mismatch'):
        m['download_python'](tmp_path/'python.tar.gz')
    assert not (tmp_path/'interpreter').exists()

def test_existing_runtime_is_preserved(tmp_path,monkeypatch):
    m=runtime(); home=tmp_path/'runtime';home.mkdir();(home/'evidence').write_text('preserve')
    monkeypatch.setattr(m['platform'],'system',lambda:'Linux')
    monkeypatch.setattr(m['platform'],'machine',lambda:'x86_64')
    with pytest.raises(RuntimeError,match='existing runtime is preserved'):
        m['prepare'](ROOT,home)
    assert (home/'evidence').read_text()=='preserve'

def test_managed_overlay_retains_scientific_versions():
    def pins(name):
        return set(x for x in (ROOT/'requirements'/name).read_text().splitlines() if x and not x.startswith('#'))
    old=pins('v5-kaggle.constraints.txt');new=pins('v5-managed.constraints.txt')
    assert old-new=={'huggingface-hub==1.11.0','setuptools==81.0.0'}
    assert new-old=={'huggingface-hub==0.36.0','setuptools==80.9.0'}
    install=pins('v5-managed.install.txt')
    assert 'transformers==4.57.6' in install and 'torch==2.10.0+cu128' in install
    assert all(x in install for x in new if not x.startswith(('robosuite==','robomimic==')))

@pytest.mark.parametrize('stage',['RELEASE_CERTIFICATION','RUNTIME_BASELINE','COLLECTOR_TRAINING'])
def test_managed_worker_preserves_cell_state_and_clears_secrets(tmp_path,monkeypatch,stage):
    m=runpy.run_path(str(ROOT/'scripts/v5_managed_worker.py'))
    monkeypatch.setattr(sys,'version_info',(3,12,13))
    fake=types.ModuleType('IPython');fake.display=types.SimpleNamespace(FileLink=type('FileLink',(),{}),HTML=type('HTML',(),{}),display=lambda *a:None)
    monkeypatch.setitem(sys.modules,'IPython',fake)
    monkeypatch.setitem(sys.modules,'kaggle_secrets',types.ModuleType('kaggle_secrets'))
    monkeypatch.setenv('PATH','fixture-path');monkeypatch.setenv('HISPA_V5_MANAGED','0');monkeypatch.setenv('PYTHONPATH','')
    monkeypatch.setattr(sys,'path',list(sys.path))
    path=tmp_path/'notebooks/prospective';path.mkdir(parents=True)
    cells=[{'cell_type':'code','source':["from kaggle_secrets import UserSecretsClient\nx=UserSecretsClient().get_secret('GITHUB_TOKEN')\n"]},
           {'cell_type':'code','source':["assert x=='fixture-token'\nraise RuntimeError('fixture stop')\n"]}]
    (path/f'KAGGLE_V5_{stage}.ipynb').write_text(json.dumps({'cells':cells}))
    secrets={'GITHUB_TOKEN':'fixture-token'}
    if stage=='RUNTIME_BASELINE':secrets.update(KAGGLE_API_TOKEN='fixture-kaggle',HISPA_KAGGLE_OWNER='fixture-owner')
    with pytest.raises(RuntimeError,match='fixture stop'):m['execute'](tmp_path,stage,secrets)
    assert secrets=={}

def test_scientific_worker_rejects_storage_secrets_before_execution(tmp_path,monkeypatch):
    m=runpy.run_path(str(ROOT/'scripts/v5_managed_worker.py'))
    monkeypatch.setattr(sys,'version_info',(3,12,13))
    with pytest.raises(ValueError,match='incorrect secret set'):
        m['execute'](tmp_path,'COLLECTOR_TRAINING',{'GITHUB_TOKEN':'fixture','KAGGLE_API_TOKEN':'fixture'})

def test_all_twelve_managed_notebooks_compile_and_use_process_isolation():
    paths=list((ROOT/'notebooks/prospective').glob('KAGGLE_V5_MANAGED_*.ipynb'))
    assert len(paths)==12
    for path in paths:
        nb=json.loads(path.read_text());cells=[c for c in nb['cells'] if c['cell_type']=='code']
        assert len(cells)==2
        for c in cells:
            assert c['outputs']==[] and c['execution_count'] is None
            compile(''.join(c['source']),str(path),'exec')
        source=''.join(''.join(c['source']) for c in cells)
        assert 'start_new_session=True' in source and 'os.killpg' in source
        assert "secrets.clear()" in source and "worker.stdin.write" in source
        assert 'require_v5_python()' not in source
        assert "'--stage',STAGE" in source

def test_managed_bootstrap_checks_bindings_without_reinstall(tmp_path,monkeypatch):
    import hashlib
    m=runpy.run_path(str(ROOT/'scripts/v5_kaggle_bootstrap.py'))
    monkeypatch.setenv('HISPA_V5_MANAGED','1')
    monkeypatch.setattr(sys,'prefix',str(tmp_path/'env'))
    requirements=tmp_path/'requirements';requirements.mkdir()
    (requirements/'v5-kaggle.constraints.txt').write_text('immutable')
    record={'decision':'MANAGED_RUNTIME_PREPARED','python':sys.executable,'source_commit':'a'*40}
    for field,name in [('constraints_sha256','v5-managed.constraints.txt'),('requirements_sha256','v5-managed.install.txt')]:
        (requirements/name).write_text('fixture-pins')
        record[field]=hashlib.sha256(b'fixture-pins').hexdigest()
    marker=tmp_path/'prepared.json';marker.write_text(json.dumps(record))
    monkeypatch.setitem(m['run'].__globals__,'_validate_base_image',lambda root:None)
    calls=[]
    monkeypatch.setitem(m['run'].__globals__,'_run',lambda root,args,stage:calls.append(args))
    monkeypatch.setattr(m['subprocess'],'check_output',lambda *a,**kw:'a'*40)
    monkeypatch.setattr(sys,'path',list(sys.path))
    m['run'](tmp_path)
    assert calls==[[sys.executable,'-m','pip','check']]
    record['source_commit']='b'*40;marker.write_text(json.dumps(record))
    with pytest.raises(RuntimeError,match='advanced'):m['run'](tmp_path)
    record['source_commit']='a'*40;record['constraints_sha256']='c'*64;marker.write_text(json.dumps(record))
    with pytest.raises(RuntimeError,match='bind this source'):m['run'](tmp_path)

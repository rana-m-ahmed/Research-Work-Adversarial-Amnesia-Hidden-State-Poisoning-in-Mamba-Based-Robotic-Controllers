import base64
import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from hispa.runtime import v5_build

ROOT=Path(__file__).resolve().parents[2]


def fixture_toolchain(tmp_path,monkeypatch):
    gcc=tmp_path/'gcc';gxx=tmp_path/'g++'
    gcc.touch();gxx.touch()
    include=tmp_path/'include/python3.12';include.mkdir(parents=True);(include/'Python.h').touch()
    for header in ('input.h','input-event-codes.h','uinput.h'):
        path=tmp_path/'include/linux'/header;path.parent.mkdir(exist_ok=True);path.touch()
    monkeypatch.setattr(v5_build.shutil,'which',lambda *a,**kw:'/usr/bin/cmake')
    monkeypatch.setattr(v5_build.shutil,'disk_usage',lambda *a:SimpleNamespace(free=20*1024**3))
    def output(args,**kwargs):
        if '-dumpfullversion' in args:return '13.3.0'
        return json.dumps({'prefix':str(tmp_path),'version':[3,12,13],'suffix':'.so','stale_include':'/install/include/python3.12'})
    monkeypatch.setattr(v5_build.subprocess,'check_output',output)
    return {'gcc':str(gcc),'gxx':str(gxx),'headers':tmp_path/'include'}


def test_actual_headers_and_gcc_override_stale_config(tmp_path,monkeypatch):
    options=fixture_toolchain(tmp_path,monkeypatch)
    monkeypatch.setenv('LD_LIBRARY_PATH','/usr/local/cuda/lib64')
    monkeypatch.setenv('CC','clang -pthread')
    env,record=v5_build.build_environment(Path(sys.executable),tmp_path,**options)
    assert env['CC']==options['gcc'] and env['LDSHARED']==options['gcc']+' -shared'
    assert env['CPPFLAGS']=='-I'+str(tmp_path/'include/python3.12')
    assert env['LD_LIBRARY_PATH']=='/usr/local/cuda/lib64'
    assert record['actual_include']!='/install/include/python3.12'


@pytest.mark.parametrize('missing',['gcc','g++','Python.h','input.h','input-event-codes.h','uinput.h'])
def test_missing_native_prerequisites_fail(tmp_path,monkeypatch,missing):
    options=fixture_toolchain(tmp_path,monkeypatch)
    path=tmp_path/missing if missing in ('gcc','g++') else tmp_path/'include'/('python3.12' if missing=='Python.h' else 'linux')/missing
    path.unlink()
    with pytest.raises(RuntimeError,match='absent'):
        v5_build.build_environment(Path(sys.executable),tmp_path,**options)


@pytest.mark.parametrize('version',['5.5.0','8.5.0','15.1.0','unrecognized'])
def test_unsupported_compiler_version(tmp_path,monkeypatch,version):
    options=fixture_toolchain(tmp_path,monkeypatch)
    monkeypatch.setattr(v5_build.subprocess,'check_output',lambda *a,**kw:version)
    with pytest.raises(RuntimeError,match='Unsupported GCC'):
        v5_build.build_environment(Path(sys.executable),tmp_path,**options)


def test_storage_fails_before_compilation_or_download(tmp_path,monkeypatch):
    options=fixture_toolchain(tmp_path,monkeypatch)
    monkeypatch.setattr(v5_build.shutil,'disk_usage',lambda *a:SimpleNamespace(free=1024))
    with pytest.raises(RuntimeError,match='before downloads'):
        v5_build.build_environment(Path(sys.executable),tmp_path,**options)


@pytest.fixture
def cuda_fixture(tmp_path):
    home=tmp_path/'env'
    subprocess.run([sys.executable,'-m','venv','--without-pip',str(home)],check=True)
    python=home/('Scripts/python.exe' if sys.platform=='win32' else 'bin/python')
    site=Path(subprocess.check_output([str(python),'-c','import sysconfig;print(sysconfig.get_path("purelib"))'],text=True).strip())
    payload=site/'nvidia_fixture.bin';payload.write_bytes(b'verified executable')
    metadata=site/'nvidia_fixture-1.0.dist-info';metadata.mkdir()
    (metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: nvidia-fixture\nVersion: 1.0\n')
    checksum=base64.urlsafe_b64encode(hashlib.sha256(payload.read_bytes()).digest()).decode().rstrip('=')
    (metadata/'RECORD').write_text(f'nvidia_fixture.bin,sha256={checksum},19\nnvidia_fixture-1.0.dist-info/RECORD,,\n')
    root=tmp_path/'repo';(root/'requirements').mkdir(parents=True)
    (root/'requirements/v5-managed.install.txt').write_text('nvidia-fixture==1.0\n')
    return python,root,payload,metadata


@pytest.mark.parametrize('damage',[None,'corrupt','missing','version','record'])
def test_cuda_reuse_checks_payload_not_only_versions(cuda_fixture,damage):
    python,root,payload,metadata=cuda_fixture
    if damage=='corrupt':payload.write_bytes(b'wrong')
    if damage=='missing':payload.unlink()
    if damage=='version':(metadata/'METADATA').write_text('Metadata-Version: 2.1\nName: nvidia-fixture\nVersion: 2.0\n')
    if damage=='record':(metadata/'RECORD').unlink()
    runtime=runpy.run_path(str(ROOT/'scripts/v5_managed_runtime.py'))
    if damage:
        with pytest.raises(RuntimeError,match='cannot be reused'):runtime['verify_cuda_installation'](python,root)
    else:assert runtime['verify_cuda_installation'](python,root)['nvidia-fixture']['files']==1


def test_setup_recovery_reuses_cuda_and_cannot_prepare_stage(tmp_path,monkeypatch):
    runtime=runpy.run_path(str(ROOT/'scripts/v5_managed_runtime.py'))
    globals_=runtime['recover_setup'].__globals__
    root=tmp_path/'repo';root.mkdir();home=tmp_path/'managed';home.mkdir()
    calls=[]
    def native_fixture(*args, **kwargs):
        calls.append('native')
        attempt=home/'native'/str(calls.count('native'))
        attempt.mkdir(parents=True)
        (attempt/'native-payload-files.json').write_text(json.dumps({'packages':{
            'fixture':{'version':'1','payload_sha256':'a'*64,'files':{'payload':{'sha256':'a'*64,'size_bytes':1,'is_elf':False}}}}}))
        return attempt
    for name,replacement in {
        'digest':lambda *a:runtime['PYTHON_SHA256'],
        'hardware':lambda:None,'require_space':lambda *a:None,
        'verify_cuda_installation':lambda *a:{'torch':'verified'},
        'native_preflight':native_fixture,
        'install_dependencies':lambda *a,**kw:calls.append('dependencies') if kw['reuse_cuda'] else pytest.fail('Recovery must plan CUDA reuse'),
        'command':lambda home,name,args:calls.append(name),
    }.items():monkeypatch.setitem(globals_,name,replacement)
    monkeypatch.setattr(runtime['subprocess'],'check_output',lambda *a,**kw:'a'*40)
    runtime['recover_setup'](root,home)
    assert calls==['recovery-python','native','native','dependencies','recovery-gpu']
    assert json.loads((home/'native-reproducibility-001.json').read_text())['decision']=='NATIVE_PAYLOAD_REPRODUCIBLE'
    assert not (home/'prepared.json').exists()
    record=json.loads((home/'recovery-001.json').read_text())
    assert record['decision']=='SETUP_RECOVERY_PASS' and not record['release_certification_approved']
    runtime['recover_setup'](root,home)
    assert (home/'recovery-002.json').exists()


def test_recovery_notebook_is_output_free_and_setup_only():
    notebook=json.loads((ROOT/'notebooks/recovery/HISPA_V5_SETUP_RECOVERY.ipynb').read_text())
    cells=[c for c in notebook['cells'] if c['cell_type']=='code']
    assert len(cells)==1
    source=''.join(cells[0]['source']);compile(source,'recovery','exec')
    assert not cells[0]['outputs'] and cells[0]['execution_count'] is None
    assert "'recover-setup'" in source and '--ff-only' in source
    assert 'v5_managed_worker.py' not in source


@pytest.mark.parametrize('candidate',['torch','torchvision','triton','nvidia_cublas_cu12','h5py'])
def test_recovery_plan_rejects_cuda_reinstallation_before_mutation(tmp_path,monkeypatch,candidate):
    runtime=runpy.run_path(str(ROOT/'scripts/v5_managed_runtime.py'))
    calls=[]
    def command(home,name,args):
        calls.append(name)
        if name=='recovery-dependency-plan':
            Path(args[args.index('--report')+1]).write_text(json.dumps({'install':[{'metadata':{'name':candidate}}]}))
    monkeypatch.setitem(runtime['install_dependencies'].__globals__,'command',command)
    if candidate!='h5py':
        with pytest.raises(RuntimeError,match='reinstall a verified CUDA'):
            runtime['install_dependencies'](tmp_path,tmp_path,Path(sys.executable),reuse_cuda=True)
        assert calls==['recovery-dependency-plan']
    else:
        runtime['install_dependencies'](tmp_path,tmp_path,Path(sys.executable),reuse_cuda=True)
        assert calls==['recovery-dependency-plan','dependencies','project','dependency-check','robotics-imports']

import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest

from hispa.governance.v5_protocol import _runtime_payload_fingerprint
from hispa.runtime.v5_native_fingerprint import compare, distribution_record

ROOT = Path(__file__).resolve().parents[2]


def test_file_inventory_uses_the_exact_scientific_fingerprint(tmp_path):
    (tmp_path/'native.so').write_bytes(b'\x7fELF complete payload')
    (tmp_path/'diagnostic.yaml').write_text('random-name-sensitive diagnostic')
    (tmp_path/'x.dist-info').mkdir()
    (tmp_path/'x.dist-info/RECORD').write_text('installation metadata')
    dist=SimpleNamespace(version='1',files=[Path(n) for n in
                         ['native.so','diagnostic.yaml','x.dist-info/RECORD']],
                         locate_file=lambda name:tmp_path/name)
    record=distribution_record(dist)
    assert record['payload_sha256']==_runtime_payload_fingerprint(dist,'x')
    assert record['files']['native.so']['is_elf']
    assert 'diagnostic.yaml' in record['files']
    before={'packages':{'x':record}}
    (tmp_path/'native.so').write_bytes(b'\x7fELF changed payload')
    difference=compare(before,{'packages':{'x':distribution_record(dist)}})
    assert difference['decision']=='INVALID_NATIVE_REPRODUCIBILITY'
    assert difference['changed_packages']['x']['files'][0]['path']=='native.so'


def test_missing_payload_file_cannot_be_treated_as_reproducible(tmp_path):
    dist=SimpleNamespace(version='1',files=[Path('absent')],locate_file=lambda p:tmp_path/p)
    with pytest.raises(RuntimeError,match='missing'):
        distribution_record(dist)


def test_native_difference_stops_real_prepare_before_cuda_download(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[2]
    module=runpy.run_path(str(root/'scripts/v5_managed_runtime.py'))
    namespace=module['prepare'].__globals__
    monkeypatch.setattr(module['platform'],'system',lambda:'Linux')
    monkeypatch.setattr(module['platform'],'machine',lambda:'x86_64')
    monkeypatch.setitem(namespace,'download_python',lambda p:p.write_bytes(b'fixture'))
    class Archive:
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def extractall(self,*args,**kwargs):pass
    monkeypatch.setattr(module['tarfile'],'open',lambda *args,**kw:Archive())
    monkeypatch.setitem(namespace,'build_environment',lambda *a,**kw:({},{}))
    monkeypatch.setitem(namespace,'compile_probe',lambda *a:None)
    calls=[]
    monkeypatch.setitem(namespace,'command',lambda home,name,args:calls.append(name))
    attempts=[]
    def native(home,python,**kwargs):
        path=home/'native'/str(len(attempts)+1);path.mkdir(parents=True)
        record={'packages':{'egl-probe':{'version':'1.0.2','payload_sha256':str(len(attempts)),
                                       'files':{'diagnostic.yaml':{'sha256':str(len(attempts))}}}}}
        (path/'native-payload-files.json').write_text(json.dumps(record))
        attempts.append(path)
        return path
    monkeypatch.setitem(namespace,'native_preflight',native)
    with pytest.raises(RuntimeError,match='before CUDA downloads'):
        module['prepare'](root,tmp_path/'runtime',mode='install-only')
    assert len(attempts)==2
    assert not any(name.startswith('wheel-') or name=='dependencies' for name in calls)
    report=json.loads((tmp_path/'runtime/native-reproducibility-001.json').read_text())
    assert report['changed_packages']['egl-probe']['files'][0]['path']=='diagnostic.yaml'
    assert all((attempt/'native-payload-files.json').is_file() for attempt in attempts)

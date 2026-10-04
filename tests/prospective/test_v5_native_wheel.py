import csv
import hashlib
import io
from pathlib import Path
import zipfile

from hispa.runtime.v5_native_wheel import normalize_egl_wheel


def test_wheel_normalization_retains_and_hashes_all_binaries(tmp_path):
    outputs=[]
    for index in (1,2):
        root=tmp_path/str(index)
        source=tmp_path/f'original-{index}.whl'
        target=tmp_path/f'normalized-{index}.whl'
        with zipfile.ZipFile(source,'w') as wheel:
            wheel.writestr('egl_probe/build/Makefile2',f'PATH={root.resolve()}\n')
            wheel.writestr('egl_probe/build/CMakeFiles/CMakeOutput.log',f'{root.resolve()} TryCompile-ABC{index} cmTC_0{index} /tmp/ccRandom{index}.s\n')
            wheel.writestr('egl_probe/build/CMakeFiles/CMakeConfigureLog.yaml',f'events:\n  source: {root.resolve()}/TryCompile-ABC{index}\n  stdout: cmTC_0{index} /tmp/ccRandom{index}.s\n')
            # ELF bytes must never be normalized, excluded, or removed from RECORD.
            wheel.writestr('egl_probe/build/query_devices',b'\x7fELF/bin/tmp/ccBinary123.so')
            wheel.writestr('egl_probe/native.so',b'\x7fELF real executable')
            wheel.writestr('egl_probe/__init__.py','pass\n')
            wheel.writestr('egl_probe-1.0.2.dist-info/RECORD','')
        receipt=normalize_egl_wheel(source,target,root)
        assert receipt['all_files_retained'] and receipt['executable_bytes_unchanged']
        with zipfile.ZipFile(source) as before,zipfile.ZipFile(target) as after:
            assert set(before.namelist())==set(after.namelist())
            for name in ('egl_probe/build/query_devices','egl_probe/native.so'):
                assert before.read(name)==after.read(name)
            rows=list(csv.reader(io.StringIO(after.read('egl_probe-1.0.2.dist-info/RECORD').decode())))
            assert all(next(row for row in rows if row[0]==name)[1].startswith('sha256=') for name in ('egl_probe/build/query_devices','egl_probe/native.so'))
            outputs.append({n:hashlib.sha256(after.read(n)).hexdigest() for n in after.namelist()})
    assert outputs[0]==outputs[1]


def test_yaml_normalization_preserves_compiler_information_and_elf(tmp_path):
    root=tmp_path/'build'
    source=tmp_path/'original.whl'
    destination=tmp_path/'normalized.whl'
    with zipfile.ZipFile(source,'w') as wheel:
        wheel.writestr('egl_probe/build/CMakeFiles/CMakeConfigureLog.yaml',f'compiler: /usr/bin/gcc\nversion: 12.2.0\nsource: {root}/TryCompile-ab123Z\ncommand: cmTC_123ab /tmp/ccRandom123.o\n')
        wheel.writestr('egl_probe/build/query_devices',b'\x7fELF executable /tmp/ccNative456')
        wheel.writestr('egl_probe-1.0.2.dist-info/RECORD','')
    receipt=normalize_egl_wheel(source,destination,root)
    with zipfile.ZipFile(destination) as wheel:
        log=wheel.read('egl_probe/build/CMakeFiles/CMakeConfigureLog.yaml').decode()
        assert '/usr/bin/gcc' in log and '12.2.0' in log
        assert str(root) not in log and 'TryCompile-BUILD' in log and 'cmTC_BUILD' in log
        assert '/hispa-build/compiler-temporary' in log
        assert wheel.read('egl_probe/build/query_devices')==b'\x7fELF executable /tmp/ccNative456'
    assert receipt['executable_bytes_unchanged'] and receipt['all_files_retained']

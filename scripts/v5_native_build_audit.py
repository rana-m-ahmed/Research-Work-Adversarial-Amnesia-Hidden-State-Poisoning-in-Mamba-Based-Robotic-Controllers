"""Linux regression: missing Clang, stale headers, two independent payload builds."""
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from hispa.runtime.v5_build import build_environment, run_logged


def main():
    home=Path(sys.argv[1]).resolve()
    if shutil.which('clang') or shutil.which('clang++'):
        raise RuntimeError('Regression audit must run with no Clang installed')
    runtime=runpy.run_path(str(ROOT/'scripts/v5_managed_runtime.py'))
    python=runtime['prepare'](ROOT,home,'interpreter-only')
    command=runtime['command']
    command(home,'audit-build-tools',[str(python),'-m','pip','install','pip==25.3','setuptools==80.9.0','wheel==0.48.0','packaging==26.1','cmake==3.31.10'])
    command(home,'audit-fingerprint-prerequisites',[str(python),'-m','pip','install','numpy==2.0.2'])
    # Original setuptools command fails on the interpreter's configured Clang.
    fixture=home/'original';fixture.mkdir()
    (fixture/'probe.c').write_text('#include <Python.h>\nint probe(void){return 0;}\n')
    (fixture/'setup.py').write_text('from setuptools import setup,Extension\nsetup(name="probe",ext_modules=[Extension("probe",["probe.c"])])\n')
    original=subprocess.run([str(python),str(fixture/'setup.py'),'build_ext','--inplace'],cwd=fixture,env=runtime['clean_environment'](),capture_output=True,text=True)
    (home/'original-failure.log').write_text(original.stdout+'\n'+original.stderr,encoding='utf-8')
    assert original.returncode and 'clang' in original.stdout+original.stderr
    env,record=build_environment(python,home)
    stale=subprocess.run([env['CC'],'-c','-I/install/include/python3.12',str(fixture/'probe.c'),'-o',str(fixture/'bad.o')],capture_output=True,text=True)
    assert stale.returncode and 'Python.h' in stale.stderr
    (home/'stale-header-failure.log').write_text(stale.stderr,encoding='utf-8')
    snapshots=[]
    for index in range(2):
        attempt=runtime['native_preflight'](home,python,cuda=False)
        if not list(attempt.rglob('CMakeConfigureLog.yaml')):
            raise RuntimeError('Modern CMake YAML diagnostic regression was not exercised')
        # Use the scientific payload algorithm unchanged, including native executables.
        probe='import sys;sys.path.insert(0,'+repr(str(ROOT/'src'))+');from hispa.governance.v5_protocol import _runtime_payload_fingerprint;import importlib.metadata as m,json;print(json.dumps({n:_runtime_payload_fingerprint(m.distribution(n),n) for n in ("evdev","egl-probe")}))'
        snapshots.append(json.loads(subprocess.check_output([str(python),'-c',probe],text=True)))
    if snapshots[0]!=snapshots[1]:raise RuntimeError('Independent native payload builds differ: '+repr(snapshots))
    result={'decision':'NO_CLANG_NATIVE_REPRODUCIBILITY_PASS','scientific_evidence':False,
            'original_failure_reproduced':True,'stale_header_rejected':True,
            'fingerprints':snapshots,'toolchain':record}
    (home/'native-audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()

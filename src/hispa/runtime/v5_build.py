"""Shared GCC environment and durable, numbered native-build diagnostics."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def require_space(path: Path, gib: int) -> None:
    if shutil.disk_usage(path).free < gib * 1024**3:
        raise RuntimeError(f'Native setup requires at least {gib} GiB free space before downloads')


def run_logged(directory: Path, name: str, args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    directory.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        log = directory / f'{name}-{number:03d}.log'
        try:
            stream = log.open('x', encoding='utf-8')
            break
        except FileExistsError:
            number += 1
    started = time.monotonic()
    print('BUILD_LOG=' + str(log), flush=True)
    with stream:
        stream.write('Command: ' + json.dumps(args) + '\n')
        stream.flush()
        process = subprocess.Popen(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
        while True:
            try:
                code = process.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                print(f'BUILD_PROGRESS={name} elapsed={int(time.monotonic()-started)}s free_bytes={shutil.disk_usage(directory).free}', flush=True)
            except BaseException:
                process.terminate()
                process.wait()
                raise
        stream.write(f'\nEXIT_CODE={code}\n')
    sidecar = {'command': args, 'returncode': code, 'elapsed_seconds': time.monotonic()-started,
               'free_bytes': shutil.disk_usage(directory).free, 'log': str(log),
               'build_environment': {k: env.get(k) for k in ('CC','CXX','LDSHARED','CFLAGS','CXXFLAGS','CPPFLAGS','LD_LIBRARY_PATH','CUDAHOSTCXX')}}
    log.with_suffix('.json').write_text(json.dumps(sidecar, indent=2)+'\n', encoding='utf-8')
    tail = log.read_text(encoding='utf-8', errors='replace')[-16000:]
    return subprocess.CompletedProcess(args, code, tail, '')


def build_environment(python: Path, work: Path, *, cuda: bool = False,
                      gcc: str = '/usr/bin/gcc', gxx: str = '/usr/bin/g++',
                      headers: Path = Path('/usr/include')) -> tuple[dict[str,str], dict]:
    """Probe the actual target Python; never trust relocated INCLUDEPY or host Python."""
    env = dict(os.environ)
    for name in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','GITHUB_TOKEN','KAGGLE_API_TOKEN'):
        env.pop(name, None)
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PIP_NO_COMPILE='1', PIP_NO_CACHE_DIR='1', PIP_DISABLE_PIP_VERSION_CHECK='1')
    versions = {}
    for executable in (gcc, gxx):
        if not Path(executable).is_file():
            raise RuntimeError('Required GCC compiler is absent: '+executable)
        version = subprocess.check_output([executable, '-dumpfullversion', '-dumpversion'], text=True).strip()
        if not re.fullmatch(r'\d+(?:\.\d+)*', version) or not 9 <= int(version.split('.')[0]) <= 14:
            raise RuntimeError('Unsupported GCC version for Torch 2.10/CUDA 12.8 (requires 9–14): '+version)
        versions[executable] = version
    if versions[gcc].split('.')[0] != versions[gxx].split('.')[0]:
        raise RuntimeError('GCC and G++ versions disagree')
    probe = subprocess.check_output([str(python), '-c',
        'import json,sys,sysconfig;print(json.dumps({"prefix":sys.base_prefix,"version":list(sys.version_info[:3]),"suffix":sysconfig.get_config_var("EXT_SUFFIX"),"stale_include":sysconfig.get_config_var("INCLUDEPY"),"cc":sysconfig.get_config_var("CC")}))'], env=env, text=True)
    config = json.loads(probe)
    include = Path(config['prefix']) / 'include' / ('python'+'.'.join(map(str,config['version'][:2])))
    if not (include/'Python.h').is_file():
        raise RuntimeError('Actual interpreter Python.h is absent: '+str(include))
    for name in ('input.h','input-event-codes.h','uinput.h'):
        if not (headers/'linux'/name).is_file():
            raise RuntimeError('Linux input header is absent: '+str(headers/'linux'/name))
    if shutil.which('cmake', path=env.get('PATH')) is None:
        raise RuntimeError('cmake is absent; EGL-probe cannot build')
    require_space(work, 1)
    # Map temporary paths in compiled payloads, retaining all executable bytes in hashing.
    flags = f'-O2 -g0 -fPIC -ffile-prefix-map={work.resolve()}=/hispa-build -fdebug-prefix-map={work.resolve()}=/hispa-build'
    env.update(CC=gcc, CXX=gxx, LDSHARED=gcc+' -shared', CFLAGS=flags, CXXFLAGS=flags,
               CPPFLAGS='-I'+str(include), CUDAHOSTCXX=gxx, SOURCE_DATE_EPOCH='1773964800')
    env['PATH'] = str(python.parent)+os.pathsep+env.get('PATH','')
    toolkit = None
    if cuda:
        nvcc = shutil.which('nvcc', path=env['PATH'])
        if nvcc is None:
            raise RuntimeError('nvcc is absent')
        output = subprocess.check_output([nvcc, '-V'], text=True)
        if not re.search(r'release\s+12\.8\b', output):
            raise RuntimeError('Expected CUDA toolkit 12.8; detected '+output)
        toolkit = {'path':nvcc,'version_output':output}
    return env, {'compilers':versions, 'python':str(python), 'python_config':config,
                 'actual_include':str(include), 'toolkit':toolkit}


def compile_probe(python: Path, work: Path, env: dict[str,str], record: dict) -> None:
    work.mkdir(parents=True, exist_ok=False)
    source = work/'probe.c'
    source.write_text('#include <Python.h>\nstatic struct PyModuleDef m={PyModuleDef_HEAD_INIT,"_hispa_probe",0,-1,0};\nPyMODINIT_FUNC PyInit__hispa_probe(void){return PyModule_Create(&m);}\n', encoding='utf-8')
    extension = work/('_hispa_probe'+record['python_config']['suffix'])
    commands = [[env['CC'], '-shared','-fPIC','-I'+record['actual_include'],str(source),'-o',str(extension)]]
    cpp = work/'probe.cpp'
    cpp.write_text('#include <vector>\nint main(){std::vector<int> v{42};return v[0]!=42;}\n',encoding='utf-8')
    commands.extend([[env['CXX'],'-std=c++17',str(cpp),'-o',str(work/'cpp-probe')], [str(work/'cpp-probe')],
                     [str(python),'-c',f'import sys;sys.path.insert(0,{str(work)!r});import _hispa_probe;print("NATIVE_COMPILE_IMPORT_PASS")']])
    for index,args in enumerate(commands):
        result = run_logged(work/'logs', 'probe-'+str(index), args, env)
        if result.returncode:
            raise RuntimeError('Native compiler preflight failed: '+result.stdout)
    (work/'toolchain.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')

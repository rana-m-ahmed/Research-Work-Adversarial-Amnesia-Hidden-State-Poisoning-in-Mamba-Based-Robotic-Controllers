"""Provision an isolated, checksum-pinned V5 interpreter on current Kaggle images.

No host interpreter, CUDA driver, scientific lock or authorization is changed.
The managed executable payload must pass release certification and fresh C0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from hispa.runtime.v5_build import build_environment, compile_probe, require_space, run_logged
from hispa.runtime.v5_native_wheel import normalize_egl_wheel
from hispa.runtime.v5_native_fingerprint import compare as compare_native_payloads

BUILD_ENVS: dict[str, dict[str,str]] = {}
NATIVE_SOURCES = {
    'evdev': ('2.0.0', 'https://files.pythonhosted.org/packages/2e/07/eb30593524303d1367f0dc00c1c66582c994dba412a47751e34bad9fa29b/evdev-2.0.0.tar.gz', '442fb3f4c8dfc9e61e901133c356220c02d663eca8f34722e0cecdd637eba504'),
    'egl-probe': ('1.0.2', 'https://files.pythonhosted.org/packages/b3/c3/c5fea892e18631721a7d7e492a790bde8e3dc930861866bedb38762d0d7c/egl_probe-1.0.2.tar.gz', '29bdca7b08da1e060cfb42cd46af8300a7ac4f3b1b2eeb16e545ea16d9a5ac93'),
}

PYTHON_URL = 'https://github.com/astral-sh/python-build-standalone/releases/download/20260320/cpython-3.12.13%2B20260320-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz'
PYTHON_SHA256 = 'bdabcacc426ab3f04dc65ff26dffb4abaddd16ae8797f8aa50479de0c566245e'
DEFAULT_HOME = Path('/kaggle/working/hispa-v5-managed')


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def clean_environment() -> dict[str, str]:
    env = dict(os.environ)
    for name in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'GITHUB_TOKEN', 'KAGGLE_API_TOKEN'):
        env.pop(name, None)
    env.update(PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PIP_NO_COMPILE='1', PIP_NO_CACHE_DIR='1', PIP_DISABLE_PIP_VERSION_CHECK='1')
    return env


def command(home: Path, name: str, args: list[str]) -> None:
    print('MANAGED_SETUP_STEP=' + name, flush=True)
    env = BUILD_ENVS.get(str(home), clean_environment()).copy()
    env['PATH'] = str(home / 'env/bin') + os.pathsep + env.get('PATH', '')
    result = run_logged(home/'logs', name, args, env)
    if result.returncode:
        raise RuntimeError(name + ' failed; preserve numbered logs\n' + result.stdout)


def native_preflight(home: Path, python: Path, *, cuda: bool) -> Path:
    # Unique attempt directories preserve every diagnostic and downloaded source.
    attempts = home/'native'; attempts.mkdir(exist_ok=True)
    number = 1
    while (attempts/str(number)).exists(): number += 1
    attempt = attempts/str(number); attempt.mkdir()
    env, record = build_environment(python, attempt, cuda=cuda)
    BUILD_ENVS[str(home)] = env
    compile_probe(python, attempt/'compiler', env, record)
    wheelhouse = attempt/'wheels'; wheelhouse.mkdir()
    for name,(version,url,checksum) in NATIVE_SOURCES.items():
        archive = attempt/(name+'.tar.gz')
        with urllib.request.urlopen(url, timeout=120) as response, archive.open('xb') as output:
            shutil.copyfileobj(response, output)
        if digest(archive) != checksum:
            raise RuntimeError('Native source archive checksum mismatch: '+name)
        source = attempt/name; source.mkdir()
        with tarfile.open(archive) as content:
            content.extractall(source, filter='data')
        directories = list(source.iterdir())
        if len(directories)!=1 or not directories[0].is_dir():
            raise RuntimeError('Unexpected source archive layout: '+name)
        command(home, 'native-wheel-'+name, [str(python),'-m','pip','wheel','--verbose','--no-deps','--no-build-isolation','--wheel-dir',str(wheelhouse),str(directories[0])])
    original=list(wheelhouse.glob('egl_probe-*.whl'))
    if len(original)!=1:raise RuntimeError('Missing/ambiguous EGL-probe wheel')
    normalized=attempt/'normalized'/original[0].name
    receipt=normalize_egl_wheel(original[0],normalized,attempt)
    (attempt/'wheel-normalization.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    command(home, 'native-install', [str(python),'-m','pip','install','--no-deps','--force-reinstall',str(normalized),*[str(p) for p in sorted(wheelhouse.glob('evdev-*.whl'))]])
    command(home, 'native-imports', [str(python),'-c','import evdev,evdev._input,evdev._uinput,evdev._ecodes,egl_probe;import importlib.metadata as m;assert m.version("evdev")=="2.0.0";assert m.version("egl-probe")=="1.0.2";print("NATIVE_IMPORTS_PASS")'])
    payload_record = attempt/'native-payload-files.json'
    program = 'import sys,runpy;sys.path.insert(0,'+repr(str(ROOT/'src'))+');runpy.run_module("hispa.runtime.v5_native_fingerprint",run_name="__main__")'
    command(home, 'native-payload-files', [str(python),'-B','-c',program,'--output',str(payload_record)])
    return attempt


def verify_native_reproducibility(home: Path, python: Path, *, cuda: bool) -> None:
    # Exercise independent builds before committing time/space to CUDA downloads.
    first = native_preflight(home, python, cuda=cuda)
    second = native_preflight(home, python, cuda=cuda)
    comparison = compare_native_payloads(
        json.loads((first/'native-payload-files.json').read_text(encoding='utf-8')),
        json.loads((second/'native-payload-files.json').read_text(encoding='utf-8')))
    number = 1
    while (home/f'native-reproducibility-{number:03d}.json').exists(): number += 1
    comparison.update(first_manifest=str(first/'native-payload-files.json'),
                      second_manifest=str(second/'native-payload-files.json'))
    (home/f'native-reproducibility-{number:03d}.json').write_text(json.dumps(comparison,indent=2)+'\n',encoding='utf-8')
    if comparison['decision'] != 'NATIVE_PAYLOAD_REPRODUCIBLE':
        raise RuntimeError('Native builds differ before CUDA downloads; preserve native-reproducibility and per-file manifests')


def cuda_pins(root: Path) -> list[str]:
    return [line for line in (root/'requirements/v5-managed.install.txt').read_text(encoding='utf-8').splitlines()
            if '==' in line and line.split('==')[0].startswith(('nvidia-','torch','triton'))]


def verify_cuda_installation(python: Path, root: Path) -> dict:
    """Validate pinned metadata AND all recorded payload hashes before reusing CUDA."""
    program = '''import base64,csv,hashlib,importlib.metadata as m,io,json,pathlib,sys
result={}
for pin in json.loads(sys.argv[1]):
 name,version=pin.split('==');d=m.distribution(name)
 if d.version!=version: raise RuntimeError('CUDA package version mismatch: '+name)
 text=d.read_text('RECORD')
 if not text: raise RuntimeError('CUDA RECORD missing: '+name)
 checked=[]
 for relative,hash_value,size in csv.reader(io.StringIO(text)):
  path=d.locate_file(relative)
  if not path.is_file(): raise RuntimeError('Incomplete CUDA installation: '+str(path))
  if hash_value:
   algorithm,want=hash_value.split('=',1)
   if algorithm!='sha256': raise RuntimeError('Unsupported payload hash')
   with path.open('rb') as f: actual=hashlib.file_digest(f,'sha256').digest()
   if base64.urlsafe_b64encode(actual).decode().rstrip('=')!=want: raise RuntimeError('Corrupted CUDA payload: '+str(path))
   checked.append((relative,want))
  elif not (relative.endswith('.pyc') or relative.endswith('.dist-info/RECORD')):
   raise RuntimeError('Unhashed CUDA executable payload: '+relative)
 if not checked: raise RuntimeError('Empty CUDA payload: '+name)
 result[name]={'version':version,'files':len(checked),'payload_sha256':hashlib.sha256(json.dumps(sorted(checked)).encode()).hexdigest()}
print(json.dumps(result,sort_keys=True))
'''
    result = subprocess.run([str(python),'-c',program,json.dumps(cuda_pins(root))],env=clean_environment(),capture_output=True,text=True)
    if result.returncode: raise RuntimeError('Existing CUDA cannot be reused: '+result.stderr[-4000:])
    return json.loads(result.stdout)


def install_dependencies(root: Path, home: Path, python: Path, *, reuse_cuda: bool=False) -> None:
    number=1
    while (home/f'dependency-plan-{number:03d}.json').exists():number+=1
    args = [str(python),'-m','pip','install','--verbose','--no-build-isolation',
        '--extra-index-url','https://download.pytorch.org/whl/cu128','--constraint',str(root/'requirements/v5-managed.constraints.txt'),
        '--requirement',str(root/'requirements/v5-managed.install.txt')]
    if reuse_cuda:
        plan=home/f'dependency-plan-{number:03d}.json'
        command(home,'recovery-dependency-plan',args+['--dry-run','--report',str(plan)])
        for item in json.loads(plan.read_text(encoding='utf-8'))['install']:
            name=item['metadata']['name'].lower().replace('_','-')
            if name.startswith(('nvidia-','torch','triton')):
                raise RuntimeError('Recovery plan would reinstall a verified CUDA package: '+name)
        report=home/f'dependency-install-{number:03d}.json'
    else:
        report=home/f'dependency-plan-{number:03d}.json'
    command(home, 'dependencies', args+['--report',str(report)])
    command(home, 'project', [str(python), '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', '-e', str(root)])
    command(home, 'dependency-check', [str(python), '-m', 'pip', 'check'])
    command(home, 'robotics-imports', [str(python), '-c', 'import h5py,mujoco,numba,robosuite,robomimic,torch,evdev,egl_probe;from transformers.generation import GreedySearchDecoderOnlyOutput,SampleDecoderOnlyOutput,TextStreamer;assert torch.__version__=="2.10.0+cu128";assert torch.version.cuda=="12.8";print("MANAGED_IMPORTS_PASS")'])


def recover_setup(root: Path, home: Path) -> Path:
    root=root.resolve(strict=True);home=home.resolve(strict=True)
    if home==root or root in home.parents or (home/'prepared.json').exists():
        raise RuntimeError('Recovery only accepts a failed, unprepared runtime outside Git')
    if digest(home/'python.tar.gz')!=PYTHON_SHA256:
        raise RuntimeError('Preserved interpreter archive checksum mismatch')
    python=home/'env/bin/python'
    command(home,'recovery-python',[str(python),'-c','import sys;assert sys.version_info[:3]==(3,12,13);print(sys.version)'])
    hardware()
    # Verification happens before any repair; never fix/reinstall an unverified CUDA stack.
    before=verify_cuda_installation(python,root)
    require_space(home, 2)
    verify_native_reproducibility(home,python,cuda=True)
    install_dependencies(root,home,python,reuse_cuda=True)
    if verify_cuda_installation(python,root)!=before:
        raise RuntimeError('Recovery changed the verified CUDA payload')
    command(home,'recovery-gpu',[str(python),'-c','import torch;assert torch.cuda.device_count()==2;assert all(torch.cuda.get_device_name(i)=="Tesla T4" for i in range(2));[(torch.ones(8,device=f"cuda:{i}")+1).sum().item()==16 or (_ for _ in ()).throw(RuntimeError("GPU arithmetic failed")) for i in range(2)];print("T4_X2_CUDA_OPERATION_PASS")'])
    record={'decision':'SETUP_RECOVERY_PASS','scientific_evidence':False,'cuda_payloads':before,
            'release_certification_approved':False,'requires_fresh_release_session':True,
            'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()}
    number=1
    while (home/f'recovery-{number:03d}.json').exists():number+=1
    (home/f'recovery-{number:03d}.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print('HISPA_MANAGED_RECOVERY_JSON='+json.dumps(record),flush=True)
    return python


def download_python(destination: Path) -> None:
    with urllib.request.urlopen(PYTHON_URL, timeout=120) as response, destination.open('xb') as output:
        shutil.copyfileobj(response, output)
    if digest(destination) != PYTHON_SHA256:
        raise RuntimeError('Standalone Python checksum mismatch; interpreter was not extracted or executed.')


def hardware() -> None:
    result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True, capture_output=True)
    if result.returncode or [x.strip() for x in result.stdout.splitlines() if x.strip()] != ['Tesla T4', 'Tesla T4']:
        raise RuntimeError('Select exactly GPU T4 x2 in Kaggle before managed setup.')
    if shutil.which('nvcc') is None:
        raise RuntimeError('Kaggle CUDA compiler nvcc is absent; Mamba source certification cannot proceed.')


def prepare(root: Path, home: Path, mode: str = 'full') -> Path:
    root = root.resolve(strict=True)
    home = home.resolve()
    if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'AMD64'):
        raise RuntimeError('Managed Kaggle runtime requires Linux x86_64.')
    if home == root or root in home.parents:
        raise RuntimeError('Managed runtime must remain outside Git.')
    if home.exists():
        raise RuntimeError('Managed setup requires a fresh session; existing runtime is preserved: ' + str(home))
    if mode == 'full':
        hardware()
        if shutil.disk_usage(home.parent).free < 12 * 1024**3:
            raise RuntimeError('Managed CUDA runtime setup requires at least 12 GiB free working space.')
    home.mkdir(parents=True)
    archive = home / 'python.tar.gz'
    download_python(archive)
    with tarfile.open(archive) as source:
        source.extractall(home / 'interpreter', filter='data')
    interpreter = home / 'interpreter/python/bin/python3.12'
    command(home, 'create-venv', [str(interpreter), '-m', 'venv', str(home / 'env')])
    python = home / 'env/bin/python'
    command(home, 'verify-python', [str(python), '-c', "import sys; assert sys.version_info[:3]==(3,12,13); print(sys.version)"])
    if mode == 'interpreter-only':
        return python
    # Compiler/header/storage failures precede build-tools and CUDA downloads.
    env, toolchain = build_environment(python, home, cuda=(mode=='full'))
    BUILD_ENVS[str(home)] = env
    compile_probe(python,home/'compiler-preflight',env,toolchain)
    command(home, 'build-tools', [str(python), '-m', 'pip', 'install', 'pip==25.3', 'setuptools==80.9.0', 'wheel==0.48.0', 'packaging==26.1'])
    requirements = root / 'requirements/v5-managed.install.txt'
    constraints = root / 'requirements/v5-managed.constraints.txt'
    args = [str(python), '-m', 'pip', 'install', '--no-build-isolation', '--extra-index-url',
            'https://download.pytorch.org/whl/cu128', '--constraint', str(constraints), '--requirement', str(requirements)]
    if mode == 'resolve-only':
        command(home, 'dependency-plan', args + ['--dry-run', '--report', str(home / 'dependency-plan.json')])
        return python
    verify_native_reproducibility(home,python,cuda=(mode=='full'))
    if mode=='native-only':return python
    require_space(home, 12)
    # Install heavy wheels separately so pip does not retain the entire CUDA
    # download set while simultaneously unpacking it (Kaggle working-space cap).
    for pin in requirements.read_text(encoding='utf-8').splitlines():
        if '==' in pin and pin.split('==')[0].startswith(('nvidia-', 'torch', 'triton')):
            name = pin.split('==')[0]
            command(home, 'wheel-' + name, [str(python), '-m', 'pip', 'install', '--no-deps',
                '--extra-index-url', 'https://download.pytorch.org/whl/cu128',
                '--constraint', str(constraints), pin,
                '--report', str(home / ('wheel-' + name + '.json'))])
    install_dependencies(root,home,python)
    if mode == 'install-only':
        return python
    command(home, 'mamba-import-prerequisites', [str(python), '-c',
        'from transformers.generation import GreedySearchDecoderOnlyOutput, SampleDecoderOnlyOutput, TextStreamer; import ninja, einops, torch; assert torch.__version__=="2.10.0+cu128"; assert torch.version.cuda=="12.8"; assert torch.cuda.device_count()==2; assert all(torch.cuda.get_device_name(i)=="Tesla T4" for i in range(2)); print("MANAGED_PREREQUISITES_PASS")'])
    record = {'schema_version': 'hispa-v5-managed-runtime/v1', 'decision': 'MANAGED_RUNTIME_PREPARED',
              'scientific_evidence': False, 'python_archive_sha256': PYTHON_SHA256,
              'constraints_sha256': digest(constraints), 'requirements_sha256': digest(requirements),
              'python': str(python), 'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()}
    (home / 'prepared.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return python


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--home', type=Path, default=DEFAULT_HOME)
    parser.add_argument('--mode', choices=('full', 'interpreter-only', 'resolve-only', 'install-only','native-only','recover-setup'), default='full')
    args = parser.parse_args()
    try:
        python = recover_setup(args.root,args.home) if args.mode=='recover-setup' else prepare(args.root, args.home, args.mode)
        print('MANAGED_PYTHON=' + str(python))
        return 0
    except Exception as error:
        print('HISPA_MANAGED_SETUP_JSON=' + json.dumps({'decision': 'INVALID_MANAGED_SETUP',
            'scientific_evidence': False, 'error_type': type(error).__name__, 'error': str(error),
            'preserved_runtime_root': str(args.home)}))
        return 1
    finally:
        if args.home.is_dir():
            from hispa.runtime.v5_stage_progress import native_support_archive
            number=1
            while (args.home.parent/f'hispa-v5-native-support-{number:03d}.zip').exists():number+=1
            destination=args.home.parent/f'hispa-v5-native-support-{number:03d}.zip'
            try:
                native_support_archive(args.home,destination)
                print('HISPA_MANAGED_SUPPORT_JSON='+json.dumps({'decision':'NATIVE_SUPPORT_SAVED','scientific_evidence':False,'path':str(destination)}),flush=True)
            except Exception as error:
                print('HISPA_MANAGED_SUPPORT_JSON='+json.dumps({'decision':'SUPPORT_ARCHIVE_INCOMPLETE','scientific_evidence':False,'error_type':type(error).__name__,'preserved_home':str(args.home)}),flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

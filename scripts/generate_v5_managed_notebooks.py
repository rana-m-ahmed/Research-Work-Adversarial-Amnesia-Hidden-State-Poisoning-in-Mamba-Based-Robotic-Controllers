"""Generate current-image launchers for the twelve canonical V5 execution notebooks."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = (ROOT / 'src/hispa/governance/github_auth.py').read_text(encoding='utf-8')
HELPER = HELPER[HELPER.index('def git('):].rstrip()
STAGES = ('RELEASE_CERTIFICATION', 'RUNTIME_BASELINE', 'COLLECTOR_TRAINING',
          'COLLECTOR_QUALIFICATION', 'DATASET_COLLECTION', 'D1_PHASE1', 'G0A_PARITY',
          'G0B_REFERENCE', 'G1_MAMBA_FIDELITY', 'G2_MAMBA_COMPETENCE', 'G3_HISTORY', 'G4_ATTACK')


def cell(source):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': [line + '\n' for line in source.splitlines()]}


def main():
    for stage in STAGES:
        bootstrap = f'''import base64,json,os,subprocess,sys
from pathlib import Path
from kaggle_secrets import UserSecretsClient
STAGE={stage!r}
ROOT=Path('/kaggle/working/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers')
HOME=Path('/kaggle/working/hispa-v5-managed')
REPOSITORY_URL='https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git'
if ROOT.exists() or HOME.exists():
    raise RuntimeError('Start a fresh Kaggle session; preserve existing outputs first.')
inputs=[p for p in Path('/kaggle/input').rglob('*') if p.is_file() or p.is_symlink()]
if STAGE=='RELEASE_CERTIFICATION' and inputs:
    raise RuntimeError('Release certification requires no attached inputs.')
if STAGE=='RUNTIME_BASELINE' and (len(inputs)>1 or any(p.name!='hispa-v5-execution-runtime-candidate-a.json' or p.is_symlink() for p in inputs)):
    raise RuntimeError('C0 permits no input for Session A, or only the exact candidate-A file for Session B.')
{HELPER}
secret=UserSecretsClient().get_secret('GITHUB_TOKEN')
try:
    git(secret,['clone','--branch','main',REPOSITORY_URL,str(ROOT)])
finally:
    secret=None
print('MANAGED_SOURCE_COMMIT='+subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
setup=subprocess.run([sys.executable,str(ROOT/'scripts/v5_managed_runtime.py'),'--root',str(ROOT),'--home',str(HOME)])
if setup.returncode:
    raise RuntimeError('Managed runtime setup failed. Preserve hispa-v5-managed/logs; no science started.')
PYTHON=HOME/'env/bin/python'
if not (HOME/'prepared.json').is_file():
    raise RuntimeError('Managed runtime did not emit its preparation record.')
print('MANAGED_RUNTIME_PREPARED: run the next cell once; no stage is authorized by setup.')'''
        execute = '''import signal
from IPython.display import FileLink,HTML,display
required=['GITHUB_TOKEN']+(['KAGGLE_API_TOKEN','HISPA_KAGGLE_OWNER'] if STAGE=='RUNTIME_BASELINE' else [])
secrets={name:UserSecretsClient().get_secret(name) for name in required}
if not all(secrets.values()):
    secrets.clear()
    raise RuntimeError('Enable the exact Secrets required for this stage.')
env=os.environ.copy()
for name in ('PYTHONPATH','PYTHONHOME','VIRTUAL_ENV','GITHUB_TOKEN','KAGGLE_API_TOKEN'):
    env.pop(name,None)
env['PYTHONNOUSERSITE']='1'
try:
    worker=subprocess.Popen([str(PYTHON),'-u',str(ROOT/'scripts/v5_managed_worker.py'),'--root',str(ROOT),'--stage',STAGE],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,env=env,start_new_session=True)
    try:
        worker.stdin.write(json.dumps(secrets)+'\\n'); worker.stdin.close()
        for line in worker.stdout:
            for value in (secrets[name] for name in ('GITHUB_TOKEN','KAGGLE_API_TOKEN') if name in secrets):
                line=line.replace(value,'[REDACTED]').replace(base64.b64encode(('x-access-token:'+value).encode()).decode(),'[REDACTED]')
            if line.startswith('HISPA_MANAGED_DISPLAY='):
                item=json.loads(line.split('=',1)[1])
                if item['type']=='file':
                    path=Path(item['path']).resolve()
                    if Path('/kaggle/working') in path.parents and path.is_file():
                        print('OUTPUT_FILE='+str(path),flush=True)
                        try: display(FileLink(str(path.relative_to('/kaggle/working'))))
                        except Exception as error: print('DISPLAY_DIAGNOSTIC='+type(error).__name__,flush=True)
                elif item['type']=='html':
                    try: display(HTML(item['data']))
                    except Exception as error: print('DISPLAY_DIAGNOSTIC='+type(error).__name__,flush=True)
            else:
                print(line,end='',flush=True)
        worker.wait()
    finally:
        if worker.poll() is None:
            os.killpg(worker.pid,signal.SIGTERM); worker.wait()
    if worker.returncode:
        raise RuntimeError('Managed stage failed. Preserve all working outputs and logs; inspect its terminal decision.')
finally:
    secrets.clear()
print('Managed process ended. Preserve the executed notebook with Save Version and follow its terminal decision; setup does not approve a successor.')'''
        notebook = {'cells': [
            {'cell_type': 'markdown', 'metadata': {}, 'source': [
                '# V5 managed ' + stage + '\n\nFresh private Kaggle session, Internet, GPU T4 x2. '
                'Runs the canonical tracked notebook inside isolated Python 3.12.13/PyTorch 2.10 CUDA 12.8, '
                'even when the notebook kernel is Python 3.13. Existing stage inputs, secrets, '
                'authorization gates, evidence delivery and custody rules still apply. '
                'GCC/G++ and actual Python headers are verified and two independent evdev/EGL-probe builds compared before CUDA downloads. '
                'Run the two cells once, in order. INVALID exits with an error; a finished measurement with delivery pending does not authorize a successor. Native build archives and cell progress are saved outside Git. Preserve outputs through Save Version and download them from the Output files panel if a link fails.\n']},
            cell(bootstrap), cell(execute)],
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
            'nbformat': 4, 'nbformat_minor': 5}
        target = ROOT / 'notebooks/prospective' / ('KAGGLE_V5_MANAGED_' + stage + '.ipynb')
        target.write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()

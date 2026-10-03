"""Generate a cell to append to the preserved failed release notebook."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = (ROOT/'src/hispa/governance/github_auth.py').read_text(encoding='utf-8')
HELPER = HELPER[HELPER.index('def git('):].rstrip()


def main():
    source = '''import base64,json,os,subprocess,sys
from pathlib import Path
from kaggle_secrets import UserSecretsClient
from IPython.display import FileLink,display
ROOT=Path('/kaggle/working/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers')
HOME=Path('/kaggle/working/hispa-v5-managed')
REPOSITORY_URL='https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git'
if not ROOT.is_dir() or not HOME.is_dir() or (HOME/'prepared.json').exists():
    raise RuntimeError('Recovery requires the preserved failed setup, without prepared.json.')
if any(p.is_file() or p.is_symlink() for p in Path('/kaggle/input').rglob('*')):
    raise RuntimeError('Setup recovery requires the original no-data release session.')
if subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],cwd=ROOT,text=True).strip():
    raise RuntimeError('Preserve the dirty clone; recovery refuses to change it.')
if subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()!='main':
    raise RuntimeError('Recovery requires main.')
if subprocess.check_output(['git','remote','get-url','origin'],cwd=ROOT,text=True).strip()!=REPOSITORY_URL:
    raise RuntimeError('Repository identity mismatch.')
''' + HELPER + '''
secret=UserSecretsClient().get_secret('GITHUB_TOKEN')
try:
    git(secret,['fetch','origin','main'],cwd=ROOT)
finally:
    secret=None
for relative in ('requirements/v5-managed.install.txt','requirements/v5-managed.constraints.txt'):
    previous=subprocess.check_output(['git','show','HEAD:'+relative],cwd=ROOT)
    proposed=subprocess.check_output(['git','show','origin/main:'+relative],cwd=ROOT)
    if previous!=proposed: raise RuntimeError('Recovery refuses changed dependency pins: '+relative)
subprocess.run(['git','merge','--ff-only','origin/main'],cwd=ROOT,check=True)
print('RECOVERY_SOURCE_COMMIT='+subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
result=subprocess.run([sys.executable,str(ROOT/'scripts/v5_managed_runtime.py'),'--root',str(ROOT),'--home',str(HOME),'--mode','recover-setup'])
for path in sorted(HOME.glob('recovery-*.json')): display(FileLink(str(path)))
if result.returncode:
    raise RuntimeError('Recovery failed; preserve all numbered logs and the open session.')
print('SETUP_RECOVERY_PASS only. Save outputs. Do not run the original second cell. Fresh release certification remains required.')
'''
    notebook={'cells':[{'cell_type':'markdown','metadata':{},'source':[
        '# V5 setup-only recovery\n\nCopy the code cell below into a NEW cell at the bottom of the ORIGINAL still-running failed release notebook. '
        'Do not restart its session, rerun installation cells, or import this into a new session. '
        'Internet on, T4 x2, no attached data, only GITHUB_TOKEN. '
        'CUDA files are verified before reuse; logs are numbered and preserved. '
        'This cannot certify a release or execute a scientific stage.\n']},
        {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
         'source':[line+'\n' for line in source.splitlines()]}],
        'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},
        'nbformat':4,'nbformat_minor':5}
    target=ROOT/'notebooks/recovery/HISPA_V5_SETUP_RECOVERY.ipynb'
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(notebook,indent=1)+'\n',encoding='utf-8',newline='\n')


if __name__=='__main__':main()

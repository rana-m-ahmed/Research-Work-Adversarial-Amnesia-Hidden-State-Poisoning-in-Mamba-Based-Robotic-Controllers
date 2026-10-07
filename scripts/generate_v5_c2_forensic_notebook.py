import ast
import hashlib
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
original = json.loads((root / 'notebooks/prospective/KAGGLE_V5_MANAGED_COLLECTOR_QUALIFICATION.ipynb').read_text())
bootstrap = ''.join(original['cells'][1]['source']).replace("STAGE='COLLECTOR_QUALIFICATION'", "STAGE='FORENSIC_DIAGNOSTICS'")
execute = '''import hashlib,os,subprocess
from pathlib import Path
def exact_input(filename,sha):
    matches=sorted({p.resolve() for p in Path('/kaggle/input').rglob(filename) if p.is_file() and not p.is_symlink()})
    if len(matches)!=1: raise RuntimeError('Attach exactly one verified input containing '+filename)
    path=matches[0]
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    if digest.hexdigest()!=sha:raise RuntimeError('Input differs from preserved evidence: '+filename)
    return path
ARCHIVE=exact_input('hispa-v5-prospective-collector-qualification.zip.bin','bee9916b6ce22c090b88baf22351217b42d9da7841aeda6b50e15d1fe894060e')
NOTEBOOK=ARCHIVE.parent/'executed_notebook.ipynb'
OPERATOR=ARCHIVE.parent/'operator_result.json'
if hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()!='faed283274b422b3accda9b2925e058c1d7a884df6eb44ab4dd660910ee8385d':raise RuntimeError('Executed C2 notebook differs')
DATASET=exact_input('collector_training_derived.hdf5','6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa')
BOOTSTRAP=exact_input('bootstrap_training_manifest.json','dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493')
CHECKPOINT=exact_input('selected_collector.pth','bc048e6a654288e01f73444cc2674fc9d7e3ec3946e92778acbbdb40b9ebc045')
env=os.environ.copy()
for name in ('PYTHONHOME','VIRTUAL_ENV','GITHUB_TOKEN','KAGGLE_API_TOKEN'):env.pop(name,None)
env['PYTHONPATH']=str(ROOT/'src');env['PYTHONNOUSERSITE']='1'
common=[str(PYTHON),'-u','-m','hispa.cli.v5_forensics']
base=['--root',str(ROOT),'--dataset',str(DATASET),'--bootstrap',str(BOOTSTRAP)]
print('DIAGNOSTIC_ONLY; ORIGINAL_C2_FAIL_PRESERVED; NO_GATE_APPROVAL',flush=True)
replay=subprocess.run(common+['replay']+base+['--archive',str(ARCHIVE),'--operator',str(OPERATOR),'--notebook',str(NOTEBOOK),'--checkpoint',str(CHECKPOINT),'--output','/kaggle/working/hispa-v5-c2-forensic-replay'],env=env)
if replay.returncode not in (0,2):raise RuntimeError('Diagnostic replay incomplete; preserve logs and sidecars')
alignment=subprocess.run(common+['alignment']+base+['--output','/kaggle/working/hispa-v5-validation-alignment'],env=env)
if alignment.returncode:raise RuntimeError('Validation reconstruction incomplete; preserve outputs')
print('FORENSIC_OUTPUTS_READY_FOR_INDEPENDENT_REVIEW; C3_REMAINS_BLOCKED',flush=True)
'''
for text in (bootstrap, execute): ast.parse(text)
cells=[{'cell_type':'markdown','metadata':{},'source':['# C2 diagnostic replay and validation reconstruction\n\nPrivate T4 x2; Internet ON; GITHUB_TOKEN enabled. Diagnostic use only after fresh certification and independent approval of this source. Attach corrected C2 custody Dataset version 1, original bootstrap Dataset version 1, and saved C1 transport notebook40aae08e3c version 4. This does not rerun C2 or authorize C3. Original C2 states are permanently excluded from future prospective evaluation.\n']},
       *[{'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':t.splitlines(keepends=True)} for t in (bootstrap,execute)]]
nb={'nbformat':4,'nbformat_minor':5,'metadata':original['metadata'],'cells':cells}
out=root/'notebooks/prospective/KAGGLE_V5_C2_FORENSIC_DIAGNOSTICS.ipynb'
out.write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8',newline='\n')
print('DIAGNOSTIC_LAUNCHER_GENERATED',hashlib.sha256(out.read_bytes()).hexdigest())

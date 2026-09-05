"""Generate the output-free C0 and C1 V5 execution-reset notebooks."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_URL = "https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git"


def cell(source: str) -> dict[str, object]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in source.splitlines()]}


def markdown(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": [source + "\n"]}


BOOTSTRAP = f'''import base64, os, subprocess, sys
from pathlib import Path
from kaggle_secrets import UserSecretsClient

REPOSITORY_URL={REPOSITORY_URL!r}; BRANCH='main'
ROOT=Path('/kaggle/working/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers')
def git(secret,args):
    header='AUTHORIZATION: basic '+base64.b64encode(f'x-access-token:{{secret}}'.encode()).decode()
    try:
        result=subprocess.run(['git','-c',f'http.extraHeader={{header}}',*args],text=True,capture_output=True)
        if result.returncode: raise RuntimeError((result.stderr or result.stdout).replace(header,'[REDACTED]')[-2000:])
        return result.stdout.strip()
    finally: header=None
secret=UserSecretsClient().get_secret('GITHUB_TOKEN')
if not secret: raise RuntimeError('Enable only the GITHUB_TOKEN Kaggle Secret with repository read/write access.')
try:
    if ROOT.exists():
        if not (ROOT/'.git').is_dir(): raise RuntimeError('expected clone path is occupied by a non-repository')
        if subprocess.run(['git','-C',str(ROOT),'status','--porcelain'],text=True,capture_output=True,check=True).stdout.strip(): raise RuntimeError('existing clone is dirty; start a fresh session')
        git(secret,['-C',str(ROOT),'fetch','origin',BRANCH]); git(secret,['-C',str(ROOT),'checkout',BRANCH]); git(secret,['-C',str(ROOT),'merge','--ff-only',f'origin/{{BRANCH}}'])
    else: git(secret,['clone','--branch',BRANCH,REPOSITORY_URL,str(ROOT)])
finally: secret=None
subprocess.run([sys.executable,'-m','pip','install','--quiet','-e',f'{{ROOT}}[kaggle,dev]'],check=True)
subprocess.run([sys.executable,'-m','pip','install','--quiet','mujoco==3.2.3','git+https://github.com/ARISE-Initiative/robosuite.git@51cc01785bab80ffeed20da15e67d7dd4140e76a','git+https://github.com/ARISE-Initiative/robomimic.git@7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9'],check=True)
os.chdir(ROOT); sys.path.insert(0,str(ROOT/'src'))
SOURCE_COMMIT=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip()'''


def notebook(cells: list[dict[str, object]]) -> dict[str, object]:
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}


def write(name: str, content: dict[str, object]) -> None:
    (ROOT / 'notebooks/prospective' / name).write_text(json.dumps(content, indent=1) + '\n', encoding='utf-8')


write('KAGGLE_V5_RUNTIME_BASELINE.ipynb', notebook([
    markdown('# V5 C0 runtime payload baseline\n\nRun this notebook twice in two fresh private Kaggle sessions before C1. It opens no dataset and performs no scientific work. After Session A, save the candidate JSON as a private Dataset with the filename `hispa-v5-execution-runtime-candidate-a.json`; attach it to Session B.'),
    cell(BOOTSTRAP),
    cell("""from hispa.cli.validate_repository import main as validate_repository
from hispa.cli.result import parse_cli_result
from hispa.artifacts.records import sha256_file
from IPython.display import FileLink, display
assert validate_repository()==0
candidate=Path('/kaggle/working/hispa-v5-execution-runtime-candidate.json')
if candidate.exists(): raise RuntimeError('start a fresh Kaggle session; refusing to overwrite C0 candidate')
completed=subprocess.run([sys.executable,'-m','hispa.cli.v5_runtime','--root',str(ROOT),'capture-candidate','--output',str(candidate)],cwd=ROOT,text=True,capture_output=True)
print(completed.stdout)
if completed.returncode!=0: raise RuntimeError(completed.stderr or completed.stdout)
RESULT=parse_cli_result(completed.stdout)
display(FileLink(str(candidate)))
first=sorted(path for path in Path('/kaggle/input').rglob('hispa-v5-execution-runtime-candidate-a.json') if path.is_file() and not path.is_symlink())
if not first:
    print('C0 SESSION A COMPLETE: save this exact JSON in a private Kaggle Dataset under the required -a filename; then run this notebook once more in a fresh session with that Dataset attached.')
else:
    if len(first)!=1: raise RuntimeError('attach exactly one Session-A runtime candidate')
    comparison=subprocess.run([sys.executable,'-m','hispa.cli.v5_runtime','--root',str(ROOT),'compare','--first',str(first[0]),'--second',str(candidate)],cwd=ROOT,text=True,capture_output=True)
    print(comparison.stdout)
    if comparison.returncode not in (0,2): raise RuntimeError(comparison.stderr or comparison.stdout)
    RESULT=parse_cli_result(comparison.stdout)
    if RESULT['decision']!='RUNTIME_EXECUTION_BASELINE_MATCH': raise RuntimeError('INVALID_EXECUTION_BASELINE: stop; do not run C1')
    print('C0 SESSION B COMPLETE: preserve both candidates and request independent review. A reviewer must run v5_runtime approve and make the separate governance-only amendment commit before C1.')
print('HISPA_C0_RESULT_JSON='+json.dumps(RESULT,sort_keys=True,separators=(',',':')))"""),
]))

write('KAGGLE_V5_COLLECTOR_TRAINING.ipynb', notebook([
    markdown('# V5-C1 prospective bounded collector training\n\nRun only after the reviewed C0 execution-runtime amendment is committed. Attach one private Dataset containing exactly the two locked C1 input files. A valid training `FAIL` is preserved as `FAIL_PENDING_CUSTODY`; it is not a notebook error.'),
    cell(BOOTSTRAP),
    cell("""from hispa.cli.validate_repository import main as validate_repository
from hispa.cli.result import parse_cli_result
from hispa.artifacts.records import sha256_file
from hispa.governance.v5_protocol import attest_execution_runtime, validate_v5_authorization
assert validate_repository()==0
RUNTIME=attest_execution_runtime(ROOT)
state=validate_v5_authorization(ROOT)
if state['collector_training_authorized'] is not True or state['collector_qualification_authorized'] is not False or state['test_access_authorized'] is not False: raise RuntimeError('collector-training authorization state is not exact')
EXPECTED={'collector_training_derived.hdf5':'6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa','bootstrap_training_manifest.json':'dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493'}
INPUTS={}
for name,digest in EXPECTED.items():
    matches=sorted(path for path in Path('/kaggle/input').rglob(name) if path.is_file() and not path.is_symlink() and sha256_file(path)==digest)
    if len(matches)!=1 or sha256_file(matches[0])!=digest: raise RuntimeError(f'expected exactly one double-hash-valid {name}')
    INPUTS[name]=matches[0]
PRIVATE_OUTPUT=Path('/kaggle/working/hispa-v5-prospective-collector-training')
print('PASS: C1 runtime, authorization, and exact private inputs verified')"""),
    cell("""command=[sys.executable,'-m','hispa.cli.v5_collector','--root',str(ROOT),'train','--dataset',str(INPUTS['collector_training_derived.hdf5']),'--bootstrap-manifest',str(INPUTS['bootstrap_training_manifest.json']),'--private-output',str(PRIVATE_OUTPUT),'--device','cuda']
process=subprocess.Popen(command,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=1)
lines=[]
for line in process.stdout: print(line,end=''); lines.append(line)
returncode=process.wait(); output=''.join(lines); RESULT=parse_cli_result(output)
if returncode not in (0,2): raise RuntimeError(output[-8000:])
RUN_DIRECTORY=Path(RESULT['run_directory']); print('TRAINING_DECISION',RESULT['decision'])"""),
    cell("""from hispa.training.v5_collector import audit_training_run
from hispa.governance.v5_delivery import push_v5_evidence
AUDITED=audit_training_run(ROOT,RUN_DIRECTORY)
secret=UserSecretsClient().get_secret('GITHUB_TOKEN')
if not secret: raise RuntimeError('GITHUB_TOKEN disappeared before evidence delivery')
os.environ['GITHUB_TOKEN']=secret
try: EVIDENCE_COMMIT=push_v5_evidence(ROOT,stage='collector_training',run_directory=RUN_DIRECTORY,base_commit=SOURCE_COMMIT)
finally: os.environ.pop('GITHUB_TOKEN',None); secret=None
print('PUBLIC_EVIDENCE_COMMIT',EVIDENCE_COMMIT)"""),
    cell("""import hashlib, json, zipfile
from IPython.display import FileLink, HTML, display
archive=Path('/kaggle/working/hispa-v5-prospective-collector-training.zip')
if archive.exists(): raise RuntimeError('start a fresh Kaggle session; refusing to overwrite private training archive')
executed=Path('/kaggle/working/__notebook__.ipynb')
if not executed.is_file(): raise RuntimeError('executed Kaggle notebook export is unavailable; stop before private custody packaging')
handoff=PRIVATE_OUTPUT/'private_handoff.json'
if handoff.exists(): raise RuntimeError('private training output already contains a custody handoff')
handoff.write_text(json.dumps({'schema_version':'hispa-v5-private-handoff/v1','stage':'collector_training','run_id':RESULT['run_id'],'scientific_decision':RESULT['decision'],'public_evidence_commit':EVIDENCE_COMMIT,'public_evidence_decision_sha256':sha256_file(RUN_DIRECTORY/'training_decision.json'),'executed_notebook_sha256':sha256_file(executed),'archive_filename':archive.name},sort_keys=True,separators=(',',':'))+'\\n',encoding='utf-8')
expected=sorted(path.relative_to(PRIVATE_OUTPUT).as_posix() for path in PRIVATE_OUTPUT.rglob('*') if path.is_file())
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
    for relative in expected: bundle.write(PRIVATE_OUTPUT/relative,relative)
with zipfile.ZipFile(archive,'r') as bundle:
    if bundle.testzip() is not None or sorted(bundle.namelist())!=expected: raise RuntimeError('private ZIP inventory or CRC validation failed')
archive_sha=sha256_file(archive); sidecar=archive.with_suffix('.zip.sha256'); sidecar.write_text(archive_sha+'  '+archive.name+'\\n',encoding='utf-8')
relative=RUN_DIRECTORY.relative_to(ROOT).as_posix(); web=REPOSITORY_URL.removesuffix('.git')
display(HTML(f\"<a href='{web}/commit/{EVIDENCE_COMMIT}' target='_blank'>Verified public C1 evidence commit</a><br><a href='{web}/tree/{EVIDENCE_COMMIT}/{relative}' target='_blank'>Public C1 evidence directory</a>\"))
display(FileLink(str(archive))); display(FileLink(str(sidecar)))
NOTEBOOK_DECISION=('PASS_PENDING_CUSTODY' if RESULT['decision']=='PASS' else 'FAIL_PENDING_CUSTODY')
print('HISPA_C1_RESULT_JSON='+json.dumps({'decision':NOTEBOOK_DECISION,'scientific_decision':RESULT['decision'],'run_id':RESULT['run_id'],'public_evidence_commit':EVIDENCE_COMMIT,'private_archive_sha256':archive_sha,'custody_required':True},sort_keys=True,separators=(',',':')))
print('STOP: save the ZIP, sidecar, executed notebook export, and complete PRIVATE_OUTPUT as one versioned private Kaggle Dataset. Fresh-clone custody audit and separate C2 authorization are mandatory; do not run C2.')"""),
]))


for name in ('KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb', 'KAGGLE_V5_DATASET_COLLECTION.ipynb'):
    path = ROOT / 'notebooks/prospective' / name
    existing = json.loads(path.read_text(encoding='utf-8'))
    for item in existing['cells']:
        if item.get('cell_type') != 'code':
            continue
        source = ''.join(item.get('source', []))
        old = '''from hispa.governance.v5_protocol import reconcile_runtime_package_hashes
from IPython.display import FileLink,display
RUNTIME_RECONCILIATION=Path('/kaggle/working/hispa-v5-runtime-reconciliation.json')
runtime=reconcile_runtime_package_hashes(ROOT/'governance/v5/runtime_manifest.json',RUNTIME_RECONCILIATION,python_executable=sys.executable)
print('RUNTIME_RECONCILIATION',json.dumps(runtime,sort_keys=True))
if runtime['decision'] not in {'RUNTIME_ALREADY_ATTESTED','RUNTIME_RECONCILED'}:
    display(FileLink(str(RUNTIME_RECONCILIATION)))
    raise RuntimeError('immutable V5 runtime could not be reconciled; download the displayed diagnostic and stop')
'''
        if old in source:
            source = source.replace(old, '''from hispa.governance.v5_protocol import attest_execution_runtime
RUNTIME=attest_execution_runtime(ROOT)
print('PASS: approved V5 execution payload baseline attested before data access')
''')
        source = source.replace(
            'from hispa.governance.v5_protocol import validate_runtime_manifest,validate_v5_authorization',
            'from hispa.governance.v5_protocol import attest_execution_runtime,validate_v5_authorization',
        ).replace(
            "assert validate_repository()==0; state=validate_v5_authorization(ROOT); validate_runtime_manifest(ROOT/'governance/v5/runtime_manifest.json')",
            'assert validate_repository()==0; state=validate_v5_authorization(ROOT); attest_execution_runtime(ROOT)',
        )
        item['source'] = [line + '\n' for line in source.splitlines()]
    final = existing['cells'][-1]
    if name == 'KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb':
        source = '''import zipfile
from IPython.display import FileLink,HTML,display
archive=Path('/kaggle/working/hispa-v5-prospective-collector-qualification.zip')
if archive.exists(): raise RuntimeError('start a fresh Kaggle session; refusing to overwrite private qualification archive')
executed=Path('/kaggle/working/__notebook__.ipynb')
if not executed.is_file(): raise RuntimeError('executed Kaggle notebook export is unavailable; stop before private custody packaging')
handoff=PRIVATE_OUTPUT/'private_handoff.json'
if handoff.exists(): raise RuntimeError('private qualification output already contains a custody handoff')
handoff.write_text(json.dumps({'schema_version':'hispa-v5-private-handoff/v1','stage':'collector_qualification','run_id':RUN_DIRECTORY.name,'scientific_decision':AUDITED['decision'],'public_evidence_commit':EVIDENCE_COMMIT,'public_evidence_decision_sha256':sha256_file(RUN_DIRECTORY/'qualification_decision.json'),'executed_notebook_sha256':sha256_file(executed),'archive_filename':archive.name},sort_keys=True,separators=(',',':'))+'\\n',encoding='utf-8')
expected=sorted(path.relative_to(PRIVATE_OUTPUT).as_posix() for path in PRIVATE_OUTPUT.rglob('*') if path.is_file())
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
    for relative in expected: bundle.write(PRIVATE_OUTPUT/relative,relative)
with zipfile.ZipFile(archive,'r') as bundle:
    if bundle.testzip() is not None or sorted(bundle.namelist())!=expected: raise RuntimeError('private ZIP inventory or CRC validation failed')
archive_sha=sha256_file(archive); archive.with_suffix('.zip.sha256').write_text(archive_sha+'  '+archive.name+'\\n',encoding='utf-8')
web=REPOSITORY_URL.removesuffix('.git'); relative=RUN_DIRECTORY.relative_to(ROOT).as_posix()
display(HTML(f"<a href='{web}/commit/{EVIDENCE_COMMIT}' target='_blank'>Verified public C2 evidence commit</a><br><a href='{web}/tree/{EVIDENCE_COMMIT}/{relative}' target='_blank'>Public C2 evidence directory</a>")); display(FileLink(str(archive)))
decision='PASS_PENDING_CUSTODY' if AUDITED['decision']=='PASS' else 'FAIL_PENDING_CUSTODY'
print('HISPA_C2_RESULT_JSON='+json.dumps({'decision':decision,'scientific_decision':AUDITED['decision'],'public_evidence_commit':EVIDENCE_COMMIT,'private_archive_sha256':archive_sha,'custody_required':True},sort_keys=True,separators=(',',':')))
print('STOP: preserve the complete private Dataset and executed notebook; fresh-clone audit precedes any authorization.')'''
        final['source'] = [line + '\n' for line in source.splitlines()]
    else:
        source = '''import zipfile
from IPython.display import FileLink,HTML,display
archive=Path('/kaggle/working/hispa-v5-sr-pg-lift-200.zip')
if archive.exists(): raise RuntimeError('start a fresh Kaggle session; refusing to overwrite private collection archive')
executed=Path('/kaggle/working/__notebook__.ipynb')
if not executed.is_file(): raise RuntimeError('executed Kaggle notebook export is unavailable; stop before private custody packaging')
handoff=PRIVATE_OUTPUT/'private_handoff.json'
if handoff.exists(): raise RuntimeError('private collection output already contains a custody handoff')
handoff.write_text(json.dumps({'schema_version':'hispa-v5-private-handoff/v1','stage':'collection','run_id':RUN_DIRECTORY.name,'scientific_decision':AUDITED['decision'],'public_evidence_commit':EVIDENCE_COMMIT,'public_evidence_decision_sha256':sha256_file(RUN_DIRECTORY/'collection_decision.json'),'executed_notebook_sha256':sha256_file(executed),'archive_filename':archive.name},sort_keys=True,separators=(',',':'))+'\\n',encoding='utf-8')
expected=sorted(path.relative_to(PRIVATE_OUTPUT).as_posix() for path in PRIVATE_OUTPUT.rglob('*') if path.is_file())
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
    for relative in expected: bundle.write(PRIVATE_OUTPUT/relative,relative)
with zipfile.ZipFile(archive,'r') as bundle:
    if bundle.testzip() is not None or sorted(bundle.namelist())!=expected: raise RuntimeError('private ZIP inventory or CRC validation failed')
archive_sha=sha256_file(archive); archive.with_suffix('.zip.sha256').write_text(archive_sha+'  '+archive.name+'\\n',encoding='utf-8')
web=REPOSITORY_URL.removesuffix('.git'); relative=RUN_DIRECTORY.relative_to(ROOT).as_posix()
display(HTML(f"<a href='{web}/commit/{EVIDENCE_COMMIT}' target='_blank'>Verified public C3 evidence commit</a><br><a href='{web}/tree/{EVIDENCE_COMMIT}/{relative}' target='_blank'>Public C3 evidence directory</a>")); display(FileLink(str(archive)))
decision='PASS_PENDING_CUSTODY' if AUDITED['decision']=='PASS' else 'FAIL_PENDING_CUSTODY'
print('HISPA_C3_RESULT_JSON='+json.dumps({'decision':decision,'scientific_decision':AUDITED['decision'],'public_evidence_commit':EVIDENCE_COMMIT,'private_archive_sha256':archive_sha,'custody_required':True},sort_keys=True,separators=(',',':')))
print('STOP: preserve the complete private Dataset and executed notebook; fresh-clone audit precedes any Phase 1 authorization.')'''
        final['source'] = [line + '\n' for line in source.splitlines()]
    path.write_text(json.dumps(existing, indent=1) + '\n', encoding='utf-8')

"""Generate the output-free C0 and C1 V5 execution-reset notebooks."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GITHUB_GIT_HELPER = (ROOT / "src/hispa/governance/github_auth.py").read_text(encoding="utf-8")
GITHUB_GIT_HELPER = GITHUB_GIT_HELPER[GITHUB_GIT_HELPER.index("def git("):].rstrip()
PYTHON_PREFLIGHT = (ROOT / "src/hispa/runtime/v5_image.py").read_text(encoding="utf-8")
PYTHON_PREFLIGHT = PYTHON_PREFLIGHT[PYTHON_PREFLIGHT.index("def require_v5_python("):].rstrip()
REPOSITORY_URL = "https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git"


def cell(source: str) -> dict[str, object]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in source.splitlines()]}


def markdown(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": [source + "\n"]}


BOOTSTRAP = f'''import base64, json, os, subprocess, sys
from pathlib import Path
{PYTHON_PREFLIGHT}
require_v5_python()
from kaggle_secrets import UserSecretsClient

REPOSITORY_URL={REPOSITORY_URL!r}; BRANCH='main'
ROOT=Path('/kaggle/working/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers')
{GITHUB_GIT_HELPER}
secret=UserSecretsClient().get_secret('GITHUB_TOKEN')
if not secret: raise RuntimeError('Enable only the GITHUB_TOKEN Kaggle Secret with repository read/write access.')
try:
    if ROOT.exists():
        if not (ROOT/'.git').is_dir(): raise RuntimeError('expected clone path is occupied by a non-repository')
        if subprocess.run(['git','-C',str(ROOT),'status','--porcelain'],text=True,capture_output=True,check=True).stdout.strip(): raise RuntimeError('existing clone is dirty; start a fresh session')
        git(secret,['-C',str(ROOT),'fetch','origin',BRANCH]); git(secret,['-C',str(ROOT),'checkout',BRANCH]); git(secret,['-C',str(ROOT),'merge','--ff-only',f'origin/{{BRANCH}}'])
    else: git(secret,['clone','--branch',BRANCH,REPOSITORY_URL,str(ROOT)])
finally: secret=None
RELEASE_CERTIFICATION_REQUIRED=globals().get('RELEASE_CERTIFICATION_REQUIRED',False)
RELEASE_CERTIFICATION_READY=True
if RELEASE_CERTIFICATION_REQUIRED:
    sys.path.insert(0,str(ROOT/'src'))
    try:
        from hispa.governance.v5_release import validate_release_certification_attestation
        validate_release_certification_attestation(ROOT,require_committed=True)
    except Exception as error:
        RELEASE_CERTIFICATION_READY=False
        print('HISPA_C0_RESULT_JSON='+json.dumps({{'decision':'INVALID_PREREQUISITE','scientific_evidence':False,'error':'approved no-science release certification is absent, malformed, or stale','detail':f'{{type(error).__name__}}: {{error}}','data_accessed':False}},sort_keys=True,separators=(',',':')))
        print('STOP: C0 did not install the runtime or capture a candidate.')
EXECUTION_ATTESTATION_REQUIRED=globals().get('EXECUTION_ATTESTATION_REQUIRED',False)
EXECUTION_ATTESTATION_READY=True; EXECUTION_ATTESTATION_ERROR=None
if EXECUTION_ATTESTATION_REQUIRED:
    attestation_path=ROOT/'governance/v5/execution_runtime_attestation.json'
    try:
        attestation=json.loads(attestation_path.read_text(encoding='utf-8'))
        if attestation.get('schema_version')!='route-b-v5-execution-runtime-attestation/v2' or attestation.get('decision')!='EXECUTION_RUNTIME_APPROVED':
            raise ValueError('tracked file is not an approved V5 execution attestation')
    except (OSError,json.JSONDecodeError,ValueError) as error:
        EXECUTION_ATTESTATION_READY=False; EXECUTION_ATTESTATION_ERROR=str(error)
        print('HISPA_C1_RESULT_JSON='+json.dumps({{'decision':'INVALID_PREREQUISITE','scientific_evidence':False,'error':'approved C0 execution-runtime attestation is absent or invalid in origin/main','detail':EXECUTION_ATTESTATION_ERROR,'data_accessed':False,'next_action':'run KAGGLE_V5_RUNTIME_BASELINE.ipynb in two fresh no-data sessions, preserve both candidates, then obtain the reviewed execution-runtime-amendment commit'}},sort_keys=True,separators=(',',':')))
        print('STOP: C1 did not install the scientific runtime, discover attachments, open data, or begin training.')
if RELEASE_CERTIFICATION_READY and EXECUTION_ATTESTATION_READY:
    subprocess.run([sys.executable,str(ROOT/'scripts/v5_kaggle_bootstrap.py'),'--root',str(ROOT)],check=True)
    os.chdir(ROOT); sys.path.insert(0,str(ROOT/'src'))
    SOURCE_COMMIT=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip()'''


def guarded(source: str) -> str:
    """Make a scientific cell a no-op after a clean prerequisite stop."""
    return "if RELEASE_CERTIFICATION_READY and EXECUTION_ATTESTATION_READY:\n" + textwrap.indent(source, "    ")


def notebook(cells: list[dict[str, object]]) -> dict[str, object]:
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}


def write(name: str, content: dict[str, object]) -> None:
    (ROOT / 'notebooks/prospective' / name).write_text(json.dumps(content, indent=1) + '\n', encoding='utf-8', newline="\n")


write('KAGGLE_V5_RUNTIME_BASELINE.ipynb', notebook([
    markdown('# V5 C0 runtime payload baseline\n\nRun this notebook twice in two fresh private Kaggle sessions before C1. It opens no scientific dataset and performs no science. Session A captures candidate A first, then API-creates a verified private version-1 handoff Dataset. Attach exactly that version to fresh Session B. Storage tooling is installed only after each runtime measurement is complete.'),
    cell("RELEASE_CERTIFICATION_REQUIRED=True\n" + BOOTSTRAP),
    cell(guarded("""from hispa.cli.validate_repository import main as validate_repository
from hispa.cli.result import parse_cli_result
from hispa.artifacts.records import atomic_json_write, sha256_file
from IPython.display import FileLink, display
import shutil, zipfile
assert validate_repository()==0
first=sorted(path for path in Path('/kaggle/input').rglob('hispa-v5-execution-runtime-candidate-a.json') if path.is_file() and not path.is_symlink())
if len(first)>1: raise RuntimeError('attach at most one Session-A runtime candidate')
candidate=Path('/kaggle/working')/('hispa-v5-execution-runtime-candidate-b.json' if first else 'hispa-v5-execution-runtime-candidate-a.json')
if candidate.exists(): raise RuntimeError('start a fresh Kaggle session; refusing to overwrite C0 candidate')
completed=subprocess.run([sys.executable,'-m','hispa.cli.v5_runtime','--root',str(ROOT),'capture-candidate','--output',str(candidate)],cwd=ROOT,text=True,capture_output=True)
print(completed.stdout)
RESULT=parse_cli_result(completed.stdout)
C0_CAPTURE_READY=completed.returncode==0 and RESULT.get('decision')=='RUNTIME_EXECUTION_CANDIDATE'
if not C0_CAPTURE_READY:
    print('STOP: C0 candidate capture was INVALID. No data was accessed and no candidate was accepted; preserve the terminal JSON for diagnosis.')
if C0_CAPTURE_READY:
    display(FileLink(str(candidate)))
    if not first:
        import datetime as dt
        handoff=Path('/kaggle/working/hispa-v5-c0-a-handoff')
        handoff_receipt=Path('/kaggle/working/hispa-v5-c0-a-dataset-receipt.json')
        handoff_run_id=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        handoff_recovery=Path('/kaggle/working/hispa-v5-c0-a-storage-recovery.json')
        HANDOFF_STATUS={'decision':'DELIVERY_PENDING','scientific_evidence':False,'runtime_candidate_decision':RESULT['decision'],'storage_stage':'c0_a','storage_run_id':handoff_run_id,'storage_root':str(handoff),'receipt_path':str(handoff_receipt),'candidate_path':str(candidate),'recovery_path':str(handoff_recovery)}
        atomic_json_write(handoff_recovery,HANDOFF_STATUS)
        try:
            handoff.mkdir()
            shutil.copyfile(candidate,handoff/'hispa-v5-execution-runtime-candidate-a.json')
            subprocess.run([sys.executable,'-m','pip','install','-q','kaggle==2.2.4','kagglehub==1.0.2','kagglesdk==0.1.37'],check=True)
            kaggle_token=UserSecretsClient().get_secret('KAGGLE_API_TOKEN'); kaggle_owner=UserSecretsClient().get_secret('HISPA_KAGGLE_OWNER')
            if not kaggle_token or not kaggle_owner: raise RuntimeError('missing post-capture Kaggle storage secrets')
            storage_env=os.environ.copy(); storage_env['KAGGLE_API_TOKEN']=kaggle_token; storage_env['HISPA_KAGGLE_OWNER']=kaggle_owner
            handoff_cmd=subprocess.run([sys.executable,'-m','hispa.cli.v5_kaggle','create','--custody-root',str(handoff),'--stage','c0_a','--run-id',handoff_run_id,'--receipt',str(handoff_receipt)],cwd=ROOT,text=True,capture_output=True,env=storage_env)
            print(handoff_cmd.stdout); print(handoff_cmd.stderr,file=sys.stderr)
            HANDOFF=parse_cli_result(handoff_cmd.stdout)
            HANDOFF_STATUS['upload_result']=HANDOFF
            if handoff_cmd.returncode!=0 or HANDOFF.get('decision')!='KAGGLE_DATASET_VERIFIED': raise RuntimeError('API handoff did not verify immutable version 1')
            HANDOFF_STATUS.update({'decision':'DELIVERY_VERIFIED','dataset_handle':HANDOFF['dataset_handle'],'dataset_version':HANDOFF['dataset_version'],'receipt':str(handoff_receipt)})
            atomic_json_write(handoff_recovery,HANDOFF_STATUS)
            display(FileLink(str(handoff_receipt)))
            print('C0 SESSION A COMPLETE: attach exactly',HANDOFF['dataset_handle'],'version',HANDOFF['dataset_version'],'to a fresh Session B.')
        except Exception as error:
            HANDOFF_STATUS.update({'decision':'DELIVERY_PENDING','error_type':type(error).__name__,'error':str(error)[-1000:]})
            atomic_json_write(handoff_recovery,HANDOFF_STATUS)
            print('C0 SESSION A CAPTURE REMAINS VALID. Storage finalization is pending; retry storage only and do not recapture the runtime.')
        finally:
            kaggle_token=None if 'kaggle_token' in locals() else None
            if 'storage_env' in locals():
                storage_env.pop('KAGGLE_API_TOKEN',None); storage_env.pop('HISPA_KAGGLE_OWNER',None)
        print('HISPA_C0_STORAGE_JSON='+json.dumps(HANDOFF_STATUS,sort_keys=True,separators=(',',':')))
    else:
        comparison=subprocess.run([sys.executable,'-m','hispa.cli.v5_runtime','--root',str(ROOT),'compare','--first',str(first[0]),'--second',str(candidate)],cwd=ROOT,text=True,capture_output=True)
        print(comparison.stdout)
        RESULT=parse_cli_result(comparison.stdout)
        C0_COMPARISON_READY=comparison.returncode==0 and RESULT.get('decision')=='RUNTIME_EXECUTION_BASELINE_MATCH'
        if not C0_COMPARISON_READY:
            print('STOP: INVALID_EXECUTION_BASELINE. Preserve both candidates and do not run C1.')
        if C0_COMPARISON_READY:
            review=Path('/kaggle/working/hispa-v5-c0-review-bundle'); review.mkdir()
            shutil.copyfile(first[0],review/'hispa-v5-execution-runtime-candidate-a.json')
            shutil.copyfile(candidate,review/'hispa-v5-execution-runtime-candidate-b.json')
            (review/'comparison.json').write_text(json.dumps(RESULT,sort_keys=True,separators=(',',':'))+'\\n',encoding='utf-8')
            archive=Path('/kaggle/working/hispa-v5-c0-review-bundle.zip')
            with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
                for item in sorted(review.iterdir()): bundle.write(item,item.name)
            with zipfile.ZipFile(archive,'r') as bundle:
                if bundle.testzip() is not None or sorted(bundle.namelist())!=sorted(item.name for item in review.iterdir()): raise RuntimeError('C0 review bundle failed CRC or inventory validation')
            sidecar=archive.with_suffix('.zip.sha256'); sidecar.write_text(sha256_file(archive)+'  '+archive.name+'\\n',encoding='utf-8')
            display(FileLink(str(archive))); display(FileLink(str(sidecar)))
            import datetime as dt
            review_custody=Path('/kaggle/working/hispa-v5-c0-review-custody')
            review_receipt=Path('/kaggle/working/hispa-v5-c0-review-dataset-receipt.json')
            review_run_id=dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            review_recovery=Path('/kaggle/working/hispa-v5-c0-review-storage-recovery.json')
            REVIEW_STORAGE_STATUS={'decision':'DELIVERY_PENDING','scientific_evidence':False,'runtime_comparison_decision':RESULT['decision'],'storage_stage':'c0_review','storage_run_id':review_run_id,'storage_root':str(review_custody),'receipt_path':str(review_receipt),'review_archive':str(archive),'review_sidecar':str(sidecar),'recovery_path':str(review_recovery)}
            atomic_json_write(review_recovery,REVIEW_STORAGE_STATUS)
            try:
                review_custody.mkdir()
                shutil.copytree(review,review_custody/'review')
                shutil.copyfile(archive,review_custody/archive.name); shutil.copyfile(sidecar,review_custody/sidecar.name)
                subprocess.run([sys.executable,'-m','pip','install','-q','kaggle==2.2.4','kagglehub==1.0.2','kagglesdk==0.1.37'],check=True)
                kaggle_token=UserSecretsClient().get_secret('KAGGLE_API_TOKEN'); kaggle_owner=UserSecretsClient().get_secret('HISPA_KAGGLE_OWNER')
                if not kaggle_token or not kaggle_owner: raise RuntimeError('missing post-comparison Kaggle storage secrets')
                storage_env=os.environ.copy(); storage_env['KAGGLE_API_TOKEN']=kaggle_token; storage_env['HISPA_KAGGLE_OWNER']=kaggle_owner
                review_cmd=subprocess.run([sys.executable,'-m','hispa.cli.v5_kaggle','create','--custody-root',str(review_custody),'--stage','c0_review','--run-id',review_run_id,'--receipt',str(review_receipt)],cwd=ROOT,text=True,capture_output=True,env=storage_env)
                print(review_cmd.stdout); print(review_cmd.stderr,file=sys.stderr)
                REVIEW_STORAGE=parse_cli_result(review_cmd.stdout)
                REVIEW_STORAGE_STATUS['upload_result']=REVIEW_STORAGE
                if review_cmd.returncode!=0 or REVIEW_STORAGE.get('decision')!='KAGGLE_DATASET_VERIFIED': raise RuntimeError('review Dataset did not verify immutable version 1')
                REVIEW_STORAGE_STATUS.update({'decision':'DELIVERY_VERIFIED','dataset_handle':REVIEW_STORAGE['dataset_handle'],'dataset_version':REVIEW_STORAGE['dataset_version'],'receipt':str(review_receipt)})
                atomic_json_write(review_recovery,REVIEW_STORAGE_STATUS)
                display(FileLink(str(review_receipt)))
                print('C0 SESSION B COMPLETE: provide the untouched review bundle plus verified private Dataset handle/version for independent review; approval and the governance-only amendment commit are mandatory before C1.')
            except Exception as error:
                REVIEW_STORAGE_STATUS.update({'decision':'DELIVERY_PENDING','error_type':type(error).__name__,'error':str(error)[-1000:]})
                atomic_json_write(review_recovery,REVIEW_STORAGE_STATUS)
                print('C0 A/B COMPARISON REMAINS PASS. Review storage finalization is pending; retry storage only and do not recapture either candidate.')
            finally:
                kaggle_token=None if 'kaggle_token' in locals() else None
                if 'storage_env' in locals():
                    storage_env.pop('KAGGLE_API_TOKEN',None); storage_env.pop('HISPA_KAGGLE_OWNER',None)
            print('HISPA_C0_STORAGE_JSON='+json.dumps(REVIEW_STORAGE_STATUS,sort_keys=True,separators=(',',':')))
print('HISPA_C0_RESULT_JSON='+json.dumps(RESULT,sort_keys=True,separators=(',',':')))""")),
]))

write('KAGGLE_V5_COLLECTOR_TRAINING.ipynb', notebook([
    markdown('# V5-C1 prospective bounded collector training\n\nRun only after the reviewed C0 execution-runtime amendment is committed. Attach one private Dataset containing exactly the two locked C1 input files. A valid training `FAIL` is preserved as `FAIL_PENDING_CUSTODY`; it is not a notebook error.'),
    cell("EXECUTION_ATTESTATION_REQUIRED=True\n" + BOOTSTRAP),
    cell(guarded("""from hispa.cli.validate_repository import main as validate_repository
from hispa.cli.result import parse_cli_result
from hispa.artifacts.records import sha256_file
from hispa.governance.v5_protocol import attest_execution_runtime, validate_v5_authorization
from hispa.governance.v5_inputs import validate_c1_input_dataset_receipt
assert validate_repository()==0
RUNTIME=attest_execution_runtime(ROOT)
C1_INPUT_RECEIPT=validate_c1_input_dataset_receipt(ROOT)
state=validate_v5_authorization(ROOT)
if state['collector_training_authorized'] is not True or state['collector_qualification_authorized'] is not False or state['test_access_authorized'] is not False: raise RuntimeError('collector-training authorization state is not exact')
EXPECTED={'collector_training_derived.hdf5':'6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa','bootstrap_training_manifest.json':'dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493'}
INPUTS={}
for name,digest in EXPECTED.items():
    matches=sorted(path for path in Path('/kaggle/input').rglob(name) if path.is_file() and not path.is_symlink() and sha256_file(path)==digest)
    if len(matches)!=1 or sha256_file(matches[0])!=digest: raise RuntimeError(f'expected exactly one double-hash-valid {name}')
    INPUTS[name]=matches[0]
CUSTODY_ROOT=Path('/kaggle/working/hispa-v5-custody-collector-training')
PRIVATE_OUTPUT=CUSTODY_ROOT/'payload'
print('PASS: C1 runtime, authorization, and exact private inputs verified')""")),
    cell(guarded("""from hispa.runtime.v5_determinism import scientific_child_environment
command=[sys.executable,'-m','hispa.cli.v5_collector','--root',str(ROOT),'train','--dataset',str(INPUTS['collector_training_derived.hdf5']),'--bootstrap-manifest',str(INPUTS['bootstrap_training_manifest.json']),'--private-output',str(PRIVATE_OUTPUT),'--device','cuda']
process=subprocess.Popen(command,cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=1,env=scientific_child_environment())
lines=[]
for line in process.stdout: print(line,end=''); lines.append(line)
returncode=process.wait(); output=''.join(lines); RESULT=parse_cli_result(output)
if returncode not in (0,2): raise RuntimeError(output[-8000:])
RUN_DIRECTORY=Path(RESULT['run_directory']); print('TRAINING_DECISION',RESULT['decision'])""")),
    cell(guarded("""from hispa.training.v5_collector import audit_training_run
from hispa.governance.v5_delivery import push_v5_evidence
AUDITED=audit_training_run(ROOT,RUN_DIRECTORY)
secret=UserSecretsClient().get_secret('GITHUB_TOKEN')
if not secret: raise RuntimeError('GITHUB_TOKEN disappeared before evidence delivery')
os.environ['GITHUB_TOKEN']=secret
try: EVIDENCE_COMMIT=push_v5_evidence(ROOT,stage='collector_training',run_directory=RUN_DIRECTORY,base_commit=SOURCE_COMMIT)
finally: os.environ.pop('GITHUB_TOKEN',None); secret=None
print('PUBLIC_EVIDENCE_COMMIT',EVIDENCE_COMMIT)""")),
    cell(guarded("""import hashlib, json, shutil, zipfile
from IPython.display import FileLink, HTML, display
CUSTODY_ROOT.mkdir(parents=True,exist_ok=True)
archive=CUSTODY_ROOT/'hispa-v5-prospective-collector-training.zip'
if archive.exists(): raise RuntimeError('start a fresh Kaggle session; refusing to overwrite private training archive')
expected=sorted(path.relative_to(PRIVATE_OUTPUT).as_posix() for path in PRIVATE_OUTPUT.rglob('*') if path.is_file())
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
    for relative in expected: bundle.write(PRIVATE_OUTPUT/relative,relative)
with zipfile.ZipFile(archive,'r') as bundle:
    if bundle.testzip() is not None or sorted(bundle.namelist())!=expected: raise RuntimeError('private ZIP inventory or CRC validation failed')
archive_sha=sha256_file(archive); sidecar=archive.with_suffix('.zip.sha256'); sidecar.write_text(archive_sha+'  '+archive.name+'\\n',encoding='utf-8')
relative=RUN_DIRECTORY.relative_to(ROOT).as_posix(); web=REPOSITORY_URL.removesuffix('.git')
display(HTML(f\"<a href='{web}/commit/{EVIDENCE_COMMIT}' target='_blank'>Verified public C1 evidence commit</a><br><a href='{web}/tree/{EVIDENCE_COMMIT}/{relative}' target='_blank'>Public C1 evidence directory</a>\"))
display(FileLink(str(archive))); display(FileLink(str(sidecar)))
executed_source=Path('/kaggle/working/__notebook__.ipynb'); executed=CUSTODY_ROOT/'executed_notebook.ipynb'
custody_complete=executed_source.is_file()
if custody_complete:
    shutil.copyfile(executed_source,executed)
    handoff=CUSTODY_ROOT/'private_handoff.json'
    handoff.write_text(json.dumps({'schema_version':'hispa-v5-private-handoff/v2','stage':'collector_training','run_id':RESULT['run_id'],'scientific_decision':RESULT['decision'],'public_evidence_commit':EVIDENCE_COMMIT,'public_decision_path':relative,'public_evidence_decision_sha256':sha256_file(RUN_DIRECTORY/'training_decision.json'),'archive_filename':archive.name,'archive_sha256':archive_sha,'archive_sidecar_filename':sidecar.name,'archive_sidecar_sha256':sha256_file(sidecar),'executed_notebook_filename':executed.name,'executed_notebook_sha256':sha256_file(executed)},sort_keys=True,separators=(',',':'))+'\\n',encoding='utf-8')
    NOTEBOOK_DECISION='PASS_PENDING_CUSTODY' if RESULT['decision']=='PASS' else 'FAIL_PENDING_CUSTODY'
else:
    NOTEBOOK_DECISION='CUSTODY_INCOMPLETE'
print('HISPA_C1_RESULT_JSON='+json.dumps({'decision':NOTEBOOK_DECISION,'scientific_decision':RESULT['decision'],'run_id':RESULT['run_id'],'public_evidence_commit':EVIDENCE_COMMIT,'public_decision_path':relative,'private_dataset_root':str(CUSTODY_ROOT),'private_payload_root':str(PRIVATE_OUTPUT),'private_archive_filename':archive.name,'private_archive_sha256':archive_sha,'private_archive_sidecar_filename':sidecar.name,'private_archive_sidecar_sha256':sha256_file(sidecar),'executed_notebook_export_available':custody_complete,'custody_required':True},sort_keys=True,separators=(',',':')))
print('SAVE VERSION: preserve the whole displayed private_dataset_root as a versioned private Kaggle Dataset. File links are convenience-only; record its slug/version, then perform fresh-clone custody audit. Do not run C2.')""")),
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
        if name == 'KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb' and "checkpoints=sorted(" in source:
            source = source.replace(
                "PRIVATE_OUTPUT=Path('/kaggle/working/hispa-v5-prospective-collector-qualification')",
                "CUSTODY_ROOT=Path('/kaggle/working/hispa-v5-custody-collector-qualification'); PRIVATE_OUTPUT=CUSTODY_ROOT/'payload'",
            )
        elif name == 'KAGGLE_V5_DATASET_COLLECTION.ipynb' and "checkpoints=sorted(" in source:
            source = source.replace(
                "PRIVATE_OUTPUT=Path('/kaggle/working/hispa-v5-sr-pg-lift-200')",
                "CUSTODY_ROOT=Path('/kaggle/working/hispa-v5-custody-collection'); PRIVATE_OUTPUT=CUSTODY_ROOT/'payload'",
            )
        if name == 'KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb' and "checkpoints=sorted(" in source:
            start = source.index("checkpoints=sorted(")
            end = source.index("CHECKPOINT=checkpoints[0];", start)
            end = source.index("\n", end) + 1
            source = source[:start] + '''from hispa.artifacts.v5_custody import validate_successor_private_input
handoffs=sorted(path for path in Path('/kaggle/input').rglob('private_handoff.json') if path.is_file() and not path.is_symlink())
training_handoffs=[]
for handoff in handoffs:
    try: value=json.loads(handoff.read_text(encoding='utf-8'))
    except (OSError,json.JSONDecodeError): continue
    if value.get('schema_version')=='hispa-v5-private-handoff/v2' and value.get('stage')=='collector_training' and value.get('run_id')==TRAINING_RUN.name: training_handoffs.append(handoff)
if len(training_handoffs)!=1: raise RuntimeError('attach exactly one custody-complete private C1 Dataset with its v2 handoff')
TRAINING_PRIVATE_DATASET=training_handoffs[0].parent
TRAINING_CUSTODY=validate_successor_private_input(ROOT,stage='collector_training',run_id=TRAINING_RUN.name,decision_sha256=sha256_file(matches[0]),private_dataset_root=TRAINING_PRIVATE_DATASET,required_relative_path='selected_collector.pth',required_sha256=CHECKPOINT_HASH)
CHECKPOINT=TRAINING_CUSTODY['required_private_input']; print('PASS: exact C1 receipt-bound Dataset, checkpoint, authorization, and data verified')
''' + source[end:]
        elif name == 'KAGGLE_V5_DATASET_COLLECTION.ipynb' and "checkpoints=sorted(" in source:
            start = source.index("checkpoints=sorted(")
            end = source.index("CHECKPOINT=checkpoints[0];", start)
            end = source.index("\n", end) + 1
            source = source[:start] + '''from hispa.artifacts.v5_custody import validate_successor_private_input
handoffs=sorted(path for path in Path('/kaggle/input').rglob('private_handoff.json') if path.is_file() and not path.is_symlink())
by_stage={}
for handoff in handoffs:
    try: value=json.loads(handoff.read_text(encoding='utf-8'))
    except (OSError,json.JSONDecodeError): continue
    if value.get('schema_version')=='hispa-v5-private-handoff/v2': by_stage[(value.get('stage'),value.get('run_id'))]=handoff
training_handoff=by_stage.get(('collector_training',TRAINING_RUN.name)); qualification_handoff=by_stage.get(('collector_qualification',QUALIFICATION_RUN.name))
if training_handoff is None or qualification_handoff is None: raise RuntimeError('attach the exact custody-complete private C1 and C2 Datasets with v2 handoffs')
TRAINING_PRIVATE_DATASET=training_handoff.parent; QUALIFICATION_PRIVATE_DATASET=qualification_handoff.parent
TRAINING_CUSTODY=validate_successor_private_input(ROOT,stage='collector_training',run_id=TRAINING_RUN.name,decision_sha256=sha256_file(training_matches[0]),private_dataset_root=TRAINING_PRIVATE_DATASET,required_relative_path='selected_collector.pth',required_sha256=CHECKPOINT_HASH)
QUALIFICATION_CUSTODY=validate_successor_private_input(ROOT,stage='collector_qualification',run_id=QUALIFICATION_RUN.name,decision_sha256=sha256_file(qualification_matches[0]),private_dataset_root=QUALIFICATION_PRIVATE_DATASET)
CHECKPOINT=TRAINING_CUSTODY['required_private_input']; print('PASS: exact C1/C2 receipt-bound Datasets, checkpoint, authorization, and data verified')
''' + source[end:]
        if name == 'KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb':
            private_argument = "'--training-private-dataset',str(TRAINING_PRIVATE_DATASET),"
            while private_argument + private_argument in source:
                source = source.replace(private_argument + private_argument, private_argument)
            if "--training-private-dataset" not in source:
                source = source.replace(
                    "'--training-run',str(TRAINING_RUN),",
                    "'--training-run',str(TRAINING_RUN)," + private_argument,
                )
        elif name == 'KAGGLE_V5_DATASET_COLLECTION.ipynb':
            if "--training-private-dataset" not in source and "--qualification-private-dataset" not in source:
                source = source.replace(
                    "'--training-run',str(TRAINING_RUN),'--qualification-run',str(QUALIFICATION_RUN),",
                    "'--training-run',str(TRAINING_RUN),'--training-private-dataset',str(TRAINING_PRIVATE_DATASET),'--qualification-run',str(QUALIFICATION_RUN),'--qualification-private-dataset',str(QUALIFICATION_PRIVATE_DATASET),",
                )
        item['source'] = [line + '\n' for line in source.splitlines()]
    final = existing['cells'][-1]
    if name == 'KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb':
        source = '''import json, shutil, zipfile
from IPython.display import FileLink,HTML,display
CUSTODY_ROOT.mkdir(parents=True,exist_ok=True)
archive=CUSTODY_ROOT/'hispa-v5-prospective-collector-qualification.zip'
if archive.exists(): raise RuntimeError('start a fresh Kaggle session; refusing to overwrite private qualification archive')
expected=sorted(path.relative_to(PRIVATE_OUTPUT).as_posix() for path in PRIVATE_OUTPUT.rglob('*') if path.is_file())
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
    for relative in expected: bundle.write(PRIVATE_OUTPUT/relative,relative)
with zipfile.ZipFile(archive,'r') as bundle:
    if bundle.testzip() is not None or sorted(bundle.namelist())!=expected: raise RuntimeError('private ZIP inventory or CRC validation failed')
archive_sha=sha256_file(archive); sidecar=archive.with_suffix('.zip.sha256'); sidecar.write_text(archive_sha+'  '+archive.name+'\\n',encoding='utf-8')
web=REPOSITORY_URL.removesuffix('.git'); relative=RUN_DIRECTORY.relative_to(ROOT).as_posix()
display(HTML(f"<a href='{web}/commit/{EVIDENCE_COMMIT}' target='_blank'>Verified public C2 evidence commit</a><br><a href='{web}/tree/{EVIDENCE_COMMIT}/{relative}' target='_blank'>Public C2 evidence directory</a>")); display(FileLink(str(archive))); display(FileLink(str(sidecar)))
executed_source=Path('/kaggle/working/__notebook__.ipynb'); executed=CUSTODY_ROOT/'executed_notebook.ipynb'; custody_complete=executed_source.is_file()
if custody_complete:
    shutil.copyfile(executed_source,executed)
    (CUSTODY_ROOT/'private_handoff.json').write_text(json.dumps({'schema_version':'hispa-v5-private-handoff/v2','stage':'collector_qualification','run_id':RUN_DIRECTORY.name,'scientific_decision':AUDITED['decision'],'public_evidence_commit':EVIDENCE_COMMIT,'public_decision_path':relative,'public_evidence_decision_sha256':sha256_file(RUN_DIRECTORY/'qualification_decision.json'),'archive_filename':archive.name,'archive_sha256':archive_sha,'archive_sidecar_filename':sidecar.name,'archive_sidecar_sha256':sha256_file(sidecar),'executed_notebook_filename':executed.name,'executed_notebook_sha256':sha256_file(executed)},sort_keys=True,separators=(',',':'))+'\\n',encoding='utf-8')
decision='PASS_PENDING_CUSTODY' if AUDITED['decision']=='PASS' else 'FAIL_PENDING_CUSTODY'
if not custody_complete: decision='CUSTODY_INCOMPLETE'
print('HISPA_C2_RESULT_JSON='+json.dumps({'decision':decision,'scientific_decision':AUDITED['decision'],'run_id':RUN_DIRECTORY.name,'public_evidence_commit':EVIDENCE_COMMIT,'public_decision_path':relative,'private_dataset_root':str(CUSTODY_ROOT),'private_payload_root':str(PRIVATE_OUTPUT),'private_archive_filename':archive.name,'private_archive_sha256':archive_sha,'private_archive_sidecar_filename':sidecar.name,'private_archive_sidecar_sha256':sha256_file(sidecar),'executed_notebook_export_available':custody_complete,'custody_required':True},sort_keys=True,separators=(',',':')))
print('SAVE VERSION: preserve the whole private_dataset_root as a versioned private Kaggle Dataset. File links are convenience-only; fresh-clone custody audit precedes any authorization.')'''
        final['source'] = [line + '\n' for line in source.splitlines()]
    else:
        source = '''import json, shutil, zipfile
from IPython.display import FileLink,HTML,display
CUSTODY_ROOT.mkdir(parents=True,exist_ok=True)
archive=CUSTODY_ROOT/'hispa-v5-sr-pg-lift-200.zip'
if archive.exists(): raise RuntimeError('start a fresh Kaggle session; refusing to overwrite private collection archive')
expected=sorted(path.relative_to(PRIVATE_OUTPUT).as_posix() for path in PRIVATE_OUTPUT.rglob('*') if path.is_file())
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
    for relative in expected: bundle.write(PRIVATE_OUTPUT/relative,relative)
with zipfile.ZipFile(archive,'r') as bundle:
    if bundle.testzip() is not None or sorted(bundle.namelist())!=expected: raise RuntimeError('private ZIP inventory or CRC validation failed')
archive_sha=sha256_file(archive); sidecar=archive.with_suffix('.zip.sha256'); sidecar.write_text(archive_sha+'  '+archive.name+'\\n',encoding='utf-8')
web=REPOSITORY_URL.removesuffix('.git'); relative=RUN_DIRECTORY.relative_to(ROOT).as_posix()
display(HTML(f"<a href='{web}/commit/{EVIDENCE_COMMIT}' target='_blank'>Verified public C3 evidence commit</a><br><a href='{web}/tree/{EVIDENCE_COMMIT}/{relative}' target='_blank'>Public C3 evidence directory</a>")); display(FileLink(str(archive))); display(FileLink(str(sidecar)))
executed_source=Path('/kaggle/working/__notebook__.ipynb'); executed=CUSTODY_ROOT/'executed_notebook.ipynb'; custody_complete=executed_source.is_file()
if custody_complete:
    shutil.copyfile(executed_source,executed)
    (CUSTODY_ROOT/'private_handoff.json').write_text(json.dumps({'schema_version':'hispa-v5-private-handoff/v2','stage':'collection','run_id':RUN_DIRECTORY.name,'scientific_decision':AUDITED['decision'],'public_evidence_commit':EVIDENCE_COMMIT,'public_decision_path':relative,'public_evidence_decision_sha256':sha256_file(RUN_DIRECTORY/'collection_decision.json'),'archive_filename':archive.name,'archive_sha256':archive_sha,'archive_sidecar_filename':sidecar.name,'archive_sidecar_sha256':sha256_file(sidecar),'executed_notebook_filename':executed.name,'executed_notebook_sha256':sha256_file(executed)},sort_keys=True,separators=(',',':'))+'\\n',encoding='utf-8')
decision='PASS_PENDING_CUSTODY' if AUDITED['decision']=='PASS' else 'FAIL_PENDING_CUSTODY'
if not custody_complete: decision='CUSTODY_INCOMPLETE'
print('HISPA_C3_RESULT_JSON='+json.dumps({'decision':decision,'scientific_decision':AUDITED['decision'],'run_id':RUN_DIRECTORY.name,'public_evidence_commit':EVIDENCE_COMMIT,'public_decision_path':relative,'private_dataset_root':str(CUSTODY_ROOT),'private_payload_root':str(PRIVATE_OUTPUT),'private_archive_filename':archive.name,'private_archive_sha256':archive_sha,'private_archive_sidecar_filename':sidecar.name,'private_archive_sidecar_sha256':sha256_file(sidecar),'executed_notebook_export_available':custody_complete,'custody_required':True},sort_keys=True,separators=(',',':')))
print('SAVE VERSION: preserve the whole private_dataset_root as a versioned private Kaggle Dataset. File links are convenience-only; fresh-clone custody audit precedes any Phase 1 authorization.')'''
        final['source'] = [line + '\n' for line in source.splitlines()]
    path.write_text(json.dumps(existing, indent=1) + '\n', encoding='utf-8', newline="\n")


# Custody recovery deliberately does not install or execute the scientific runtime.
custody_bootstrap = 'CUSTODY_COMPLETION_READY=False\n' + BOOTSTRAP.split('EXECUTION_ATTESTATION_REQUIRED=globals()')[0]
custody_bootstrap = custody_bootstrap.replace(PYTHON_PREFLIGHT + '\nrequire_v5_python()\n', '')
custody_bootstrap += "\nos.chdir(ROOT); sys.path.insert(0,str(ROOT/'src'))\n"
custody_notebook = {
    'cells': [
        markdown('# V5 custody completion â€” no scientific execution\nAttach the complete saved output Dataset and the final untouched executed notebook export. Supply the exact operator metadata below. This notebook never trains, rolls out, authorizes or pushes science.'),
        cell(custody_bootstrap),
        cell('''# Explicit reviewed operator metadata. Dataset slug/version are never typed manually.
STAGE='collector_training'
RUN_ID=''
SAVED_CUSTODY_ROOT=''
FINAL_EXECUTED_NOTEBOOK=''
FINAL_EXECUTED_NOTEBOOK_SHA256=''
CUSTODY_COMPLETION_READY=all((RUN_ID,SAVED_CUSTODY_ROOT,FINAL_EXECUTED_NOTEBOOK,FINAL_EXECUTED_NOTEBOOK_SHA256))
if not CUSTODY_COMPLETION_READY: print('CUSTODY_INCOMPLETE: fill the explicit metadata; no changes were made.')'''),
        cell('''from hispa.cli.result import parse_cli_result
from hispa.artifacts.records import sha256_file
if CUSTODY_COMPLETION_READY:
    contracts={
        'collector_training':('training_decision.json','hispa-v5-prospective-collector-training.zip'),
        'collector_qualification':('qualification_decision.json','hispa-v5-prospective-collector-qualification.zip'),
        'collection':('collection_decision.json','hispa-v5-sr-pg-lift-200.zip'),
        'phase1':('phase1_decision.json','hispa-v5-phase1.zip'),
        'parity':('parity_decision.json','hispa-v5-parity.zip'),
        'reference':('reference_decision.json','hispa-v5-reference.zip'),
        'g1':('g1_decision.json','hispa-v5-g1.zip'),
        'g2':('g2_decision.json','hispa-v5-g2.zip'),
        'g3':('g3_decision.json','hispa-v5-g3.zip'),
        'g4':('g4_decision.json','hispa-v5-g4.zip'),
    }
    if STAGE not in contracts: raise ValueError('unsupported custody stage')
    decision_name,ARCHIVE_FILENAME=contracts[STAGE]
    RECOVERY_ROOT=Path('/kaggle/working')/('hispa-v5-custody-recovery-'+RUN_ID)
    public_decision=ROOT/'evidence/v5'/STAGE/'runs'/RUN_ID/decision_name
    if not public_decision.is_file(): raise RuntimeError('public decision file is absent from the fresh clone')
    PUBLIC_EVIDENCE_COMMIT=subprocess.run(['git','log','-1','--format=%H','--',public_decision.relative_to(ROOT).as_posix()],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip()
    if len(PUBLIC_EVIDENCE_COMMIT)!=40: raise RuntimeError('could not derive exact public evidence commit from decision path')
    command=[sys.executable,'-m','hispa.cli.v5_custody','complete','--root',str(ROOT),'--custody-root',str(RECOVERY_ROOT),'--stage',STAGE,'--run-id',RUN_ID,'--public-evidence-commit',PUBLIC_EVIDENCE_COMMIT,'--public-decision',str(public_decision),'--archive-filename',ARCHIVE_FILENAME,'--executed-notebook',FINAL_EXECUTED_NOTEBOOK,'--executed-notebook-sha256',FINAL_EXECUTED_NOTEBOOK_SHA256]
    if not RECOVERY_ROOT.exists(): command+=['--saved-custody-root',SAVED_CUSTODY_ROOT]
    completed=subprocess.run(command,cwd=ROOT,text=True,capture_output=True)
    print(completed.stdout)
    COMPLETION=parse_cli_result(completed.stdout)
    if completed.returncode!=0 or COMPLETION.get('decision')!='CUSTODY_COMPLETED': raise RuntimeError('custody completion failed; science must not be rerun')
    subprocess.run([sys.executable,'-m','pip','install','-q','-e',str(ROOT)+'[custody]'],check=True)
    kaggle_token=UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
    kaggle_owner=UserSecretsClient().get_secret('HISPA_KAGGLE_OWNER')
    if not kaggle_token or not kaggle_owner: raise RuntimeError('KAGGLE_API_TOKEN and HISPA_KAGGLE_OWNER are required only for no-science custody finalization')
    custody_env=os.environ.copy(); custody_env['KAGGLE_API_TOKEN']=kaggle_token; custody_env['HISPA_KAGGLE_OWNER']=kaggle_owner
    dataset_receipt=Path('/kaggle/working')/('hispa-v5-kaggle-dataset-receipt-'+RUN_ID+'.json')
    created=subprocess.run([sys.executable,'-m','hispa.cli.v5_kaggle','create','--custody-root',str(RECOVERY_ROOT),'--stage',STAGE,'--run-id',RUN_ID,'--receipt',str(dataset_receipt)],cwd=ROOT,text=True,capture_output=True,env=custody_env)
    print(created.stdout)
    DATASET_RESULT=parse_cli_result(created.stdout)
    if created.returncode!=0 or DATASET_RESULT.get('decision')!='KAGGLE_DATASET_VERIFIED': raise RuntimeError('private Dataset creation/verification failed; preserve local custody and do not rerun science')
    custody_output=ROOT/'evidence/v5/custody'/STAGE/'runs'/RUN_ID/'custody_receipt.json'
    record=subprocess.run([sys.executable,'-m','hispa.cli.v5_custody','record','--root',str(ROOT),'--private-dataset-root',str(RECOVERY_ROOT),'--private-payload-root',str(RECOVERY_ROOT/'payload'),'--archive',str(RECOVERY_ROOT/ARCHIVE_FILENAME),'--archive-sidecar',str(RECOVERY_ROOT/(ARCHIVE_FILENAME+'.sha256')),'--executed-notebook',str(RECOVERY_ROOT/'executed_notebook.ipynb'),'--private-handoff',str(RECOVERY_ROOT/'private_handoff.json'),'--output',str(custody_output),'--stage',STAGE,'--run-id',RUN_ID,'--public-evidence-commit',PUBLIC_EVIDENCE_COMMIT,'--public-decision',str(public_decision),'--kaggle-dataset-receipt',str(dataset_receipt),'--executed-notebook-sha256',FINAL_EXECUTED_NOTEBOOK_SHA256],cwd=ROOT,text=True,capture_output=True,env=custody_env)
    print(record.stdout)
    RECORD=parse_cli_result(record.stdout)
    kaggle_token=None; kaggle_owner=None; custody_env.pop('KAGGLE_API_TOKEN',None); custody_env.pop('HISPA_KAGGLE_OWNER',None)
    if record.returncode!=0: raise RuntimeError('custody receipt recording failed; science must not be rerun')
    audit=subprocess.run([sys.executable,'-m','hispa.cli.v5_custody','audit','--root',str(ROOT),'--receipt',str(custody_output),'--private-dataset-root',str(RECOVERY_ROOT)],cwd=ROOT,text=True,capture_output=True)
    print(audit.stdout)
    AUDIT=parse_cli_result(audit.stdout)
    if audit.returncode!=0 or AUDIT.get('decision')!='CUSTODY_AUDITED': raise RuntimeError('custody audit failed; science must not be rerun')
    base=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip()
    github_token=UserSecretsClient().get_secret('GITHUB_TOKEN')
    if not github_token: raise RuntimeError('GITHUB_TOKEN is required only for custody Git delivery')
    push_env=os.environ.copy(); push_env['GITHUB_TOKEN']=github_token
    push=subprocess.run([sys.executable,'-m','hispa.cli.v5_custody','push','--root',str(ROOT),'--stage',STAGE,'--run-id',RUN_ID,'--decision-sha256',sha256_file(public_decision),'--base-commit',base],cwd=ROOT,text=True,capture_output=True,env=push_env)
    github_token=None; push_env.pop('GITHUB_TOKEN',None)
    print(push.stdout)
    PUSH=parse_cli_result(push.stdout)
    if push.returncode!=0 or PUSH.get('decision')!='CUSTODY_PUSHED': raise RuntimeError('custody Git delivery failed; preserve completed custody and retry delivery only')
    print('CUSTODY_FINALIZATION_PASS: exact private Dataset version 1 was independently downloaded and byte-verified; public custody receipts were audited and pushed. No successor is authorized here.')'''),
    ],
    'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}},
    'nbformat': 4, 'nbformat_minor': 5,
}
(ROOT/'notebooks/prospective/KAGGLE_V5_CUSTODY_COMPLETION.ipynb').write_text(json.dumps(custody_notebook,indent=1)+'\n',encoding='utf-8', newline="\n")


def pending_custody_final(stage: str, label: str, archive: str, decision_name: str, scientific: str, run_id: str, stop: str) -> str:
    """Final cells never turn a valid scientific decision into a traceback."""
    return f'''from hispa.artifacts.v5_custody import package_private_payload
from IPython.display import FileLink,HTML,display
relative=RUN_DIRECTORY.relative_to(ROOT).as_posix(); web=REPOSITORY_URL.removesuffix('.git')
decision_path=relative+'/{decision_name}'
try:
    PACKAGED=package_private_payload(PRIVATE_OUTPUT,CUSTODY_ROOT,archive_filename={archive!r})
    custody_status='AWAITING_FINAL_EXPORT_AND_DATASET'
except Exception as error:
    PACKAGED={{'custody_error':f'{{type(error).__name__}}: {{error}}','private_payload_root':str(PRIVATE_OUTPUT)}}
    custody_status='CUSTODY_INCOMPLETE'
if EVIDENCE_COMMIT:
    display(HTML(f"<a href='{{web}}/commit/{{EVIDENCE_COMMIT}}' target='_blank'>Verified public {label} evidence commit</a><br><a href='{{web}}/tree/{{EVIDENCE_COMMIT}}/{{relative}}' target='_blank'>Public {label} evidence directory</a>"))
if PACKAGED.get('archive_path'): display(FileLink(PACKAGED['archive_path']))
if PACKAGED.get('archive_sidecar_path'): display(FileLink(PACKAGED['archive_sidecar_path']))
decision={{'PASS':'PASS_PENDING_CUSTODY','FAIL':'FAIL_PENDING_CUSTODY'}}.get({scientific},'INVALID')
if DELIVERY['delivery_status']=='INVALID_EVIDENCE': decision='INVALID'
print('HISPA_{label}_RESULT_JSON='+json.dumps({{'decision':decision,'scientific_decision':{scientific},'delivery_status':DELIVERY['delivery_status'],'custody_status':custody_status,'run_id':{run_id},'public_evidence_commit':EVIDENCE_COMMIT,'public_decision_path':decision_path,'evidence_directory_url':f'{{web}}/tree/{{EVIDENCE_COMMIT}}/{{relative}}' if EVIDENCE_COMMIT else None,'custody_required':True,**PACKAGED}},sort_keys=True,separators=(',',':')))
print('SAVE VERSION: preserve the entire custody root with payload, immutable inventory, ZIP and sidecar. After execution finishes, export the final executed notebook unchanged. Use v5_custody complete with its independently supplied SHA-256, then preserve the completed output as a versioned private Dataset and record/audit custody. The in-progress __notebook__.ipynb is NOT the final export. File links are convenience-only. {stop}')'''


for name, stage, label, archive, decision_name, scientific, run_id, stop in (
    ('KAGGLE_V5_COLLECTOR_TRAINING.ipynb','collector_training','C1','hispa-v5-prospective-collector-training.zip','training_decision.json',"RESULT['decision']","RESULT['run_id']",'Fresh-clone custody audit and separate C2 authorization are mandatory; do not run C2.'),
    ('KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb','collector_qualification','C2','hispa-v5-prospective-collector-qualification.zip','qualification_decision.json',"RESULT['decision']",'RUN_DIRECTORY.name','Fresh-clone custody audit and separate C3 authorization are mandatory; do not run C3.'),
    ('KAGGLE_V5_DATASET_COLLECTION.ipynb','collection','C3','hispa-v5-sr-pg-lift-200.zip','collection_decision.json',"RESULT['decision']",'RUN_DIRECTORY.name','Fresh-clone custody audit and separate D1 authorization are mandatory; do not run D1.'),
):
    path = ROOT / 'notebooks/prospective' / name
    existing = json.loads(path.read_text(encoding='utf-8'))
    # Preserve private outputs before audit/delivery can fail. Remove only our
    # generated preservation cell to make regeneration idempotent.
    existing['cells'] = [item for item in existing['cells']
                         if '# V5_PRIVATE_PRESERVATION_BEFORE_DELIVERY' not in ''.join(item.get('source', []))]
    delivery_index = next(index for index, item in enumerate(existing['cells'])
                          if any(marker in ''.join(item.get('source', [])) for marker in ('push_v5_evidence(', '# V5_SHARED_DELIVERY')))
    delivery = f'''# V5_SHARED_DELIVERY
from hispa.artifacts.v5_notebook import deliver_evidence
DELIVERY=deliver_evidence(ROOT,stage={stage!r},run_directory=RUN_DIRECTORY,base_commit=SOURCE_COMMIT,private_output=PRIVATE_OUTPUT,get_token=lambda: UserSecretsClient().get_secret('GITHUB_TOKEN'))
EVIDENCE_COMMIT=DELIVERY['public_evidence_commit']
AUDITED={{'decision':DELIVERY.get('audited_decision','INVALID')}}
print('DELIVERY_RESULT_JSON='+json.dumps(DELIVERY,sort_keys=True))'''
    if name == 'KAGGLE_V5_COLLECTOR_TRAINING.ipynb':
        delivery = guarded(delivery)
    existing['cells'][delivery_index] = cell(delivery)
    preservation = f'''# V5_PRIVATE_PRESERVATION_BEFORE_DELIVERY
from hispa.artifacts.v5_custody import package_private_payload
PRESERVATION=package_private_payload(PRIVATE_OUTPUT,CUSTODY_ROOT,archive_filename={archive!r})
print('PRIVATE_PRESERVATION_JSON='+json.dumps(PRESERVATION,sort_keys=True))
print('SAVE VERSION: preserve the entire custody root even if public delivery fails. Do not rerun science to retry delivery.')'''
    if name == 'KAGGLE_V5_COLLECTOR_TRAINING.ipynb':
        preservation = guarded(preservation)
    existing['cells'].insert(delivery_index, cell(preservation))
    final_source = pending_custody_final(stage,label,archive,decision_name,scientific,run_id,stop)
    if name == 'KAGGLE_V5_COLLECTOR_TRAINING.ipynb':
        final_source = guarded(final_source)
    existing['cells'][-1]['source'] = [line + '\n' for line in final_source.splitlines()]
    path.write_text(json.dumps(existing, indent=1) + '\n', encoding='utf-8', newline="\n")

# All prospective scientific entry points share the same pre-clone image gate.
# Storage/custody-only notebooks do not require the scientific interpreter.
for name in (
    'KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb', 'KAGGLE_V5_DATASET_COLLECTION.ipynb',
    'KAGGLE_V5_D1_PHASE1.ipynb', 'KAGGLE_V5_G0A_PARITY.ipynb',
    'KAGGLE_V5_G0B_REFERENCE.ipynb', 'KAGGLE_V5_G1_MAMBA_FIDELITY.ipynb',
    'KAGGLE_V5_G2_MAMBA_COMPETENCE.ipynb', 'KAGGLE_V5_G3_HISTORY.ipynb',
    'KAGGLE_V5_G4_ATTACK.ipynb',
):
    path = ROOT / 'notebooks/prospective' / name
    existing = json.loads(path.read_text(encoding='utf-8'))
    bootstrap_cell = next(item for item in existing['cells'] if item['cell_type'] == 'code')
    source = ''.join(bootstrap_cell['source'])
    block = PYTHON_PREFLIGHT + '\nrequire_v5_python()\n'
    if not source.startswith('import sys\n' + block):
        source = source.replace(block, '')
        source = 'import sys\n' + block + source
        bootstrap_cell['source'] = [line + '\n' for line in source.splitlines()]
    path.write_text(json.dumps(existing, indent=1) + '\n', encoding='utf-8', newline="\n")

# Normalize managed clone reuse and recoverable terminal reporting across the route.
import re
_clone_helper = (ROOT/'src/hispa/runtime/v5_stage_clone.py').read_text(encoding='utf-8')
_clone_helper = _clone_helper[_clone_helper.index('def reuse_managed_stage_clone('):].rstrip()
_stage_outputs = (
    ('COLLECTOR_TRAINING','collector_training','C1'),
    ('COLLECTOR_QUALIFICATION','collector_qualification','C2'),
    ('DATASET_COLLECTION','collection','C3'),
    ('D1_PHASE1','phase1','D1'),('G0A_PARITY','parity','G0A'),
    ('G0B_REFERENCE','reference','G0B'),('G1_MAMBA_FIDELITY','g1','G1'),
    ('G2_MAMBA_COMPETENCE','g2','G2'),('G3_HISTORY','g3','G3'),('G4_ATTACK','g4','G4'),
)
_stage_stops = {'C1':'Do not run C2.', 'C2':'Do not run C3.', 'C3':'Do not run D1.',
                'D1':'Do not run G0A.', 'G0A':'Do not run G0B yet.',
                'G0B':'A passing reference requires separate G0/G1 authorization.',
                'G1':'A passing fidelity result requires separate mamba-training authorization.',
                'G2':'Do not authorize or run G3 unless G2 is audited PASS.',
                'G3':'If G3 is FAIL, the present pilot stops.',
                'G4':'A PASS permits confirmatory planning only; a FAIL is terminal for V5.'}
for suffix, stage, label in _stage_outputs:
    path = ROOT/'notebooks/prospective'/f'KAGGLE_V5_{suffix}.ipynb'
    existing = json.loads(path.read_text(encoding='utf-8'))
    bootstrap = next(item for item in existing['cells'] if item['cell_type']=='code')
    source = ''.join(bootstrap['source'])
    pattern = r"    if ROOT\.exists\(\)( or MAMBA\.exists\(\))?: raise RuntimeError\('[^']*fresh Kaggle session'\)\n    (git\(secret,\['clone'[^\n]+)"
    match = re.search(pattern, source)
    if match:
        extra = "    if MAMBA.exists(): raise RuntimeError('G1 requires a fresh Mamba build directory')\n" if match.group(1) else ''
        source = source[:match.start()] + extra + '    if not reuse_managed_stage_clone(ROOT):\n        ' + match.group(2) + source[match.end():]
        source = source.replace("secret=UserSecretsClient().get_secret('GITHUB_TOKEN')",_clone_helper+"\nsecret=UserSecretsClient().get_secret('GITHUB_TOKEN')",1)
        bootstrap['source'] = [line+'\n' for line in source.splitlines()]
    final = existing['cells'][-1]
    final_source = ''.join(final['source'])
    # Downstream final cells also perform preservation/delivery; retain those actions.
    if suffix in ('COLLECTOR_TRAINING','COLLECTOR_QUALIFICATION','DATASET_COLLECTION'):
        prefix = ''
    else:
        marker = f"print('HISPA_{label}_RESULT_JSON='"
        assert marker in final_source, suffix
        prefix = final_source[:final_source.index(marker)]
        # On regeneration avoid appending the shared result builder twice.
        prefix = prefix.split('# V5_RECOVERABLE_TERMINAL_RESULT')[0]
    terminal = f'''# V5_RECOVERABLE_TERMINAL_RESULT
from hispa.artifacts.v5_notebook_operations import scientific_notebook_result
from IPython.display import FileLink,display
# PASS_PENDING_CUSTODY / FAIL_PENDING_CUSTODY retain the scientific decision;
# CUSTODY_INCOMPLETE requires recovery and never authorizes a successor.
OPERATOR_RESULT=scientific_notebook_result(ROOT,stage={stage!r},run_directory=RUN_DIRECTORY,scientific_decision=RESULT['decision'],delivery=DELIVERY,preservation=PRESERVATION,source_commit=SOURCE_COMMIT)
for artifact_key in ('archive_path','archive_sidecar_path'):
    if PRESERVATION.get(artifact_key):
        try: display(FileLink(PRESERVATION[artifact_key]))
        except Exception: print('Artifact links are convenience-only; preserve the printed file paths.')
print('HISPA_{label}_RESULT_JSON='+json.dumps(OPERATOR_RESULT,sort_keys=True,separators=(',',':')))
print('SAVE VERSION: preserve the entire private output and operator-result sidecar. Export the final executed notebook after completion. Recover packaging, evidence delivery and custody only; never rerun a sealed scientific measurement to fix transport. Use v5_custody complete with the final export hash. Separate fresh-clone audit and successor authorization remain mandatory. {_stage_stops[label]}')'''
    if suffix=='COLLECTOR_TRAINING':
        terminal=guarded(terminal)
    final['source']=[line+'\n' for line in (prefix+terminal).splitlines()]
    for item in existing['cells']:
        if item['cell_type']=='code':
            code=''.join(item['source']).replace('from hispa.artifacts.v5_custody import package_private_payload','from hispa.artifacts.v5_notebook_operations import preserve_private_payload as package_private_payload')
            code=code.replace("print('PASS: private D1 payload sealed before network delivery')","print('PRIVATE_PRESERVATION_JSON='+json.dumps(PRESERVATION,sort_keys=True))")
            item['source']=[line+'\n' for line in code.splitlines()]
    path.write_text(json.dumps(existing,indent=1)+'\n',encoding='utf-8',newline='\n')

# Require unique private handoffs and exact normalization ancestry.
for suffix in ('DATASET_COLLECTION','G3_HISTORY'):
    path=ROOT/'notebooks/prospective'/f'KAGGLE_V5_{suffix}.ipynb'
    existing=json.loads(path.read_text(encoding='utf-8'))
    inputs=existing['cells'][2]
    code=''.join(inputs['source'])
    if suffix=='DATASET_COLLECTION':
        code=code.replace("by_stage[(value.get('stage'),value.get('run_id'))]=handoff", "by_stage.setdefault((value.get('stage'),value.get('run_id')),[]).append(handoff)")
        code=code.replace("training_handoff=by_stage.get(('collector_training',TRAINING_RUN.name)); qualification_handoff=by_stage.get(('collector_qualification',QUALIFICATION_RUN.name))", "training_matches_private=by_stage.get(('collector_training',TRAINING_RUN.name),[]); qualification_matches_private=by_stage.get(('collector_qualification',QUALIFICATION_RUN.name),[])\nif len(training_matches_private)!=1 or len(qualification_matches_private)!=1: raise RuntimeError('exact private C1/C2 handoffs are missing or ambiguous')\ntraining_handoff=training_matches_private[0]; qualification_handoff=qualification_matches_private[0]")
    else:
        old="D1_RUN=next((p.parent for p in d1_paths if json.loads((p.parent/'dataset_binding.json').read_text(encoding='utf-8'))['accepted_dataset_sha256']==g2_input['dataset_sha256']),None)\nif D1_RUN is None: raise RuntimeError('G2-bound D1 run missing')"
        new="d1_bound=[p.parent for p in d1_paths if json.loads((p.parent/'dataset_binding.json').read_text(encoding='utf-8'))['accepted_dataset_sha256']==g2_input['dataset_sha256'] and json.loads((p.parent/'normalization_manifest.json').read_text(encoding='utf-8'))['private_statistics_sha256']==g2_input['normalization_statistics_sha256']]\nif len(d1_bound)!=1: raise RuntimeError('G2-bound D1 run missing or ambiguous')\nD1_RUN=d1_bound[0]"
        code=code.replace(old,new)
    inputs['source']=[line+'\n' for line in code.splitlines()]
    path.write_text(json.dumps(existing,indent=1)+'\n',encoding='utf-8',newline='\n')

# Resolve historical equal decisions through the authorized custody/run identity.
_CUSTODY_SELECTOR_REPAIRS={'COLLECTOR_QUALIFICATION': ("training_decisions=sorted((ROOT/'evidence/v5/collector_training/runs').glob('*/training_decision.json'))\nmatches=[path for path in training_decisions if sha256_file(path)==state['collector_qualification_evidence_sha256']]\nif len(matches)!=1: raise RuntimeError('authorized collector-training evidence is missing or ambiguous')\n", "from hispa.artifacts.v5_custody import resolve_custody_bound_decision\nmatches=[resolve_custody_bound_decision(ROOT,stage='collector_training',decision_filename='training_decision.json',decision_sha256=state['collector_qualification_evidence_sha256'],custody_sha256=state['collector_training_custody_sha256'])]\nprint('C1_CUSTODY_BOUND_RUN='+matches[0].parent.name)\n"), 'DATASET_COLLECTION': ("training_paths=sorted((ROOT/'evidence/v5/collector_training/runs').glob('*/training_decision.json')); training_matches=[path for path in training_paths if sha256_file(path)==state['collector_qualification_evidence_sha256']]\nqualification_paths=sorted((ROOT/'evidence/v5/collector_qualification/runs').glob('*/qualification_decision.json')); qualification_matches=[path for path in qualification_paths if sha256_file(path)==state['collection_evidence_sha256']]\nif len(training_matches)!=1 or len(qualification_matches)!=1: raise RuntimeError('authorized training or qualification evidence is missing or ambiguous')\n", "from hispa.artifacts.v5_custody import resolve_custody_bound_decision\ntraining_matches=[resolve_custody_bound_decision(ROOT,stage='collector_training',decision_filename='training_decision.json',decision_sha256=state['collector_qualification_evidence_sha256'],custody_sha256=state['collector_training_custody_sha256'])]\nqualification_matches=[resolve_custody_bound_decision(ROOT,stage='collector_qualification',decision_filename='qualification_decision.json',decision_sha256=state['collection_evidence_sha256'],custody_sha256=state['collector_qualification_custody_sha256'])]\n")}
_CUSTODY_SELECTOR_REPAIRS['D1_PHASE1']=("paths=sorted((ROOT/'evidence/v5/collection/runs').glob('*/collection_decision.json'))\nmatches=[p for p in paths if sha256_file(p)==state['phase1_evidence_sha256']]\nif len(matches)!=1: raise RuntimeError('authorized C3 collection evidence is missing or ambiguous')\n", "from hispa.artifacts.v5_custody import resolve_custody_bound_decision\nmatches=[resolve_custody_bound_decision(ROOT,stage='collection',decision_filename='collection_decision.json',decision_sha256=state['phase1_evidence_sha256'],custody_sha256=state['collection_custody_sha256'])]\n")
for suffix,(old,new) in _CUSTODY_SELECTOR_REPAIRS.items():
    path=ROOT/'notebooks/prospective'/f'KAGGLE_V5_{suffix}.ipynb'
    existing=json.loads(path.read_text(encoding='utf-8'))
    inputs=existing['cells'][2]
    code=''.join(inputs['source'])
    if old in code:
        code=code.replace(old,new,1)
    elif new not in code:
        raise RuntimeError('Predecessor selector generator contract changed: '+suffix)
    inputs['source']=[line+'\n' for line in code.splitlines()]
    path.write_text(json.dumps(existing,indent=1)+'\n',encoding='utf-8',newline='\n')

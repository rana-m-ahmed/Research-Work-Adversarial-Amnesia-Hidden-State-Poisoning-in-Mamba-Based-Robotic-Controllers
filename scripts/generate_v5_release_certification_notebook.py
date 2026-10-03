"""Generate the no-science V5 Kaggle release-certification notebook."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB_GIT_HELPER = (ROOT / "src/hispa/governance/github_auth.py").read_text(encoding="utf-8")
GITHUB_GIT_HELPER = GITHUB_GIT_HELPER[GITHUB_GIT_HELPER.index("def git("):].rstrip()
PYTHON_PREFLIGHT = (ROOT / "src/hispa/runtime/v5_image.py").read_text(encoding="utf-8")
PYTHON_PREFLIGHT = PYTHON_PREFLIGHT[PYTHON_PREFLIGHT.index("def require_v5_python("):].rstrip()
REPOSITORY_URL = "https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git"
MAMBA_COMMIT = "a07faffa36a7b89e754b5de972418475bcdd77b6"


def code(source: str) -> dict[str, object]:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": [line + "\n" for line in source.splitlines()]}


def markdown(source: str) -> dict[str, object]:
    return {"cell_type": "markdown", "metadata": {}, "source": [source + "\n"]}


notebook = {
    "cells": [
        markdown(
            "# V5 no-science release certification\n\n"
            "Run in a fresh private Kaggle session with Internet and exactly two T4 GPUs. "
            "Attach **no Dataset**. This notebook runs repository QA, a C0 candidate capture, "
            "isolated deterministic BC-RNN canaries, MuJoCo full-state replay, a forced source "
            "build of the exact pinned Mamba commit, reduced G1 fidelity, G4 statistical/optimizer "
            "canaries, and a custody packaging dry-run. It does not execute C1-G4 science and "
            "cannot authorize any stage."
        ),
        code(f"""import base64,json,os,subprocess,sys
from pathlib import Path
{PYTHON_PREFLIGHT}
require_v5_python()
from kaggle_secrets import UserSecretsClient
REPOSITORY_URL={REPOSITORY_URL!r}
MAMBA_COMMIT={MAMBA_COMMIT!r}
ROOT=Path('/kaggle/working/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers')
MAMBA=Path('/kaggle/working/mamba-official')
RESULT_PATH=Path('/kaggle/working/hispa-v5-release-certification.json')
if any(path.is_file() or path.is_symlink() for path in Path('/kaggle/input').rglob('*')):
    raise RuntimeError('Release certification requires no attached Kaggle Dataset.')
MANAGED_RUNTIME=os.environ.get('HISPA_V5_MANAGED')=='1'
if (ROOT.exists() and not MANAGED_RUNTIME) or MAMBA.exists() or RESULT_PATH.exists():
    raise RuntimeError('Release certification requires a fresh Kaggle session.')
{GITHUB_GIT_HELPER}
secret=UserSecretsClient().get_secret('GITHUB_TOKEN')
if not secret:
    raise RuntimeError('Enable only GITHUB_TOKEN for the private repository clone.')
try:
    if MANAGED_RUNTIME:
        if not (ROOT/'.git').is_dir() or subprocess.run(['git','-C',str(ROOT),'status','--porcelain'],text=True,capture_output=True,check=True).stdout.strip():
            raise RuntimeError('Managed release certification requires its clean prepared clone.')
    else:
        git(secret,['clone','--branch','main',REPOSITORY_URL,str(ROOT)])
finally:
    secret=None
# The full certification suite imports the actual pinned Kaggle SDK serializer.
# Keep test tooling separate from the scientific runtime dependency resolver.
subprocess.run([sys.executable,'-m','pip','install','--quiet','--no-deps','pytest==8.4.2','kagglesdk==0.1.37'],check=True)
sys.path.insert(0,str(ROOT/'src'))
from hispa.governance.v5_inputs import validate_c1_input_dataset_receipt
validate_c1_input_dataset_receipt(ROOT)
import torch
if torch.cuda.device_count()!=2 or any(torch.cuda.get_device_name(index)!='Tesla T4' for index in range(2)):
    raise RuntimeError('Release certification requires exactly two Tesla T4 GPUs; start a fresh correctly configured session.')
subprocess.run([sys.executable,str(ROOT/'scripts/v5_kaggle_bootstrap.py'),'--root',str(ROOT)],check=True)
# Fail portable QA and real replay checks before downloading/building Mamba.
PREFLIGHT=Path('/kaggle/working/hispa-v5-release-preflight.json')
subprocess.run([sys.executable,'-m','hispa.cli.v5_release_certification','--root',str(ROOT),'--preflight-only','--output',str(PREFLIGHT)],cwd=ROOT,check=True)
subprocess.run(['git','clone','https://github.com/state-spaces/mamba.git',str(MAMBA)],check=True)
subprocess.run(['git','checkout',MAMBA_COMMIT],cwd=MAMBA,check=True)
os.chdir(ROOT);sys.path.insert(0,str(ROOT/'src'))
print('RELEASE_CERT_SOURCE_COMMIT='+subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip())"""),
        code("""MAMBA_INSTALL=Path('/kaggle/working/hispa-v5-mamba-install.json')
install=subprocess.run([sys.executable,str(ROOT/'scripts/v5_mamba_source_install.py'),'--source',str(MAMBA),'--output',str(MAMBA_INSTALL)],cwd=ROOT,text=True,capture_output=True)
print(install.stdout)
if install.returncode != 0:
    print(install.stderr[-4000:])
    raise RuntimeError('Pinned Mamba forced source build/import preflight failed. Preserve the install JSON; do not start C0.')
install_result=json.loads(MAMBA_INSTALL.read_text(encoding='utf-8'))
if install_result.get('decision')!='MAMBA_BUILD_IMPORT_PASS':
    raise RuntimeError('Pinned Mamba installation did not produce PASS.')"""),
        code("""cert=subprocess.run([sys.executable,'-m','hispa.cli.v5_release_certification','--root',str(ROOT),'--mamba-source',str(MAMBA),'--mamba-install-record',str(MAMBA_INSTALL),'--output',str(RESULT_PATH)],cwd=ROOT,text=True,capture_output=True)
print(cert.stdout)
if cert.returncode != 0:
    print(cert.stderr[-4000:])
RESULT=json.loads(RESULT_PATH.read_text(encoding='utf-8'))
print('HISPA_V5_RELEASE_CERTIFICATION_JSON='+json.dumps(RESULT,sort_keys=True,separators=(',',':')))
if RESULT.get('decision')!='RELEASE_CERTIFICATION_PASS':
    raise RuntimeError('Release certification is INVALID. Preserve outputs and do not start C0.')"""),
        code("""from IPython.display import FileLink,display
display(FileLink(str(RESULT_PATH)))
display(FileLink(str(MAMBA_INSTALL)))
candidate=RESULT_PATH.parent/(RESULT_PATH.stem+'_artifacts')/'c0_candidate.json'
if candidate.is_file():
    display(FileLink(str(candidate)))
print('PASS: no-science V5 release certification completed.')
print('SAVE VERSION: preserve all /kaggle/working/hispa-v5-release-certification* outputs and the Mamba install JSON for independent review. This PASS does not authorize C0 or any scientific stage.')"""),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main() -> int:
    target = ROOT / "notebooks/prospective/KAGGLE_V5_RELEASE_CERTIFICATION.ipynb"
    target.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

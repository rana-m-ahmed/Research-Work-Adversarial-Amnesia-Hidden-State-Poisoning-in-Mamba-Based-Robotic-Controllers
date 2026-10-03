"""CPU CI proof of full pinned CUDA-payload verification and reuse; no GPU approval."""
import json
from pathlib import Path
import runpy
import sys


def main():
    root=Path(__file__).resolve().parents[1]
    runtime=runpy.run_path(str(root/'scripts/v5_managed_runtime.py'))
    home=Path(sys.argv[1]);python=home/'env/bin/python'
    before=runtime['verify_cuda_installation'](python,root)
    runtime['native_preflight'](home,python,cuda=False)
    runtime['install_dependencies'](root,home,python,reuse_cuda=True)
    after=runtime['verify_cuda_installation'](python,root)
    if before!=after:raise RuntimeError('Verified CUDA payload changed during reuse audit')
    result={'decision':'CPU_CUDA_PAYLOAD_REUSE_PASS','scientific_evidence':False,
            'cuda_payloads':before,'gpu_operation_verified':False,'release_certification_approved':False}
    (home/'cuda-reuse-audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()

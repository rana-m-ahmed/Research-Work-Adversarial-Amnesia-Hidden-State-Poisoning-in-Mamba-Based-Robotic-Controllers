"""Notebook delivery status is separate from science and private preservation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Any


def deliver_evidence(root: Path, *, stage: str, run_directory: Path,
                     base_commit: str, private_output: Path,
                     get_token: Callable[[], str]) -> dict[str, Any]:
    from hispa.governance.v5_delivery import push_v5_evidence

    try:
        if stage == 'collector_training':
            from hispa.training.v5_collector import audit_training_run
            audited = audit_training_run(root, run_directory)
        elif stage == 'collector_qualification':
            from hispa.collection.v5_qualification import audit_qualification_run
            audited = audit_qualification_run(root, run_directory)
        elif stage == 'collection':
            from hispa.collection.v5_collection import audit_collection_run
            audited = audit_collection_run(root, run_directory, private_output)
        elif stage == 'phase1':
            from hispa.pipeline.v5_d1 import audit_d1_run
            audited = audit_d1_run(root, run_directory, private_output)
        elif stage == 'parity':
            from hispa.pipeline.v5_g0a import audit_g0a_run
            audited = audit_g0a_run(root, run_directory, private_output)
        elif stage == 'reference':
            from hispa.pipeline.v5_g0b import audit_g0b_run
            audited = audit_g0b_run(root, run_directory, private_output)
        elif stage == 'g1':
            from hispa.pipeline.v5_g1 import audit_g1_run
            audited = audit_g1_run(root, run_directory, private_output)
        elif stage == 'g2':
            from hispa.pipeline.v5_g2 import audit_g2_run
            audited = audit_g2_run(root, run_directory, private_output)
        elif stage == 'g3':
            from hispa.pipeline.v5_g3 import audit_g3_run
            audited = audit_g3_run(root, run_directory, private_output)
        elif stage == 'g4':
            from hispa.pipeline.v5_g4 import audit_g4_run
            audited = audit_g4_run(root, run_directory, private_output)
        else:
            raise ValueError('unsupported notebook delivery stage')
    except Exception as error:
        return {'delivery_status': 'INVALID_EVIDENCE', 'public_evidence_commit': None,
                'error_type': type(error).__name__, 'action': 'Preserve outputs; audit failed. Do not rerun science.'}
    try:
        token = get_token()
        if not token:
            raise ValueError('missing delivery credential')
        os.environ['GITHUB_TOKEN'] = token
        commit = push_v5_evidence(root, stage=stage, run_directory=run_directory, base_commit=base_commit)
        return {'delivery_status': 'VERIFIED', 'public_evidence_commit': commit,
                'audited_decision': audited['decision']}
    except Exception as error:
        # Never echo a credential provider's exception text into saved outputs.
        return {'delivery_status': 'DELIVERY_PENDING', 'public_evidence_commit': None,
                'audited_decision': audited['decision'], 'error_type': type(error).__name__,
                'action': 'Preserve outputs and retry delivery only; do not rerun science.'}
    finally:
        os.environ.pop('GITHUB_TOKEN', None)
        token = None

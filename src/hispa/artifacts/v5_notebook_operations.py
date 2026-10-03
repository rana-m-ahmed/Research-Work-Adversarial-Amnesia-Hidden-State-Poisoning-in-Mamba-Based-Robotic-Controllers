"""Preserve completed measurements when packaging or transport is incomplete."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def preserve_private_payload(private_payload_root: Path, custody_root: Path, *, archive_filename: str) -> dict[str, Any]:
    from hispa.artifacts.v5_custody import package_private_payload
    try:
        return package_private_payload(private_payload_root, custody_root, archive_filename=archive_filename)
    except Exception as error:
        return {'private_dataset_root': str(custody_root), 'private_payload_root': str(private_payload_root),
                'archive_filename': archive_filename, 'custody_status': 'CUSTODY_INCOMPLETE',
                'custody_error_type': type(error).__name__,
                'recovery_action': 'Preserve the raw payload and inventory; retry packaging only. Do not rerun science.'}


def scientific_notebook_result(root: Path, *, stage: str, run_directory: Path,
                               scientific_decision: str, delivery: dict[str, Any],
                               preservation: dict[str, Any], source_commit: str) -> dict[str, Any]:
    from hispa.artifacts.records import atomic_json_write
    decision = {'PASS': 'PASS_PENDING_CUSTODY', 'FAIL': 'FAIL_PENDING_CUSTODY'}.get(scientific_decision, 'INVALID')
    if delivery.get('delivery_status') == 'INVALID_EVIDENCE':
        decision = 'INVALID'
    custody_status = 'CUSTODY_INCOMPLETE' if preservation.get('custody_status') == 'CUSTODY_INCOMPLETE' else 'AWAITING_FINAL_EXPORT_AND_DATASET'
    relative = run_directory.relative_to(root).as_posix()
    names = {'collector_training': 'training', 'collector_qualification': 'qualification',
             'collection': 'collection', 'phase1': 'phase1', 'parity': 'parity',
             'reference': 'reference', 'g1': 'g1', 'g2': 'g2', 'g3': 'g3', 'g4': 'g4'}
    commit = delivery.get('public_evidence_commit')
    value = {**preservation, 'decision': decision, 'scientific_decision': scientific_decision,
             'delivery_status': delivery.get('delivery_status'), 'custody_status': custody_status,
             'stage': stage, 'run_id': run_directory.name, 'execution_source_commit': source_commit,
             'public_evidence_commit': commit, 'public_decision_path': relative + '/' + names[stage] + '_decision.json',
             'evidence_directory_url': 'https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers/tree/' + commit + '/' + relative if commit else None,
             'custody_required': True, 'successor_authorized': False,
             'recovery_action': 'Preserve this result and the complete private output. Recover packaging, delivery or custody only; do not rerun science.'}
    # Outside the custody inventory: this diagnostic must not change sealed artifacts.
    if preservation.get('private_dataset_root'):
        custody = Path(preservation['private_dataset_root'])
        sidecar = custody.parent / (custody.name + '-operator-result.json')
        value['operator_result_path'] = str(sidecar)
        try:
            atomic_json_write(sidecar, value)
        except OSError as error:
            value['operator_result_write_error'] = type(error).__name__
    return value

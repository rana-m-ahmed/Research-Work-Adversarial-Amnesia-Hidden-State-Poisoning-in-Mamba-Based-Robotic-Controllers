"""Read-only evidence audit and diagnostic replay; never a scientific gate."""
from __future__ import annotations

import copy
import hashlib
import json
import stat
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from hispa.artifacts.records import atomic_json_write, canonical_json_hash, sha256_file
from hispa.collection.collector import concatenate_observation
from hispa.collection.collector_qualification import qualify_prospective_collector
from hispa.collection.v5_qualification import _load_contract, _load_policy, audit_qualification_run
from hispa.environment.phase2 import RobosuiteAdapter


class ForensicError(RuntimeError):
    """Evidence or diagnostic reproducibility could not be established."""


def read_preserved_archive(archive: Path) -> tuple[list, list, dict]:
    """Inspect the exact two-file private payload without extracting it."""
    expected = {'qualification_states.json', 'qualification_timestep_telemetry.json'}
    with zipfile.ZipFile(archive) as bundle:
        entries = bundle.infolist()
        if len(entries) != 2 or {e.filename for e in entries} != expected:
            raise ForensicError('private archive has missing, extra or duplicate members')
        if any(stat.S_ISLNK(e.external_attr >> 16) or e.file_size > 40_000_000 for e in entries):
            raise ForensicError('unsafe or oversized private archive member')
        raw = {e.filename: bundle.read(e) for e in entries}
    inventory = {name: {'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data)} for name, data in raw.items()}
    return json.loads(raw['qualification_states.json']), json.loads(raw['qualification_timestep_telemetry.json']), inventory


def audit_preserved_run(root: Path, archive: Path, operator: Path, notebook: Path) -> dict[str, Any]:
    op = json.loads(operator.read_text(encoding='utf-8'))
    if op.get('stage') != 'collector_qualification' or op.get('scientific_decision') != 'FAIL' or op.get('successor_authorized') is not False:
        raise ForensicError('this audit requires the completed failed qualification operator result')
    if sha256_file(archive) != op['archive_sha256']:
        raise ForensicError('archive differs from operator hash')
    run = root / 'evidence/v5/collector_qualification/runs' / op['run_id']
    if run.resolve().parent != (root / 'evidence/v5/collector_qualification/runs').resolve():
        raise ForensicError('unsafe run identity')
    audit_qualification_run(root, run)
    public_states = json.loads((run / 'qualification_state_manifest.json').read_text())
    public_rollouts = json.loads((run / 'qualification_rollouts.json').read_text())
    decision = json.loads((run / 'qualification_decision.json').read_text())
    states, telemetry, inventory = read_preserved_archive(archive)
    if len(states) != 50 or len(telemetry) != 100 or canonical_json_hash(inventory) != op['payload_inventory_hash']:
        raise ForensicError('private inventory or record count differs')
    if inventory['qualification_states.json']['sha256'] != public_states['private_artifact_sha256'] or inventory['qualification_timestep_telemetry.json']['sha256'] != public_rollouts['private_telemetry_sha256']:
        raise ForensicError('private files differ from public evidence')
    lookup = {s['state_index']: s for s in states}
    if set(lookup) != set(range(50)) or len({s['seed'] for s in states}) != 50 or len({s['state_id'] for s in states}) != 50:
        raise ForensicError('state identity is not exactly 50 unique records')
    for s, public in zip(states, public_states['states'], strict=True):
        if any(s[k] != public[k] for k in public):
            raise ForensicError('state identity differs from public manifest')
        vector = np.asarray(s['state'], dtype=np.float64)
        if not np.isfinite(vector).all() or hashlib.sha256(vector.tobytes()).hexdigest() != s['state_hash'] or hashlib.sha256(s['model_xml'].encode()).hexdigest() != s['model_xml_hash']:
            raise ForensicError('state or XML hash does not verify')
    records = public_rollouts['records']
    groups: dict[str, list[int]] = {'successful': [], 'failed': []}
    total = 0
    identities = set()
    for t, record in zip(telemetry, records, strict=True):
        identity = (t['repetition'], t['state_index'])
        if identity in identities or identity != (record['repetition'], record['state_index']):
            raise ForensicError('duplicate or reordered rollout identity')
        identities.add(identity)
        s = lookup[t['state_index']]
        if record['state_hash'] != s['state_hash'] or record['xml_hash'] != s['model_xml_hash']:
            raise ForensicError('rollout state binding differs')
        a = np.asarray(t['raw_actions'], dtype=np.float64)
        if a.shape != (t['action_count'], 7) or not 0 < len(a) <= 400 or not np.isfinite(a).all() or np.any(np.abs(a[:, :6]) > 1) or not np.isin(a[:, 6], [-1., 1.]).all():
            raise ForensicError('invalid raw action matrix')
        digest = hashlib.sha256(a.tobytes()).hexdigest()
        if digest != t['raw_action_trace_sha256'] or digest != record['canary_action_trace_hash']:
            raise ForensicError('action trace hash differs')
        initial = t['initial_recurrent_state']
        if initial['hidden_norm'] != 0 or initial['cell_norm'] != 0 or initial['finite'] is not True or len(t['recurrent_states']) != len(a) or any(v['finite'] is not True for v in t['recurrent_states']):
            raise ForensicError('recurrent telemetry does not verify')
        if t['evaluator_clipping'] is not False or t['raw_action_identity_preserved'] is not True:
            raise ForensicError('raw action preservation differs')
        if t['repetition'] == 0:
            groups['successful' if record['success'] else 'failed'].append(int(np.count_nonzero(a[1:, 6] != a[:-1, 6])))
        total += len(a)
    if identities != {(r, i) for r in range(2) for i in range(50)}:
        raise ForensicError('rollouts do not cover both complete repetitions')
    recomputed = qualify_prospective_collector(records, _load_contract(root))
    if any(decision[k] != v for k, v in recomputed.items()) or recomputed['decision'] != 'FAIL':
        raise ForensicError('qualification decision does not independently reproduce')
    nb = json.loads(notebook.read_text(encoding='utf-8'))
    if any(o.get('output_type') == 'error' for c in nb['cells'] for o in c.get('outputs', [])):
        raise ForensicError('executed notebook contains an error output')
    operators = []
    for c in nb['cells']:
        for o in c.get('outputs', []):
            for line in ''.join(o.get('text', [])).splitlines():
                if line.startswith('HISPA_C2_RESULT_JSON='):
                    operators.append(json.loads(line.split('=', 1)[1]))
    if operators != [op]:
        raise ForensicError('executed notebook does not contain the exact supplied operator result')
    return {'schema_version': 'hispa-v5-c2-forensic-audit/v1', 'decision': 'FORENSIC_EVIDENCE_VERIFIED',
            'scientific_evidence': False, 'successor_authorized': False, 'run_id': op['run_id'],
            'scientific_decision_preserved': 'FAIL', 'archive_sha256': sha256_file(archive),
            'executed_notebook_sha256': sha256_file(notebook), 'payload_inventory_hash': canonical_json_hash(inventory),
            'action_count': total, 'recomputed_qualification': recomputed,
            'gripper_switches': {k: {'count': len(v), 'minimum': min(v), 'median': float(np.median(v)), 'maximum': max(v)} for k, v in groups.items()},
            'attribution': 'UNRESOLVED_REQUIRES_DIAGNOSTIC_REPLAY'}


def diagnostic_policy_action(policy: Any, observation: dict, *, mode: str, step: int, history: list) -> tuple[np.ndarray, dict]:
    """Observe model outputs without changing the production forward method."""
    if mode not in {'continuous', 'reset10', 'window10'}:
        raise ForensicError('undeclared diagnostic recurrence mode')
    if mode == 'reset10' and step and step % 10 == 0:
        policy.start_episode()
    if mode == 'window10':
        history.append(observation)
        del history[:-10]
        policy.start_episode()
        for old in history[:-1]:
            policy.action(old)
    captured = {}
    def observer(_module: Any, _inputs: Any, output: dict) -> None:
        captured.update({k: output[k][0, -1].detach().cpu().numpy().tolist() for k in ('arm_logits', 'gripper_logits')})
    hook = policy.model.register_forward_hook(observer)
    try:
        action = policy.action(observation)
    finally:
        hook.remove()
    return action, captured


def physical_snapshot(adapter: Any) -> dict:
    base = getattr(adapter.environment, 'env', adapter.environment)
    robot = base.robots[0]
    gripper = robot.gripper.get('right') if isinstance(robot.gripper, dict) else robot.gripper
    controller = robot.part_controllers['right']
    controller_state = {name: np.asarray(getattr(controller, name)).tolist() for name in (
        'goal_pos', 'goal_ori', 'initial_joint', 'joint_pos', 'joint_vel', 'ee_pos', 'ee_ori_mat', 'ee_pos_vel', 'ee_ori_vel'
    ) if getattr(controller, name, None) is not None}
    return {'simulator_state': adapter.sim_state().tolist(),
            'integration_state': adapter.integration_state().tolist(), 'controller_state': controller_state,
            'cube_position': np.asarray(base.sim.data.body_xpos[base.cube_body_id]).tolist(),
            'gripper_current_action': np.asarray(gripper.current_action).tolist(),
            'contact_count': int(base.sim.data.ncon),
            'contacts': [{'geom1': int(base.sim.data.contact[i].geom1), 'geom2': int(base.sim.data.contact[i].geom2), 'distance': float(base.sim.data.contact[i].dist)} for i in range(base.sim.data.ncon)],
            'grasp_contact': bool(base._check_grasp(gripper, base.cube)), 'success': adapter.success()}


def replay_one(adapter: Any, policy: Any, state: dict, *, mode: str, horizon: int = 400) -> dict:
    observation = adapter.restore(np.asarray(state['state'], dtype=np.float64), state['model_xml'])
    initial_readback = adapter.sim_state()
    policy.start_episode()
    initial_recurrent = policy.recurrent_state_summary()
    rows, actions, history = [], [], []
    for step in range(horizon):
        vector = concatenate_observation(observation, policy.observation_keys)
        before = physical_snapshot(adapter)
        action, logits = diagnostic_policy_action(policy, observation, mode=mode, step=step, history=history)
        actions.append(action)
        before_observation = {k: np.asarray(observation[k]).tolist() for k in policy.observation_keys}
        observation, reward, done, _info = adapter.step(action)
        after = physical_snapshot(adapter)
        rows.append({'step': step, 'observation': before_observation,
                     'observation_sha256': hashlib.sha256(vector.tobytes()).hexdigest(),
                     'action': action.tolist(), **logits, 'recurrent': policy.recurrent_state_summary(),
                     'before': before, 'after': after, 'reward': float(reward), 'done': bool(done)})
        if adapter.success():
            break
    matrix = np.asarray(actions, dtype=np.float64)
    return {'state_index': state['state_index'], 'mode': mode, 'initial_readback': initial_readback.tolist(),
            'initial_readback_linf': float(np.max(np.abs(initial_readback - np.asarray(state['state'])))),
            'initial_recurrent': initial_recurrent, 'action_count': len(matrix),
            'action_trace_sha256': hashlib.sha256(matrix.tobytes()).hexdigest(),
            'success': adapter.success(), 'termination': 'SUCCESS' if adapter.success() else 'HORIZON', 'timesteps': rows}


def run_diagnostics(root: Path, archive: Path, operator: Path, notebook: Path, dataset: Path,
                    bootstrap: Path, checkpoint: Path, output: Path, *, portable: bool = False) -> dict:
    """Baseline first; block all counterfactual replay unless it reproduces exactly."""
    if output.exists() or output.resolve() == root.resolve() or root.resolve() in output.resolve().parents:
        raise ForensicError('diagnostics require a new private directory outside the repository')
    audited = audit_preserved_run(root, archive, operator, notebook)
    from hispa.training.v5_data import inspect_candidate_dataset, prospective_environment_metadata
    contract = inspect_candidate_dataset(dataset, bootstrap)
    decision_path = root / 'evidence/v5/collector_qualification/runs' / audited['run_id'] / 'qualification_decision.json'
    decision = json.loads(decision_path.read_text())
    policy = _load_policy(checkpoint=checkpoint, observation_keys=contract.observation_keys,
                          expected_hash=decision['checkpoint_sha256'])
    if portable:
        runtime = {'decision': 'PORTABLE_DIAGNOSTIC_ONLY', 'scientific_evidence': False,
                   'warning': 'This runtime cannot establish pinned Kaggle replay equivalence'}
    else:
        from hispa.governance.v5_protocol import attest_execution_runtime
        runtime = attest_execution_runtime(root)
    output.mkdir(parents=True)
    states, telemetry, _inventory = read_preserved_archive(archive)
    variants = [('baseline', True, 'continuous'), ('physics_false', False, 'continuous'),
                ('reset10', True, 'reset10'), ('window10', True, 'window10')]
    report = {'schema_version': 'hispa-v5-c2-diagnostic-replay/v1', 'scientific_evidence': False,
              'successor_authorized': False, 'run_id': audited['run_id'], 'runtime': runtime,
              'archive_sha256': audited['archive_sha256'], 'checkpoint_sha256': decision['checkpoint_sha256'],
              'dataset_sha256': sha256_file(dataset), 'bootstrap_sha256': sha256_file(bootstrap),
              'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
              'diagnostic_source_sha256': sha256_file(Path(__file__)), 'variants': []}
    for name, lite, mode in variants:
        metadata = prospective_environment_metadata(contract.environment_metadata)
        metadata = copy.deepcopy(metadata)
        metadata['env_kwargs']['lite_physics'] = lite
        adapter = RobosuiteAdapter.build(metadata, observation_keys=contract.observation_keys, expected_lite_physics=lite)
        rows = []
        try:
            for initial in states:
                replay = replay_one(adapter, policy, initial, mode=mode)
                i = initial['state_index']
                replay['original_trace_matches'] = replay['action_trace_sha256'] == telemetry[i]['raw_action_trace_sha256']
                destination = output / name / f'state_{i:02d}.json'
                atomic_json_write(destination, replay)
                rows.append({k: v for k, v in replay.items() if k not in {'timesteps', 'initial_readback'}} | {'sidecar_sha256': sha256_file(destination)})
                print(f'FORENSIC_PROGRESS variant={name} states={len(rows)}/50', flush=True)
        finally:
            adapter.close()
        report['variants'].append({'name': name, 'lite_physics': lite, 'mode': mode, 'states': rows})
        original_records = json.loads((decision_path.parent / 'qualification_rollouts.json').read_text())['records'][:50]
        baseline_matches = all(r['original_trace_matches'] and r['success'] == original_records[r['state_index']]['success'] for r in rows)
        if name == 'baseline' and (not baseline_matches or portable):
            report['decision'] = 'BASELINE_UNVERIFIED_COUNTERFACTUALS_BLOCKED'
            atomic_json_write(output / 'diagnostic_report.json', report)
            return report
    report['decision'] = 'DIAGNOSTIC_MATRIX_COMPLETE_REQUIRES_REVIEW'
    atomic_json_write(output / 'diagnostic_report.json', report)
    return report


def validation_alignment(root: Path, dataset: Path, bootstrap: Path, output: Path, *, portable: bool = False) -> dict:
    """Reconstruct only validation observations; retain per-feature discrepancies.

    This diagnostic never uses locked-test values, chooses a checkpoint, changes
    action signs, edits scientific metadata or emits qualification approval.
    """
    if output.exists() or root.resolve() == output.resolve() or root.resolve() in output.resolve().parents:
        raise ForensicError('alignment requires a new private directory outside the repository')
    from hispa.training.v5_data import inspect_candidate_dataset
    contract = inspect_candidate_dataset(dataset, bootstrap)
    if not portable:
        from hispa.governance.v5_protocol import attest_execution_runtime
        runtime = attest_execution_runtime(root)
    else:
        runtime = {'decision': 'PORTABLE_DIAGNOSTIC_ONLY', 'scientific_evidence': False}
    import h5py
    output.mkdir(parents=True)
    result = {'schema_version': 'hispa-v5-validation-reconstruction/v1', 'scientific_evidence': False,
              'successor_authorized': False, 'locked_test_values_accessed': False, 'runtime': runtime,
              'dataset_sha256': contract.dataset_sha256, 'bootstrap_sha256': contract.bootstrap_manifest_sha256,
              'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
              'diagnostic_source_sha256': sha256_file(Path(__file__)),
              'observation_keys': list(contract.observation_keys), 'variants': []}
    for lite in (False, True):
        metadata = copy.deepcopy(contract.environment_metadata)
        metadata['env_kwargs']['lite_physics'] = lite
        adapter = RobosuiteAdapter.build(metadata, observation_keys=contract.observation_keys,
                                         expected_lite_physics=lite, enable_legacy_panda_xml_assets=True)
        variant = {'lite_physics': lite, 'validation_trajectory_ids': list(contract.split['validation']), 'trajectories': []}
        try:
            with h5py.File(dataset, 'r') as handle:
                for trajectory_id in contract.split['validation']:
                    if trajectory_id in contract.split['test_locked']:
                        raise ForensicError('locked-test ID reached alignment reader')
                    demo = handle['data'][trajectory_id]
                    states = np.asarray(demo['states'], dtype=np.float64)
                    actions = np.asarray(demo['actions'], dtype=np.float64)
                    xml = str(demo.attrs['model_file'])
                    rows = []
                    for i, state in enumerate(states):
                        obs = adapter.restore(state, xml if i == 0 else None)
                        errors = {k: float(np.max(np.abs(np.asarray(obs[k]).reshape(-1) - np.asarray(demo['obs'][k][i]).reshape(-1)))) for k in contract.observation_keys}
                        after, _reward, _done, _info = adapter.step(actions[i])
                        next_errors = {k: float(np.max(np.abs(np.asarray(after[k]).reshape(-1) - np.asarray(demo['next_obs'][k][i]).reshape(-1)))) for k in contract.observation_keys}
                        rows.append({'step': i, 'observation_error_linf': errors, 'next_observation_error_linf': next_errors,
                                     'next_state_error_linf': None if i + 1 == len(states) else float(np.max(np.abs(adapter.sim_state() - states[i + 1])))})
                    destination = output / str(lite).lower() / (trajectory_id + '.json')
                    atomic_json_write(destination, rows)
                    variant['trajectories'].append({'trajectory_id': trajectory_id, 'timesteps': len(rows),
                        'observation_error_linf': {k: max(r['observation_error_linf'][k] for r in rows) for k in contract.observation_keys},
                        'next_observation_error_linf': {k: max(r['next_observation_error_linf'][k] for r in rows) for k in contract.observation_keys},
                        'sidecar_sha256': sha256_file(destination)})
                    print(f'ALIGNMENT_PROGRESS lite_physics={lite} trajectories={len(variant["trajectories"])}/30', flush=True)
        finally:
            adapter.close()
        result['variants'].append(variant)
        atomic_json_write(output / 'alignment_report.json', result)
    result['decision'] = 'DIAGNOSTIC_ALIGNMENT_COMPLETE_REQUIRES_REVIEW'
    atomic_json_write(output / 'alignment_report.json', result)
    return result

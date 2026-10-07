import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from hispa.collection.prospective_policy import PrivilegedLiftExpert
from hispa.collection.v5_forensics import ForensicError, read_preserved_archive, diagnostic_policy_action


def test_scripted_expert_has_physical_phase_gripper_semantics():
    expert = PrivilegedLiftExpert(('key',), .05, cube_position_provider=lambda: [0., 0., 0.], diagnostic_only=True)
    expert.start_episode()
    assert expert.action({'robot0_eef_pos': [0., 0., .2]})[6] == -1
    expert.phase = 'descend'
    assert expert.action({'robot0_eef_pos': [0., 0., .04]})[6] == -1
    expert.phase = 'grasp'
    assert expert.action({'robot0_eef_pos': [0., 0., .015]})[6] == 1
    for _ in range(9):
        expert.action({'robot0_eef_pos': [0., 0., .015]})
    assert expert.phase == 'lift'
    assert expert.action({'robot0_eef_pos': [0., 0., .015]})[6] == 1
    expert.start_episode()
    assert expert.phase == 'approach' and expert.lift_target is None


def test_corrected_expert_cannot_silently_replace_locked_scientific_expert():
    with pytest.raises(ValueError, match='diagnostic-only'):
        PrivilegedLiftExpert(('key',), .05)


@pytest.mark.parametrize('names', [
    ['qualification_states.json'],
    ['qualification_states.json', 'qualification_timestep_telemetry.json', '../escape'],
    ['qualification_states.json', 'qualification_states.json'],
])
def test_archive_inventory_rejects_missing_extra_and_duplicate_members(tmp_path, names):
    archive = tmp_path / 'payload.zip'
    with zipfile.ZipFile(archive, 'w') as bundle:
        for name in names:
            bundle.writestr(name, '[]')
    with pytest.raises(ForensicError):
        read_preserved_archive(archive)


def test_archive_hashes_actual_bytes(tmp_path):
    archive = tmp_path / 'payload.zip'
    with zipfile.ZipFile(archive, 'w') as bundle:
        bundle.writestr('qualification_states.json', '[1]')
        bundle.writestr('qualification_timestep_telemetry.json', '[2]')
    states, traces, inventory = read_preserved_archive(archive)
    assert (states, traces) == ([1], [2])
    assert inventory['qualification_states.json'] == {'size_bytes': 3, 'sha256': hashlib.sha256(b'[1]').hexdigest()}


def test_observation_hook_preserves_production_actions_and_recurrent_state():
    torch = pytest.importorskip('torch')
    from hispa.forensics.mitigation import build_bounded_heterogeneous_bc_rnn
    from hispa.collection.prospective_policy import BoundedDeterministicBCRNNPolicy
    torch.manual_seed(2)
    weights = build_bounded_heterogeneous_bc_rnn().state_dict()
    plain = BoundedDeterministicBCRNNPolicy(weights, ('vector',), 'a' * 64)
    observed = BoundedDeterministicBCRNNPolicy(weights, ('vector',), 'a' * 64)
    plain.start_episode(); observed.start_episode()
    for step in range(3):
        obs = {'vector': np.arange(55, dtype=np.float32) / 55 + step * .01}
        expected = plain.action(obs)
        actual, logits = diagnostic_policy_action(observed, obs, mode='continuous', step=step, history=[])
        assert np.array_equal(actual, expected)
        assert observed.recurrent_state_summary() == plain.recurrent_state_summary()
        assert len(logits['gripper_logits']) == 2 and len(logits['arm_logits']) == 6


def test_counterfactuals_blocked_after_baseline_mismatch(tmp_path, monkeypatch):
    from hispa.collection import v5_forensics as f
    from hispa.training import v5_data
    from types import SimpleNamespace
    root = tmp_path / 'repo'; run = root / 'evidence/v5/collector_qualification/runs/run'
    run.mkdir(parents=True)
    (run / 'qualification_decision.json').write_text(json.dumps({'checkpoint_sha256': 'a' * 64}))
    (run / 'qualification_rollouts.json').write_text(json.dumps({'records': [{'success': False}] * 50}))
    monkeypatch.setattr(f, 'audit_preserved_run', lambda *a: {'run_id': 'run', 'archive_sha256': 'b' * 64})
    monkeypatch.setattr(v5_data, 'inspect_candidate_dataset', lambda *a: SimpleNamespace(environment_metadata={'env_kwargs': {}}, observation_keys=('vector',)))
    monkeypatch.setattr(v5_data, 'prospective_environment_metadata', lambda x: x)
    def load_policy(*, checkpoint, observation_keys, expected_hash):
        assert checkpoint == tmp_path / 'checkpoint'
        assert observation_keys == ('vector',)
        assert expected_hash == 'a' * 64
        return None
    monkeypatch.setattr(f, '_load_policy', load_policy)
    monkeypatch.setattr(f, 'sha256_file', lambda *a: 'a' * 64)
    monkeypatch.setattr(f.subprocess, 'check_output', lambda *a, **k: 'c' * 40)
    monkeypatch.setattr(f, 'read_preserved_archive', lambda *a: ([{'state_index': i} for i in range(50)], [{'raw_action_trace_sha256': 'a' * 64}] * 50, {}))
    made = []
    class Adapter:
        @classmethod
        def build(cls, *a, **k): made.append(k); return cls()
        def close(self): pass
    monkeypatch.setattr(f, 'RobosuiteAdapter', Adapter)
    monkeypatch.setattr(f, 'replay_one', lambda *a, **k: {'state_index': a[2]['state_index'], 'action_trace_sha256': 'b' * 64, 'success': False, 'timesteps': []})
    report = f.run_diagnostics(root, Path('archive'), Path('operator'), Path('notebook'), Path('dataset'), Path('bootstrap'), tmp_path / 'checkpoint', tmp_path / 'private', portable=True)
    assert report['decision'] == 'BASELINE_UNVERIFIED_COUNTERFACTUALS_BLOCKED'
    assert len(made) == 1 and len(report['variants']) == 1
    assert report['successor_authorized'] is False


def test_validation_alignment_never_reads_locked_test_values(tmp_path, monkeypatch):
    h5py = pytest.importorskip('h5py')
    from types import SimpleNamespace
    from hispa.collection import v5_forensics as f
    from hispa.training import v5_data
    dataset = tmp_path / 'data.hdf5'
    with h5py.File(dataset, 'w') as handle:
        demo = handle.create_group('data/validation')
        demo.attrs['model_file'] = '<mujoco/>'
        demo.create_dataset('states', data=np.zeros((2, 32)))
        demo.create_dataset('actions', data=np.zeros((2, 7)))
        demo.create_dataset('obs/vector', data=np.zeros((2, 1)))
        demo.create_dataset('next_obs/vector', data=np.zeros((2, 1)))
        handle.create_dataset('data/test_locked/do_not_read', data=[np.nan])
    contract = SimpleNamespace(environment_metadata={'env_kwargs': {}}, observation_keys=('vector',),
        dataset_sha256='a'*64, bootstrap_manifest_sha256='b'*64,
        split={'validation': ['validation'], 'test_locked': ['test_locked']})
    monkeypatch.setattr(v5_data, 'inspect_candidate_dataset', lambda *a: contract)
    monkeypatch.setattr(f.subprocess, 'check_output', lambda *a, **k: 'c' * 40)
    class Adapter:
        @classmethod
        def build(cls, *a, **k): return cls()
        def restore(self, *a): return {'vector': np.zeros(1)}
        def step(self, *a): return {'vector': np.zeros(1)}, 0., False, {}
        def sim_state(self): return np.zeros(32)
        def close(self): pass
    monkeypatch.setattr(f, 'RobosuiteAdapter', Adapter)
    result = f.validation_alignment(tmp_path / 'repo', dataset, Path('manifest'), tmp_path / 'private', portable=True)
    assert result['locked_test_values_accessed'] is False
    assert all(v['validation_trajectory_ids'] == ['validation'] for v in result['variants'])
    assert all(v['trajectories'][0]['observation_error_linf'] == {'vector': 0.} for v in result['variants'])


def test_robomimic_cleanup_uses_underlying_robosuite_close():
    from types import SimpleNamespace
    from hispa.environment.phase2 import RobosuiteAdapter
    calls = []
    wrapped = SimpleNamespace(env=SimpleNamespace(close=lambda: calls.append("closed")))
    RobosuiteAdapter(environment=wrapped).close()
    assert calls == ["closed"]


def test_cleanup_prefers_wrapper_when_it_owns_close():
    from types import SimpleNamespace
    from hispa.environment.phase2 import _close_environment
    calls = []
    wrapped = SimpleNamespace(close=lambda: calls.append("wrapper"),
        env=SimpleNamespace(close=lambda: calls.append("underlying")))
    _close_environment(wrapped)
    assert calls == ["wrapper"]

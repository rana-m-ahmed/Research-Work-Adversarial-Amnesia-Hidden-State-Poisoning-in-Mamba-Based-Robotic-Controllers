"""Recovery CLI options are explicit and never imply training authorization."""
from pathlib import Path

import pytest

from hispa.cli import v5_collector
from hispa.training import v5_collector as training


def arguments(extra=()):
    return v5_collector.build_parser().parse_args([
        'train', '--dataset', 'data.hdf5', '--bootstrap-manifest', 'manifest.json',
        '--private-output', 'private', '--run-id', '20261004T120000Z', *extra,
    ])


def test_normal_training_does_not_enable_recovery():
    parsed = arguments()
    assert parsed.resume is False and parsed.finalize_only is False


def test_cli_passes_explicit_finalization_only_without_changing_run_id(monkeypatch):
    observed = {}
    def recover(*args, **kwargs):
        observed.update(kwargs)
        return {'decision': 'PASS'}
    monkeypatch.setattr(v5_collector, 'train_v5_collector', recover)
    assert v5_collector._execute(arguments(['--resume', '--finalize-only'])) == {'decision': 'PASS'}
    assert observed['resume'] is True and observed['finalize_only'] is True
    assert observed['run_id'] == '20261004T120000Z'


def test_finalization_without_resume_stops_before_authority_or_inputs(monkeypatch, tmp_path):
    def prohibited(*args, **kwargs):
        pytest.fail('Invalid recovery flags must stop before authorization or data access')
    monkeypatch.setattr(training, 'validate_v5_authorization', prohibited)
    monkeypatch.setattr(training, 'inspect_candidate_dataset', prohibited)
    with pytest.raises(training.V5CollectorTrainingError, match='requires the original preserved run'):
        training.train_v5_collector(tmp_path, Path('missing.hdf5'), Path('missing.json'),
                                   tmp_path/'private', finalize_only=True)
    assert not (tmp_path/'private').exists()
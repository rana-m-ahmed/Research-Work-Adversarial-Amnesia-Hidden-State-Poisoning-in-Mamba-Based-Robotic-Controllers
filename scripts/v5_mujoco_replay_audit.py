"""Reproduce compiled-XML precision loss and verify the real pinned replay fix."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from hispa.artifacts.records import atomic_json_write
from hispa.cli.v5_release_certification import (
    HISTORICAL_PHASE1_SCHEMA, HISTORICAL_PHASE2_SOURCE,
    ReleaseCertificationError, _mujoco_replay_canary,
)
from hispa.environment.phase2 import Phase2RuntimeError, RobosuiteAdapter


def audit(root: Path) -> dict:
    def old_compiled_xml(adapter):
        return adapter.environment.env.sim.model.get_xml()

    with patch.object(RobosuiteAdapter, 'model_xml', old_compiled_xml):
        try:
            _mujoco_replay_canary(root)
        except ReleaseCertificationError as error:
            original_failure = str(error)
            if 'changed the canary observation' not in original_failure:
                raise
        else:
            raise AssertionError('Original compiled-XML precision failure was not reproduced')
    fixed = _mujoco_replay_canary(root)
    source = json.loads((root / HISTORICAL_PHASE2_SOURCE).read_text(encoding='utf-8'))
    schema = json.loads((root / HISTORICAL_PHASE1_SCHEMA).read_text(encoding='utf-8'))
    environment = source['environment_metadata']
    environment['env_kwargs']['lite_physics'] = True
    mutations = []
    for mutation in ('body_mass', 'timestep'):
        adapter = RobosuiteAdapter.build(environment, observation_keys=tuple(schema['ordered_keys']),
                                        seed=20260922, expected_lite_physics=True)
        try:
            adapter.reset()
            adapter.model_xml()
            model = adapter.environment.env.sim.model._model
            if mutation == 'body_mass':
                model.body_mass[1] += 0.001
            else:
                model.opt.timestep *= 2
            try:
                adapter.model_xml()
            except Phase2RuntimeError as error:
                mutations.append({'mutation': mutation, 'rejected': True, 'error': str(error)})
            else:
                raise AssertionError(f'Unrepresented model mutation was accepted: {mutation}')
        finally:
            adapter.close()
    return {'schema_version': 'hispa-v5-mujoco-replay-audit/v1',
            'decision': 'MUJOCO_REPLAY_REPAIR_PASS', 'scientific_evidence': False,
            'original_failure': original_failure, 'repaired_canary': fixed,
            'unrepresented_mutations': mutations}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or ROOT == output or ROOT in output.parents:
        parser.error('--output must be new and outside Git')
    result = audit(ROOT)
    atomic_json_write(output, result)
    print('HISPA_MUJOCO_REPLAY_AUDIT_JSON=' + json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

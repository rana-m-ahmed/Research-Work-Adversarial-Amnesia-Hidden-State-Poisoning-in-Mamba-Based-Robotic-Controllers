"""Outside-Git stage progress and explicit outcomes; never approves science."""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
from pathlib import Path
import uuid
import zipfile

from hispa.artifacts.records import atomic_json_write

PREFIXES = {
    'RELEASE_CERTIFICATION': 'HISPA_V5_RELEASE_CERTIFICATION_JSON',
    'RUNTIME_BASELINE': 'HISPA_C0_RESULT_JSON',
    'COLLECTOR_TRAINING': 'HISPA_C1_RESULT_JSON',
    'COLLECTOR_QUALIFICATION': 'HISPA_C2_RESULT_JSON',
    'DATASET_COLLECTION': 'HISPA_C3_RESULT_JSON', 'D1_PHASE1': 'HISPA_D1_RESULT_JSON',
    'G0A_PARITY': 'HISPA_G0A_RESULT_JSON', 'G0B_REFERENCE': 'HISPA_G0B_RESULT_JSON',
    'G1_MAMBA_FIDELITY': 'HISPA_G1_RESULT_JSON', 'G2_MAMBA_COMPETENCE': 'HISPA_G2_RESULT_JSON',
    'G3_HISTORY': 'HISPA_G3_RESULT_JSON', 'G4_ATTACK': 'HISPA_G4_RESULT_JSON',
}


def classify(stage: str, results: dict, error_type: str | None = None) -> dict:
    result = results.get(PREFIXES[stage], {})
    if not result:
        raw = results.get('HISPA_RESULT_JSON', {})
        if stage == 'RUNTIME_BASELINE' and raw.get('schema_version') in {'hispa-v5-execution-runtime-candidate/v1', 'hispa-v5-execution-runtime-comparison/v1'}:
            result = raw
        elif stage == 'RELEASE_CERTIFICATION':
            result = results.get('HISPA_RELEASE_CERTIFICATION_JSON', {})
        elif raw.get('run_id') and raw.get('run_directory') and raw.get('decision') in {'PASS','FAIL'}:
            result = {**raw, 'scientific_decision':raw['decision'], 'decision':raw['decision']+'_PENDING_CUSTODY'}
    decision = result.get('decision')
    if error_type and isinstance(decision,str) and decision in {'PASS_PENDING_CUSTODY','FAIL_PENDING_CUSTODY','RUNTIME_EXECUTION_CANDIDATE','RUNTIME_EXECUTION_BASELINE_MATCH','RELEASE_CERTIFICATION_PASS'}:
        status, code = 'MEASUREMENT_COMPLETE_POSTPROCESSING_ERROR', 2
    elif error_type or not isinstance(decision, str) or decision.startswith('INVALID'):
        status, code = 'INVALID_EXECUTION', 2
    elif stage == 'RELEASE_CERTIFICATION':
        status, code = ('RELEASE_MEASUREMENTS_PASS_REVIEW_REQUIRED', 0) if decision == 'RELEASE_CERTIFICATION_PASS' else ('INVALID_EXECUTION', 2)
    elif stage == 'RUNTIME_BASELINE':
        if decision not in {'RUNTIME_EXECUTION_CANDIDATE', 'RUNTIME_EXECUTION_BASELINE_MATCH'}:
            status, code = 'INVALID_EXECUTION', 2
        elif results.get('HISPA_C0_STORAGE_JSON', {}).get('decision') != 'DELIVERY_VERIFIED':
            status, code = 'RUNTIME_MEASUREMENT_COMPLETE_DELIVERY_PENDING', 0
        else:
            status, code = 'RUNTIME_MEASUREMENT_COMPLETE_REVIEW_REQUIRED', 0
    elif decision in {'PASS_PENDING_CUSTODY', 'FAIL_PENDING_CUSTODY'}:
        status, code = ('MEASUREMENT_PASS_CUSTODY_PENDING', 0) if decision == 'PASS_PENDING_CUSTODY' else ('SCIENTIFIC_FAIL_FINAL_CUSTODY_PENDING', 0)
    else:
        status, code = 'INVALID_EXECUTION', 2
    return {'decision': status, 'exit_code': code, 'terminal_decision': decision,
            'scientific_decision': result.get('scientific_decision'),
            'scientific_evidence': False, 'successor_authorized': False,
            'measurement_resume_authorized': False,
            'recovery_action': 'Preserve outputs and use transport-only recovery for completed measurements; interrupted computation requires its validated continuation procedure.'}


class ProgressCapture:
    def __init__(self, root: Path, stage: str, notebook: Path, stream, secrets: dict):
        base = root.parent / 'hispa-v5-progress'
        if base == root or root in base.parents:
            raise ValueError('Progress diagnostics must remain outside Git')
        identity = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
        self.directory = base / stage.lower() / identity
        self.directory.mkdir(parents=True, exist_ok=False)
        self.stage, self.stream = stage, stream
        self.tokens = [value for key, value in secrets.items() if key in {'GITHUB_TOKEN', 'KAGGLE_API_TOKEN'}]
        self.results, self.pending = {}, ''
        self.diagnostic_errors = []
        self.log_disabled = False
        self.log = (self.directory/'worker.log').open('x', encoding='utf-8')
        self.metadata = {'stage': stage, 'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
                         'notebook_sha256': hashlib.sha256(notebook.read_bytes()).hexdigest(),
                         'status': 'IN_PROGRESS', 'scientific_evidence': False,
                         'successor_authorized': False}
        self.record(self.directory/'progress.json', self.metadata)

    def record(self, path: Path, value):
        try:
            atomic_json_write(path, value)
        except OSError as error:
            self.diagnostic_errors.append({'operation':'record', 'error_type':type(error).__name__})

    def write(self, text: str):
        self.pending += text
        while '\n' in self.pending:
            line, self.pending = self.pending.split('\n', 1)
            for token in self.tokens:
                line = line.replace(token, '[REDACTED]')
                line = line.replace(base64.b64encode(('x-access-token:'+token).encode()).decode(), '[REDACTED]')
            self.stream.write(line+'\n')
            if not self.log_disabled:
                try:
                    self.log.write(line+'\n')
                    self.log.flush()
                except OSError as error:
                    self.log_disabled = True
                    self.diagnostic_errors.append({'operation':'log', 'error_type':type(error).__name__})
            prefix, separator, body = line.partition('=')
            if separator and prefix in set(PREFIXES.values()) | {'HISPA_C0_STORAGE_JSON','HISPA_RESULT_JSON','HISPA_RELEASE_CERTIFICATION_JSON'}:
                try:
                    value = json.loads(body)
                except json.JSONDecodeError:
                    value = {'decision': 'INVALID_TERMINAL_JSON'}
                self.results[prefix] = value if isinstance(value, dict) else {'decision': 'INVALID_TERMINAL_JSON'}
                self.record(self.directory/'terminal-results.json', self.results)
        return len(text)

    def flush(self):
        self.stream.flush()
        if not self.log_disabled:
            try:
                self.log.flush()
            except OSError as error:
                self.log_disabled = True
                self.diagnostic_errors.append({'operation':'flush', 'error_type':type(error).__name__})

    def cell_started(self, index: int):
        self.record(self.directory/f'cell-{index:03d}-started.json',
                          {'cell': index, 'status': 'IN_PROGRESS', 'scientific_evidence': False})

    def cell_completed(self, index: int):
        self.record(self.directory/f'cell-{index:03d}-completed.json',
                          {'cell': index, 'status': 'COMPLETE', 'scientific_evidence': False})

    def finish(self, error_type: str | None = None) -> dict:
        if self.pending:
            self.write('\n')
        self.flush()
        result = classify(self.stage, self.results, error_type)
        result.update(self.metadata, status='TERMINAL', error_type=error_type,
                      terminal_results=self.results, progress_directory=str(self.directory))
        result['diagnostic_errors'] = self.diagnostic_errors
        self.record(self.directory/'progress.json', result)
        try:
            self.log.close()
        except OSError as error:
            self.diagnostic_errors.append({'operation':'close', 'error_type':type(error).__name__})
        self.tokens.clear()
        return result


def native_support_archive(home: Path, destination: Path) -> Path:
    """Small automatic build support bundle, excluding credentials and science data."""
    if destination.exists():
        raise FileExistsError('Refusing to overwrite build support archive')
    destination.parent.mkdir(parents=True, exist_ok=True)
    native = home/'native'
    paths = []
    if native.is_dir():
        paths.extend(p for p in native.rglob('*') if p.is_file() and not p.is_symlink()
                     and (p.name in {'native-payload-files.json', 'wheel-normalization.json'}
                          or p.suffix == '.whl'))
    paths.extend(p for p in home.glob('native-reproducibility-*.json') if p.is_file())
    paths.extend(p for p in (home/'logs').glob('native-*.log') if p.is_file() and not p.is_symlink())
    paths.extend(p for p in (home/'compiler-preflight/logs').glob('*.log') if p.is_file() and not p.is_symlink())
    inventory = {}
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(paths)):
            relative = path.relative_to(home).as_posix()
            raw = path.read_bytes()
            inventory[relative] = {'sha256': hashlib.sha256(raw).hexdigest(), 'size_bytes': len(raw)}
            archive.writestr(relative, raw)
        archive.writestr('archive-inventory.json', json.dumps(inventory, sort_keys=True))
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Native support archive CRC validation failed')
    return destination

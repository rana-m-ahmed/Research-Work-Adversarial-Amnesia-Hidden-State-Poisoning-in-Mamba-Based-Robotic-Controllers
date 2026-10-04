"""File-level native payload diagnostics using the unchanged runtime hash format."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

from hispa.artifacts.records import atomic_json_write


def distribution_record(distribution) -> dict:
    if distribution.files is None:
        raise RuntimeError('Native distribution has no file inventory')
    digest = hashlib.sha256()
    files = {}
    for relative in sorted(distribution.files, key=lambda item: str(item).replace('\\', '/')):
        name = str(relative).replace('\\', '/')
        if any(part.endswith(('.dist-info', '.egg-info')) for part in name.split('/')):
            continue
        path = Path(distribution.locate_file(relative))
        if not path.is_file():
            raise RuntimeError('Native payload file is missing: ' + name)
        with path.open('rb') as handle:
            elf = handle.read(4) == b'\x7fELF'
            handle.seek(0)
            fingerprint = hashlib.file_digest(handle, 'sha256').hexdigest()
        digest.update(name.encode() + b'\0' + fingerprint.encode('ascii') + b'\n')
        files[name] = {'sha256': fingerprint, 'size_bytes': path.stat().st_size,
                       'is_elf': elf}
    if not files:
        raise RuntimeError('Native payload inventory is empty')
    return {'version': distribution.version, 'payload_sha256': digest.hexdigest(),
            'files': files}


def snapshot() -> dict:
    return {'schema_version': 'hispa-v5-native-payload-files/v1',
            'scientific_evidence': False,
            'packages': {name: distribution_record(importlib.metadata.distribution(name))
                         for name in ('evdev', 'egl-probe')}}


def compare(first: dict, second: dict) -> dict:
    changes = {}
    for name in sorted(set(first['packages']) | set(second['packages'])):
        a, b = first['packages'].get(name), second['packages'].get(name)
        if a == b:
            continue
        if a is None or b is None:
            changes[name] = {'package_missing': True}
            continue
        files = []
        for path in sorted(set(a['files']) | set(b['files'])):
            if a['files'].get(path) != b['files'].get(path):
                files.append({'path': path, 'first': a['files'].get(path),
                              'second': b['files'].get(path)})
        changes[name] = {'version_changed': a['version'] != b['version'],
                         'first_payload_sha256': a['payload_sha256'],
                         'second_payload_sha256': b['payload_sha256'], 'files': files}
    return {'decision': 'NATIVE_PAYLOAD_REPRODUCIBLE' if not changes else 'INVALID_NATIVE_REPRODUCIBILITY',
            'scientific_evidence': False, 'changed_packages': changes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite native payload diagnostics')
    value = snapshot()
    atomic_json_write(args.output, value)
    print(json.dumps({'decision': 'NATIVE_PAYLOAD_DIAGNOSTICS_SAVED',
                      'scientific_evidence': False, 'path': str(args.output)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

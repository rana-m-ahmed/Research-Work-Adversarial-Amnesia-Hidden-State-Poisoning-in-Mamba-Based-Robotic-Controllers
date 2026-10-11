"""Diagnostic only: actual ELF owners and explicit alias fixtures, no admission."""
from pathlib import Path
import importlib.util
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def run(build, output):
    import hispa.repair.interpreter_owner as owner
    from hispa.repair.native_reader import NativeDispatchReader
    from hispa.repair.protocol import RepairError
    spec = importlib.util.spec_from_file_location('mapping_diagnostic', ROOT / 'scripts/qualify_native_mapping.py')
    mapping = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mapping)
    mapping.run(build, output)
    output = Path(output)
    original = json.loads((output / 'result.json').read_text())
    # Observations below are diagnostic fixtures, never approved expectations.
    path = original['interpreter_path']
    checksum = original['interpreter_sha256']
    alias = Path(path).parent / 'hispa-diagnostic-python-alias'
    if alias.exists() or alias.is_symlink():
        raise RuntimeError('fresh alias fixture required')
    os.symlink(Path(path).name, alias)
    aliases = sorted(set([path, str(alias), *original['diagnostic_path_normalization']]))
    payload = owner.MAPPED_TYPE(path=path, expected_sha256=checksum)
    bindings = owner.OWNER_TYPE(payload=payload, kind='standalone_executable',
                               path=path, checksum=checksum, aliases=aliases)
    NativeDispatchReader._owner_methods_unchanged()
    records = tuple(original['raw_executable_owner_records'])
    assert bindings.owners(records, executable=True) == tuple(original['executable_owners'])
    assert bindings.owners(tuple(original['raw_data_owner_records']), executable=False) == tuple(original['data_owners'])
    negatives = {}

    def rejected(label, callback):
        try:
            callback()
        except RepairError:
            negatives[label] = True
        else:
            raise RuntimeError('mutation accepted: ' + label)

    rejected('undeclared_raw_owner', lambda: bindings.owners(
        (dict(records[0], path=path + '-undeclared'),), executable=True))
    rejected('foreign_base', lambda: bindings.owners(
        (dict(records[0], library_base=records[0]['library_base'] + 1),), executable=True))
    alias.unlink()
    os.symlink('not-the-declared-interpreter', alias)
    rejected('alias_retarget', bindings.guard)
    alias.unlink()
    os.symlink(Path(path).name, alias)
    rejected('alias_recreated_identity', bindings.guard)
    original_capture = owner.OWNER_TYPE._capture
    try:
        owner.OWNER_TYPE._capture = lambda self: ()
        rejected('provider_method_replacement', NativeDispatchReader._owner_methods_unchanged)
    finally:
        owner.OWNER_TYPE._capture = original_capture
    original_mapped = owner.MAPPED_TYPE
    try:
        owner.MAPPED_TYPE = object
        rejected('mapped_provider_global_replacement', NativeDispatchReader._owner_methods_unchanged)
    finally:
        owner.MAPPED_TYPE = original_mapped
    original_code = owner.DECLARATION.__code__
    try:
        owner.DECLARATION.__code__ = (lambda *args: args).__code__
        rejected('declaration_code_replacement', NativeDispatchReader._owner_methods_unchanged)
    finally:
        owner.DECLARATION.__code__ = original_code
    NativeDispatchReader._owner_methods_unchanged()
    alias.unlink()
    result = dict(decision='ACTUAL_EXECUTABLE_OWNER_DRAFT_DIAGNOSTIC_PASS',
                  executable_owner_count=len(records), negative_checks=negatives,
                  positive_pointer_bindings_verified=True,
                  diagnostic_declarations_only=True,
                  full_reader_constructor_qualified=False,
                  runtime_admission_granted=False, scientific_evidence=False,
                  successor_authorized=False)
    (output / 'executable-owner-result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])

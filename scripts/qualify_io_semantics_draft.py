"""Real C/mapping mechanics; manual diagnostic fixture grants no admission."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import threading

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

def no_motion():
    return None

def run(build, output):
    import _io
    import numpy._core._multiarray_umath as numpy_native
    from hispa.artifacts.records import canonical_json_hash
    from hispa.repair.interpreter_owner import OWNER_TYPE
    from hispa.repair.mapped_payload import MappedNativePayload
    from hispa.repair.native_reader import NativeDispatchReader
    from hispa.repair.protocol import RepairError
    from hispa.repair.semantics import SemanticGuard, export_semantics
    spec = importlib.util.spec_from_file_location('diagnostic_mapping',ROOT/'scripts/qualify_native_mapping.py')
    mapping = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mapping)
    output = Path(output)
    mapping.run(build, output)
    observed = json.loads((output/'result.json').read_text())
    binary = next(Path(build).glob('_native_admission*.so')).resolve()
    native = Path(numpy_native.__file__).resolve()
    source = ROOT/'src/hispa/repair/native_admission.c'
    spec = importlib.util.spec_from_file_location('_native_admission',binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules['_native_admission'] = module
    interpreter = observed['interpreter_path']
    interpreter_sha = observed['interpreter_sha256']
    # Every expectation below is observed fixture data, not a public approval.
    admission = dict(schema_version='hispa-repair-native-inspector-admission/v3',
        allowed_operations=['numpy_dispatch','io_types','io_exception'],
        interpreter_payload_kind='standalone_executable',
        interpreter_payload_path=interpreter, interpreter_payload_sha256=interpreter_sha,
        interpreter_owner_paths=sorted(set([interpreter,*observed['diagnostic_path_normalization']])),
        inspector_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        numpy_native_sha256=hashlib.sha256(native.read_bytes()).hexdigest())
    reader = object.__new__(NativeDispatchReader)
    reader.admission, reader.admission_hash = admission, canonical_json_hash(admission)
    reader.owner = threading.current_thread()
    reader.artifact,reader.native_file,reader.source = binary,native,source
    reader.module,reader.module_name = module,'_native_admission'
    reader.io_module = reader._io_original_module = _io
    reader.io_types = reader._io_original_types = (_io.StringIO,_io._TextIOBase,_io._IOBase,_io.UnsupportedOperation)
    reader.io_readers = reader._io_original_readers = tuple((name,vars(module)[name]) for name in
        ('read_io_type_bindings','read_io_exception_bindings'))
    reader.mapped_payloads = tuple(MappedNativePayload(path=path,expected_sha256=sha) for path,sha in
        [(interpreter,interpreter_sha),(str(binary),admission['inspector_binary_sha256']),
         (str(native),admission['numpy_native_sha256'])])
    reader._mapped_originals = reader.mapped_payloads
    reader._mapped_baselines = tuple(NativeDispatchReader._mapping_baseline(p) for p in reader.mapped_payloads)
    reader.interpreter_owners = reader._owner_original = OWNER_TYPE(payload=reader.mapped_payloads[0],
        kind='standalone_executable',path=interpreter,checksum=interpreter_sha,
        aliases=admission['interpreter_owner_paths'])
    reader._owner_baseline = (reader.interpreter_owners.declared,reader.interpreter_owners.baselines)
    reader.stamps = NativeDispatchReader._stamps(reader)
    reader.dispatcher = object
    NativeDispatchReader._io_guard(reader)
    def capture():
        return export_semantics(callables={'no_motion':no_motion},links={},
            constants={'stream_type':_io.StringIO,'exception_type':_io.UnsupportedOperation},
            numpy_reader=reader)
    capture() # Separate diagnostic preparation may populate Python type caches.
    expected,_ = capture()
    guard = SemanticGuard(capture,expected=expected,expected_hash=canonical_json_hash(expected))
    guard()
    guard()
    assert 'hispa_diagnostic_marker' not in vars(_io.UnsupportedOperation)
    rejected = False
    try:
        _io.UnsupportedOperation.hispa_diagnostic_marker = 42
        try:
            guard()
        except RepairError:
            rejected = True
        else:
            raise RuntimeError('native IO namespace mutation accepted')
    finally:
        del _io.UnsupportedOperation.hispa_diagnostic_marker
    assert rejected
    result = dict(decision='ACTUAL_NATIVE_IO_SEMANTICS_DRAFT_PASS',
        graph_hash=canonical_json_hash(expected),manual_diagnostic_fixture=True,
        actual_c_snapshots=True,actual_mapped_guards=True,stable_recaptures=2,
        mutable_namespace_rejected=True,full_reader_constructor_qualified=False,
        runtime_admission_granted=False,scientific_callback_invoked=False,
        scientific_evidence=False,successor_authorized=False)
    (output/'io-semantics-result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    run(sys.argv[1],sys.argv[2])

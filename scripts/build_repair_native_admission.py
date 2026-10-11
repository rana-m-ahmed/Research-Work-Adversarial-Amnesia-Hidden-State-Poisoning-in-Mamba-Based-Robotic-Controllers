"""Build the repair inspector in private storage with the shared GCC toolchain.

This setup-only action grants no runtime/science approval. The source hash must
come from the separately admitted source record, never a silently updated cell.
"""

from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from hispa.repair.artifacts import private_root, write_once
    from hispa.repair.protocol import RepairError, digest
    from hispa.runtime.v5_build import build_environment, run_logged

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-source-sha256", required=True)
    args = parser.parse_args()
    if sys.platform != "linux" or tuple(sys.version_info[:3]) != (3, 12, 13):
        raise RepairError(
            "native repair build requires the pinned Linux Python 3.12.13 runtime"
        )
    import numpy

    if numpy.__version__ != "2.0.2":
        raise RepairError("native repair inspector requires pinned NumPy 2.0.2")
    if not digest(args.expected_source_sha256):
        raise RepairError("externally admitted native inspector source hash required")
    output = private_root(args.output, ROOT)
    if output.exists():
        raise RepairError(
            "fresh native build directory required; preserve previous attempts"
        )
    source = ROOT / "src/hispa/repair/native_admission.c"
    if (
        source.is_symlink()
        or not source.is_file()
        or source.stat().st_size > 128 * 1024
    ):
        raise RepairError("bounded regular native inspector source required")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.expected_source_sha256:
        raise RepairError("native inspector source differs from admitted bytes")
    output.mkdir(parents=True)
    write_once(
        output / "build-intent.json",
        {
            "source_sha256": args.expected_source_sha256,
            "scientific_evidence": False,
            "successor_authorized": False,
        },
    )
    environment, config = build_environment(Path(sys.executable), output, cuda=False)
    # Compile the already verified private copy; prefix-map its path while keeping
    # all executable bytes in hashing. No dependency download or pip install.
    copied = output / "inspector.c"
    with copied.open("xb") as handle:
        handle.write(raw)
    suffix = config["python_config"]["suffix"]
    if type(suffix) is not str or not suffix.startswith(".") or "/" in suffix:
        raise RepairError("unsupported extension suffix")
    extension = output / ("_native_admission" + suffix)
    command = [
        environment["CC"],
        "-shared",
        *shlex.split(environment["CFLAGS"]),
        # CPython inline assertions embed header __FILE__ strings. Normalize
        # their build location at compilation, never remove bytes from hashing.
        "-ffile-prefix-map=" + config["actual_include"] + "=/hispa-python/include/python3.12",
        "-fdebug-prefix-map=" + config["actual_include"] + "=/hispa-python/include/python3.12",
        "-Wl,--build-id=none",
        "-fno-record-gcc-switches",
        "-I" + config["actual_include"],
        str(copied),
        "-o",
        str(extension),
        "-ldl",
    ]
    compiled = run_logged(output / "logs", "native-inspector", command, environment)
    if compiled.returncode:
        raise RepairError(
            "native inspector compiler failed; preserve complete build logs"
        )
    probe = """import faulthandler;faulthandler.enable()
import importlib.util,sys,numpy as np
from numpy._core._multiarray_umath import _ArrayFunctionDispatcher
spec=importlib.util.spec_from_file_location('_native_admission',sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
assert np.__version__=='2.0.2'
v=m.read_numpy_dispatch(np.linalg.eigh,_ArrayFunctionDispatcher)
assert set(v)=={'implementation','relevant_args','metadata'}
assert v['implementation'] is np.linalg.eigh._implementation
assert callable(v['relevant_args'])
try:m.read_numpy_dispatch(object(),_ArrayFunctionDispatcher)
except TypeError:pass
else:raise RuntimeError('foreign object accepted')
import _io,types
from pathlib import Path
native_io_types=(_io.StringIO,_io._TextIOBase,_io._IOBase)
io_rows=[]
for original in native_io_types:
    io_result=m.read_io_type_bindings(_io,original)
    assert io_result['defining_module'] is _io
    assert tuple(row['type'] for row in io_result['native_types'])==native_io_types
    library=Path(io_result['module_definition_origin']['path']).resolve()
    assert library.is_file() and library.stat().st_size>0
    for row in io_result['native_types']:
        assert row['flags'] & (1<<8) and row['flags'] & (1<<9)
        assert row['bases']==row['type'].__bases__
        assert row['mro']==row['type'].__mro__
        assert set(row['namespace'])==set(vars(row['type']))
        assert all(row['namespace'][key] is item for key,item in vars(row['type']).items())
        for pointer in row['slots'].values():
            if pointer is not None: assert Path(pointer['path']).resolve()==library
        for method in row['methods']:
            assert Path(method['native']['path']).resolve()==library
        for field in row['getsets']:
            for direction in ('get','set'):
                if field[direction] is not None:assert Path(field[direction]['path']).resolve()==library
    io_rows.append(io_result)
class ForeignIO(_io.StringIO):pass
for foreign in (object,ForeignIO,len,object()):
    try:m.read_io_type_bindings(_io,foreign)
    except TypeError:pass
    else:raise RuntimeError('foreign native IO type accepted')
try:m.read_io_type_bindings(types.ModuleType('_io'),native_io_types[0])
except TypeError:pass
else:raise RuntimeError('unbacked native IO module accepted')
for alias,original in zip(('StringIO','_TextIOBase','_IOBase'),native_io_types):
    try:
        setattr(_io,alias,ForeignIO)
        try:m.read_io_type_bindings(_io,native_io_types[0])
        except TypeError:pass
        else:raise RuntimeError('changed native IO alias accepted')
    finally:setattr(_io,alias,original)
# Strong snapshots survived the alias mutations; no IO instance is constructed.
assert tuple(row['type'] for row in io_rows[0]['native_types'])==native_io_types
print('NATIVE_IO_MODULE_STATE_AND_SLOT_OWNERS_PASS')
exception_original=_io.UnsupportedOperation
exception_types=(exception_original,OSError,ValueError,Exception,BaseException)
exception_result=m.read_io_exception_bindings(_io,exception_original)
assert exception_result['defining_module'] is _io
assert tuple(row['type'] for row in exception_result['exception_types'])==exception_types
for row in exception_result['exception_types']:
    assert row['bases']==row['type'].__bases__ and row['mro']==row['type'].__mro__
    assert set(row['namespace'])==set(vars(row['type']))
    assert all(row['namespace'][key] is item for key,item in vars(row['type']).items())
    for pointer in row['slots'].values():
        if pointer is not None:assert Path(pointer['path']).resolve()==library
    for method in row['methods']:assert Path(method['native']['path']).resolve()==library
class ForeignException(exception_original):pass
for foreign in (ForeignException,OSError,ValueError,object,object()):
    try:m.read_io_exception_bindings(_io,foreign)
    except TypeError:pass
    else:raise RuntimeError('foreign IO exception accepted')
try:m.read_io_exception_bindings(types.ModuleType('_io'),exception_original)
except TypeError:pass
else:raise RuntimeError('unbacked IO exception module accepted')
try:
    _io.UnsupportedOperation=ForeignException
    try:m.read_io_exception_bindings(_io,exception_original)
    except TypeError:pass
    else:raise RuntimeError('changed IO exception alias accepted')
finally:_io.UnsupportedOperation=exception_original
# The mutable namespace is inspected, never implicitly admitted as original.
assert 'hispa_diagnostic_marker' not in vars(exception_original)
try:
    exception_original.hispa_diagnostic_marker=object()
    changed=m.read_io_exception_bindings(_io,exception_original)
    assert 'hispa_diagnostic_marker' not in exception_result['exception_types'][0]['namespace']
    assert changed['exception_types'][0]['namespace']['hispa_diagnostic_marker'] is exception_original.hispa_diagnostic_marker
finally:del exception_original.hispa_diagnostic_marker
print('NATIVE_IO_EXCEPTION_STATE_AND_NAMESPACE_PASS')

import numba, numba._dynfunc as dynfunc
assert numba.__version__=='0.60.0'
@numba.njit(cache=False)
def diagnostic_identity(value):
    return value
# Compile a separate setup-only fixture, never invoke it. This does not alter
# robosuite's cache policy or compile a scientific callback.
diagnostic_identity.compile((numba.types.float64,))
entry=next(iter(diagnostic_identity.overloads.values())).entry_point
n=m.read_numba_entrypoint(entry,dynfunc._Closure,dynfunc.Environment)
assert n['closure'] is entry.__self__
assert n['environment'].globals is n['globals']
assert n['environment'].consts is n['constants']
assert type(n['entrypoint_address']) is int and n['entrypoint_address']>0
try:m.read_numba_entrypoint(len,dynfunc._Closure,dynfunc.Environment)
except TypeError:pass
else:raise RuntimeError('foreign native entry accepted')
import gc,numba._dispatcher as native_dispatcher
owned=tuple(item.entry_point for item in diagnostic_identity.overloads.values())
table=m.read_numba_dispatch_table(diagnostic_identity,type(diagnostic_identity),native_dispatcher.Dispatcher,owned)
assert table['entry_points']==owned and len(table['signature_codes'])==1
assert table['signature_codes'][0]==(numba.types.float64._code,)
assert table['argument_names']==('value',)
try:m.read_numba_dispatch_table(diagnostic_identity,type(diagnostic_identity),native_dispatcher.Dispatcher,())
except TypeError:pass
else:raise RuntimeError('empty owned entry set accepted')
try:m.read_numba_dispatch_table(diagnostic_identity,type(diagnostic_identity),native_dispatcher.Dispatcher,(len,))
except TypeError:pass
else:raise RuntimeError('foreign native entry accepted')
# CPython3.12 schedules automatic GC at interpreter safe points, so a pure
# C reader does not synchronously run Python GC callbacks while allocating.
# Retain its successful snapshot, explicitly mutate only the isolated fixture,
# then prove the next inspection detects actual native population drift.
reader=m.read_numba_dispatch_table
reader_arguments=(diagnostic_identity,type(diagnostic_identity),native_dispatcher.Dispatcher,owned)
retained=reader(*reader_arguments)
assert retained['entry_points']==owned
original_callbacks=tuple(gc.callbacks);events=[];armed=False
def clear_after_return(phase,info):
    if armed and phase=='start' and not events:
        diagnostic_identity._clear();events.append('native_table_cleared')
gc.callbacks.append(clear_after_return)
try:
    armed=True
    gc.collect()
finally:
    armed=False
    gc.callbacks.remove(clear_after_return)
assert events==['native_table_cleared'],'post-return mutation was not exercised'
assert tuple(gc.callbacks)==original_callbacks
assert retained['entry_points']==owned,'owned result snapshot lost its entries'
try:
    reader(*reader_arguments)
except TypeError as exc:
    assert str(exc)=='unsupported or changed actual native overload population',str(exc)
else:
    raise RuntimeError('post-return native population mutation was accepted')
print('NATIVE_DISPATCH_TABLE_POST_RETURN_MUTATION_REJECTED')
print('NATIVE_INSPECTOR_READONLY_BINDING_PASS')
"""
    verified = run_logged(
        output / "logs",
        "native-inspector-import",
        [sys.executable, "-u", "-X", "faulthandler", "-I", "-c", probe, str(extension)],
        environment,
    )
    if (
        verified.returncode
        or "NATIVE_INSPECTOR_READONLY_BINDING_PASS" not in verified.stdout
    ):
        raise RepairError(
            "native inspector import/binding probe failed; preserve artifacts"
        )
    write_once(
        output / "build-result.json",
        {
            "decision": "REPAIR_NATIVE_INSPECTOR_BUILD_PROBE_PASS",
            "source_sha256": args.expected_source_sha256,
            "binary_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
            "binary_size_bytes": extension.stat().st_size,
            "toolchain": config,
            "callback_invoked": False,
            "callback_invoked_scope": "scientific_callback_only",
            "scientific_callback_invoked": False,
            "compiled_fixture_invoked": False,
            "diagnostic_gc_callback_invoked": True,
            "allocation_reentrancy_exercised": False,
            "post_return_mutation_detected": True,
            "diagnostic_jit_fixture_compiled": True,
            "native_dispatch_table_verified": True,
            "native_io_module_state_verified": True,
            "native_io_alias_mutation_rejected": True,
            "native_io_instance_invoked": False,
            "native_io_exception_state_verified": True,
            "native_io_exception_alias_mutation_rejected": True,
            "native_io_exception_namespace_mutation_observed": True,
            "runtime_qualified": False,
            "scientific_evidence": False,
            "successor_authorized": False,
        },
    )
    print(
        "REPAIR_NATIVE_INSPECTOR_BUILD_PROBE_PASS; separate binary admission required"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

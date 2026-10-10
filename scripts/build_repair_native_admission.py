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
        "-Wl,--build-id=none",
        "-fno-record-gcc-switches",
        "-I" + config["actual_include"],
        str(copied),
        "-o",
        str(extension),
    ]
    compiled = run_logged(output / "logs", "native-inspector", command, environment)
    if compiled.returncode:
        raise RepairError(
            "native inspector compiler failed; preserve complete build logs"
        )
    probe = """import importlib.util,sys,numpy as np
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
print('NATIVE_INSPECTOR_READONLY_BINDING_PASS')
"""
    verified = run_logged(
        output / "logs",
        "native-inspector-import",
        [sys.executable, "-I", "-c", probe, str(extension)],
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
            "diagnostic_jit_fixture_compiled": True,
            "native_dispatch_table_verified": False,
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

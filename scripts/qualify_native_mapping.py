"""CPU diagnostic of actual mappings; this never constructs an admission record."""
from pathlib import Path
import hashlib
import importlib.util
import json
import stat
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def observed_canonical_path(raw):
    """Diagnostic identity comparison only; never an admitted expectation."""
    if type(raw) is not str or not Path(raw).is_absolute():
        raise RuntimeError("diagnostic owner requires an absolute observed path")
    original = Path(raw)
    before = original.stat()
    canonical = original.resolve(strict=True)
    target = canonical.lstat()
    after = original.stat()
    def stamp(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                info.st_ctime_ns, info.st_nlink)
    if (not stat.S_ISREG(target.st_mode) or
            stamp(before) != stamp(target) or stamp(after) != stamp(target)):
        raise RuntimeError("diagnostic alias does not retain one stable file identity")
    return str(canonical), stamp(target)


def run(build, output):
    import _io
    import numpy._core._multiarray_umath as native_numpy
    from hispa.repair.mapped_payload import MappedNativePayload
    from hispa.repair.artifacts import write_once

    started = time.monotonic()
    build, output = Path(build), Path(output)
    output.mkdir(exist_ok=False)
    record = json.loads((build / "build-result.json").read_text())
    candidates = list(build.glob("_native_admission*.so"))
    if len(candidates) != 1:
        raise RuntimeError("exactly one preserved inspector required")
    binary = candidates[0]
    if hashlib.sha256(binary.read_bytes()).hexdigest() != record["binary_sha256"]:
        raise RuntimeError("preserved build bytes changed")
    if "_native_admission" in sys.modules:
        raise RuntimeError("fresh diagnostic process required")
    spec = importlib.util.spec_from_file_location("_native_admission", binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    snapshots = [module.read_io_type_bindings(_io, _io.StringIO),
                 module.read_io_exception_bindings(_io, _io.UnsupportedOperation)]
    raw_interpreter_path = snapshots[0]["module_definition_origin"]["path"]
    interpreter_path, interpreter_stamp = observed_canonical_path(raw_interpreter_path)
    normalization = {}
    def normalized(record):
        raw = record["path"]
        path, identity = observed_canonical_path(raw)
        if path != interpreter_path or identity != interpreter_stamp:
            raise RuntimeError("reported IO pointer is owned by a different file")
        normalization[raw] = {"canonical_path": path, "observed_stamp": identity}
        return dict(record, path=path)
    binary_path, _ = observed_canonical_path(str(binary))
    numpy_path, _ = observed_canonical_path(native_numpy.__file__)
    interpreter_hash = hashlib.sha256(Path(interpreter_path).read_bytes()).hexdigest()
    # Preserve the receiver's exact bounded mapping text before parsing it.
    # This diagnoses unsupported Linux formats without changing admission rules.
    from hispa.repair.mapped_payload import MAX_MAP_BYTES, _LINE
    with Path('/proc/self/maps').open('rb') as stream:
        observed_maps = stream.read(MAX_MAP_BYTES + 1)
    if len(observed_maps) > MAX_MAP_BYTES:
        raise RuntimeError('diagnostic mapping capture exceeds existing bound')
    (output / 'observed-proc-maps.bin').write_bytes(observed_maps)
    unsupported = [(number, line) for number, line in enumerate(
        observed_maps.decode('utf-8', errors='strict').splitlines(), start=1)
                   if _LINE.fullmatch(line) is None]
    if unsupported:
        print(json.dumps({'unsupported_mapping_rows': [{'line_number': number, 'row_repr': repr(line[:4096])}
                         for number, line in unsupported[:16]],
                          'unsupported_row_count': len(unsupported),
                          'observed_maps_bytes': len(observed_maps),
                          'observed_maps_sha256': hashlib.sha256(observed_maps).hexdigest()}), flush=True)
    # These hashes describe this diagnostic. They are not independently approved
    # runtime expectations, and cannot be copied into an admission automatically.
    payloads = [MappedNativePayload(path=interpreter_path, expected_sha256=interpreter_hash),
                MappedNativePayload(path=binary_path, expected_sha256=record["binary_sha256"]),
                MappedNativePayload(path=numpy_path,
                                    expected_sha256=hashlib.sha256(Path(numpy_path).read_bytes()).hexdigest())]
    code, data, closures, namespaces = [], [], [], []
    for snapshot in snapshots:
        data.append(snapshot["module_definition_origin"])
        rows = snapshot.get("native_types", snapshot.get("exception_types"))
        for row in rows:
            code.extend(p for p in row["slots"].values() if p is not None)
            code.extend(method["native"] for method in row["methods"])
            for field in row["getsets"]:
                code.extend(field[k] for k in ("get", "set") if field[k] is not None)
                if field["closure_address"]:
                    closures.append({"type": row["type"].__name__, "name": field["name"],
                                     "address": field["closure_address"]})
            namespaces.append({"type": row["type"].__name__, "names": sorted(row["namespace"]),
                               "bases": [t.__name__ for t in row["bases"]],
                               "mro": [t.__name__ for t in row["mro"]]})
    normalized_code = tuple(normalized(record) for record in code)
    normalized_data = tuple(normalized(record) for record in data)
    owners = payloads[0].owners(normalized_code, executable=True)
    origins = payloads[0].owners(normalized_data, executable=False)
    if observed_canonical_path(raw_interpreter_path) != (interpreter_path, interpreter_stamp):
        raise RuntimeError("observed alias changed during diagnostic inspection")
    for payload in payloads:
        payload.guard()
    # Real addresses must reject a foreign base and an address outside the mapping.
    negatives = {}
    for label, forged in (("foreign_base", dict(normalized_code[0], library_base=normalized_code[0]["library_base"] + 1)),
                          ("foreign_address", dict(normalized_code[0], address=0, relative_address=0))):
        try:
            payloads[0].owners((forged,), executable=True)
        except Exception as exc:
            from hispa.repair.protocol import RepairError
            if type(exc) is not RepairError:
                raise
            negatives[label] = True
        else:
            raise RuntimeError("foreign owner accepted")
    result = {"decision": "ACTUAL_LINUX_MAPPING_DIAGNOSTIC_PASS",
              "python": list(sys.version_info[:3]), "inspector_source_sha256": record["source_sha256"],
              "inspector_binary_sha256": record["binary_sha256"], "interpreter_path": interpreter_path,
              "interpreter_sha256": interpreter_hash,
              "mapped_payloads": [{"path": str(p.path), "sha256": p.sha256,
                                   "mapping_count": len(p.mappings)} for p in payloads],
              "executable_owner_count": len(code), "executable_owners": owners,
              "data_owners": origins, "namespaces": namespaces,
              "raw_executable_owner_records": code, "raw_data_owner_records": data,
              "diagnostic_path_normalization": normalization,
              "path_normalization_grants_admission": False,
              "nonzero_closures_unresolved": closures, "negative_checks": negatives,
              "elapsed_s": time.monotonic() - started,
              "scientific_callback_invoked": False, "io_instance_constructed": False,
              "runtime_admission_granted": False, "exclusive_process_qualified": False,
              "scientific_evidence": False, "successor_authorized": False}
    write_once(output / "result.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])

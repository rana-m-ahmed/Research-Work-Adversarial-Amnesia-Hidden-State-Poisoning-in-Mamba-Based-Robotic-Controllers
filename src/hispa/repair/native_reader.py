"""Admitted native dispatch reader; never a scientific execution capability.

Approval/source/runtime checks precede private binary access and module loading.
The governing stage still needs predecessor custody and execution admission.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re
import sys
import threading
import types

from hispa.artifacts.records import canonical_json_hash, sha256_file
from hispa.repair.artifacts import private_root, write_once
from hispa.repair.mapped_payload import MAPPED_TYPE, MAPPED_METHODS, MAPPED_NAMESPACE
from hispa.repair.preflight import preflight_stage
from hispa.repair.protocol import RepairError, digest, load_protocol
from hispa.repair.record_codec import JSON_CODEC, decode_record
from hispa.repair.reservations import RemoteReservations


class NativeDispatchReader:
    """Load only the exact independently admitted source/binary/runtime tuple.

    network_git is the qualified supervisor's authenticated/redacted adapter.
    Constructing this reader does not admit arbitrary transport callbacks, grant
    private study access, execute a NumPy callback or authorize a scientific run.
    Filesystem exclusivity remains required during validation/loading/execution.
    """

    def __init__(
        self,
        *,
        repository,
        protocol_path,
        stage,
        artifact,
        expected_admission_hash,
        network_git,
        load_state=None,
    ):
        self.repository = Path(repository).resolve()
        git = RemoteReservations(self.repository, network_git)
        audited_head = git._git("rev-parse", "HEAD")
        protocol = load_protocol(Path(protocol_path), frozen=True)
        preflight = preflight_stage(self.repository, Path(protocol_path), stage)
        self._source_unchanged(git, audited_head)
        study = protocol["study_id"]
        if (
            type(study) is not str
            or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", study) is None
        ):
            raise RepairError("unsafe native admission study")
        relative = f"governance/repair/{study}/native_inspector_admission.json"
        head = git._head()
        self._source_unchanged(git, audited_head)
        if audited_head != head:
            raise RepairError("native admission requires current authenticated main")
        if not git._git("ls-tree", head, "--", relative).startswith("100644 blob "):
            raise RepairError("native admission must be a public regular Git file")
        size = git._git("cat-file", "-s", f"{head}:{relative}")
        if not size.isdigit() or not 1 <= int(size) <= 64 * 1024:
            raise RepairError("native admission exceeds metadata bound")
        raw = git._read(head, relative)
        admission = decode_record(raw, limit=64 * 1024, codec=JSON_CODEC)
        required = {
            "schema_version",
            "decision",
            "study_id",
            "protocol_hash",
            "source_commit",
            "runtime_hash",
            "python",
            "numpy_version",
            "inspector_source_sha256",
            "inspector_binary_sha256",
            "numpy_native_sha256",
            "independent_review_hash",
            "scientific_evidence",
            "successor_authorized",
        }
        extended = (
            type(admission) is dict
            and admission.get("schema_version")
            == "hispa-repair-native-inspector-admission/v2"
        )
        if extended:
            required |= {"interpreter_library_path", "interpreter_library_sha256"}
        if (
            not digest(expected_admission_hash)
            or type(admission) is not dict
            or set(admission) != required
            or canonical_json_hash(admission) != expected_admission_hash
            or admission["schema_version"]
            not in {
                "hispa-repair-native-inspector-admission/v1",
                "hispa-repair-native-inspector-admission/v2",
            }
            or admission["decision"] != "NATIVE_DISPATCH_INSPECTOR_ADMITTED"
            or admission["study_id"] != study
            or admission["source_commit"] != preflight["source_commit"]
            or admission["runtime_hash"] != preflight["runtime_hash"]
            or admission["protocol_hash"] != preflight["protocol_hash"]
            or admission["python"] != [3, 12, 13]
            or any(type(v) is not int for v in admission["python"])
            or admission["numpy_version"] != "2.0.2"
            or admission["scientific_evidence"] is not False
            or admission["successor_authorized"] is not False
            or not all(
                digest(admission[k])
                for k in (
                    "inspector_source_sha256",
                    "inspector_binary_sha256",
                    "numpy_native_sha256",
                    "independent_review_hash",
                )
            )
        ):
            raise RepairError("native inspector independent admission differs")
        if extended and (
            type(admission["interpreter_library_path"]) is not str
            or not admission["interpreter_library_path"].startswith("/")
            or not admission["interpreter_library_path"].endswith(
                "/libpython3.12.so.1.0"
            )
            or not digest(admission["interpreter_library_sha256"])
        ):
            raise RepairError("native interpreter admission fields differ")
        self._source_unchanged(git, audited_head)
        if sys.platform != "linux" or tuple(sys.version_info[:3]) != (3, 12, 13):
            raise RepairError("native inspection requires pinned Linux Python 3.12.13")
        self.mapped_payloads = ()
        if extended:
            self._mapping_methods_unchanged()
            interpreter = MAPPED_TYPE(
                path=admission["interpreter_library_path"],
                expected_sha256=admission["interpreter_library_sha256"],
            )
            self.mapped_payloads = (interpreter,)
        source = self.repository / "src/hispa/repair/native_admission.c"
        if (
            source.is_symlink()
            or not source.is_file()
            or source.stat().st_size > 128 * 1024
        ):
            raise RepairError("native inspector source is unsafe or oversized")
        if sha256_file(source) != admission["inspector_source_sha256"]:
            raise RepairError("native inspector source differs from admitted bytes")
        self._source_unchanged(git, audited_head)
        artifact = private_root(Path(artifact), self.repository)
        self._check_file(
            artifact, admission["inspector_binary_sha256"], 4 * 1024 * 1024
        )
        import numpy
        import numpy._core._multiarray_umath as native_numpy

        if (
            type(numpy) is not types.ModuleType
            or type(native_numpy) is not types.ModuleType
        ):
            raise RepairError("native inspector requires exact module namespaces")
        if (
            type(vars(numpy).get("__version__")) is not str
            or vars(numpy)["__version__"] != "2.0.2"
        ):
            raise RepairError("native inspector NumPy version differs")
        if type(vars(native_numpy).get("__file__")) is not str:
            raise RepairError("native NumPy payload path is not an exact string")
        native_file = Path(vars(native_numpy)["__file__"])
        self._check_file(
            native_file, admission["numpy_native_sha256"], 512 * 1024 * 1024
        )
        dispatcher = vars(native_numpy).get("_ArrayFunctionDispatcher")
        if type(dispatcher) is not type:
            raise RepairError("qualified NumPy dispatcher type absent")
        name = (
            "_hispa_repair_"
            + admission["inspector_binary_sha256"]
            + "._native_admission"
        )
        if load_state is None:
            raise RepairError("explicit private native load state required")
        requested_state = Path(load_state)
        if any(p.is_symlink() for p in (requested_state, *requested_state.parents)):
            raise RepairError("native load state cannot traverse symlinks")
        state = private_root(requested_state, self.repository)
        self._source_unchanged(git, audited_head)
        module = _load_once(name, artifact, state, admission, expected_admission_hash)
        reader = vars(module).get("read_numpy_dispatch")
        if (
            type(reader) is not types.BuiltinFunctionType
            or reader.__self__ is not module
        ):
            raise RepairError(
                "native inspector entry point is not the admitted extension"
            )
        if extended:
            self._mapping_methods_unchanged()
            self.mapped_payloads += (
                MAPPED_TYPE(
                    path=str(artifact),
                    expected_sha256=admission["inspector_binary_sha256"],
                ),
                MAPPED_TYPE(
                    path=str(native_file),
                    expected_sha256=admission["numpy_native_sha256"],
                ),
            )
        # Retain every native/module reference. No private study objects are read.
        self.module, self.reader = module, reader
        self.module_name = name
        self.numpy_module, self.numpy_native = numpy, native_numpy
        self.dispatcher = dispatcher
        self.artifact, self.native_file = artifact, native_file
        self.source = source
        self.admission = admission
        self.admission_hash = expected_admission_hash
        self.owner = threading.current_thread()
        self.stamps = self._stamps()
        self._mapped_originals = self.mapped_payloads
        self._mapped_baselines = tuple(
            self._mapping_baseline(p) for p in self.mapped_payloads
        )
        self._mapping_guard()

    @staticmethod
    def _source_unchanged(git, audited_head):
        if (
            git._git("rev-parse", "HEAD") != audited_head
            or git._git("branch", "--show-current") != "main"
            or git._git("status", "--porcelain")
        ):
            raise RepairError("admitted source changed during native loader admission")

    @staticmethod
    def _check_file(path, expected_hash, bound):
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_nlink != 1
            or not 1 <= path.stat().st_size <= bound
            or sha256_file(path) != expected_hash
        ):
            raise RepairError("native payload differs from admitted regular bytes")

    def _stamps(self):
        values = []
        for path in (self.artifact, self.native_file, self.source):
            if path.is_symlink() or not path.is_file():
                raise RepairError("native payload path changed")
            s = path.stat()
            values.append(
                (
                    s.st_dev,
                    s.st_ino,
                    s.st_size,
                    s.st_mtime_ns,
                    s.st_ctime_ns,
                    s.st_nlink,
                )
            )
        return tuple(values)

    @staticmethod
    def _mapping_methods_unchanged():
        from hispa.repair import mapped_payload

        if (
            type(MAPPED_TYPE) is not type
            or MAPPED_TYPE.__bases__ != (object,)
            or MAPPED_TYPE.__mro__ != (MAPPED_TYPE, object)
            or vars(mapped_payload).get("MappedNativePayload") is not MAPPED_TYPE
            or vars(mapped_payload).get("MAPPED_TYPE") is not MAPPED_TYPE
            or vars(mapped_payload).get("MAPPED_METHODS") is not MAPPED_METHODS
            or vars(mapped_payload).get("MAPPED_NAMESPACE") is not MAPPED_NAMESPACE
        ):
            raise RepairError("native mapping inspection class changed")
        namespace = vars(MAPPED_TYPE)
        names = tuple(namespace)
        if (
            any(type(name) is not str for name in names)
            or set(names) != {name for name, _ in MAPPED_NAMESPACE}
            or any(
                namespace[name] is not original for name, original in MAPPED_NAMESPACE
            )
        ):
            raise RepairError("native mapping inspection class namespace changed")
        if (
            type(MAPPED_TYPE.__name__) is not str
            or MAPPED_TYPE.__name__ != "MappedNativePayload"
            or type(MAPPED_TYPE.__qualname__) is not str
            or MAPPED_TYPE.__qualname__ != "MappedNativePayload"
        ):
            raise RepairError("native mapping inspection class identity changed")
        for name, function, code, defaults, kwdefaults, closure in MAPPED_METHODS:
            if (
                vars(MAPPED_TYPE).get(name) is not function
                or type(function) is not types.FunctionType
                or function.__code__ is not code
                or function.__defaults__ is not defaults
                or function.__kwdefaults__ is not kwdefaults
                or function.__closure__ is not closure
            ):
                raise RepairError("native mapping inspection methods changed")

    @staticmethod
    def _mapping_baseline(payload):
        if type(payload) is not MAPPED_TYPE or set(vars(payload)) != {
            "path",
            "sha256",
            "thread",
            "stamp",
            "mappings",
            "base",
        }:
            raise RepairError("native mapping provider namespace changed")
        if (
            type(payload.path) is not type(Path("/"))
            or payload.thread is not threading.current_thread()
            or type(payload.stamp) is not tuple
            or len(payload.stamp) != 6
            or any(type(v) is not int for v in payload.stamp)
            or type(payload.mappings) is not tuple
            or not 1 <= len(payload.mappings) <= 16384
            or type(payload.base) is not int
            or type(payload.sha256) is not str
        ):
            raise RepairError("native mapping baseline fields changed")
        rows = []
        for row in payload.mappings:
            if (
                type(row) is not dict
                or set(row)
                != {"start", "end", "permissions", "offset", "device", "inode", "path"}
                or any(
                    type(row[k]) is not int for k in ("start", "end", "offset", "inode")
                )
                or type(row["permissions"]) is not str
                or type(row["path"]) is not str
                or type(row["device"]) is not tuple
                or len(row["device"]) != 2
                or any(type(v) is not int for v in row["device"])
            ):
                raise RepairError("native mapping baseline row changed")
            rows.append(
                tuple(
                    row[k]
                    for k in (
                        "start",
                        "end",
                        "permissions",
                        "offset",
                        "device",
                        "inode",
                        "path",
                    )
                )
            )
        return (
            payload.path,
            payload.sha256,
            payload.thread,
            payload.stamp,
            tuple(rows),
            payload.base,
        )

    def _mapping_guard(self):
        if type(self.mapped_payloads) is not tuple:
            raise RepairError("native mapping providers are not the sealed tuple")
        if (
            self.admission["schema_version"]
            == "hispa-repair-native-inspector-admission/v1"
        ):
            if self.mapped_payloads:
                raise RepairError("v1 cannot acquire extended native admission")
            return
        self._mapping_methods_unchanged()
        if (
            self.mapped_payloads is not vars(self).get("_mapped_originals")
            or type(vars(self).get("_mapped_baselines")) is not tuple
        ):
            raise RepairError("native mapping providers replaced after admission")
        expected = (
            (
                self.admission["interpreter_library_path"],
                self.admission["interpreter_library_sha256"],
            ),
            (str(self.artifact), self.admission["inspector_binary_sha256"]),
            (str(self.native_file), self.admission["numpy_native_sha256"]),
        )
        if len(self.mapped_payloads) != len(expected) or len(
            self._mapped_baselines
        ) != len(expected):
            raise RepairError("native mapping provider population changed")
        for payload, original, (path, checksum) in zip(
            self.mapped_payloads, self._mapped_baselines, expected
        ):
            live = self._mapping_baseline(payload)
            if (
                live[1] != original[1]
                or live[3:] != original[3:]
                or payload.path is not original[0]
                or payload.thread is not original[2]
                or str(payload.path) != path
                or payload.sha256 != checksum
            ):
                raise RepairError("native mapping provider baseline changed")
            MAPPED_TYPE.guard(payload)
        self._mapping_methods_unchanged()

    def accepts(self, value):
        return type(value) is self.dispatcher

    def read(self, value):
        if (
            threading.current_thread() is not self.owner
            or canonical_json_hash(self.admission) != self.admission_hash
            or self._stamps() != self.stamps
            or type(self.module) is not types.ModuleType
            or type(self.numpy_module) is not types.ModuleType
            or type(self.numpy_native) is not types.ModuleType
            or sys.modules.get("numpy") is not self.numpy_module
            or sys.modules.get("numpy._core._multiarray_umath") is not self.numpy_native
            or type(vars(self.numpy_module).get("__version__")) is not str
            or vars(self.numpy_module)["__version__"] != "2.0.2"
            or type(vars(self.numpy_native).get("__file__")) is not str
            or vars(self.numpy_native)["__file__"] != str(self.native_file)
            or vars(self.numpy_native).get("_ArrayFunctionDispatcher")
            is not self.dispatcher
            or sys.modules.get(self.module_name) is not self.module
            or vars(self.module).get("read_numpy_dispatch") is not self.reader
            or type(self.reader) is not types.BuiltinFunctionType
            or self.reader.__self__ is not self.module
            or type(value) is not self.dispatcher
        ):
            raise RepairError("native inspector ownership or sealed bindings changed")
        self._mapping_guard()
        result = self.reader(value, self.dispatcher)
        self._mapping_guard()
        if type(result) is not dict or set(result) != {
            "implementation",
            "relevant_args",
            "metadata",
        }:
            raise RepairError("native inspector returned unexpected bindings")
        return result


def _load_once(name, artifact, state, admission, admission_hash):
    """Durable quarantine precedes extension create_module/PyInit execution.

    Caller must already have admitted every payload. This helper confers no
    admission; any interrupted or failed attempt requires independent recovery.
    """
    if name in sys.modules or state.exists() or state.is_symlink():
        raise RepairError("native load already attempted; preserve its state")
    if not state.parent.is_dir() or any(
        p.is_symlink() for p in (state.parent, *state.parent.parents)
    ):
        raise RepairError("native load requires an existing qualified parent")
    state.mkdir(exist_ok=False)
    intent = {
        "schema_version": "hispa-repair-native-load-intent/v1",
        "admission_hash": admission_hash,
        "source_commit": admission["source_commit"],
        "runtime_hash": admission["runtime_hash"],
        "inspector_binary_sha256": admission["inspector_binary_sha256"],
        "module_name": name,
        "scientific_evidence": False,
        "successor_authorized": False,
    }
    write_once(state / "load-intent.json", intent)
    # Linux directory durability is required before invoking native initialization.
    if sys.platform == "linux":
        for directory in (state, state.parent):
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    quarantine = types.ModuleType(name)
    sys.modules[name] = quarantine
    try:
        spec = importlib.util.spec_from_file_location(name, artifact)
        if spec is None or spec.loader is None:
            raise RepairError("native inspector extension loader unavailable")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    except BaseException:
        # Retain both durable intent and occupied namespace even for create failures.
        sys.modules[name] = quarantine
        raise

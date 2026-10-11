"""Explicit interpreter ELF declaration and aliases; never grants admission."""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import stat
import sys

from hispa.repair.mapped_payload import MAPPED_TYPE
from hispa.repair.protocol import RepairError, digest


def validate_declaration(kind, path, checksum, aliases):
    if (
        type(kind) is not str
        or kind not in ("standalone_executable", "shared_library")
        or type(path) is not str
        or not digest(checksum)
        or type(aliases) is not list
        or not 1 <= len(aliases) <= 4
        or any(type(p) is not str for p in aliases)
    ):
        raise RepairError(
            "explicit interpreter payload and owner declarations required"
        )
    values = (path, *aliases)
    if any(
        not p.startswith("/")
        or str(PurePosixPath(p)) != p
        or ".." in PurePosixPath(p).parts
        or len(p) > 4096
        or any(ord(c) < 33 or ord(c) > 126 for c in p)
        for p in values
    ):
        raise RepairError(
            "interpreter owner paths must be exact absolute lexical paths"
        )
    if (
        aliases != sorted(set(aliases))
        or path not in aliases
        or any(PurePosixPath(p).parent != PurePosixPath(path).parent for p in aliases)
    ):
        raise RepairError(
            "interpreter aliases must be explicit unique same-directory owners"
        )
    suffix = (
        "/bin/python3.12"
        if kind == "standalone_executable"
        else "/libpython3.12.so.1.0"
    )
    if not path.endswith(suffix):
        raise RepairError("interpreter payload kind does not match its declared path")
    return path, checksum, tuple(aliases)


class InterpreterOwnerBindings:
    """Bind declared raw loader paths to one already checked mapped ELF file.

    Alias paths are supplied by independently reviewed metadata, never discovered
    and admitted by this receiver. Leaf aliases must be direct relative symlinks;
    canonical payload and ancestors remain subject to strict mapping guards.
    """

    def __init__(self, *, payload, kind, path, checksum, aliases):
        if sys.platform != "linux" or tuple(sys.version_info[:3]) != (3, 12, 13):
            raise RepairError("interpreter aliases require pinned Linux Python3.12.13")
        declared = validate_declaration(kind, path, checksum, aliases)
        if (
            type(payload) is not MAPPED_TYPE
            or str(payload.path) != path
            or payload.sha256 != checksum
        ):
            raise RepairError(
                "interpreter owner payload differs from explicit declaration"
            )
        self.payload = payload
        self.declared = self._original_declared = declared
        self.baselines = self._original_baselines = CAPTURE(self)
        GUARD(self)

    def _capture(self):
        MAPPED_TYPE.guard(self.payload)
        canonical = self.payload.path
        result = []
        for raw in self.declared[2]:
            alias = Path(raw)
            if any(parent.is_symlink() for parent in alias.parents):
                raise RepairError("interpreter owner alias ancestor changed")
            before = alias.lstat()
            target = None
            if alias != canonical:
                if not stat.S_ISLNK(before.st_mode) or before.st_nlink != 1:
                    raise RepairError(
                        "declared raw owner must be a direct leaf symlink"
                    )
                target = os.readlink(alias)
                if target != canonical.name:
                    raise RepairError(
                        "interpreter alias points outside declared payload"
                    )
            elif not stat.S_ISREG(before.st_mode):
                raise RepairError("canonical interpreter owner is not regular bytes")
            followed = alias.stat()
            after = alias.lstat()

            def stamp(s):
                return (
                    s.st_dev,
                    s.st_ino,
                    s.st_size,
                    s.st_mtime_ns,
                    s.st_ctime_ns,
                    s.st_nlink,
                    s.st_mode,
                )

            if (
                stamp(before) != stamp(after)
                or tuple(stamp(followed)[:6]) != self.payload.stamp
            ):
                raise RepairError("interpreter owner alias identity changed")
            result.append((raw, stamp(before), target))
        MAPPED_TYPE.guard(self.payload)
        return tuple(result)

    def guard(self):
        if type(self) is not OWNER_TYPE or set(vars(self)) != {
            "payload",
            "declared",
            "_original_declared",
            "baselines",
            "_original_baselines",
        }:
            raise RepairError("interpreter owner provider namespace changed")
        if (
            self.declared is not self._original_declared
            or self.baselines is not self._original_baselines
            or CAPTURE(self) != self.baselines
        ):
            raise RepairError("interpreter owner bindings changed after admission")

    def owners(self, records, *, executable):
        GUARD(self)
        if type(records) is not tuple or not 1 <= len(records) <= 1024:
            raise RepairError("interpreter owner batch exceeds bound")
        normalized = []
        for record in records:
            if (
                type(record) is not dict
                or set(record)
                != {"path", "library_base", "address", "relative_address"}
                or type(record["path"]) is not str
                or record["path"] not in self.declared[2]
            ):
                raise RepairError(
                    "raw native owner is not an explicitly admitted alias"
                )
            normalized.append(dict(record, path=self.declared[0]))
        result = MAPPED_TYPE.owners(
            self.payload, tuple(normalized), executable=executable
        )
        GUARD(self)
        return result


OWNER_TYPE = InterpreterOwnerBindings
OWNER_NAMESPACE = tuple(vars(OWNER_TYPE).items())
OWNER_METHODS = tuple(
    (
        name,
        vars(OWNER_TYPE)[name],
        vars(OWNER_TYPE)[name].__code__,
        vars(OWNER_TYPE)[name].__defaults__,
        vars(OWNER_TYPE)[name].__kwdefaults__,
        vars(OWNER_TYPE)[name].__closure__,
    )
    for name in ("__init__", "_capture", "guard", "owners")
)
CAPTURE = vars(OWNER_TYPE)["_capture"]
GUARD = vars(OWNER_TYPE)["guard"]
DECLARATION = validate_declaration
DECLARATION_ANCHORS = (
    DECLARATION.__code__,
    DECLARATION.__defaults__,
    DECLARATION.__kwdefaults__,
    DECLARATION.__closure__,
)
OWNER_MODULE = sys.modules[__name__]
OWNER_MODULE_NAMESPACE = tuple(globals().items())

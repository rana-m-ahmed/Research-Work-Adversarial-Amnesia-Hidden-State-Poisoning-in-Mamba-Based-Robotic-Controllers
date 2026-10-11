"""Verify admitted ELF bytes against actual Linux mappings, without invocation.

Mechanics only. Expected hashes must come from independently admitted metadata.
MAP_PRIVATE code alteration is outside these file/mapping checks: an exclusive,
qualified process is still mandatory. This grants no interpreter/native admission.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import sys
import threading

from hispa.artifacts.records import sha256_file
from hispa.repair.protocol import RepairError, digest

MAX_MAP_BYTES = 4 * 1024 * 1024
MAX_MAP_ROWS = 16384
MAX_PAYLOAD_BYTES = 512 * 1024 * 1024
_LINE = re.compile(
    r"([0-9a-f]+)-([0-9a-f]+) ([r-][w-][x-][ps]) ([0-9a-f]+) "
    r"([0-9a-f]+):([0-9a-f]+) ([0-9]+)(?: +(.+)| +)?"
)


def parse_maps(raw):
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_MAP_BYTES:
        raise RepairError("native mapping inventory exceeds byte bound")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise RepairError("native mapping inventory is not exact UTF-8") from exc
    lines = text.splitlines()
    if not 1 <= len(lines) <= MAX_MAP_ROWS:
        raise RepairError("native mapping inventory exceeds row bound")
    rows, previous_end = [], 0
    for line in lines:
        match = _LINE.fullmatch(line)
        if match is None:
            raise RepairError("native mapping inventory has an unsupported row")
        start, end, flags, offset, major, minor, inode, path = match.groups()
        start, end, offset = int(start, 16), int(end, 16), int(offset, 16)
        major, minor, inode = int(major, 16), int(minor, 16), int(inode)
        if not previous_end <= start < end <= 2**64 or offset > start:
            raise RepairError("native mappings overlap or have invalid extents")
        previous_end = end
        rows.append(
            {
                "start": start,
                "end": end,
                "permissions": flags,
                "offset": offset,
                "device": (major, minor),
                "inode": inode,
                "path": path,
            }
        )
    return tuple(rows)


def payload_mappings(rows, path, identity):
    selected = tuple(row for row in rows if row["path"] == path)
    # A deleted mapping of the same named payload must never silently disappear.
    if any(row["path"] == path + " (deleted)" for row in rows):
        raise RepairError("admitted native payload has a deleted mapping")
    if not selected or not any("x" in row["permissions"] for row in selected):
        raise RepairError("admitted native payload has no executable mapping")
    if any(
        row["device"] != identity[:2]
        or row["inode"] != identity[2]
        or row["permissions"][3] != "p"
        or "wx" in row["permissions"]
        for row in selected
    ):
        raise RepairError("native mapped identity or executable permissions differ")
    base = min(row["start"] - row["offset"] for row in selected)
    return selected, base


class MappedNativePayload:
    """Source-independent file/mapping check, not an admission provider.

    No dlopen, ctypes calls, symbols, Python callbacks or native slots are invoked.
    A caller must guard immediately before/after a bounded native snapshot and
    use owners() to bind every reported address to the independently reviewed file.
    """

    def __init__(self, *, path, expected_sha256):
        if sys.platform != "linux" or tuple(sys.version_info[:3]) != (3, 12, 13):
            raise RepairError("native mappings require pinned Linux Python 3.12.13")
        if type(path) is not str or not digest(expected_sha256):
            raise RepairError("native payload requires explicit admitted path/hash")
        candidate = Path(path)
        if not candidate.is_absolute() or any(
            p.is_symlink() for p in (candidate, *candidate.parents)
        ):
            raise RepairError("native payload cannot traverse aliases or symlinks")
        self.path, self.sha256 = candidate, expected_sha256
        self.thread = threading.current_thread()
        self.stamp = self._stamp()
        if sha256_file(candidate) != expected_sha256 or self._stamp() != self.stamp:
            raise RepairError(
                "native payload differs from independently admitted bytes"
            )
        self.mappings, self.base = self._mappings()

    def _stamp(self):
        info = self.path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or not 1 <= info.st_size <= MAX_PAYLOAD_BYTES
        ):
            raise RepairError("native payload must be bounded regular unaliased bytes")
        return (
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
            info.st_ctime_ns,
            info.st_nlink,
        )

    def _mappings(self):
        with Path("/proc/self/maps").open("rb") as handle:
            raw = handle.read(MAX_MAP_BYTES + 1)
        device, inode = self.stamp[:2]
        return payload_mappings(
            parse_maps(raw), str(self.path), (os.major(device), os.minor(device), inode)
        )

    def guard(self):
        if threading.current_thread() is not self.thread or not digest(self.sha256):
            raise RepairError("native mapping ownership or declaration changed")
        if any(p.is_symlink() for p in (self.path, *self.path.parents)):
            raise RepairError("native payload path became an alias")
        if (
            self._stamp() != self.stamp
            or sha256_file(self.path) != self.sha256
            or self._stamp() != self.stamp
            or self._mappings() != (self.mappings, self.base)
        ):
            raise RepairError("admitted native payload or mapped identity changed")

    def owners(self, records, *, executable):
        if type(records) is not tuple or not 1 <= len(records) <= 1024:
            raise RepairError("native owner batch exceeds bound")
        self.guard()
        result = tuple(self._owner(record, executable=executable) for record in records)
        self.guard()
        return result

    def _owner(self, record, *, executable):
        if type(executable) is not bool:
            raise RepairError("native owner requires explicit operation permissions")
        if (
            type(record) is not dict
            or set(record) != {"path", "library_base", "address", "relative_address"}
            or type(record["path"]) is not str
            or record["path"] != str(self.path)
            or any(
                type(record[k]) is not int or not 0 <= record[k] < 2**64
                for k in ("library_base", "address", "relative_address")
            )
            or record["library_base"] != self.base
            or record["address"] < self.base
            or record["address"] - self.base != record["relative_address"]
        ):
            raise RepairError("native owner differs from admitted mapping")
        matched = tuple(
            row
            for row in self.mappings
            if row["start"] <= record["address"] < row["end"]
        )
        if len(matched) != 1 or (executable and "x" not in matched[0]["permissions"]):
            raise RepairError("native address is outside admitted operation mapping")
        return {
            "payload_sha256": self.sha256,
            "relative_address": record["relative_address"],
            "permissions": matched[0]["permissions"],
        }


# Strong source-time anchors, including immutable code objects. A later method
# monkeypatch or __code__ substitution cannot become the inspection baseline.
MAPPED_TYPE = MappedNativePayload
MAPPED_METHODS = tuple(
    (
        name,
        vars(MAPPED_TYPE)[name],
        vars(MAPPED_TYPE)[name].__code__,
        vars(MAPPED_TYPE)[name].__defaults__,
        vars(MAPPED_TYPE)[name].__kwdefaults__,
        vars(MAPPED_TYPE)[name].__closure__,
    )
    for name in ("__init__", "_stamp", "_mappings", "guard", "owners", "_owner")
)

MAPPED_NAMESPACE = tuple(vars(MAPPED_TYPE).items())

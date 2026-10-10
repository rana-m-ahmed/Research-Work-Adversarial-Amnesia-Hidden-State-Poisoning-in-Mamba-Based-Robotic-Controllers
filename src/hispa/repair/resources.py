"""Measured resource diagnostics; observations never imply capacity approval.

The governed supervisor calls sample at operational boundaries. Storage samples
are observed lower bounds, not proof of an unseen transient peak. Linux cgroup
memory.peak covers the whole cgroup, including children and prior operations.
"""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import shutil
import threading
import time

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.artifacts import private_root, write_once
from hispa.repair.journal import _flush_directory
from hispa.repair.protocol import RepairError, digest


def tree_usage(root):
    """Count all private files, refusing links/aliases and concurrent disappearance."""
    if root.is_symlink() or not root.is_dir():
        raise RepairError("resource root must be a real directory")
    total, largest, count = 0, 0, 0
    for path in root.rglob("*"):
        if path.is_symlink():
            raise RepairError("resource inventory contains a symlink")
        stat = path.stat()
        if path.is_file():
            if stat.st_nlink != 1:
                raise RepairError("resource inventory contains a hardlink")
            total += stat.st_size
            largest = max(largest, stat.st_size)
            count += 1
        elif not path.is_dir():
            raise RepairError("resource inventory contains a special entry")
    return {"file_bytes": total, "largest_file_bytes": largest, "file_count": count}


def linux_cgroup_memory():
    """Read kernel counters only; unsupported platforms cannot claim a RAM bound."""
    if os.name != "posix":
        return {"available": False, "reason": "Linux cgroup-v2 counter required"}
    lines = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
    candidates = [line[3:] for line in lines if line.startswith("0::")]
    if len(candidates) != 1:
        raise RepairError("unambiguous cgroup-v2 identity required")
    relative = Path(candidates[0].lstrip("/"))
    if ".." in relative.parts:
        raise RepairError("cgroup identity escapes mounted root")
    mounted = Path("/sys/fs/cgroup").resolve()
    root = (mounted / relative).resolve()
    if root != mounted and mounted not in root.parents:
        raise RepairError("cgroup counter escaped mounted root")
    values = {}
    for name in ("memory.current", "memory.peak", "memory.max"):
        raw = (root / name).read_text(encoding="ascii").strip()
        if raw == "max" and name == "memory.max":
            values[name] = None
        elif raw.isdigit():
            values[name] = int(raw)
        else:
            raise RepairError("invalid cgroup memory counter")
    return {"available": True, "cgroup": candidates[0], **values}


class ResourceRecorder:
    """Durable measurements bound to one exact source/runtime/profile.

    Missing RAM telemetry and interrupted sampling remain diagnostic failures;
    no capacity qualification or science approval is synthesized. Preserve this
    directory separately from the measured workspace.
    """

    def __init__(
        self,
        *,
        repository,
        workspace,
        output,
        binding,
        expected_binding_hash,
        limits=None,
        expected_limits_hash=None,
    ):
        if (
            type(binding) is not dict
            or set(binding)
            != {"source_commit", "runtime_hash", "profile_hash", "plan_hash"}
            or not all(
                digest(v, 40 if k == "source_commit" else 64)
                for k, v in binding.items()
            )
            or canonical_json_hash(binding) != expected_binding_hash
        ):
            raise RepairError("resource measurement binding differs")
        if limits is not None:
            if (
                type(limits) is not dict
                or set(limits)
                != {
                    "max_workspace_bytes",
                    "max_memory_peak_bytes",
                    "max_elapsed_seconds",
                    "min_free_bytes",
                }
                or any(type(v) is not int or v <= 0 for v in limits.values())
                or not digest(expected_limits_hash)
                or canonical_json_hash(limits) != expected_limits_hash
            ):
                raise RepairError("explicit exact resource ceilings required")
        elif expected_limits_hash is not None:
            raise RepairError("resource limits hash has no declared ceilings")
        self.limits = deepcopy(limits)
        self.limits_hash = expected_limits_hash
        self.binding = deepcopy(binding)
        self.binding_hash = expected_binding_hash
        self.workspace = private_root(Path(workspace), Path(repository))
        self.output = private_root(Path(output), Path(repository))
        if (
            self.output == self.workspace
            or self.workspace in self.output.parents
            or self.output in self.workspace.parents
            or self.output.exists()
        ):
            raise RepairError("fresh separate resource diagnostic directory required")
        self.output.mkdir(parents=True)
        self.owner = threading.current_thread()
        self.started = time.monotonic()
        self.count = 0
        self.poisoned = False
        write_once(
            self.output / "binding.json",
            {
                "schema_version": "hispa-repair-resource-measurement/v1",
                "binding": self.binding,
                "binding_hash": self.binding_hash,
                "limits": self.limits,
                "limits_hash": self.limits_hash,
                "capacity_qualified": False,
                "scientific_evidence": False,
                "successor_authorized": False,
            },
        )
        _flush_directory(self.output)

    def sample(self, phase, *, completed_steps):
        if (
            threading.current_thread() is not self.owner
            or self.poisoned
            or canonical_json_hash(self.binding) != self.binding_hash
            or (
                self.limits is not None
                and canonical_json_hash(self.limits) != self.limits_hash
            )
            or type(phase) is not str
            or phase
            not in {
                "before_motion",
                "after_motion",
                "closed_journal",
                "bundle_ready",
                "remote_verified",
                "public_receipt_verified",
                "after_release",
            }
            or type(completed_steps) is not int
            or not 0 <= completed_steps <= 400
        ):
            raise RepairError("resource measurement ownership or phase differs")
        try:
            value = {
                "schema_version": "hispa-repair-resource-sample/v1",
                "binding_hash": self.binding_hash,
                "sample_index": self.count,
                "phase": phase,
                "completed_steps": completed_steps,
                "elapsed_seconds": time.monotonic() - self.started,
                "workspace": tree_usage(self.workspace),
                "free_bytes": shutil.disk_usage(self.workspace).free,
                "memory": linux_cgroup_memory(),
                "storage_measurement_scope": "observed_at_boundary_only",
                "capacity_qualified": False,
                "scientific_evidence": False,
                "successor_authorized": False,
            }
            violations = []
            if self.limits is not None:
                if (
                    value["workspace"]["file_bytes"]
                    > self.limits["max_workspace_bytes"]
                ):
                    violations.append("workspace_bytes")
                if value["free_bytes"] < self.limits["min_free_bytes"]:
                    violations.append("free_bytes")
                if value["elapsed_seconds"] > self.limits["max_elapsed_seconds"]:
                    violations.append("elapsed_seconds")
                memory = value["memory"]
                if memory.get("available") is not True:
                    violations.append("memory_peak_unavailable")
                elif (
                    type(memory.get("memory.peak")) is not int
                    or memory["memory.peak"] < 0
                ):
                    violations.append("memory_peak_invalid")
                elif memory["memory.peak"] > self.limits["max_memory_peak_bytes"]:
                    violations.append("memory_peak_bytes")
            value["limits_hash"] = self.limits_hash
            value["limit_violations"] = violations
            write_once(self.output / f"sample-{self.count:06d}.json", value)
            _flush_directory(self.output)
            self.count += 1
            if violations:
                raise RepairError(
                    "resource ceiling exceeded; preserve boundary: "
                    + ",".join(violations)
                )
            return value
        except BaseException:
            self.poisoned = True
            raise

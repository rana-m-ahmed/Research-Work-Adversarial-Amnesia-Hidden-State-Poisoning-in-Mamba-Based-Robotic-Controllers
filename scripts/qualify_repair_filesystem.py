"""No-science Linux filesystem mechanics probe; preserves every fixture.

A successful probe is diagnostic evidence for independent review, never a
filesystem admission, sole-writer guarantee, power-loss proof or science gate.
Only newly created fixture files inside the explicit workspace may be unlinked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

CHILD = r"""
import fcntl, json, os, pathlib, sys
root = pathlib.Path(sys.argv[2])
if sys.argv[1] == 'lock':
    with (root / 'owner.lock').open('r+b') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('EXCLUDED')
        else:
            print('ACQUIRED')
elif sys.argv[1] == 'interrupt':
    def flush(path):
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try: os.fsync(fd)
        finally: os.close(fd)
    with (root / 'intent.json').open('xb') as stream:
        stream.write(b'{"diagnostic":true,"retry_authorized":false}')
        stream.flush()
        os.fsync(stream.fileno())
    flush(root)
    os.rename(root / 'original', root / 'quarantine')
    flush(root)
    fd = os.open(root / 'quarantine', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    os.unlink('first.bin', dir_fd=fd)
    os.fsync(fd)
    os.close(fd)
    os._exit(17)
else:
    raise RuntimeError('unknown fixture operation')
"""


def run(workspace):
    from hispa.repair.artifacts import write_once
    from hispa.repair.journal import _flush_directory, lock_file
    from hispa.repair.journal_release import _mount_type
    from hispa.repair.protocol import RepairError

    if sys.platform != "linux" or tuple(sys.version_info[:3]) != (3, 12, 13):
        raise RepairError("filesystem diagnostic requires pinned Linux Python 3.12.13")
    requested = Path(workspace)
    if any(p.is_symlink() for p in (requested, *requested.parents)):
        raise RepairError("diagnostic workspace cannot traverse symlinks")
    workspace = requested.resolve(strict=True)
    if workspace != Path("/kaggle/working"):
        raise RepairError("diagnostic requires the actual Kaggle working mount")
    filesystem = _mount_type(workspace)
    space = os.statvfs(workspace)
    if space.f_bavail * space.f_frsize < 1024 * 1024:
        raise RepairError("insufficient diagnostic scratch space")
    # Exclusive fresh name; existing directories are never reused or removed.
    out = workspace / ("hispa-filesystem-probe-" + uuid.uuid4().hex)
    out.mkdir()
    started = time.monotonic()
    print("DIAGNOSTIC_DIRECTORY=" + str(out), flush=True)
    checks, children = {}, []

    def child(mode, folder):
        result = subprocess.run(
            [sys.executable, "-I", "-c", CHILD, mode, str(folder)],
            capture_output=True, text=True, timeout=30,
        )
        record = {"operation": mode, "exit_code": result.returncode,
                  "stdout": result.stdout, "stderr": result.stderr}
        children.append(record)
        return result

    try:
        locks = out / "locks"
        locks.mkdir()
        (locks / "owner.lock").write_bytes(b"0")
        with (locks / "owner.lock").open("r+b") as held:
            lock_file(held)
            blocked = child("lock", locks)
            checks["cross_process_flock_excludes"] = (
                blocked.returncode == 0 and blocked.stdout.strip() == "EXCLUDED"
            )
        acquired = child("lock", locks)
        checks["lock_released_on_close"] = (
            acquired.returncode == 0 and acquired.stdout.strip() == "ACQUIRED"
        )
        atomic = out / "atomic"
        atomic.mkdir()
        original = atomic / "original"
        original.mkdir()
        payload = b"HiSPA diagnostic bytes; no scientific evidence."
        with (original / "payload.bin").open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        _flush_directory(original)
        identity = (original.stat().st_dev, original.stat().st_ino)
        renamed = atomic / "renamed"
        os.rename(original, renamed)
        _flush_directory(atomic)
        checks["same_mount_rename_identity"] = (
            not original.exists() and
            (renamed.stat().st_dev, renamed.stat().st_ino) == identity and
            (renamed / "payload.bin").read_bytes() == payload
        )
        checks["directory_fsync_returned_success"] = True
        interrupted = out / "interrupted"
        interrupted.mkdir()
        fixture = interrupted / "original"
        fixture.mkdir()
        for name in ("first.bin", "remaining.bin"):
            with (fixture / name).open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        _flush_directory(fixture)
        _flush_directory(interrupted)
        crashed = child("interrupt", interrupted)
        quarantine = interrupted / "quarantine"
        checks["interrupted_retirement_preserves_quarantine"] = (
            crashed.returncode == 17 and (interrupted / "intent.json").is_file() and
            not fixture.exists() and quarantine.is_dir() and
            not (quarantine / "first.bin").exists() and
            (quarantine / "remaining.bin").read_bytes() == payload
        )
        # Observe preserved interruption; no retry, unlink or cleanup is performed.
        checks["interrupted_intent_records_no_retry"] = (
            json.loads((interrupted / "intent.json").read_text())["retry_authorized"] is False
        )
        if not all(checks.values()):
            raise RepairError("filesystem mechanical check failed")
        decision, error = "FILESYSTEM_MECHANICS_DIAGNOSTIC_PASS", None
    except Exception as exc:
        decision, error = "FILESYSTEM_MECHANICS_DIAGNOSTIC_INVALID", type(exc).__name__ + ": " + str(exc)
    source = ROOT / "src/hispa/repair/journal_release.py"
    result = {
        "schema_version": "hispa-repair-filesystem-diagnostic/v1",
        "decision": decision, "error": error, "python": list(sys.version_info[:3]),
        "workspace": str(workspace), "filesystem_type": filesystem,
        "journal_release_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "diagnostic_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "child_source_sha256": hashlib.sha256(CHILD.encode()).hexdigest(),
        "checks": checks, "children": children, "elapsed_s": time.monotonic() - started,
        "free_bytes_before": space.f_bavail * space.f_frsize,
        "diagnostic_directory": str(out), "fixtures_preserved": True,
        "sole_writer_qualified": False, "power_loss_qualified": False,
        "remote_restore_verified": False, "filesystem_admission_granted": False,
        "scientific_evidence": False, "successor_authorized": False,
    }
    write_once(out / "result.json", result)
    _flush_directory(out)
    print("HISPA_RESULT_JSON=" + json.dumps(result, sort_keys=True), flush=True)
    return 0 if error is None else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, default=Path("/kaggle/working"))
    return run(parser.parse_args().workspace)


if __name__ == "__main__":
    raise SystemExit(main())

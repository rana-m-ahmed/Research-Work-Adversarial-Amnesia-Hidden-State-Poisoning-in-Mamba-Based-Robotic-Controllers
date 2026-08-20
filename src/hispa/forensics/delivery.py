"""Optional, disabled-by-default forensic-only Git delivery."""
from __future__ import annotations

import base64
import hashlib
import os
import re
import subprocess
from pathlib import Path

from hispa.forensics.firewall import FORENSIC_RELATIVE, ForensicError, audit_hash_ledger


def _git(root: Path, args: list[str], header: str | None = None) -> str:
    command = ["git"]
    if header:
        command += ["-c", f"http.extraHeader={header}"]
    result = subprocess.run(command + args, cwd=root, text=True, capture_output=True)
    if result.returncode:
        raise ForensicError((result.stderr or result.stdout).replace(header or "", "[REDACTED]")[-1500:])
    return result.stdout.strip()


def _git_bytes(root: Path, args: list[str]) -> bytes:
    result = subprocess.run(["git", *args], cwd=root, capture_output=True)
    if result.returncode:
        raise ForensicError((result.stderr or result.stdout).decode("utf-8", errors="replace").strip())
    return result.stdout


def _ledger_hashes(run_directory: Path) -> dict[str, str]:
    ledger = run_directory / "artifact_hashes.sha256"
    values: dict[str, str] = {}
    for line in ledger.read_text(encoding="utf-8").splitlines():
        digest, separator, relative = line.partition("  ")
        if separator != "  " or not re.fullmatch(r"[0-9a-f]{64}", digest) or not relative:
            raise ForensicError("forensic hash ledger is malformed")
        values[relative] = digest
    return values


def _assert_index_matches_ledger(root: Path, run_directory: Path) -> None:
    """Reject Git line-ending/filter transforms before a forensic commit exists."""
    relative_root = run_directory.relative_to(root).as_posix()
    for relative, expected in _ledger_hashes(run_directory).items():
        staged = _git_bytes(root, ["show", f":{relative_root}/{relative}"])
        actual = hashlib.sha256(staged).hexdigest()
        if actual != expected:
            raise ForensicError(
                "Git staging changed evidence bytes relative to the forensic ledger: " + relative
            )


def push_forensic_run(root: Path, run_directory: Path, *, repository_url: str, base_commit: str,
                      branch: str = "main", token_env: str = "GITHUB_TOKEN") -> str:
    if os.environ.get("ALLOW_FORENSIC_PUSH") != "1":
        raise ForensicError("forensic push is disabled; set ALLOW_FORENSIC_PUSH=1 explicitly")
    token = os.environ.get(token_env)
    if not token:
        raise ForensicError(f"{token_env} is required only for optional forensic delivery")
    root, run_directory = root.resolve(), run_directory.resolve(strict=True)
    expected_parent = (root / FORENSIC_RELATIVE).resolve()
    if run_directory.parent != expected_parent or not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z(?:-[a-z0-9-]+)?", run_directory.name):
        raise ForensicError("only one complete forensic run directory may be pushed")
    audit_hash_ledger(run_directory)
    files = [path for path in run_directory.rglob("*") if path.is_file()]
    for path in files:
        if path.suffix.lower() in {".h5", ".hdf5", ".pth", ".pt"}:
            raise ForensicError(f"large data or checkpoints cannot be committed: {path.name}")
        if path.stat().st_size > 50 * 1024 * 1024:
            raise ForensicError(f"forensic blob exceeds 50 MiB: {path.name}")
        data = path.read_bytes()
        if b"ghp_" in data or b"github_pat_" in data or b"GITHUB_TOKEN" in data:
            raise ForensicError(f"possible secret in forensic artifact: {path.name}")
    header = "AUTHORIZATION: basic " + base64.b64encode(f"x-access-token:{token}".encode()).decode()
    if _git(root, ["remote", "get-url", "origin"]).rstrip("/").removesuffix(".git") != repository_url.rstrip("/").removesuffix(".git"):
        raise ForensicError("origin does not match the configured repository")
    _git(root, ["fetch", "origin", branch], header)
    if _git(root, ["rev-parse", "HEAD"]) != base_commit or _git(root, ["rev-parse", f"origin/{branch}"]) != base_commit:
        raise ForensicError("local or remote source commit changed; refusing non-fast-forward forensic delivery")
    dirty = _git(root, ["status", "--porcelain", "--untracked-files=all"])
    allowed_prefix = run_directory.relative_to(root).as_posix() + "/"
    unrelated = [line for line in dirty.splitlines() if allowed_prefix not in line.replace("\\", "/")]
    if unrelated:
        raise ForensicError("unrelated working-tree changes prevent forensic delivery")
    relative = [path.relative_to(root).as_posix() for path in files]
    _git(root, ["config", "user.name", "HiSPA Forensic Bot"])
    _git(root, ["config", "user.email", "hispa-forensic-bot@users.noreply.github.com"])
    _git(root, ["add", "-f", "--", *relative])
    staged = _git(root, ["diff", "--cached", "--name-only"]).splitlines()
    if not staged or not set(staged).issubset(set(relative)):
        raise ForensicError("staged paths differ from the forensic allowlist")
    _assert_index_matches_ledger(root, run_directory)
    _git(root, ["commit", "-m", f"forensics(route-b): record collector diagnostics {run_directory.name}"])
    commit = _git(root, ["rev-parse", "HEAD"])
    _assert_index_matches_ledger(root, run_directory)
    _git(root, ["push", "origin", f"HEAD:{branch}"], header)
    _git(root, ["fetch", "origin", branch], header)
    if _git(root, ["rev-parse", f"origin/{branch}"]) != commit:
        raise ForensicError("remote forensic commit verification failed")
    return commit

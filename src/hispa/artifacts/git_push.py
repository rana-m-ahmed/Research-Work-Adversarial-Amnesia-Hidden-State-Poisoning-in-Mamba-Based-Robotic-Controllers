"""Credential-safe, allowlisted, fast-forward-only scientific evidence delivery."""
from __future__ import annotations

import base64
import os
import re
import subprocess
from pathlib import Path
from typing import Iterable


class EvidencePushError(RuntimeError):
    """Raised when evidence cannot be pushed without changing provenance."""


def _git(root: Path, arguments: list[str], *, header: str | None = None) -> str:
    command = ["git"]
    if header is not None:
        command += ["-c", f"http.extraHeader={header}"]
    result = subprocess.run(command + arguments, cwd=root, text=True, capture_output=True)
    if result.returncode:
        message = (result.stderr or result.stdout).replace(header or "", "[REDACTED]")
        raise EvidencePushError(message[-1500:].strip())
    return result.stdout.strip()


def _authorization_header(token: str) -> str:
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return f"AUTHORIZATION: basic {encoded}"


def validate_evidence_paths(root: Path, paths: Iterable[Path], maximum_blob_bytes: int) -> list[str]:
    relative: list[str] = []
    for path in paths:
        resolved = path.resolve(strict=True)
        try:
            item = resolved.relative_to(root.resolve()).as_posix()
        except ValueError as error:
            raise EvidencePushError("evidence path is outside the repository") from error
        if not re.fullmatch(r"artifacts/(phase1|phase2)/runs/[0-9]{8}T[0-9]{6}Z/[^/]+", item):
            raise EvidencePushError(f"path is outside the evidence allowlist: {item}")
        if resolved.suffix.lower() in {".h5", ".hdf5"} or resolved.stat().st_size > maximum_blob_bytes:
            raise EvidencePushError(f"forbidden HDF5 or oversized evidence blob: {item}")
        data = resolved.read_bytes()
        if b"ghp_" in data or b"github_pat_" in data or b"GITHUB_TOKEN=" in data:
            raise EvidencePushError(f"possible GitHub token in evidence: {item}")
        relative.append(item)
    if not relative:
        raise EvidencePushError("no evidence files were selected")
    return sorted(relative)


def push_evidence(root: Path, paths: Iterable[Path], *, repository_url: str, branch: str,
                  token_env: str, maximum_blob_bytes: int, base_commit: str, message: str) -> str:
    token = os.environ.get(token_env)
    if not token:
        raise EvidencePushError(f"{token_env} Kaggle Secret is required only for evidence push")
    header = _authorization_header(token)
    remote = _git(root, ["remote", "get-url", "origin"])
    if remote.rstrip("/").removesuffix(".git") != repository_url.rstrip("/").removesuffix(".git"):
        raise EvidencePushError("origin does not match the configured evidence repository")
    _git(root, ["fetch", "origin", branch], header=header)
    remote_commit = _git(root, ["rev-parse", f"origin/{branch}"])
    local_commit = _git(root, ["rev-parse", "HEAD"])
    if remote_commit != base_commit or local_commit != base_commit:
        raise EvidencePushError("remote main or local HEAD moved since the scientific run began")
    if _git(root, ["diff", "--cached", "--name-only"]):
        raise EvidencePushError("unrelated paths are already staged")
    relative = validate_evidence_paths(root, paths, maximum_blob_bytes)
    _git(root, ["config", "user.name", "HiSPA Evidence Bot"])
    _git(root, ["config", "user.email", "hispa-evidence-bot@users.noreply.github.com"])
    _git(root, ["add", "-f", "--"] + relative)
    staged = sorted(_git(root, ["diff", "--cached", "--name-only"]).splitlines())
    if not staged or not set(staged).issubset(relative):
        raise EvidencePushError("staged paths differ from the evidence allowlist")
    _git(root, ["commit", "-m", message])
    commit = _git(root, ["rev-parse", "HEAD"])
    _git(root, ["push", "origin", f"HEAD:{branch}"], header=header)
    _git(root, ["fetch", "origin", branch], header=header)
    if _git(root, ["rev-parse", f"origin/{branch}"]) != commit:
        raise EvidencePushError("remote commit verification failed")
    return commit

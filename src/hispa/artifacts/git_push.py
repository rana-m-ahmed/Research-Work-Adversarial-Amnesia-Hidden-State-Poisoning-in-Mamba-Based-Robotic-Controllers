"""Credential-safe, allowlisted, fast-forward-only scientific evidence delivery."""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Iterable


class EvidencePushError(RuntimeError):
    """Raised when evidence cannot be pushed without changing provenance."""


_PHASE_EVIDENCE_PATTERN = re.compile(r"artifacts/(phase1|phase2)/runs/[0-9]{8}T[0-9]{6}Z/[^/]+")
_REPILOT_EVIDENCE_PATTERN = re.compile(
    r"artifacts/(collector_qualification|route_b_collection|runtime_canary|route_b_parity|route_b_reference|route_b_g0)/[0-9]{8}T[0-9]{6}Z/[^/]+"
)
_REPILOT_RUN_PATTERN = re.compile(
    r"artifacts/(collector_qualification|route_b_collection|runtime_canary|route_b_parity|route_b_reference|route_b_g0)/[0-9]{8}T[0-9]{6}Z"
)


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
        if not any(pattern.fullmatch(item) for pattern in (_PHASE_EVIDENCE_PATTERN, _REPILOT_EVIDENCE_PATTERN)):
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
    if _git(root, ["status", "--porcelain", "--untracked-files=all"]):
        raise EvidencePushError("working tree is not clean before evidence delivery")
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


def push_repilot_run(
    root: Path,
    run_directory: Path,
    *,
    repository_url: str,
    branch: str,
    token_env: str,
    maximum_blob_bytes: int,
    message: str,
) -> str:
    """Deliver one complete Route B re-pilot run without staging anything else."""
    from hispa.artifacts.repilot import audit_hash_ledger

    resolved_root = root.resolve()
    resolved_run = run_directory.resolve(strict=True)
    try:
        relative_run = resolved_run.relative_to(resolved_root).as_posix()
    except ValueError as error:
        raise EvidencePushError("re-pilot run is outside the repository") from error
    if _REPILOT_RUN_PATTERN.fullmatch(relative_run) is None:
        raise EvidencePushError(f"run is outside the Route B evidence allowlist: {relative_run}")
    audit_hash_ledger(resolved_run)
    files = sorted(path for path in resolved_run.iterdir() if path.is_file())
    provenance_commits: set[str] = set()
    for path in files:
        if path.suffix != ".json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        provenance = payload.get("provenance")
        if provenance is None:
            continue
        if provenance.get("scientific_evidence") is not True or provenance.get("working_tree_clean") is not True:
            raise EvidencePushError(f"run contains non-scientific or dirty provenance: {path.name}")
        commit = provenance.get("repository_commit")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise EvidencePushError(f"run has no valid base commit: {path.name}")
        provenance_commits.add(commit)
    if len(provenance_commits) != 1:
        raise EvidencePushError("re-pilot run lacks one consistent scientific base commit")
    return push_evidence(
        resolved_root,
        files,
        repository_url=repository_url,
        branch=branch,
        token_env=token_env,
        maximum_blob_bytes=maximum_blob_bytes,
        base_commit=provenance_commits.pop(),
        message=message,
    )

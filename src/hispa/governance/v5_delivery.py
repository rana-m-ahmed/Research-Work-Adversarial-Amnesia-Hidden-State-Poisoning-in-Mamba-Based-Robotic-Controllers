"""Credential-safe, fast-forward-only delivery for prospective V5 evidence."""

from __future__ import annotations

import base64
import os
import subprocess
from pathlib import Path
from typing import Iterable

from hispa.governance.v5_protocol import (
    AUTHORIZATION_RELATIVE,
    EXECUTION_ATTESTATION_RELATIVE,
    PROTOCOL_LOCK_AUDIT_RELATIVE,
    RUNTIME_MANIFEST_RELATIVE,
    V5ProtocolError,
    validate_runtime_manifest,
    validate_execution_attestation,
    validate_v5_authorization,
)
from hispa.artifacts.v5 import V5_EVIDENCE_RELATIVE, audit_v5_run
from hispa.artifacts.v5_custody import custody_receipt_path, kaggle_dataset_receipt_path, validate_public_custody_receipt
from hispa.governance.v5_release import (
    RELEASE_CERTIFICATION_ATTESTATION_RELATIVE,
    validate_release_certification_attestation,
)


REPOSITORY_URL = (
    "https://github.com/rana-m-ahmed/"
    "Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git"
)
_STAGES = {
    "runtime-capture": (
        frozenset({RUNTIME_MANIFEST_RELATIVE.as_posix()}),
        "governance(v5): capture prospective runtime",
    ),
    "protocol-lock": (
        frozenset(
            {PROTOCOL_LOCK_AUDIT_RELATIVE.as_posix(), AUTHORIZATION_RELATIVE.as_posix()}
        ),
        "governance(v5): lock prospective collector protocol",
    ),
    "execution-runtime-amendment": (
        frozenset({EXECUTION_ATTESTATION_RELATIVE.as_posix()}),
        "governance(v5): approve execution runtime attestation",
    ),
    "release-certification-amendment": (
        frozenset({RELEASE_CERTIFICATION_ATTESTATION_RELATIVE.as_posix()}),
        "governance(v5): approve release certification",
    ),
    "authorize-collector-training": (
        frozenset({AUTHORIZATION_RELATIVE.as_posix()}),
        "governance(v5): authorize prospective collector training",
    ),
    "authorize-collector-qualification": (
        frozenset({AUTHORIZATION_RELATIVE.as_posix()}),
        "governance(v5): authorize prospective collector qualification",
    ),
    "authorize-collection": (
        frozenset({AUTHORIZATION_RELATIVE.as_posix()}),
        "governance(v5): authorize same-runtime collection",
    ),
    "authorize-phase1": (
        frozenset({AUTHORIZATION_RELATIVE.as_posix()}),
        "governance(v5): authorize prospective Phase 1",
    ),
    "authorize-parity": (
        frozenset({AUTHORIZATION_RELATIVE.as_posix()}),
        "governance(v5): authorize prospective parity",
    ),
    "authorize-reference": (
        frozenset({AUTHORIZATION_RELATIVE.as_posix()}),
        "governance(v5): authorize prospective reference qualification",
    ),
    "authorize-g0": (
        frozenset({AUTHORIZATION_RELATIVE.as_posix()}),
        "governance(v5): authorize G0 and G1",
    ),
    "authorize-mamba-training": (
        frozenset({AUTHORIZATION_RELATIVE.as_posix()}),
        "governance(v5): authorize clean Mamba training",
    ),
    "authorize-history": (
        frozenset({AUTHORIZATION_RELATIVE.as_posix()}),
        "governance(v5): authorize causal history analysis",
    ),
    "authorize-attack-validation": (
        frozenset({AUTHORIZATION_RELATIVE.as_posix()}),
        "governance(v5): authorize validation-only mechanism attacks",
    ),
}

_AUTHORIZATION_STAGE_FIELDS = {
    "authorize-collector-training": "collector_training_authorized",
    "authorize-collector-qualification": "collector_qualification_authorized",
    "authorize-collection": "collection_authorized",
    "authorize-phase1": "phase1_authorized",
    "authorize-parity": "parity_authorized",
    "authorize-reference": "reference_authorized",
    "authorize-g0": "g0_authorized",
    "authorize-mamba-training": "training_authorized",
    "authorize-history": "history_authorized",
    "authorize-attack-validation": "attack_validation_authorized",
}

_EVIDENCE_MESSAGES = {
    "collector_training": "evidence(v5): record prospective collector training",
    "collector_qualification": "evidence(v5): record prospective collector qualification",
    "collection": "evidence(v5): record same-runtime dataset collection",
    "phase1": "evidence(v5): record prospective Phase 1",
    "parity": "evidence(v5): record prospective transition parity",
    "reference": "evidence(v5): record prospective reference qualification",
    "g0": "evidence(v5): finalize prospective G0",
    "g1": "evidence(v5): record Mamba fidelity",
    "g2": "evidence(v5): record clean Mamba competence",
    "g3": "evidence(v5): record causal history eligibility",
    "g4": "evidence(v5): record validation-only adversarial-amnesia test",
}

_CUSTODY_MESSAGES = {
    "collector_training": "custody(v5): record prospective collector training",
    "collector_qualification": "custody(v5): record prospective collector qualification",
    "collection": "custody(v5): record same-runtime dataset collection",
    "phase1": "custody(v5): record prospective Phase 1",
    "parity": "custody(v5): record prospective transition parity",
    "reference": "custody(v5): record prospective reference qualification",
    "g0": "custody(v5): record prospective G0",
    "g1": "custody(v5): record Mamba fidelity",
    "g2": "custody(v5): record clean Mamba competence",
    "g3": "custody(v5): record causal history eligibility",
    "g4": "custody(v5): record validation-only adversarial-amnesia test",
}


def supported_evidence_stages() -> frozenset[str]:
    return frozenset(_EVIDENCE_MESSAGES)


def supported_custody_stages() -> frozenset[str]:
    return frozenset(_CUSTODY_MESSAGES)


def _git(root: Path, arguments: list[str], *, header: str | None = None) -> str:
    command = ["git"]
    if header is not None:
        command += ["-c", "credential.helper=", "-c", "http.extraHeader=",
                    "-c", f"http.https://github.com/.extraHeader={header}"]
    env = os.environ.copy()
    env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never")
    for name in tuple(env):
        if name.startswith("GIT_TRACE") or name == "GIT_CURL_VERBOSE":
            env.pop(name, None)
    try:
        result = subprocess.run(
            command + arguments, cwd=root, text=True, capture_output=True,
            env=env, timeout=300,
        )
    except subprocess.TimeoutExpired:
        raise V5ProtocolError("Git delivery timed out; preserve evidence and use delivery recovery.") from None
    if result.returncode:
        message = result.stderr or result.stdout
        if header:
            message = message.replace(header, "[REDACTED]")
            encoded = header.rsplit(" ", 1)[-1]
            message = message.replace(encoded, "[REDACTED]")
            raw_token = base64.b64decode(encoded).decode().partition(":")[2]
            if raw_token:
                message = message.replace(raw_token, "[REDACTED]")
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            message = message.replace(token, "[REDACTED]")
        raise V5ProtocolError(message[-1500:].strip())
    # Porcelain status encodes its first status column as leading whitespace; never strip it.
    return result.stdout.rstrip()


def _authorization_header(token: str) -> str:
    token = token.strip()
    if not token or any(character.isspace() for character in token):
        raise V5ProtocolError("GITHUB_TOKEN must contain only a nonempty token value.")
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return f"AUTHORIZATION: basic {encoded}"


def _dirty_paths(status: str) -> set[str]:
    paths: set[str] = set()
    for line in status.splitlines():
        if len(line) < 4:
            raise V5ProtocolError("Git working-tree status is malformed")
        item = line[3:].replace("\\", "/")
        if " -> " in item:
            raise V5ProtocolError(
                "renamed paths are prohibited in v5 governance delivery"
            )
        paths.add(item)
    return paths


def _validate_files(root: Path, relative_paths: Iterable[str]) -> None:
    resolved_root = root.resolve()
    for relative in relative_paths:
        if (root / relative).is_symlink():
            raise V5ProtocolError("symlink cannot enter V5 delivery")
        path = (root / relative).resolve(strict=True)
        try:
            path.relative_to(resolved_root)
        except ValueError as error:
            raise V5ProtocolError(
                "v5 governance file escapes the repository"
            ) from error
        if (
            not path.is_file()
            or path.is_symlink()
            or path.stat().st_size > 50 * 1024 * 1024
        ):
            raise V5ProtocolError(
                f"v5 governance file is not a regular small artifact: {relative}"
            )
        if path.suffix.lower() in {".h5", ".hdf5", ".pt", ".pth", ".ckpt", ".zip", ".npy", ".npz", ".pkl", ".pickle", ".safetensors", ".onnx", ".tar"} or path.name.lower().endswith(".tar.gz"):
            raise V5ProtocolError(
                f"private data or checkpoints cannot enter v5 governance: {relative}"
            )
        contents = path.read_bytes()
        secret_markers = (
            b"ghp_",
            b"github_pat_",
            b"GITHUB_TOKEN",
            b"KAGGLE_API_TOKEN",
            b"KAGGLE_KEY",
            b"Authorization:",
            b"Bearer ",
            b"X-Kaggle-Authorization",
        )
        live_secrets = tuple(
            value.encode("utf-8")
            for key in ("GITHUB_TOKEN", "KAGGLE_API_TOKEN", "KAGGLE_KEY")
            if (value := os.environ.get(key))
        )
        if any(marker in contents for marker in secret_markers) or any(
            secret in contents for secret in live_secrets
        ):
            raise V5ProtocolError(
                f"possible credential in v5 governance artifact: {relative}"
            )


def push_v5_governance(
    root: Path,
    *,
    stage: str,
    base_commit: str,
    branch: str = "main",
    token_env: str = "GITHUB_TOKEN",
    repository_url: str = REPOSITORY_URL,
) -> str:
    """Commit and fast-forward one exact v5 governance allowlist."""
    if stage not in _STAGES:
        raise V5ProtocolError("unknown v5 governance delivery stage")
    if branch != "main":
        raise V5ProtocolError("v5 governance delivery is restricted to main")
    allowed, message = _STAGES[stage]
    token = os.environ.get(token_env)
    if not token:
        raise V5ProtocolError(
            f"{token_env} is required only during v5 governance delivery"
        )
    root = root.resolve()
    _validate_files(root, allowed)
    if stage == "runtime-capture":
        validate_runtime_manifest(root / RUNTIME_MANIFEST_RELATIVE)
    elif stage == "execution-runtime-amendment":
        validate_execution_attestation(root)
    elif stage == "release-certification-amendment":
        validate_release_certification_attestation(root, require_committed=False)
    elif stage == "protocol-lock":
        state = validate_v5_authorization(root)
        if (
            state.get("protocol_locked") is not True
            or state.get("collector_training_authorized") is not False
            or state.get("collection_authorized") is not False
            or state.get("test_access_authorized") is not False
        ):
            raise V5ProtocolError(
                "protocol-lock delivery contains an invalid authorization state"
            )
    else:
        state = validate_v5_authorization(root)
        expected_field = _AUTHORIZATION_STAGE_FIELDS[stage]
        if (
            state.get(expected_field) is not True
            or state.get("test_access_authorized") is not False
        ):
            raise V5ProtocolError(
                f"{stage} delivery contains an invalid authorization state"
            )

    header = _authorization_header(token)
    remote = _git(root, ["remote", "get-url", "origin"])
    if remote.rstrip("/").removesuffix(".git") != repository_url.rstrip(
        "/"
    ).removesuffix(".git"):
        raise V5ProtocolError(
            "origin does not match the fixed v5 governance repository"
        )
    _git(root, ["fetch", "origin", branch], header=header)
    if (
        _git(root, ["rev-parse", "HEAD"]) != base_commit
        or _git(root, ["rev-parse", f"origin/{branch}"]) != base_commit
    ):
        raise V5ProtocolError(
            "local or remote main moved; refusing non-fast-forward governance delivery"
        )
    if _git(root, ["diff", "--cached", "--name-only"]):
        raise V5ProtocolError("unrelated staged paths prevent v5 governance delivery")
    dirty = _dirty_paths(
        _git(root, ["status", "--porcelain=v1", "--untracked-files=all"])
    )
    if dirty != set(allowed):
        raise V5ProtocolError(
            f"working-tree paths differ from the {stage} allowlist: "
            f"expected={sorted(allowed)}, actual={sorted(dirty)}"
        )
    _git(root, ["config", "--local", "user.name", "HiSPA Governance Bot"])
    _git(
        root,
        [
            "config",
            "--local",
            "user.email",
            "hispa-governance-bot@users.noreply.github.com",
        ],
    )
    _git(root, ["add", "--", *sorted(allowed)])
    staged = set(_git(root, ["diff", "--cached", "--name-only"]).splitlines())
    if staged != set(allowed):
        raise V5ProtocolError(
            "staged paths differ from the exact v5 governance allowlist"
        )
    _git(root, ["commit", "-m", message])
    commit = _git(root, ["rev-parse", "HEAD"])
    _git(root, ["push", "origin", f"HEAD:{branch}"], header=header)
    _git(root, ["fetch", "origin", branch], header=header)
    if _git(root, ["rev-parse", f"origin/{branch}"]) != commit:
        raise V5ProtocolError("remote v5 governance commit verification failed")
    if _git(root, ["status", "--porcelain=v1", "--untracked-files=all"]):
        raise V5ProtocolError("v5 governance delivery did not leave a clean repository")
    if stage == "release-certification-amendment":
        validate_release_certification_attestation(root, require_committed=True)
    return commit


def _recover_evidence_commit(root: Path, *, base_commit: str, allowed: set[str],
                             message: str, header: str) -> str | None:
    """Recover a single exact local evidence commit, including lost push ACK."""
    head = _git(root, ["rev-parse", "HEAD"])
    remote = _git(root, ["rev-parse", "origin/main"])
    if head == base_commit:
        if remote != base_commit:
            raise V5ProtocolError("DELIVERY_PENDING: remote main advanced before evidence commit")
        return None
    parents = _git(root, ["rev-list", "--parents", "-n", "1", head]).split()
    changed = set(_git(root, ["diff-tree", "--no-commit-id", "--name-only", "-r", head]).splitlines())
    if parents != [head, base_commit] or changed != allowed or _git(root, ["log", "-1", "--format=%B", head]) != message:
        raise V5ProtocolError("DELIVERY_PENDING: HEAD is not the exact single evidence commit on the recorded base")
    if _git(root, ["status", "--porcelain=v1", "--untracked-files=all"]):
        raise V5ProtocolError("DELIVERY_PENDING: saved evidence commit has subsequent local changes")
    # The parent/path/message checks identify the saved commit; audit_v5_run has
    # independently revalidated its current artifact bytes before this function.
    accepted = subprocess.run(["git", "merge-base", "--is-ancestor", head, remote], cwd=root, capture_output=True)
    if accepted.returncode == 0:
        return head
    if remote != base_commit:
        raise V5ProtocolError("DELIVERY_PENDING: remote main advanced; saved evidence commit cannot be pushed")
    _git(root, ["push", "origin", "HEAD:main"], header=header)
    _git(root, ["fetch", "origin", "main"], header=header)
    if _git(root, ["rev-parse", "origin/main"]) != head:
        raise V5ProtocolError("DELIVERY_PENDING: remote evidence acknowledgement not verified")
    return head


def push_v5_evidence(
    root: Path,
    *,
    stage: str,
    run_directory: Path,
    base_commit: str,
    branch: str = "main",
    token_env: str = "GITHUB_TOKEN",
    repository_url: str = REPOSITORY_URL,
) -> str:
    """Commit exactly one audited public run, never its private inputs or outputs."""
    if stage not in _EVIDENCE_MESSAGES:
        raise V5ProtocolError("unknown V5 evidence delivery stage")
    if branch != "main":
        raise V5ProtocolError("V5 evidence delivery is restricted to main")
    root = root.resolve()
    if _git(root, ["symbolic-ref", "--short", "HEAD"]) != "main":
        raise V5ProtocolError("V5 evidence delivery requires checked-out main")
    run_directory = run_directory.resolve()
    manifest = audit_v5_run(root, run_directory, expected_stage=stage)
    if manifest.get("repository_commit") != base_commit:
        raise V5ProtocolError("evidence base commit differs from the recorded execution commit")
    if manifest.get("decision") not in {"PASS", "FAIL", "INVALID"}:
        raise V5ProtocolError("V5 evidence run has no terminal decision")
    expected_parent = (root / V5_EVIDENCE_RELATIVE / stage / "runs").resolve()
    if run_directory.parent != expected_parent:
        raise V5ProtocolError("V5 evidence directory is outside its exact stage tree")
    allowed = {
        path.relative_to(root).as_posix()
        for path in run_directory.rglob("*")
        if path.is_file()
    }
    if not allowed:
        raise V5ProtocolError("V5 evidence run is empty")
    _validate_files(root, allowed)
    token = os.environ.get(token_env)
    if not token:
        raise V5ProtocolError(
            f"{token_env} is required only during V5 evidence delivery"
        )
    header = _authorization_header(token)
    remote = _git(root, ["remote", "get-url", "origin"])
    if remote.rstrip("/").removesuffix(".git") != repository_url.rstrip(
        "/"
    ).removesuffix(".git"):
        raise V5ProtocolError("origin does not match the fixed V5 repository")
    _git(root, ["fetch", "origin", branch], header=header)
    message = f"{_EVIDENCE_MESSAGES[stage]} {run_directory.name} {manifest['decision']}"
    recovered = _recover_evidence_commit(root, base_commit=base_commit, allowed=allowed,
                                         message=message, header=header)
    if recovered is not None:
        return recovered
    if set(_git(root, ["diff", "--cached", "--name-only"]).splitlines()) - allowed:
        raise V5ProtocolError("unrelated staged paths prevent V5 evidence delivery")
    dirty = _dirty_paths(
        _git(root, ["status", "--porcelain=v1", "--untracked-files=all"])
    )
    if dirty - allowed:
        raise V5ProtocolError(
            f"working-tree paths differ from the {stage} evidence allowlist: "
            f"expected={sorted(allowed)}, actual={sorted(dirty)}"
        )
    for relative in allowed:
        exists = subprocess.run(["git", "cat-file", "-e", f"{base_commit}:{relative}"], cwd=root, capture_output=True)
        if exists.returncode == 0:
            raise V5ProtocolError("refusing to overwrite previously committed evidence")
    _git(root, ["config", "--local", "user.name", "HiSPA Evidence Bot"])
    _git(
        root,
        [
            "config",
            "--local",
            "user.email",
            "hispa-evidence-bot@users.noreply.github.com",
        ],
    )
    _git(root, ["add", "-f", "--", *sorted(allowed)])
    staged = set(_git(root, ["diff", "--cached", "--name-only"]).splitlines())
    if staged != allowed:
        raise V5ProtocolError(
            "staged paths differ from the exact V5 evidence allowlist"
        )
    _git(root, ["commit", "-m", message])
    commit = _git(root, ["rev-parse", "HEAD"])
    _git(root, ["push", "origin", f"HEAD:{branch}"], header=header)
    _git(root, ["fetch", "origin", branch], header=header)
    if _git(root, ["rev-parse", f"origin/{branch}"]) != commit:
        raise V5ProtocolError("remote V5 evidence commit verification failed")
    if _git(root, ["status", "--porcelain=v1", "--untracked-files=all"]):
        raise V5ProtocolError("V5 evidence delivery did not leave a clean repository")
    return commit



def _recover_custody_commit(
    root: Path,
    *,
    base_commit: str,
    allowed: set[str],
    message: str,
    header: str,
) -> str | None:
    """Recover an exact local custody commit, including a lost push acknowledgement."""
    head = _git(root, ["rev-parse", "HEAD"])
    remote = _git(root, ["rev-parse", "origin/main"])
    if head == base_commit:
        if remote != base_commit:
            raise V5ProtocolError(
                "DELIVERY_PENDING: remote main advanced before custody commit"
            )
        return None
    parents = _git(root, ["rev-list", "--parents", "-n", "1", head]).split()
    changed = set(
        _git(
            root,
            ["diff-tree", "--no-commit-id", "--name-only", "-r", head],
        ).splitlines()
    )
    if (
        parents != [head, base_commit]
        or changed != allowed
        or _git(root, ["log", "-1", "--format=%B", head]) != message
    ):
        raise V5ProtocolError(
            "DELIVERY_PENDING: HEAD is not the exact single custody commit on the recorded base"
        )
    if _git(root, ["status", "--porcelain=v1", "--untracked-files=all"]):
        raise V5ProtocolError(
            "DELIVERY_PENDING: saved custody commit has subsequent local changes"
        )
    accepted = subprocess.run(
        ["git", "merge-base", "--is-ancestor", head, remote],
        cwd=root,
        capture_output=True,
    )
    if accepted.returncode == 0:
        return head
    if remote != base_commit:
        raise V5ProtocolError(
            "DELIVERY_PENDING: remote main advanced; saved custody commit cannot be pushed"
        )
    _git(root, ["push", "origin", "HEAD:main"], header=header)
    _git(root, ["fetch", "origin", "main"], header=header)
    if _git(root, ["rev-parse", "origin/main"]) != head:
        raise V5ProtocolError(
            "DELIVERY_PENDING: remote custody acknowledgement not verified"
        )
    return head


def push_v5_custody(
    root: Path,
    *,
    stage: str,
    run_id: str,
    decision_sha256: str,
    base_commit: str,
    branch: str = "main",
    token_env: str = "GITHUB_TOKEN",
    repository_url: str = REPOSITORY_URL,
) -> str:
    """Commit one public, fresh-clone-audited private-custody receipt."""
    if stage not in _CUSTODY_MESSAGES or branch != "main":
        raise V5ProtocolError("unknown custody stage or non-main delivery")
    root = root.resolve()
    receipt = custody_receipt_path(root, stage, run_id)
    validate_public_custody_receipt(
        root, stage=stage, run_id=run_id, decision_sha256=decision_sha256
    )
    kaggle_receipt = kaggle_dataset_receipt_path(root, stage, run_id)
    allowed = {
        receipt.relative_to(root).as_posix(),
        kaggle_receipt.relative_to(root).as_posix(),
    }
    _validate_files(root, allowed)
    token = os.environ.get(token_env)
    if not token:
        raise V5ProtocolError(f"{token_env} is required only during V5 custody delivery")
    header = _authorization_header(token)
    remote = _git(root, ["remote", "get-url", "origin"])
    if remote.rstrip("/").removesuffix(".git") != repository_url.rstrip("/").removesuffix(".git"):
        raise V5ProtocolError("origin does not match the fixed V5 repository")
    _git(root, ["fetch", "origin", branch], header=header)
    message = f"{_CUSTODY_MESSAGES[stage]} {run_id}"
    recovered = _recover_custody_commit(
        root,
        base_commit=base_commit,
        allowed=allowed,
        message=message,
        header=header,
    )
    if recovered is not None:
        return recovered
    if _git(root, ["diff", "--cached", "--name-only"]):
        raise V5ProtocolError("unrelated staged paths prevent V5 custody delivery")
    dirty = _dirty_paths(_git(root, ["status", "--porcelain=v1", "--untracked-files=all"]))
    if dirty != allowed:
        raise V5ProtocolError(
            f"working-tree paths differ from the {stage} custody allowlist: expected={sorted(allowed)}, actual={sorted(dirty)}"
        )
    _git(root, ["config", "--local", "user.name", "HiSPA Custody Bot"])
    _git(root, ["config", "--local", "user.email", "hispa-custody-bot@users.noreply.github.com"])
    _git(root, ["add", "--", *sorted(allowed)])
    if set(_git(root, ["diff", "--cached", "--name-only"]).splitlines()) != allowed:
        raise V5ProtocolError("staged paths differ from the exact V5 custody allowlist")
    _git(root, ["commit", "-m", message])
    commit = _git(root, ["rev-parse", "HEAD"])
    _git(root, ["push", "origin", f"HEAD:{branch}"], header=header)
    _git(root, ["fetch", "origin", branch], header=header)
    if _git(root, ["rev-parse", f"origin/{branch}"]) != commit:
        raise V5ProtocolError("remote V5 custody commit verification failed")
    if _git(root, ["status", "--porcelain=v1", "--untracked-files=all"]):
        raise V5ProtocolError("V5 custody delivery did not leave a clean repository")
    return commit

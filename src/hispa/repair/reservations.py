"""Remote main reservations. Mechanics only; never grants stage approval."""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from hispa.artifacts.records import canonical_json_hash
from hispa.repair.protocol import RepairError, digest

FIELDS = {
    "study_id",
    "run_id",
    "session_hash",
    "protocol_hash",
    "source_commit",
    "runtime_hash",
    "bank_hash",
    "checkpoint_hash",
    "role",
    "approval_hash",
    "prerequisite_custody_hash",
}


def reservation_path(identity: dict) -> str:
    if type(identity) is not dict or set(identity) != FIELDS:
        raise RepairError("reservation identity contract differs")
    for name in ("study_id", "run_id"):
        if (
            not isinstance(identity[name], str)
            or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", identity[name]) is None
        ):
            raise RepairError("unsafe reservation identifier")
    for name in FIELDS - {"study_id", "run_id", "role"}:
        if not digest(identity[name], 40 if name == "source_commit" else 64):
            raise RepairError("reservation digest differs")
    if identity["role"] not in {
        "development",
        "stress",
        "confirmation",
        "qualification",
    }:
        raise RepairError("unsupported reserved evaluation role")
    # Sealed banks are consumed once, independent of checkpoint/run/session.
    key = {k: identity[k] for k in ("study_id", "role", "bank_hash")}
    if identity["role"] in {"development", "stress"}:
        key["checkpoint_hash"] = identity["checkpoint_hash"]
    return f"governance/repair/{identity['study_id']}/claims/{canonical_json_hash(key)}.json"


class RemoteReservations:
    """Use one authoritative origin/main; reserve before opening private inputs.

    network_git must authenticate and redact credentials. It accepts argument
    lists, returns stdout, and raises on failure. No private callback is accepted.
    Interrupted/failed pushes are uncertain and require recover() with the SAME
    identity. Recovery only verifies remote bytes; it never authorizes execution.
    """

    def __init__(self, root: Path, network_git: Callable[[list[str]], str]):
        self.root = root.resolve()
        self.network_git = network_git

    def _git(
        self, *args: str, raw: bytes | None = None, env: dict | None = None
    ) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=self.root,
            input=raw,
            capture_output=True,
            env=env,
            timeout=60,
        )
        if result.returncode:
            raise RepairError("local reservation Git operation failed")
        return result.stdout.decode("utf-8").rstrip()

    def _head(self) -> str:
        self.network_git(["fetch", "--no-tags", "origin", "refs/heads/main"])
        head = self._git("rev-parse", "FETCH_HEAD")
        if not digest(head, 40):
            raise RepairError("remote main identity is invalid")
        return head

    def _read(self, head: str, path: str) -> bytes | None:
        result = subprocess.run(
            # Read a blob directly: `show` first probes the revision:path as a
            # filesystem name, which can exceed Windows MAX_PATH even when the
            # tracked filename itself fits. Keep raw bytes and file validation.
            ["git", "cat-file", "blob", f"{head}:{path}"],
            cwd=self.root,
            capture_output=True,
            timeout=60,
        )
        if result.returncode:
            # Missing path is distinct from malformed tree/object or directory.
            entries = self._git("ls-tree", head, "--", path)
            if entries:
                raise RepairError("remote reservation is not a readable file")
            return None
        return result.stdout

    @staticmethod
    def _bytes(identity: dict) -> bytes:
        return (
            json.dumps(
                {
                    "schema_version": "hispa-repair-remote-reservation/v1",
                    "identity": identity,
                    "scientific_evidence": False,
                    "successor_authorized": False,
                },
                sort_keys=True,
                indent=2,
                allow_nan=False,
            )
            + "\n"
        ).encode()

    def recover(self, identity: dict) -> dict:
        if type(identity) is not dict:
            raise RepairError("reservation identity must be a plain dictionary")
        identity = identity.copy()
        path = reservation_path(identity)
        head = self._head()
        found = self._read(head, path)
        if found != self._bytes(identity):
            raise RepairError(
                "remote claim missing or owned by another identity; preserve local diagnostics"
            )
        return {
            "decision": "RESERVATION_REMOTE_VERIFIED",
            "remote_head": head,
            "path": path,
            "claim_hash": canonical_json_hash(json.loads(found)),
            "execution_authorized": False,
            "successor_authorized": False,
        }

    def reserve(self, identity: dict, *, expected_head: str) -> dict:
        if type(identity) is not dict:
            raise RepairError("reservation identity must be a plain dictionary")
        identity = identity.copy()
        path = reservation_path(identity)
        if self._git("rev-parse", "--is-shallow-repository") != "false":
            raise RepairError(
                "complete remote history required for permanent bank consumption"
            )
        if not digest(expected_head, 40):
            raise RepairError("expected remote head required")
        if self._git("symbolic-ref", "--short", "HEAD") != "main" or self._git(
            "status", "--porcelain"
        ):
            raise RepairError("reservation requires clean main")
        head = self._head()
        if head != expected_head or self._git("rev-parse", "HEAD") != head:
            raise RepairError(
                "remote main moved; repeat authenticated preflight before reservation"
            )
        if self._read(head, path) is not None or self._git(
            "log", "--full-history", "-1", "--format=%H", head, "--", path
        ):
            raise RepairError("evaluation already reserved; no retry or private access")
        if (
            self._git("merge-base", identity["source_commit"], head)
            != identity["source_commit"]
        ):
            raise RepairError("execution source is not an ancestor of remote main")
        # Build an allowlisted commit without changing the operator's index/tree.
        with tempfile.TemporaryDirectory(prefix="hispa-reservation-") as temp:
            env = os.environ.copy()
            env["GIT_INDEX_FILE"] = str(Path(temp) / "index")
            self._git("read-tree", head, env=env)
            blob = self._git("hash-object", "-w", "--stdin", raw=self._bytes(identity))
            self._git(
                "update-index", "--add", "--cacheinfo", "100644", blob, path, env=env
            )
            tree = self._git("write-tree", env=env)
            message = b"Reserve repair evaluation before private input access\n\nCo-Authored-By: Codex <codex@openai.com>\n"
            commit = self._git("commit-tree", tree, "-p", head, raw=message)
        try:
            self.network_git(["push", "origin", f"{commit}:refs/heads/main"])
        except Exception:
            raise RepairError(
                "reservation push uncertain; no private access; use read-only recovery with exact identity"
            ) from None
        receipt = self.recover(identity)
        # Remote concurrency can append governance after our successful push.
        # Updating the local checkout is left to authenticated stage preflight.
        receipt["reservation_commit"] = commit
        return receipt

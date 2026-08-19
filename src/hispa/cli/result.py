"""Unambiguous machine-result framing for noisy scientific command output."""
from __future__ import annotations

import json
from typing import Any, Mapping


RESULT_PREFIX = "HISPA_RESULT_JSON="


class CLIResultError(RuntimeError):
    """Raised when command output has no unique machine-readable result."""


def emit_cli_result(result: Mapping[str, Any]) -> None:
    if not isinstance(result.get("decision"), str):
        raise CLIResultError("CLI result has no decision")
    print(RESULT_PREFIX + json.dumps(dict(result), sort_keys=True, separators=(",", ":")))


def parse_cli_result(output: str) -> dict[str, Any]:
    """Extract exactly one framed result, with support for one legacy JSON line."""
    if not isinstance(output, str):
        raise CLIResultError("CLI output is not text")
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    framed = [line.removeprefix(RESULT_PREFIX) for line in lines if line.startswith(RESULT_PREFIX)]
    candidates = framed
    if not framed:
        candidates = []
        for line in lines:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and isinstance(value.get("decision"), str):
                candidates.append(line)
    if len(candidates) != 1:
        raise CLIResultError(f"expected exactly one machine result, found {len(candidates)}")
    try:
        result = json.loads(candidates[0])
    except json.JSONDecodeError as error:
        raise CLIResultError("machine result is malformed JSON") from error
    if not isinstance(result, dict) or not isinstance(result.get("decision"), str):
        raise CLIResultError("machine result is not a decision object")
    return result

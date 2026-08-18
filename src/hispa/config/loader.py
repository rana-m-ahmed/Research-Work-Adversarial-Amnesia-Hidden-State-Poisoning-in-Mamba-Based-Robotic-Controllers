"""Strict JSON configuration loader."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json_config(path: Path, required: set[str]) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError(f"{path} must contain exactly: {sorted(required)}")
    return value

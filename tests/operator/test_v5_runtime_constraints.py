from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_v5_constraints_match_reviewed_runtime_manifest_versions() -> None:
    manifest = json.loads(
        (ROOT / "governance/v5/runtime_manifest.json").read_text(encoding="utf-8")
    )
    expected = {
        f"{item['name']}=={item['version']}" for item in manifest["packages"]
    }
    actual = {
        line.strip()
        for line in (ROOT / "requirements/v5-kaggle.constraints.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    assert actual == expected


def test_v5_bootstrap_avoids_dev_extra_and_dependency_reresolution() -> None:
    source = (ROOT / "scripts/v5_kaggle_bootstrap.py").read_text(encoding="utf-8")
    assert "[kaggle,dev]" not in source
    assert '"--no-deps"' in source
    assert '"pip", "check"' in source
    assert "51cc01785bab80ffeed20da15e67d7dd4140e76a" in source
    assert "7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9" in source

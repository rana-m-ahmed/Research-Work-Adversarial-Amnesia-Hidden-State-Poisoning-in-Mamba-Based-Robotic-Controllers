"""Audit a new Route B Phase 1 run without reusing legacy hashes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hispa.artifacts.phase1 import validate_run
from hispa.governance.phase1 import Phase1Config

ROOT = Path(__file__).resolve().parents[3]
LEGACY_HASHES = {
    "18106c8c072020672fecdd2a9ffbfe7dc656823cb877f972ade7fad34d2a5b74",
    "5fdd77c1e52701e414fee7ba00bbf3b271d5142a422890f84c7b06815338e012",
}


def audit(run_dir: Path, config_path: Path | None = None, root: Path = ROOT) -> dict[str, Any]:
    config = Phase1Config.from_file(config_path or root / "configs" / "phase1.yaml")
    decision = validate_run(run_dir.resolve(), root, config.raw)
    reconstruction_path = run_dir / "observation_reconstruction_report.json"
    if not reconstruction_path.is_file():
        raise RuntimeError("new Route B Phase 1 lacks an independent reconstruction artifact")
    reconstruction = json.loads(reconstruction_path.read_text(encoding="utf-8"))
    if reconstruction.get("passed") is not True:
        raise RuntimeError("new Route B Phase 1 independent reconstruction did not pass")
    dataset = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    if dataset.get("sha256") in LEGACY_HASHES:
        raise RuntimeError("new Phase 1 reused a legacy or observation-derived dataset hash")
    split = json.loads((run_dir / "split_manifest.json").read_text(encoding="utf-8"))["splits"]
    if [len(split[name]) for name in ("train", "validation", "test_locked")] != [140, 30, 30]:
        raise RuntimeError("new Phase 1 split is not 140/30/30")
    if set(split["train"]) & set(split["validation"]) or set(split["train"]) & set(split["test_locked"]) or set(split["validation"]) & set(split["test_locked"]):
        raise RuntimeError("new Phase 1 split overlaps")
    schema = json.loads((run_dir / "observation_schema.json").read_text(encoding="utf-8"))
    if schema.get("final_dimension") != 55:
        raise RuntimeError("new Phase 1 schema is not 55-dimensional")
    normalization = json.loads((run_dir / "normalization_contract.json").read_text(encoding="utf-8"))
    consumed = normalization.get("training_ids")
    if not isinstance(consumed, list) or list(consumed) != list(split["train"]):
        raise RuntimeError("new Phase 1 normalization did not consume only the ordered training split")
    return decision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "phase1.yaml")
    args = parser.parse_args(argv)
    try:
        decision = audit(args.run_dir, args.config)
    except Exception as error:
        print(f"INVALID: {error}")
        return 1
    print(json.dumps(decision, sort_keys=True))
    return 0 if decision.get("decision") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

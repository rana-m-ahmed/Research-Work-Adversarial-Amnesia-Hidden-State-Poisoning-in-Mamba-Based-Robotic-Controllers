"""Static, non-scientific validation of Route B collection infrastructure."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

from hispa.governance.repilot import load_locked_json, validate_protocol_lock, validate_seed_namespaces

ROOT = Path(__file__).resolve().parents[3]


MODULES = (
    "hispa.collection.collector", "hispa.collection.collector_qualification",
    "hispa.collection.attempt_ledger", "hispa.collection.trajectory_writer",
    "hispa.collection.runtime_guard", "hispa.collection.determinism_canary",
    "hispa.collection.acceptance", "hispa.collection.dataset_finalizer", "hispa.collection.audit",
    "hispa.evaluation.repilot", "hispa.training.repilot_reference", "hispa.training.bootstrap_collector",
    "hispa.cli.repilot", "hispa.cli.bootstrap_collector", "hispa.cli.result",
    "hispa.cli.audit_reference", "hispa.cli.audit_g0",
)
NOTEBOOKS = (
    "00_close_failed_pilot.ipynb", "01_lock_route_b_protocol_and_runtime.ipynb",
    "01a_train_bootstrap_collector.ipynb",
    "02_qualify_route_b_collector.ipynb", "03_collect_same_runtime_dataset.ipynb",
    "04_route_b_dataset_lineage_and_schema.ipynb", "05_route_b_transition_parity.ipynb",
    "06_train_and_qualify_reference.ipynb", "07_final_g0_audit.ipynb",
)


def validate(root: Path = ROOT) -> dict[str, object]:
    validate_protocol_lock(root)
    for module in MODULES:
        importlib.import_module(module)
    seeds = validate_seed_namespaces(load_locked_json(root, "seed_namespace_manifest.json"))
    collection = load_locked_json(root, "collection_protocol_lock.json")
    reference = load_locked_json(root, "reference_lock.json")
    if collection["maximum_attempts"] != 250 or collection["target_accepted_trajectories"] != 200:
        raise RuntimeError("collection cap or target changed")
    if collection["acceptance_rule"] != "first_200_successful_and_structurally_valid_attempts":
        raise RuntimeError("collection acceptance rule changed")
    if collection["split"] != {"seed": 20260724, "unit": "trajectory_id", "train": 140,
                               "validation": 30, "test_locked": 30}:
        raise RuntimeError("new Phase 1 split contract changed")
    if reference["paired_state_count"] != 50 or reference["minimum_success_count_per_repeat"] != 45:
        raise RuntimeError("scientific reference qualification contract changed")
    notebook_root = root / "notebooks" / "route_b_repilot"
    for name in NOTEBOOKS:
        path = notebook_root / name
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source_text = ""
        for cell in notebook.get("cells", []):
            if cell.get("cell_type") == "code":
                if cell.get("outputs") or cell.get("execution_count") is not None:
                    raise RuntimeError(f"notebook contains tracked outputs: {name}")
                source = "".join(cell.get("source", []))
                source_text += source
                compile(source, f"{name}:cell", "exec")
        required_bootstrap = ("REPOSITORY_URL", "GITHUB_TOKEN", "'fetch'", "'merge'", "'--ff-only'")
        if any(token not in source_text for token in required_bootstrap):
            raise RuntimeError(f"notebook lacks the self-contained authenticated fast-forward bootstrap: {name}")
        if "HISPA_" in source_text:
            raise RuntimeError(f"notebook relies on a mutable HISPA environment variable: {name}")
        if "GITHUB_TOKEN=" in source_text:
            raise RuntimeError(f"notebook persists a GitHub token: {name}")
        if name in NOTEBOOKS[2:]:
            if "parse_cli_result" not in source_text:
                raise RuntimeError(f"notebook lacks framed CLI-result parsing: {name}")
            if "json.loads(completed.stdout)" in source_text:
                raise RuntimeError(f"notebook directly parses noisy subprocess output: {name}")
        if name == "01a_train_bootstrap_collector.ipynb":
            required_export = ("zipfile.ZipFile", "archive.testzip()", "ZIP payload differs",
                               "os.chdir('/kaggle/working')", "FileLink(ZIP_PATH.name")
            if any(token not in source_text for token in required_export):
                raise RuntimeError("bootstrap notebook lacks verified direct-ZIP export")
        if name == "02_qualify_route_b_collector.ipynb":
            required_qualification = ("resolve_collector_bundle", "Path('/kaggle/input')",
                                      "COLLECTOR_WORKING_FALLBACK", "subprocess.Popen", "stderr=subprocess.STDOUT",
                                      "assert result['decision'] == 'PASS'")
            if any(token not in source_text for token in required_qualification):
                raise RuntimeError("collector-qualification notebook lacks exact-bundle or decision enforcement")
        if name not in NOTEBOOKS[:2] and name != "01a_train_bootstrap_collector.ipynb":
            required_delivery = ("push_", "HTML", "relative_to(ROOT)", "os.environ.pop('GITHUB_TOKEN'")
            if any(token not in source_text for token in required_delivery):
                raise RuntimeError(f"scientific notebook lacks credential-safe evidence delivery: {name}")
    return {"decision": "PASS", "modules": len(MODULES), "notebooks": len(NOTEBOOKS),
            "seed_namespaces": {name: len(values) for name, values in seeds.items()}}


def main() -> int:
    try:
        result = validate()
    except Exception as error:
        print(f"INVALID: {error}")
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

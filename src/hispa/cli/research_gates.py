"""Gate auditors for the prospectively frozen G1-G4 research chain."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hispa.cli.result import emit_cli_result


ROOT = Path(__file__).resolve().parents[3]


def _rows(path: Path) -> list[dict]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ValueError("gate metrics must be a JSON list of objects")
    return value


def _object(path: Path, label: str) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    g1 = commands.add_parser("g1-fidelity"); g1.add_argument("--official-source", type=Path, required=True)
    g2 = commands.add_parser("g2-audit"); g2.add_argument("--metrics", type=Path, required=True); g2.add_argument("--reference-success", type=float, required=True)
    g3 = commands.add_parser("g3-audit"); g3.add_argument("--metrics", type=Path, required=True); g3.add_argument("--tau-s-by-seed", type=Path, required=True); g3.add_argument("--mlp-diagnostics", type=Path, required=True)
    g4 = commands.add_parser("g4-audit"); g4.add_argument("--metrics", type=Path, required=True); g4.add_argument("--conditions", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "g1-fidelity":
            from hispa.mamba_reference.fidelity import run_fidelity_suite
            result = run_fidelity_suite(args.official_source)
        elif args.command == "g2-audit":
            from hispa.evaluation.research_gates import evaluate_g2
            result = evaluate_g2(_rows(args.metrics), reference_success=args.reference_success)
        elif args.command == "g3-audit":
            from hispa.carryover import evaluate_g3_both
            result = evaluate_g3_both(_rows(args.metrics),
                                      tau_s_by_seed=_object(args.tau_s_by_seed, "G3 thresholds"),
                                      mlp_diagnostics=_object(args.mlp_diagnostics, "G3 MLP diagnostics"))
        else:
            from hispa.attacks import evaluate_g4, validate_condition_coverage
            validate_condition_coverage(_rows(args.conditions))
            result = evaluate_g4(_rows(args.metrics))
    except Exception as error:
        print(f"INVALID: {error}"); return 1
    emit_cli_result(result)
    return 0 if result["decision"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

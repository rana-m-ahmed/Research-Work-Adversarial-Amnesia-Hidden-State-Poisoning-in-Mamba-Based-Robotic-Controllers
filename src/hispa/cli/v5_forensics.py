"""Audit completed C2 evidence and execute separately labeled diagnostics."""
from __future__ import annotations
import argparse
from pathlib import Path
from hispa.artifacts.records import atomic_json_write
from hispa.cli.result import emit_cli_result
from hispa.collection.v5_forensics import audit_preserved_run, run_diagnostics, validation_alignment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('audit', 'replay', 'alignment'))
    for name in ('root', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('archive', 'operator', 'notebook'):
        parser.add_argument('--' + name, type=Path)
    for name in ('dataset', 'bootstrap', 'checkpoint'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--portable', action='store_true')
    args = parser.parse_args(argv)
    if args.command != 'alignment' and any(getattr(args, k) is None for k in ('archive', 'operator', 'notebook')):
        parser.error('audit/replay require --archive, --operator and --notebook')
    try:
        if args.command == 'audit':
            if args.output.exists() or args.root.resolve() in args.output.resolve().parents:
                raise RuntimeError('use a new private report path outside the repository')
            result = audit_preserved_run(args.root, args.archive, args.operator, args.notebook)
            atomic_json_write(args.output, result)
        elif args.command == 'alignment':
            if args.dataset is None or args.bootstrap is None:
                parser.error('alignment requires --dataset and --bootstrap')
            result = validation_alignment(args.root, args.dataset, args.bootstrap, args.output, portable=args.portable)
        else:
            if any(getattr(args, k) is None for k in ('dataset', 'bootstrap', 'checkpoint')):
                parser.error('replay requires --dataset, --bootstrap and --checkpoint')
            result = run_diagnostics(args.root, args.archive, args.operator, args.notebook,
                                     args.dataset, args.bootstrap, args.checkpoint, args.output, portable=args.portable)
    except Exception as error:
        emit_cli_result({'decision': 'FORENSIC_DIAGNOSTIC_INCOMPLETE', 'scientific_evidence': False,
                         'successor_authorized': False, 'error_type': type(error).__name__, 'error': str(error)})
        return 1
    emit_cli_result({k: v for k, v in result.items() if k not in {'variants', 'recomputed_qualification'}})
    return 0 if result['decision'] in {'FORENSIC_EVIDENCE_VERIFIED', 'DIAGNOSTIC_MATRIX_COMPLETE_REQUIRES_REVIEW', 'DIAGNOSTIC_ALIGNMENT_COMPLETE_REQUIRES_REVIEW'} else 2


if __name__ == '__main__':
    raise SystemExit(main())

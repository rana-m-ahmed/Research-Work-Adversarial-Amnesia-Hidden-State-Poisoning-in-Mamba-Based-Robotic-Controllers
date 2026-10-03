"""Approve or audit the no-science V5 release certification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hispa.governance.v5_delivery import push_v5_governance
from hispa.governance.v5_release import (
    RELEASE_CERTIFICATION_ATTESTATION_RELATIVE,
    approve_release_certification,
    validate_release_certification_attestation,
)


ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    approve = sub.add_parser("approve")
    approve.add_argument("--certification", type=Path, required=True)
    approve.add_argument("--mamba-install-record", type=Path, required=True)
    approve.add_argument("--runtime-candidate", type=Path, required=True)
    sub.add_parser("audit")
    push = sub.add_parser("push-approved")
    push.add_argument("--base-commit", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "approve":
            value = approve_release_certification(
                args.root,
                args.certification,
                args.mamba_install_record,
                args.root / RELEASE_CERTIFICATION_ATTESTATION_RELATIVE,
                runtime_candidate_path=args.runtime_candidate,
            )
            result = {
                "decision": "RELEASE_CERTIFICATION_READY_TO_COMMIT",
                "scientific_evidence": False,
                "attestation": value,
            }
        elif args.command == "audit":
            value = validate_release_certification_attestation(
                args.root, require_committed=True
            )
            result = {
                "decision": "RELEASE_CERTIFICATION_AUDITED",
                "scientific_evidence": False,
                "attestation": value,
            }
        else:
            commit = push_v5_governance(
                args.root.resolve(),
                stage="release-certification-amendment",
                base_commit=args.base_commit,
            )
            result = {
                "decision": "RELEASE_CERTIFICATION_ATTESTATION_PUSHED",
                "scientific_evidence": False,
                "commit": commit,
            }
    except Exception as error:
        result = {
            "decision": "INVALID",
            "scientific_evidence": False,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        print(json.dumps(result, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

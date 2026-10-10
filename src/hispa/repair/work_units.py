"""Authenticated public work-unit inputs; no private access or execution grant.

The qualified supervisor owns the authenticated/redacted network Git adapter.
This reader never uploads, writes governance, reserves a bank or opens payloads.
"""

from pathlib import Path
import re

from hispa.repair.preflight import preflight_stage
from hispa.repair.protocol import RepairError
from hispa.repair.record_codec import JSON_CODEC, decode_record
from hispa.repair.reservations import RemoteReservations
from hispa.repair.workflow import CONTRACTS, ancestor_steps, resolve_ancestry


WORK_UNIT_STAGES = {
    "physical_audit": "physical_audit",
    "expert_smoke": "expert_smoke",
    "restore": "restore",
    "mixed_control": "mixed_control",
    "nominal_data": "data",
    "training_a": "training",
    "development_a": "development",
    "corrective_round1": "data",
    "training_b_round1": "training",
    "corrective_round2": "data",
    "training_b_round2": "training",
    "development_final": "development",
    "confirmation": "confirmation",
    "qualification": "qualification",
}


class RemoteWorkUnitInputs:
    """Validate frozen approval/runtime before authenticating predecessor metadata.

    Each work unit has one immutable record path within its separately approved
    study. All transitive records are read at the same fetched commit. A later
    remote advance requires constructing a new reader; it does not silently rebind
    this snapshot. COMPLETE records do not prove scientific success or custody.
    """

    def __init__(self, *, repository, protocol_path, step, network_git):
        if (
            type(step) is not str
            or set(WORK_UNIT_STAGES) != set(CONTRACTS)
            or step not in WORK_UNIT_STAGES
        ):
            raise RepairError("unknown or incompletely mapped work unit")
        root = Path(repository).resolve()
        git = RemoteReservations(root, network_git)
        audited_head = git._git("rev-parse", "HEAD")
        # No network, work record or private file access before admission.
        preflight = preflight_stage(root, Path(protocol_path), WORK_UNIT_STAGES[step])
        self._source_unchanged(git, audited_head)
        study = preflight["study_id"]
        if (
            type(study) is not str
            or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", study) is None
        ):
            raise RepairError("unsafe work-unit study identity")
        head = git._head()
        self._source_unchanged(git, audited_head)
        if audited_head != head:
            raise RepairError("work-unit inputs require current authenticated main")
        binding = {
            key: preflight[key]
            for key in ("study_id", "protocol_hash", "source_commit", "runtime_hash")
        }
        records = {}
        for ancestor in ancestor_steps(step):
            relative = f"governance/repair/{study}/work-units/{ancestor}.json"
            # Verify exact path and regular Git mode before bounded object read.
            tree = git._git("ls-tree", head, "--", relative)
            if not tree.startswith("100644 blob ") or tree.split("\t")[-1] != relative:
                raise RepairError("work-unit ancestor must be a tracked regular file")
            size = git._git("cat-file", "-s", f"{head}:{relative}")
            if not size.isdigit() or not 1 <= int(size) <= 65536:
                raise RepairError("work-unit ancestor exceeds public metadata bound")
            records[ancestor] = decode_record(
                git._read(head, relative), limit=65536, codec=JSON_CODEC
            )
        resolved = resolve_ancestry(step=step, binding=binding, records=records)
        # No mutation or private reads occurred. Detect local movement during audit.
        self._source_unchanged(git, audited_head)
        self.result = {
            "decision": "WORK_UNIT_PUBLIC_ANCESTRY_VERIFIED_CUSTODY_PENDING",
            "step": step,
            "stage": WORK_UNIT_STAGES[step],
            "binding": binding,
            "evidence_commit": head,
            **resolved,
            "private_data_accessed": False,
            "scientific_evidence": False,
            "successor_authorized": False,
        }

    @staticmethod
    def _source_unchanged(git, audited_head):
        if (
            git._git("rev-parse", "HEAD") != audited_head
            or git._git("branch", "--show-current") != "main"
            or git._git("status", "--porcelain")
        ):
            raise RepairError("admitted source changed during work-unit input audit")

# V5 kickoff readiness review - 2026-10-03

Reviewed handoff baseline: `7e02a22e4bcdb83f121295aadfcfc106255cd7a6`.
Authoritative checkout created from the configured remote at
`D:\research-work\hispa-robotics-v3`. The supplied checkout under `Hispa pilot`
had an empty/inconsistent Git index (tracked deletions plus untracked physical
files); it was preserved unchanged. No historical evidence was imported from a
separate repository. The kickoff and completion documents were treated as
project context; the user's request was readiness, dependency, automatic
commit, and reproducibility review, not permission to start cloud science.

## Readiness decision

Scientific kickoff is blocked. The planner reports
`PRE_RELEASE_STORAGE_REQUIRED`. Missing tracked prerequisites are:

- `governance/v5/c1_input_dataset_receipt.json`;
- `governance/v5/release_certification_attestation.json`;
- `governance/v5/execution_runtime_attestation.json`.

The next cloud action after a clean portable audit PASS is the no-science storage
canary with the original hash-locked C1 pair. Source freeze, independent release
approval, C0 A/B, and independent execution-runtime approval must precede C1.
Separate audited evidence/custody and authorization commits precede successors.
There is no honest calendar kickoff promise before those gates pass.

## Proven implementation defects repaired before freeze

- Invalid literal newline escapes in the Kaggle package initializer blocked
  Python imports and test collection.
- G1 used FileLink/display without imports.
- C0 and C1 committed cells differed from their generator and contained syntax
  or indentation failures; generator regeneration repaired them.
- Duplicate pytest basenames prevented full-suite collection; importlib mode
  resolves module identity without renaming scientific interfaces.
- G2 recovery fixtures lacked internal-state telemetry; G3 recovery fixtures
  lacked current paired MLP rollout fields.
- Notebook tests still expected runtime pins inline despite the dedicated
  bootstrap script; checks now validate the actual pinned installer.
- The storage lost-ack fixture did not exercise the required three absence
  probes; it now proves exactly one upload followed by version-1 adoption.
- The gripper corruption test modified a non-training trajectory. It now
  corrupts a known train trajectory, without opening locked-test values.
- Custody recovery tests used retired CLI flags. They now use the current
  verified Dataset receipt and re-download verification path.
- Release approval wrongly became stale after required governance descendants.
  Approval validation now checks the linear history, exact first approval,
  immutable approval blob, and every descendant against a narrow path allowlist.
  Source changes and changed-and-reverted source remain invalid.
- Release approval now requires the actual runtime candidate and verifies its
  schema, byte hash, payload hash, commit, and immutable runtime/protocol bindings.
- Certification now checks untracked/staged cleanliness after QA and before PASS.
- Runtime attestation and stage QA enforce release immutability before science.
- The portable auditor now also runs Ruff undefined-name checks on V5 notebooks.
- Fresh Windows audit found newline translation dirtying generator outputs;
  generators now explicitly emit LF and regression coverage compares exact bytes.
- GitHub Actions now allocates a runner. Its first completed implementation
  audit exposed missing CPU PyTorch in CI; the workflow now installs the pinned
  CPU QA build so the validation-loader and tensor checks execute.

Only infrastructure, tests, generated cells, and operator guidance changed.
Scientific thresholds, seeds, split, architectures, attack budgets, historical
V4 results, authorization state, and hash-locked protocol remain unchanged.

## Dependency and automatic-delivery review

See sections 12-15 of `docs/V5_PILOT_EXECUTION_GUIDE.md` for the complete notebook,
Dataset attachment, artifact producer/consumer, Secret, and recovery checklist.
No required artifact producer was missing in the reviewed C1-to-G4 route.
Consumers use public hash bindings and completed receipt-bound private inputs;
several stages reuse older outputs rather than only the immediate predecessor.
C3 and D1 remain needed through G4. G2 checkpoints are reused by G3 and G4.
G3 eligibility consumed by G4 is public history records and thresholds, while
G3 private custody must still pass review before attack authorization.

Scientific notebooks automatically audit, commit, push, and remotely verify
sanitized public evidence. Custody completion automatically delivers audited
public receipts. Private science and executed notebooks stay outside Git.
The provisioning receipt and approvals are independent review/governance steps;
no notebook can grant its successor. Transport failure preserves science and
permits delivery-only recovery. Universal mid-science checkpoint resume is not
implemented; interrupted science requires preserved evidence and adjudication.

## Verification boundary

The full local suite passed with 412 tests before the final release-order
regression was added. The final clean-commit portable audit is recorded outside
the repository so it cannot dirty its own checkout. No cloud science, GPU
certification, live storage verification, or independent approval was performed.
No private scientific Dataset contents or locked-test values were accessed;
only non-scientific test fixtures and public repository metadata were read.
GitHub Actions run `37108638639` reached the audit and failed because its
QA environment lacked PyTorch (408 passed, 4 skipped, 1 failed). This is now a
proven QA dependency issue rather than the earlier runner-allocation blocker.
The final workflow rerun must pass; no cloud CI PASS is assumed. Numerical Kaggle reproducibility requires release certification
and C0, not merely local tests or version constraints.

Historical Dataset locations supplied by the operator are recorded in guide
section 15. The hybrid-inputs Dataset is a candidate source; its bytes and
current version remain unverified until the storage gate.

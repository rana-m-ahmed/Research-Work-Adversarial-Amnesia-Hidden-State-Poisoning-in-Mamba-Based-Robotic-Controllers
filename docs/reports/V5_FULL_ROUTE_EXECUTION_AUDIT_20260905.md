# V5 full-route execution audit

Audit date: 2026-09-05. Audited commit: `2ca79b382619871c001c551e92aa79e1266fc16b`.

## Decision

**NOT READY for uninterrupted C0-to-G4 execution. Do not launch C1 on the strength of the existing green tests.** The C0 missing-import repair is present, but two-session runtime reproducibility is still unproven. Independent custody defects would block a successful training run from advancing. Dedicated V5 D1-G4 workflows do not yet exist.

This is a source and local execution-readiness audit, not a scientific gate decision. The audit does not change code, scientific contracts, authorization flags, or historical evidence. It supersedes prior conversational claims that the full route was ready. It does not claim exhaustive verification of every historical file or third-party simulator implementation.

## Evidence and scope

Reviewed the active operator guide, agent handoff, V5 roadmap, original scientific plan, locked V5 collector protocol, research-gate configuration, authorization state, F05 adjudication, C0/C1 notebook generator, C1-C3 interfaces, data reader, trainer, qualification and collection code, runtime attestation, public evidence writer, Git delivery, custody CLI/writer/validator, and relevant tests. Reviewed the existing Mamba fidelity entry point as a downstream integration dependency.

Local checks at the audited commit:

- Repository validator: PASS.
- Full pytest suite: **278 passed** in 9.51 seconds.
- Undefined-name checks: `ruff check src tests scripts --select F821,F822,F823`: PASS.
- `git diff --check`: PASS; source working tree was clean before this report.
- C1 stage QA: `INVALID_PREREQUISITE`, missing approved execution attestation.
- D1 stage QA: `INVALID_NOT_IMPLEMENTED`.
- Inspection of `create_custody_receipt` confirms that the keyword supplied by the CLI, `executed_notebook_sha256`, is absent from its signature.

These checks establish current local behavior, not successful fresh Kaggle installation, real training duration, simulator parity, checkpoint qualification, or private Dataset custody. No private candidate dataset or new Kaggle runtime capture was opened during this audit.

## Blocking findings

### A01 — Custody CLI cannot create a receipt

Confirmed interface defect. `src/hispa/cli/v5_custody.py:31` requires `--executed-notebook-sha256`; line 52 passes `executed_notebook_sha256` to `create_custody_receipt`. The function at `src/hispa/artifacts/v5_custody.py:134` does not accept that keyword. A command with every required argument reaches a TypeError. The documented operator command omits the required CLI argument and therefore fails even earlier in argument parsing.

Required repair: align the CLI, function signature, independent notebook hash verification, and documented command. Acceptance: invoke the actual `record`, `audit`, and delivery interfaces against a temporary Git fixture and real temporary private bundle. Direct function tests are insufficient.

### A02 — Generated handoff names a directory instead of the decision file

Confirmed producer/consumer mismatch. `scripts/generate_v5_execution_reset_notebooks.py:328` passes `public_decision_path=relative`, where `relative` is the run directory. `package_pending_custody` stores that value unchanged. `_decision_path` and `_handoff` require the complete path ending in the stage's `_decision.json` file.

This affects the shared C1/C2/C3 final-cell generator. A valid checkpoint and ZIP cannot make this handoff pass custody.

Required repair: use separate variables for the evidence-directory URL and decision-file identity. Acceptance: execute the generated final cell, then pass its untouched output to the real custody CLI. Do not construct a corrected handoff manually in the test.

### A03 — Missing notebook export leaves packaging unable to resume

Confirmed recovery defect. `package_pending_custody` writes the ZIP and sidecar before checking the executed-notebook export. If the export is missing, it returns incomplete custody without a handoff. On a later invocation it rejects the already existing ZIP before completing the missing export/handoff.

Required repair: provide a separate custody completion operation that verifies and reuses existing archive bytes and adds the final untouched notebook export after execution. It must not rerun training or replace a valid archive. Acceptance: export absent -> ZIP preserved -> export supplied -> custody completed -> receipt audited, with unchanged ZIP/checkpoint hashes. A partial archive must be detected and quarantined explicitly.

### A04 — No executable V5 path after collection

Confirmed implementation gap. `src/hispa/cli/qa_v5.py` marks D1, G0A, G0B, G1, G2, G3, and G4 unimplemented and names absent dedicated notebooks. Lower-level research primitives do not supply their V5 orchestration, private inputs, evidence contracts, or delivery.

Required repair: implement and audit these workflows before C3 authorization, as already required by the accepted plan. Acceptance must cover complete stage interfaces and predecessor custody, not merely the presence of a file or an `implemented=True` entry.

## High-priority reliability and interpretation findings

### A05 — Infrastructure exceptions can become training outcomes

Confirmed classification defect. `train_bounded_collector` catches generic exceptions and labels the failed attempt `FAIL`. Its caller at `src/hispa/training/v5_collector.py:175` also catches generic exceptions, retains them as failed attempts, continues, and can select the other seed. A software error, unavailable device, or failed write is therefore not reliably separated from a declared training failure.

Required repair: explicit infrastructure versus declared numerical/scientific failure categories. An infrastructure-invalid attempt must prevent a qualifying overall decision. Preserve both attempted work and its failure record, and enforce the authorized correction policy. Test injected I/O failure, CUDA unavailability, malformed batches, and an exception in one of the two seeds.

### A06 — Public push failure can prevent private packaging

Confirmed ordering risk. C1-C3 delivery precedes the final packaging cell. `push_v5_evidence` correctly rejects a moved remote base or an unrelated staged file, but its exception stops normal Run All before the ZIP is produced. Push failure after a local commit also needs a dedicated retry path: the original base-commit check will no longer match local HEAD.

Required repair: package and hash private payload independently of network delivery; bind the final commit once verified. Provide recovery for failure before commit and failure after commit, without rebasing, force pushing, altering evidence, or rerunning science. Reserve main during a running job or document the precise disposition of evidence if main advances.

### A07 — C0 install is not yet a proven reproducible installation

Confirmed coverage limitation and runtime risk. The bootstrap pins the simulator source revisions and MuJoCo, but installs editable project extras with dependency ranges and leaves much of the ambient Kaggle runtime to discovery. Payload hashing excludes installer metadata but still hashes every other installed-record entry, including generated bytecode if present in that inventory.

Consequently, metadata-insensitive hashing alone does not prove fresh-install reproducibility. Generated bytecode and locally rebuilt binaries can differ even when source/version labels agree. Whether this happens on the next two Kaggle sessions is unmeasured here.

Required acceptance: two fresh sessions at one frozen source commit and matching hardware; retain installer reports and package-level differences. Test payload hashing against changed source/native bytes and installation-generated files. Any normalization change requires the declared execution-attestation review; never simply ignore a differing library.

### A08 — C0 independence and capture provenance are only partially checked

Confirmed limitation. Capture records HEAD but does not call the clean-tree check. Candidate comparison rejects identical files/timestamps; distinct timestamps are not proof of separate Kaggle sessions. The candidate loader does not validate timestamp syntax; the test even uses a timestamp with an `-independent` suffix.

The new approval rule requires the candidates' commit to equal the current clean approval commit. Advancing main during A/B capture or review can invalidate this sequence operationally.

Required repair: capture clean-source status and externally reviewable Kaggle session/version identities; validate timestamps; document and enforce the commit reservation through approval. Do not regard editable timestamp strings as proof of independent sessions.

### A09 — C2 telemetry does not implement all promised recurrent diagnostics

Confirmed contract coverage gap. `_rollout` resets recurrent state and records actions, trace hashes, and an aggregate finiteness boolean. It does not emit initial hidden/cell hashes or per-step recurrent state/reset counters, although the V5 protocol explicitly requires identical initial recurrent hashes and the roadmap promises recurrent diagnostics.

Required repair: emit the declared private recurrent/reset evidence, bind its hashes publicly, and make the audit evaluate it. Preserve the original invalid action/error before termination where available. Acceptance: a contaminated reset must fail the qualification audit even if success labels happen to agree.

### A10 — Training custody and interruption recovery are incomplete

The trainer saves selected-interval checkpoints and candidate validation losses, but has no implemented optimizer/RNG/cursor resume contract and no durable full training-log writer. C2 accumulates telemetry in memory and writes it after all rollouts. An interrupted session may therefore lose work or diagnostic coverage before packaging.

Required repair: retain progress and attempt records continuously; establish whether exact resume is authorized and how it restores optimizer, RNG, loader position, and runtime identity. Where resume cannot preserve the contract, stop and report that limitation before starting a long job. Benchmark actual epoch time and disk use before claiming a Kaggle session is sufficient.

### A11 — Readiness QA does not prove stage execution readiness

C0-C3 use the same test list. QA checks a notebook's existence and local clean status; it does not demonstrate the stage-specific authorization, CLI-to-function compatibility, actual notebook final-cell handoff, or a complete public/private custody round trip. Existing custody tests manually construct valid handoffs and call functions directly, explaining why A01/A02 pass the current suite.

Required repair: separate implementation-test success from execution readiness. Readiness must check authorization, exact predecessor artifacts, runtime approval, operator command parsing, actual generated notebook behavior, and private preservation. Integrate undefined-name analysis and true boundary tests into the normal QA command.

### A12 — Operator documents still disagree on required actions and inputs

The roadmap's final immediate-action section tells the operator to run C1, despite the C0 requirement earlier in the same file. The Antigravity handoff lists the old C1 private output directory rather than the current custody root. C3's implementation still requires the original candidate HDF5/manifest in addition to C1/C2 private Datasets, while several execution summaries list only C1/C2 outputs.

Required repair: one machine-checked attachment matrix, one current next action, and one preservation root per stage. These are the same class of omission that caused the earlier loss of private outputs.

## Preserved forensic learning

The recorded F05 adjudication at `diagnostics/collector_forensics/runs/20260826T124813Z/adjudication_revision/root_cause_adjudication_revision.json` supports the selected prospective route. It reports candidate hybrid mismatch SMALL, validation-loss replication PASS, unbounded GMM samples as the invalid-action cause, and uncontrolled sampling RNG as the repeat-instability cause. Historical training provenance remains unresolved.

V5 reflects these findings in a final-tanh six-dimensional arm head, two-class exact-sign gripper output, deterministic inference, and explicit episode reset. The candidate HDF5/manifest have fixed hashes and training readers enforce trajectory roles; collection and qualification require upstream checkpoint identity. These are useful safeguards. They do not establish that the new collector will reach 45/50 twice, or that the unimplemented later research stages will pass.

## Required operating sequence

1. Close A01-A03 and A05-A12 with targeted repairs and real interface tests before C1. Preserve the scientific locks.
2. Freeze the resulting execution commit. Run C0 A/B, save both candidates and their review bundle, independently approve, and publish the attestation.
3. C1: attach the exact two candidate files; execute the two locked seeds; retain payloads even if delivery fails; complete custody after the final notebook export is available. Audit the actual CLI-created receipt before C2.
4. C2: attach the original candidate files and exact C1 private Dataset version; retain all state/XML, actions, recurrent diagnostics, and the final export. Qualification requires an independent audit and separate authorization.
5. Complete and audit D1-G4 implementations before C3. C3 currently needs the original candidate files plus exact C1 and C2 private Dataset versions.
6. After C3 collection PASS and custody, execute D1 -> G0A -> G0B -> G1 -> G2 -> G3 -> G4 with the specified audits and authorization boundaries.

For every stage, publish an explicit inventory covering incoming filenames/hashes, public evidence, private payload, archive/sidecar, final notebook export, private Dataset slug/version, and outgoing handoff. Demonstrate recovery from missing export, disk failure, network failure, and interrupted process using non-scientific fixtures before a costly run.

## Completion and limits

### Repair checkpoint — 2026-09-05 (not an execution release)

Implemented repairs, with non-scientific regression evidence:

- A01: the receipt function now accepts and verifies the independently supplied
  final-export SHA-256. The actual CLI `complete` → `record` → receipt audit
  is exercised, including a rejected wrong export hash.
- A02: regenerated final cells emit a complete `training_decision.json`,
  `qualification_decision.json` or `collection_decision.json` path and a separate
  evidence-directory URL. Executing the generated C1 final cell is tested for
  PASS, FAIL and INVALID without converting the decision to an exception.
- A03: private packaging is independent of final export; accepted archives are
  reused only after streamed member hashes, inventory and CRC verification.
  Missing-export recovery preserves the archive hash. Interrupted temporary ZIPs
  are retained separately and never accepted as the published archive.
- A05: caught execution exceptions become INVALID, including loader failures;
  an INVALID attempt prohibits selection even if the other seed passes. This
  closes the classification bug, not the unimplemented epoch-continuation work.
- A06 partial: generated C1–C3 notebooks package private payload before public
  audit/delivery. Temporary real Git remotes now verify retry before commit,
  after local commit and after remote acceptance with a lost acknowledgement;
  all recover with exactly one evidence commit. Remote-main advancement refuses
  delivery without changing saved evidence. Shared notebook delivery reports
  DELIVERY_PENDING independently, scrubs credentials and does not block final
  preservation instructions. Fresh-clone recovery after later commits and
  execution-exception recovery remain open.
- A12 partial: the operator custody command includes the independent export
  hash; the C3 attachment list includes original candidate files. The roadmap
  next action now prohibits another session until the full repair is released.

#### Concrete pre-execution scientific review item: C1 validation estimand

The controlling `protocol/v5.0-draft/training_contract_draft.json` says
“earliest minimum complete-trajectory validation loss.” Current
`HDF5SequenceDataset` creates a length-10 window ending at every timestep, and
`train_bounded_collector` scores every unmasked element of every window, with
fresh recurrent state per window. A two-timestep fixture proves weights **2,1**,
not **1,1**. Generally timestep `t` contributes `min(10, T-t)` times; padding is
masked from the loss but still traverses the recurrent network.

This behavior is characterized by
`test_current_validation_timestep_coverage_requires_contract_review`; passing
that test records the behavior and does not approve it. Before checkpoint
selection is released, independent review must explicitly settle whether the
contract means current overlapping-window scoring or one contribution per real
timestep, and specify recurrent state/padding semantics. No loss calculation,
seed or scientific lock was changed in this repair.

A04 and the remaining A06–A11 requirements are still open. The custody completion
CLI and standalone output-free notebook exist, including verified copying from
read-only saved output and explicit operator Dataset/export metadata. Full
fresh-clone successor integration, training/episode resume, C0 session/installation
attestations and dedicated D1–G4 workflows are not claimed complete. No authorization
changed and no real Kaggle validation was performed.

Local repair checkpoint: 292 tests passed; repository validation and Git
whitespace validation pass. C1 stage QA still returns INVALID_PREREQUISITE for
the absent approved execution attestation, and D1 returns
INVALID_NOT_IMPLEMENTED. These are outstanding release requirements, not
scientific failures or permissions to bypass the checks.

The full route cannot honestly receive a green signal at this commit. C0's repaired import can be tested, but C1 requires the repairs above and reviewed runtime evidence. Dedicated D1-G4 implementation is substantial remaining work.

Successful engineering means each permitted run either completes with preserved auditable evidence or stops with an accurate, recoverable diagnosis. A valid upstream FAIL remains a bounded pilot outcome; an infrastructure INVALID is not a negative finding about the research hypothesis. Uninterrupted cloud execution and a positive G4 result cannot be guaranteed.

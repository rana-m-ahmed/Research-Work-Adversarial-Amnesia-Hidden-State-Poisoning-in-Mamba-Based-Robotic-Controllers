# V5 prospective pipeline QA and preservation

This checklist supplements the single operator guide. It does not grant execution authority. Complete release certification and C0 review before C1; each later scientific stage requires its own audited predecessor custody and authorization. Locked-test access and seed 43 remain closed. A valid scientific FAIL ends its route.

## Exact handoff chain

All private scientific inputs must come from the version and inventory named in their committed custody receipts. Public decisions/manifests come from the same canonical Git history; do not attach substitute public copies or infer a run from a filename alone.

| Stage | Private inputs | Outputs required later |
| --- | --- | --- |
| Release | None | Certification JSON, pinned Mamba install JSON, certification candidate and executed notebook for release approval |
| C0 A | None | Candidate A and verified private version-1 Dataset receipt |
| C0 B | Exact A Dataset/version 1; sole candidate-A file | Candidate B, A/B comparison ZIP/checksum and private review receipt; separate runtime approval |
| C1 | Reviewed original two-file C1 Dataset | Selected collector checkpoint, attempt logs/manifests, training decision and completed private custody |
| C2 | Original C1 pair plus completed C1 custody | Qualification decision/replay records and completed private custody |
| C3 | Original C1 pair plus completed C1 and C2 custody | Accepted collected HDF5, dataset manifest, full replay/integration states and completed custody |
| D1 | Completed C3 custody | Public split/schema/binding manifests; private normalization statistics and attack feature contract; completed custody |
| G0A | Completed C3 custody; D1 public evidence from Git | Replay/parity decision and public input binding; private replay records and completed custody |
| G0B | Completed C3 and D1 custody; G0A public evidence | Reference checkpoint/qualification, paired initial states and state hash manifest; completed custody |
| G1 | No private Dataset; approved reference evidence from Git | Fidelity report, official source attestation and decision; completed custody |
| G2 | Completed C3, D1 and G0B custody; G1 public evidence | Seed-17/29 best checkpoints and hashes, competence/training summary; completed custody |
| G3 | Completed C3, D1 and G2 custody | History/threshold/MLP diagnostics and eligibility decision; completed custody |
| G4 | Completed C3, D1 and G2 custody; G3 public evidence | Validation-only attacks, controls, statistics and optimizer records; completed custody |

C2 and C3 still need the original locked pair. Those files are provisioned before C1, not newly produced by C1/C2. C3's accepted Dataset remains an input for later stages. D1's normalization/feature files and G2's two checkpoints must be retained through G4. Never delete an earlier private Dataset because the immediately next notebook succeeded.

## Before every scientific run

1. Use the stage's managed launcher in a fresh private T4 x2 session with Internet and only its required secrets. Scientific launchers use `GITHUB_TOKEN`; C0 transport and custody completion also need same-owner Kaggle credentials.
2. Run stage QA and review the operator plan against clean, remote-aligned main. Missing future authorization/prerequisite evidence is an expected block, never permission to bypass it.
3. Verify exact input versions, hashes, predecessor decision, authorization, runtime identity and sufficient space before execution. Managed setup must match its prepared source commit. Use the actual filename/manifest contracts, not screenshots or renamed artifacts.
4. Preserve the source SHA, terminal JSON, executed notebook, numbered setup/build logs, public evidence SHA and complete private custody root.
5. Complete the final notebook export, verified private Dataset publication, receipt push and independent fresh-clone audit before any successor authorization.

## Recovery boundaries: do not restart from zero

| Problem | Permitted recovery | Measurement handling |
| --- | --- | --- |
| Broken download link or missing final notebook export | Obtain the actual saved output/export and complete custody with its independently supplied hash | Preserve the decision; do not rerun science |
| Git commit/push or network failure | Audit the preserved evidence and retry delivery only; reuse the existing local commit when one exists | Preserve private output; no second scientific run |
| Dataset create timed out after upload | Inspect/adopt the deterministic original Dataset identity and version; use the original run ID | Do not upload under a new identity or recapture C0 |
| ZIP publication/storage failure with intact payload | Preserve payload and immutable inventory; retry packaging/custody only after storage repair | Keep the completed decision separate from `CUSTODY_INCOMPLETE`; never alter payload bytes to make a hash pass |
| Missing/wrong predecessor or runtime before execution | Resolve the exact authorized input/runtime, then run only the stage that never started | Earlier completed stages remain retained |
| Tracked implementation change after source freeze | Stop new execution, audit impact, obtain new source certification/approval as required | Retain all historical evidence. Reuse for a successor only if the unchanged protocol/runtime bindings and independent audit still validate; never automatically regenerate or approve it |
| Lost/corrupted scientific output or changed protocol/runtime binding | Preserve remaining evidence and obtain a documented validity/impact decision | Historical results may remain informative but cannot be silently substituted as valid successor input |
| Valid scientific FAIL | Complete delivery and custody, report the bounded outcome and stop its route | No retry for a better result |

A minor transport failure does not itself invalidate science. Conversely, a source fix is not permission to waive certification or change frozen runtime attestations. The artifact audit binds historical producer source at its recorded commit and also checks exact immutable protocol/runtime bindings. Replacing a runtime attestation can make earlier records ineligible under current bindings; this requires impact review, not automatic rerunning or discarding.

## Durable failure information

C0 saves `hispa-v5-c0-a-storage-recovery.json` or `hispa-v5-c0-review-storage-recovery.json` before transport. Preserve the original run ID, paths and any created Dataset URL. Each scientific notebook emits a consistent terminal decision with science, delivery and custody statuses separated. Its `*-operator-result.json` lives beside the custody root so diagnostic reporting cannot change the sealed private inventory. Save that file together with the whole working output.

Packaging and transport remain incomplete until verified. Saved raw bytes and logs are not a substitute for audited custody. If the ephemeral session dies before outputs are durably saved, a recovery helper cannot reconstruct lost measurements. Preserve outputs before closing the session and retain their private version identities.

## Verification limits

Portable tests execute the real generated bootstrap/terminal/input-selector code with explicitly mocked external calls and synthetic files. Pipeline module tests validate decisions, artifact schemas, mutations, replay, statistics, delivery interruptions and custody restoration. Notebook regeneration and a clean-checkout audit must pass. No downstream scientific stage is run merely to test infrastructure, and no synthetic fixture is scientific evidence.

Live Kaggle image/API drift, long-stage time/memory limits and future scientific outcomes cannot be certified by portable tests. Use fresh release certification and per-stage preflight/custody review. Do not promise that every stage will fit a session until its resource requirements are measured under the authorized conditions.

Direct downstream scientific CLI entry points also attest the actual execution runtime before invoking a stage or accessing private data. Read-only evidence audits remain portable and validate recorded bindings.

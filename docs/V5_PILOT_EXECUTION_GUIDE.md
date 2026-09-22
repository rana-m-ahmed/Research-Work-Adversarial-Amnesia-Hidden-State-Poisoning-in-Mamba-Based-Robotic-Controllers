# V5 Pilot Execution Guide

Status date: 2026-09-22

Execution release: **ON HOLD**. The dedicated C0-G4 implementation route is now
present, but scientific execution is still prohibited until the no-science
release certification passes in a fresh Kaggle runtime and an independent
reviewer commits the exact release-certification attestation. C0 is fail-closed
on that attestation.

Active repository: `D:\research-work\hispa-robotics-v3`

Active branch: `main`

## 1. Outcome and authority

The pilot asks whether bounded observation perturbations suppress behaviorally
relevant Mamba SSM history more than matched controls. V5 preserves the V4
failure and F01-F05 forensics, and prospectively corrects the collector with a
deterministic bounded BC-RNN. Candidate artifacts are prospective inputs only;
they never replace missing historical V4 provenance.

Authority order:

1. the original v3 scientific plan;
2. the reviewed, hash-locked V5 protocol;
3. `configs/research_gates.yaml` for G1-G4 constants;
4. `config/route_b/v5_authorization_state.json` for permission;
5. this guide for execution and custody.

A valid upstream `FAIL` is a completed bounded pilot result. It is not an
infrastructure error and must not trigger tuning, a fallback, or a retry for
better metrics. `INVALID` permits only one documented infrastructure repair
that leaves the scientific lock unchanged.

## 2. State machine

```text
C0 runtime baseline
 -> C1 collector training
 -> C2 collector qualification
 -> C3 SR-PG-Lift-200 collection
 -> D1 double derivation and fresh Phase 1
 -> G0A transition parity and replay
 -> G0B reference qualification and conjunctive G0
 -> G1 Mamba recurrence fidelity
 -> G2 clean Mamba competence
 -> G3 causal history eligibility
 -> G4 validation-only adversarial-amnesia test
```

Every arrow requires:

```text
implementation QA -> independent review -> authorization commit
-> exact Kaggle execution -> public evidence commit -> private custody
-> fresh-clone evidence audit -> next authorization commit
```

No notebook grants its own successor. Locked-test access remains false for the
entire mechanism pilot.

## 3. Readiness rule

Run from a fresh clone at `origin/main` before authorizing a stage:

```powershell
python -m hispa.cli.validate_repository
python -m hispa.cli.qa_v5 --stage <stage>
python -m pytest -q --basetemp .pytest_temp/<unique-run-name>
git diff --check
git status --short
```

The final command must print nothing. `.pytest_temp/` is ignored solely as
disposable test output; no evidence may be written there. A QA result of
`INVALID_NOT_IMPLEMENTED` is a hard stop, not permission to use an old V4 or
re-pilot command.

| Stage | Implementation state | Execution state |
| --- | --- | --- |
| Release certification | implemented | **must run first; no-data result and Mamba build record are not yet independently approved** |
| C0 | implemented | blocked until the release-certification approval commit exists; then requires two fresh captures and independent runtime approval |
| C1 | implemented | governance-authorized but execution-blocked until the C0 amendment reaches `main` |
| C2 | implemented | unauthorized until C1 PASS, custody, audit, and transition |
| C3 | implemented | unauthorized until C2 PASS/custody/audit and full-route readiness remains valid |
| D1-G4 | implemented as dedicated V5 workflows | individually unauthorized until predecessor PASS/custody/audit and separate transition |

## 4. Mandatory no-science release certification

Before C0, run
`notebooks/prospective/KAGGLE_V5_RELEASE_CERTIFICATION.ipynb` in one fresh
private Kaggle session with Internet, exactly two T4 GPUs, only `GITHUB_TOKEN`,
and **no Dataset attached**.

The certification performs no V5 science. It runs the complete repository test
suite and notebook-regeneration checks, captures a diagnostic C0 runtime
candidate, executes two isolated same-seed BC-RNN determinism canaries, verifies
full `mjSTATE_INTEGRATION` restore/replay, force-builds and imports the exact
pinned Mamba commit, runs a reduced G1 fidelity suite, checks G4 optimizer /
bootstrap / common-budget behavior, and dry-runs private custody packaging.

A usable result must emit `RELEASE_CERTIFICATION_PASS`. Preserve the untouched
`hispa-v5-release-certification.json`,
`hispa-v5-mamba-install.json`, and certification artifact directory with
**Save Version**. This PASS does not authorize C0.

In a clean clone at the exact certified commit, the independent reviewer runs:

```text
python -m hispa.cli.v5_release approve --certification <hispa-v5-release-certification.json> --mamba-install-record <hispa-v5-mamba-install.json>
python -m hispa.cli.v5_release push-approved --base-commit <CERTIFIED_COMMIT>
```

The approval commit must be the direct child of the certified commit and may
change only `governance/v5/release_certification_attestation.json`. In a fresh
clone, require:

```text
python -m hispa.cli.v5_release audit
python -m hispa.cli.qa_v5 --stage c0
```

Both must pass before opening a C0 session.

## 5. C0 runtime baseline

The previously downloaded `hispa-v5-runtime-reconciliation.json` is a
diagnostic from the retired installer-metadata comparison. It has decision
`RUNTIME_RECONCILIATION_FAILED` and is not a C0 candidate or an approval
artifact.

Run `notebooks/prospective/KAGGLE_V5_RUNTIME_BASELINE.ipynb` in two fresh,
no-data Kaggle sessions with Internet and exactly two T4 GPUs:

1. Session A emits `hispa-v5-execution-runtime-candidate-a.json`. Use **Save
   Version** to preserve it as a private Dataset.
2. Attach that exact private Dataset to fresh Session B and rerun the same
   notebook. It emits candidate B, compares the payloads, and—only on an exact
   match—creates `hispa-v5-c0-review-bundle.zip` plus its SHA-256 sidecar.
3. Preserve the complete Session-B output with **Save Version** and provide the
   untouched review bundle for independent review.
4. The reviewer validates both candidates, creates
   `governance/v5/execution_runtime_attestation.json`, and pushes the separate
   `execution-runtime-amendment` commit.
5. In a fresh clone, `python -m hispa.cli.qa_v5 --stage c1` must return `PASS`.

C0 must have no Dataset attached except candidate A in Session B. The current
C1 input Dataset does not need to be recreated.

## 6. C1 exact execution

Run `notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb` in a fresh
private Kaggle session with Internet, two T4 GPUs, and only `GITHUB_TOKEN`.
Attach exactly one private Dataset containing:

| File | SHA-256 |
| --- | --- |
| `collector_training_derived.hdf5` | `6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa` |
| `bootstrap_training_manifest.json` | `dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493` |

Run all cells once and in order. The terminal decision is
`PASS_PENDING_CUSTODY`, `FAIL_PENDING_CUSTODY`, or `CUSTODY_INCOMPLETE`.
Preserve the entire printed `private_dataset_root`, containing `payload/`, ZIP,
SHA-256 sidecar, handoff, and executed notebook when Kaggle exposes it. Links
are convenience only. Use **Save Version**, make a versioned private Dataset,
and record its exact slug/version before ending the session.

## 7. Source-bound custody receipt

In a fresh clone containing the public evidence commit, mount the exact private
Dataset unchanged and run:

```powershell
python -m hispa.cli.v5_custody record `
  --root D:\research-work\hispa-robotics-v3 `
  --private-dataset-root <dataset-root> `
  --private-payload-root <dataset-root>\payload `
  --archive <dataset-root>\hispa-v5-prospective-collector-training.zip `
  --archive-sidecar <dataset-root>\hispa-v5-prospective-collector-training.zip.sha256 `
  --executed-notebook <dataset-root>\executed_notebook.ipynb `
  --private-handoff <dataset-root>\private_handoff.json `
  --output evidence\v5\custody\collector_training\runs\<RUN_ID>\custody_receipt.json `
  --stage collector_training --run-id <RUN_ID> `
  --public-evidence-commit <FULL_COMMIT> `
  --public-decision evidence\v5\collector_training\runs\<RUN_ID>\training_decision.json `
  --private-dataset-slug <owner/dataset> --private-dataset-version <version> `
  --executed-notebook-sha256 <INDEPENDENTLY_VERIFIED_FINAL_EXPORT_SHA256>
```

Then run `v5_custody audit` against the same clone and mounted Dataset, and push
only the receipt. It proves that the exact decision bytes exist in a commit
reachable from `origin/main`, and binds the full Dataset inventory, payload,
ZIP CRC/members, sidecar, handoff, and executed notebook.

### Recovery after a missing final notebook export

Do not rerun training or rollouts. Copy the complete saved custody directory to
a writable recovery location, retaining its `payload`, `payload_inventory.json`,
ZIP and sidecar unchanged. After the original Kaggle execution finishes, export
its executed notebook and independently calculate its SHA-256. Run:

```text
python -m hispa.cli.v5_custody complete --root <fresh-clone> --custody-root <writable-saved-custody-root> --stage collector_training --run-id <RUN_ID> --public-evidence-commit <FULL_COMMIT> --public-decision <fresh-clone>/evidence/v5/collector_training/runs/<RUN_ID>/training_decision.json --archive-filename hispa-v5-prospective-collector-training.zip --executed-notebook <final-export.ipynb> --executed-notebook-sha256 <INDEPENDENT_HASH>
```

This checks public commit ancestry and rechecks ZIP inventory, CRC, streamed
member hashes and sidecar before reusing the archive. It creates the final
handoff without executing science. Preserve the completed directory as an exact
versioned private Dataset, then use `record` and `audit` above. Supply the actual
Dataset slug/version explicitly. Recovery does not itself authorize a successor.

## 8. C2 and C3

C2 attaches the original two-file Dataset and exact C1 private Dataset version.
It verifies the receipt, mounted inventory, and selected checkpoint before
simulator construction. It requires at least 45/50 successes twice, identical
labels/canary traces, exact-sign gripper actions, bounded arm actions, and zero
clipping, invalid actions, numerical failures, or V4-state overlap.

C3 attaches the original two locked candidate files plus exact C1 and C2 private Dataset versions. Both receipts are checked
before collection. It runs at most 250 attempts, retains every attempt/reason,
and accepts the first 200 structurally valid successes. Its entire output,
including HDF5 and attempt artifacts, receives the same custody treatment.

## 9. D1 through G4 boundary

The dedicated D1-G4 V5 CLIs, output-free notebooks, validators, custody stages,
delivery allowlists and mutation tests now exist. Do not infer authorization
from implementation readiness. `qa_v5` must continue to report the route
implementation-ready, and each stage still requires its own predecessor
PASS/custody/fresh-clone audit and explicit authorization commit.

- D1 consumes only receipt-bound C3 data, derives 55-D twice, requires identical
  hashes, and reruns schema, reconstruction, dependency, 140/30/30 split, and
  train-only normalization checks.
- G0A consumes D1 custody and uses all 30 validation trajectories, at least
  1,000 transitions and three replicas, then requires 30/30 replay agreement.
- G0B selects a reference only by validation loss and qualifies it twice on
  fresh paired states.
- G1 binds Mamba commit `a07faffa36a7b89e754b5de972418475bcdd77b6`.
- G2 opens only seeds 17 and 29; seed 43 stays unopened.
- G3 uses validation only and resets SSM state while preserving convolution.
- G4 uses `robot0_eef_pos`, lengths 3/5, budgets 0.01/0.025/0.05, and the
  frozen matched-control matrix. Locked-test access remains false.

## 10. Stop conditions and completion

- C1/C2 `FAIL`: collector route ends.
- C3 `FAIL`: no scientific substrate was produced.
- D1/G0/G1/G2 `FAIL`: downstream stages are prohibited.
- G3 `FAIL`: the pilot ends without attacks.
- Audited G4: mechanism pilot is complete; test access remains false.
- `INVALID`: preserve outputs, document the infrastructure defect, and do not
  advance or reinterpret it as scientific failure.

The pilot completes at the first valid terminal gate outcome or at audited G4.
Completion never means forcing the chain through a failed gate.

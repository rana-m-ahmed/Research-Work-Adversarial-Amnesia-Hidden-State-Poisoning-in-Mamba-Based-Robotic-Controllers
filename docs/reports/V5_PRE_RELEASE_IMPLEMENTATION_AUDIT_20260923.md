# V5 Pre-Release Implementation Audit — 2026-09-23

## Executive status

**Audit baseline:** `b01e13de0045d786fd021564f75ae3fb3a9bd996`  
**Audited implementation head:** `2ebf00e7d8345625c0d353073394af1c22884417`  
**Route:** `BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID`

### Current verdict

**IMPLEMENTATION HARDENING: READY FOR FINAL EXTERNAL VALIDATION**

**SOURCE FREEZE: NOT YET AUTHORIZED**

**RELEASE CERTIFICATION: NOT YET AUTHORIZED**

No scientific V5 gate, threshold, seed, model architecture, attack budget,
statistical estimand, split rule, or locked-test policy was changed by the
hardening series.

The remaining release blockers are external validation gates:

1. the live no-science Kaggle storage canary has not yet been executed and
   independently reviewed;
2. the exact two-file C1 input Dataset receipt has not yet been committed at
   `governance/v5/c1_input_dataset_receipt.json`;
3. the final portable validation cycle has not produced an execution PASS
   because GitHub Actions is currently failing before runner assignment.

## 1. Scientific-contract integrity

The hardening diff from the baseline to the audited head does **not** modify:

- `configs/research_gates.yaml`;
- `config/route_b/v5_authorization_state.json`;
- protocol V5 scientific lock files;
- G2 scientific seeds;
- G3 eligibility criteria;
- G4 trigger lengths, budgets, controls, query budget or statistical unit;
- the 140/30/30 split;
- collector seed-selection rules;
- Mamba architecture/fidelity requirements;
- locked-test access policy.

The changed surface is confined to execution infrastructure, custody,
preflight/operator state, CI, generated execution notebooks, tests and
documentation.

## 2. Hardening findings

| ID | Finding | Current status |
| --- | --- | --- |
| H01 | No automated Kaggle private Dataset lifecycle | **CLOSED IN IMPLEMENTATION** |
| H02 | Stage preflight did not centrally enforce exact authorization | **CLOSED** |
| H03 | Dynamic predecessor/private custody identity was not machine-bound | **CLOSED** |
| H04 | Kaggle secrets were not included in public-artifact firewall | **CLOSED** |
| H05 | Private-artifact extension firewall was too narrow | **CLOSED** |
| H06 | Operator state could diverge from governance/preflight semantics | **CLOSED** |
| H07 | No live Kaggle API storage canary | **IMPLEMENTED, EXECUTION OPEN** |
| H08 | Transport failure could be confused with scientific failure | **CLOSED FOR C0/CUSTODY PATHS** |
| H09 | CI lacked undefined-name correctness checks | **CLOSED** |
| H10 | Dependency provenance could be further strengthened | **DEFERRED / NON-BLOCKING** |
| H11 | Execution documentation contained stale/manual custody instructions | **CLOSED** |
| H12 | C0 A→B handoff required manual Dataset handling | **CLOSED IN IMPLEMENTATION** |
| H13 | C1 bootstrap Dataset identity was not API-bound | **CLOSED IN IMPLEMENTATION; RECEIPT EXECUTION OPEN** |
| H14 | Stage start could occur from stale local main | **CLOSED** |

## 3. Kaggle Dataset custody

Implemented in:

- `src/hispa/kaggle/storage.py`;
- `src/hispa/cli/v5_kaggle.py`;
- `src/hispa/artifacts/v5_custody.py`;
- `src/hispa/cli/v5_custody.py`.

The custody state machine now requires:

1. deterministic Dataset handle;
2. repeated absence probes before the only permitted create request;
3. no blind upload retry after ambiguous acknowledgement;
4. immutable Dataset version 1;
5. exact-version independent download;
6. recursive canonical inventory;
7. per-file SHA-256 comparison;
8. fail-closed rejection of missing, unexpected or changed bytes;
9. safe public `kaggle_dataset_receipt.json`;
10. binding of the Kaggle receipt to `custody_receipt.json`;
11. fresh-clone public/private custody audit before successor authorization.

Kaggle Dataset creation requests privacy. Because the external API result is not
treated as a cryptographic privacy proof, the pre-release runbook additionally
requires an independent confirmation that the Dataset is private in Kaggle.

## 4. C1 bootstrap substrate

The two locked C1 input files remain:

- `collector_training_derived.hdf5`
  - SHA-256: `6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa`
- `bootstrap_training_manifest.json`
  - SHA-256: `dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493`

`src/hispa/governance/v5_inputs.py` requires the tracked receipt to contain
exactly these two files, version 1, with the locked hashes.

C1 is gated in three places:

- stage registry required files;
- `qa_v5 --stage c1`;
- the generated C1 notebook before `/kaggle/input` discovery.

The read-only operator planner now uses the same semantic receipt validation
before reporting C1 `READY`. It also enforces the pre-release storage/C1-receipt
gate before it can recommend release certification, so the machine-readable
operator path matches the authoritative execution guide.

## 5. C0 transport recovery

C0 runtime measurement is separated from storage transport.

If Session A captures a valid candidate but private Dataset creation fails,
`HISPA_C0_STORAGE_JSON` records:

- `storage_stage=c0_a`;
- the deterministic `storage_run_id`;
- preserved candidate path;
- intended receipt path.

Storage can be retried without runtime recapture using:

`python -m hispa.cli.v5_kaggle finalize-c0-a ...`

The command revalidates the preserved candidate against the C0 contract before
creating or adopting the deterministic version-1 Dataset.

After a valid Session-B comparison, review storage can be retried with:

`python -m hispa.cli.v5_kaggle finalize-c0-review ...`

This command:

- CRC-tests the review ZIP;
- requires the exact three-file review inventory;
- verifies the SHA-256 sidecar;
- recomputes the A/B comparison from the preserved candidates;
- requires `RUNTIME_EXECUTION_BASELINE_MATCH`;
- performs no runtime recapture;
- creates/adopts and independently verifies the exact version-1 Dataset.

## 6. Git delivery recovery

Public evidence delivery already supported lost push-acknowledgement recovery.

Custody delivery now has equivalent recovery semantics:

- exact parent must equal recorded base;
- changed files must equal the two-file custody allowlist;
- exact expected commit message;
- no subsequent local changes;
- remote ancestry checked;
- re-push only if the remote still equals the recorded base;
- final remote commit identity verified.

A Git transport failure does not require rerunning science.

## 7. Secret and public-artifact firewall

Public V5 delivery rejects private/scientific binary formats including:

- HDF5;
- PyTorch/checkpoint formats;
- NumPy arrays/archives;
- pickle;
- safetensors;
- ONNX;
- ZIP/TAR archives.

It also rejects common GitHub/Kaggle credential markers and live secret values.

Kaggle API credentials are confined to no-science storage/finalization
subprocesses. GitHub credentials are reacquired only for the custody push
subprocess and removed from the child environment afterward.

## 8. Operator/preflight integrity

`src/hispa/operator/registry.py` defines one exact authorization boundary per
stage.

This correctly handles the intermediate G0 state between G0B and G1 rather than
inferring execution legality only from the nominal registry successor.

`qa_v5` now fails before execution when:

- current stage authorization is false;
- successor authorization is already true;
- locked-test access is not false;
- protocol lock is not true;
- reviewed prerequisite artifacts are absent;
- release/runtime attestation is stale or malformed;
- C1 input receipt is not semantically exact;
- local HEAD differs from `origin/main`;
- working tree is dirty.

The operator planner validates release/runtime attestations rather than checking
only file presence.

## 9. Portable pre-release auditor

`scripts/v5_pre_release_audit.py` provides one no-science validation command.

It requires:

- successful fetch of `origin/main`;
- clean starting tree;
- starting HEAD equal to `origin/main`;
- `compileall`;
- Ruff F821/F822/F823;
- repository validator;
- full pytest suite;
- deterministic execution-notebook regeneration;
- deterministic release-certification-notebook regeneration;
- zero generated diff;
- `git diff --check`;
- final HEAD equal to `origin/main`;
- final clean tree.

The audit refuses to write its optional output inside the repository.

GitHub CI now invokes this full audit on `main` and manual workflow runs while
pull requests keep the portable component checks.

## 10. GitHub Actions validation state

Repository Actions history was inspected through the GitHub API.

The workflow runs are being created, but the available runs complete with:

- `conclusion=failure`;
- `runner_id=0`;
- no job steps.

This behavior is present throughout the available workflow history, including
runs predating the final hardening changes. Therefore no Python/test failure can
currently be inferred from Actions.

**Interpretation:** GitHub Actions runner allocation/account execution is an
external validation blocker. It must be resolved or the same
`scripts/v5_pre_release_audit.py` command must be executed from a clean local
or other trusted CI environment before source freeze.

Do not record the portable suite as PASS until an actual execution completes.

## 11. Generator/notebook consistency

Static parity review confirms:

- C1 generator and notebook validate the committed C1 input receipt before
  input discovery;
- C0 generator and runtime notebook both emit deterministic storage retry
  metadata;
- custody generator and notebook both scope GitHub/Kaggle credentials and bind
  the verified Dataset receipt;
- the generated scientific notebooks remain output-free in Git.

Final executable parity is still required through the pre-release auditor's
regeneration + zero-diff check.

## 12. Current release blockers

### P0 implementation defects

**None currently identified by the source-level audit.** The final operator-ordering
audit also closed the case where `v5_operator plan` could recommend release
certification before the mandatory storage canary/C1 input receipt gate.

### Mandatory external validation still open

1. execute `scripts/v5_pre_release_audit.py` successfully in a trusted clean
   environment;
2. execute `KAGGLE_V5_STORAGE_CANARY.ipynb` on real Kaggle;
3. confirm nested recursive upload/download and exact version-1 byte equality;
4. confirm created Datasets are private;
5. provision the locked C1 two-file Dataset;
6. independently review and commit its exact receipt;
7. rerun the complete pre-release audit after that governance input is committed;
8. confirm zero diff / clean tree;
9. freeze source;
10. only then run the no-data release certification.

## 13. Execution sequence after final validation

`pre-release portable audit PASS`
→ `live storage canary PASS`
→ `C1 input receipt reviewed + committed`
→ `final portable audit PASS`
→ **SOURCE FREEZE**
→ release certification
→ independent release approval
→ C0-A
→ C0-B
→ independent runtime approval
→ C1
→ C2
→ C3
→ D1
→ G0A
→ G0B / G0
→ G1
→ G2 seeds 17 and 29
→ G3
→ G4 only if G3 PASS.

Seed 43 remains unopened. Locked-test access remains false throughout this
mechanism pilot.

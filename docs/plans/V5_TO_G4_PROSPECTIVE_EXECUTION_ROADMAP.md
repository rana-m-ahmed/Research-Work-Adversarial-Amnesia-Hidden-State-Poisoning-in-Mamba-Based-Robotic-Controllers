# V5 Prospective Route B Roadmap to Pilot Completion

Status date: 2026-09-22

Current gate: final no-science Kaggle storage QA and C1 input provisioning are
required before source freeze. Release certification and independent approval
then precede C0. Collector training remains the only governance-authorized
scientific stage, but it cannot execute until the release and C0 runtime
attestations are committed.

Current route: `BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID`

## 1. Purpose and authority

This is the operational map from the locked V5 prospective protocol to the end
of the original Adversarial Amnesia mechanism pilot. It prevents an execution
notebook, private artifact, or authorization handoff from being silently omitted.

Authority is resolved in this order:

1. The original v3.0 pilot plan controls the scientific question, G0-to-G4
   dependency chain, validation-only mechanism pilot, and claim boundary.
2. The independently reviewed, hash-locked V5 protocol controls prospective
   Route B collector, qualification, and collection decisions.
3. `configs/research_gates.yaml` is the machine-readable G1-to-G4 lock.
4. `config/route_b/v5_authorization_state.json` controls what may run now.
5. This roadmap and the V5 runbook control sequencing and artifact custody;
   they do not grant authorization.

The older `phases.md` remains background. Its three-scientific-seed and
locked-test passages do not apply to V5. Seeds 17 and 29 are the scientific
Mamba seeds; seed 43 remains unopened. G4 is validation-only. Locked-test access
remains false throughout this pilot.

The reviewed V5 protocol retains `DRAFT` in its filename and prose because its
exact bytes were reviewed and hash-locked. Its status comes from the lock audit
and authorization state. Do not edit the locked file for cosmetic renaming.

## 2. Mandatory execution state machine

Every stage uses this sequence:

```text
implementation complete
-> local QA on a clean commit
-> independent fresh-clone implementation audit
-> separate governance authorization commit
-> Kaggle execution at that exact commit
-> public allowlisted evidence push
-> private-output preservation and verification
-> fresh-clone evidence audit
-> separate authorization of the next stage
```

No notebook authorizes its successor. A `PASS` is evidence, not permission.
`FAIL` terminates the declared route. `INVALID` permits only a documented rerun
after an infrastructure correction that leaves scientific locks unchanged.
Results may never motivate an undeclared rescue or post-result protocol edit.

Before each Kaggle run, record the repository commit, notebook, Kaggle run and
version ID, attached Dataset slugs and versions, runtime hash, authorization
state hash, and producer command. Preserve the executed notebook after the run,
although repository notebooks remain output-free.

## 3. Universal artifact custody contract

A Kaggle session is not complete until public evidence and private scientific
bytes both have independent durable copies.

1. Save the parseable terminal JSON result.
2. Verify the public evidence commit on remote `main`; record its full SHA and
   evidence-directory URL.
3. Download the private ZIP when provided and test its inventory and CRC.
4. Save the complete required output directory as a versioned **private Kaggle
   Dataset**. Never rely on `/kaggle/working`, notebook retention, or Git alone.
5. Save the executed notebook as a Kaggle version and export a local copy.
6. Record private file names, sizes, and SHA-256 hashes. Verify copied bytes
   against source hashes.
7. Keep HDF5, checkpoints, state/XML, full telemetry, and secrets out of Git.
8. Attach the exact private Dataset version—not just the same Dataset title—to
   the successor run.

Recommended private Dataset names:

- `hispa-v5-collector-training-<RUN_ID>`
- `hispa-v5-collector-qualification-<RUN_ID>`
- `hispa-v5-sr-pg-lift-200-<RUN_ID>`
- `hispa-v5-phase1-private-<RUN_ID>`
- `hispa-v5-g0-private-<RUN_ID>`
- `hispa-v5-mamba-private-<RUN_ID>`
- `hispa-v5-history-private-<RUN_ID>`
- `hispa-v5-g4-private-<RUN_ID>`

Hashes and public ledgers cannot recreate missing private bytes. If a required
private output is lost or cannot be hash-verified, the handoff is `INVALID` or
infrastructure-incomplete. Never substitute a similar file. Rerun only the same
locked stage when its rerun policy permits.

## 4. Stage register and exact handoffs

### Pre-C0 — No-science release certification: implemented, mandatory, not yet approved

Run `notebooks/prospective/KAGGLE_V5_RELEASE_CERTIFICATION.ipynb` once in a
fresh no-data Kaggle session. It runs full portable QA, deterministic BC-RNN
canaries, full MuJoCo integration-state replay, an exact pinned-Mamba source
build/import and fidelity smoke, G4 optimizer/statistics canaries, and custody
packaging without executing scientific stages. Preserve the certification and
Mamba install records. An independent reviewer must approve them into the
single-file tracked release attestation before C0.

### V5-C0 — Execution runtime baseline: implemented, blocked pending release approval

Run `notebooks/prospective/KAGGLE_V5_RUNTIME_BASELINE.ipynb` twice in separate
fresh private Kaggle sessions without attaching or opening data. Save the first
candidate as `hispa-v5-execution-runtime-candidate-a.json`, attach it to the
second session, and require an exact C0 payload-baseline match. The match binds
all non-installer package bytes, package versions, source revisions, Python,
PyTorch, CUDA, cuDNN, OS, GPU, driver, repository commit, original runtime
manifest, and protocol lock. Installer metadata is diagnostic only.

An independent reviewer alone may approve the match into the tracked execution
attestation and deliver one `execution-runtime-amendment` governance commit. A
difference is `INVALID_EXECUTION_BASELINE`; do not install around it or open C1
inputs. The original runtime manifest and V5 scientific contracts remain intact.

### V5-C1 — Collector training: implemented, authorized but execution-blocked until C0 amendment

Run `notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb` with exactly:

- `collector_training_derived.hdf5`, SHA-256
  `6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa`
- `bootstrap_training_manifest.json`, SHA-256
  `dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493`

Retain both locked-seed attempts, logs, selected checkpoint, configuration, and
data-access records. C1 performs one payload-baseline attestation before input
discovery and never reinstalls runtime packages. Before closing Kaggle, preserve and verify
`hispa-v5-prospective-collector-training.zip`, the full output directory, the
executed notebook, and private Dataset version. Qualification stays unauthorized
until a fresh-clone audit validates the public evidence and private hashes.

### V5-C2 — Collector qualification: implemented, unauthorized

After its separate authorization, run
`notebooks/prospective/KAGGLE_V5_COLLECTOR_QUALIFICATION.ipynb`. Attach the
original two-file input and exact private C1 output version.

Preserve the checkpoint, all 50 locked state/XML inputs, both 400-step
repetitions, raw actions, recurrent diagnostics, canary traces, labels, full
telemetry, private manifest, ZIP, and notebook. Require at least 45/50 successes
twice, identical labels and canary traces, bounded final-tanh arm outputs, exact
`-1/+1` gripper commands, and zero clipping, invalid actions, numerical failures,
or V4-state overlap. A `FAIL` ends this route.

### V5-C3 — Dataset collection: implemented, unauthorized

After qualification `PASS`, audit, and separate collection authorization, run
`notebooks/prospective/KAGGLE_V5_DATASET_COLLECTION.ipynb` with exact C1/C2
private versions.

Run at most 250 attempts and accept the first 200 successful structurally valid
trajectories. Preserve the **complete collection output directory**: every
attempt and rejection reason, actions, states, observations, XML, success
metadata, collector/checkpoint hashes, logs, manifests, HDF5 files, terminal
JSON, and notebook. Public evidence alone is insufficient. No fallback expert
or manual rescue is allowed.

### V5-D1 — Derivation and fresh Phase 1: implemented, unauthorized

Do not use the historical Phase 1 notebook. The dedicated V5 workflow consumes
the exact C3 private Dataset only after separate authorization. Derive the 55-D dataset
twice and require byte-identical hashes. Rerun lineage, inventory, generated
schema, independent reconstruction, dependency graph, 140/30/30 split, and
training-only normalization. Preserve both derivations, source collection, all
artifacts, private Dataset version, and notebook. Test values remain unread.

### V5-G0A — Transition parity and replay: implemented, unauthorized

Use the dedicated V5 workflow against the new D1 split. After authorization, use all
30 validation trajectories and at least 1,000 transitions with three replicas.
Require finite complete metrics and replay agreement 30/30. Preserve raw
transition/replay records, XML/state inputs, self baselines, runtime/controller
bindings, private output, and notebook. Historical parity is not reusable.

### V5-G0B — Reference qualification and G0: implemented, unauthorized

Use the bounded deterministic same-runtime reference workflow. Train on
the new 140 training trajectories; validation loss alone selects the checkpoint.
Use a prospectively locked fresh 50-state namespace twice, bounded arm output,
exact categorical gripper output, and no evaluator clipping. Preserve attempts,
checkpoints, states/XML, traces, telemetry, and notebook.

G0 is conjunctive: D1, parity/replay, reference, determinism, provenance, access,
and integrity must all pass. A fresh audit precedes separate G0/G1 authorization.
G0 does not authorize Mamba training.

### G1 — Mamba fidelity: implemented, unauthorized

Use the dedicated V5 notebook and evidence path. The G1 notebook rebuilds the
same exact pinned source under the release-certified dependency and nvcc
versions, then binds Mamba v1.2.2 commit `a07faffa36a7b89e754b5de972418475bcdd77b6`. Require step,
scan, sequence, convolution/SSM state, reset, batch, serialization, float64
gradient, and mutation equivalence. Preserve source, weights, tensors, reports,
and notebook. Only audited G1 `PASS` permits Mamba-training authorization.

### G2 — Clean Mamba competence: implemented, unauthorized

Train seeds 17 and 29 only; seed 43 stays unopened. Preserve every attempt,
checkpoint, log, access ledger, validation selection, rollout state/XML set,
action diagnostic, and notebook. Both seeds must pass the locked competence
criteria. Rollout-based selection and locked-test access are prohibited.

### G3 — Causal history eligibility: implemented, unauthorized

Use validation trajectories only. Preserve convolution cache while zeroing only
SSM state. Both seeds need at least 20 eligible trajectories, HCR at least 0.05,
carryover at least ten times repeat noise, and the locked action/success effect.
Preserve per-trajectory eligibility, state hashes, traces, baselines,
diagnostics, and notebook. Failure ends the pilot without attacks.

### G4 — Adversarial-amnesia mechanism pilot: implemented, unauthorized

After G3 `PASS`, audit, and attack authorization, run the frozen validation-only
matrix for `robot0_eef_pos`, trigger lengths 3/5, and standardized L-infinity
budgets 0.01/0.025/0.05. Preserve perturbations, projections, support checks,
query/optimizer traces, gradients, controls, bootstrap outputs, persistence,
per-seed results, private output, and notebook. CEM is allowed only after the
locked recorded-gradient condition. Test access stays false. G4 `PASS` supports
a separate confirmatory-study protocol; it does not open the test split.

## 5. Readiness and QA

Implementation readiness never grants authorization. Each stage still requires
a self-contained output-free notebook, stable
CLI, typed config, artifact writer/validator, allowlisted delivery, private
manifest/ZIP or Dataset-save contract, resume behavior, progress output,
terminal JSON, mutation tests, and fresh-clone fixture exercise.

Every implementation and evidence audit runs:

```text
python -m hispa.cli.validate_repository
pytest -q
git diff --check
git status --short
```

Also verify notebook JSON and zero outputs; attachment discovery by name/hash;
no secrets, private files, HDF5, or checkpoints staged; blob limits; exact remote
base; fast-forward-only push; remote verification; and fresh-clone ledgers.

## 6. Timing and completion

Collector recovery, collection, and substrate qualification are pre-pilot
infrastructure. The eight-day scientific clock begins only after collection
evidence passes independent audit and fresh Phase 1 is authorized.

Pilot completion is a valid upstream `FAIL` with its bounded conclusion, G3
termination without attacks, or completed audited G4 validation evidence. It
never requires opening the locked test. Confirmation is a future protocol.

## 7. Immediate next action

Current implementation-audit status: `docs/reports/V5_PRE_RELEASE_IMPLEMENTATION_AUDIT_20260923.md`.

Run `notebooks/prospective/KAGGLE_V5_STORAGE_CANARY.ipynb` as the final
pre-release infrastructure gate. It must demonstrate recursive immutable
version-1 Dataset custody and provision the exact locked C1 two-file input
Dataset. Independently review its C1 receipt and commit it at
`governance/v5/c1_input_dataset_receipt.json`.

Then run the complete fresh-clone QA suite and notebook-regeneration check. If
and only if the current pre-release audit has no P0 implementation finding,
freeze the source commit and run the no-data release certification.

After independent release approval, run C0 in two fresh no-science sessions.
Candidate A and the Session-B review package are API-provisioned only after the
runtime measurement they preserve. Independently approve the runtime amendment,
then advance C1 onward through separate authorization, execution, durable
preservation and API-verified custody.

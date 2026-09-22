# Antigravity Execution Handoff — HiSPA V5 Prospective Route B

Status date: 2026-09-22

Execution release remains ON HOLD. The dedicated downstream route is now
implemented, but the next permitted cloud action is the **no-science release
certification**, not C0 or any scientific stage. C0 is blocked until the
certification result is independently approved and committed as the tracked
release-certification attestation.

## 1. Purpose and repository identity

This handoff transfers **execution and evidence analysis only** to Antigravity.
It does not transfer authority to change protocol, scientific configuration,
gate state, or governance.

Use only this repository and remote:

```text
local: D:\research-work\hispa-robotics-v3
remote: https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git
branch: main
```

Do not execute V5 from `D:\research-work\ResearchWork-on-Mamba-HSPA-Robotics`.
It is a separate, older repository with different history, documents,
configuration, artifacts, and remote. Evidence must never cross repositories.

Before work, run:

```text
git fetch origin main
git status --short
git rev-parse HEAD
git rev-parse origin/main
python -m hispa.cli.validate_repository
python -m hispa.cli.qa_v5 --stage c0
git diff --check
```

Proceed only when the tree is clean, `HEAD` equals `origin/main`, and all
validation commands pass. The V5 execution-roadmap baseline is commit
`7e20c10fafbc3ab304cc8d6261997b4be052507f`; current `main` must contain it.

## 2. Controlling documents and conflict resolution

Read these before taking action, in this order:

1. `AGENTS.md`
2. `docs/plans/Adversarial_Amnesia_HiSPA_Amended_Pilot_Plan_v3.0.md`
3. `protocol/v5.0-draft/HiSPA_Route_B_RePilot_Protocol_v5.0_DRAFT.md`
4. `config/route_b/v5_authorization_state.json`
5. `docs/plans/V5_TO_G4_PROSPECTIVE_EXECUTION_ROADMAP.md`
6. `docs/V5_PROSPECTIVE_COLLECTOR_RUNBOOK.md`
7. `docs/V5_PILOT_EXECUTION_GUIDE.md`

The original v3.0 plan controls the scientific question and gate boundaries.
The hash-locked V5 protocol controls the prospective collector route.
`configs/research_gates.yaml` controls G1–G4 values. The authorization state
controls what can run. The roadmap/runbook control operational and artifact
custody requirements. The V5 protocol’s `DRAFT` filename/prose is intentional:
its exact reviewed bytes are locked and must not be edited.

The older `docs/plans/phases.md`, old Phase 1/Phase 2 runbooks, and V4 Route B
runbook are historical references only. They do not authorize V5 execution.

## 3. Current authorization boundary

At handoff, the authorization state is:

```text
collector_training_authorized = true
collector_qualification_authorized = false
collection_authorized = false
phase1_authorized = false
parity_authorized = false
reference_authorized = false
g0_authorized = false
g1_authorized = false
training_authorized = false
history_authorized = false
attack_validation_authorized = false
test_access_authorized = false
```

A fresh no-data release-certification session and its independent tracked
approval are required before V5-C0. V5-C0 is then the required two-session
non-scientific runtime-baseline exercise and must complete before the currently
authorized V5-C1 collector training can begin.
Do not run V5-C2, V5-C3, old V4 notebooks, old Phase 1/Phase 2 notebooks,
Mamba training, history diagnostics, attacks, or any test-split workflow.

## 4. Required release certification, then C0, then V5-C1

First run `notebooks/prospective/KAGGLE_V5_RELEASE_CERTIFICATION.ipynb` once in
a fresh no-data Kaggle session with Internet, exactly two T4 GPUs and only
`GITHUB_TOKEN`. Preserve the untouched certification JSON, Mamba install JSON,
and certification artifacts. An independent reviewer must create and push the
single-file release-certification approval commit. A fresh clone must pass
`python -m hispa.cli.v5_release audit` and
`python -m hispa.cli.qa_v5 --stage c0`.

Only then run `notebooks/prospective/KAGGLE_V5_RUNTIME_BASELINE.ipynb` twice in fresh
private Kaggle sessions. Preserve Session A's candidate using the required
`hispa-v5-execution-runtime-candidate-a.json` filename and attach it to Session
B. A Session-B payload match permits an independent reviewer to approve the
tracked execution attestation and make the one separate governance-only
`execution-runtime-amendment` commit. No data may be attached or opened in C0.
Session B also emits a CRC-checked `hispa-v5-c0-review-bundle.zip` and SHA-256
sidecar containing both candidates and their comparison; preserve its complete
output with **Save Version**. The retired
`hispa-v5-runtime-reconciliation.json` diagnostic is not an attestation input.

Do not run C1 until `governance/v5/execution_runtime_attestation.json` is
present, reviewed, committed, and validates. This is the only permitted runtime
reset. The original metadata-inclusive runtime manifest stays immutable.
At this handoff revision that tracked file is absent, so C1 is execution-blocked
even though its governance authorization flag is true. `qa_v5 --stage c1` must
return `PASS` before C1 is launched.

Run exactly this output-free notebook:

```text
notebooks/prospective/KAGGLE_V5_COLLECTOR_TRAINING.ipynb
```

Kaggle requirements:

- fresh private Kaggle session;
- Internet enabled;
- two Tesla T4 GPUs;
- only one secret, `GITHUB_TOKEN`, with repository read/write scope;
- one private Dataset, attached at any mount depth, containing exactly the two
  required files below.

Required private input identity:

| Filename | SHA-256 |
| --- | --- |
| `collector_training_derived.hdf5` | `6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa` |
| `bootstrap_training_manifest.json` | `dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493` |

The notebook clones/fast-forwards `main`, installs and attests the pinned stack,
verifies inputs twice, executes the two locked training attempts, validates the
result, and pushes only allowlisted public evidence. It emits one parseable
terminal JSON result. Do not alter or run cells out of order. Do not expose,
print, store, or commit the token.

The C1 bootstrap never reinstalls packages. It attests normalized executable
payload hashes, package versions, direct source revisions, Python, CUDA, GPU,
driver, and OS before input discovery. Installer metadata is diagnostic only.
The reviewed C0 source commit is an ancestor requirement; the exact C1 commit
is separately recorded in the run manifest. Any material drift stops before
data access and cannot be repaired from inside C1.

## 5. Mandatory result custody before Kaggle ends

The public evidence commit is necessary but insufficient. Before ending the
session, complete every item:

1. Save the terminal JSON result exactly as produced.
2. Verify the pushed evidence commit on remote `main`; record its full SHA and
   evidence-directory URL.
3. Download `hispa-v5-prospective-collector-training.zip` and test its CRC and
   inventory. Do not rename or unpack-and-repack it before verification.
4. Save the complete private output directory
   `/kaggle/working/hispa-v5-prospective-collector-training` as a versioned
   private Kaggle Dataset. Recommended name:
   `hispa-v5-collector-training-<RUN_ID>`.
5. Confirm the private version contains both training attempts, full logs,
   selected checkpoint, private manifest, configuration/runtime bindings, and
   every file listed by the private artifact ledger.
6. Save the executed notebook as a Kaggle version and export one untouched copy.
7. Record a handoff record with Kaggle run/version ID, repository commit, public
   evidence commit, private Dataset slug/version, private filename, byte size,
   and SHA-256 hash.

The private output includes `private_handoff.json`. In a fresh clean clone,
use it, the unmodified archive and sidecar, and the mounted private Dataset to
create and audit a public custody receipt. Push only that receipt with
`python -m hispa.cli.v5_custody push`. The later collector-qualification
authorization checks that its receipt binds the exact public training decision.

If private output is absent, unreadable, incomplete, or hash-mismatched, report
`INVALID` or infrastructure-incomplete. Do not substitute a similar file,
regenerate a manifest, modify the run, or proceed to qualification.

## 6. Evidence analysis and escalation

After the run, inspect and independently audit public evidence without changing
anything. Report only:

- terminal decision and run ID;
- public evidence commit and remote verification;
- private Dataset slug/version and preservation-checklist outcome;
- every detected failure, `INVALID`, hash mismatch, missing artifact, or
  incomplete ledger.

Do not make governance changes. A training `PASS` does not authorize
qualification. Qualification may begin only after an independent fresh-clone
audit validates training evidence and a separate governance-only commit changes
the appropriate authorization field.

`FAIL` ends the selected collector route. `INVALID` permits a rerun only after a
documented infrastructure repair that leaves protocol, input identity,
configuration, authorization ordering, and decision rules unchanged. Never add
a fallback, tune after results, reuse a historical V4 checkpoint, or access
validation/test data outside the authorized contract.

## 7. Future implementation rule

Fresh V5 Phase 1, V5 parity/replay, V5 reference/G0, and all G1–G4 execution
workflows are deliberately **not execution-ready**. Existing low-level modules
are not authorization to execute them.

Before a later stage is authorized, first implement a self-contained output-free
notebook, stable CLI, typed configuration, artifact writer and validator,
private-output custody contract, allowlisted delivery, resume behavior, terminal
JSON, and mutation/fresh-clone tests. Then follow:

```text
implementation -> clean local QA -> independent implementation audit
-> separate governance authorization -> Kaggle execution -> public evidence push
-> private artifact custody -> fresh-clone evidence audit -> next authorization
```

The fixed future scientific boundary is:

- G1/G2 scientific seeds are 17 and 29 only; seed 43 remains unopened.
- G3 uses validation trajectories only and preserves convolution cache while
  resetting SSM state only.
- G4 is validation-only for `robot0_eef_pos`, trigger lengths 3/5, budgets
  0.01/0.025/0.05, with locked projected-Adam and matched controls.
- Locked-test access remains false throughout this mechanism pilot.

## 8. Non-negotiable prohibitions

- No new repository, branch, tag, merge, rebase, force push, or archive branch.
- No modifying an immutable V4 failure, historical evidence, or V5 lock.
- No synthetic/mock gate evidence, hidden evaluator clipping, unbounded arm
  action head, stochastic inference in deterministic qualification, or silent
  fallback.
- No direct Git storage of private HDF5, checkpoints, states/XML, or secrets.
- No test observations, actions, states, rewards, successes, normalization,
  selection, training, or attacks before a future explicit authorization.

## 9. Completion condition for this handoff

The next handoff is complete only when C0 produces the reviewed amendment or
V5-C1 yields `PASS_PENDING_CUSTODY`/`FAIL_PENDING_CUSTODY` followed by a
fresh-clone custody audit. In every case, stop after reporting the result. Do not advance the gate.

The notebook prints the exact `private_dataset_root`. Save that entire
directory as one versioned private Kaggle Dataset; file hyperlinks are
convenience only. Use `docs/V5_PILOT_EXECUTION_GUIDE.md` for the current
source-bound receipt and successor-input procedure.

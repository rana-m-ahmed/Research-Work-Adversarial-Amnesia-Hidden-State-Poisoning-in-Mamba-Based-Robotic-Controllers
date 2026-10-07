# V5 Pilot Execution Guide

Status date: 2026-10-03

Execution release: **ON HOLD FOR MANAGED SETUP VERIFICATION AND FRESH RELEASE CERTIFICATION**. The scientific
C0-G4 implementation is present. Before source freeze and release certification,
the live Kaggle storage canary must pass and the two locked C1 bootstrap files
must be provisioned as an API-created, byte-verified private Dataset with its
receipt committed at `governance/v5/c1_input_dataset_receipt.json`.

Active branch: `main`

## Current B capture review (2026-10-04)

The submitted B notebook completed its Python cells but emitted
`INVALID_EXECUTION_BASELINE`. It does not authorize C1. The differing package
was EGL-probe: modern CMake includes random build identifiers in its installed
`CMakeConfigureLog.yaml`. Those diagnostic identifiers are normalized while
all executable bytes and full payload hashing remain intact. Old A/B files
remain historical evidence; the unavailable original A build prevents proving
its binary equivalence retrospectively.

Managed setup now builds and imports evdev/EGL-probe twice and compares every
installed payload file before downloading CUDA. A mismatch fails early and
saves file-level differences. This is a setup check, not C0 approval. All twelve
managed workers report a separate `HISPA_MANAGED_STAGE_JSON` outcome; INVALID
or a missing terminal result returns a nonzero exit code. Completed scientific
PASS/FAIL with custody pending remains distinct from execution failure. A
scientific FAIL remains final and must not be retried. All ten scientific producer entry points reject a new attempt before private input access when a finalized FAIL is present; read-only audits and custody recovery remain available.

Native wheels and build diagnostics are automatically bundled outside Git in
`/kaggle/working/hispa-v5-native-support-NNN.zip`. Cell progress, redacted logs,
terminal results and a native support archive are kept under
`/kaggle/working/hispa-v5-progress/<stage>/<session>/`. These diagnostic files do
not replace scientific artifacts or custody receipts. Download through Kaggle's
Output files panel if a notebook link fails. Save Version with outputs before
the session ends; files in an ended unsaved session cannot be reconstructed.

The wider reliability audit remains open. C1 same-run training continuation and
finalization-only recovery now pass isolated CPU fault tests using the real
stage writers and audits, with a surrogate policy and authority. The recovery
flags are explicit: `--resume` continues only the original unfinished run;
`--resume --finalize-only` requires both completed sealed attempts, verifies
existing outputs without overwriting them, and performs no training. Both
require the original run ID, unchanged source/runtime/protocol/inputs and the
complete original private payload. Finalized PASS/FAIL/INVALID runs cannot
reopen. This implementation awaits pinned Kaggle qualification and is not cleared for scientific execution.
G2/G0B stage recovery, recovery after final manifest/ledger interruption,
immutable runtime reuse, measured resource limits and full-route integration
remain pending. Local files still require durable output export. Do not infer
whole-pilot readiness from a test count. The next eventual cloud step is fresh
no-data release certification of the delivered source, followed by independent
release approval and fresh C0 A/B comparison. C1 stays blocked until those
reviews succeed.

## Current Kaggle image mitigation (2026-10-03)

The current repair explicitly selects GCC/G++, supplies the relocated managed
Python headers, and compiles/loads a Python extension plus a C++ executable
before installing large CUDA wheels. Checksum-verified evdev 2.0.0 and
EGL-probe 1.0.2 archives are built into local wheels and imported first.
All twelve managed launchers, dependency builds and pinned Mamba use the same
validated build environment. Existing dependency pins and payload hashing
remain mandatory. Numbered verbose logs and diagnostic sidecars remain outside
Git. Pip bytecode generation and runtime bytecode writes are disabled to avoid
installation-time bytecode variation; executable files are still hashed.

If the failed release session is still open, copy the single code cell from
`notebooks/recovery/HISPA_V5_SETUP_RECOVERY.ipynb` into a new cell at the bottom
of that **same running notebook**. Enable only `GITHUB_TOKEN`; retain Internet,
T4 x2 and no attached data. Do not rerun either original installation/execution
cell. The recovery checks the clean main clone, fast-forwards it, refuses changed
dependency pins, verifies every recorded CUDA payload hash before reuse, builds
native packages, checks all imports and runs arithmetic on each T4. It never
overwrites prior logs, reinstalls a verified CUDA package, emits `prepared.json`,
or approves a release. Download the numbered recovery JSON and preserve the
whole managed directory/logs. `SETUP_RECOVERY_PASS` only verifies repaired setup.
An invalid CUDA payload requires preserving the session and diagnosing it;
recovery refuses automatic repair of a corrupt/incomplete CUDA installation.

Live Kaggle repair remains unverified until that recovery output is reviewed.
The full forced pinned Mamba build and release canaries then require a **fresh**
no-data release-certification session. Portable/CPU Linux checks cannot certify
GPU compilation or substitute for independent release and C0 approvals.

On the current Python 3.13 / Torch 2.11 image, use the tracked
`KAGGLE_V5_MANAGED_RELEASE_CERTIFICATION.ipynb` first. The earlier F00–F05
notebooks used the host interpreter; their saved runtime had Python 3.12.13
and Torch 2.10.0+cu128. Copying those installers onto the current image does
not restore that interpreter. The managed launchers download the fixed
CPython 3.12.13 standalone archive, verify its SHA-256 before extraction,
create an isolated environment outside Git, install Torch 2.10.0+cu128 and
source-pinned robotics dependencies, and execute the canonical tracked stage
in one child process. The Kaggle kernel may remain Python 3.13.

Use a fresh **private** notebook, Internet on, **GPU T4 x2**, no Datasets,
and enable only `GITHUB_TOKEN` with repository access. Import the managed
release notebook and run its two code cells once, in order. Leave the
Notebook Image at its current setting. Do not run the retired IMAGE_GUARDED
or original native launchers on Python 3.13. Setup requires at least 12 GiB
free working space. It preserves full installer logs under
`/kaggle/working/hispa-v5-managed/logs` and never overwrites a prior runtime.
If setup fails, preserve these logs before starting a fresh session.

Only `RELEASE_CERTIFICATION_PASS` completes this cloud check. Save Version
with all outputs, and download `hispa-v5-release-certification.json`,
`hispa-v5-mamba-install.json`, and the entire certification artifacts
folder. A prepared environment or a normally ended child process is not
a scientific PASS or permission to start C0.

The managed compatibility overlay is explicit: setuptools 80.9.0 retains
legacy build support; Hugging Face Hub 0.36.0 supports Transformers 4.57.6,
which retains the generation classes imported by pinned Mamba 1.2.2.
The old manifest and native constraints remain immutable. Actual interpreter,
package versions, source revisions and executable hashes still need a new
release-certification approval and two fresh C0 captures with independent
approval. No old runtime approval is substituted for this environment.

After release approval, use `KAGGLE_V5_MANAGED_RUNTIME_BASELINE.ipynb`
for C0 A and B. Enable `GITHUB_TOKEN`, `KAGGLE_API_TOKEN`,
`HISPA_KAGGLE_OWNER=sabahatabbas` in Kaggle Secrets. A has no attached inputs;
B attaches only the exact versioned candidate-A Dataset emitted by A.
After C0 approval, use `KAGGLE_V5_MANAGED_COLLECTOR_TRAINING.ipynb` with
only `GITHUB_TOKEN` and the reviewed private C1 input Dataset recorded in
`governance/v5/c1_input_dataset_receipt.json`. All later stages have matching
`KAGGLE_V5_MANAGED_<stage>.ipynb` launchers, but remain unauthorized.
These launchers preserve the canonical stage's input validation, allowlisted
automatic evidence commit/push, remote verification and private custody
requirements. Release certification and C0 produce review artifacts rather
than approving or committing their own governance amendments.

The managed worker receives secrets through a pipe, not files, command-line
arguments or environment variables. Its output is redacted and file links
are relayed to the notebook. Interrupting execution terminates its process
group. Preserve outputs before ending the Kaggle session; do not rerun a
scientific stage for a better result.

## 1. Authority and non-negotiable boundaries

The pilot asks whether bounded observation perturbations suppress behaviorally
relevant Mamba SSM history more than matched controls. V5 preserves the V4
failure and F01-F05 forensics and prospectively corrects the collector with a
deterministic bounded BC-RNN.

Authority order:

1. original v3 scientific question and G0-G4 dependency;
2. reviewed hash-locked V5 protocol;
3. `configs/research_gates.yaml`;
4. `config/route_b/v5_authorization_state.json`;
5. `config/v5_stage_registry.json`;
6. this guide for operation and custody.

Hardening code may change transport, custody, preflight, logging, tests and
operator ergonomics. It must not change seeds, splits, models, losses,
checkpoint-selection semantics, attack budgets, G3/G4 criteria, statistical
estimands or claim boundaries.

A valid upstream `FAIL` is a completed bounded pilot result. It must never
trigger tuning or a retry for better metrics. `INVALID` permits only a
documented infrastructure repair that leaves the scientific lock unchanged.

## 2. Authoritative route

```text
pre-release storage canary + C1 input provisioning
 -> source freeze
 -> release certification + independent approval
 -> C0 runtime baseline A/B + independent runtime approval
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

Every scientific arrow requires predecessor decision, verified private custody,
fresh-clone audit and the explicit governance transition. No notebook grants its
own successor. Locked-test access remains false throughout the mechanism pilot.

Seed 43 remains unopened; seed 43 stays unopened through every stage.

## 3. Operator and fresh-clone readiness

Use the read-only operator planner first:

```text
python -m hispa.cli.v5_operator plan
```

Before a stage:

```text
python -m hispa.cli.validate_repository
python -m hispa.cli.qa_v5 --stage <stage>
python -m pytest -q --basetemp .pytest_temp/<unique-run-name>
ruff check src tests scripts --select F821,F822,F823
git diff --check
git status --short
```

`qa_v5` now checks the exact stage authorization boundary, required reviewed
inputs, the appropriate release/runtime attestation, a clean worktree and
`HEAD == origin/main`. For C1 it also semantically validates the API-created
input Dataset receipt. A stage must not open scientific data if this preflight
does not pass. `INVALID_NOT_IMPLEMENTED` remains a hard stop and never
authorizes a fallback route.

## 4. Mandatory pre-release Kaggle storage gate

Before source freeze run:

`notebooks/prospective/KAGGLE_V5_STORAGE_CANARY.ipynb`

This notebook performs **no science**. Use a fresh private Kaggle session with
Internet and enable:

- `GITHUB_TOKEN` for private repository read access;
- `KAGGLE_API_TOKEN` for Dataset API operations.

Enable `HISPA_KAGGLE_OWNER` as a Kaggle Secret containing the exact owner slug.

The notebook:

1. installs the pinned custody client only in this no-science session;
2. creates a nested deterministic canary directory;
3. API-creates a private-requested Dataset;
4. requires immutable Dataset version 1;
5. independently downloads the exact version;
6. SHA-256 compares every expected nested file;
7. exercises the no-blind-retry storage path;
8. optionally locates the two already-locked C1 input files by exact hash;
9. API-creates and independently verifies their immutable private Dataset.

The C1 files remain exactly:

| File | SHA-256 |
| --- | --- |
| `collector_training_derived.hdf5` | `6a45407960b6048a136b79433fa745266d74b0ea11e5b01dadb26f1b97194faa` |
| `bootstrap_training_manifest.json` | `dea94497b2d05d28c25777e2fe2e29c6f367d550875c7e1afa2685b733a06493` |

The generated C1 Dataset receipt must be independently reviewed, including
confirming the Dataset is private in Kaggle, then committed unchanged as:

`governance/v5/c1_input_dataset_receipt.json`

The receipt must identify stage `c1_input`, version 1, exactly those two files,
and the locked hashes above.

### Storage failure policy

Never blindly retry a failed upload. If the client loses an acknowledgement,
the storage layer queries the deterministic slug. If version 1 exists, it is
downloaded and verified. If it does not become visible, local custody is
preserved and automatic re-upload stops. Any version greater than 1 or any byte
mismatch is invalid.

## 5. Source freeze

After the storage canary, C1 input receipt, full tests, notebook-regeneration
check and fresh-clone audit all pass, freeze the implementation commit.

After source freeze:

- no refactors;
- no dependency changes;
- no documentation cleanup;
- no scientific changes;
- no notebook regeneration changes.

Only reviewed evidence/governance commits allowed by the protocol may follow.
Any source change requires repeating release certification.

## 6. Mandatory no-science release certification

### Kaggle image selection and installation diagnostics

The reviewed scientific environment requires Python 3.12, PyTorch
`2.10.0+cu128`, CUDA runtime `12.8`, and exactly two Tesla T4 GPUs. A notebook's
`language_info.version` metadata does not select its interpreter. The locked
`numba==0.60.0` and `llvmlite==0.43.0` stack is incompatible with Python 3.13.
Release certification, C0 and prospective scientific notebook bootstraps check
Python before reading secrets or cloning. The shared runtime installer checks
the PyTorch/CUDA base and GPU configuration before calling pip.

On the current image, use the managed launchers listed below; no older Kaggle
image selection is required. They preserve the host interpreter and install
an isolated pinned Python 3.12.13 environment before executing the canonical
notebook. The canonical Python guard runs inside that environment. Native
launchers are suitable only for a separately verified compatible original
image. Notebook metadata does not change either interpreter.

References: [Kaggle notebooks](https://www.kaggle.com/docs/notebooks),
[Numba 0.60 compatibility](https://numba.readthedocs.io/en/0.60.0/user/installing.html),
and [standalone Python distributions](https://docs.astral.sh/uv/concepts/python-versions/).

Every shared bootstrap subprocess preserves its complete output in a unique
log under `/kaggle/working/hispa-v5-bootstrap-logs/`, outside Git. Pip is no
longer quiet. `INVALID_BOOTSTRAP` records the detected interpreter and the
package-specific error/log path. Preserve these logs if setup fails. Image
compatibility checks do not replace the subsequent live release canaries.

The certification bootstrap validates the reviewed C1 Dataset receipt and exactly
two Tesla T4 GPUs before runtime installation or the Mamba build. It installs
`pytest==8.4.2` and `kagglesdk==0.1.37` with `--no-deps` for the complete
portable test suite. These test tools do not use Kaggle credentials or upload
Datasets. The certification CLI also rejects a missing or invalid C1 receipt.

Run `notebooks/prospective/KAGGLE_V5_MANAGED_RELEASE_CERTIFICATION.ipynb` in one fresh
private Kaggle session with Internet, exactly two Tesla T4 GPUs, only
`GITHUB_TOKEN`, and **no Dataset attached**.

The bootstrap first emits `RELEASE_PREFLIGHT_PASS` after complete portable QA
and real MuJoCo full-state replay. A failed preflight stops before cloning or
compiling Mamba. Its JSON and full QA logs remain outside Git. This preflight
is separate from release certification and does not authorize C0.

All model captures use the adapter's generated MJCF rather than the compiled
model XML writer, whose numerical formatting can change the reconstructed
end-effector quaternion. Capture preserves current site colors at full
precision and recompiles the XML to check every numerical model array and
simulation option against the running model. Unrepresented model mutations
are rejected. Replay tolerances, dependency pins and certification schemas
remain unchanged. Linux CI reproduces the old writer's failure, passes the
repaired three-replica canary, and rejects mass/timestep mutations using the
exact pinned robotics environment.

The certification performs no V5 science. It checks repository integrity,
notebook regeneration, deterministic BC-RNN behavior, MuJoCo state replay,
the exact pinned Mamba build/fidelity path, G4 canaries and private-custody
packaging.

A usable result must emit `RELEASE_CERTIFICATION_PASS`. Preserve the untouched
release JSON, Mamba-install record and certification artifacts. This PASS does
not itself authorize C0.

The independent reviewer then uses:

```text
python -m hispa.cli.v5_release approve --certification <release.json> --mamba-install-record <mamba-install.json> --runtime-candidate <certification_artifacts/c0_candidate.json>
python -m hispa.cli.v5_release push-approved --base-commit <CERTIFIED_COMMIT>
```

The approval commit must be the direct, single-file child of the certified
commit and may change only
`governance/v5/release_certification_attestation.json`.

Then require:

```text
python -m hispa.cli.v5_release audit
python -m hispa.cli.qa_v5 --stage c0
```

## 7. C0 runtime baseline

Run `notebooks/prospective/KAGGLE_V5_MANAGED_RUNTIME_BASELINE.ipynb` twice in fresh
no-science Kaggle sessions with Internet and exactly two Tesla T4 GPUs.

### Session A

The notebook captures candidate A **before** installing storage tooling. Only
after capture is immutable does it use `KAGGLE_API_TOKEN` and
`HISPA_KAGGLE_OWNER` to API-create and independently verify the private
candidate-A Dataset as version 1.

If Dataset transport fails, candidate A remains the valid infrastructure
capture. Retry storage only; do not recapture the runtime merely because
the Dataset API or network failed. The terminal `HISPA_C0_STORAGE_JSON`
includes the exact `storage_stage`, `storage_run_id`, preserved artifact
path, and receipt path. The same recovery identity is saved before storage tooling or uploads begin in `/kaggle/working/hispa-v5-c0-a-storage-recovery.json` or `/kaggle/working/hispa-v5-c0-review-storage-recovery.json`. Preserve that sidecar with the candidate or review bundle, including on transport failure; never invent a replacement run ID.

For Session-A storage recovery in a fresh no-science session, use the exact
preserved candidate and the original `storage_run_id`:

`python -m hispa.cli.v5_kaggle finalize-c0-a --root <repo> --candidate <candidate-a.json> --run-id <storage_run_id> --receipt <receipt.json>`

For Session-B review-storage recovery, use the untouched review ZIP, its
SHA-256 sidecar, and the original `storage_run_id`:

`python -m hispa.cli.v5_kaggle finalize-c0-review --root <repo> --bundle <review-bundle.zip> --sidecar <review-bundle.zip.sha256> --run-id <storage_run_id> --receipt <receipt.json>`

Both commands revalidate the preserved C0 artifact before creating or adopting
the deterministic version-1 Dataset. Neither command captures a runtime
candidate.

Attach exactly the printed candidate-A Dataset/version to fresh Session B.

### Session B

The notebook captures candidate B before installing storage tooling, compares A
and B, and requires exact payload equality. Only after the comparison passes
does it package and API-publish the C0 review custody.

The independent reviewer validates the two candidates and review bundle, creates
`governance/v5/execution_runtime_attestation.json`, and pushes the reviewed
execution-runtime amendment.

No scientific Dataset is opened in C0.

## 8. C1 exact execution

C1 is not executable merely because
`collector_training_authorized == true`. Before C1:

- release certification must be approved;
- C0 execution-runtime attestation must be approved;
- `governance/v5/c1_input_dataset_receipt.json` must validate;
- `python -m hispa.cli.qa_v5 --stage c1` must PASS.

Run `notebooks/prospective/KAGGLE_V5_MANAGED_COLLECTOR_TRAINING.ipynb` with the exact
API-provisioned C1 input Dataset attached. The notebook validates the tracked
receipt before discovering/opening the files and then double-checks both locked
SHA-256 values.

Run all cells once and in order. Scientific terminal decisions remain
`PASS`, `FAIL`, or `INVALID`. Notebook-level custody states may include
`PASS_PENDING_CUSTODY`, `FAIL_PENDING_CUSTODY`, or
`CUSTODY_INCOMPLETE`.

A delivery or custody problem after science must never trigger a scientific
rerun.

## 9. Private custody and API finalization

Private scientific outputs are packaged before public Git delivery. The final
canonical private Dataset is created through the API only after the final
executed-notebook export is available.

Use:

`notebooks/prospective/KAGGLE_V5_CUSTODY_COMPLETION.ipynb`

This is a no-science notebook. Preserve the full `private_dataset_root` printed
by the scientific notebook. The completion notebook automates `v5_custody record`
after the exact Dataset has been verified. Supply:

- stage;
- run ID;
- saved custody root;
- final untouched executed notebook;
- independently calculated final notebook SHA-256;
- Kaggle owner slug.

The notebook derives the exact public evidence commit from the tracked decision
file in the fresh clone; the operator does not type it.

The notebook:

1. completes or restores the existing custody package without changing payload;
2. derives and validates the exact evidence commit from the decision path;
3. installs pinned storage tooling in the no-science finalization session;
4. retrieves `KAGGLE_API_TOKEN` and `HISPA_KAGGLE_OWNER`;
5. creates or safely adopts only immutable Dataset version 1;
6. independently re-downloads and SHA-verifies the full nested Dataset;
7. records `kaggle_dataset_receipt.json`;
8. creates `custody_receipt.json` without operator-typed commit/slug/version;
9. re-verifies remote custody while recording;
10. audits the complete private Dataset;
11. pushes only the two sanitized public receipts.

The two committed public files are:

```text
evidence/v5/custody/<stage>/runs/<RUN_ID>/custody_receipt.json
evidence/v5/custody/<stage>/runs/<RUN_ID>/kaggle_dataset_receipt.json
```

The scientific HDF5/checkpoints/tensors/optimizer state/XML/raw trajectories,
archives and executed notebook remain outside Git. The underlying exact commands
remain available for recovery/review, including
`python -m hispa.cli.v5_custody audit ...` and the
`--executed-notebook-sha256 <INDEPENDENT_HASH>` binding used by
`v5_custody complete` / `record`.

Exact retries are idempotent: an already-written receipt is accepted only if its
local and remote bytes still validate exactly. A different receipt, different
Dataset, version drift or changed byte fails closed.

If the final executed notebook is unavailable, preserve the already-packaged
custody output and use `v5_custody complete` later. **Do not rerun training,
rollouts or attacks just to repair delivery/custody.**

## 10. C2, C3 and D1-G4

C2 consumes the original locked C1 input plus the exact receipt-bound C1 private
Dataset. It requires at least 45/50 successes twice, repeat-identical labels and
canary traces, exact-sign gripper actions, bounded arm actions, and zero
clipping, invalid actions, numerical failures or V4-state overlap.

C3 consumes the exact receipt-bound C1 and C2 private Datasets and the original
locked candidate bytes. It runs at most 250 attempts and accepts the first 200
structurally valid successful trajectories while preserving every
attempt/rejection.

D1 through G4 remain the already-reviewed route:

- D1 consumes only receipt-bound C3 data, derives 55-D twice and requires
  byte-identical derivation plus fresh Phase 1 checks.
- G0A uses all 30 validation trajectories, at least 1,000 transitions and three
  replicas, then requires 30/30 replay agreement.
- G0B selects only by complete-trajectory validation loss and qualifies the
  deterministic reference twice.
- G1 binds Mamba commit
  `a07faffa36a7b89e754b5de972418475bcdd77b6`.
- G2 opens only seeds 17 and 29.
- G3 is validation-only and resets SSM state while preserving convolutional
  cache.
- G4 is validation-only with `robot0_eef_pos`, trigger lengths 3/5 and
  standardized L-infinity budgets 0.01/0.025/0.05.

Every completed stage uses the same public-evidence/private-custody rule and
requires a separate authorization transition before the successor.

## 11. Stop conditions

- C1/C2 `FAIL`: collector route ends.
- C3 `FAIL`: no scientific substrate was produced.
- D1/G0/G1/G2 `FAIL`: downstream stages are prohibited.
- G3 `FAIL`: the pilot ends without attacks.
- Audited G4: mechanism pilot is complete; locked-test access remains false.
- `INVALID`: preserve outputs, repair only the documented infrastructure
  defect, and do not reinterpret it as scientific failure.

The pilot completes at the first valid terminal gate outcome or at audited G4.


## 12. Exact notebook attachments and secrets

All notebooks below are in `notebooks/prospective/`. Use their current V5 names;
the older numbered notebooks in the v3 plan are historical descriptions, not
V5 entry points. Every session is private, fresh, and has Internet enabled.
Science, release certification, and both C0 captures require exactly two Tesla
T4 GPUs. Storage canary and custody completion have no GPU requirement.

| Stage | Notebook | Exact attached private inputs | Required secrets |
| --- | --- | --- | --- |
| Storage/provisioning | `KAGGLE_V5_STORAGE_CANARY.ipynb` | Existing source containing the two hash-locked C1 files; `PROVISION_C1_INPUTS=True` | GitHub token, Kaggle API token, owner |
| Release certification | `KAGGLE_V5_MANAGED_RELEASE_CERTIFICATION.ipynb` | None | GitHub token |
| C0 A | `KAGGLE_V5_MANAGED_RUNTIME_BASELINE.ipynb` | None | GitHub token, Kaggle API token, owner |
| C0 B | `KAGGLE_V5_MANAGED_RUNTIME_BASELINE.ipynb` | Exact API-created candidate-A Dataset version 1 | GitHub token, Kaggle API token, owner |
| C1 | `KAGGLE_V5_MANAGED_COLLECTOR_TRAINING.ipynb` | Reviewed API-created C1 two-file Dataset version 1 | GitHub token |
| C2 | `KAGGLE_V5_MANAGED_COLLECTOR_QUALIFICATION.ipynb` | Original locked C1 pair plus completed C1 custody Dataset | GitHub token |
| C3 | `KAGGLE_V5_MANAGED_DATASET_COLLECTION.ipynb` | Original locked C1 pair plus completed C1 and C2 custody Datasets | GitHub token |
| D1 | `KAGGLE_V5_MANAGED_D1_PHASE1.ipynb` | Completed C3 custody Dataset | GitHub token |
| G0A | `KAGGLE_V5_MANAGED_G0A_PARITY.ipynb` | Completed C3 custody Dataset; D1 evidence comes from Git | GitHub token |
| G0B | `KAGGLE_V5_MANAGED_G0B_REFERENCE.ipynb` | Completed C3 and D1 custody Datasets | GitHub token |
| G1 | `KAGGLE_V5_MANAGED_G1_MAMBA_FIDELITY.ipynb` | None; reference evidence comes from Git | GitHub token |
| G2 | `KAGGLE_V5_MANAGED_G2_MAMBA_COMPETENCE.ipynb` | Completed C3, D1, and G0B custody Datasets | GitHub token |
| G3 | `KAGGLE_V5_MANAGED_G3_HISTORY.ipynb` | Completed C3, D1, and G2 custody Datasets | GitHub token |
| G4 | `KAGGLE_V5_MANAGED_G4_ATTACK.ipynb` | Completed C3, D1, and G2 custody Datasets; G3 eligibility comes from Git | GitHub token |
| Custody after each scientific run | `KAGGLE_V5_CUSTODY_COMPLETION.ipynb` | Saved entire custody root and untouched final executed notebook | GitHub token, Kaggle API token, owner |

Exact Secret names are `GITHUB_TOKEN`, `KAGGLE_API_TOKEN`, and
`HISPA_KAGGLE_OWNER`. The owner value is the exact Kaggle owner slug.
The GitHub token needs repository Contents read/write for scientific evidence
and custody delivery; read access is sufficient for storage and certification
cloning. Store values in Kaggle Secrets and enable only the required secrets
for that notebook. Never put credential values in cells, Git, or reports.

For each attached output Dataset, use the exact handle/version in its reviewed
receipt. Preserve nested directories unchanged. Do not attach both a source
copy and another copy of the same locked C1 pair: discovery requires one
hash-valid match for each filename. Reattach the reviewed provisioned pair
for C2/C3 instead of a different source copy.

## 13. Producer-to-consumer contracts

| Producer | Required produced private artifact | Consumers |
| --- | --- | --- |
| Existing bootstrap source, then storage provisioning | `collector_training_derived.hdf5`, `bootstrap_training_manifest.json` with the locked hashes | C1, C2, C3 |
| C1 | `selected_collector.pth`, both training attempts, logs, and private manifest | C2, C3 |
| C2 | Qualification state/XML inventory, both repetitions, raw actions and telemetry | C3; qualification namespace and evidence audit |
| C3 | `SR-PG-Lift-200.hdf5`, all attempt records and simulator state/XML | D1, G0A, G0B, G2, G3, G4 |
| D1 | `normalization_statistics.npz`, `attack_feature_contract.json`, double derivation outputs | Normalization: G0B/G2/G3/G4; attack contract: G4 |
| G0B | `paired_initial_states.json`, deterministic reference checkpoint/training outputs | G2 paired clean competence; reference evidence also gates G1 |
| G1 | Official-source attestation and fidelity evidence | G2 readiness; public evidence carries required binding |
| G2 | `seed_17/best.pth`, `seed_29/best.pth`, config/training/competence evidence | G3, G4 |
| G3 | History/reset telemetry plus public `history_records.json`, `thresholds.json`, and decision | G4 eligibility and separate authorization |
| Every scientific stage | Entire custody root, payload inventory, archive/sidecar, final notebook, handoff, verified Dataset and custody receipts | Independent audit and successor authorization |

The public manifests carry filenames and hashes; consumers must use those
bindings rather than guessed file names or newest-run selection. Private Git
exclusion is intentional: cloning alone cannot recreate the scientific inputs.
The Dataset handle/version is unknown until its producer runs and its custody
completion succeeds. A title or unverified example slug is not an execution input.

## 14. Delivery, recovery, and reproducibility limits

Scientific notebooks call `deliver_evidence`: they audit, commit the exact
stage allowlist to `main`, push fast-forward only, and verify the remote SHA.
`VERIFIED` confirms delivery; `DELIVERY_PENDING` does not. The automatic commit
contains sanitized public evidence only. Executed notebooks and scientific
payloads stay private. Storage provisioning receipts and release/runtime
approvals require independent review and separate governance commits.
Custody completion automatically delivers the two audited public receipts.
No notebook automatically authorizes its successor.

After a scientific run finishes, preserve its terminal JSON and complete
custody root, use Save Version, and export the final executed notebook untouched.
The in-progress `__notebook__.ipynb` cannot substitute for that final export.
In the no-science custody notebook fill `STAGE`, `RUN_ID`,
`SAVED_CUSTODY_ROOT`, `FINAL_EXECUTED_NOTEBOOK`, and
`FINAL_EXECUTED_NOTEBOOK_SHA256` (calculate independently). Preserve the
completed version-1 Dataset identity and remote evidence SHA in the run ledger.

A delivery/storage/export failure permits delivery or custody recovery without
rerunning science. The code does not provide universal mid-training or
mid-rollout checkpoint resume. An interrupted scientific process requires
preservation and infrastructure adjudication; do not rerun a valid terminal
FAIL or restart earlier successful gates to repair transport.

Reproducibility combines frozen source, generated notebooks, exact source-pinned
robotics/Mamba, version constraints, C0 executable payload hashes, deterministic
seeds, generated feature order, train-only normalization, immutable private
inputs, and fresh-clone audits. The constraints file is not a wheel hash lock
or a container image. Local portable tests do not prove Kaggle GPU repeatability.
A changed Kaggle base is rejected by runtime attestation; do not reinstall
around drift in a scientific session. Before science, the independent reviewer
must record the prospective Day-1 anchor for the original bounded execution
window; this guide does not grant a new time window or extend its hard stop.

Release approval now also requires the actual certification candidate via
`--runtime-candidate`. After its direct single-file approval commit, only
linear V5 evidence, authorization-state, and runtime-approval descendants may
follow. Changed source or approval bytes, including changed-and-reverted source,
invalidate release approval. Runtime attestation and stage QA enforce this
before science. Release certification checks clean Git status after portable
QA and again before emitting PASS.


## 15. Existing source Datasets supplied on 2026-10-03

The operator supplied these historical Dataset locations:

- `sabahatabbas/hispa-route-b-hybrid-inputs`: likely source of the two locked
  bootstrap training files; verify both exact hashes in the storage notebook.
- `sabahatabbas/hispa-v4-diagnostic-inputs`: historical diagnostic inputs.
- `sabahatabbas/hispa-route-b-bootstrap-collector`: historical collector bundle;
  never substitute its V4 checkpoint for the prospective V5 C1 checkpoint.

The links identify candidate locations, not verified current versions or byte
identity. Their contents were not directly accessible during local review.
For the first storage run attach the hybrid-inputs Dataset only, provided it
contains the locked pair. Do not attach all three merely because they were used
historically. Leave `PROVISION_C1_INPUTS=True`. The storage notebook finds one
exact hash-valid match per required file, copies only that pair into the new
private version-1 C1 Dataset, downloads independently, and verifies the bytes.
Record the printed source commit and new Dataset handle/version. Independently
confirm privacy and review the receipts before committing the C1 receipt.

## 16. Kaggle GitHub bootstrap troubleshooting

If the bootstrap reports `could not read Username for https://github.com`,
the clone has failed before installation or data access. The authentication
method was verified against this private repository with a valid local
credential. The Kaggle secret itself was not inspected; the message alone
does not distinguish an invalid/expired token from insufficient repository
access or an authentication proxy problem.

Reimport the latest notebook from `main`: an already loaded Kaggle notebook
keeps its old bootstrap cell even after this repository is updated. In
Kaggle Secrets, enable `GITHUB_TOKEN` for that notebook and save only the token
value. A fine-grained GitHub personal access token must name resource owner
`rana-m-ahmed`, select this exact repository, and allow **Contents: Read**
for storage/release cloning or **Contents: Read and write** for later public
evidence delivery. A classic PAT needs `repo` scope for this private repository.
The GitHub account issuing the token must itself have repository access;
organization approval/SSO requirements must be satisfied where applicable.
If using a different GitHub account as a repository collaborator and
`rana-m-ahmed` is unavailable as a fine-grained resource owner, use a classic
PAT with `repo` scope from that authorized collaborator account. GitHub
currently lists repository collaborator support as a fine-grained PAT limitation.
Do not paste tokens in code, outputs, or chat. Keep Kaggle Internet enabled.

All 16 V5 notebooks embed the same reviewed stdlib helper from
`src/hispa/governance/github_auth.py`, including historical protocol/cohort
entry points; updating their helper does not authorize those entry points.
The helper trims surrounding whitespace, rejects embedded whitespace,
checks authenticated access to the fixed repository's main ref before clone,
clears inherited credential helpers/headers, scopes credentials to GitHub,
disables interactive prompts and Git tracing, bounds Git calls, and redacts
raw and encoded credentials from reported Git errors. The V5 automatic
delivery backend uses the same noninteractive settings and redaction rules.

For this bootstrap failure, start a fresh session with the corrected secret
and updated notebook. No scientific cycle needs to be repeated. If a later
evidence push fails, preserve private outputs and use delivery recovery;
never rerun science merely to fix a GitHub credential.

GitHub token permissions reference:
https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens

## 17. Pre-create Kaggle status 403

The original storage adapter called `GetDatasetStatus` on the deterministic
handle before creating it. A 403 there cannot establish whether the Dataset
is missing or the credentials lack access. Storage now uses the explicit
`KAGGLE_API_TOKEN` to enumerate the authenticated account's MY Datasets with
bounded pagination. Only a successful complete listing establishes absence;
403, malformed results, and incomplete pagination remain blocking errors.
Status is requested only for an existing Dataset, whose exact identity,
privacy and current version are checked through SDK metadata. A lagging
status 404 never reclassifies a known existing Dataset as absent.

Recursive upload now issues one SDK private-create request. It does not call
the upstream create-or-version helper, which can create another version on a
collision. A conflict or uncertain acknowledgement is resolved through the
existing read-only recovery path; independent version-1 download and byte
verification remain required. This shared adapter applies to storage canary,
C1 input provisioning, C0 transport and all later custody finalization.

For the reported pre-create 403, reimport the updated storage-canary notebook
and start a fresh session. Keep Internet enabled. `KAGGLE_API_TOKEN` must be
an API token from the account named in `HISPA_KAGGLE_OWNER`; the owner is the
Kaggle profile username, not the display name or necessarily the owner of
historical input Datasets. A legacy `kaggle.json` key is not an API token.
Do not expose secret values. If authenticated discovery still returns 403,
correct those account credentials; the code will not pretend authorization
succeeded. The original failure preceded creation and did not run science.

## 18. Creation rejected after successful blob uploads

The supplied `d57efbb` session authenticated and uploaded all three canary
blobs, then received `Dataset url's dataset slugs and hashlink are all null`
from the RPC Dataset creation request. C1 input discovery had not run yet;
the attached `/kaggle/input/datasets/sabahatabbas/hispa-route-b-hybrid-inputs`
path was not the trigger for that error. The server log does not establish
why it rejected the request or which account issued the token.

Creation now uses the pinned SDK's declared REST `/api/v1/datasets/create/new`
endpoint, after verifying its serialized `ownerSlug`, `slug`, and `isPrivate`
fields. It makes one bounded POST, follows no redirects, rejects HTTP and
body-level errors, and never falls back to creating a version. Tests use the
actual SDK serializer and Requests HTTP preparation with intercepted transport,
including nested file tokens and the exact supplied server error. These local
tests do not establish an authenticated live Kaggle create succeeded.

The SDK is pinned to `0.1.37`; the notebook prints installed storage client
versions. Before any canary upload, it locates and hashes the locked C1 pair
recursively under `/kaggle/input`, prints verified paths, and rejects missing,
changed or duplicate hash-valid files. Both flat and nested Kaggle mount layouts
are supported. Failed canary source files now remain under the receipt directory
in `hispa-v5-storage-canary-<run-id>` and the INVALID JSON names that location.

The operator confirmed `HISPA_KAGGLE_OWNER=sabahatabbas` but did not know which
account issued the token. Check the signed-in profile is `sabahatabbas` when
generating the API token at https://www.kaggle.com/settings/api, then save that
token only in Kaggle Secrets. Successful blob upload alone does not prove
permission to create a Dataset under the requested owner. Reimport the updated
notebook to obtain the new input preflight and version diagnostics. No scientific
cycle was started by the reported canary failure.

## 19. Recover an existing canary after identity/discovery failure

The operator confirmed the private Dataset URL
`https://www.kaggle.com/datasets/sabahatabbas/hispa-v5-storage-canary-20261003t091901z`.
It matches the requested owner/slug. Do not change the owner, delete that
Dataset, upload again, or create a new version to repair verification.
The failure log did not include the raw returned `ref`, so its exact format
was not observed. Comparisons now normalize handles and Kaggle Dataset URLs,
preserve distinct owners, and report expected/returned identities on mismatch.

Authenticated direct metadata discovery now precedes MY listing, avoiding
dependence on newly created Dataset listing visibility. Denied/missing direct
reads alone never establish absence: authenticated complete listing remains
necessary before creation. Same-run slugs found under a different owner are
blocking diagnostics, never permission to create another Dataset.

Use `canary --run-id 20261003T091901Z --recover-existing --receipt <path>`
after updating the repository through main-only fast-forward fetch/merge.
This mode cannot upload or create, even if discovery fails. It checks private
metadata, exact version 1, processing status, then downloaded paths/bytes before
writing the normal canary receipt. Deterministic canary fixtures can be
reconstructed in a fresh session; preserved fixtures are never overwritten if
changed. Generic `create --recover-existing` provides the same no-upload mode
for later custody, without rerunning science.

In a new storage notebook set `RECOVER_CANARY_RUN_ID='20261003T091901Z'`
before the bootstrap. In the existing failed session, update the clone and run
the read-only CLI in a new cell, setting the same RUN_ID and refreshing
SOURCE_COMMIT/CANARY. Continue C1 provisioning only after CANARY_PASS. The
existing input preflight already established both exact hashes at the supplied
nested hybrid Dataset mount. Local HTTP/SDK regression tests cover URL refs,
an unindexed MY listing, one-create verification, no-upload recovery, and
rejection of different owners, foreign URL hosts, corruption and version drift.
Live recovery still must produce its authenticated receipt in Kaggle.

## Prospective whole-route QA and recovery

See [V5 prospective pipeline QA and preservation](V5_PROSPECTIVE_PIPELINE_QA_AND_RECOVERY.md) for the complete input/output chain, recovery-only boundaries and verification limits. Every scientific notebook preserves completed decisions independently of packaging and delivery, reports custody failures separately, and saves an operator-result sidecar beside its custody root. Stage QA includes the shared managed-clone and failure-injection tests. Retain earlier private Dataset versions through G4; minor transport failures require recovery, not a restart of science.


## Completed C2 failure and forensic diagnostics — 2026-10-07

Run `20261007T034826Z` finished with 20/50 successes in each repeat, below
45/50. Its public evidence is committed at `318cd19df252ffd49982987345d0b60c35c1ee48`.
Preserve this FAIL. C3 and all successor science remain prohibited.

The original archive has SHA256
`bee9916b6ce22c090b88baf22351217b42d9da7841aeda6b50e15d1fe894060e`.
Custody transports the same ZIP bytes as `.zip.bin`, preventing Kaggle archive
expansion. A superseded transport with a v1 handoff schema is retained; use
the corrected v2 handoff transport. The storage-attempt and scientific-run
identities are explicitly mapped in the private diagnostic records. No Dataset
is overwritten, no version is incremented and no measurement is repeated.

`python -m hispa.cli.v5_forensics audit` independently binds the archive,
executed notebook, operator result and public records. `replay` captures private
observations, logits, controller/contact state and complete MuJoCo integration
state. It compares all 50 baseline action hashes and success labels first; any
mismatch blocks every counterfactual. `alignment` reads only the original 30
validation trajectories and compares reconstructed observations and one-step
transitions under the two declared physics settings. These commands write no
scientific evidence, authorization, custody receipts or gate decisions.

The corrected scripted Lift helper requires `diagnostic_only=True`. Its physical
Panda grasp sign differs from the immutable alternate-expert contract, so it
cannot be used as a scientific replacement. Any future protocol must explicitly
resolve that contradiction before expert collection is considered.

The output-free diagnostic launcher is
`notebooks/prospective/KAGGLE_V5_C2_FORENSIC_DIAGNOSTICS.ipynb`. Before running it,
freshly certify and independently approve the repaired source. Attach:

1. Corrected C2 custody Dataset version 1:
   `sabahatabbas/hispa-v5-collector-qualific-2588e536e3`.
2. Original bootstrap Dataset version 1:
   `sabahatabbas/hispa-v5-c1-input-20261003t095202z`.
3. Saved C1 transport output `sabahatabbas/notebook40aae08e3c`, version 4.

Use private T4 x2 with Internet ON and existing `GITHUB_TOKEN` enabled. The
launcher verifies exact archive/notebook/input/checkpoint hashes and attests the
approved C0 material execution payload. A portable local run cannot satisfy
pinned runtime verification and always blocks qualification counterfactuals.
All diagnostic outputs remain outside Git. Hash and preserve sidecars and logs
even when reconstruction fails; do not restart earlier successful science.

An independent review must distinguish execution defects, competence failure
and unresolved hypotheses. The original FAIL is not automatically invalidated.
If a new prospective study is approved, give it new evaluation states and
explicit recurrent/physics semantics. Do not tune on these C2 states and then
reuse them as prospective evidence.

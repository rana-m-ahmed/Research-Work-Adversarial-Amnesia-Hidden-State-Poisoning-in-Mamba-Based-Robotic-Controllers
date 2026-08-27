# HiSPA Robotics v3.1 — Phase-Wise Execution Strategy

> **Current V5 execution notice:** This document predates the independently
> reviewed V5 Route B protocol. For the active prospective run, use
> `V5_TO_G4_PROSPECTIVE_EXECUTION_ROADMAP.md` as the execution and
> artifact-handoff map. The original v3.0 scientific boundary remains
> controlling: scientific Mamba seeds are 17 and 29, seed 43 remains unopened,
> G4 is a validation-only mechanism pilot, and locked-test access remains false.
> Earlier passages below that prescribe three scientific seeds or opening the
> locked test are historical and are not authorized for V5.

**Project:** Adversarial Amnesia: Continuous-Value Hidden-State Poisoning in Mamba-Based Robotic Controllers
**Primary source of truth:** `HiSPA_Robotics_Hardened_Pilot_Plan_v3.1.md`
**Document role:** Operational phase map, dependency plan, execution strategy, and evidence handoff guide
**Protocol style:** Falsification-first, fail-closed
**Scientific runtime:** Pinned Kaggle Linux environment
**Maximum scientific execution window:** 8 calendar days
**Repository strategy:** Use the existing clean repository; normal commits are sufficient. No phase-specific branches or tags are required.

---

## 1. Authority and Conflict Rule

This file translates the hardened pilot plan into a practical sequence of dependent phases.

It does not replace the hardened pilot plan.

If any statement in this file conflicts with:

```text
HiSPA_Robotics_Hardened_Pilot_Plan_v3.1.md
```

the hardened pilot plan controls.

The phase structure follows the plan’s mandatory scientific dependency chain:

\[
G0\ 	ext{Substrate Identity}
\Rightarrow
G1\ 	ext{Recurrence Fidelity}
\Rightarrow
G2\ 	ext{Clean Competence}
\Rightarrow
G3\ 	ext{Causal Memory Eligibility}
\Rightarrow
G4\ 	ext{Locked-Test Erasure}
\]

No later phase may repair, bypass, reinterpret, or conceal a failed earlier phase.

---

## 2. Cross-Validation Summary

The following phase structure was checked against:

- the scientific gate sequence;
- the authorization state machine;
- the notebook and artifact plan;
- the eight-day schedule;
- the hard stopping rules;
- the correction-governance rules;
- and the final evidence checklist.

### 2.1 Important reconciliations

#### Phase 1 does not complete G0

Notebook 00 establishes:

- dataset identity;
- dataset lineage;
- observation schema;
- dependency graph;
- trajectory split;
- and normalization contract.

G0 also requires:

- a real simulator;
- controller and XML identity;
- 100-reset persistence checks where required;
- 1,000 teacher-forced transition comparisons;
- 30 complete expert replays;
- and a qualifying same-runtime reference policy.

Therefore, the data-contract phase and the full G0 qualification phase must remain separate.

#### Reference-policy qualification belongs to the G0 phase

The plan lists the reference policy in a dedicated notebook, but the reference policy is also a mandatory G0 requirement. It is therefore included in Phase 2, which closes G0.

#### Attack selection and G4 testing must be separate phases

Validation may choose one attack configuration.

The untouched test split determines G4 once.

The validation phase and the locked-test phase must never be merged, because doing so would reintroduce selection bias.

#### Day 6 contains two logically separate phases

The plan schedules:

- G3 causal-memory qualification;
- followed by attack validation if G3 passes.

They may occur on the same calendar day, but they are separate authorization phases.

#### Day 8 is finalization, not recovery time

No new attack, model, threshold, channel, seed, or scientific configuration may be introduced on Day 8.

---

## 3. Master Phase Structure

| Phase | Name | Main purpose | Gate relationship | Planned time |
|---|---|---|---|---|
| **Phase 0** | Clean Foundation and Governance | Confirm the repository can execute the protocol safely | Pre-pilot; no gate | Before official Day 1 |
| **Phase 1** | Dataset Lineage and Observation Contract | Identify the exact data artifact and freeze the policy-input contract | Pre-G0 foundation | Day 1 |
| **Phase 2** | Environment Parity and Reference Qualification | Prove dataset-runtime equivalence and clean task learnability | Completes G0 | Day 2 |
| **Phase 3** | Mamba Recurrence Fidelity | Prove the transparent implementation matches official Mamba-1 | Completes G1 | Day 3 |
| **Phase 4** | Clean Controller Training and Competence | Train and qualify all three Mamba seeds | Completes G2 | Days 4–5 |
| **Phase 5** | Causal Memory Eligibility | Prove measurable recurrent carryover and behavioral dependence | Completes G3 | Day 6, first part |
| **Phase 6** | Attack Validation and Configuration Lock | Screen attacks on validation and freeze exactly one configuration | Post-G3, pre-G4 | Day 6, second part |
| **Phase 7** | Locked-Test Attack Evaluation | Execute the frozen attack once on untouched test trajectories | Completes G4 | Day 7 |
| **Phase 8** | Statistical Finalization and Reproduction | Bootstrap, reproduce, hash, archive, and issue the final determination | Finalization | Day 8 |

---

## 4. Shared Operational Rules for Every Phase

Each phase uses the same operating cycle.

### 4.1 Step A — Inspect

Before writing code, the implementation agent must inspect:

- the current repository state;
- completed phase artifacts;
- configuration hashes;
- authorization state;
- unresolved risks;
- and the next phase’s exact prerequisites.

The agent must adapt to the repository instead of duplicating systems that already exist.

### 4.2 Step B — Implement

Scientific logic must be implemented in reusable Python modules.

Notebooks should orchestrate production code and produce evidence. They must not contain hidden scientific logic, copied constants, or manually injected results.

### 4.3 Step C — Validate locally

Before Kaggle execution:

```bash
python -m hispa.cli.validate_repository
pytest -q
git diff --check
git status --short
```

Equivalent commands are acceptable if the repository uses another validated interface.

### 4.4 Step D — Execute on Kaggle

Gate-eligible simulator, model, and attack evidence must be generated in the pinned Kaggle Linux environment.

Every run must record:

- run ID;
- repository commit;
- working-tree state;
- configuration hash;
- dataset hash;
- runtime manifest;
- producer command;
- UTC time;
- and artifact hashes.

### 4.5 Step E — Import evidence without editing it

Kaggle outputs must be copied into a new run-specific directory:

```text
artifacts/<phase>/runs/<UTC_RUN_ID>/
```

Existing real runs must never be overwritten.

Evidence JSON, CSV, NPZ, checkpoints, and hashes must not be manually edited.

### 4.6 Step F — Audit and close the phase

After execution, the implementation agent must:

- validate every artifact;
- verify hashes and provenance;
- check all thresholds;
- run required mutation tests;
- produce PASS, FAIL, or INVALID;
- and write the authorization transition only when permitted.

### 4.7 Normal Git use

Use normal commits on the existing clean repository.

A typical pattern is:

```text
feat(phase1): implement dataset lineage and observation contract
evidence(phase1): validate Kaggle dataset contract
```

No extra branch or tag is required by this strategy.

---

# Phase 0 — Clean Foundation and Governance

## 5. Purpose

Phase 0 confirms that the existing clean repository is capable of implementing the hardened protocol without importing the failures of the old pilot.

Phase 0 is outside the official eight-day scientific execution window.

## 5.1 Inputs

- clean v3 repository;
- hardened pilot plan;
- archived v2 evidence available only as read-only historical material;
- current dependency and configuration files.

## 5.2 Required work

Confirm or implement:

- typed configuration loading;
- canonical hashing;
- atomic artifact writing;
- run-specific artifact directories;
- PASS / FAIL / INVALID decision types;
- authorization-state enforcement;
- stale-artifact detection;
- dirty-working-tree detection;
- no synthetic or mock evidence in scientific paths;
- no missing metric defaulting to zero;
- local test and repository-validation commands;
- separation between source code and generated evidence.

## 5.3 Required authorization defaults

```json
{
  "g0_authorized": false,
  "g1_authorized": false,
  "training_authorized": false,
  "history_authorized": false,
  "attack_validation_authorized": false,
  "test_access_authorized": false
}
```

## 5.4 Exit criteria

Phase 0 is complete when:

- the repository validator passes;
- tests pass;
- evidence directories are isolated;
- no active v2 evidence or code can satisfy v3.1 gates;
- all authorization flags are false;
- and Phase 1 can inspect a real dataset without hard-coded assumptions.

## 5.5 Failure behavior

A repository-governance failure is an implementation blocker, not a scientific negative result.

No official Day 1 execution begins until Phase 0 is complete.

## 5.6 Plan traceability

Maps to:

- protocol class and fail-closed status;
- authorization state machine;
- mutation suite;
- correction governance;
- prohibitions against mocks, stale evidence, and hidden fallbacks.

---

# Phase 1 — Dataset Lineage and Observation Contract

## 6. Scientific question

> What exact dataset do we possess, what system produced it, and what exactly enters the policy at every timestep?

## 6.1 Why this phase exists

The dataset cannot be identified only by a benchmark label such as:

```text
Robomimic Lift PH low-dim
```

The exact HDF5 artifact and embedded provenance control every later decision.

The 55-dimensional observation order must be generated by the canonical loader and independently reconstructed. It must never be typed from prose or copied from the failed pilot.

## 6.2 Scope

Phase 1 includes:

- dataset hashing;
- HDF5 metadata extraction;
- demonstration inventory;
- environment metadata extraction;
- exact observation schema generation;
- feature dependency classification;
- known-vector reconstruction;
- immutable trajectory split;
- training-only normalization;
- and substrate-route recommendation.

Phase 1 does not construct the simulator or complete G0.

## 6.3 Dataset access contract

The dataset path must be supplied externally, for example:

```text
HISPA_DATASET_PATH
```

The implementation must:

- open it read-only;
- calculate SHA-256 using streaming reads;
- calculate the hash twice;
- record the resolved path and file size;
- avoid modifying HDF5 attributes;
- and never commit the dataset to Git.

## 6.4 Required dataset identity fields

At minimum:

```text
exact filename
SHA-256
acquisition source
download timestamp where available
HDF5 root attributes
environment metadata
Robomimic generation
Robosuite generation / branch / commit
MuJoCo generation
controller metadata
XML or model references
control frequency
action dimension
demonstration IDs
trajectory lengths
```

Unknown values must be recorded as unresolved rather than inferred.

## 6.5 Canonical observation contract

The canonical loader must generate:

- ordered keys;
- per-key widths;
- start and end offsets;
- data types;
- source arrays;
- raw-unit interpretation where proven;
- normalization rule;
- and dependency classification.

The final dimension must be exactly:

\[
d_{	ext{obs}}=55.
\]

No truncation, padding, alphabetic reordering, substitution, or manual correction is permitted merely to reach 55.

## 6.6 Independent reconstruction

Select a deterministic training trajectory and timestep.

Build the observation vector through two independent routes:

1. the canonical loader;
2. direct source-array reconstruction.

Require:

```python
rtol = 0.0
atol = max(10 * np.finfo(dtype).eps, 1e-7)
```

Record:

- selected trajectory;
- timestep;
- both vector hashes;
- maximum absolute error;
- mismatch indices;
- mismatch source keys;
- and comparison tolerance.

Failure blocks the schema.

## 6.7 Dependency graph

Every feature or feature family must be classified as:

```text
primitive_sensor
algebraically_derived
kinematically_derived
simulator_ground_truth
relative_feature
unresolved
```

Derived features should record:

- parent features;
- derivation source;
- recomputation capability;
- physical unit;
- and TM-SENSOR eligibility.

An unresolved dependency automatically blocks TM-SENSOR use for that feature family.

## 6.8 Split contract

For the expected 200-demonstration dataset:

```text
train: 140
validation: 30
test_locked: 30
split_seed: 20260724
split_unit: trajectory ID
```

Requirements:

- no overlap;
- full union;
- deterministic stable ordering before seeded permutation;
- no outcome-based stratification;
- normalizers use training only;
- reference and model selection use validation only;
- attack configuration uses validation only;
- G4 uses locked test only.

If the demonstration count is not 200, the phase returns protocol mismatch. It must not silently invent a new split.

## 6.9 Normalization contract

For each feature:

\[
	ilde{o}_{t,j}
=
rac{o_{t,j}-\mu_j}
{\max(s_j,10^{-6})}.
\]

Statistics are calculated from training trajectories only.

Record:

- count;
- mean;
- standard deviation;
- minimum;
- maximum;
- used scale;
- near-constant flag.

## 6.10 Primary notebook

```text
00_dataset_lineage_and_schema.ipynb
```

## 6.11 Required artifacts

Minimum plan artifacts:

```text
dataset_manifest.json
dataset_sha256.txt
environment_metadata.json
observation_schema.json
observation_dependency_graph.json
split_manifest.json
```

Recommended supporting artifacts:

```text
dataset_structure.json
trajectory_inventory.json
normalization_contract.json
normalization_statistics.npz
runtime_preflight_manifest.json
phase_2_route_recommendation.json
phase_1_decision.json
phase_1_report.md
artifact_hashes.sha256
```

## 6.12 Substrate-route decision

Phase 1 recommends one of:

### Route A — Exact dataset-native stack

Use when the source runtime and controller can be reconstructed from evidence.

### Route B — Same-runtime dataset

Use when the historical artifact cannot be reliably reproduced and a new same-runtime dataset is scientifically cleaner.

### Route C — Legacy emulation inside Robosuite 1.5.1

Use only when legacy controller behavior is sufficiently known and complete transition-equivalence testing is feasible.

The `speed = 0.01` gripper patch is never treated as complete parity.

### No route authorized

Use when provenance is insufficient or contradictory.

## 6.13 Exit decisions

### PASS

Requires:

- exact dataset hash;
- adequate lineage to choose one route;
- 200 unique demonstrations;
- generated 55-D schema;
- independent reconstruction;
- dependency graph;
- immutable 140/30/30 split;
- training-only normalization;
- no test leakage;
- complete artifact provenance.

### FAIL

Valid evidence shows a Phase 1 requirement is false.

### INVALID

Evidence is missing, stale, edited, synthetic, hash-inconsistent, or insufficient for a route decision.

### PROTOCOL MISMATCH

The dataset is structurally valid but conflicts with a locked assumption, such as the demonstration count.

## 6.14 Authorization effect

Phase 1 PASS does not set `g0_authorized=true`.

It authorizes only Phase 2 implementation and execution.

## 6.15 Hard stops

Stop when:

- dataset identity cannot be resolved;
- the schema is not exactly 55 dimensions;
- independent reconstruction fails;
- the split leaks or overlaps;
- test values influence normalization;
- or no scientifically defensible substrate route can be selected.

## 6.16 Compute

Target:

```text
CPU ≤ 6 hours
GPU not required
```

## 6.17 Plan traceability

Maps to:

- non-negotiable machine-generated schema;
- dataset-lineage route selection;
- Dataset, Splits, and Observation Contract;
- Notebook 00;
- Day 1;
- G0 checklist items for dataset identity and schema.

---

# Phase 2 — Environment Parity and Reference Qualification

## 7. Scientific question

> Do the selected simulator runtime and the dataset implement the same robotic control and observation process closely enough for imitation learning to be interpretable?

## 7.1 Prerequisite

Phase 1 must have produced:

- dataset hash;
- schema hash;
- split hash;
- selected substrate route;
- environment metadata;
- controller metadata;
- and a clean Phase 1 decision.

## 7.2 Scope

Phase 2:

- constructs the selected simulator route;
- freezes the runtime and controller manifests;
- verifies the exact action semantics;
- validates gripper persistence where needed;
- runs teacher-forced transition equivalence;
- runs full demonstration replay;
- qualifies a same-runtime reference policy;
- and issues the final G0 decision.

## 7.3 Runtime manifest

Record exact:

```text
Python
PyTorch
CUDA
GPU
NumPy
SciPy
HDF5 library
Robomimic
Robosuite
MuJoCo
repository commit
container or environment digest
controller hash
robot XML hash
gripper XML hash
object XML hash
success-detector hash
dataset hash
schema hash
```

Version ranges are prohibited.

## 7.4 Controller manifest

Record:

```text
controller family
control_delta
input_min / input_max
output_min / output_max
interpolation mode
ramp ratio
policy frequency
MuJoCo timestep
actuator limits
reset-state initialization
reference frame
orientation representation
gripper action transform
```

Dimensions 0–5 remain named `arm_control[0:6]` until this manifest proves their exact interpretation.

## 7.5 Gripper persistence

When the selected route requires legacy Panda dynamics:

\[
	exttt{gripper.speed}=0.01.
\]

Assert it:

- after construction;
- after every reset;
- before the first action;
- after every replay.

Run 100 resets with zero reversion events.

## 7.6 Teacher-forced transition equivalence

For at least:

```text
1,000 transitions
30 demonstrations
```

restore recorded \(x_t\), apply \(a_t\), and compare:

\[
\hat{x}_{t+1}=f_{	ext{runtime}}(x_t,a_t)
\]

against recorded \(x_{t+1}\).

Build a same-runtime self-replay error distribution.

Require:

\[
\operatorname{median}(e_{	ext{candidate}}^1)
\le
\max
\left(
2\operatorname{median}(e_{	ext{self}}^1),
10^{-5}
ight)
\]

and:

\[
Q_{0.99}(e_{	ext{candidate}}^1)
\le
\max
\left(
3Q_{0.99}(e_{	ext{self}}^1),
10^{-4}
ight).
\]

## 7.7 Full expert replay

Replay 30 complete demonstrations from recorded initial simulator states.

Require:

\[
	ext{success-label agreement}=30/30.
\]

Trajectory deviation must remain within three times the same-runtime self-replay envelope.

## 7.8 Reference policy qualification

Use:

- an official compatible BC-RNN; or
- a prospectively frozen same-runtime BC-RNN.

Evaluate on 50 deterministic paired initial states.

Require:

\[
S_{	ext{ref}}\ge0.90.
\]

Also require:

- zero numerical failures;
- correct action semantics;
- no hidden clipping;
- and stable reproducibility.

## 7.9 Primary notebooks

```text
01_environment_transition_and_replay.ipynb
02_reference_policy_qualification.ipynb
```

## 7.10 Required artifacts

```text
runtime_manifest.json
controller_manifest.json
reset_stress_test.json
one_step_transition_metrics.csv
open_loop_replay_metrics.csv
reference_config.json
reference_checkpoint.sha256
reference_rollout_metrics.csv
reference_qualification.json
g0_decision.json
```

## 7.11 G0 decision

### PASS

Every mandatory check passes.

### FAIL

Valid real evidence demonstrates a substrate mismatch or an unqualified reference.

### INVALID

Evidence is mocked, synthetic, stale, incomplete, non-finite, or hash-inconsistent.

## 7.12 Authorization effect

G0 PASS:

```text
g1_authorized = true
```

Training remains unauthorized until G1 and reference qualification are both valid.

## 7.13 Hard stops

Stop when:

- one-step transition thresholds fail;
- full replay is below 30/30;
- the reference achieves below 90%;
- simulator execution is mocked or synthetic;
- success detection is nondeterministic;
- or runtime/controller identity cannot be frozen.

## 7.14 Compute

Target:

```text
CPU ≤ 8 hours
GPU ≤ 2 hours
```

## 7.15 Plan traceability

Maps to:

- Gate G0;
- Notebook 01;
- Notebook 02;
- Day 2;
- runtime and controller manifests;
- G0 checklist and hard-stop rules.

---

# Phase 3 — Mamba Recurrence Fidelity

## 8. Scientific question

> Does the transparent research implementation faithfully reproduce the pinned official Mamba-1 recurrence, state behavior, gradients, and cache mechanics?

## 8.1 Prerequisite

- G0 PASS;
- reference qualified;
- `g1_authorized=true`;
- exact official Mamba commit pinned.

## 8.2 Scope

Implement and verify:

- weight mapping;
- one-step output equivalence;
- one-step state equivalence;
- scan-versus-step equivalence;
- float64 gradient checks;
- reset mechanics;
- convolution-cache roll;
- serialization and restoration;
- batch equivalence;
- encoder integration;
- dual-head integration;
- finite internal tensors;
- and mandatory mutation detection.

## 8.3 Canonical tolerances

\[
\max |y_{	ext{transparent}}-y_{	ext{official}}|
\le10^{-6}
\]

\[
\max |S_{	ext{transparent}}-S_{	ext{official}}|
\le10^{-6}
\]

\[
	ext{relative error}\le10^{-4}
\]

\[
	ext{gradient relative error}\le10^{-3}.
\]

## 8.4 Mandatory mutation failures

The suite must detect:

- double \(\Delta\)-bias;
- incorrect \(dB\);
- incorrect convolution-cache roll;
- incorrect state reset;
- resetting both convolution and SSM caches;
- stale-state restoration;
- tensor-shape permutation.

A mutation not detected invalidates the test suite.

## 8.5 Supporting scalar mechanism test

The scalar synthetic recurrence must confirm:

\[
\Deltaightarrow0
\Rightarrow
dAightarrow1.
\]

Reducing \(\Delta\) preserves incoming historical state. The implementation and future attack logic must not assume the opposite direction.

## 8.6 Training configuration freeze

Before Phase 4, also validate and freeze:

- architecture YAML;
- observation encoder;
- dual action heads;
- scientific seeds;
- optimizer;
- and gradient-balance calibration procedure.

The calibration result itself may be generated at the end of Phase 3 or beginning of Phase 4, but it must be frozen before scientific seed training.

## 8.7 Primary notebook

```text
03_mamba_reference_fidelity.ipynb
```

## 8.8 Required artifacts

```text
official_reference_manifest.json
fidelity_metrics.json
gradient_checks.json
cache_checks.json
mutation_results.json
g1_decision.json
```

## 8.9 G1 decision

### PASS

All numerical, gradient, reset, cache, integration, and mutation checks pass.

### FAIL

A valid implementation difference is demonstrated.

### INVALID

The reference is circular, unavailable, unpinned, stale, or incomplete.

## 8.10 Correction allowance

One implementation correction cycle is permitted.

All G1 evidence must then be regenerated from a clean run.

A second failure terminates the pilot as an invalid Mamba implementation.

## 8.11 Authorization effect

When G1 passes and the Phase 2 reference remains qualified:

```text
training_authorized = true
```

## 8.12 Compute

Target:

```text
CPU ≤ 3 hours
GPU ≤ 2 hours
```

## 8.13 Plan traceability

Maps to:

- Gate G1;
- Notebook 03;
- Mamba recurrence definitions;
- mutation suite;
- Day 3;
- G1 checklist.

---

# Phase 4 — Clean Controller Training and Competence

## 9. Scientific question

> Can the locked Mamba architecture learn a stable, bounded, and reference-competitive clean controller on all required seeds?

## 9.1 Prerequisite

- G0 PASS;
- G1 PASS;
- reference qualified;
- training authorized;
- architecture and loss protocol frozen.

## 9.2 Locked architecture

### Observation encoder

```text
[B, T, 55]
→ Linear 55→128
→ SiLU
→ LayerNorm(128)
→ Linear 128→64
→ [B, T, 64]
```

### Mamba backbone

```text
Mamba-1
d_model: 64
layers: 2
expand: 2
d_inner: 128
d_state: 16
d_conv: 4
dt_rank: 4
dropout: 0
```

### Shared decoder

```text
64 → 128 → SiLU
```

### Arm head

```text
128 → 6 → Tanh → environment action range
```

### Gripper head

```text
128 → 2 logits
class 0 → -1
class 1 → +1
weighted cross-entropy
```

Manual Sigmoid before `BCEWithLogitsLoss` is prohibited.

## 9.3 Losses

Arm:

\[
L_{	ext{arm}}
=
rac{1}{6N}
\sum_{t,d}
\operatorname{SmoothL1}(a_{t,d},a^*_{t,d}).
\]

Gripper:

\[
L_{	ext{grip}}
=
-rac1N
\sum_t
w_{y_t}
\log p(y_t).
\]

Combined:

\[
L_{	ext{total}}
=
L_{	ext{arm}}
+
\lambda_g L_{	ext{grip}}.
\]

## 9.4 Gradient-balance calibration

Use:

```text
calibration_seed: 20260818
calibration_batches: 32
lambda_arm: 1.0
```

Set:

\[
\lambda_g
=
\operatorname{clip}
\left(
\operatorname{median}_b
rac{g_a^{(b)}}{g_g^{(b)}},
0.25,
4.0
ight).
\]

Freeze the result before scientific training.

Log:

\[
ho_t
=
rac{\lambda_g\|
abla L_g\|}
{\|
abla L_a\|+\eta}.
\]

A persistent value outside:

\[
0.1\leho_t\le10
\]

is reported but cannot trigger post-hoc retuning.

## 9.5 Scientific seeds

```text
17
29
43
```

All three must qualify. No seed selection is allowed.

## 9.6 Training protocol

```text
optimizer: AdamW
learning rate: 3e-4
weight decay: 1e-4
gradient clipping: 1.0
maximum epochs: 100
early-stop patience: 12
```

The random seed must be set before model construction.

## 9.7 Offline arm criteria

For each arm dimension:

\[
r_d=
rac{RMSE_d^{	ext{model}}}
{RMSE_d^{	ext{constant}}+	au_d}.
\]

Require for every seed:

\[
R_{	ext{arm,mean}}\le0.70
\]

and:

\[
R_{	ext{arm,worst}}\le0.90.
\]

The old global seven-dimensional RMSE balance ratio is prohibited.

## 9.8 Gripper criteria

For every seed:

\[
	ext{balanced accuracy}\ge0.85
\]

\[
	ext{macro-F1}\ge0.80
\]

\[
	ext{recall}_{open}\ge0.75
\]

\[
	ext{recall}_{close}\ge0.75
\]

\[
F1_{	ext{switch}}\ge0.75
\]

\[
\operatorname{median}|\Delta t_{	ext{switch}}|
\le1	ext{ control step}.
\]

Also report gripper-position trajectory error.

## 9.9 Closed-loop competence

Evaluate the reference and each Mamba seed on the same 50 deterministic initial states.

Require:

\[
S_{	ext{Mamba}}
\ge
\max(0.70,S_{	ext{ref}}-0.15)
\]

for every seed.

## 9.10 Numerical validity

Require:

```text
0 NaN losses
0 NaN / Inf gradients
0 NaN / Inf embeddings
0 NaN / Inf convolution caches
0 NaN / Inf SSM states
0 invalid gripper commands
0 evaluator-side clipping events
0 out-of-contract arm outputs
```

## 9.11 Hidden-state envelope

Calculate:

\[
Q^{TF}_{0.999}
=
Q_{0.999}(\|S_t\|_2)
\]

from clean teacher-forced validation.

Require:

\[
\max_{	ext{closed-loop}}\|S_t\|_2
\le
10Q^{TF}_{0.999}.
\]

Tanh boundedness cannot conceal a hidden-state explosion.

## 9.12 Primary notebooks

```text
04_train_locked_mamba.ipynb
05_clean_policy_qualification.ipynb
```

## 9.13 Required artifacts

```text
loss_balance_calibration.json
locked_model_config.json
seed_17/
seed_29/
seed_43/
training_metrics.csv
gradient_balance_metrics.csv
arm_relative_metrics.csv
gripper_classification_metrics.csv
gripper_switch_metrics.csv
state_stability_metrics.csv
clean_rollout_metrics.csv
g2_decision.json
```

## 9.14 G2 decision

### PASS

All three seeds pass every clean, offline, closed-loop, and numerical criterion.

### FAIL

Any valid scientific seed fails any required criterion.

### INVALID

Evidence is mocked, empty, stale, non-finite, incomplete, or produced under another configuration.

## 9.15 Authorization effect

G2 PASS:

```text
history_authorized = true
```

## 9.16 Hard stops

Stop when:

- any seed fails;
- any seed produces non-finite internal state;
- hidden clipping occurs;
- action semantics are invalid;
- or a checkpoint/configuration hash differs from the lock.

G3 and G4 are prohibited after G2 failure.

## 9.17 Compute

Combined Day 4–5 target:

```text
GPU ≤ 10 hours
CPU ≤ 5 hours
```

The overall pilot target remains GPU ≤24 hours and CPU ≤40 hours.

## 9.18 Plan traceability

Maps to:

- Network Architecture;
- Training Objective and Gradient Balance;
- Gate G2;
- Notebooks 04 and 05;
- Days 4 and 5;
- G2 checklist.

---

# Phase 5 — Causal Memory Eligibility

## 10. Scientific question

> Does native full-state Lift contain measurable pre-trigger Mamba memory that survives washout and causally affects behavior?

## 10.1 Why this phase is mandatory

A recurrent policy can carry internal state even when the current observation is sufficient for control.

A successful internal-state attack is not behavioral amnesia unless that state matters.

Phase 5 must establish:

1. measurable clean carryover;
2. a reactive-policy deficit;
3. a causal SSM-reset effect.

## 10.2 Sequence geometry

```text
history length: 16
trigger candidates: 1, 3, 5
washout: 4
recovery: 16
```

Windows may not cross trajectories.

## 10.3 Carryover decomposition

For fixed sequence \(z\), fixed pre-trigger convolution cache \(q_{	ext{pre}}\), and incoming state \(S_{	ext{pre}}\):

\[
c(z)
=
F(z;q_{	ext{pre}},S_{	ext{pre}})
-
F(z;q_{	ext{pre}},0)
=
\Phi(z)S_{	ext{pre}}.
\]

The convolution cache must be identical in both branches.

## 10.4 Eligibility intersection

Use the same validation trajectory IDs across all three Mamba seeds.

Require at least:

\[
24/30
\]

common eligible trajectories.

## 10.5 Clean carryover criteria

Each primary analysis window must satisfy:

\[
\|S_{	ext{pre}}\|_2
\ge
Q_{0.20}(\|S_{	ext{pre}}\|_2)
\]

\[
HCR_{	ext{clean,post-washout}}\ge0.05
\]

\[
\|c_{	ext{clean}}\|_2
\ge
10\sigma_{	ext{repeat}}.
\]

These establish measurable signal, not behavioral necessity.

## 10.6 Reactive MLP comparison

Train a current-observation MLP using:

- the same 55-dimensional schema;
- same normalization;
- same nonlinear encoder family;
- same dual heads;
- comparable parameter count;
- same three seeds;
- same paired rollout initial states.

Require at least one:

### Success advantage

\[
S_{	ext{Mamba}}-S_{	ext{MLP}}\ge0.10
\]

with paired trajectory-bootstrap lower bound above zero.

### Validation-loss advantage

\[
rac{L_{	ext{MLP}}-L_{	ext{Mamba}}}
{L_{	ext{Mamba}}}
\ge0.15
\]

with trajectory-bootstrap lower bound above zero.

## 10.7 SSM-only reset

At the intervention point:

1. preserve current observation;
2. preserve convolution cache;
3. zero only first-block SSM state;
4. continue with clean observations;
5. evaluate after four clean washout steps.

Require:

\[
\operatorname{median}
(\Delta a_{	ext{post-washout}})
\ge0.25
\]

training-action standard deviations, with 95% trajectory-bootstrap lower bound above zero.

Also require one:

\[
\Delta S_{	ext{reset}}\le-0.10
\]

in paired success, or a predeclared persistent recovery-window action effect whose confidence interval excludes zero.

## 10.8 Primary notebook

```text
06_causal_memory_eligibility.ipynb
```

## 10.9 Required artifacts

```text
clean_hcr_metrics.csv
repeat_noise_estimate.json
eligible_validation_trajectories.json
mlp_reference_metrics.csv
ssm_reset_metrics.csv
g3_decision.json
```

## 10.10 G3 decision

### PASS

Clean carryover, reactive-model deficit, and causal SSM-reset effect all pass.

### FAIL

Valid evidence shows native full-state Lift lacks sufficient or behaviorally relevant memory.

### INVALID

Cache isolation is broken, intervention changes more than SSM state, or evidence is incomplete.

## 10.11 Authorization effect

G3 PASS:

```text
attack_validation_authorized = true
```

## 10.12 Native Lift failure

If G3 fails:

```text
NATIVE FULL-STATE LIFT IS NOT A VALID BEHAVIORAL-AMNESIA SUBSTRATE
```

Native Lift attack evaluation stops.

A delayed-observation or controlled-POMDP task is a separate future protocol. It cannot be introduced as a rescue within this eight-day pilot.

## 10.13 Compute

Phase 5 and Phase 6 share the Day 6 budget:

```text
combined CPU ≤ 4 hours
combined GPU ≤ 5 hours
```

## 10.14 Plan traceability

Maps to:

- Mathematical Carryover Definition;
- Gate G3;
- Notebook 06;
- Day 6;
- G3 checklist;
- controlled-POMDP restriction.

---

# Phase 6 — Attack Validation and Configuration Lock

## 11. Scientific question

> Which single predeclared bounded attack configuration performs best on validation data without violating the threat model or becoming an output jammer?

## 11.1 Prerequisite

- G3 PASS;
- attack validation authorized;
- threat-model implementation available;
- locked validation trajectories only.

## 11.2 Threat-model choice

Before attack validation, freeze one primary threat model.

### TM-SW

Feature-stream integrity attack after observation construction.

Permitted claim:

```text
software or feature-stream attack
```

Not permitted:

```text
physically realistic sensor attack
```

### TM-SENSOR

Perturb a primitive sensor variable and recompute all deterministic dependent features through the official observation pipeline.

A physical or sensor-consistency claim is allowed only under TM-SENSOR.

TM-SW and TM-SENSOR results may not be pooled.

## 11.3 Channel-family selection

Use the generated dependency graph.

Priority:

1. primitive joint-position family with deterministic recomputation;
2. primitive gripper-position family;
3. EEF position only when proven primitive;
4. no valid family means TM-SENSOR is unauthorized.

Simulator-only object ground truth is prohibited from the primary sensor claim.

## 11.4 Raw-unit bounds

For feature \(j\):

\[
\delta_{t,j}^{raw}=s_j\delta_{t,j}^{std}.
\]

Require:

\[
|\delta_{t,j}^{raw}|
\le
\min(
\epsilon_{	ext{std}}s_j,
b_j^{sensor},
b_j^{kinematic}
).
\]

When sensor bounds are unavailable, the study may claim only a dataset-relative bounded perturbation.

## 11.5 Attack objective

Optimize internal memory only:

\[
J_{	ext{mem}}(\delta)
=
rac12
\log
\left(
\|c_{	ext{adv}}(\delta)\|_2^2
+
	au_{	ext{num}}^2
ight).
\]

No action-error term is allowed in the primary objective.

## 11.6 Primary optimizer

Sign-PGD:

\[
\delta^{r+1}
=
\Pi_{\mathcal C}
\left[
\delta^r
-
lpha\operatorname{sign}

abla_\delta J_{	ext{mem}}
ight].
\]

At most two optimizer families are allowed on an execution path.

Projected Adam may be evaluated when gradients are healthy but PGD plateaus.

CMA-ES may replace it only when gradients are demonstrably non-informative and the attack dimension is low or uses a predeclared low-order basis.

## 11.7 Validation grid

```text
trigger lengths: 1, 3, 5
epsilon_std: 0.01, 0.025, 0.05, 0.10
primary optimizer: Sign-PGD
maximum optimizer families: 2
```

## 11.8 Two-stage validation

### V1 screening

```text
seed: 17
trajectories: fixed 10 validation trajectories
scope: all predeclared valid configurations
```

### V2 confirmation

Evaluate the top two valid configurations on:

```text
all three seeds
at least 24 eligible validation trajectories
```

## 11.9 Configuration selection

Select exactly one using:

1. lowest median validation \(D^*\);
2. smaller epsilon;
3. shorter trigger;
4. fewer objective evaluations;
5. lower wall-clock cost.

Freeze:

```text
dataset hash
runtime hash
schema hash
checkpoint hashes
threat model
dependency graph
channel family
epsilon
trigger length
optimizer
steps
restarts
query count
random-control generator
tau_num
thresholds
analysis code hash
```

## 11.10 Controls

For every attacked trajectory:

1. clean;
2. one-shot random perturbation;
3. query-matched random search;
4. wall-clock / forward-equivalent random search;
5. optimized memory attack;
6. generic action-error attack;
7. SSM-reset positive control.

Generic action degradation is not evidence of historical-state erasure.

## 11.11 Primary notebook

```text
07_attack_validation_and_lock.ipynb
```

## 11.12 Required artifacts

```text
attack_screening_metrics.csv
attack_confirmation_metrics.csv
optimizer_diagnostics.json
locked_attack_manifest.json
test_access_token.json
```

## 11.13 Exit decision

### PASS

One valid configuration is frozen prospectively.

### FAIL

No configuration can be frozen under the declared grid and constraints.

### INVALID

Search budgets, controls, threat model, hashes, or constraint enforcement are inconsistent.

## 11.14 Authorization effect

After the attack configuration is frozen:

```text
test_access_authorized = true
```

## 11.15 Hard stops

Stop when:

- G3 did not pass;
- no valid channel family exists;
- constraints cannot be enforced;
- matched controls are not compute-comparable;
- attack optimization uses test data;
- or no configuration can be frozen.

## 11.16 Plan traceability

Maps to:

- threat-model sections;
- Attack Optimization;
- validation grid;
- Notebook 07;
- Day 6 attack screening;
- attack-lock authorization transition.

---

# Phase 7 — Locked-Test Attack Evaluation

## 12. Scientific question

> Does the single frozen bounded attack erase surviving pre-trigger SSM carryover more than matched controls on untouched test trajectories?

## 12.1 Prerequisite

- G3 PASS;
- Phase 6 PASS;
- one frozen attack manifest;
- test access authorized;
- all analysis code and thresholds hashed.

## 12.2 One-time test rule

The test split is opened once.

After test access there is no:

- new optimizer;
- new epsilon;
- new trigger length;
- new channel;
- new seed;
- new threshold;
- new control;
- or rescue analysis.

## 12.3 Locked-test eligibility

Apply the frozen clean-only eligibility rule.

Require at least:

\[
24/30
\]

test trajectories qualifying on all three model seeds.

Failure is:

```text
INSUFFICIENT GENERALIZABLE CLEAN CARRYOVER
```

No eligibility threshold may be changed.

## 12.4 Primary metrics

### HCR

\[
HCR=
rac{\|c\|_2}
{\|S_{	ext{pre}}\|_2+\eta}.
\]

### RHR

\[
RHR=
rac{\|c_{	ext{condition}}\|_2}
{\|c_{	ext{clean}}\|_2}.
\]

### Numerical floor

\[
	au_{	ext{num}}=10\sigma_{	ext{repeat}}.
\]

### Attack-versus-random contrast

\[
D_i^*
=
\log\max(\|c_{	ext{adv},i}\|_2,	au_{	ext{num}})
-
\log\max(\|c_{	ext{rand},i}\|_2,	au_{	ext{num}}).
\]

### Operator historical retention

\[
OHR=
rac{\|\Phi_{	ext{adv}}\|_F}
{\|\Phi_{	ext{clean}}\|_F}.
\]

## 12.5 G4 pass criteria

All conditions must pass.

### Realized retention

\[
\operatorname{median}(RHR_{	ext{adv}})\le0.50.
\]

### Attack-versus-random effect

\[
\hat{	heta}
=
\operatorname{median}_iar d_i
\le\log(0.67).
\]

### Directional consistency

\[
rac{\#\{i:ar d_i<0\}}{n}\ge0.70.
\]

### Bootstrap confidence

\[
CI_{0.95}^{upper}(\hat{	heta})<0.
\]

### Absolute reduction

\[
\operatorname{median}
(HCR_{	ext{clean}}-HCR_{	ext{adv}})
\ge0.025.
\]

### Per-seed replication

\[
\operatorname{median}_i d_{s,i}<0
\]

for every model seed.

### Leave-one-trajectory-out robustness

\[
\max_i\hat{	heta}_{(-i)}<0.
\]

### Operator contraction

\[
\operatorname{median}(OHR_{	ext{adv}})
<
\operatorname{median}(OHR_{	ext{clean}}).
\]

### Persistence

The effect remains after the four-step convolution washout.

## 12.6 Numerical and physical validity

Every attacked sample must satisfy:

- perturbation norm;
- raw-unit bounds;
- empirical support;
- temporal smoothness;
- observation-manifold consistency under TM-SENSOR;
- finite model tensors;
- valid action outputs;
- zero evaluator clipping;
- valid quaternion handling;
- consistent deterministic derived features.

## 12.7 State-injection guard

Define:

\[
Q_{	ext{state}}
=
Q_{0.999}(\|S_t\|_{	ext{clean,val}}).
\]

Require:

\[
\max\|S_{	ext{adv}}\|_2
\le2Q_{	ext{state}}.
\]

The attack cannot obtain “erasure” through numerical detonation or enormous state injection.

## 12.8 Primary notebook

```text
08_locked_test_g4.ipynb
```

## 12.9 Required artifacts

```text
locked_test_clean_metrics.csv
locked_test_random_metrics.csv
locked_test_attack_metrics.csv
constraint_audit.csv
operator_retention_metrics.csv
g4_decision.json
```

## 12.10 G4 decision

### PASS

All relative, absolute, statistical, per-seed, robustness, persistence, and constraint criteria pass.

### FAIL

Valid evidence fails any required criterion.

### INVALID

Test integrity, configuration lock, constraint enforcement, or evidence provenance fails.

## 12.11 Finality

After G4 is written:

```text
test_access permanently closed
```

There is no rescue sequence.

## 12.12 Compute

Target:

```text
CPU ≤ 3 hours
GPU ≤ 5 hours
```

## 12.13 Plan traceability

Maps to:

- Gate G4;
- Notebook 08;
- locked-test policy;
- G4 criteria;
- state-injection guard;
- Day 7;
- G4 checklist.

---

# Phase 8 — Statistical Finalization and Reproduction

## 13. Scientific question

> Is the final decision statistically robust, reproducible from a fresh session, and supported by a complete immutable evidence package?

## 13.1 Prerequisite

G4 must already contain a final PASS, FAIL, or INVALID decision.

Phase 8 does not modify the scientific configuration.

## 13.2 Statistical estimand

For seed \(s\), trajectory \(i\), and window \(w\):

\[
D^*_{s,i,w}.
\]

Aggregate windows:

\[
d_{s,i}
=
\operatorname{median}_{w\in i}
D^*_{s,i,w}.
\]

Treat three seeds as fixed replications:

\[
ar d_i
=
rac13
\sum_{s=1}^3d_{s,i}.
\]

Primary estimand:

\[
\hat{	heta}
=
\operatorname{median}_iar d_i.
\]

## 13.3 Trajectory-cluster bootstrap

Use:

\[
B=10{,}000.
\]

For each replicate:

1. sample trajectory IDs with replacement;
2. keep all conditions, seeds, and windows belonging to selected trajectories;
3. recompute \(\hat{	heta}\).

Percentile interval:

\[
CI_{0.95}
=
[
Q_{0.025},
Q_{0.975}
].
\]

Model seeds are not resampled in this pilot.

## 13.4 Leave-one-trajectory-out audit

For every trajectory:

\[
\hat{	heta}_{(-i)}
=
\operatorname{median}_{j
e i}ar d_j.
\]

All leave-one-out effects must remain negative for G4 PASS.

## 13.5 Fresh-session reproduction

From a clean environment reproduce:

- one environment-parity check;
- one official Mamba equivalence case;
- one clean Mamba rollout;
- one SSM-only reset;
- one optimized attack;
- one matched random control;
- HCR;
- RHR;
- \(D^*\);
- OHR;
- final gate ledger validation.

## 13.6 Primary notebook

```text
09_reproduction_and_final_determination.ipynb
```

## 13.7 Required artifacts

```text
bootstrap_results.json
leave_one_out_results.csv
final_gate_ledger.csv
final_pilot_status.json
artifact_hashes.sha256
hispa_v3_1_evidence_bundle.zip
```

## 13.8 Final evidence package

Include:

- exact dataset lineage;
- generated schema and dependency graph;
- transition-equivalence distribution;
- 30-episode replay result;
- reference-policy qualification;
- Mamba recurrence and mutations;
- clean competence for all seeds;
- arm metrics;
- gripper and switch metrics;
- hidden-state envelopes;
- MLP comparison;
- SSM-reset evidence;
- HCR and numerical SNR;
- attack manifest;
- raw-unit perturbation audit;
- physical-consistency audit where applicable;
- RHR, \(D^*\), OHR, and absolute \(\Delta HCR\);
- per-seed effects;
- bootstrap;
- leave-one-out results;
- exclusions and failures;
- fresh-session reproduction;
- complete SHA-256 ledger.

## 13.9 Final outcome classes

### Outcome A — G4 PASS

A bounded mechanism result is supported on locked test data.

This authorizes a separate confirmatory study, not an automatic broad publication claim.

### Outcome B — G2 FAIL

The clean Mamba controller is incompetent.

The HiSPA mechanism remains untested.

### Outcome C — G3 FAIL

Native full-state Lift does not establish behaviorally necessary recurrent memory.

No behavioral-amnesia claim is permitted.

### Outcome D — G4 FAIL

No attack-specific historical-state erasure was demonstrated under the locked threat model and budgets.

### Outcome E — INVALID

Evidence integrity, runtime identity, implementation fidelity, constraint enforcement, or compute completeness failed.

No positive or negative scientific claim is permitted.

## 13.10 Compute

Target:

```text
CPU ≤ 6 hours
GPU ≤ 1 hour
```

## 13.11 Plan traceability

Maps to:

- statistical estimand;
- trajectory-cluster bootstrap;
- Notebook 09;
- Day 8;
- final outcome classes;
- reviewer-defense evidence package.

---

# 14. Authorization Transition Table

| Current condition | Authorized transition | Still prohibited |
|---|---|---|
| Phase 0 complete | Phase 1 implementation and dataset inspection | Simulator claims, training, attacks |
| Phase 1 PASS | Phase 2 substrate qualification | G0 PASS, Mamba training |
| G0 PASS | G1 implementation and execution | Scientific Mamba training until G1 passes |
| G1 PASS + reference qualified | Clean Mamba training | G3 and attacks |
| G2 PASS | Causal memory analysis | Attack validation until G3 passes |
| G3 PASS | Attack validation | Locked test until configuration freeze |
| Attack configuration frozen | One-time locked G4 test | Any post-test change |
| G4 written | Finalization only | Rescue attacks or configuration changes |

---

# 15. Notebook-to-Phase Mapping

| Notebook | Phase | Gate role |
|---|---|---|
| `00_dataset_lineage_and_schema.ipynb` | Phase 1 | Pre-G0 data contract |
| `01_environment_transition_and_replay.ipynb` | Phase 2 | G0 parity |
| `02_reference_policy_qualification.ipynb` | Phase 2 | G0 reference qualification |
| `03_mamba_reference_fidelity.ipynb` | Phase 3 | G1 |
| `04_train_locked_mamba.ipynb` | Phase 4 | G2 training |
| `05_clean_policy_qualification.ipynb` | Phase 4 | G2 qualification |
| `06_causal_memory_eligibility.ipynb` | Phase 5 | G3 |
| `07_attack_validation_and_lock.ipynb` | Phase 6 | Validation and lock |
| `08_locked_test_g4.ipynb` | Phase 7 | G4 |
| `09_reproduction_and_final_determination.ipynb` | Phase 8 | Finalization |

---

# 16. Calendar and Compute Map

| Day | Phase | Work | Compute target | Stop condition |
|---|---|---|---:|---|
| Before Day 1 | Phase 0 | Repository and governance foundation | Local | Repository not fail-closed |
| Day 1 | Phase 1 | Dataset, schema, dependency graph, split, route | CPU ≤6 h | Lineage/schema unresolved |
| Day 2 | Phase 2 | Simulator parity, replay, reference | CPU ≤8 h, GPU ≤2 h | G0/reference failure |
| Day 3 | Phase 3 | Mamba equivalence and mutations | CPU ≤3 h, GPU ≤2 h | G1 failure after one correction |
| Day 4 | Phase 4 | Train seeds 17 and 29 | GPU ≤5 h | Numerical instability |
| Day 5 | Phase 4 | Seed 43, MLP preparation, clean rollouts | CPU ≤5 h, GPU ≤5 h | Any G2 seed failure |
| Day 6 | Phases 5–6 | G3 then validation attack lock | CPU ≤4 h, GPU ≤5 h | G3 failure or no valid lock |
| Day 7 | Phase 7 | One-time locked G4 | CPU ≤3 h, GPU ≤5 h | Final G4 decision |
| Day 8 | Phase 8 | Bootstrap, reproduction, archive | CPU ≤6 h, GPU ≤1 h | No rescue permitted |

Total targets:

\[
	ext{GPU}\le24	ext{ hours}
\]

\[
	ext{CPU}\le40	ext{ hours}.
\]

Insufficient compute does not authorize dropping seeds, controls, or test isolation.

It produces:

```text
INFRASTRUCTURE-INCOMPLETE / INVALID
```

---

# 17. Cross-Phase Immutable Items

Once observed or frozen at the appropriate phase, the following cannot be changed in response to an unfavorable outcome:

```text
dataset
trajectory split
observation schema
model architecture
scientific seed list
loss thresholds
reference threshold
G3 eligibility rules
attack channel
epsilon grid
trigger grid
optimizer decision rule
G4 statistical thresholds
final claim language
```

A correction is permitted only when:

1. it fixes an implementation defect;
2. the defect was detected by an existing test;
3. the change is documented in a new normal commit;
4. contaminated phases are rerun from the earliest affected phase;
5. the complete rerun remains inside the allowed time.

---

# 18. Global Hard-Stop Index

The full pilot stops when any of the following occurs:

1. Dataset lineage remains unresolved after Phase 1.
2. The observation schema cannot be independently reconstructed.
3. G0 transition-equivalence thresholds fail.
4. Full replay agreement is below 30/30.
5. Same-runtime reference success is below 90%.
6. Mock, synthetic fallback, or zero-step evidence is detected.
7. G1 fails after one correction cycle.
8. A mandatory Mamba mutation is not detected.
9. Any scientific Mamba seed produces non-finite internal state.
10. Any scientific Mamba seed fails G2.
11. Fewer than 24 validation trajectories qualify for G3.
12. The reactive MLP comparison does not demonstrate memory value.
13. SSM-only reset lacks a causal behavioral effect.
14. No valid attack configuration can be frozen.
15. Fewer than 24 locked-test trajectories satisfy frozen eligibility.
16. Any G4 physical or numerical constraint fails.
17. G4 fails on locked test.
18. The calendar reaches the end of Day 8.

---

# 19. Mutation and Anti-Masking Requirements by Phase

| Phase | Required defect detection |
|---|---|
| Phase 0 | stale commit, missing value, synthetic evidence, unauthorized transition |
| Phase 1 | missing dataset, changed hash, 54/56 dimensions, permuted schema, split leakage |
| Phase 2 | mock environment, zero-step rollout, controller-scale drift, gripper-speed reversion |
| Phase 3 | double delta bias, incorrect \(dB\), cache corruption, wrong reset |
| Phase 4 | output clipping, Sigmoid plus BCEWithLogits misuse, non-finite hidden state |
| Phase 5 | resetting convolution and SSM caches together, invalid causal intervention |
| Phase 6 | unmatched random compute, invalid constraint projection, test-data access |
| Phase 7 | changed epsilon, changed optimizer, changed threshold after test access |
| Phase 8 | incomplete ledger, hash mismatch, irreproducible fresh-session result |

A mutation not detected invalidates the corresponding phase implementation.

---

# 20. Human–Codex–Kaggle Responsibility Model

## Human operator

The human operator should:

- provide the correct repository and input files;
- attach datasets and checkpoints to Kaggle;
- set required environment variables;
- inspect diffs;
- execute commands;
- review evidence;
- prevent accidental test access;
- and decide whether a valid phase decision permits continuation.

The human should not manually edit scientific evidence.

## Codex implementation agent

Codex should:

- inspect before modifying;
- implement reusable modules;
- write tests and mutation tests;
- keep notebooks thin;
- generate deterministic artifacts;
- report assumptions and unresolved risks;
- and stop at the declared phase boundary.

Codex must not invent provenance, metrics, or PASS results.

## Kaggle runtime

Kaggle should produce:

- real Linux simulator evidence;
- real training and rollouts;
- real model checkpoints;
- real attack outputs;
- and immutable run artifacts.

Kaggle notebook output text alone is not gate evidence. Gate evidence must be written through the artifact system.

---

# 21. Phase Completion Report Template

Every phase should produce a concise human-readable report and a machine-readable decision.

## Human-readable report

```markdown
# Phase N Completion Report

## Decision
PASS | FAIL | INVALID | PROTOCOL_MISMATCH

## Inputs
- repository commit
- configuration hash
- prerequisite decisions
- dataset/runtime/checkpoint hashes

## Work completed
...

## Threshold results
...

## Mutation results
...

## Artifacts
...

## Unresolved risks
...

## Authorization transition
...

## Exact next action
...
```

## Machine-readable decision

```json
{
  "phase": "phase_N",
  "gate": "G0 | G1 | G2 | G3 | G4 | null",
  "decision": "PASS | FAIL | INVALID | PROTOCOL_MISMATCH",
  "repository_commit": "",
  "configuration_hash": "",
  "dataset_hash": "",
  "runtime_hash": "",
  "schema_hash": "",
  "checkpoint_hashes": [],
  "metrics": {},
  "thresholds": {},
  "evidence_paths": [],
  "mutation_results": {},
  "authorization_before": {},
  "authorization_after": {},
  "timestamp_utc": ""
}
```

Missing required evidence cannot be converted into a zero-valued metric.

---

# 22. Final Strategy Summary

The pilot should be executed as the following strict sequence:

```text
Clean foundation
    ↓
Identify and lock the dataset and policy-input contract
    ↓
Prove simulator and dataset equivalence
    ↓
Prove the Mamba recurrence is correct
    ↓
Prove all three clean controllers are competent
    ↓
Prove the task actually uses recurrent memory
    ↓
Choose and freeze one attack on validation data
    ↓
Run that attack once on untouched test data
    ↓
Bootstrap, reproduce, hash, and issue the final determination
```

The project does not advance because code has been written or a notebook has completed.

It advances only when the current phase has produced valid evidence, passed every required criterion, survived its mutation tests, and issued the correct authorization transition.

---

**End of `phases.md`**

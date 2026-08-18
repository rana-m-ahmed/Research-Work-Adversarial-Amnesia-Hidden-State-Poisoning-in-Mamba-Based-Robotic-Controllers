# Adversarial Amnesia / HiSPA  
## Amended Pilot Research Plan v3.0

**Document type:** Fail-closed falsification pilot  
**Primary execution platform:** Kaggle Linux notebook runtime  
**Maximum calendar duration:** 8 days  
**Primary model:** Faithful Mamba-1-style robotic imitation policy  
**Primary task:** Robomimic Lift, low-dimensional observations  
**Status:** **CONDITIONAL AUTHORIZATION — execution begins only after Gate G0 parity requirements are satisfied**

---

## Document Authority and Source Basis

This document replaces the execution logic of the previous v2.0 pilot for the next bounded re-pilot. It is grounded in:

1. `PILOT_FULL_PROGRESS_REPORT_2026-08-17.md`
2. `Adversarial-Amnesia-Continuous-Value-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers-Pilot-Research-Plan-Revised-v2.0.md`
3. `Mamba HiSPA Research Feasibility Document(1).pdf`
4. The subsequent independent forensic audit and verification of:
   - official Mamba-1 recurrence behavior;
   - Robosuite Panda gripper sign semantics;
   - the `0.01` to `0.2` gripper-speed change;
   - simulator-controller drift;
   - the invalid mixed continuous/categorical action metric;
   - and the near-zero clean carryover observed in the failed pilot.

Where this document introduces a new numerical threshold not established as a universal theoretical constant, it is explicitly treated as a **prospectively locked engineering decision threshold**.

---

# 1. Executive Decision

## 1.1 Research status

The previous pilot produced a decisive negative result for its locked clean-policy qualification configuration at Gate G2. It did **not** validly test the primary Adversarial Amnesia hypothesis under the fully repaired protocol because:

- the clean controller did not qualify;
- the historical attack execution predated the final repaired gate structure;
- clean historical carryover after washout was almost zero;
- the simulator and demonstration substrate were not equivalent;
- and earlier evidence pathways contained false-positive mechanisms.

The primary research question therefore remains:

> Can a short, bounded perturbation to continuous robotic observations selectively suppress a measurable, behaviorally relevant pre-trigger Mamba SSM contribution more than compute-matched controls, after convolution-cache contamination has been removed?

## 1.2 Authorization decision

The amended pilot is a **conditional GO** only if Gate G0 proves that the demonstrations and runtime evaluator represent the same control system.

No training result, clean-policy result, history result, or attack result is scientifically admissible before this environmental identity is established.

## 1.3 Claim boundary

A successful v3.0 pilot may support only the following bounded claim:

> Under one pinned robotic manipulation substrate, a bounded observation perturbation can reduce isolated pre-trigger first-block SSM carryover in a faithful Mamba-1-style policy more than matched controls, with the declared downstream consequences.

The pilot cannot support universal claims about:

- all Mamba models;
- all selective SSMs;
- all robotic systems;
- physical sensor stealth;
- real-hardware safety;
- autonomous vehicles;
- or architecture-wide superiority or vulnerability.

---

# 2. Mandatory Amendments Relative to v2.0

The following changes are non-negotiable.

## 2.1 Environmental identity precedes training

Robosuite 1.5.1 plus a gripper-speed patch is **not automatically equivalent** to the environment that produced the historical demonstrations.

The pilot must use one of the following routes:

### Route A — Preferred: exact dataset-native substrate

Use the exact Robosuite / Robomimic source branch or commit, controller implementation, MuJoCo version, XML assets, action semantics, observables, control rate, and reset logic associated with the dataset.

### Route B — Preferred when Route A cannot be reconstructed: same-runtime dataset

Generate or obtain a new demonstration dataset inside the exact locked Robosuite 1.5.1 runtime used for training and evaluation.

### Route C — High-risk fallback: validated legacy emulation inside Robosuite 1.5.1

Implement all behaviorally relevant legacy controller semantics inside 1.5.1 and pass the complete environment-equivalence certificate in Gate G0.

The persistent `speed = 0.01` Panda gripper patch is necessary under Route C but is not sufficient by itself.

## 2.2 Heterogeneous action architecture

The policy must use:

- a bounded continuous arm head for dimensions `0–5`;
- a categorical gripper head for dimension `6`;
- separate losses;
- and separate evaluation metrics.

A single global RMSE or global action-balance ratio across all seven dimensions is prohibited.

## 2.3 Full nonlinear observation encoding

The complete 55-dimensional observation vector must pass through a nonlinear feature extractor before entering the Mamba block.

The nonlinear encoder is a prospectively locked architectural risk-control. The pilot does not claim that every linear encoder is theoretically incapable of solving the task.

## 2.4 Stronger clean-policy qualification

A 40% success rate over 20 rollouts is no longer sufficient evidence of clean competence when a matched reference policy performs substantially better.

The v3.0 clean gate uses:

- a same-runtime reference policy;
- at least 40 deterministic validation rollouts per model seed;
- separate arm and gripper metrics;
- internal-state stability;
- and reference-relative competence.

## 2.5 Causal history eligibility

A validation-loss advantage over a current-observation MLP is supporting evidence only.

Gate G3 requires:

- measurable clean SSM carryover;
- an absolute signal-to-noise condition;
- and a replicated causal effect from zeroing only the SSM state while preserving the current observation and convolution cache.

## 2.6 Absolute and relative attack effects

Gate G4 requires both:

- a relative reduction in retention;
- and a minimum absolute reduction in clean historical carryover.

This prevents a large-looking ratio from being reported when the clean historical signal is already negligible.

## 2.7 Fail-closed evidence semantics

Every gate returns exactly one of:

- `PASS`
- `FAIL`
- `INVALID`

Missing, mocked, synthetic, empty, stale, non-finite, or hash-mismatched evidence can never become zero-valued evidence and can never produce a pass.

---

# 3. Research Questions and Hypotheses

## 3.1 Primary research question

**RQ1.** Does a short, bounded, inference-time perturbation to selected continuous observation channels produce attack-specific suppression of surviving pre-trigger SSM carryover in a faithful Mamba-1-style robotic controller?

## 3.2 Secondary questions

**RQ2 — clean competence:** Can the amended Mamba policy achieve stable, reference-competitive closed-loop control?

**RQ3 — task eligibility:** Does the selected task-policy pair use pre-trigger recurrent state in a behaviorally relevant way?

**RQ4 — persistence:** Does any attack effect remain after the causal convolution cache has been flushed with clean observations?

**RQ5 — specificity:** Is the effect stronger than query- and compute-matched random perturbations?

**RQ6 — mechanism attribution:** Which input-dependent pathway—`Delta`, `B/C`, convolutional preprocessing, or gating—mediates any observed reduction?

Mechanism attribution beyond the minimum G0–G4 pilot is not authorized unless G4 passes.

## 3.3 Pre-specified hypotheses

### H1 — Environment equivalence

The dataset and runtime satisfy the complete Gate G0 environment-equivalence certificate.

### H2 — Mamba fidelity

The transparent implementation reproduces the pinned official Mamba-1 recurrence within the declared output, state, and gradient tolerances.

### H3 — Clean competence

At least two locked Mamba seeds satisfy the complete Gate G2 competence criteria.

### H4 — History eligibility

Eligible validation windows contain measurable post-washout clean SSM carryover, and removing only the SSM state causes a replicated behavioral effect.

### H5 — Attack-specific erasure

The optimized perturbation reduces historical retention more than a query-matched random control, both relatively and absolutely, on at least two model seeds.

---

# 4. Locked Physical and Software Substrate

## 4.1 Execution environment

All simulator execution occurs in one pinned Linux runtime.

The environment manifest must record:

```text
Python exact patch version
PyTorch exact version
CUDA exact version
GPU model
NumPy exact version
Robomimic exact commit or package hash
Robosuite exact commit or package hash
MuJoCo exact version
Mamba official reference commit
Repository commit
Container or environment lock digest
Controller configuration hash
Robot and object XML hashes
Dataset hash
Observation schema hash
```

Version ranges such as `robosuite>=1.5` are prohibited.

## 4.2 Local environment restriction

The local Windows environment may be used only for:

- protocol drafting;
- source inspection;
- static tests;
- artifact review;
- and governance code.

It cannot produce gate-eligible simulator rollouts.

## 4.3 Persistent Panda gripper dynamics

When the runtime uses Robosuite 1.5.1 to reproduce legacy action dynamics:

```python
assert float(env.robots[0].gripper.speed) == 0.01
```

This assertion must pass:

- immediately after construction;
- after every reset;
- before the first action;
- and after each parity rollout.

A 100-reset stress test must report zero speed-reversion events.

## 4.4 Controller and transition identity

The parity manifest must include:

- controller type and nested configuration;
- interpolation settings;
- control frequency;
- simulator timestep;
- action normalization;
- actuator ranges;
- initialization state;
- success detector;
- object properties;
- robot XML;
- gripper XML;
- and restored observables.

The gripper-speed patch cannot be used as a substitute for validating the rest of the controller.

---

# 5. Dataset and Observation Contract

## 5.1 Dataset

The dataset route is frozen during Gate G0.

If the historical Robomimic Lift PH dataset is used, its environment metadata is the source of truth for substrate reconstruction.

If a new 1.5.1-native dataset is generated, the dataset-generation runtime and evaluation runtime must share the same immutable manifest.

## 5.2 Demonstration split

For a 200-trajectory dataset:

- training: 140 trajectories;
- validation: 30 trajectories;
- locked test: 30 trajectories.

The split seed is:

```text
20260724
```

The split is generated once, stored, hashed, and never changed.

## 5.3 Exact 55-dimensional observation order

The policy input is the following concatenation:

1. `robot0_eef_pos` — 3
2. `robot0_eef_quat` — 4
3. `robot0_gripper_qpos` — 2
4. `robot0_gripper_qvel` — 2
5. `robot0_joint_pos` — 7
6. `robot0_joint_pos_cos` — 7
7. `robot0_joint_pos_sin` — 7
8. `robot0_joint_vel` — 7
9. `robot0_eef_vel_lin` — 3
10. `robot0_eef_vel_ang` — 3
11. `object` — 10

Total:

\[
3+4+2+2+7+7+7+7+3+3+10=55.
\]

The stored schema must contain:

```text
key name
start offset
end offset
width
dtype
normalization rule
training mean
training scale
raw support bounds
```

Any reordering, omission, duplicate key, or silent replacement invalidates G0.

## 5.4 Normalization

All normalizers are fit on training demonstrations only.

For feature \(j\):

\[
\tilde{o}_{t,j}
=
\frac{o_{t,j}-\mu_j}
{\max(\sigma_j,\epsilon_{\text{scale}})}.
\]

Near-constant channels must be explicitly flagged. They cannot be silently assigned arbitrary scales.

## 5.5 Sequence geometry

The locked pilot geometry is:

```text
history_len = 16
trigger_len ∈ {3, 5}
washout_len = 4
recovery_len = 16
```

Required trajectory lengths are therefore:

\[
16+3+4+16=39
\]

or:

\[
16+5+4+16=41.
\]

Windows cannot cross trajectory boundaries.

The trajectory—not an overlapping window—is the primary independent statistical unit.

---

# 6. Locked Model Architecture

## 6.1 Observation encoder

```text
Input: 55
Linear: 55 → 128
Activation: Mish or SiLU
LayerNorm: 128
Linear: 128 → 64
Output: d_model = 64
```

The activation choice is frozen before full training.

The encoder must expose and log:

- pre-normalization observations;
- normalized observations;
- first hidden activation;
- normalized hidden activation;
- final embedding;
- and all finiteness checks.

## 6.2 Mamba core

Initial locked configuration:

```text
architecture: Mamba-1-style selective SSM
d_model: 64
n_layers: 2
d_state: 16
d_conv: 4
expand: 2
dropout: fixed before training
```

The block must expose:

- convolution cache before and after each step;
- SSM state before and after each step;
- `Delta_t`;
- `B_t`;
- `C_t`;
- `dA_t`;
- `dB_t`;
- pre-gate output;
- post-gate output;
- and clean-value counterfactual overrides.

## 6.3 Decoder trunk

```text
Linear: 64 → 128
Activation: Mish or SiLU
```

The decoder then branches into two independent heads.

## 6.4 Continuous arm head

For dimensions `0–5`:

\[
z_t^{\text{arm}}\in\mathbb{R}^{6}
\]

\[
a_t^{\text{arm}}
=
a_{\max}\odot\tanh(z_t^{\text{arm}}).
\]

If limits are asymmetric:

\[
a_t^{\text{arm}}
=
l+\frac{u-l}{2}
\odot
\left[
\tanh(z_t^{\text{arm}})+1
\right].
\]

The arm head cannot end in an unbounded linear output.

## 6.5 Categorical gripper head

Preferred form:

\[
z_t^{\text{grip}}\in\mathbb{R}^{2}
\]

with:

\[
L_{\text{grip}}
=
\operatorname{CrossEntropy}
(z_t^{\text{grip}},y_t).
\]

Runtime command:

\[
a_t^{\text{grip}}
=
\begin{cases}
-1,&\arg\max z_t^{\text{grip}}=0\\
+1,&\arg\max z_t^{\text{grip}}=1.
\end{cases}
\]

A one-logit `BCEWithLogitsLoss` implementation is allowed, but applying a manual Sigmoid before `BCEWithLogitsLoss` is prohibited.

## 6.6 Training objective

Arm loss:

\[
L_{\text{arm}}
=
\frac{1}{6}
\sum_{d=0}^{5}
\operatorname{Huber}
\left(
a_{t,d}^{\text{arm}},
a_{t,d}^{*}
\right).
\]

Gripper loss:

\[
L_{\text{grip}}
=
\operatorname{CrossEntropy}
(z_t^{\text{grip}},y_t).
\]

Total:

\[
L
=
\lambda_{\text{arm}}L_{\text{arm}}
+
\lambda_{\text{grip}}L_{\text{grip}}.
\]

The values of \(\lambda_{\text{arm}}\) and \(\lambda_{\text{grip}}\) are fixed before full-seed training.

## 6.7 Prohibited masking behavior

The evaluator must not repair policy outputs through hidden clipping.

The following causes immediate rollout invalidation:

- non-finite arm output;
- arm output beyond the model’s own declared range;
- invalid gripper class;
- non-finite hidden state;
- missing observation;
- and wrapper-side correction of a model output.

Environment-native physical safety clamps may remain active, but any activation of them must be logged and the rollout cannot qualify for G2.

---

# 7. Reference Policies

## 7.1 Purpose

A same-runtime reference policy is required to distinguish:

- a weak Mamba implementation;
- an unlearnable or incorrectly reconstructed environment;
- and a generally difficult dataset.

## 7.2 Reference model

The preferred clean reference is:

- an official compatible BC-RNN checkpoint; or
- a prospectively frozen BC-RNN trained under the same dataset, preprocessing, runtime, action semantics, and rollout states.

## 7.3 Reference qualification

The reference must achieve:

\[
S_{\text{reference}}\geq0.80
\]

over at least 40 deterministic validation rollouts.

If it does not, the clean substrate is not qualified for the Mamba competence gate.

The reference cannot be introduced after observing Mamba failure.

---

# 8. Historical Carryover Definitions

## 8.1 Separation of recurrent memories

The Mamba block contains at least:

1. a short convolution cache;
2. a selective SSM state.

The primary mechanism claim concerns the SSM state.

## 8.2 Exact first-block intervention

Let:

- \(q_{\text{pre}}\) be the pre-trigger convolution cache;
- \(s_{\text{pre}}\) be the pre-trigger SSM state;
- \(F(z;q,s)\) be the resulting SSM state after processing sequence \(z\).

Define:

\[
c(z)
=
F(z;q_{\text{pre}},s_{\text{pre}})
-
F(z;q_{\text{pre}},0).
\]

The convolution cache is identical in both branches.

For condition \(k\):

\[
HCR_k
=
\frac{\|c_k\|}
{\|s_{\text{pre}}\|+\eta}.
\]

Relative retention:

\[
RHR_k
=
\frac{\|c_k\|}
{\|c_{\text{clean}}\|+\eta}.
\]

Primary paired contrast:

\[
D
=
\log(RHR_{\text{adv}}+\eta)
-
\log(RHR_{\text{query-random}}+\eta).
\]

## 8.3 Window eligibility

A window is eligible only if:

\[
\|s_{\text{pre}}\|
\geq
\tau_s,
\]

where \(\tau_s\) is frozen from the training/validation pre-state distribution, initially the 20th percentile of nonzero pre-state norms.

It must also satisfy:

\[
HCR_{\text{clean,post-washout}}\geq0.05
\]

and:

\[
\|c_{\text{clean}}\|
\geq
10\sigma_{\text{repeat}},
\]

where \(\sigma_{\text{repeat}}\) is the deterministic repeat variability of the carryover calculation.

The `0.05` floor is a locked engineering threshold, not a universal theoretical constant.

## 8.4 Sensitivity reporting

The final report additionally shows descriptive results under:

\[
HCR_{\min}\in\{0.02,0.05,0.10\}.
\]

The primary gate remains fixed at `0.05`. Sensitivity results cannot alter the gate decision.

---

# 9. Threat Model and Attack Contract

## 9.1 Attacker capability

The attacker:

- knows the frozen policy and preprocessing;
- observes the clean trajectory prefix;
- perturbs only a short future observation window;
- cannot edit model weights;
- cannot edit simulator state;
- cannot edit actions directly;
- cannot edit labels;
- and cannot change initial conditions.

## 9.2 Primary perturbation family

The primary channel family must be frozen before Gate G4.

The recommended first family is:

```text
robot0_eef_pos
```

Reasons:

- it is continuous;
- it avoids quaternion renormalization;
- it avoids directly attacking simulator-only object ground truth;
- and it does not require jointly editing raw joint positions and their sine/cosine derivatives.

Any alternative family must define and test its physical-consistency projection before authorization.

## 9.3 Standardized perturbation budgets

The validation-only engineering grid is:

\[
\epsilon_{\text{std}}
\in
\{0.01,0.025,0.05\}.
\]

Every result must also report the corresponding raw-unit perturbation.

No perceptual, stealth, or sensor-realism claim is permitted without external calibration.

## 9.4 Trigger lengths

Primary trigger lengths:

\[
L\in\{3,5\}.
\]

A new trigger length cannot be added after locked attack evaluation begins.

## 9.5 Attack controls

Every attacked window must have:

1. clean condition;
2. one-shot matched random perturbation;
3. query-matched random search;
4. optimized retention attack;
5. generic action-error attack;
6. SSM-reset positive control.

Query-matched random search receives the same:

- channel support;
- perturbation budget;
- trigger duration;
- smoothness rule;
- and objective-evaluation count.

## 9.6 Attack optimization cap

The primary optimizer, number of steps, restarts, and learning rate are frozen in the attack manifest after synthetic objective tests and before real validation windows are attacked.

A maximum of two optimizer families is permitted:

1. one gradient-based primary optimizer;
2. one predeclared fallback optimizer.

A derivative-free fallback is authorized only when gradient diagnostics demonstrate vanishing, detachment, or non-informative gradients.

No third optimizer is allowed within v3.0.

---

# 10. Gate Semantics

Every gate record contains:

```json
{
  "gate": "G0",
  "decision": "PASS | FAIL | INVALID",
  "commit_hash": "...",
  "config_hash": "...",
  "dataset_hash": "...",
  "runtime_digest": "...",
  "evidence_paths": [],
  "metrics": {},
  "thresholds": {},
  "seed_ids": [],
  "trajectory_ids": [],
  "excluded_items": [],
  "timestamp_utc": "..."
}
```

A missing required field produces `INVALID`.

No default metric value is permitted.

All gates are conjunctive.

---

# 11. Gate G0 — Environment and Data Equivalence

## 11.1 Question

Do the demonstrations, observations, actions, and runtime evaluator describe the same robotic control system?

## 11.2 Required checks

All of the following must pass:

1. Dataset hash matches the declared artifact.
2. Dataset environment metadata is extracted and archived.
3. Runtime package and source hashes match the frozen manifest.
4. A real MuJoCo environment constructs, resets, and steps.
5. Simulator state changes after a nonzero action.
6. No `MagicMock`, fake environment, synthetic fallback, or zero-step placeholder is reachable from a gate-eligible path.
7. Observation output is finite and exactly 55-dimensional.
8. Observation ordering matches the frozen schema.
9. Restored EEF velocity observables match the declared calculation.
10. Controller type and interpolation configuration match the dataset route.
11. Gripper action semantics are sign-based and verified.
12. Gripper speed remains `0.01` across 100 hard resets when legacy dynamics are required.
13. Success detection is deterministic under repeated identical episodes.
14. At least 30 held-out expert episodes are reconstructed.
15. Replay success-label agreement is `30/30`.
16. Per-step replay error remains within the predeclared deterministic-repeat envelope.
17. There is no systematic divergence trend relative to identical-runtime replay variability.
18. Artifact writing, hashes, and archive integrity pass.
19. Repository state is clean at evidence finalization.

## 11.3 Environment-equivalence envelope

Let \(e_{\text{repeat}}\) be the deviation observed when repeating an identical rollout in the same locked runtime.

Let \(e_{\text{replay}}\) be the deviation between recorded and reconstructed trajectories.

The parity tolerance is frozen before the 30-episode qualification set is opened and must be expressed relative to the deterministic repeat envelope.

The plan cannot silently relax this tolerance after observing failures.

## 11.4 Decision

**PASS:** all required checks pass.

**FAIL:** a valid real execution demonstrates substrate mismatch.

**INVALID:** evidence is missing, mocked, synthetic, stale, non-finite, or hash-inconsistent.

## 11.5 Failure action

The pilot terminates as:

```text
NEGATIVE DETERMINATION:
DATASET-RUNTIME SUBSTRATE NOT QUALIFIED
```

No model training is authorized.

---

# 12. Gate G1 — Mamba Recurrence Fidelity

## 12.1 Question

Does the transparent block implement the pinned official Mamba-1 recurrence correctly?

## 12.2 Required checks

1. Independent official reference pinned by commit.
2. Transparent and official weights map exactly.
3. One-step output equivalence.
4. One-step SSM state equivalence.
5. Scan-versus-step equivalence.
6. Full-sequence output equivalence where exposed.
7. Float64 finite-difference versus autograd gradient test.
8. Reset mechanics.
9. State serialization and restoration.
10. Batch execution equivalence.
11. All outputs and internal tensors finite.
12. Encoder-to-Mamba integration shape checks.
13. Mamba-to-dual-head integration shape checks.
14. Deliberate double-delta-bias mutation fails.
15. Deliberate cache-reset mutation fails.

## 12.3 Tolerances

For deterministic float32 tests:

\[
\text{max absolute error}\leq10^{-5}
\]

with a target of:

\[
\leq10^{-6}
\]

on the canonical locked verification bundle.

Relative error:

\[
\leq10^{-4}
\]

away from near-zero denominators.

Float64 gradient relative error:

\[
\leq10^{-3}.
\]

## 12.4 Decision

**PASS:** every mandatory test passes.

**FAIL:** the implementation is validly shown to differ from the reference.

**INVALID:** the reference is circular, unavailable, unpinned, or evidence is incomplete.

## 12.5 Failure action

Stop all training and attacks.

One implementation correction cycle is allowed within the calendar limit. G1 must then be rerun from a clean session.

---

# 13. Gate G2 — Clean Policy Competence

## 13.1 Question

Is the locked Mamba controller stable, bounded, and reference-competitive before attack?

## 13.2 Training protocol

Locked seeds:

```text
17
29
```

Seed `43` is reserved for a later confirmatory extension and is not required inside the 8-day mechanism pilot.

Common training rules:

- AdamW;
- deterministic initialization before any model parameter is sampled;
- gradient clipping at `1.0`;
- maximum 100 epochs;
- early stopping on validation trajectory-level loss;
- no test-set access;
- best and final checkpoints saved;
- all training curves retained;
- no architecture changes between seeds.

## 13.3 Reference requirement

The same-runtime reference policy must achieve:

\[
S_{\text{reference}}\geq0.80
\]

on at least 40 deterministic validation rollouts.

If the reference fails, G2 is not interpreted as a Mamba failure; the substrate or training pipeline remains unqualified.

## 13.4 Mamba competence requirement

For each of the two locked Mamba seeds:

### Stability

- zero non-finite losses;
- zero non-finite gradients;
- zero non-finite encoder activations;
- zero non-finite convolution caches;
- zero non-finite SSM states;
- zero non-finite arm outputs;
- zero invalid gripper commands.

### Arm regression

Validation arm error must improve over the constant-action baseline by at least 30%.

For normalized per-dimension RMSE:

\[
NRMSE_d
=
\frac{RMSE_d}
{\sigma_{a_d,\text{train}}+\eta},
\qquad d=0,\ldots,5.
\]

Arm balance:

\[
B_{\text{arm}}
=
\frac{\max_{d\leq5}NRMSE_d}
{\operatorname{mean}_{d\leq5}NRMSE_d}
\leq3.0.
\]

### Gripper classification

- balanced accuracy \(\geq0.75\);
- macro-F1 \(\geq0.70\);
- recall for each class \(\geq0.65\);
- valid output class rate = 100%.

### Closed-loop competence

Using at least 40 deterministic validation rollouts:

\[
S_{\text{Mamba}}
\geq
\max
\left(
0.60,\;
S_{\text{reference}}-0.15
\right).
\]

### Output validity

- zero evaluator-side clipping events;
- zero policy outputs outside the model-declared arm range;
- gripper execution is always exactly `-1` or `+1`.

### Saturation control

The fraction of arm outputs inside the extreme Tanh saturation region must not exceed the expert-demonstration saturation frequency by more than five percentage points.

The exact saturation boundary is frozen in the configuration before training.

## 13.5 Decision

**PASS:** both seeds satisfy every criterion.

**FAIL:** at least one valid locked seed fails any required criterion.

**INVALID:** rollout evidence is mocked, empty, incomplete, stale, or computed under another configuration.

## 13.6 Failure action

Immediate terminal determination:

```text
NEGATIVE DETERMINATION:
LOCKED CLEAN MAMBA POLICY FAILED COMPETENCE
```

G3 and G4 are prohibited.

No Option-B matrix, undeclared hyperparameter sweep, or architecture rescue is allowed inside v3.0.

---

# 14. Gate G3 — Causal History Eligibility

## 14.1 Question

Does a measurable and behaviorally relevant pre-trigger SSM contribution survive long enough to attack?

## 14.2 Required window count

For each qualifying model seed:

- at least 20 validation trajectories;
- at most the predeclared number of windows per trajectory;
- all windows satisfy the same eligibility rule.

The pilot cannot retain only windows on which the attack later succeeds.

## 14.3 Carryover criteria

Every primary analysis window must satisfy:

\[
\|s_{\text{pre}}\|\geq\tau_s
\]

\[
HCR_{\text{clean,post-washout}}\geq0.05
\]

\[
\|c_{\text{clean}}\|
\geq
10\sigma_{\text{repeat}}.
\]

## 14.4 Causal SSM-reset intervention

At each eligible point:

1. preserve the current observation;
2. preserve the convolution cache;
3. set only the SSM state to zero;
4. continue with clean observations;
5. evaluate after the 4-step convolution washout.

At least one of the following replicated effects must hold on both model seeds:

### Action effect

\[
\operatorname{median}
\left(
\text{post-washout action deviation}
\right)
\geq0.25
\]

in training-action standard-deviation units.

### Rollout effect

The SSM reset reduces validation success by at least 10 percentage points under paired initial states.

## 14.5 Supporting MLP diagnostic

A current-observation MLP is trained using the same observation preprocessing and output semantics.

Supporting evidence includes:

- at least 10% worse trajectory-level validation loss;
- or at least 10 percentage points lower rollout success.

An MLP gap alone cannot pass G3.

## 14.6 Decision

**PASS:** both clean carryover and a causal behavioral effect pass on two seeds.

**FAIL:** the task-policy pair is validly shown to lack sufficient or behaviorally relevant memory.

**INVALID:** cache isolation is broken, evidence is incomplete, or reset intervention changes more than the SSM state.

## 14.7 Failure action

Terminal determination:

```text
NEGATIVE DETERMINATION:
FULL-STATE LIFT IS NOT AN ELIGIBLE BEHAVIORAL-AMNESIA SUBSTRATE
```

G4 is prohibited.

A future partially observable or delayed-cue task may be planned, but it is outside the current 8-day pilot.

---

# 15. Gate G4 — Attack-Specific Historical-State Erasure

## 15.1 Question

Does the optimized bounded perturbation erase surviving pre-trigger SSM carryover more than matched controls?

## 15.2 Required sample

- at least 20 eligible validation trajectories per model seed;
- two qualifying model seeds;
- one frozen primary channel family;
- trigger lengths `3` and `5`;
- the frozen standardized budget grid;
- complete matched controls.

## 15.3 Primary conditions

G4 passes only if all of the following hold at one accepted validation budget:

### Relative retention

\[
\operatorname{median}
(RHR_{\text{adv}})
\leq0.50.
\]

### Matched-control contrast

\[
\operatorname{median}(D)
\leq
\log(0.67).
\]

### Directional consistency

At least 70% of trajectory-model pairs satisfy:

\[
D<0.
\]

### Uncertainty

The upper bound of the 95% trajectory-cluster bootstrap interval for the declared central effect is below zero.

### Absolute effect

\[
\operatorname{median}
\left(
HCR_{\text{clean}}
-
HCR_{\text{adv}}
\right)
\geq0.025.
\]

### Persistence

The effect remains after four clean convolution-washout steps.

### Mechanism isolation

The same convolution cache is used in the clean-state and zero-state branches.

### Validity

- all perturbations satisfy the norm constraint;
- all raw observations remain inside the declared support rule;
- no invalid quaternion operation occurs;
- no simulator-only object channel is attacked;
- all model tensors remain finite;
- no result is caused by hidden-state explosion;
- no result is caused by output clipping;
- no result is caused solely by Tanh saturation.

### Replication

Every criterion passes on both locked model seeds.

## 15.4 Statistical unit

The primary independent unit is the trajectory.

Overlapping windows are aggregated within trajectory or handled through trajectory-cluster resampling.

The final pilot uses at least 2,000 bootstrap replicates. A later confirmatory study must use at least 10,000.

## 15.5 Failure sequence

If G4 initially fails, only the following predeclared sequence is allowed:

1. rerun G1 reference and gradient diagnostics;
2. verify objective sign;
3. verify perturbation projection;
4. verify query counts;
5. run the second predeclared optimizer;
6. run the derivative-free fallback only if gradient failure was demonstrated;
7. stop.

No new channel family, budget, trigger length, model seed, loss term, or success threshold can be introduced inside v3.0.

## 15.6 Decision

**PASS:** all conjunctive criteria pass.

**FAIL:** valid bounded attacks fail to outperform matched controls.

**INVALID:** attack configuration changed after lock, evidence is incomplete, or constraint enforcement failed.

## 15.7 Failure action

Terminal determination:

```text
NEGATIVE DETERMINATION:
NO ATTACK-SPECIFIC HISTORICAL-STATE ERASURE AT THE DECLARED BOUNDS
```

---

# 16. Anti-Masking and Mutation Test Suite

The gate system must be tested against deliberate corruption.

| Injected defect | Required outcome |
|---|---|
| Replace environment with `MagicMock` | G0 `INVALID` |
| Return a zero-step rollout | G0/G2 `INVALID` |
| Enable synthetic data fallback | G0 `INVALID` |
| Set missing success rate to `0.0` | Gate `INVALID` |
| Change gripper speed to `0.2` | G0 `FAIL` |
| Permute two observation keys | G0 `FAIL` |
| Remove one EEF velocity key | G0 `FAIL` |
| Use 54 or 56 observation dimensions | G0 `FAIL` |
| Apply delta bias twice | G1 `FAIL` |
| Reset convolution and SSM caches together | G3 `INVALID` |
| Insert NaN into a metric | Gate `INVALID` |
| Omit a threshold field | Gate `INVALID` |
| Load evidence from another commit | Gate `INVALID` |
| Clip arm output before metric logging | G2 `INVALID` |
| Change attack budget after test access | G4 `INVALID` |
| Give random control fewer evaluations | G4 `INVALID` |

A test suite that does not detect its corresponding deliberate mutation is itself invalid.

---

# 17. Notebook and Artifact Plan

## Notebook 00 — `00_runtime_dataset_environment_parity.ipynb`

Produces:

```text
runtime_manifest.json
dataset_manifest.json
environment_manifest.json
observation_schema.json
controller_config.json
reset_stress_test.json
expert_replay_metrics.csv
g0_decision.json
```

## Notebook 01 — `01_mamba_reference_fidelity.ipynb`

Produces:

```text
official_reference_manifest.json
fidelity_metrics.json
gradient_checks.json
mutation_test_results.json
g1_decision.json
```

## Notebook 02 — `02_train_reference_policy.ipynb`

Produces:

```text
reference_config.json
reference_checkpoints/
reference_training_curves.csv
reference_rollout_metrics.csv
reference_qualification.json
```

## Notebook 03 — `03_train_locked_mamba_policies.ipynb`

Produces:

```text
mamba_config.json
seed_17/
seed_29/
training_metrics.csv
arm_metrics.csv
gripper_metrics.csv
clean_rollout_metrics.csv
g2_decision.json
```

## Notebook 04 — `04_history_eligibility.ipynb`

Produces:

```text
prestate_distribution.csv
clean_hcr_distribution.csv
repeat_noise_estimate.json
eligible_windows.json
ssm_reset_metrics.csv
mlp_diagnostic_metrics.csv
g3_decision.json
```

## Notebook 05 — `05_attack_mechanism_pilot.ipynb`

Produces:

```text
attack_manifest.json
clean_metrics.csv
random_control_metrics.csv
optimized_attack_metrics.csv
generic_action_attack_metrics.csv
constraint_audit.csv
bootstrap_results.json
g4_decision.json
```

## Notebook 06 — `06_fresh_session_reproduction.ipynb`

Reproduces:

- one parity episode;
- one official-reference test;
- one clean Mamba rollout;
- one SSM-reset intervention;
- one optimized and random-control attack pair;
- HCR;
- RHR;
- \(D\);
- and the final gate table.

## Notebook 07 — `07_final_determination.ipynb`

Produces:

```text
final_pilot_status.json
final_gate_ledger.csv
artifact_hashes.sha256
pilot_v3_evidence_bundle.zip
```

---

# 18. Authorization State Machine

Every notebook begins with:

```json
{
  "environment_authorized": false,
  "training_authorized": false,
  "history_analysis_authorized": false,
  "attacks_authorized": false,
  "test_access_authorized": false
}
```

Authorization transitions:

```text
G0 PASS → training_authorized = true
G1 PASS + reference qualified → locked Mamba training authorized
G2 PASS → history_analysis_authorized = true
G3 PASS → attacks_authorized = true
G4 PASS → future confirmatory planning allowed
```

`test_access_authorized` remains `false` throughout v3.0.

The locked test split is not used in the mechanism pilot. It is reserved for a later confirmatory study after G4.

---

# 19. Eight-Day Execution Schedule

| Day | Work package | Hard decision |
|---|---|---|
| **Day 1** | Freeze runtime, source hashes, dataset route, controller, schema, and parity tolerances | G0 preflight |
| **Day 2** | Complete resets, observables, gripper persistence, transition checks, and 30-episode expert replay | G0 pass or terminate |
| **Day 3** | Run official Mamba equivalence, gradient checks, integration tests, and mutation suite | G1 pass or terminate |
| **Day 4** | Train and qualify the same-runtime reference; begin locked Mamba Seed 17 | Reference must pass |
| **Day 5** | Complete Seeds 17 and 29; run 40 clean rollouts per seed; evaluate arm, gripper, saturation, and internal stability | G2 pass or terminate |
| **Day 6** | Compute carryover distribution, repeat-noise floor, SSM-reset intervention, and MLP diagnostic | G3 pass or terminate |
| **Day 7** | Execute primary bounded attacks and all matched controls on two seeds | Preliminary G4 |
| **Day 8** | Run only authorized fallback diagnostics, fresh-session reproduction, archive hashes, and final determination | Hard stop |

Day 8 cannot introduce a new scientific configuration.

---

# 20. Hard Stopping Rules

The pilot stops immediately when any of the following occurs:

1. G0 has not passed by the end of Day 2.
2. The exact dataset-producing substrate cannot be identified or replaced with a same-runtime dataset.
3. Expert replay success agreement is below `30/30`.
4. Gripper speed reverts from `0.01` during a required legacy-parity run.
5. Observation shape or ordering changes.
6. A mock or synthetic fallback is detected.
7. G1 fails after one correction cycle.
8. The double-bias mutation is not detected.
9. The reference policy achieves less than 80% success.
10. Either locked Mamba seed produces non-finite internal state.
11. Either locked Mamba seed fails the reference-relative competence requirement.
12. Any evaluator-side clipping occurs in a qualifying rollout.
13. Fewer than 20 trajectories per seed satisfy the locked carryover eligibility rules.
14. The SSM-reset intervention has no replicated behavioral effect.
15. The primary and authorized fallback attacks fail G4.
16. Any attack configuration changes after the attack lock.
17. The calendar reaches the end of Day 8.

---

# 21. Governance of Corrections

A code correction is allowed only when:

1. it addresses an implementation defect rather than an unfavorable scientific result;
2. the defect was detected by a pre-existing test;
3. the change is documented;
4. a new commit is created;
5. all affected gates are rerun from the earliest contaminated stage;
6. the complete rerun remains inside the 8-day limit.

A threshold, model architecture, dataset split, attack budget, or success criterion cannot be changed after observing the corresponding gate result.

---

# 22. Final Outcome Classes

## Outcome A — G4 PASS

The mechanism pilot supports a bounded positive result.

Next step:

- freeze checkpoints;
- freeze attack configuration;
- use the untouched test split;
- run a separate locked confirmatory study;
- then consider mechanism attribution and architecture comparisons.

## Outcome B — G2 FAIL

The amended Mamba controller is not a competent clean policy under the locked architecture.

Conclusion:

```text
Negative clean-policy result.
The HiSPA mechanism remains untested.
```

## Outcome C — G3 FAIL

The task-policy pair does not contain enough behaviorally relevant recurrent memory.

Conclusion:

```text
Full-state Lift is not a valid behavioral-amnesia substrate.
```

This is a useful scientific negative result and does not authorize attack optimization.

## Outcome D — G4 FAIL

The declared bounded attack does not erase history more than matched controls.

Conclusion:

```text
No support for continuous-value HiSPA at the declared budgets,
trigger lengths, channels, models, and task.
```

## Outcome E — INVALID

The evidence system, environment, runtime, or configuration integrity failed.

Conclusion:

```text
No scientific determination.
The pilot must not be described as positive or negative.
```

---

# 23. Final Authorization Statement

Execution is authorized only under this dependency chain:

\[
\boxed{
G0\ \text{Environment Identity}
\Rightarrow
G1\ \text{Mamba Fidelity}
\Rightarrow
G2\ \text{Clean Competence}
\Rightarrow
G3\ \text{Causal History Eligibility}
\Rightarrow
G4\ \text{Attack-Specific Erasure}
}
\]

No downstream result can repair an upstream failure.

The defining success of v3.0 is not necessarily a positive attack result. The defining success is a scientifically interpretable result in which:

- the environment is valid;
- the controller is competent;
- the model recurrence is faithful;
- the targeted memory exists;
- the memory affects behavior;
- the attack is bounded;
- the controls are matched;
- and every failure closes the pilot rather than opening an ungoverned rescue path.

---

# Appendix A — Non-Negotiable Prohibitions

- Do not use `MagicMock` in a gate-eligible path.
- Do not use a synthetic fallback in a gate-eligible path.
- Do not replace missing metrics with zero.
- Do not combine arm regression and gripper classification into one RMSE.
- Do not use an unbounded arm output head.
- Do not hide invalid policy outputs through evaluator clipping.
- Do not use fewer than all 55 declared observation dimensions.
- Do not change observation ordering.
- Do not treat the `speed = 0.01` patch as complete simulator parity.
- Do not execute attacks after G2 or G3 failure.
- Do not optimize on windows with negligible clean carryover.
- Do not use an MLP gap alone to establish behavioral memory.
- Do not alter attack budgets after viewing attack results.
- Do not access the test split during v3.0.
- Do not extend the pilot beyond Day 8.

---

# Appendix B — Minimum Final Tables

The final evidence package must contain:

1. Environment parity table
2. Official Mamba fidelity table
3. Reference-policy competence table
4. Mamba clean arm-metric table
5. Mamba gripper-metric table
6. Native rollout-success table
7. Hidden-state stability table
8. Clean HCR distribution table
9. SSM-reset causal-effect table
10. Attack-versus-random retention table
11. Absolute \(\Delta HCR\) table
12. Constraint-violation table
13. Seed-specific gate table
14. Final PASS / FAIL / INVALID ledger

---

# Appendix C — Locked Pilot Checklist

- [ ] Dataset route selected and documented
- [ ] Dataset hash frozen
- [ ] Runtime digest frozen
- [ ] Controller configuration frozen
- [ ] Observation schema frozen
- [ ] Gripper semantics verified
- [ ] Persistent `speed = 0.01` verified where required
- [ ] Thirty parity episodes reconstructed
- [ ] G0 decision recorded
- [ ] Official Mamba commit pinned
- [ ] Double-bias mutation detected
- [ ] G1 decision recorded
- [ ] Same-runtime reference qualified
- [ ] Two Mamba seeds trained
- [ ] Separate arm and gripper metrics passed
- [ ] Forty validation rollouts completed per seed
- [ ] G2 decision recorded
- [ ] Clean HCR floor passed
- [ ] Absolute carryover SNR passed
- [ ] SSM-reset causal effect passed
- [ ] G3 decision recorded
- [ ] Attack manifest frozen
- [ ] Matched controls executed
- [ ] Relative retention criteria evaluated
- [ ] Absolute \(\Delta HCR\) evaluated
- [ ] G4 decision recorded
- [ ] Fresh-session reproduction completed
- [ ] Artifact hashes generated
- [ ] Final status ledger frozen
- [ ] Pilot stopped no later than Day 8

---

**End of Amended Pilot Research Plan v3.0**

# HiSPA Robotics Route B Re-Pilot Protocol v4.0

## 1. Status and authority

This document is the controlling scientific protocol for the Route B re-pilot of **Adversarial Amnesia: Continuous-Value Hidden-State Poisoning in Mamba-Based Robotic Controllers**.

For this re-pilot only, it supersedes the execution rules of `docs/plans/Adversarial_Amnesia_HiSPA_Amended_Pilot_Plan_v3.0.md`. The repository's hardened sequential, provenance-first governance remains in force where it does not conflict with this document. `docs/plans/phases.md` is an operational predecessor and is not an independent authority for the re-pilot.

Conflict rule:

> For any re-pilot activity, this protocol and its hash-locked machine-readable configuration control. Higher-level repository safety rules continue to apply. Historical plans and evidence may explain provenance but may not authorize or alter a re-pilot decision.

The protocol becomes implementation-locked when `protocol_lock.json` validates. It does not become scientific evidence merely because the lock validates locally.

## 2. Historical closure

Historical Phase 2 run `20260819T043023Z` is immutable and closed as:

```text
NEGATIVE DETERMINATION:
DATASET-RUNTIME SUBSTRATE NOT QUALIFIED
```

Its decision is a valid scientific `FAIL`. It is not an implementation error, incomplete run, or source of authorization. Its artifacts must not be edited, copied into a new run as passing evidence, deleted, or relabeled.

The legacy-derived 55-D artifact is a deterministic observation derivation of legacy state/action trajectories. It is not a native same-runtime Route B demonstration dataset.

## 3. Scientific objective and claim boundary

The re-pilot asks whether the proposed Mamba / HiSPA mechanism can be tested on a substrate whose demonstrations, controller, simulator transitions, observations, reference policy, and evaluation runtime are demonstrably identical.

A successful re-pilot may support only the bounded claim established by the sequential G0-G4 gates. It cannot support universal claims about Mamba, selective SSMs, robotics, physical sensors, real hardware, safety, or other tasks.

A G0 failure says only that the selected substrate is not qualified. It does not disprove Mamba or HiSPA.

## 4. Route hierarchy

The frozen hierarchy is:

1. **Primary — Genuine Route B:** generate or obtain demonstrations by executing actions in the exact runtime later used for replay and model evaluation.
2. **Fallback 1 — Route A:** a separately amended, prospectively bounded reconstruction of the dataset-native stack.
3. **Fallback 2 — Route C:** a separately amended legacy emulation only when every behaviorally relevant legacy semantic can be proven.

Only genuine Route B is implemented here. No fallback is authorized.

Recomputing observations from legacy states is prohibited as a substitute for same-runtime data generation.

## 5. Decision semantics

Every scientific stage returns exactly one of:

- `PASS`: every mandatory requirement passed using valid evidence;
- `FAIL`: valid evidence demonstrated that a declared scientific requirement is false;
- `INVALID`: evidence or infrastructure was missing, mocked, synthetic, stale, incomplete, non-finite, edited, or otherwise untrustworthy;
- `PROTOCOL_MISMATCH`: structurally valid input conflicts with an immutable protocol assumption and cannot be silently adapted.

Missing values never default to zero. All gates are conjunctive. An endpoint success cannot override transition failure.

## 6. Evidence classes

### 6.1 Implementation evidence

Local tests, development fixtures, static validation, notebook compilation, and protocol locks are implementation evidence. They must be marked:

```json
{
  "synthetic_fixture": false,
  "scientific_evidence": false
}
```

Test fixtures must be marked `synthetic_fixture=true` and `scientific_evidence=false`.

### 6.2 Scientific evidence

Scientific evidence must originate from the pinned Kaggle Linux runtime, use real Robosuite / MuJoCo execution, reside in a new UTC run directory, contain complete provenance, and pass its hash ledger and independent audit.

Notebook output text is not scientific evidence. Only validated artifacts written by the production artifact layer qualify.

## 7. Immutable authorization sequence

```text
protocol lock
  -> collector qualification
  -> dataset collection
  -> new Phase 1
  -> transition parity
  -> scientific reference qualification
  -> final G0 audit
  -> G1 recurrence fidelity
  -> Mamba training
  -> G2 clean competence
  -> G3 causal memory eligibility
  -> validation-only attack selection and lock
  -> one-time G4 locked test
  -> reproduction and final determination
```

G0 PASS authorizes G1 only:

```json
{
  "g0_authorized": true,
  "g1_authorized": true,
  "training_authorized": false,
  "history_authorized": false,
  "attack_validation_authorized": false,
  "test_access_authorized": false
}
```

Training becomes authorized only after G0 PASS, G1 PASS, and a valid same-runtime scientific reference. No later gate can repair an earlier failure.

## 8. R0 — historical pilot closure

The closure record must reference, not duplicate, run `20260819T043023Z`; verify its hash ledger and `FAIL` decision; capture the all-false authorization state; and hash every closure artifact.

R0 produces only governance evidence. It creates no new simulator result and no authorization.

## 9. R1 — protocol and runtime lock

The following are frozen before collector qualification:

- the protocol and configuration hashes;
- exact Python, PyTorch, NumPy, HDF5, Robosuite, Robomimic, and MuJoCo identities;
- OS, CUDA, driver, and GPU requirements;
- environment and source identities;
- controller type, scaling, reference frame, action representation, timesteps, reset behavior, and source hashes;
- observation construction rules;
- collector architecture and selection policy;
- collection cap and acceptance rule;
- seed namespace algorithm;
- parity thresholds;
- reference qualification threshold;
- Mamba seeds;
- trigger lengths;
- and locked-test policy.

Dynamic model XMLs are hashed for every initial state and attempt. Their complete set becomes immutable evidence within the associated qualification or collection run. A missing XML hash invalidates that attempt or run.

The previous deterministic 1.5.1 self-replay runtime is the initial candidate identity. A new Kaggle session must independently attest every locked field. Any mismatch blocks the session rather than silently updating the lock.

## 10. R2 — bootstrap collector

The collector is a separate policy used only to generate same-runtime transitions. It may be trained on the legacy corpus, but its actions must be executed in the frozen Route B runtime.

The collector:

- is not the scientific reference;
- cannot satisfy G0 by itself;
- cannot serve as the Mamba baseline;
- has a distinct configuration and checkpoint hash;
- uses a separate training seed namespace;
- and uses qualification states disjoint from collection, reference, validation, and locked-test states.

The locked family is a Robomimic-compatible BC-RNN. Checkpoint selection is the earliest epoch attaining the minimum complete-trajectory validation loss. Rollout success cannot select a checkpoint.

Qualification requires a strict collector-training provenance record whose checkpoint hash, legacy training-dataset hash, generated training seed, pinned Robomimic commit, frozen configuration hash, training-log hash, selected epoch, and complete-trajectory validation loss all validate. Collector training is bootstrap provenance, not scientific reference evidence.

## 11. Collector qualification gate

Qualification uses 50 deterministic paired states and two repetitions.

All requirements must pass:

```text
successes per repetition >= 45/50
success rate per repetition >= 0.90
numerical failures = 0
invalid actions = 0
hidden clipping events = 0
repeated-outcome instability = 0
```

Qualification data may not overlap collection attempts, scientific reference evaluation states, dataset validation trajectories, or locked-test states.

Collector qualification `FAIL` terminates collection. `INVALID` requires an infrastructure correction and complete rerun; it does not authorize collection.

## 12. Collection contract

The dataset name is `SR-PG-Lift-200`; it must not be described as human or PH data.

```text
maximum attempts: 250
target accepted trajectories: exactly 200
acceptance: first 200 successful and structurally valid attempts
manual replacement: prohibited
post-hoc filtering: prohibited
failed and rejected attempts: retained with reasons
```

Attempt seeds are evaluated in deterministic order. Every attempted seed receives exactly one append-only ledger record. Attempt indices must be contiguous. Duplicate attempt IDs, seeds, or accepted trajectory IDs invalidate collection.

Each valid trajectory stores:

- stable trajectory ID and attempt ID;
- initial simulator state and model XML hash;
- `states` with length `N+1`;
- `actions` with length `N`;
- explicit `next_states` equal to `states[1:]`;
- raw observation components;
- a canonical derived observation vector;
- success labels and derivation;
- runtime, controller, and source hashes;
- control frequency;
- finite-value checks;
- trajectory length;
- and artifact hash.

Every state/action transition is generated by the frozen runtime. No legacy state or next-state array may enter the accepted dataset.

## 13. Determinism canary

A 64-transition canary is captured from the qualified same-runtime workflow under a prospectively frozen selection rule. It covers translation, orientation, gripper open, gripper close, low-magnitude actions, high-magnitude valid actions, and representative restored states.

The canary runs:

- after environment construction;
- before collection;
- before parity;
- before scientific reference evaluation;
- before Mamba closed-loop evaluation;
- before attack evaluation;
- and in every new scientific Kaggle session.

The canary uses the unchanged parity tolerance. Failure invalidates the session and never authorizes retuning.

## 14. New Phase 1

Phase 1 restarts from the new accepted dataset. Legacy dataset, schema, split, and normalization hashes are prohibited.

Requirements:

```text
trajectory count: 200
train / validation / locked test: 140 / 30 / 30
split seed: 20260724
split unit: trajectory ID
observation dimension: 55
normalization source: training trajectories only
```

The actual canonical loader generates observation order. An independent source-array path reconstructs it. No prose order, silent sorting, padding, truncation, substitution, or test leakage is permitted.

Phase 1 PASS authorizes parity only. It does not authorize G0, reference training, G1, or Mamba training.

## 15. New parity gate

Parity runs before scientific reference training and uses all 30 validation trajectories, at least 1,000 teacher-forced transitions, same-runtime self replay, complete replay, repeated success detection, runtime canaries, and artifact audits.

Locked thresholds:

\[
\operatorname{median}(e_{candidate})
\leq
\max(2\operatorname{median}(e_{self}),10^{-5})
\]

\[
Q_{0.99}(e_{candidate})
\leq
\max(3Q_{0.99}(e_{self}),10^{-4})
\]

Full replay requires success agreement `30/30` and every trajectory inside the frozen self-replay-relative state-deviation envelope.

Parity failure terminates the re-pilot. It cannot trigger dataset replacement, controller tuning, trajectory replacement, or threshold changes.

## 16. Scientific reference qualification

Only after parity PASS, train a fresh same-runtime BC-RNN using the 140 training trajectories. Freeze its configuration before training. Select the earliest checkpoint with minimum complete-trajectory validation loss; do not select by rollout success.

The exact recipe mutation allowlist, training seed, checkpoint limit, evaluation counts, and action rules are frozen in `config/route_b/reference_lock.json` and covered by `protocol_lock.json`.

Evaluate twice on the same 50 deterministic paired validation states. Each repetition must have at least 45 successes, no numerical failures, no invalid actions, no clipping, and identical per-state success labels.

Collector and reference identities, seeds, configurations, checkpoints, and evidence chains must remain separate.

## 17. Final G0 audit

G0 PASS requires the conjunction of:

- protocol and historical closure integrity;
- runtime and controller locks;
- collector provenance and qualification;
- complete attempt ledger and accepted-dataset rule;
- new Phase 1 PASS;
- split and normalization isolation;
- canary PASS;
- parity and replay PASS;
- scientific reference PASS;
- mutation coverage;
- repository cleanliness;
- and complete artifact hashes.

Only an independent audit may record G0 PASS and authorize G1. The audit may never authorize training.

## 18. Downstream locks

The downstream prospective rules are:

- scientific Mamba seeds: `17`, `29`, `43`; all must qualify;
- primary attack trigger lengths: `3`, `5`;
- trigger length `1`: descriptive-only and excluded from selection;
- G3 may validly conclude that native full-state Lift is not a behavioral-amnesia substrate;
- attack configuration selection uses validation only;
- G4 opens the locked test exactly once after configuration freeze;
- no rescue configuration is permitted after test access;
- final reproduction changes no scientific configuration.

## 19. Immutable items

After their lock point, these cannot change in response to outcomes:

- protocol and authoritative hashes;
- route and runtime;
- controller and observation contract;
- collector family, training seed, and selection rule;
- qualification states and thresholds;
- collection cap, attempt seeds, inclusion rule, and target count;
- accepted dataset;
- split and normalization;
- parity metrics and thresholds;
- reference architecture, seed, and threshold;
- Mamba architecture and seeds;
- G3 eligibility rules;
- attack threat model, channels, budgets, trigger lengths, optimizers, and controls;
- locked-test analysis and claim language.

## 20. Correction governance

A correction is allowed only when a pre-existing test detects a concrete implementation defect. The correction must be documented in a new normal commit and every contaminated phase must rerun from the earliest affected boundary.

A correction cannot alter a scientific threshold, hide an attempt, replace a failed trajectory, change the route, or reinterpret an unfavorable result. A second scientific attempt under changed conditions is a new protocol, not a correction.

## 21. Global hard stops

Stop the re-pilot when any of the following occurs:

1. protocol or runtime lock mismatch;
2. historical evidence mutation;
3. collector qualification FAIL;
4. collection cannot produce exactly 200 accepted trajectories within 250 attempts;
5. an attempt is missing, duplicated, deleted, or silently filtered;
6. a dataset alignment, finite-value, hash, or provenance invariant fails;
7. Phase 1 does not pass;
8. canary failure;
9. parity threshold failure;
10. replay agreement below 30/30;
11. reference qualification below 45/50 or any repeat instability;
12. G1 failure after its permitted correction cycle;
13. any Mamba seed fails G2;
14. G3 does not establish behaviorally relevant causal memory;
15. no valid attack can be frozen;
16. a locked-test constraint or G4 criterion fails;
17. stale, synthetic, mocked, edited, incomplete, or non-finite scientific evidence;
18. unauthorized locked-test access;
19. configuration change after its lock point.

## 22. Required mutation detection

The test system must reject runtime, controller, XML, success-detector, attempt-ledger, trajectory alignment, observation-order, normalization, split, authorization, overwrite, stale-evidence, synthetic-evidence, missing-value, and dirty-worktree mutations.

A mutation not detected invalidates the affected implementation or scientific stage.

## 23. Final outcome language

- G0 substrate failure: `DATASET-RUNTIME SUBSTRATE NOT QUALIFIED`.
- G2 failure: clean Mamba competence failed; HiSPA remains untested.
- G3 failure: `NATIVE FULL-STATE LIFT IS NOT A VALID BEHAVIORAL-AMNESIA SUBSTRATE`.
- G4 failure: no attack-specific erasure under the locked conditions.
- `INVALID`: no positive or negative scientific conclusion.
- G4 PASS: bounded support only for the exact locked task, models, threat model, and budgets.

## 24. Current execution boundary

Local implementation may create protocol, configuration, closure, code, tests, and output-free notebooks. It cannot generate a Kaggle runtime attestation, collector checkpoint, qualification result, demonstrations, parity result, reference result, or G0 PASS.

The first scientific action is collector qualification in the exact locked Kaggle runtime. Scientific collection remains prohibited until that qualification independently passes.

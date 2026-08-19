# Phase 2 G0 Failure and Next-Action Decision Review

**Project:** Adversarial Amnesia: Continuous-Value Hidden-State Poisoning in Mamba-Based Robotic Controllers

**Review type:** Standalone scientific, architectural, and governance decision review

**Review status:** Final

**Current decision:** `G0 FAIL`

**Current-pilot action:** Terminate Phase 2; do not execute Notebook 02

**Recommended future action:** Open a separately authorized protocol amendment for a genuine same-runtime Route B dataset

**Evidence run reviewed:** `20260819T043023Z`

**Evidence-producing repository commit:** `d3fc9f30914700b7e4ef652bd2ffceea0fb7ff2a`

**Repository evidence commit reviewed:** `fe0c7b7784c002d521c2a499d1fbb15a50f336f5`

## 1. Executive Decision

The completed Phase 2 parity execution is a valid scientific failure, not an incomplete run and not a software exception that can be repaired away.

The candidate Robosuite 1.5.1 runtime is deterministic and can reconstruct the declared observations and success outcomes, but it does not reproduce the recorded one-step state transitions of the source demonstrations within the prospectively locked equivalence envelope. The failure is decisive:

| Criterion | Observed | Required | Result |
|---|---:|---:|---|
| Validation demonstrations | 30 | 30 | PASS |
| Teacher-forced transitions | 1,444 | at least 1,000 | PASS |
| Candidate median state-vector \(L_\infty\) | 1.0816658439542532 | at most \(10^{-5}\) | FAIL |
| Candidate Q0.99 state-vector \(L_\infty\) | 11.987954033040314 | at most \(10^{-4}\) | FAIL |
| Same-runtime self-replay median | 0.0 | reference envelope | PASS |
| Same-runtime self-replay Q0.99 | 0.0 | reference envelope | PASS |
| Full-replay success agreement | 30/30 | 30/30 | PASS |
| Full-replay state-deviation envelope | every trajectory outside the limit | every trajectory inside the limit | FAIL |
| Repeated success detection | identical | identical | PASS |
| Artifact-integrity audit | valid | valid | PASS |

The result must therefore remain:

```text
NEGATIVE DETERMINATION:
DATASET-RUNTIME SUBSTRATE NOT QUALIFIED
```

Notebook 02 performs reference-policy training and qualification. Both governing plans require an immediate stop when transition equivalence fails, and the reference cannot repair an unqualified substrate. Notebook 02 is therefore prohibited for this run. G0, G1, training, history analysis, attack validation, and locked-test access must remain unauthorized.

The recommended next scientific action is not to tune the parity threshold or patch the current evidence. It is to close the current pilot faithfully and, only under a new prospective amendment, acquire or generate a true same-runtime demonstration corpus in the exact frozen runtime used for training and evaluation. That new corpus must restart the evidence chain at dataset lineage and Phase 1.

## 2. Review Question

This review answers five questions:

1. Is the completed parity result scientifically valid?
2. Does it constitute `FAIL`, `INVALID`, or an implementation-correction case?
3. May Notebook 02 or any later phase run?
4. What does the result establish, and what does it leave unresolved?
5. Which future route is the most defensible if the research program continues under a new prospective protocol?

## 3. Scope and Source Boundary

### 3.1 Normative sources

This review uses only these two documents as normative protocol sources:

1. [Adversarial Amnesia / HiSPA Amended Pilot Research Plan v3.0](../plans/Adversarial_Amnesia_HiSPA_Amended_Pilot_Plan_v3.0.md)
2. [HiSPA Robotics Phase-Wise Execution Strategy](../plans/phases.md)

The original plan defines the scientific claim boundary, substrate routes, G0 certificate, fail-closed semantics, correction governance, hard stops, and terminal language. The phase strategy operationalizes those requirements into Phase 1 and Phase 2, supplies explicit transition thresholds, and separates parity from reference qualification.

No other planning, runbook, implementation, historical report, or external source is used to justify the recommendation in this report.

### 3.2 Evidence versus authority

The immutable run artifacts are treated as observations to be judged. They are not treated as sources of protocol authority. The code and notebook output are likewise not allowed to redefine the decision rules after the result is known.

### 3.3 Actions outside this review

This report does not:

- change an authorization flag;
- alter the Phase 2 decision artifact;
- authorize Notebook 02;
- amend the scientific protocol;
- select a new dataset;
- relax a threshold;
- train a reference policy or Mamba policy;
- inspect locked-test values;
- or erase or replace the failed run.

## 4. Governing Requirements

### 4.1 Environment identity precedes training

The original plan makes environmental identity a prerequisite to every training result. Demonstrations and the evaluator must represent the same robotic control system. No downstream model result can repair an upstream environment-identity failure.

The phase strategy implements this as:

```text
Phase 1 data contract
    -> Phase 2 runtime parity
    -> Phase 2 reference qualification
    -> final G0 decision
    -> Phase 3 only after G0 PASS
```

Completing a notebook or producing a usable HDF5 file does not advance the project. Advancement requires the current phase to pass every conjunctive scientific criterion.

### 4.2 Route definitions

The original plan permits three substrate routes:

- **Route A — exact dataset-native substrate:** reconstruct the source branch or commit, controller, MuJoCo version, assets, action semantics, observables, control rate, and reset logic associated with the demonstrations.
- **Route B — same-runtime dataset:** generate or obtain a new demonstration dataset inside the exact locked runtime used for training and evaluation.
- **Route C — validated legacy emulation:** reproduce all behaviorally relevant legacy semantics inside Robosuite 1.5.1 and pass the complete equivalence certificate.

The phase strategy preserves the same distinction. In particular, Route B is a data-generation relationship: the demonstrations must originate in the evaluation runtime. It is not satisfied merely by reopening old states in a new runtime and recomputing observations.

### 4.3 G0 parity requirements

The combined requirements relevant to this decision are:

- exact dataset and runtime identity;
- a real, non-mocked simulator;
- fixed controller and action semantics;
- finite, exactly 55-dimensional observations in the frozen order;
- deterministic success detection;
- at least 1,000 teacher-forced transitions across 30 held-out demonstrations;
- candidate median transition error no greater than `max(2 * self median, 1e-5)`;
- candidate Q0.99 transition error no greater than `max(3 * self Q0.99, 1e-4)`;
- 30/30 complete replay success-label agreement;
- trajectory deviation inside the self-replay-relative envelope;
- valid artifacts and a clean evidence-producing repository;
- and a qualifying same-runtime reference policy, but only after parity remains eligible to continue.

Every condition is conjunctive. Passing endpoint success does not compensate for failing transition identity.

### 4.4 Decision semantics

The governing meanings are:

- `PASS`: all mandatory conditions pass.
- `FAIL`: valid real evidence demonstrates that a declared requirement is false.
- `INVALID`: evidence is missing, mocked, synthetic, stale, incomplete, non-finite, or hash-inconsistent.

The run produced finite, complete, real simulator evidence with valid provenance. It directly demonstrated a substrate mismatch. `FAIL` is therefore the correct class.

### 4.5 Correction governance

A correction is allowed only for an implementation defect detected by an existing test, documented in a new commit, followed by a rerun from the earliest contaminated phase. It cannot change a dataset, split, threshold, success criterion, or scientific route in response to an unfavorable result.

No evidence currently identifies a tested code defect that would invalidate the transition comparison. The failure may motivate future diagnostic science, but it does not authorize a correction cycle inside the completed run.

### 4.6 Reconciliation of differences between the two governing texts

The two permitted sources agree completely on the present decision: transition-equivalence failure stops G0 and prohibits training. Several downstream details nevertheless differ and must be resolved prospectively if a new pilot is authorized:

| Topic | Original v3.0 plan | Phase strategy | Required future resolution |
|---|---|---|---|
| Reference qualification | at least 40 rollouts and success at least 0.80 | 50 paired initial states and success at least 0.90 | Lock one rule before reference training; use the stricter 50-state, 0.90 rule unless an amendment justifies otherwise |
| Post-G0 authorization | describes training authorization after G0 | authorizes G1 after G0 and withholds training until G1 plus reference qualification | Use the safer serial rule: G0 authorizes G1 execution only; training waits for recurrence fidelity |
| Scientific Mamba seeds | seeds 17 and 29; seed 43 reserved | all of 17, 29, and 43 required | Resolve before model construction; default to all three because it is stricter |
| Trigger lengths | 3 and 5 | 1, 3, and 5 during validation | Resolve and freeze before attack validation; never add a length after seeing attack results |
| Locked-test use | test access remains false throughout the v3.0 pilot | one-time locked-test G4 after validation lock | Resolve before any attack phase; current G0 failure leaves test access false under either rule |

These differences do not create discretion to continue the present run. The transition failure occurs before every listed divergence becomes operational.

## 5. Evidence Chain Reviewed

### 5.1 Source corpus

The source corpus recorded:

```text
SHA-256: 68f2a8cfe2502de1224f0708fb82e46da07abce108c63e721d72fc1618272f37
File size: 36,699,586 bytes
Trajectory count: 200
Embedded environment version: 1.5.0
Candidate runtime version: 1.5.1
```

The source hash was calculated twice and agreed. The embedded `1.5.0` versus candidate `1.5.1` contradiction was retained rather than rewritten.

### 5.2 Derived observation artifact

The preparation stage restored source states in the candidate runtime and produced a 55-dimensional observation artifact:

```text
Derived SHA-256: 5fdd77c1e52701e414fee7ba00bbf3b271d5142a422890f84c7b06815338e012
Feature families: 11
Observation dimension: 55
Independent derivations: byte-identical
```

This establishes deterministic observation derivation. It does not establish that the original actions and states were generated by the candidate runtime.

### 5.3 Derived Phase 1 result

The derived artifact passed the Phase 1 data-contract checks:

- 200 demonstrations;
- deterministic 140/30/30 trajectory split;
- exact 55-dimensional schema;
- independent vector reconstruction with zero mismatch;
- training-only normalization;
- and no G0 authorization.

This result is logically compatible with the later G0 failure. Phase 1 proves the identity and internal consistency of a data artifact. It explicitly does not prove simulator transition equivalence.

### 5.4 Phase 2 parity run

The parity run used:

```text
Run ID: 20260819T043023Z
Configuration SHA-256: 6e1f07feb171fd32335f533f669b2bd3cb3e176e36c219c70c1da9532cae725b
Repository commit: d3fc9f30914700b7e4ef652bd2ffceea0fb7ff2a
Source dataset SHA-256: 68f2a8cfe2502de1224f0708fb82e46da07abce108c63e721d72fc1618272f37
Derived dataset SHA-256: 5fdd77c1e52701e414fee7ba00bbf3b271d5142a422890f84c7b06815338e012
Scientific evidence: true
Synthetic fixture: false
Working tree clean: true
```

The post-import evidence audit validated the hash ledger and returned the stored scientific decision `FAIL`.

## 6. Detailed Result Assessment

### 6.1 Checks that passed

The following successful checks are meaningful and should be preserved:

- the real simulator constructed, reset, and stepped;
- every probed action dimension changed simulator state;
- arm position and orientation dimensions were identified;
- controller input and output scaling were captured;
- the orientation representation and world reference frame were captured;
- gripper sign semantics were verified;
- evaluator-side clipping was not used;
- the runtime observation contract passed;
- sine and cosine dependencies were numerically verified;
- EEF linear and angular velocities were independently reconstructed with zero error;
- 100 hard resets produced zero gripper-speed changes relative to the selected Route B runtime value;
- all 30 validation demonstrations were replayed;
- all repeated success labels were identical;
- replay endpoint success agreement was 30/30;
- three independent same-runtime instances produced a zero self-replay error distribution;
- all values used in the decision were finite;
- and artifact provenance and integrity passed.

These results show that the test harness was capable of detecting stable behavior. They make the transition mismatch more credible, not less.

### 6.2 Transition-equivalence failure

The candidate errors were:

```text
transition count: 1,444
median L-infinity: 1.0816658439542532
Q0.99 L-infinity: 11.987954033040314
maximum L-infinity: 15.360301819388726
mean L2: 2.1909068945335877
mean RMSE: 0.38730128051826496
```

The same-runtime self-replay distribution was:

```text
comparison count: 2,888
median L-infinity: 0.0
Q0.99 L-infinity: 0.0
maximum L-infinity: 0.0
```

Consequently, the absolute floors controlled the limits:

```text
median limit: 0.00001
Q0.99 limit: 0.0001
```

The observed median exceeded its limit by approximately `108,167x`. The observed Q0.99 exceeded its limit by approximately `119,880x`. This is not a marginal threshold miss, floating-point edge case, or plausible deterministic-repeat fluctuation.

### 6.3 Full-replay result

All 30 replayed demonstrations reached the expected success outcome on both repetitions, but the trajectory-state Q0.99 deviations ranged from approximately `0.0727` to `1.8312`, against a required limit of `0.0001`.

The lowest observed trajectory deviation was therefore about `727x` the limit, and the highest was about `18,312x` the limit. Every validation trajectory failed the state-deviation requirement.

### 6.4 Why 30/30 endpoint success does not establish parity

Lift success is a coarse terminal property. Different state trajectories and dynamics can still end with the object satisfying the success detector. The protocol deliberately requires both endpoint agreement and step-level transition equivalence so that imitation learning is not performed against actions whose recorded effects differ from their effects in the evaluator.

Using 30/30 success to override state divergence would delete the central safeguard introduced by the original plan.

### 6.5 Why zero self-replay matters

Zero self-replay error across independent candidate-runtime instances shows that the candidate environment is internally repeatable under the tested restoration and action procedure. It rules against ordinary nondeterminism as an explanation for the large candidate-versus-recorded difference.

It does not prove that every adapter detail is perfect, but it makes a broad “Kaggle randomness” explanation untenable.

## 7. Correct Scientific Classification

### 7.1 Why the result is `FAIL`

The evidence is:

- real rather than mocked;
- scientific rather than synthetic;
- complete for the declared transition sample;
- finite;
- reproducible within the candidate runtime;
- hash-valid;
- tied to a clean repository commit;
- and evaluated against thresholds frozen before the run.

It demonstrates that the candidate runtime does not reproduce the recorded transition function within the required envelope. This exactly matches the plans' definition of G0 `FAIL`.

### 7.2 Why the result is not `INVALID`

`INVALID` would be appropriate for missing data, mock execution, stale provenance, non-finite metrics, a broken ledger, incomplete coverage, or untrustworthy implementation. None of those conditions caused the observed decision.

The route-design concern discussed below does not make the mismatch evidence disappear. The run still validly tests whether the legacy state/action corpus is transition-compatible with the candidate 1.5.1 runtime, and the answer is no.

### 7.3 Why this is not an implementation-correction case

No pre-existing test has identified a defect that reverses the scientific interpretation. Large, systematic divergence across all validation demonstrations is itself an unfavorable outcome, not proof of a code defect.

An implementation correction would require a concrete failing invariant, a documented defect, a targeted change, and a full rerun from the earliest contaminated stage. Speculation about a different controller, MuJoCo release, restoration convention, or gripper setting is not enough.

## 8. Route B Conformance Review

### 8.1 What Route B requires

Both governing documents define Route B as a same-runtime dataset: demonstrations must be generated or obtained inside the exact locked runtime used for training and evaluation.

That requirement binds the full causal record:

```text
state[t]
    + action[t]
    + exact controller/runtime
    -> state[t+1]
    -> observation[t+1]
```

### 8.2 What the completed preparation actually did

The preparation step preserved the source trajectory IDs, states, actions, lengths, and success semantics, then regenerated observations by restoring those source states in Robosuite 1.5.1.

That is a deterministic observation conversion. It is not a new demonstration collection in Robosuite 1.5.1 because the state/action transitions still originate from the source corpus whose embedded environment version is 1.5.0.

### 8.3 Why the distinction matters

A 55-dimensional observation at state \(x_t\) says nothing by itself about whether:

\[
x_{t+1}=f_{1.5.1}(x_t,a_t).
\]

The Phase 2 test directly showed that this equality fails by a large margin. Deterministic HDF5 creation and exact observation reconstruction cannot convert legacy dynamics into same-runtime dynamics.

### 8.4 Decision implication

The current derived artifact should not be described as a genuine same-runtime Route B demonstration dataset. It is better described as a 1.5.1-observation derivation of a legacy state/action corpus.

This terminology correction must not be used to rewrite historical artifacts. The immutable run should remain unchanged and be explained by this review. A true Route B dataset would be a new scientific artifact under a future amendment.

## 9. What the Failure Establishes

The evidence supports these bounded conclusions:

1. The selected Robosuite 1.5.1 candidate runtime is internally deterministic under the tested procedure.
2. The source corpus can be transformed into a deterministic 55-dimensional observation artifact.
3. The candidate runtime does not reproduce the source corpus's recorded state transitions at the locked tolerances.
4. Endpoint success agreement is insufficient to establish control-system identity.
5. The derived observation artifact is not a dynamically same-runtime demonstration corpus.
6. G0 did not pass.
7. Reference training, Mamba fidelity execution, Mamba training, history analysis, attacks, and locked-test access remain unauthorized.

## 10. What the Failure Does Not Establish

The evidence does not establish:

- which individual software or physics difference is the dominant cause;
- that changing only Robosuite from 1.5.1 to 1.5.0 would pass parity;
- that a gripper-speed change would restore parity;
- that the source corpus is corrupt;
- that the observation schema is wrong;
- that Mamba is unsuitable for robotic control;
- that the proposed HiSPA mechanism is absent;
- that a reference policy would fail;
- or that a genuinely same-runtime Route B corpus would fail.

The primary research hypothesis remains untested because the substrate failed before model qualification.

## 11. Root-Cause Boundaries

### 11.1 Proven causal boundary

The proven boundary is at the transition function. Given recorded state and action inputs, the candidate runtime produces next states that differ substantially from the recorded next states while reproducing itself exactly.

### 11.2 Plausible but unproven contributors

Potential contributors include:

- source-versus-candidate Robosuite behavior;
- controller implementation differences;
- MuJoCo dynamics differences;
- XML interpretation or model construction differences;
- state restoration semantics;
- actuator and gripper dynamics;
- reset or initialization semantics;
- and other source-runtime details not fully recoverable from the corpus.

These are diagnostic hypotheses only. None may be presented as the proven cause without a new prospectively defined investigation.

### 11.3 Why unrestricted forensic tuning is unsafe

Trying combinations until the historical trajectories happen to fit would turn the validation set into a substrate-selection set. It would also change the frozen route after observing the failure. Any future native-stack forensic study must define candidates, selection rules, thresholds, and holdout evidence before execution.

## 12. Next-Action Options

| Option | Scientific status | Advantages | Principal risks | Decision |
|---|---|---|---|---|
| Close the current pilot at G0 FAIL | Required now | Preserves the valid negative determination and governance integrity | Does not advance to the model hypothesis | **MANDATORY** |
| Run Notebook 02 on the failed substrate | Prohibited | Could produce a checkpoint | Trains against non-equivalent dynamics; violates the G0 hard stop | **REJECT** |
| Relax parity thresholds or let 30/30 success override transitions | Prohibited | Would make continuation easy | Post-result threshold change; destroys environment-identity claim | **REJECT** |
| Patch only gripper speed | Unsupported | Small implementation effort | Original plan explicitly says this is not complete parity; mismatch spans the state vector | **REJECT** |
| Future Route A native-stack reconstruction | Future amended study only | Retains the official historical demonstrations | Exact lineage may remain unrecoverable; high forensic and selection-bias risk | **CONDITIONAL FALLBACK** |
| Future Route C legacy emulation in 1.5.1 | Future amended study only | Retains 1.5.1 as the evaluator | Requires complete legacy semantics, not isolated patches; high validation burden | **LAST RESORT** |
| Future genuine Route B dataset | Future amended study only | Makes data generation, training, and evaluation share one transition function | Requires a qualified expert source and a new dataset/evidence chain | **RECOMMENDED** |
| Abandon Lift and introduce another task now | Outside current pilot | Could improve memory eligibility later | Bypasses G0 and changes the scientific substrate after failure | **REJECT FOR CURRENT PILOT** |

## 13. Recommended Decision

### 13.1 Immediate decision

Close the present Phase 2 execution with G0 `FAIL` and preserve the exact negative determination:

```text
DATASET-RUNTIME SUBSTRATE NOT QUALIFIED
```

Do not run Notebook 02. Do not train or qualify the BC-RNN. Do not begin Mamba recurrence execution or training. Do not access locked-test values. Do not alter the authorization state.

### 13.2 Future research decision

If the project is to continue, create a separate, prospective protocol amendment whose primary route is a genuine Route B dataset.

The new demonstrations must be generated or obtained in the exact runtime used for subsequent replay, reference evaluation, and controller evaluation. Recomputing observations from old states is not sufficient.

### 13.3 Why genuine Route B is preferred

Route B removes the largest unresolved dependency: reconstructing an incompletely specified historical transition system. It makes the dataset-runtime identity claim architectural rather than inferential because the same immutable runtime produces and evaluates the transitions.

It is still not automatic parity. Dataset generation, replay, action semantics, success detection, and artifact integrity must all be tested. However, failures would then be attributable to the collection or evidence pipeline rather than an unknowable cross-version dynamics gap.

## 14. Minimum Content of a Future Protocol Amendment

A future amendment should be approved before collecting or inspecting new scientific outcomes. At minimum it must freeze the following.

### 14.1 Current-run closure

- identify run `20260819T043023Z` as a terminal G0 failure;
- preserve every existing artifact and hash;
- prohibit reuse of the run as passing evidence;
- retain all authorization flags as false;
- and state that the new work is a separate re-pilot, not a correction of the failed result.

### 14.2 Runtime identity

- exact Python patch version;
- exact Robosuite, Robomimic, and MuJoCo source identities;
- complete controller configuration;
- exact robot, gripper, object, and success-detector sources;
- XML hashes;
- simulator and control timesteps;
- action scaling and frame;
- reset behavior;
- container or environment digest;
- and package hashes.

The runtime must be locked before demonstration collection.

### 14.3 Expert source and collection procedure

- source of expert actions;
- proof that the expert runs in the frozen runtime;
- prospective success and quality criteria;
- deterministic or recorded initialization procedure;
- collection seed policy;
- whether unsuccessful attempts are retained or excluded;
- stopping rule for obtaining exactly 200 accepted demonstrations;
- maximum collection attempts;
- and prohibition on selecting trajectories based on later model behavior.

The expert source cannot be justified retrospectively by the Mamba result.

### 14.4 Dataset content

Each trajectory should record, at minimum:

- stable trajectory ID;
- model XML or model identity;
- initial state;
- complete `state[t]`, `action[t]`, and `state[t+1]` alignment;
- raw observation components;
- success labels and their derivation;
- controller metadata;
- control frequency;
- runtime hash;
- finite-value checks;
- and trajectory length.

Raw and derived datasets must be immutable, hash-identified, and kept outside Git.

### 14.5 Observation contract

- generate the 55-dimensional order from the actual loader;
- reconstruct it independently;
- preserve the feature-dependency graph;
- prove runtime observation equivalence;
- compute normalization from training trajectories only;
- and reject any silent padding, truncation, substitution, or reordering.

### 14.6 Split and leakage controls

- exactly 200 trajectories unless prospectively amended;
- 140 train, 30 validation, and 30 locked test;
- seed `20260724` unless changed before any new data outcomes are inspected;
- split by trajectory ID;
- no outcome-based stratification;
- no locked-test values in normalization, route selection, reference selection, or model selection;
- and new hashes for the new dataset, schema, and split.

The legacy split cannot simply be transferred to a genuinely new dataset unless the new trajectory IDs and split construction independently satisfy the contract.

### 14.7 G0 execution order

The future amended flow should be:

```text
freeze runtime and collection protocol
    -> generate or acquire same-runtime demonstrations
    -> run Phase 1 from the new dataset boundary
    -> independently audit Phase 1
    -> execute teacher-forced transition equivalence
    -> execute complete replay and determinism checks
    -> independently audit parity
    -> train and qualify the frozen reference only after parity PASS
    -> independently audit final G0
    -> authorize G1 only if every G0 condition passes
```

### 14.8 Predeclared failure handling

The amendment must state that:

- non-200 demonstration count is not silently rescaled;
- transition failure terminates the re-pilot;
- replay below 30/30 terminates the re-pilot;
- reference failure terminates the re-pilot;
- infrastructure incompleteness becomes `INVALID`, not `FAIL` or `PASS`;
- and no dataset, threshold, controller, or runtime is changed after the corresponding qualification set is opened.

## 15. Recommended Future Acceptance Gates

### Gate A — amendment and runtime lock

Proceed only when the new protocol, collection process, runtime manifest, controller contract, evidence layout, and authorization state are frozen and locally validated.

### Gate B — collection acceptance

Proceed only when 200 demonstrations were produced inside the frozen runtime, hashes agree, trajectory structure is complete, success semantics are explicit, and no post-hoc selection rule was introduced.

### Gate C — new Phase 1

Proceed only when the new dataset passes lineage, 55-D schema, reconstruction, dependency, split, normalization, leakage, and artifact-integrity checks.

### Gate D — parity before reference training

Proceed only when at least 1,000 transitions across all 30 validation trajectories pass both transition thresholds, all 30 full replays pass success and deviation requirements, and deterministic repeats pass.

### Gate E — reference qualification

Proceed only when the prospectively frozen same-runtime reference satisfies the stricter applicable qualification criteria, with no clipping, no numerical failure, and stable repeated outcomes.

### Gate F — final G0 audit

Record G0 `PASS` and authorize only G1 execution after an independent audit verifies every prerequisite, provenance field, artifact hash, threshold, mutation, and leakage control. Training authorization remains governed by the subsequent recurrence-fidelity gate.

## 16. Risk Register for the Recommended Route

| Risk | Impact | Required mitigation | Stop condition |
|---|---|---|---|
| No qualified expert exists in the frozen runtime | Cannot produce credible demonstrations | Freeze an expert acquisition or generation method before collection | No dataset collection |
| Expert policy is qualified using the same states later used for evaluation | Selection bias | Separate collection qualification, validation, and locked-test roles prospectively | `INVALID` |
| Demonstrations are filtered post hoc | Dataset bias and irreproducibility | Freeze success and inclusion criteria plus attempt limits | `INVALID` |
| Runtime changes during collection | Mixed transition systems | Hash runtime and assert it per collection session | Reject affected trajectories |
| Controller or XML drifts | Hidden action/dynamics mismatch | Hash and verify per trajectory or batch | Reject affected run |
| New data fail to total exactly 200 | Split contract cannot be applied | Collect to the frozen count or amend before inspection | Protocol mismatch |
| Observation derivation changes | Schema instability | Generate from the canonical loader and independently reconstruct | Phase 1 failure |
| Reference threshold is not met | Substrate/task learnability unqualified | Preserve the failure; no Mamba training | G0 failure |
| Locked-test leakage | Invalid future attack claims | Keep test values inaccessible until the authorized attack lock | `INVALID` |
| Failed evidence is overwritten | Loss of audit history | Always use new run IDs and immutable directories | Repository validation failure |
| Collection exceeds the execution window | Incomplete scientific run | Treat the re-pilot as a newly scheduled window | Infrastructure-incomplete / `INVALID` |

## 17. Explicitly Prohibited Next Actions

The following actions are not scientifically authorized:

- executing Notebook 02 for the failed run;
- training a BC-RNN “just to see whether it works”;
- treating 30/30 success as G0 parity;
- loosening `1e-5` or `1e-4` after observing the errors;
- removing state components that contribute large errors;
- changing the validation demonstrations;
- reclassifying the derived legacy trajectories as native 1.5.1 demonstrations;
- applying only `gripper.speed = 0.01` and claiming parity;
- searching unlimited runtime combinations on the qualification set;
- editing the immutable decision or metrics files;
- setting G0, G1, or training authorization to true;
- accessing locked-test observations, actions, states, success labels, or statistics;
- implementing Mamba or attacks under the failed substrate;
- deleting the failed evidence;
- or presenting the result as evidence against Mamba or HiSPA.

## 18. Claim Boundary

The defensible current statement is:

> Under the tested configuration, the selected Robosuite 1.5.1 evaluator did not reproduce the source Lift demonstration transitions within the prospectively locked deterministic-repeat envelope. The dataset-runtime substrate is not qualified, and the Mamba/HiSPA mechanism remains untested.

The following statements are not defensible:

- “The experiment passed because replay succeeded 30/30.”
- “Robosuite 1.5.1 is equivalent to the source runtime.”
- “The derived 55-D artifact is a native 1.5.1 demonstration dataset.”
- “The reference or Mamba controller is ready for training.”
- “Mamba failed.”
- “The HiSPA hypothesis failed.”
- “Changing gripper speed will fix the substrate.”

## 19. Authorization Decision

The required current state is:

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

No authorization transition is permitted from the completed run.

## 20. Exact Next Action

Perform these actions in order:

1. Keep run `20260819T043023Z` and its `FAIL` decision immutable.
2. Do not execute Notebook 02.
3. Record the current pilot as terminated at G0 with `DATASET-RUNTIME SUBSTRATE NOT QUALIFIED`.
4. Decide whether the research program ends with this bounded negative substrate result or begins a separately authorized re-pilot.
5. If continuing, draft and approve a prospective amendment for a genuine same-runtime Route B corpus before generating, selecting, or inspecting new demonstration outcomes.
6. Lock the runtime and expert-collection protocol.
7. Generate or obtain 200 demonstrations inside that exact runtime.
8. Restart at Phase 1 with new dataset, schema, split, and normalization hashes.
9. Execute parity before any reference training.
10. Run the reference notebook only after a new parity run independently passes every transition and replay criterion.

## 21. Final Recommendation

**Current pilot:** terminate at G0 `FAIL`.

**Notebook 02:** no-go.

**Current artifacts:** preserve unchanged.

**Current authorization:** all false.

**Future continuation:** only through a separately locked amendment.

**Preferred future substrate:** genuine Route B demonstrations produced or obtained in the exact final runtime.

**Fallbacks:** prospectively bounded Route A reconstruction, then Route C emulation only if complete legacy semantics can be proven.

**Scientific interpretation:** valid negative substrate result; Mamba and HiSPA remain untested.

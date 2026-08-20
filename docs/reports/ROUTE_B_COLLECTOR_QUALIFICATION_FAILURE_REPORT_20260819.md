# Route B Re-Pilot Collector Qualification Failure Report

## Document status

| Field | Value |
|---|---|
| Project | Adversarial Amnesia: Continuous-Value Hidden-State Poisoning in Mamba-Based Robotic Controllers |
| Stage | Route B re-pilot R2 collector qualification |
| Run ID | `20260819T182222Z` |
| Scientific decision | `FAIL` |
| Re-pilot status | Terminated at collector qualification |
| Scientific collection authorized | `false` |
| G0 evaluated | No; G0 was not reached |
| Evidence-producing commit | `525855676f713cd1638d464d0a11cee0028fff8b` |
| Evidence-delivery commit | `4ebdbdeadfb2b869d7e7ac1e1453b984043eac28` |
| Runtime hash | `ae9db7535685b1b41249958c09e48d914e408d353dca8f80629d258cd03e1f9d` |
| Controller hash | `9b4dc7406a11fc45acc31e6d32b73795a1531f76e469284251e5a335624cd9fa` |
| Collector checkpoint SHA-256 | `484146dd0b8b1fc78e680ee8f9c08ec0226db464e8e799b71b945510b9128c1c` |
| Report date | 2026-08-20 |

## 1. Executive conclusion

The Route B bootstrap collector did not qualify. This is a valid scientific `FAIL`, not an infrastructure error and not an invalid evidence package.

The qualification used 50 prospectively generated qualification states and two repetitions, for 100 total rollout records. The locked gate required all of the following in each repetition:

- at least 45 successes out of 50;
- a success rate of at least 0.90;
- zero numerical failures;
- zero invalid actions;
- zero hidden clipping events; and
- zero per-state success-label disagreements between repetitions.

The collector achieved 37/50 successes in repetition 0 and 38/50 in repetition 1. It produced 13 and 12 invalid-action rollouts, respectively, and 15 of the 50 state-level success outcomes changed between repetitions. Although there were no recorded post-validation numerical failures or evaluator clipping events, the gate is conjunctive: passing two requirements cannot compensate for failing the success, action-validity, and repeat-stability requirements.

The correct immediate action is to stop. Notebook 03 must not run, no accepted scientific same-runtime Route B dataset may be collected, no Phase 1 requalification may begin, G0 remains unpassed, and no Mamba training, history analysis, attack work, or locked-test access is authorized. Notebook 01a did create a temporary legacy-derived HDF5 training view and a four-file collector bundle on Kaggle; those bootstrap artifacts are real, but they are not the prospective `SR-PG-Lift-200` scientific dataset.

The traceback at the end of Notebook 02 was the intended fail-closed terminal assertion. The notebook first validated and pushed the negative evidence, displayed the verified commit links, and then raised an assertion to prevent accidental continuation. The preceding `128 passed, 13 xfailed` result established that the repository infrastructure behaved as designed; it did not establish that the collector met its scientific performance gate.

## 2. Scope and questions answered

This report answers five questions:

1. Was the Kaggle run technically and evidentially valid?
2. Did the collector meet the prospectively locked qualification criteria?
3. Why can repository tests pass while the notebook ends with an assertion?
4. What scientific conclusions are and are not supported?
5. What actions are now required, prohibited, or permissible only under a future protocol?

This report does not reinterpret the failed gate, choose a replacement checkpoint, relax a threshold, authorize a rerun under changed conditions, or diagnose an exact neural-policy failure mode that was not captured in the evidence.

## 3. Authority and decision hierarchy

The controlling document for this re-pilot is the [HiSPA Robotics Route B Re-Pilot Protocol v4.0](../../protocol/v4.0/HiSPA_Robotics_Route_B_RePilot_Protocol_v4.0.md). It explicitly supersedes conflicting execution rules in the original [v3.0 amended pilot plan](../plans/Adversarial_Amnesia_HiSPA_Amended_Pilot_Plan_v3.0.md) for re-pilot activity. The [phase-wise execution strategy](../plans/phases.md) remains useful historical and operational context, but it is not an independent authority for this re-pilot.

The documents agree on the governing principles relevant here:

- gates are sequential and conjunctive;
- later work cannot repair or conceal an earlier failure;
- evaluator-side output clipping is prohibited;
- real Kaggle artifacts, not notebook text, constitute scientific evidence;
- authorization must remain false after a failed prerequisite; and
- scientific thresholds may not be changed after observing qualification outcomes.

The v4.0 protocol adds a new hard prerequisite before same-runtime data collection: the bootstrap collector must first pass its own 50-state, two-repetition qualification gate. It states unambiguously that collector qualification `FAIL` terminates collection.

## 4. Background and role of the collector

The historical Phase 2 execution established that the legacy demonstration transitions were not dynamically equivalent to the pinned Robosuite 1.5.1 evaluator. The Route B re-pilot was created to avoid relabeling legacy transitions as same-runtime demonstrations.

Under genuine Route B, a separate bootstrap policy would execute actions in the exact frozen runtime, producing a new dataset whose state transitions are natively generated by that runtime. The bootstrap collector was allowed to learn from the legacy corpus, but it had a deliberately limited role:

- dataset generation only;
- not the scientific reference policy;
- not a Mamba baseline;
- not evidence of G0 by itself;
- no authority to open later phases; and
- no permission to produce scientific collection attempts until qualification passed.

This separation prevents a weak or unstable data-generation policy from silently defining the scientific substrate.

### 4.1 Exactly what Route B work was executed

The Route B re-pilot is a sequence, not a single notebook. It was executed through bootstrap collector training and real collector qualification, then stopped before scientific trajectory collection:

| Artifact or activity | Producing stage | What it contains | Scientific status |
|---|---|---|---|
| Official raw Lift corpus | Input to Notebook 01a | Legacy recorded states and actions | Historical source input; not a same-runtime Route B dataset |
| `collector_training_derived.hdf5` | Notebook 01a, temporary work directory | The legacy corpus's recorded states/actions copied unchanged, with observations regenerated by restoring those states in the pinned runtime | Real Kaggle artifact, explicitly `scientific_evidence=false`; bootstrap training only |
| Four-file collector bundle | Notebook 01a, output directory | Checkpoint, training provenance, frozen configuration, and training log | Real non-scientific bootstrap output used by Notebook 02 |
| Fifty-state qualification rollouts | Notebook 02 | Real policy execution in the pinned Route B runtime, evaluated twice | Valid scientific collector-qualification evidence; decision `FAIL` |
| `dataset_raw.hdf5` and `dataset_accepted_200.hdf5` | Notebook 03, if authorized | Newly executed state/action trajectories generated entirely in the frozen runtime | Never produced because collector qualification failed |

The phrase “Route B was not executed” would therefore be inaccurate. Route B preparation and R2 qualification were executed. The accurate statement is that Route B did not advance to R3 same-runtime dataset collection and did not produce an accepted `SR-PG-Lift-200` dataset.

The distinction is based on implementation behavior, not naming. Notebook 01a's derivation function copies `actions`, `states`, `rewards`, and `dones` from the incoming legacy HDF5 file, then restores each copied state only to regenerate observation arrays. Notebook 03's collection function instead steps the collector inside the frozen simulator and would write new `states`, `actions`, and `next_states` for every attempt. Only the latter satisfies the v4.0 definition of a genuine same-runtime Route B demonstration corpus.

## 5. Execution chronology

The run followed this sequence:

1. Notebook 02 cloned or fast-forwarded the fixed `main` repository.
2. It installed the pinned MuJoCo, Robosuite, and Robomimic dependencies.
3. It resolved the exact four-file collector bundle without substituting another directory.
4. The repository validator passed.
5. The collector bundle and training provenance validated.
6. The Kaggle runtime matched the locked runtime contract.
7. Fifty qualification states were generated from the dedicated qualification seed namespace.
8. The runtime controller contract was captured and compared with the lock.
9. The collector was evaluated twice on the same 50 state/XML identities.
10. The production metric function recomputed the locked qualification decision.
11. A determinism canary bundle and all required evidence artifacts were written.
12. The production audit revalidated the checkpoint, configuration, training log, runtime, controller, states, rollout coverage, metrics, decision, and hashes.
13. Local repository validation, pytest, and `git diff --check` passed inside the Kaggle session.
14. The evidence-only commit was pushed and verified remotely.
15. The final notebook assertion stopped execution because the decision was `FAIL`.

This ordering matters. The links labeled “Verified collector-qualification commit” and “Evidence directory” confirm verified evidence delivery, not a passing collector decision.

## 6. Evidence identity and provenance

The scientific run is stored at [artifacts/collector_qualification/20260819T182222Z](../../artifacts/collector_qualification/20260819T182222Z).

All provenance-bearing JSON artifacts agree on:

| Provenance field | Recorded value |
|---|---|
| Run ID | `20260819T182222Z` |
| Producer command | `python -m hispa.cli.repilot qualify-collector` |
| Repository commit | `525855676f713cd1638d464d0a11cee0028fff8b` |
| Working tree clean | `true` |
| Scientific evidence | `true` |
| Synthetic fixture | `false` |
| Runtime hash | `ae9db7535685b1b41249958c09e48d914e408d353dca8f80629d258cd03e1f9d` |
| Artifact schema | `route-b-repilot/v1` |
| UTC evidence timestamp | `2026-08-19T18:27:26.790300+00:00` |

The evidence-producing commit and evidence-delivery commit differ by design. Scientific execution occurred from clean commit `5258556...`; commit `4ebdbde...` subsequently added only the eight allowlisted evidence files. This preserves the base-code identity while allowing immutable evidence delivery.

### 6.1 Configuration hashes

The run recorded the following locked configuration identities:

| Configuration | SHA-256 |
|---|---|
| `authorization_state.json` | `067cff0f97fdc4563e1c08d28a50203470d4ca63fea5c8873952f60863013ed6` |
| `collection_protocol_lock.json` | `8e96d9564ef4e0ea0f944e283a98da75ac83037741efcef05ccac37772549197` |
| `collector_lock.json` | `dca1f72464a1131d0c0baaafb58be7dcfe47474af6a0bf627889cbb4608e4eb1` |
| `controller_lock.json` | `2e2782465fe28420cb656b4721ff88fc033b4bbe533faac2be5a0091f48c38a5` |
| `determinism_canary_manifest.json` | `80a4ead479df1d41f0b56823dff0085ba3de380ff38fca81da0845bd4a7779e5` |
| `observation_contract_lock.json` | `a4d2f13c13c5be141173351b62755334e2385351aec241205d06f2e88507d84a` |
| `reference_lock.json` | `56b500ee5a6b837cdc8e972988002ac092308abd2c7b5ee856a4df93cdbdeb3a` |
| `runtime_lock.json` | `16dc74a54308eb49fb6bb5433f755d7d64f9bc7044d23d531a7c33e00d891403` |
| `seed_namespace_manifest.json` | `b77f614e2e9d779a7e6221e68c865d45c116d59f83ffca1d5922f7bac249dfa3` |

No configuration hash was changed to accommodate the observed outcome.

## 7. Runtime and controller qualification

The collector failure did not result from an unrecognized runtime mismatch. The [runtime attestation](../../artifacts/collector_qualification/20260819T182222Z/runtime_attestation.json) recorded:

| Component | Attested identity |
|---|---|
| Platform | Linux `6.12.90+`, x86-64, glibc 2.35 |
| Python | 3.12.13 |
| NumPy | 2.0.2 |
| h5py | 3.16.0 |
| MuJoCo | 3.2.3 |
| Robosuite | 1.5.1 |
| Robosuite source commit | `51cc01785bab80ffeed20da15e67d7dd4140e76a` |
| Robomimic | 0.4.0 |
| Robomimic source commit | `7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9` |
| PyTorch | `2.10.0+cu128` |
| CUDA runtime | 12.8 |
| cuDNN | 91002 |
| Accelerators | 2 x Tesla T4 |
| Environment digest | `434b69e7a96c9e1656a8080313c99953da63c8ad89bdcf212cc12efc80d4d3e2` |

The [controller attestation](../../artifacts/collector_qualification/20260819T182222Z/controller_attestation.json) passed every recorded comparison:

- composite controller: `BASIC`;
- right-arm controller: `OSC_POSE`;
- input semantics: delta, world frame;
- control frequency: 20 Hz;
- simulation timestep: 0.002 s;
- control timestep: 0.05 s;
- gripper speed: 0.2;
- hard reset: enabled;
- controller input range: `[-1, 1]`;
- position output range: `[-0.05, 0.05]`;
- orientation output range: `[-0.5, 0.5]`;
- state dimension: 32 (`nq=16`, `nv=15`);
- success detector: `robosuite.environments.manipulation.lift.Lift._check_success`; and
- robot, gripper, arena, controller, success-detector, and constructed-model identities: hashed.

The captured controller hash was `9b4dc7406a11fc45acc31e6d32b73795a1531f76e469284251e5a335624cd9fa`. All 14 controller comparisons recorded `true`.

These facts show that the run reached and used the intended candidate runtime. They do not prove that the collector was competent; that was the separate purpose of the failed gate.

## 8. Collector identity and training provenance

The [collector manifest](../../artifacts/collector_qualification/20260819T182222Z/collector_manifest.json) identifies the policy as:

| Field | Value |
|---|---|
| Identity | `route_b_bootstrap_collector` |
| Role | `dataset_generation_only` |
| Family | `robomimic_bc_rnn` |
| Scientific reference identity | `false` |
| Legacy training dataset SHA-256 | `68f2a8cfe2502de1224f0708fb82e46da07abce108c63e721d72fc1618272f37` |
| Training seed | `2090052853` |
| Selection rule | Earliest minimum complete-trajectory validation loss |
| Selected epoch | 450 |
| Selected trajectory validation loss | 1,342,070.5875 |
| Checkpoint SHA-256 | `484146dd0b8b1fc78e680ee8f9c08ec0226db464e8e799b71b945510b9128c1c` |

The checkpoint was selected from 40 periodic candidates using the prospectively locked validation-loss rule. Rollout success did not select the checkpoint. The absolute scale of the stored validation loss is not assigned an independent scientific interpretation here because the protocol did not define a pass threshold for that loss; only the selection ordering was locked.

The externally retained four-file bundle independently matched the manifest:

| External file | Bytes | SHA-256 |
|---|---:|---|
| `collector_policy.pth` | 8,191,865 | `484146dd0b8b1fc78e680ee8f9c08ec0226db464e8e799b71b945510b9128c1c` |
| `collector_training.log` | 3,258,079 | `d360821b15eaefb11c4a0d01f15b0fe3ac08b073b06a93c60ba88b9631d2967a` |
| `collector_training_provenance.json` | 922 | `0e18ded1d902f37e9348e0ad0dec9a51651b4493349a50a5815b955198f10953` |
| `frozen_bc_rnn_config.json` | 5,154 | `0467774dab3ef6d4e62b20262eef6168f4b6d741786c4ffcc3a49254a6376cc1` |

These large or private runtime artifacts were intentionally not committed. Their exact relative paths and hashes were committed, and the Kaggle production audit required the files themselves to be present and unchanged before accepting the evidence.

### 8.1 Observation-loader identity

The checkpoint loader exposed 11 unique low-dimensional observation families whose generated widths summed to exactly 55 dimensions:

1. `object`
2. `robot0_eef_pos`
3. `robot0_eef_quat`
4. `robot0_eef_vel_ang`
5. `robot0_eef_vel_lin`
6. `robot0_gripper_qpos`
7. `robot0_gripper_qvel`
8. `robot0_joint_pos`
9. `robot0_joint_pos_cos`
10. `robot0_joint_pos_sin`
11. `robot0_joint_vel`

The qualification code read this order from checkpoint metadata. The order was not retyped into the evaluator to obtain 55 dimensions.

## 9. Qualification design and isolation

The [qualification state manifest](../../artifacts/collector_qualification/20260819T182222Z/qualification_state_manifest.json) contains 50 public state records generated under the dedicated `collector_qualification` seed role.

Structural cross-checks established:

- 50 unique seed values;
- 50 unique state hashes;
- 50 unique model XML hashes;
- exactly two rollout records per state;
- exactly 100 unique `(repetition, state_index)` pairs;
- no state or XML identity mismatch between repetitions; and
- no missing or duplicate state/repetition record.

Private state vectors and model XML text were retained outside Git and bound to the public manifest by SHA-256. The production audit recomputed the private state and XML hashes, checked the expected 32-dimensional state layout, regenerated the locked qualification seeds, and bound every CSV row to its public state identity.

The seed role is distinct from collection attempts, scientific reference validation, scientific model training, and locked-test roles. The Notebook 01a bootstrap training view existed, but no accepted scientific Route B dataset existed, so no new-dataset validation or locked-test trajectory values were opened by this gate.

## 10. Locked decision rule

For each repetition, let:

- `S_r` be the number of successful states;
- `N_r` be the number of numerical failures;
- `I_r` be the number of invalid-action rollouts; and
- `C_r` be the number of hidden clipping events.

Let `U` be the number of state IDs whose success label differs between the two repetitions.

The gate passes only if:

```text
S_0 >= 45
S_1 >= 45
S_0 / 50 >= 0.90
S_1 / 50 >= 0.90
N_0 = N_1 = 0
I_0 = I_1 = 0
C_0 = C_1 = 0
U = 0
```

There is no averaging, majority vote, pooled success exception, or compensation between conditions.

The action contract accepts only a finite seven-vector, requires every arm component to remain within `[-1, 1]`, rejects a zero gripper output, converts a valid nonzero gripper sign to exactly `-1` or `+1`, and never clips an arm output. A violation terminates that rollout as an invalid action.

## 11. Observed results

The authoritative metrics are in [qualification_metrics.json](../../artifacts/collector_qualification/20260819T182222Z/qualification_metrics.json), and the final authorization decision is in [collector_qualification_decision.json](../../artifacts/collector_qualification/20260819T182222Z/collector_qualification_decision.json).

| Criterion | Locked requirement | Repetition 0 | Repetition 1 | Result |
|---|---:|---:|---:|---|
| Successful rollouts | At least 45/50 | 37/50 | 38/50 | FAIL |
| Success rate | At least 0.90 | 0.74 | 0.76 | FAIL |
| Numerical failures | 0 | 0 | 0 | PASS |
| Invalid-action rollouts | 0 | 13 | 12 | FAIL |
| Hidden clipping events | 0 | 0 | 0 | PASS |
| Repeated-outcome instability | 0 overall | 15 state IDs | 15 state IDs | FAIL |

The shortfall was not marginal:

- repetition 0 was eight successes below the minimum and 16 percentage points below the rate threshold;
- repetition 1 was seven successes below the minimum and 14 percentage points below the rate threshold;
- 25 of 100 rollout executions terminated with an invalid action; and
- 30% of qualification states changed success outcome between repetitions.

## 12. Rollout-level forensic decomposition

Independent recomputation from [qualification_rollouts.csv](../../artifacts/collector_qualification/20260819T182222Z/qualification_rollouts.csv) produced this exact partition:

### 12.1 Per-repetition outcomes

| Repetition | Successful and action-valid | Unsuccessful due to invalid action | Other unsuccessful outcomes |
|---|---:|---:|---:|
| 0 | 37 | 13 | 0 |
| 1 | 38 | 12 | 0 |

Every unsuccessful rollout in this run was marked invalid-action. There were no horizon-only unsuccessful rollouts recorded independently of action invalidity.

### 12.2 Cross-repetition state categories

| State category | Count | Fraction of 50 states |
|---|---:|---:|
| Successful in both repetitions | 30 | 60% |
| Invalid and unsuccessful in both repetitions | 5 | 10% |
| Successful once and invalid/unsuccessful once | 15 | 30% |

The 15 success-label disagreements exactly coincide with states that were successful in one repetition and invalid-action failures in the other. No state or XML hash changed between the paired repetitions. This establishes a direct observed association between action validity and outcome instability in the evidence.

It does not, by itself, establish why a raw action became invalid. The committed rollout table records the boolean `invalid_action` outcome but not the rejected raw action, violating dimension, magnitude, timestep, or policy/RNG trace. The evaluator can reject an action for an incorrect shape, non-finite data, an arm component outside `[-1, 1]`, or a zero gripper output. The exact contribution of those subtypes is therefore unresolved.

This diagnostic limitation does not weaken the gate decision. Every possible invalid-action subtype has a locked maximum of zero, and the observed count is nonzero in both repetitions.

## 13. Decision derivation

The decision function groups the 100 records by repetition, verifies complete state coverage, enforces exact record types and hashes, counts success, numerical, invalid-action, and clipping results, and then calculates cross-repetition label instability.

The observed conjunction was:

```text
success threshold:             false
success-rate threshold:        false
numerical-failure threshold:   true
invalid-action threshold:      false
clipping threshold:            true
repeat-instability threshold:  false
```

Therefore:

```text
collector qualification = FAIL
collection_authorized = false
```

The production evidence audit independently recomputed this decision from the CSV and rejected any mismatch between recomputed metrics, stored metrics, and the final decision artifact.

## 14. Why this is FAIL rather than INVALID

The v4.0 decision semantics distinguish scientific failure from evidence failure:

- `FAIL` means valid real evidence demonstrates that a declared requirement is false.
- `INVALID` means the evidence cannot support a scientific conclusion because it is missing, mocked, stale, synthetic, incomplete, non-finite, edited, or otherwise untrustworthy.

This run qualifies as `FAIL` because:

- a real pinned Kaggle runtime was attested;
- the repository was clean at execution;
- the checkpoint and training inputs matched their hashes;
- the policy loader was real and 55-dimensional;
- all 50 states and 100 rollout records were present;
- state/XML bindings were stable;
- runtime and controller comparisons passed;
- no evidence value was silently defaulted;
- the decision was recomputed from complete records;
- the artifact ledger passed; and
- the evidence-only push was remotely verified.

The unfavorable metrics are therefore interpretable. Reclassifying the result as `INVALID` merely because it is unfavorable would violate the protocol.

## 15. Why the tests passed before the assertion

Notebook 02 intentionally separates three concepts:

1. **Implementation correctness:** repository validation, unit and mutation tests, notebook structure, and diff checks.
2. **Evidence integrity:** production artifacts, provenance, hash ledger, external-file hashes, and audit recomputation.
3. **Scientific qualification:** whether the real collector met the locked behavioral thresholds.

The reported test result:

```text
128 passed, 13 xfailed
```

means the currently implemented infrastructure passed its applicable tests. The 13 expected failures are explicitly deferred mutation specifications for scientific components that are absent by the clean-start design; they are not collector-qualification failures and were not silently converted into passes.

After tests passed, the notebook pushed the already-audited scientific run. Only then did it execute:

```python
assert result['decision'] == 'PASS', (
    'Collector qualification failed: stop; do not run Notebook 03.'
)
```

The resulting traceback is therefore a safety interlock. Removing it would make the notebook appear smoother while increasing the risk of executing an unauthorized downstream notebook.

## 16. Artifact-integrity audit

The committed [artifact_hashes.sha256](../../artifacts/collector_qualification/20260819T182222Z/artifact_hashes.sha256) ledger independently recomputed without mismatch:

| Artifact | SHA-256 |
|---|---|
| `collector_manifest.json` | `4aad49b61f2ca77d35067487852cb6e69b18e450dd91fad9e06b783d59b03eff` |
| `collector_qualification_decision.json` | `03d831fd261a993bd2dae41a92d24f6fc0598d01385a71453bcc909a8e500c20` |
| `controller_attestation.json` | `572c915bcb5e6e21182449bb7baa8a4bc773ce594500d9f241d94f05bc7e8c2a` |
| `qualification_metrics.json` | `98fe8f40d17f52e4a3a4ea19f08408f90f7a857015ca3c79f3f2a23da0b656d0` |
| `qualification_rollouts.csv` | `2fe4047e1d5f22df065c44ff33479e143bc32a30055ff95db5a48240161b32bb` |
| `qualification_state_manifest.json` | `d2cd03f26a8b4e25c1b2ed958056064b9266b3b1409ea206a6a330c107441942` |
| `runtime_attestation.json` | `0bdae6f0f998e9c76ab1ef7dfd48bca916f5e90e3d65949b5240041edcad0e66` |

The evidence-delivery commit contains only these eight run-directory files, including the ledger itself. No source, configuration, governance, notebook, dataset, checkpoint, or unrelated file was mixed into the evidence commit.

## 17. Authorization and downstream impact

The machine-readable decision correctly records:

```json
{
  "collection_authorized": false,
  "g0_authorized": false,
  "g1_authorized": false,
  "training_authorized": false
}
```

The repository authorization state remains:

```json
{
  "protocol_locked": true,
  "collector_qualification_authorized": true,
  "collection_authorized": false,
  "phase1_authorized": false,
  "parity_authorized": false,
  "reference_authorized": false,
  "g0_authorized": false,
  "g1_authorized": false,
  "training_authorized": false,
  "history_authorized": false,
  "attack_validation_authorized": false,
  "test_access_authorized": false
}
```

Consequently:

- Notebook 03 collection is prohibited;
- the Notebook 01a bootstrap training view and collector bundle exist, but no accepted `SR-PG-Lift-200` same-runtime dataset exists;
- the new Route B Phase 1 boundary was not reached;
- transition parity was not reached;
- the scientific reference was not trained or qualified;
- final G0 audit was not reached;
- G1 recurrence work is unauthorized;
- scientific Mamba training is unauthorized;
- causal memory and attack work are unauthorized; and
- locked-test data remain closed.

This report does not convert the stage-level collector `FAIL` into a completed downstream G0 decision. The precise status is: the re-pilot terminated before collection and before G0 could be evaluated.

## 18. Root-cause boundaries

### 18.1 What the evidence proves

The evidence proves that, under the exact locked checkpoint, runtime, controller, qualification states, and evaluator:

1. the collector did not reach 45/50 successes in either repetition;
2. invalid actions occurred in both repetitions;
3. success outcomes were not stable across repeated evaluation of 15 state identities;
4. every recorded unsuccessful rollout coincided with action invalidity;
5. no state or XML identity drift explains the paired-label differences;
6. the runtime and controller identities matched their locks; and
7. the collector cannot be used to start scientific collection under v4.0.

### 18.2 What the evidence does not prove

The evidence does not prove:

- which exact action component or timestep caused each invalid rollout;
- whether every invalid action was out-of-range, non-finite, malformed, or zero-gripper;
- whether the repeat differences originate in policy inference, GPU kernels, simulator evolution, or another stochastic source after state restoration;
- that all BC-RNN collectors would fail;
- that a model-internally bounded collector would fail;
- that same-runtime Route B is impossible in principle;
- that Robosuite 1.5.1 is unsuitable for Lift;
- that the future scientific reference would fail;
- that Mamba is incompetent; or
- that the Adversarial Amnesia / HiSPA hypothesis is false.

The Mamba/HiSPA hypothesis remains untested because the prerequisite data-generation policy failed before an accepted same-runtime scientific dataset was collected. This does not negate the real Notebook 01a bootstrap dataset or Notebook 02 qualification rollouts; it classifies their roles correctly.

### 18.3 Diagnostic limitation

The run retained decision-sufficient telemetry but not root-cause-complete action telemetry. A future diagnostic design should capture rejected raw action vectors, violating indices, maximum excess, rejection reason, timestep, action-trace hash, and deterministic inference state. That change cannot be inserted retroactively into this scientific run, and a diagnostic rerun cannot replace its decision.

## 19. Prohibited responses to this result

The following actions would invalidate the prospective design or bypass the hard stop:

- running Notebook 03 despite `collection_authorized=false`;
- rerunning the same qualification until random variation produces a pass;
- selecting a different already-trained checkpoint using the observed rollout outcomes;
- lowering the 45/50 or 0.90 thresholds;
- permitting one or more invalid actions;
- ignoring repeat instability;
- pooling 75 successes across 100 executions and calling the result 75/100 qualification;
- clipping arm outputs in the evaluator;
- replacing only failed states or qualification seeds;
- deleting, editing, or relabeling the failed evidence;
- changing the runtime, controller, action semantics, or qualification states under the same protocol identity;
- treating the bootstrap collector as the scientific reference;
- setting any downstream authorization flag to true; or
- accessing locked-test information.

The failure was observed after the collector family, training seed, selection rule, states, and thresholds were locked. A materially changed second attempt is a new protocol, not a correction to v4.0.

## 20. Defensible next-action framework

### 20.1 Immediate action under v4.0

1. Preserve run `20260819T182222Z` and evidence commit `4ebdbde...` unchanged.
2. Keep all authorization flags at their current values.
3. Do not run Notebook 03 or any downstream scientific notebook.
4. Retain the external checkpoint, training log, provenance, frozen configuration, private states, and canary artifacts under their recorded hashes.
5. Treat this report as a human-readable interpretation layer, not as a replacement for the machine-readable decision.

### 20.2 Permissible non-scientific diagnosis

A separate diagnostic exercise may investigate the failed collector, provided it is labeled non-scientific, uses no locked-test information, does not overwrite the run, and cannot change the v4.0 decision. Useful diagnostics include:

- capture the exact invalid-action rejection subtype and timestep;
- record raw arm and gripper outputs before validation;
- compare repeat action traces from identical state/XML inputs;
- force CPU versus deterministic GPU inference only as diagnosis, not as a v4.0 rerun;
- inspect model-internal distribution semantics and declared output support;
- verify whether low-noise evaluation is action-trace deterministic; and
- quantify how often and by how much raw arm outputs exceed the declared range.

These diagnostics may inform a future protocol but cannot be used to cherry-pick a rescue configuration on the exposed qualification states.

### 20.3 Requirements for any future re-pilot

If the project elects to attempt genuine Route B again, it requires a new prospectively locked protocol before training or evaluation. At minimum, that protocol should decide and hash:

- a collector architecture with a model-declared, model-internal bounded arm output head;
- exact gripper sign semantics;
- deterministic policy-inference semantics and RNG handling;
- action-validity telemetry and rejection taxonomy;
- a fresh collector-training seed namespace;
- a fresh qualification-state namespace disjoint from the now-exposed states;
- checkpoint selection based only on training/validation loss, never rollout success;
- qualification thresholds fixed before the new states are evaluated;
- a finite cap on training and qualification attempts;
- rules for retaining every failed scientific attempt; and
- the same prohibition on evaluator-side clipping and post-result tuning.

Possible collector acquisition strategies—such as a newly trained bounded BC-RNN, teleoperation, scripted expertise, or another same-runtime expert—must be evaluated and frozen before opening a new qualification set. This report does not select among them.

## 21. Evidence inventory

The committed scientific evidence consists of:

| Artifact | Purpose |
|---|---|
| [runtime_attestation.json](../../artifacts/collector_qualification/20260819T182222Z/runtime_attestation.json) | Complete Kaggle runtime, package, source, GPU, and environment identity |
| [controller_attestation.json](../../artifacts/collector_qualification/20260819T182222Z/controller_attestation.json) | Controller, timing, action, state, XML, and success-detector contract |
| [collector_manifest.json](../../artifacts/collector_qualification/20260819T182222Z/collector_manifest.json) | Collector/checkpoint/training/canary identities and hashes |
| [qualification_state_manifest.json](../../artifacts/collector_qualification/20260819T182222Z/qualification_state_manifest.json) | Public seed, state-hash, and XML-hash identities |
| [qualification_rollouts.csv](../../artifacts/collector_qualification/20260819T182222Z/qualification_rollouts.csv) | One record for each of 50 states across two repetitions |
| [qualification_metrics.json](../../artifacts/collector_qualification/20260819T182222Z/qualification_metrics.json) | Recomputed threshold metrics and `FAIL` decision |
| [collector_qualification_decision.json](../../artifacts/collector_qualification/20260819T182222Z/collector_qualification_decision.json) | Final authorization effects |
| [artifact_hashes.sha256](../../artifacts/collector_qualification/20260819T182222Z/artifact_hashes.sha256) | Immutable hash ledger |

The external evidence referenced by hash includes the checkpoint, frozen training configuration, training log, training provenance, private qualification states, and determinism canary HDF5. Their omission from Git is intentional and does not imply they were absent from the Kaggle production audit.

## 22. Final determination

The final defensible statement is:

> Under the prospectively locked Route B re-pilot v4.0 configuration, Notebook 01a successfully created the non-scientific legacy-derived bootstrap training view and collector bundle, and Notebook 02 executed valid real-runtime collector qualification. The bootstrap BC-RNN then failed that 50-state, two-repetition gate: it achieved 37/50 and 38/50 successes, produced 13 and 12 invalid-action rollouts, and showed 15 state-level success-label disagreements. Scientific R3 collection is therefore not authorized, and no accepted `SR-PG-Lift-200` same-runtime dataset was produced. The re-pilot terminates before new-dataset Phase 1 and before G0; Mamba, HiSPA, causal memory, and adversarial amnesia remain untested.

No stronger positive or negative claim is supported.

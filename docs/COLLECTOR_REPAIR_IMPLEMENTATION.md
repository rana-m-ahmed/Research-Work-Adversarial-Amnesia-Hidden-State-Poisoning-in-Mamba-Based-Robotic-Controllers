# Separate collector repair implementation

Status: IMPLEMENTATION_DRAFT. Original V5 C2 run 20261007T034826Z remains a final
FAIL. No C3 approval. This directory is a new prospective study envelope, not an
amendment of V5's locked scientific contracts.

The reviewed Revision 2 plan is being implemented in separate `hispa.repair`
components. Implementation permission authorizes software work; it does not
create scientific evidence, release certification or independently committed
study approval. No new dataset or training run has been executed.

## Implemented components

* Exact protocol envelope, typed freeze validation and independent committed
  stage-approval bindings. Empty placeholders cannot authorize execution.
* Explicit generated feature order and train-only episode loading. HDF ancestor
  external/soft links are rejected. Held-out values are never traversed.
* Bank population, lineage, seed, state-hash and stress-stratum isolation.
* Whole-episode BC-RNN updates with valid-timestep masking, component losses,
  component gradient norms, arm translation/rotation errors and grip errors.
* Immutable update checkpoints with model, optimizer, all RNG states, sampler,
  configuration/corpus identities and complete metric/selection input history.
  Exact-phase continuation rejects changed corpus, stale checkpoints, finalized
  outputs and incorrect configuration. A separately hash-bound B update3000
  boundary preserves optimizer/RNG for the new corpus phase; ordinary resume
  cannot skip, restart or mutate that boundary. Completed phases are preserved.
* Complete snapshot coverage checks and declared-tolerance replay comparisons.
  These validate an exporter contract; robot-wide restoration is not qualified.
* A real MuJoCo3.2.3 integration exporter/reader preserves controls, external
  forces, mocap, activation, equality state, userdata and solver warmstart.
  Exact model/data pairing, compiled numerical model/options, source/runtime
  identities and checksum are checked. Scratch dynamics must be finite and
  warning-free before the destination is changed. Plugins and custom callbacks
  are rejected. Forward rebuilds derived quantities, then integration history is
  reapplied; observations are not updated by this reader.
* Lossless finite numerical serialization, actual recurrent tensor recovery,
  complete local RNG recovery and exhaustive numerical-object attribute tools.
  Objects, interpolators or callbacks without an exporter are rejected. Generic
  caller-declared references are not a qualified Panda controller profile.
* A separate actual-motion privileged oracle with pure action proposals.
  Only ordered executed transitions change phase. It requires measured finger
  aperture before advancing open/reopen, consecutive physical grasp contact
  before lift, and a declared close-attempt cap before reopen/re-align. Its
  geometry, aperture and timing values require prospective physical review;
  fixture values are not experiment defaults or acceptance evidence.
* Fixed complete-bank assessments: expert20/20, stress20/24 plus3/4 each stratum,
  confirmation962/1000 and qualification45/50. No synthetic gate approval.
* Exclusive evaluation claims and immutable exact-predecessor handoff receipts.
  Read-only remote-byte verification detects ZIP expansion, changed nested
  predecessor receipts and extra/missing files. No automatic scientific rerun.
* Deterministic development-only checkpoint selection, complete A/B result
  coverage, fixed tie breakers and rejection of confirmation scores as inputs.
* Read-only CLI and reproducible local no-data QA notebook.
  The new preflight command requires a frozen committed protocol, independently
  committed stage/release approval, clean source lineage and live pinned runtime
  payload before any private payload access. It explicitly does not authorize
  execution: verified predecessor custody and sealed consumption remain required.

Candidate C remains disabled because no exact change/trigger was prospectively
defined. The draft implements A and B's common training mechanics. This is four
possible training runs, not six obligatory runs. Proposed selection cap is800
nominal rollouts (2configs x2seeds x5checkpoints x40states). Enabling C requires
an explicitly reviewed envelope revision before any study run.

## Remaining before a governed experiment

1. Integrate and qualify the robot-wide pinned-runtime snapshot exporter/restore
   reader. The integration/control/warmstart and numerical/recurrent/RNG tools
   and the pinned dense Newton/Euler physics-cache reader are implemented, but
   the controller adapter still must cover integrators/goals,
   gripper accumulator, observations/cache, RNG, wrapper time, recurrent tensors
   and expert phase/counters/lift target. Fresh-process/device/session traces
   must pass before an execution-ready claim.
2. Complete effective model/controller audit, sequential historical replay,
   physical expert20/20 smoke and actual-motion mixed-control oracle checks.
   Compact qpos/qvel state is insufficient. Physical tolerances and stress
   ranges need measured justification; null draft fields remain intentional.
3. Implement bounded physical nominal/DAgger corpus collection, all-attempt
   logging, preassigned roles, phase-specific physical quality rules, and the
   shared versioned corpora consumed at the tested B boundary. B training cannot
   silently switch data through the same-phase resume entry point.
4. Complete governed stage executors after their implemented read-only preflight,
   physical telemetry/contact sidecars,
   authenticated development assessment readers and sealed-bank runtime execution.
   No CLI currently launches training, confirmation or qualification.
5. Benchmark100updates and rollout costs, freeze the typed specification fields
   and runtime/configuration envelope, independently review, certify required
   execution source, and commit separate stage authorizations before cloud work.
6. Qualify cross-session CUDA resume equivalence and cloud custody/transport.
   CPU fixture success does not establish pinned GPU/runtime equivalence.

The current implementation is deliberately not advertised as a complete pilot
workflow. Existing V5 launchers, schemas, evidence, approvals and FAIL guards
remain unchanged. No repair notebook is a substitute for the old C2 result.

## Portable verification

Run from `D:\research-work\hispa-robotics-v3` with the project installed:

```text
python -m hispa.cli.collector_repair protocol --protocol protocol/collector-repair/repair-20261008-protocol.json
pytest -q tests/repair --basetemp <new-private-directory>
python scripts/generate_collector_repair_qa_notebook.py
python -m hispa.cli.validate_repository
pytest -q --basetemp <new-private-directory>
git diff --check
```

`--require-frozen` must currently fail. An implementation QA result may report
pending fields and cannot grant study execution or any V5 successor gate.
All private experiment payloads, checkpoints, raw observations/state/XML and
credentials remain outside Git. Only allowlisted public summaries and reviewed
receipts can eventually be committed. Session-local URLs are not durable custody.

## Real MuJoCo mechanical QA

In an isolated environment with `mujoco==3.2.3`, execute
`python scripts/qa_collector_repair_mujoco.py`. It needs no research data, GPU,
credentials or approval and writes only temporary mechanical fixture states.
It checks a50step continuation against a fresh process, all integration fields,
checksum contradictions, incompatible model/data pairs, changed compiled options,
hidden callbacks and finite-input/nonfinite-dynamics rejection. This is CPU
mechanical QA, not Panda, CUDA, cross-session Kaggle or gate qualification.
`python -m hispa.cli.collector_repair preflight --protocol <committed-frozen-file>
--root <clean-repository> --stage <stage>` remains blocked by the current draft.
Do not attach data or launch training to work around that result.

## Freeze and predecessor ordering

The frozen protocol contains prospective declarations, not future result hashes.
Expert acceptance, oracle behavior and the historical fallback are specified
before diagnostic execution. Their measured validation receipts arrive in the
stage handoffs and are required by successor readers; they must not be invented
to freeze the protocol. This avoids a cycle in which expert QA needs a frozen
protocol that already requires the expert QA result.

The source version's draft is never rewritten with its own Git SHA. After
implementation review, the frozen protocol copy belongs under
`governance/repair/<study_id>/protocol.json`, with separate approval files. Its
source SHA names the independently approved execution commit; the following
governance-only commits can bind it without a self-referential source hash.
The authority reader rejects non-governance changes after that execution commit.
Actual source/runtime attestation remains a prerequisite for governed execution.

## Explicit two-round execution dependencies

`python -m hispa.cli.collector_repair sequence --protocol
protocol/collector-repair/repair-20261008-protocol.json` audits the draft and prints
the read-only work-unit graph. It cannot launch or approve any stage.
The coarse governance-stage names and original V5 authorization are unchanged.

The work-unit order is physical audit ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ expert smoke ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ restoration ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ mixed
control ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ nominal data ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ A training ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ A development selection ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ corrective
round1 ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ B training through3000 ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ corrective round2 ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ B continuation through6000
ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ final development selection ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ confirmation ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ qualification.

Round1 consumes the independently authenticated selected A checkpoint. Round2
consumes update3000 from the first declared B seed. Both B seeds share each
immutable corpus version and continue their own optimizer/RNG histories.
The corrective states use fresh training lineages; evaluation banks cannot
become corrective training examples. The work-unit records bind exact source,
runtime, protocol, producer-record hashes and artifact hashes. A failed,
incomplete, changed or cross-study producer cannot supply a successor input.
Record validation is not private byte verification or custody authorization.

All ten A checkpoints are assessed once:400 nominal and240 stress rollouts.
All ten B checkpoints consume another400 nominal and240 stress rollouts.
Final selection reuses the original A assessment payload with its exact hash;
it does not rerun A or double the declared800/480 development budgets.
Precursor A selection requires a separate typed, prospectively frozen source
rule; final stress eligibility is not silently applied to the learner whose
weaknesses DAgger is intended to repair. Both declared choices require all ten
A assessments, the fixed deterministic ranking and zero safety violations.
The source rule must explicitly choose whether final stress eligibility also
applies. No eligible source stops with preserved evidence and no implicit
fallback. Final selection always retains20/24 and3/4 per stratum. The draft
`corrective_source_selection_rule` remains null, so no study rule is approved
by this implementation. Unsafe or incomplete A evidence cannot source labels.
Authenticated physical assessment readers and governed executors are still
required; this graph is an explicit input contract, not a ready scientific run.

## Panda physics cache qualification boundary

`python scripts/qa_collector_repair_cache.py` is a no-data mechanical fixture
using the pinned Robosuite source and MuJoCo3.2.3. It preserves the evaluation
seed, integration inputs, active numerical caches and contacts in scratch data,
then checks50steps against a fresh process. The canonical exact XML exporter
avoids the compiled XML writer's rounding. No opaque/native object deserialization
is used. Invalid checksums, shapes, layouts, native indices, unsupported solver
profiles and hidden callbacks must fail before live mutation.

The reader accepts only dense Newton/Euler with optional state disabled. Inactive
dual-solver, sparse-Jacobian, implicit-integrator and disabled-island workspaces
are explicitly identified from the pinned headers; uninitialized allocator bytes
are not trajectory state. This does not exclude any compiled model array or
executable file from runtime hashing. The standalone integration finite-dynamics
check similarly ignores only workspaces inactive under its compiled options.

Local Windows loader accommodation and additional dependencies remain isolated
outside Git. CPU physics-cache success does not qualify robot controller/buffer,
observation/RNG/policy/oracle continuation, CUDA, Kaggle or task competence.
The robot-wide snapshot integration remains required before any execution-ready
claim, and the original V5 C2 FAIL remains final.

## Prepared robot history components

The numerical graph reader preserves shared arrays, bounded strided views,
native-array bindings, shared containers and pinned Delta/Ring buffer history.
It validates complete attribute coverage and declared buffer dimensions into a
deferred assignment plan. Receiver shared-container topology must match exactly;
a second incompatible instance cannot hide behind an already decoded alias.
Only the pinned scalar None buffer sentinel is admitted as an object array.
Readonly flags and sentinel identity are preserved. Other object arrays, cycles,
unreferenced payloads and views exceeding the logical byte limit fail closed.

`prepare_recurrent` and `prepare_rng` allocate and validate history without
changing policy or live generator state. Their apply functions are internal
commit operations for a caller that has already validated every component.
Existing restore entry points retain their contracts. Preparation alone is not
a complete transaction: the caller still must verify its robot profile,
immutable references, source/runtime identity, oracle and runner state before
coordinating a commit. Interruption during commit and CUDA application failures
have not been qualified.

A private render-off no-data diagnostic reproduced25actual Panda controller
steps in a fresh process, including observation/contact/controller/RNG hashes.
The diagnostic uses the pinned robotics source with local CPU dependencies;
it is not certified Kaggle execution, an authenticated study bank or task
competence evidence. Full robot admission and continuation qualification remain
required. No study authorization, V5 threshold or original evidence changes.

## Coordinated continuation component

`hispa.repair.continuation` prepares native scratch data, numerical graph,
recurrent history, oracle history and generator state before modifying any live
component. A transaction is one-shot and stays on its preparing thread. Value
fingerprints and strong-reference mutable identity guards reject changed targets,
including replacement arrays/tensors with identical bytes. On application or
readback failure it restores the original native object, Python objects/views,
policy/oracle history and generators. Failed rollback poisons the bound simulator;
subsequent capture or preparation rejects that session. Callers must stop and
discard it. This is a component with trusted in-memory plans, not a serialized
transaction reader or authority grant.

The caller still must qualify the complete root/reference profile, immutable
callback/configuration identities, completed-control-step boundary and exclusive
access to simulator/global RNGs. A profile hash supplied by a caller is an
identity binding, not evidence that the profile has been independently admitted.
Thread checking does not substitute for exclusive access, crash recovery or
power-loss durability. CUDA and Kaggle continuation remain unqualified.

A separate private actual Panda probe uses an untrained bounded recurrent policy,
the pinned Robomimic conversion of returned observations and actual oracle
transitions. Its diagnostic feature order comes from existing machine-generated
V5 loader metadata; it does not establish a new study observation contract.
No private state, XML, checkpoint, demonstration or diagnostic bundle enters Git.
Mechanical replay does not establish expert competence, task success or repair
study authorization. Production profile qualification and the remaining governed
collection/evaluation workflow are still required before execution readiness.

## Fresh receiver setup without a warm-up action

`hispa.repair.receiver.prepare_receiver` prepares the fields required by the
strict numerical reader when a fresh actual Robomimic/Robosuite adapter receives
a snapshot from a completed action. It supports only the pinned single-Panda
Lift controller classes at an untouched reset, with fresh recurrent/oracle
history. It derives the pinned action-scaling arithmetic, initializes overwritten
arm torque and gripper velocity outputs, materializes the composite action cache
with the same output-array aliases, and expands the pristine one-element Panda
gripper accumulator to the broadcast-equivalent two-element zero vector. It
performs no action, controller invocation, simulator step/forward/reset or random draw.

Preparation leaves live fields untouched. Commit checks thread, original native
object and mutable identities, numerical history and intended-operation hashes.
It verifies unchanged physical/cache, RNG, recurrent and oracle state. Partial
application, interruption or readback failure restores original objects, mapping
contents and accumulator shape; failed rollback poisons the session. The existing
strict graph reader is unchanged. Setup must occur under the caller's exclusive
access, before applying the preserved snapshot. This is neither an episode reset
nor a way to initialize an already-used receiver.

The component is not an admitted production factory. Effective configuration,
callback/closure dependencies, assets, observation registry, complete root/reference
profile, control-step ownership and explicit horizon stopping still require
qualification and independently committed approval. Exact local CPU replay with
an untrained policy and diagnostic historical loader keys does not establish
expert competence, study authorization, CUDA equivalence or Kaggle readiness.
Original V5 evidence and its final collector FAIL remain unchanged.


## Owned completed-step runner and explicit stopping

`hispa.repair.runner.EpisodeRunner` cooperatively serializes simulator and
process-global RNG access across all repair owners. A process-wide active-owner
check rejects same-thread cross-runner reentry; the creating thread owns all
operations. Snapshot and restore are exposed only at completed boundaries.
The runner binds the stop contract, simulator step count, policy history,
oracle transition count and last transition hash before accepting a restore.
A declared positive horizon stops execution even when the pinned wrapper forces
`ignore_done=True`. Success and environment-done stopping are separate explicit
boolean declarations; this component supplies no scientific defaults.

Each observation advances learner recurrence once, including expert-controlled
steps. A pure expert proposal labels the pre-action state; only executed motion
advances oracle history. Transition sidecars retain full returned observations,
selected learner output, expert label, executed action, physical signals,
reward, stop reason and a hash chain. The policy still consumes only its exact
generated 55-D keys. Full observation key order, shapes and dtypes must remain
stable across a transition. No evaluator clipping or recurrent resets are added.

Value fingerprints, mutable-object identities and native-pointer binding reject
out-of-owner history changes, including equal-byte replacements. Every profile
checker invocation must preserve those values and identities. An interrupted or
failed transition after ownership begins poisons the session; the runner does
not infer that an action did not execute or automatically retry it. Invalid
pending restore boundaries fail before live mutation. Publication failures after
an action still require durable ledger/custody recovery, which is not implemented
by this in-memory component.

Direct adapter or global RNG access outside the owner remains forbidden under
the caller's qualified profile. The cooperative lock does not intercept external
code. Effective immutable configuration, callback/closure identities, global
observation registry, native clocks/assets, physical-signal semantics and the
complete root/reference profile still require independent admission. Caller-
supplied checkers and stop declarations are not approvals. Managed launchers,
sealed-bank execution, corpus quality/partition rules, authenticated assessment
and durable telemetry publication remain required before scientific readiness.

Restoring an earlier boundary does not grant permission to rerun a finalized
evaluation or reset cumulative attempt budgets. The governed durable executor
must prevent unauthorized rewind, repeated publication and duplicate bank use.


## Bounded live callback semantics descriptor

`hispa.repair.semantics` records Python callback code, source bytes, defaults,
keyword defaults, annotations, metadata, exact closure values and named root
links. It resolves direct module/global helper dependencies, including globals
inside nested code objects. Strong object anchors additionally reject equal-byte
callback replacement during a live session. Typed numerical constants, container
cycles, aggregate byte limits, traversal depth and value counts fail closed.

This descriptor is a mechanical building block, not an admission authority.
Expected descriptors must come from the independent profile review; exporting
the current process and accepting its own output does not approve that process.
Named links describe relationships, not the linked object's full configuration
or effective methods. Native symbols require separately verified runtime payloads.
Bare modules, unresolved non-module attribute dependencies and unavailable-source
callbacks are rejected. Numba dependencies are rejected before dispatcher
inspection methods are invoked: exact dispatcher types do not prevent shadowed
instance inspection methods from executing injected code. A trusted inspection
provider remains required before production callbacks using Numba can be admitted.
Full wrapper/controller methods, assets, XML construction and observation registry
providers remain pending. These checks neither modify V5 evidence nor authorize
another scientific evaluation.


## Durable completed-step recovery

`hispa.repair.journal.JournalledEpisode` binds a private episode to its live
source, runtime, policy checkpoint, profile and explicit stop contract. An
exclusive kernel file lock permits one cooperating writer. The immutable header
binds the initial snapshot; each completed boundary binds its predecessor,
action intent, complete transition and full continuation snapshot. Files remain
outside Git and are published exclusively with file fsync. POSIX directory fsync
also records entries; Windows power-loss durability is not claimed.

The action intent is persisted before invoking the owned runner. The completed
snapshot is persisted after the action and telemetry return. Any interrupted
motion or publication poisons the owner. An unmatched intent prevents automatic
recovery: the action may have executed and must not be repeated by inference.
Completed boundaries remain available for independent custody/adjudication.
Recovery requires a fresh receiver plus externally verified header and latest
boundary hashes. It audits the complete chain before restoring the latest
boundary. Finalized episodes cannot resume; an earlier checkpoint cannot reset
progress or authorize another bank evaluation.

The component requires a separately reviewed sole-writer filesystem contract,
identified by `storage_review_hash`. During an owned run it checks all file
identities/metadata, the header and latest boundary; it does not claim protection
against an adversary rewriting historical bytes and backdating metadata. Full
chain audit is mandatory on recovery and before custody publication. This avoids
quadratic reads of every historical full snapshot on each control step. Kernel
locking does not enforce global bank consumption across copied directories or
across Kaggle sessions; the governed executor and durable remote custody must
supply those protections. Loss of an uncommitted Kaggle session is not recoverable
from local file fsync alone.

An explicit record-size budget, conservative continuation-growth preflight and
free-space check reject predictable storage failures before action. Unexpected
layout growth still produces an uncertain outcome requiring adjudication; the
qualified production profile must establish the true maximum record size and
retention/resource budget. The journal does not approve its binding, filesystem,
private state bank, runtime or scientific stage. Managed production launchers and
independently approved physical qualification remain pending.


## Bounded collection and shared corpus executor

`hispa.repair.collection.CollectionExecutor` executes the exact preassigned
attempt sequence: up to200 nominal attempts and up to60 in each of two corrective
rounds. Nominal roles are fixed before outcomes and must support the proposed
140-train/30-validation target. Inadequate usable counts produce INCOMPLETE;
they do not enlarge the attempt cap. Each corrective plan declares its minimum
usable train count and covers the six registered strata. The actual physical
ranges and sampler still require prospective measured approval.

The plan binds independent prerequisite hashes for physical/expert/restore/mixed
control, sampler and role partition, plus source/runtime/checkpoint/profile,
features, explicit horizon, physical height criterion and storage review. These
fields and the externally verified plan hash are caller obligations, not approvals
issued by this mechanical component. `binding.run_id` is the logical collection
run shared across nominal/round1/round2; kind, plan hash, lineage and index distinguish
attempts and phases. Managed governed launchers must perform authenticated
preflight, prerequisite custody and production profile admission before private
factory/reset access. No existing V5 stage authorization is changed.

A write-once attempt claim precedes factory/reset invocation. The owned runner
and journal preserve every completed step. Nominal actions execute the expert;
corrective actions execute the fixed learner while recording expert labels at
those actual learner-visited observations. The learner consumes every observation
without periodic resets. Observation/action alignment, generated feature widths,
phase-specific gripper labels and equality of the selected/executed action are
verified before corpus export. Nominal expert failures are retained and excluded.
Corrective learner failure is reported separately; finite valid expert supervision
at those states is not relabelled as a successful expert demonstration.

A policy-independent full physics-cache hash detects repeated native resets;
the complete continuation hash additionally binds recurrent/controller/RNG state.
Preassigned seeds, lineages and both state hashes must be disjoint from excluded
banks and all predecessor attempts, including rejected ones. These exact hashes
are deduplication mechanics, not proof of statistical independence or equivalence
to an unavailable historical snapshot. Qualified reset generation and ancestry
provenance remain necessary.

One cooperative kernel lock owns the local collection. Interrupted motion or
publication cannot silently repeat or replace an attempt. Exact externally
verified ledger/header/latest-boundary hashes permit completed-step recovery;
completed terminal journals can be finalized read-only without another receiver
or action. A factory failure before a journal exists preserves its claim and
requires explicit adjudication; this component cannot guess that retrying is safe.
Corrupted/missing ownership files are preserved and rejected by read-only audit.

Under the separately reviewed sole-writer filesystem contract, prefix file
identities/metadata and predecessor metadata are checked during ownership. Full
journal byte-chain audit occurs on collection reopen and export/custody, rather
than rereading all earlier full snapshots before every new attempt. Metadata
checks do not protect against adversarial historical rewrites with backdated
metadata. They do not enforce global bank consumption across directory copies.

Exports use a fresh private destination and preserve partial exports. They emit
one shared HDF5, role-specific train/validation manifests and a corpus receipt.
Both successor readers are exercised before the receipt is written. Round1 and
round2 include the exact accepted predecessor train corpus plus newly accepted
corrective episodes; both B seeds receive the same version. Preassigned nominal
validation lineages remain unchanged and cannot enter corrective generation or
training. HDF5 object timestamps are disabled at every level so a byte-preserving
re-export does not change phase input identity solely because wall time advanced.
A valid INCOMPLETE receipt blocks corrective progression; stage executors must
also verify COMPLETE and independent custody before training. Export retries do
not repeat physical collection or change attempt budgets.

This component does not supply scientific stage authority, a complete admitted
production factory, CUDA/Kaggle qualification, global sealed-bank consumption or
remote storage. The source, measured physical specification, sampler/ranges,
resource/retention budgets and managed launchers still require completion and
independent review before a new governed study can run.


## Shared remote evaluation reservation

`hispa.repair.reservations.RemoteReservations` supplies the remote consumption
mechanism for development, stress, confirmation and qualification. Before any
private bank/checkpoint reader or receiver factory, a governed stage must verify
its frozen study, independent approval, exact runtime/source, predecessor custody
and admitted profile, then reserve against the preflight's exact remote main head.
The identity contains public hashes only; private inputs remain outside Git.
This mechanism does not inspect approvals or authorize a stage on its own.

Confirmation and qualification claim keys bind the study, role and bank regardless
of checkpoint, run or session. Development/stress also bind the checkpoint, so
all predeclared candidates can be evaluated. The governed executor must enforce
candidate coverage and exact bank provenance; arbitrary bank hash substitution
cannot be prevented by the reservation mechanism alone. Expert/restore/mixed
control work units require their separate declared execution contracts.

A normal fast-forward push publishes exactly one public claim under the study's
governance prefix before private access. Git plumbing leaves the local main,
working tree and normal index untouched. A moved remote or competing claim stops
execution. Complete reachable main history is required, and a deleted claim
remains consumed. Remote main must remain the authoritative, protected,
append-only history; force rewrites or a replacement remote are outside this
mechanism's trust contract.

A push error has uncertain outcome. Preserve the exact identity and diagnostics;
use read-only `recover` to check remote bytes. Recovery cannot authorize a new or
continued evaluation. Claims are never retried automatically, even after a crash
before private access. After publication, the stage must fast-forward its local
main and repeat authenticated preflight on the governance-only descendant before
opening private inputs. Independent adjudication remains necessary for an
interrupted evaluation. No real repair-study claim has been published by QA.

These mechanics are tested with real isolated Git remotes, concurrent sessions,
lost push responses, checkpoint changes, deleted claims and dirty checkouts.
Managed stage integration and target Kaggle qualification remain pending.


## Journal-derived assessment reader

`hispa.repair.assessment.audit_journal_assessment` audits a complete ordered bank
from closed journals, using an externally authenticated assessment-plan hash.
It invokes no receiver, policy, reset or simulator step. The source/runtime/study,
registered bank, checkpoint file hash, actual model-weight payload hash, generated
55-feature schema, profile, storage review, initial snapshot, journal header and
terminal boundary identities must agree. Missing, duplicate, substituted, extra
or partially completed episodes cannot produce an assessment.

This prospective reader explicitly defines registered `state_hash` as the
canonical policy-independent physics-cache hash, with
`state_hash_kind=canonical-physics-cache/v1`. This convention must be admitted in
the new bank producer/sampler and frozen assessment plan before registration.
It does not reinterpret or migrate the original V5 state/XML hashes. Registered
seed provenance remains the separately reviewed sampler's responsibility.

Evaluation uses exactly the protocol's400-step opportunity and stops early on the
existing task success predicate. A shorter failed journal cannot count as a valid
qualification failure. Learned-policy banks reject expert intervention; expert
smoke requires expert actions. Every recorded action must have finite bounded
arms and categorical gripper, and the executed command must equal the declared
source. Success is derived from terminal physical telemetry, not supplied success
counts. Contact/aperture/cube motion remain distinct physical diagnostics and do
not silently replace the task predicate.

The required safety contract is explicitly
`finite-bounded-arms-categorical-grip/v1`. A complete conforming journal therefore
has zero violations of those numerical action rules. This does not assert
collision-free motion, joint safety or any other physical safety rule. Invalid
or interrupted telemetry is incomplete evidence, not a fabricated valid failure.
A later physical-safety metric would require its own prospectively reviewed
contract and telemetry; this reader cannot claim it from absent measurements.

Raw numerical observations may contain sensor keys beyond selected policy inputs.
The selected widths are checked, the complete raw shape/dtype schema is preserved,
and successive recorded observation and physical boundaries must be continuous.
Initial hidden/cell arrays must be zero. Every recurrent snapshot must preserve
model/checkpoint identity, layout, device and reset count, with last action matching
the recorded learner output. These are consistency checks, not an independent
replay proof of every RNN computation. Exact checkpoint bytes, admitted execution
source/profile and owned runner execution remain prerequisites.

The closed-journal reader returns recurrent records in memory; existing on-disk
journal and certification schemas are unchanged. The returned assessment receipt
binds the plan, episode proofs and derived record hashes and remains non-authorizing.
Production launchers must complete frozen preflight, reservation, checkpoint/profile
admission and transitive private byte custody before this reader is usable for a
governed result. Mechanical fixture tests cannot qualify the native runtime or
advance the original V5 C2 finalFAIL.


### Lossless journal wire format (draft storage repair)

The default v1 journal remains byte-compatible plain JSON. New, prospectively
reviewed v2 collection and assessment plans must explicitly bind
`record_codec=json-zlib-base64-v1`. Their v2 journal headers bind the same codec;
there is no automatic format fallback. Every record preserves its complete
snapshot and transition. Losslessness refers to the existing serialized JSON
bytes of the generated, string-keyed journal records, not arbitrary Python
container identity: the legacy serializer normalizes tuples
(such as the oracle transition pair) to JSON lists. No Python object is restored
from an envelope. Decoded hashes and the existing snapshot/transition
schemas are unchanged. The wire envelope binds decoded byte length and SHA256.
Remote custody must inventory the actual encoded files as well as the externally
verified journal header and tip. Existing scientific evidence is never converted.

Both wire and decoded records are bounded by the reviewed record limit. Readers
reject wrong codecs, duplicate keys, nonfinite numbers, corrupted/truncated streams,
trailing streams and nested envelopes. Exclusive writes and fsync retain the
existing uncertain-action quarantine and no-repeat recovery contract. Compression
does not relax pre-action decoded-growth or disk-free checks.

The preserved native sample reaches 1,106,360 bytes per plain boundary. Multiplying
that sample by 1,000 states and 400 steps projects 442,544,000,000 bytes; it is not a
production upper bound. Compression alone does not establish Kaggle readiness.
The remaining storage gate requires measured worst-case bounds, capacity including
the managed runtime and other outputs, verified remote offloading between closed
episodes, and bounded read-only assessment of those remotely retained episodes.
No private file may be removed on an unverified or uncertain upload. Scientific
workers cannot receive transport credentials. Full snapshots remain mandatory.
This draft component grants no scientific or successor authorization.


### Closed-episode transport and streamed assessment (draft)

`closed_bundle.pack_closed_episode` accepts only externally bound, terminal,
full-chain-audited journals. Its `.bin` transport begins with a custom opaque
prefix, followed by a bounded gzip stream; it does not use ZIP/TAR extraction.
The manifest inventories every original wire file, including the owner lock,
initial/full boundaries and intents. Restoration validates the external receipt,
whole payload hash and metadata before creating a fresh private directory, streams
bounded file writes, verifies each original SHA256 and reruns the existing closed
header/tip audit. Existing files and partial publications are never replaced.
An interrupted extraction is preserved and does not produce a verified result.
The bundle component neither uploads nor deletes a file.

`assessment.audit_streamed_assessment` validates the full ordered bank and an
externally authenticated custody catalog before invoking its provider. The
provider yields exactly one privately restored episode at a time and must bind
the reviewed bundle receipt, remote receipt and public evidence commit. Existing
assessment derivation is shared, and complete-bank counts/hashes remain unchanged.
An invalid catalog, changed delivery or interruption emits no assessment decision.
The interface cannot make an arbitrary callback trustworthy: the governed
transport supervisor must independently verify actual remote bytes and the public
commit before supplying it. Catalog hashes and synthetic provider tests alone are
not cloud verification or transitive custody completion.

Production integration still requires a measured admission budget before motion,
one-create/read-only recovery, verified private upload and public-receipt commit
barriers, then safe release of only the verified closed local episode. No source
component here releases a journal or authorizes a scientific successor. The
original V5 C2 record is unchanged.


### Authenticated closed-episode read provider

`custody_provider.RemoteEpisodeProvider` supplies the streamed assessment reader
with a concrete read-only transport. Each catalog entry names a public regular
Git blob under `governance/repair/<study>/closed-episodes/<lineage>.json`. The
record binds the exact assessment plan, lineage, bundle receipt and Dataset
receipt using `hispa-repair-closed-episode-custody/v1`. It has no scientific or
successor authority. The named evidence commit must descend from execution
source, remain reachable from authenticated origin/main, and contain the same
bounded regular-file bytes as current remote main. Both receipt hashes must
match the externally authenticated catalog before private download.

The provider requires a ready immutable version-one Dataset before and after
download. It inventories the actual downloaded bytes, restores and re-audits
the externally bound full journal, and yields one private episode. Only the
creating thread may use it; overlapping contexts and changed plan identities
are rejected before remote/private access. It removes only its own newly
created scratch copy after the consumer returns successfully. Any download,
restore, consumer or cleanup failure quarantines the provider and preserves
the failed directory. Original journals and remote files are never deleted.

This component does not publish a public receipt or offload the original local
journal. The transport supervisor still needs verified one-create upload,
public receipt commit and safe original-release barriers. The downloader and
network Git adapter belong to that qualified supervisor; injectable test
transports do not establish trust. Real local-Git/mechanical-journal tests
establish these delivery bindings, not Kaggle privacy/quota, bounded transfer
behavior, complete production admission or scientific execution readiness.


### Custody supervisor and resource measurement (integration draft)

`custody_writer.ClosedEpisodeCustodian` now connects completed-journal audit,
opaque packing, one-create private transport and allowlisted public receipt
publication. It authenticates a clean current publication base before initial
private packing/upload. Persistent transfer intent is flushed before the remote
write; any later attempt uses read-only verification (`allow_create=False`).
An interrupted pack or partial JSON file is preserved and never overwritten.
The original journal must still match the closed manifest during recovery.

Public publication uses a separate Git index and a fast-forward push, with a
persistent publication intent before push. An uncertain acknowledgement permits
only exact-byte remote recovery. A missing public receipt cannot trigger an
automatic second push. Published evidence is rechecked through the authenticated
reader, including source ancestry and exact current remote bytes. This supervisor
retains the original journal; safe release awaits qualified filesystem ownership
and its independent admission. No cleanup of preserved diagnostics is implied.

`resources.ResourceRecorder` records workspace file bytes, largest file, free
storage, elapsed time and Linux cgroup-v2 memory counters at the actual custody
barriers. Its exact source/runtime/profile/plan identity and measured workspace
must match the supervisor. Measurements are separate durable private sidecars;
failures retain prior samples and quarantine that recorder. Boundary storage
samples are observed lower bounds; they cannot certify unseen transient peaks.
Cgroup peak covers the entire group, including children and earlier operations.
Unsupported host RAM telemetry explicitly remains unavailable. All samples say
`capacity_qualified=false`: full-horizon production measurements, allocation upper
bounds, whole-session footprint, actual quotas and filesystem qualification still
have to establish the final resource contract. These draft integrations are not
fresh runtime certification or scientific approval.


### Frozen-helper provenance (production admission draft)

Native traversal now identifies the XML processor's first unresolved dependency
as `ntpath.split`, reached by `MujocoEnv.edit_model_xml`. The callback source itself
exists. `frozen_stdlib.FrozenSourceRegistry` registers explicitly named top-level
path helpers against an externally reviewed stdlib source hash and exact Python
version. It compiles source for comparison only, never executing it. Every code
field and exact typed constant must match the registered live frozen function;
unsupported values cannot invoke custom equality. Function/module/code identities
and source bytes remain guarded. Unregistered missing-source functions still fail.
The default semantics export has no frozen-helper exception. The opt-in registry
does not skip transitive globals, closures, defaults or function attributes.

Marshal interning/reference tags differed for otherwise field-identical code,
so comparisons use exact typed code fields rather than serialized interning tags.
No executable fields, constants or line/exception tables are omitted. Native
construction diagnostics executed zero policy actions and grant no admission.
With this registry, the XML traversal reaches the next actual requirement:
ElementTree parser/native class and serializer bindings. The site quaternion
sensor still requires a separately trusted Numba/NumPy provider. Full production
profile admission, pinned interpreter/native payload verification, callback scope
and independent approval remain required; local source hashes used by a diagnostic
are not externally approved runtime evidence.


The draft `native_admission.c` reads the actual NumPy 2.0.2 dispatch implementation
and relevant-argument function from the pinned native layout under the GIL,
without invoking callbacks or looking up mutable `__wrapped__` metadata. It
requires the exact static immutable type, expected struct/dictionary/vectorcall
layout, release 64-bit CPython 3.12 ABI and bounded metadata population. A qualified
loader must verify native package and inspector binary identities before using
this low-level primitive. The C source is uncompiled and unqualified on the host;
it is not yet a production provider or a substitute for compiled-entry evidence.
The layout is source-backed by NumPy v2.0.2
[`arrayfunction_override.c`](https://raw.githubusercontent.com/numpy/numpy/v2.0.2/numpy/_core/src/multiarray/arrayfunction_override.c).

`scripts/build_repair_native_admission.py` provides a setup-only pinned Linux
Python 3.12.13 / NumPy 2.0.2 build entry point. It requires the externally admitted
C source SHA256 and a fresh private output directory, uses the shared repaired
GCC environment and actual Python headers, retains complete numbered logs and
hashes all binary bytes. Its probe reads dispatch bindings and rejects a foreign
object without calling a NumPy operation. It performs no dependency installation
or science and cannot certify the runtime. Actual builds, independent binary
admission, reproducibility and full provider/managed-launcher integration remain
pending. Existing dependency pins and the original C2 evidence are unchanged.


### Native dispatch reader integration (draft)

`native_reader.NativeDispatchReader` performs frozen-protocol and stage-runtime
preflight before private binary access, then authenticates current remote main
and its exact bounded public `native_inspector_admission.json`. This component
record must match the externally supplied hash, source/runtime/protocol, native
source and both native binary hashes, exact pins and independent review identity.
An absent or unfrozen study cannot load the artifact. No admission record has
been manufactured by this implementation.

The native loader binds the checkout HEAD before protocol/runtime preflight.
It requires that same clean main checkout after preflight, authenticated fetch,
public admission reads and immediately before private artifact access and native
initialization. Advancing both local and remote main during that audit cannot
rebind the already reviewed source. This is a race rejection under the qualified
exclusive supervisor; it does not attest arbitrary concurrent native writers.

The loader holds original module/type/entry-point references and filesystem
stamps. Only the owner thread can inspect; replaced namespaces, metadata or
entry points reject. Failed module initialization leaves its namespace occupied
and does not invite an automatic retry. Full immutable filesystem qualification
still belongs to the production runtime contract.

`export_semantics(..., numpy_reader=...)` now consumes actual implementation and
relevant-argument functions from the admitted C reader and recursively describes
those functions and metadata. The real metadata dictionary identity is retained;
a fresh metadata copy would incorrectly break same-process identity guards.
The default exporter still rejects unsupported native wrappers. Numba inspection
remains separately blocked; this reader does not attest a JIT executable or admit
ElementTree. Three focused rejection tests passed for unfrozen study access,
arbitrary backends and metadata subclasses. Native build/ABI behavior, the actual
admitted positive path, full production profile and consolidated QA remain pending.


### Original-journal release integration draft

The delivery supervisor now accepts an optional exact `JournalRelease` capability.
Its constructor requires frozen protocol/stage/runtime preflight plus a tracked,
authenticated, independently reviewed filesystem admission before private mount
access. No admission record is supplied by this implementation. Production remains
blocked until the actual Linux working mount, sole writer, rename, fsync and flock
semantics have been qualified.

With explicit admitted release requested, the supervisor first completes private
byte verification and public receipt publication. Release independently downloads
and restores the remote version again, compares its fully audited inventory, then
locks the original journal. It persists a release intent before an atomic same-mount
move into a separate quarantine. Only the exact flat, regular, single-link manifest
files are removed using an open directory descriptor. Original path identity,
quarantine identity and full inventories are checked. Remote data, opaque bundle,
public receipt and local delivery state survive. Interrupted intent/quarantine
causes refusal of automatic destructive retry and requires independent recovery.
The default continues to retain originals. Existing preserved journals were not
released. Positive Linux qualification and consolidated final QA remain pending.

Resource recording additionally accepts exact declared disk, kernel peak RAM,
elapsed-time and free-space ceilings bound by an external hash. Exceedances and
unavailable/invalid RAM counters are durably recorded before poisoning the
recorder. Connected custody samples therefore stop packing or external writes
when the preceding boundary fails. These are enforceable diagnostic ceilings;
the module does not infer production allocation from short samples or certify
capacity. Full-horizon measurements and independent capacity admission remain
required.

Journal creation and exact-boundary resumption now accept an optional exact,
identity-bound resource recorder. Before every action, limits are measured and
durably recorded before publishing its intent or moving the simulator. A failed
pre-action sample poisons the session without creating an action intent. After
action, the complete boundary is durable before resource sampling: a failed
post-action sample preserves that boundary and poisons further motion. A new
qualified receiver can use the existing exact-boundary recovery contract; no
action is automatically repeated. Measurement records remain outside journal
schemas and semantic execution roots. Production capacity admission is pending.


### Source-bound ElementTree types and compiled entry-point reader draft

`registered_types.RegisteredTypes` allows explicit original class slots tied to
reviewed alias-source and implementation payload bytes plus an exact interpreter
version. Native classes must carry CPython's immutable-type flag; Python classes
must own their original source namespace and retain an object-only base. Exact
class member sets and objects are anchored, including parser constructors and C
descriptors. Python methods, static/class methods and properties still require
full transitive code/global inspection. Replaced aliases, metaclass hooks, new
members, subclasses and undeclared classes remain unsupported. This is semantic
mechanics, not independent runtime admission. Actual XML parser construction
semantics exported and guarded twice without invoking XML callbacks on the host.
Complete serializer/IO/type inheritance admission remains pending.

The native C source additionally reads Numba 0.60.0's actual PyCFunction closure,
inline method-definition pointer, environment globals/constants and keepalive. It
requires exact qualified native type objects and validates release CPython and
Numba layouts before reading fields; it invokes no compiled function. Native
entry addresses are process-local guard material only. The private pinned Linux
builder now includes a separately compiled, never-invoked diagnostic identity
fixture and rejects a foreign native callable. It preserves robosuite's cache
policy. The later Linux CPU diagnostic below compiled this source; production
qualification remains pending. The primitive diagnostic does not prove the
Numba C++ dispatcher table, cached artifact/engine mapping or full site-sensor
transitive dependencies: the production CPUDispatcher guard still fails closed.


Native initialization now requires explicit private load state under an existing
qualified nonsymlink parent. A source/runtime/admission-bound intent and occupied
module namespace precede extension create-module initialization. Linux directory
fsync covers both state and its existing parent. Creation or execution failures
retain quarantine and durable intent; neither a fresh process nor the same
process silently retries. Persistent custody state likewise requires an existing
qualified parent and flushes the state directory and its parent before packing.
Both fresh and preserved private Dataset receipts must match the requested stage
and run ID in addition to byte inventory, handle and version. These changes do
not supply a native, filesystem, capacity or scientific admission record.


### Native dispatch-table Linux CPU diagnostic (2026-10-10)

The private version3 diagnostic built the reviewed inspector twice in managed
CPython3.12.13 with NumPy2.0.2, Numba0.60.0 and llvmlite0.43.0. Both binaries
matched SHA256 `d5881c3808521f25a247c88bf11aa3c59b5954d399a55f825e81f0c8b6efca17`.
The probe checked actual ordered native entries and signature codes, rejected
foreign entries, retained an owned result and rejected a deliberately cleared
native table on the next inspection. It compiled a separate identity fixture
without invoking it. No Dataset, GPU or scientific callback was used.

Version2 remains preserved as a failed diagnostic. Its assertion incorrectly
expected synchronous Python GC reentrancy during C allocation. CPython3.12
schedules automatic collection at interpreter safe points. Version3 explicitly
reports `allocation_reentrancy_exercised=false`; it proves post-return mutation
rejection, not dynamic execution of the within-C final drift branch. The defensive
buffer copies and final checks remain intact. Diagnostic GC callback execution is
reported separately from scientific/compiled-fixture invocation.

These are primitive build/ABI probes, not a production Numba admission provider.
Type-manager conversion semantics, compiled engine/library mappings, production
cache ownership and complete callback/configuration/assets/XML provenance still
require frozen pinned-runtime qualification. No native-admission, release,
filesystem, capacity or scientific approval record is created by this diagnostic.


### Measured model-fingerprint overhead and compatible optimization

A completed host-CPU engineering run preserved all400 steps in a40,625,806-byte
journal, packed a29,637,270-byte opaque bundle, and restored exact local bytes.
Original plus bundle plus local restore occupied110,888,882 bytes. This single
untrained/expert fixture took7213.703 seconds. It does not qualify production
capacity, GPU RAM, worst-case bounds, cloud quota or remote throughput. The legacy
sample phase `remote_verified` in this diagnostic denotes LOCAL restore only;
its controlling result explicitly says `kaggle_remote_verified=false`.

Profiling identified repeated JSON serialization of the entire compiled model.
The fingerprint emitter now streams the same legacy canonical JSON tokens for
encode-generated numerical records, avoiding a second JSON escape scan of large
hex strings. It still enumerates, encodes and hashes every previously included
model/option byte on every call: no digest cache, field exclusion, quantization,
changed digest schema or weakened mutation detection is introduced.

Fifty-three encoding cases and five actual-model comparisons reproduced exact
legacy digests, including option, numerical-array and texture-byte mutations and
restoration. On this host one diagnostic step fell from16.351 to8.214 seconds;
actions and cache/controller/recurrent snapshots matched. Complete snapshot hashes
differed because the separate processes did not initialize global Python/NumPy
RNG identically; those original snapshots are preserved without normalization.
These are diagnostic observations, not pinned GPU timings or resource ceilings.

### Production work-unit predecessor resolution

`work_units.RemoteWorkUnitInputs` maps all fourteen prospective work units to
the existing coarse approval stages. Frozen protocol, tracked stage approval and
exact live runtime preflight precede network access or work-record reads. The
qualified supervisor supplies the authenticated/redacted Git transport. This
component reads only public metadata and does not open private payloads.

The reader requires local HEAD to equal the authenticated fetched main commit.
The HEAD admitted before fetch remains fixed through completion; branch, index
and worktree changes reject even when local and remote advance together.
It reads every transitive predecessor from that single immutable Git snapshot at
`governance/repair/<study>/work-units/<step>.json`. Each record must be a regular
tracked file, at most64 KiB, with the same study/protocol/source/runtime binding.
`workflow.resolve_ancestry` checks every embedded predecessor record hash,
including ancestors that a direct-input-only comparison cannot inspect. Missing,
extra, failed, cross-runtime or historically inconsistent records fail closed.
The initial work unit also requires a resolved binding despite having no inputs.

The result exposes exact direct artifact digests and the complete ancestor map;
it keeps custody and execution authorization false. COMPLETE metadata is not a
scientific PASS and cannot establish private-byte preservation. Downstream
executors still require authenticated custody, runtime/profile admission, sealed
reservations, measured resource limits and stage-specific operational wiring.
This read-only component neither writes a COMPLETE record nor authorizes motion,
training, evaluation, retry or a successor stage.


### Native IO Linux CPU build diagnostic (2026-10-10)

The separately approved private version4 diagnostic compiled the IO reader twice
using managed CPython3.12.13 and GCC13.3.0. Both 38,984-byte binaries matched
SHA256 `fce368b804aa8a14c299426a91d83bd4a17fb9922a19b64097f00f9dfaab4783`.
Downloaded source, two actual binaries, per-build logs and results were verified
under matching version4 saved-source guards before and after output reads.

The reader binds StringIO, TextIOBase and IOBase to the pinned native module
state rather than treating heap-allocated type addresses as library symbols.
It verifies immutable heap flags, exact inheritance and defining module, then
records the interpreter library owning native slots, methods and descriptors.
The Linux probes rejected foreign types, an unbacked module and individual alias
replacement, retaining strong references without constructing an IO instance.
Existing NumPy/Numba probes and executable equality checks also passed.

This describes native ownership and process-local guards; it does not supply
an independently admitted symbol/payload profile or IO provider to the production
semantic exporter. UnsupportedOperation state, complete inheritance semantics,
loaded-library identity and serializer dependencies remain admission requirements.
Original version3 evidence stays unchanged. No Dataset, GPU, scientific callback,
release, capacity or scientific gate approval was used or produced.


## Source-bound original-journal retirement (2026-10-10)

JournalRelease retains the clean main HEAD observed before frozen protocol and
runtime preflight. It rejects local/index/untracked changes, detached checkouts,
and source changes during authenticated metadata retrieval. The same source is
checked at release entry, after public custody lookup, after fresh remote
restoration, before durable release intent and immediately before quarantine
rename. Detected drift preserves original bytes; an already-written intent
remains pending and cannot be automatically retried. Exclusive supervisor and
independently admitted filesystem requirements still apply.

The no-science `scripts/qualify_repair_filesystem.py --workspace /kaggle/working`
probe requires managed Linux Python 3.12.13 and an exclusive fresh fixture
folder. It uses production lock, directory-fsync and mount-resolution helpers,
checks competing subprocess ownership and same-mount rename identity, then
preserves an interrupted fixture after one descriptor-relative unlink. It
records exact source hashes, child exit codes and disk availability. A recorded
no-retry flag is descriptive; it is not a production retry-rejection test.
All fixture outputs remain outside Git. It touches no scientific journals,
uploads nothing and grants no filesystem, sole-writer, power-loss, remote-custody
or scientific admission. Portable source checks do not qualify Linux behavior.

Production callback admission (including compiled callbacks), measured resource
limits, fresh remote restoration with qualified journal release, complete stage
executor wiring, resolved prospective specification and fresh independently
reviewed release certification remain required. The original V5 C2 FAIL is final.


## Mapped native payload binding (2026-10-10)

Version-two native-inspector admission requires an independently reviewed exact
interpreter library path and SHA256 in addition to the existing source/runtime,
inspector and NumPy bindings. Before private inspector loading, the loader
verifies admitted interpreter bytes against live Linux mappings. After loading,
it seals equivalent inspector and NumPy file/mapping identities. Inspection
checks these three payloads before and after the native snapshot. Version-one
approval retains its existing NumPy-only scope and cannot gain extended mapping
providers. No IO or Numba semantic provider is admitted by this change.

MappedNativePayload reads bounded /proc/self/maps records without invoking
symbols, callbacks, constructors or ctypes. It rejects overlapping/invalid maps,
changed device/inode/bytes, deleted files, shared maps and writable-executable
maps. Bounded address batches use before/after guards, bind relative addresses to
the reviewed payload and check executable permission for code pointers. This is
file/mapping provenance, not an in-memory code-integrity or sole-writer proof;
a qualified exclusive process remains required. IO module/state-to-interpreter
address binding, UnsupportedOperation semantics, compiled dispatch semantics and
full production profile admission remain pending. Synthetic portable fixtures
cannot qualify the pinned Linux runtime or approve a scientific run.


### Native inspection and Linux filesystem component evidence

A private no-data CPU diagnostic on managed Python3.12.13 built the native inspector twice and obtained identical binary bytes. It verified original IO type/exception module state and slot owners, rejected foreign aliases, observed mutable exception namespace changes, and rejected Numba dispatch-table drift. The IO reader uses the owned public PyType_GetDict accessor for CPython3.12 static builtin dictionaries; raw tp_dict access is not valid for those types.

The actual Kaggle mapping inventory exposed anonymous rows with a trailing delimiter after inode0. The parser accepts that absent-pathname format while retaining file identity, overlap, deletion, executable ownership and private-mapping checks. Diagnostic path normalization preserves the original dladdr records and checks stable canonical file identity; it never constructs an admitted expectation. Python header build paths are normalized at compilation with GCC prefix maps; full executable bytes remain hashed. Cross-interpreter-prefix reproducibility remains to be measured separately.

The same diagnostic passed actual Linux mapping ownership and ext4 cross-process flock exclusion/release, same-mount rename identity, directory fsync return, and interrupted local retirement preservation. These are component checks. They do not establish power-loss recovery, exclusive process/sole-writer admission, remote restore, complete Numba/IO semantic admission, production resource budgets, production factories or GPU certification. The original V5 C2 FAIL remains final and unchanged.


## Explicit interpreter owner declarations

The v3 native inspector interface declares the interpreter payload kind,
canonical absolute ELF path, exact complete-file SHA256 and allowed raw loader
paths. A standalone executable is supported alongside the v2 shared-library
contract. Raw aliases must be declared externally and remain direct leaf links
to the same canonical file; receiver observations cannot authorize aliases.

Reader guards retain provider class/module/method/code identities, payload
identity and alias baselines. Altered aliases, executable addresses, helper
globals or inspection methods fail closed before IO pointer ownership is used.
Existing v1/v2 records cannot gain IO operations through the new interface.

The private CPU diagnostic can exercise actual mapped pointers and a relocated
interpreter-prefix build without opening research inputs. Its observed fixture
declarations are diagnostic only. Full reader construction, IO namespace
semantics, exclusive process qualification, production runtime/profile admission
and fresh GPU certification remain required. This interface grants no science
authority and does not alter the original C2 FAIL.


## Native IO semantic and TypeManager components

The v3 reader can supply IO semantic graph nodes for the original StringIO,
TextIOBase, IOBase and UnsupportedOperation types. The graph records verified
relative native owners, layout, bases/MRO, complete bounded namespace and native
descriptor metadata. Fresh C snapshot metadata is copied without treating its
temporary Python identity as research state. Mutable namespaces and unknown
descriptors fail closed; no IO constructor or getter is invoked. Existing v1/v2
admissions do not gain this capability.

The native inspector also exposes a bounded pinned Numba0.60.0 TypeManager
snapshot primitive. The authentic dispatcher, retained genuine capsule and
qualified destructor must be supplied by an independently qualified caller;
capsule name alone proves no provenance. This primitive does not admit the
LLVM engine, compiled entrypoints, CPU type-code meanings, caches or runtime.

Private CPU diagnostic version13 verified 184 conversion rules, three negative
cases and restoration after an isolated rule mutation. Three full ELF binaries
were identical across two builds and one relocated interpreter prefix. Real IO
graph recapture and namespace-mutation rejection passed. This used an explicitly
manual reader fixture: full reader construction and production profile admission
remain unqualified. Diagnostics are separate from release certification.

Default collection ownership/reopen/export require local journals. An explicit
collection custody/reconciliation mode is described below; do not retire
collection journals between attempts until its production filesystem, runtime
and supervisor integration are qualified. Existing release mechanics alone do
not establish this qualification. Production
resource limits, complete stage wiring, protocol resolution and fresh independently
reviewed GPU certification remain pending. The original V5 C2 FAIL is unchanged.

## Collection custody and explicit reconciliation

CollectionEpisodeProvider derives a transport plan from the exact preassigned
attempt, original collection plan and completed result. Its public receipt and
transfer intent use collection-specific schemas; assessment receipts cannot
substitute. The supervisor authenticates the entire claim/result prefix and all
public catalogs before private downloads. It restores and fully audits one
closed remote journal at a time, checks the unchanged episode payload, and
preserves unsuccessful attempts and preassigned training/validation roles.
Complete remote corpus export retains the original export contract.

Collection retirement requires the independently admitted JournalRelease
capability. The parent collection owner lock excludes a live executor; its inode,
root identity, durable plan and completed result are retained and rechecked after
remote callbacks, before rename and during unlink. A preflight rejects absent
admission before any upload. Interrupted retirement preserves intent/quarantine;
automatic repeated deletion is prohibited.

prepare_reconciliation requires that intact release capability, completed private
release proofs, absence of originals/quarantines and a fresh complete remote
journal/result audit. publish_reconciliation publishes only bounded public
metadata with a durable intent before its one push. Uncertain publication has
read-only recovery, never automatic re-push. No private journal, checkpoint,
state/XML or credential is committed.

CollectionExecutor.open_reconciled accepts an authenticated immutable public
CollectionReconciliation witness. The worker receives no Kaggle provider or API
credential. Local journals are required for later unretired results; retired
results retain their original hashes and remain in the ledger. Missing results,
unexpected retained originals, substituted metadata and ledger rewinds fail
before a new attempt. The caller must supply the separately preserved latest
verified WHOLE ledger hash. A historical prefix witness does not determine
current progress and cannot be used to reconstruct that anchor.

Shared public metadata reads use git cat-file blob, preserving raw bytes and
regular-file/bounded-size checks while avoiding git show's Windows revision:path
filename heuristic. Use short Windows QA temporary roots for long tracked paths.

These are implementation mechanics, not runtime, filesystem or scientific
admission. Qualification still requires actual admitted Linux retirement,
authenticated cloud restoration, production factories and managed launchers,
measured capacity and fresh independently reviewed GPU certification. No new
scientific run is authorized; the original C2 FAIL remains final.

The prospective draft now spells out the existing enforced nominal quality,
final development selection and mixed-control rules from protocol.py. This
resolves three declarations without introducing new thresholds or choosing
unmeasured parameters. Nine specification fields and all four runtime fields
remain unresolved. IMPLEMENTATION_DRAFT and false authorization are retained;
this edit is not a protocol freeze or retrospective change to the V5 outcome.

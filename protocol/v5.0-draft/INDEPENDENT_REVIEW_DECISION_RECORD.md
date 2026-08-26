# V5 Draft Independent Review Decision Record

Status: `APPROVE_FOR_PROSPECTIVE_LOCK`<br>
Permitted decision values: `APPROVE_FOR_PROSPECTIVE_LOCK`, `RETURN_FOR_REVISION`, `REJECT`.

## Required inputs

- Candidate cohort review record and its retained private intake JSON.
- Immutable v4 closure and all valid forensic evidence.
- Completed root-cause adjudication with direct evidence for invalid actions and repeat instability.
- Hybrid mismatch and validation-loss reconstruction.
- A collector-selection decision and training-substrate decision.
- Completed v5 architecture, training, inference, telemetry, qualification, seed, and authorization contracts.

## Required review findings

| Criterion | Finding | Evidence reference |
|---|---|---|
| v4 FAIL remains immutable | VERIFIED | Immutable closure audit and fail-closed repository validator |
| Candidate cohort is not v4 substitution | VERIFIED | Candidate intake `candidate-fc12e898db061f0132d3`; explicit substitution prohibition |
| Root cause directly evidenced | VERIFIED | F05 `20260826T124813Z` binds F01/F02, candidate F03, and F04; exact-checkpoint evidence resolves unbounded GMM sampling and repetition-level RNG instability. |
| Hybrid and loss reconstruction complete | VERIFIED | Candidate F03 `20260826T121529Z`: 1,375 validation transitions across 30 trajectories classify `SMALL`; the retained validation loss reconstructs exactly. Historical training provenance remains explicitly unresolved and is not substituted. |
| Training substrate fixed before training | VERIFIED | F05 `20260826T124813Z` selects `BOUNDED_DETERMINISTIC_BC_RNN_ON_CANDIDATE_HYBRID`; final tanh arm head, categorical gripper, deterministic inference, explicit reset, and no evaluator clipping are required. |
| Fresh qualification namespace excludes v4 | VERIFIED | `seed_namespace_draft.json` locks a `SeedSequence(20260825)` namespace, excludes v4 run `20260819T182222Z`, forbids identity overlap, and requires later generated-state identity validation before qualification. |
| No evaluator clipping or post-result tuning | VERIFIED | Existing forensic firewall and draft contracts prohibit both |
| Contract values are complete and internally consistent | VERIFIED | The machine-validated v5 architecture, training, inference, telemetry, qualification, seed, and authorization drafts are complete, hash-addressed, and remain unauthorized until the separate lock transition. |
| All authorization fields remain false before lock | VERIFIED | Fail-closed authorization state and repository validation |

## Decision

Independent reviewer: `Rana Muhammad Ahmed`<br>
Review date (UTC): `2026-08-26T13:17:42Z`<br>
Decision: `APPROVE_FOR_PROSPECTIVE_LOCK`<br>
Rationale: `The reviewed F03/F04/F05 ledgers resolve the candidate-cohort
forensic prerequisites and select the bounded deterministic BC-RNN route. This
approval permits only prospective runtime capture and protocol-lock audit. It
does not repair historical v4 training provenance, establish recorded-XML or G0
parity, authorize collector training or collection, or enable downstream
scientific gates.`

An approval for prospective lock must be an explicit later governance action. It must not be inferred from this template, a candidate intake, or a successful local audit.

# v3.1 Implementation Plan

## Critical path

Dataset identity → generated schema/dependency graph → runtime/controller
manifest → native transition/replay → reference policy → Mamba parity → clean
policy → causal memory eligibility → attack lock → locked validation/test →
hierarchical final evidence. Documentation, artifact tooling, and mutation tests
can proceed in parallel with each upstream qualification.

| Work package | Inputs → outputs | Sources/tests | Failure condition | Effort/Kaggle/artifact contract |
|---|---|---|---|---|
| Dataset identity and lineage | candidate → hash + HDF5 manifest | `data`; missing-field tests | unknown identity | S; local; immutable manifest |
| Generated schema and dependency graph | canonical loader → offsets/classes | `observations`; permutation/width tests | hand-written order | M; local; schema hash |
| Runtime/controller manifest | packages/controller → locked manifest | `environment/controllers` | unresolved version | M; Kaggle; runtime hash |
| Environment + gripper persistence | manifest → native environment | environment tests | reset drift | L; Kaggle; qualification record |
| Transition equivalence + full replay | expert actions → parity report | integration tests | drift above preregistered threshold | L; Kaggle; replay evidence |
| Reference policy qualification | data/runtime → baseline | evaluation tests | competence failure | L; Kaggle; G2 input |
| Official Mamba equivalence | official pin → parity result | mamba parity tests | any mismatch | L; Kaggle CUDA; G1 record |
| Dual-head model and loss calibration | schema/actions → model/loss report | model tests | unbounded arm or mixed loss | L; Kaggle; config hash |
| Clean rollout and stability | checkpoint → clean metrics | evaluation tests | clipping/nonfinite | L; Kaggle; rollout record |
| Causal memory + MLP + SSM reset | qualified policy → decomposition | mutation/reset tests | no eligibility | L; Kaggle; G3 record |
| Threat, optimization, controls | G3 lock → attack evidence | attack tests | pre-G3 execution | L; Kaggle; locked configs |
| Locked validation/test + statistics | locked evidence → final bundle | bootstrap/governance tests | changed config/compute | L; Kaggle; signed hashes |

All work packages require provenance, failure reporting, and no synthetic gate
evidence. No scientific work beyond the pre-G0 foundation is implemented now.

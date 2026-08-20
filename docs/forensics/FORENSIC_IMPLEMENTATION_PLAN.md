# Route B Collector Forensic Implementation Plan

Status: implementation infrastructure only. All outputs are non-scientific and the v4 collector qualification remains `FAIL`.

## Purpose and authority

This programme diagnoses the first causal mechanism behind the invalid actions and repeat instability in run `20260819T182222Z`. The controlling authority is `protocol/v4.0/HiSPA_Robotics_Route_B_RePilot_Protocol_v4.0.md`; `docs/plans/phases.md` supplies the phase hard stops, and the amended v3.0 plan supplies the bounded heterogeneous action design. Conflicts are recorded rather than reconciled silently.

## Execution order

1. F00 inventories authority, verifies every available hash, freezes the original run, and records missing private inputs.
2. F01 loads the hash-locked collector, attests its runtime class, records the complete action pipeline, and runs stateless and fixed-sequence inference ladders.
3. F02 removes the policy and tests repeated fixed-action simulation before performing paired closed-loop first-divergence replay.
4. F03 audits the hybrid derived dataset, action support, runtime transition mismatch, and exact validation-loss aggregation.
5. F04 executes only causally justified, explicitly non-scientific ablations. Diagnostic clipping records the invalid action before any counterfactual and can never qualify.
6. F05 adjudicates the evidence. It selects no collector while the root cause remains unresolved and cannot authorize collection or a new protocol.

Each command writes once beneath `diagnostics/collector_forensics/runs/<UTC_RUN_ID>/`. The manifest and hash ledger prove that the v4 run and authorization files did not change. The CLI rejects scientific `PASS`, enabled authorization fields, writes outside the forensic run, and overwrites.

## Static finding boundary

The hash-verified frozen config confirms GMM and recurrent settings. Exact pinned Robomimic source maps the configuration to `BC_RNN_GMM`, samples `MixtureSameFamily` at evaluation, tanh-bounds component means but not complete Gaussian samples, resets recurrent state through `start_episode`, and applies no action unnormalization in the v0.4 rollout wrapper. These facts support—but do not alone establish—the causal explanation for the executed failures. Dynamic checkpoint traces are required.

## Completion criteria

Forensic adjudication is complete only when the earliest divergence is identified for invalid-action and repeat-instability cases; RNG restoration, recurrent resets, action transformations, and fixed-action simulation are independently isolated; the hybrid transition error is compared to a same-runtime self-replay distribution; and the loss `1,342,070.5875` is recomputed from checkpoint and dataset, not merely recovered from the log.

No result from this programme changes G0, evaluates Mamba, accesses locked test data, or authorizes Notebook 03.

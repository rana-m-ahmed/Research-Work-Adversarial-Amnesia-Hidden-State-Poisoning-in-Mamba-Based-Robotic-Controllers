# V5 pre-execution scientific clarifications

Status date: 2026-09-22.

This record resolves remaining implementation ambiguities **before any V5 scientific execution**. It does not modify historical V4 evidence or the immutable reviewed V5 protocol bytes.

## Reference and preprocessing
G0B and G2 use the same exact D1 training-only z-score normalization artifact. G0B may not recompute normalization statistics.

## G2 recurrent semantics
Training uses non-overlapping 41-step chunks, zero recurrent state at each chunk start, and right/post padding only for the final short chunk. Every real training timestep appears once. Checkpoint validation uses complete trajectories with continuous recurrence and one contribution per real timestep. Seeds 17 and 29 are primary; seed 43 remains unopened.

## G3 causal intervention
The primary window is the earliest eligible window per validation trajectory. The intervention uses 16 clean history observations, zeros only first-block SSM state, preserves first-block convolution state, applies four clean convolution-washout steps, measures carryover immediately after washout, and measures the behavioral action effect over the following 16 clean recovery steps.

Closed-loop causal branches must begin from the exact recorded simulator integration state at the intervention point and recurrent state reconstructed from the same recorded clean prefix. They may not obtain the branch point by free-running the policy from the trajectory start.

The fixed current-observation MLP remains supporting evidence only and reports both validation-loss deficit and paired rollout-success deficit.

## G4 attack and inference
The threat model is digital modification of `robot0_eef_pos` after observation construction and before frozen normalization. It is not a physical sensor-spoofing claim.

The primary erasure objective is `log(||c_clean|| + eta) - log(||c_adv|| + eta)`, maximized by the optimizer.

The generic action-error control maximizes mean squared arm-action deviation from the clean policy after normalization by training action standard deviations. It does not use HCR, RHR, or D.

The primary statistical unit is the trajectory. The primary paired contrast is D. The bootstrap uses 2,000 deterministic percentile replicates with seed 20260922 and resamples trajectories while preserving paired attack/control measurements.

A validation budget is accepted only when **one common epsilon** satisfies every primary G4 criterion for both model seeds and both trigger lengths. Different epsilons may not be selected for different seeds or trigger lengths. Other budgets remain sensitivity results.

Derivative-free CEM is permitted only after a recorded detached, non-finite, or non-informative gradient failure. A weak but valid attack is not a gradient failure.

Locked-test access remains false throughout V5.

# V5 C1 Complete-Trajectory Validation — Prospective Implementation Clarification

Status: **IMPLEMENTED FOR REVIEW — NOT EXECUTION AUTHORIZATION**

Date: 2026-09-21

This record resolves the pre-execution implementation ambiguity identified in
`docs/reports/V5_FULL_ROUTE_EXECUTION_AUDIT_20260905.md`. It does not edit the
hash-locked V5 protocol, authorize C0/C1, or use any C1 scientific result.

## Controlling locked wording

The locked training contract states:

> earliest minimum complete-trajectory validation loss

The previous implementation evaluated overlapping length-10 windows, restarted
the recurrent state for each window, and allowed early masked padding to traverse
the LSTM before scored timesteps. That implementation did not literally evaluate
one complete recurrent trajectory.

## Prospective interpretation

For checkpoint and seed selection, "complete-trajectory validation loss" means:

1. initialize the collector recurrent state once at the start of one validation trajectory;
2. process the complete trajectory in temporal order with continuous recurrence;
3. score every real timestep exactly once;
4. compute the mean heterogeneous action loss for that trajectory;
5. compute the validation objective as the equal-weight mean across the 30 validation trajectories;
6. select the earliest validation epoch attaining the minimum objective;
7. select the training seed with the minimum selected validation loss, with an exact tie resolved by lower seed;
8. never use rollout success for checkpoint or seed selection.

Training remains based on the locked length-10 sequence contract. Short training
prefixes are post-padded so padding cannot alter preceding real recurrent states.

## Action-target conformance

Training and validation action targets must already satisfy the heterogeneous
V5 action contract:

- six finite arm commands within [-1, 1];
- gripper exactly -1 or +1.

No sign canonicalization is permitted in the training-data contract.

## Scientific boundary

This is a prospective implementation-conformance clarification made before C1
execution. It changes no seed, architecture, optimizer, epoch count, validation
interval, split, scientific gate threshold, or locked-test boundary.

Execution release remains ON HOLD until the complete remediation route and
independent implementation review are finished.

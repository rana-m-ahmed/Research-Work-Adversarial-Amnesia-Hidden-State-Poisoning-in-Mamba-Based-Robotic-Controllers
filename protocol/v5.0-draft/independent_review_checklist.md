# v5 Draft Independent Review Checklist

- [x] The v4 FAIL and original artifacts are unchanged.
- [x] The forensic root cause is specific, directly evidenced, and independently reproducible.
- [x] Invalid-action and repeat-instability mechanisms are separately resolved where necessary.
- [x] Hybrid mismatch and validation loss are dynamically reconstructed.
- [x] Collector acquisition strategy is fixed before new data are opened.
- [x] Architecture, normalization, losses, seeds, attempt cap, and checkpoint rule are complete.
- [x] Final arm output is environment-space `tanh` with no later unnormalization.
- [x] Gripper output is categorical and exactly `-1/+1`.
- [x] Inference and recurrent reset are deterministic.
- [x] The fresh qualification namespace excludes every exposed v4 state and identifier.
- [x] Thresholds retain at least the v4 behavioral contract.
- [x] Telemetry is complete and records invalid values before any counterfactual.
- [x] No evaluator clipping or post-result tuning is permitted.
- [x] Failure retention and immutable artifact hashing are required.
- [x] Authorization transitions remain false until separately approved.
- [x] The candidate cohort record was treated only as a new, non-scientific input record.
- [x] The review-readiness prerequisites are independently evidenced by F03 `20260826T121529Z`, F04 `20260826T122658Z`, and F05 `20260826T124813Z`; the prospective lock remains a separate required transition.

Review outcome: `APPROVE_FOR_PROSPECTIVE_LOCK`

Human research lead approval: `GRANTED FOR PROSPECTIVE LOCK ONLY`

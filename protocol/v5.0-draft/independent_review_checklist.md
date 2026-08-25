# v5 Draft Independent Review Checklist

- [ ] The v4 FAIL and original artifacts are unchanged.
- [ ] The forensic root cause is specific, directly evidenced, and independently reproducible.
- [ ] Invalid-action and repeat-instability mechanisms are separately resolved where necessary.
- [ ] Hybrid mismatch and validation loss are dynamically reconstructed.
- [ ] Collector acquisition strategy is fixed before new data are opened.
- [ ] Architecture, normalization, losses, seeds, attempt cap, and checkpoint rule are complete.
- [ ] Final arm output is environment-space `tanh` with no later unnormalization.
- [ ] Gripper output is categorical and exactly `-1/+1`.
- [ ] Inference and recurrent reset are deterministic.
- [ ] The fresh qualification namespace excludes every exposed v4 state and identifier.
- [ ] Thresholds retain at least the v4 behavioral contract.
- [ ] Telemetry is complete and records invalid values before any counterfactual.
- [ ] No evaluator clipping or post-result tuning is permitted.
- [ ] Failure retention and immutable artifact hashing are required.
- [ ] Authorization transitions remain false until separately approved.
- [ ] The candidate cohort record was treated only as a new, non-scientific input record.
- [ ] The review-readiness audit returns `NOT_READY_FOR_LOCK` until every listed prerequisite is independently evidenced.

Review outcome: `UNREVIEWED`

Human research lead approval: `NOT GRANTED`

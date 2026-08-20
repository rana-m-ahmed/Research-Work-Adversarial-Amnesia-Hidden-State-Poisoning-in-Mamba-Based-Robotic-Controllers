# Collector Selection Decision Template

## Preconditions

- [ ] The first invalid-action mechanism is directly evidenced.
- [ ] Repeat instability is directly explained or separately resolved.
- [ ] Recurrent reset and RNG lifecycle have been tested.
- [ ] Fixed-action simulator restoration has been tested.
- [ ] Hybrid mismatch has been quantified against same-runtime self replay.
- [ ] Validation loss has been dynamically reconstructed.
- [ ] Every considered ablation is non-scientific and prospectively declared.

If any prerequisite is incomplete, select `NO_COLLECTOR_SELECTED` and authorize no protocol.

## Decision logic

- If GMM sampling or action postprocessing explains the failure and hybrid mismatch is small, prefer a bounded deterministic heterogeneous BC-RNN.
- If hybrid mismatch is substantial, do not rely solely on the legacy-derived bootstrap dataset.
- If a robust, declared scripted same-runtime expert is feasible, use it for genuine same-runtime seed demonstrations.
- Otherwise obtain teleoperated same-runtime seed demonstrations.
- A future learned collector must emit final environment-space arm commands through `tanh` and exact categorical gripper commands in `{-1,+1}` with no post-tanh unnormalization.

## Decision record

- Collector selection:
- Evidence paths:
- Rejected alternatives:
- Causal mitigation rationale:
- Residual risks:
- Independent reviewer:
- Review decision: `UNREVIEWED`
- Scientific authorization: `false`
